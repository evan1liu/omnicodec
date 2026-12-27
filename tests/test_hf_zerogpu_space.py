"""Regression tests for HF Space ZeroGPU instant GPU release, tight duration, and CPU fallback."""

from __future__ import annotations

import base64
import importlib.util
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import omnicodec.codecs.video as vid_mod
import omnicodec.codecs.video_staging as stg_mod
from omnicodec.codecs.mp4_hdr_boxes import extract_mp4_hdr_boxes
from omnicodec.metrics import get_device
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_video_ffmpeg_restore import _ffprobe_json, _make_stub_video_container, _patch_stub_decode

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMNI_FORCE_CPU", "1")
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    vid_mod._clear_ffmpeg_encoder_cache()
    yield
    vid_mod._clear_ffmpeg_encoder_cache()


def _load_hf_space_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import deploy/hf_space/app.py cleanly without requiring gradio/spaces or network weights download."""
    fake_gr = types.ModuleType("gradio")

    class _DummyBlocks:
        def __init__(self, *a: Any, **kw: Any) -> None: pass
        def __enter__(self) -> "_DummyBlocks": return self
        def __exit__(self, *a: Any) -> None: pass

    fake_gr.Blocks = _DummyBlocks
    fake_gr.Markdown = lambda *a, **kw: None
    fake_gr.mount_gradio_app = lambda app, blocks, path="/gradio": app
    monkeypatch.setitem(sys.modules, "gradio", fake_gr)
    monkeypatch.delitem(sys.modules, "spaces", raising=False)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **kw: None, raising=False)

    import omnicodec.server.app as studio_srv
    orig_c, orig_d = studio_srv._run_gpu_compress_request, studio_srv._run_gpu_decompress_request
    try:
        spec = importlib.util.spec_from_file_location("hf_space_app_under_test", REPO / "deploy" / "hf_space" / "app.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        studio_srv._run_gpu_compress_request = orig_c
        studio_srv._run_gpu_decompress_request = orig_d


def test_force_cpu_env_and_tight_gpu_duration_estimates(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_device() == torch.device("cpu")
    hf = _load_hf_space_module(monkeypatch)

    # Tiny 261 KB clip (~90 frames 720p, 1 GOP, 3s audio) MUST request ~10s, NEVER 60s!
    d_tiny = hf._estimate_gpu_duration(json.dumps({"op": "video_decode", "num_frames": 90, "num_gops": 1, "pixels": 1280 * 720, "duration_s": 3.0, "has_audio": True}))
    assert 10 <= d_tiny <= 14

    # Medium 10s 1080p clip (calibrated to real Blackwell timing so it never aborts mid-decode!)
    d_med = hf._estimate_gpu_duration(json.dumps({"op": "video_decode", "num_frames": 300, "num_gops": 2, "pixels": 1920 * 1080, "duration_s": 10.0, "has_audio": True}))
    assert 18 <= d_med <= 28

    # Huge 60s 4K clip caps cleanly at 60s (and segmented dispatch splits it across bounded calls!)
    d_big = hf._estimate_gpu_duration(json.dumps({"op": "video_decode", "num_frames": 1800, "num_gops": 12, "pixels": 3840 * 2160, "duration_s": 60.0, "has_audio": True}))
    assert d_big == 60
    assert hf._estimate_gpu_duration(json.dumps({"op": "video_encode", "num_frames": 420, "num_gops": 7, "pixels": 3840 * 2160, "duration_s": 14.0, "has_audio": True})) == 60

    # Images & short audio stay tight (8s–12s)
    assert hf._estimate_gpu_duration(json.dumps({"op": "image_decode", "pixels": 1024 * 1024})) == 8
    assert hf._estimate_gpu_duration(json.dumps({"op": "image_encode", "pixels": 1024 * 1024})) == 10
    assert hf._estimate_gpu_duration(json.dumps({"op": "audio_decode", "duration_s": 15.0})) == 8
    assert hf._estimate_gpu_duration(json.dumps({"op": "audio_encode", "duration_s": 15.0})) == 10

    # Token diagnostics never leak raw token or IP
    payload_b64 = base64.urlsafe_b64encode(json.dumps({"sub": "secret_user", "ip": "1.2.3.4", "exp": 9999999999}).encode()).decode().rstrip("=")
    fake_jwt = f"eyJhbGciOiJub25lIn0.{payload_b64}.sig_secret_xyz"
    diag = hf._safe_token_diag({"X-IP-Token": fake_jwt})
    assert "x_ip_token=present" in diag and "authed=True" in diag
    assert "secret_user" not in diag and "1.2.3.4" not in diag and "sig_secret_xyz" not in diag


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe required")
def test_decoupled_video_decode_runs_zero_ffmpeg_in_neural_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify neural decode writes raw frames/WAV with ZERO ffmpeg calls, then CPU mux produces valid SDR + HDR files."""
    ew, eh = 192, 320
    _patch_stub_decode(monkeypatch, ew, eh, n_out=4)
    hdr_pl = {"v": 1, "stsd_boxes": {"dvvC": bytes([1, 0, 0x10, 0x16, 0x20] + [0] * 19), "amve": bytes([0, 0, 0, 16, 0x3D, 0x13, 0x40, 0x42])}, "prefix_seis": [], "dovi_rpus": [bytes([0x7C, 0x01, 0x19, 0x08, 0x09, 0x00, 0x80])] * 5, "hdr10p_seis": []}
    cm_hdr = {"pix_fmt": "yuv420p10le", "codec_name": "hevc", "color_range": "tv", "color_space": "bt2020nc", "color_primaries": "bt2020", "color_transfer": "arib-std-b67", "is_hdr": True, "is_dovi": True}

    for tag, cm, hp, exp_pf, exp_codec in (("sdr", None, None, "nv12", "h264"), ("hdr", cm_hdr, hdr_pl, "p010le", "hevc")):
        omni_p = tmp_path / f"{tag}.omni"
        _make_stub_video_container(ew, eh, n_frames=5, fps=30.0, color_meta=cm, hdr_payload=hp, with_audio=True).save(omni_p)
        plan = stg_mod.inspect_video_decode_plan(omni_p, staging_root=tmp_path)
        assert plan["num_frames"] == 5 and plan["stage_pix_fmt"] == exp_pf and plan["can_stage"] is True

        # Forbid ANY subprocess/ffmpeg invocation during the GPU neural stage!
        real_run, real_popen = subprocess.run, subprocess.Popen
        monkeypatch.setattr(subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("ffmpeg ran during GPU neural decode!")))
        monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Popen ran during GPU neural decode!")))
        stage_res = stg_mod.decode_video_neural_to_staging(omni_p, tmp_path / f"stage_{tag}")
        monkeypatch.setattr(subprocess, "run", real_run)
        monkeypatch.setattr(subprocess, "Popen", real_popen)

        assert stage_res["pix_fmt"] == exp_pf and stage_res["num_frames"] == 5 and Path(stage_res["frames_path"]).stat().st_size > 0
        out_mp4 = tmp_path / f"out_{tag}.mp4"
        cpu_ms = stg_mod.mux_staged_video_to_file(stage_res, out_mp4)
        assert cpu_ms >= 0.0 and out_mp4.exists()
        info = _ffprobe_json(out_mp4)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        a = next(s for s in info["streams"] if s["codec_type"] == "audio")
        assert v["codec_name"] == exp_codec and (int(v["width"]), int(v["height"])) == (ew, eh) and a["codec_name"] == "aac"
        if tag == "hdr":
            assert (v.get("color_space"), v.get("color_primaries"), v.get("color_transfer")) == ("bt2020nc", "bt2020", "arib-std-b67")
            boxes, _, _ = extract_mp4_hdr_boxes(out_mp4)
            assert "dvvC" in boxes and "amve" in boxes


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe required")
def test_hf_space_gpu_release_before_ffmpeg_and_cpu_fallback_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GPU releases before ffmpeg muxing, small jobs fall back to CPU on quota error, huge jobs report real error without 127.0.0.1."""
    hf = _load_hf_space_module(monkeypatch)
    ew, eh = 192, 320
    _patch_stub_decode(monkeypatch, ew, eh, n_out=4)
    omni_p = tmp_path / "tiny_clip.omni"
    _make_stub_video_container(ew, eh, n_frames=5, fps=30.0, with_audio=True).save(omni_p)

    # 1. Verify GPU finishes & releases BEFORE mux_staged_video_to_file starts
    events: list[str] = []
    real_zero = hf._zero_neural_run
    real_mux = hf.mux_staged_video_to_file

    def _tracked_zero(spec_json: str) -> str:
        events.append("gpu_start")
        out = real_zero(spec_json)
        events.append("gpu_released")
        return out

    def _tracked_mux(stage_meta: dict[str, Any], out_path: Path) -> float:
        events.append("cpu_ffmpeg_mux")
        return real_mux(stage_meta, out_path)

    monkeypatch.setattr(hf, "_zero_neural_run", _tracked_zero)
    monkeypatch.setattr(hf, "mux_staged_video_to_file", _tracked_mux)
    out1 = tmp_path / "ordered.mp4"
    res1 = hf._hf_decompress_request({"x-ip-token": "tok"}, omni_p, out1, 1.0)
    assert events == ["gpu_start", "gpu_released", "cpu_ffmpeg_mux"]
    assert res1["compute_device"] == "zerogpu" and out1.exists() and out1.stat().st_size > 1000

    # 2. ZeroGPUQuotaExceeded on a small clip -> falls back seamlessly to CPU neural decode
    class ZeroGPUQuotaExceeded(Exception):
        pass

    monkeypatch.setattr(hf, "_zero_neural_run", lambda _s: (_ for _ in ()).throw(ZeroGPUQuotaExceeded("You have exceeded your free ZeroGPU quota (10s requested vs. 0s left)")))
    monkeypatch.setattr(hf, "_run_cpu_fallback_subprocess", lambda spec: hf.run_neural_op(spec))
    out2 = tmp_path / "fallback_ok.mp4"
    res2 = hf._hf_decompress_request({}, omni_p, out2, 1.0)
    assert res2["compute_device"] == "cpu-fallback" and out2.exists() and out2.stat().st_size > 1000

    # 3. ZeroGPUQuotaExceeded on huge 4K video -> surfaces REAL error + omnicodec.org/player (NEVER 127.0.0.1:8000!)
    huge_spec = {"op": "video_decode", "num_frames": 1800, "num_gops": 12, "pixels": 3840 * 2160, "duration_s": 60.0, "has_audio": True, "omni_bytes": 50 * 1024 * 1024}
    assert hf._is_cpu_fallback_eligible(huge_spec) is False
    with pytest.raises(RuntimeError) as exc_info:
        hf._dispatch_neural(huge_spec, {})
    msg = str(exc_info.value)
    assert "You have exceeded your free ZeroGPU quota" in msg
    assert "https://omnicodec.org/player" in msg
    assert "127.0.0.1" not in msg

    # 4. Genuine codec error inside worker MUST NOT trigger CPU fallback
    fb_called = []
    monkeypatch.setattr(hf, "_run_cpu_fallback_subprocess", lambda spec: (fb_called.append(True), {})[1])
    monkeypatch.setattr(hf, "_zero_neural_run", lambda _s: json.dumps({"__error__": "ValueError: Corrupt bitstream"}))
    with pytest.raises(RuntimeError, match="Corrupt bitstream"):
        hf._dispatch_neural({"op": "image_decode", "pixels": 64 * 64}, {})
    assert fb_called == []


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe required")
def test_decoupled_video_encode_runs_zero_ffmpeg_in_neural_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify prepare_video_encode_staging pre-decodes on CPU so neural encode makes ZERO ffmpeg calls."""
    from PIL import Image
    from omnicodec.neural.video_dcvc_uf import OmniVideoDCVCUF

    src_mp4 = tmp_path / "synth_sdr.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x192:rate=24:duration=0.45",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(src_mp4),
    ], check=True)
    st_dir = tmp_path / "enc_stage"
    stage_meta = stg_mod.prepare_video_encode_staging(src_mp4, st_dir)
    assert stage_meta["predecoded"] is True and stage_meta["num_frames"] >= 9 and stage_meta["in_pix_fmt"] == "nv12"

    m = OmniVideoDCVCUF("htl").eval()
    monkeypatch.setattr(vid_mod, "_get_video_dcvc_uf_model", lambda target_sha8=None: (m, "synthsha"))

    def _enc_kf(imgs: list[np.ndarray], quality: int = 50, r_pool: Any = None) -> tuple[list[bytes], torch.Tensor]:
        import io
        bs, ts = [], []
        for arr in imgs:
            buf = io.BytesIO(); Image.fromarray(arr).save(buf, format="PNG"); bs.append(buf.getvalue())
            ts.append(torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0))
        return bs, torch.stack(ts, dim=0)

    def _dec_kf(blobs: list[bytes], r_pool: Any = None, quantize_u8: bool = True) -> torch.Tensor:
        import io
        return torch.stack([torch.from_numpy(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")).copy()).permute(2, 0, 1).float().div(255.0) for b in blobs], dim=0)

    monkeypatch.setattr(vid_mod, "encode_video_keyframes_batch", _enc_kf)
    monkeypatch.setattr(vid_mod, "decode_video_keyframes_batch", _dec_kf)

    # Forbid ANY subprocess call during the neural encode stage!
    real_run, real_popen = subprocess.run, subprocess.Popen
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("ffmpeg ran during neural encode!")))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Popen ran during neural encode!")))
    enc_meta = stg_mod.encode_video_neural_from_staging(stage_meta, 40, st_dir)
    monkeypatch.setattr(subprocess, "run", real_run)
    monkeypatch.setattr(subprocess, "Popen", real_popen)

    omni_out = tmp_path / "staged_out.omni"
    cont, _, nbytes = stg_mod.pack_video_omni_from_staging(stage_meta, enc_meta, omni_out, 40)
    assert nbytes > 500 and cont.header.extra["num_frames"] == stage_meta["num_frames"]

    # Roundtrip via decoupled decode -> CPU mux
    dec_stage = stg_mod.decode_video_neural_to_staging(omni_out, tmp_path / "dec_stage")
    restored = tmp_path / "restored.mp4"
    stg_mod.mux_staged_video_to_file(dec_stage, restored)
    v = next(s for s in _ffprobe_json(restored)["streams"] if s["codec_type"] == "video")
    assert v["codec_name"] == "h264" and (int(v["width"]), int(v["height"])) == (128, 192)


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe required")
def test_segmented_encode_decode_roundtrip_and_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-segment encode & decode split cleanly across GOPs, unlink temp raw files, and emit live progress."""
    from PIL import Image
    from omnicodec.neural.video_dcvc_uf import OmniVideoDCVCUF

    src_mp4 = tmp_path / "multi_gop.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x192:rate=24:duration=1.1",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(src_mp4),
    ], check=True)
    m = OmniVideoDCVCUF("htl").eval()
    monkeypatch.setattr(vid_mod, "_get_video_dcvc_uf_model", lambda target_sha8=None: (m, "segsha"))
    def _enc_kf(imgs: list[np.ndarray], quality: int = 50, r_pool: Any = None):
        import io
        bs, ts = [], []
        for a in imgs:
            b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG"); bs.append(b.getvalue())
            ts.append(torch.from_numpy(a).permute(2, 0, 1).float().div(255.0))
        return bs, torch.stack(ts, dim=0)
    def _dec_kf(blobs: list[bytes], r_pool: Any = None, quantize_u8: bool = True):
        import io
        return torch.stack([torch.from_numpy(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")).copy()).permute(2, 0, 1).float().div(255.0) for b in blobs], dim=0)
    monkeypatch.setattr(vid_mod, "encode_video_keyframes_batch", _enc_kf)
    monkeypatch.setattr(vid_mod, "decode_video_keyframes_batch", _dec_kf)

    st_dir, prog_p = tmp_path / "seg_enc", tmp_path / "progress.json"
    plan = stg_mod.prepare_video_encode_staging(src_mp4, st_dir, gop_chunks=1, predecode=False)
    assert plan["predecoded"] is False
    enc_metas, raw_paths = [], []
    for sm in stg_mod.iter_staged_encode_segments(plan, st_dir, max_seg_gpu_s=0.01, max_seg_bytes=1024 * 1024):
        raw_paths.append(Path(sm["raw_frames_path"]))
        assert raw_paths[-1].exists()
        enc_metas.append(stg_mod.encode_video_neural_from_staging(sm, 40, st_dir, progress_path=prog_p, frame_offset=sm["frame_offset"], total_frames_all=plan["num_frames"], segment_label=f"segment {sm['seg_idx'] + 1}"))
    assert len(enc_metas) >= 2 and all(not rp.exists() for rp in raw_paths)
    pj = json.loads(prog_p.read_text(encoding="utf-8"))
    assert pj["has_exact_pct"] is True and "frames" in pj["stage"].lower()

    omni_out = tmp_path / "multi_seg.omni"
    cont, _, nbytes = stg_mod.pack_video_omni_from_staging(plan, enc_metas, omni_out, 40)
    assert nbytes > 500 and cont.header.extra["num_frames"] == sum(e["num_frames"] for e in enc_metas)

    dec_plan = stg_mod.inspect_video_decode_plan(omni_out, staging_root=tmp_path)
    assert dec_plan["num_gops"] >= 2
    dec_raws = []
    def _seg_dec():
        for gi in range(dec_plan["num_gops"]):
            sr = stg_mod.decode_video_neural_to_staging(omni_out, tmp_path / "seg_dec", gop_start=gi, gop_end=gi + 1, decode_audio=(gi == 0), progress_path=prog_p)
            dec_raws.append(Path(sr["frames_path"]))
            yield sr
    out_mp4 = tmp_path / "multi_seg_out.mp4"
    stg_mod.mux_staged_video_to_file(dec_plan, out_mp4, seg_results_iter=_seg_dec())
    assert all(not rp.exists() for rp in dec_raws) and out_mp4.exists()
    v = next(s for s in _ffprobe_json(out_mp4)["streams"] if s["codec_type"] == "video")
    assert v["codec_name"] == "h264" and (int(v["width"]), int(v["height"])) == (128, 192)


def test_zerogpu_async_job_progress_token_refresh_and_honest_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SPACE_ID enables supports_async, refreshes x-ip-token on poll without leaking it, reads progress.json, and index.html has zero fake 95% UI."""
    import threading
    from fastapi.testclient import TestClient
    import omnicodec.server.app as srv
    from omnicodec.container import OmniRoute
    from omnicodec.engine import CompressResult

    monkeypatch.setenv("SPACE_ID", "evan1liu/omnicodec-studio")
    gate, seen_tokens = threading.Event(), []

    def _fake_gpu_compress(req_headers, job_dir, in_path, omni_path, quality, target_kb, route_override, engine, prompt, *, headers_provider=None, progress_cb=None, progress_path=None):
        stg_mod.write_stage_progress(progress_path, 42.0, "Encoding segment 2 · frames 128 / 300")
        gate.wait(timeout=5.0)
        seen_tokens.append((headers_provider() if headers_provider else req_headers).get("x-ip-token"))
        omni_path.write_bytes(b"OMNI" + b"\x00" * 64)
        return CompressResult(in_path, omni_path, "video", OmniRoute.VIDEO_GENERAL, "test", in_path.stat().st_size, 68, 10.0, 0.2, {}, {}), None

    monkeypatch.setattr(srv, "_run_gpu_compress_request", _fake_gpu_compress)
    client = TestClient(srv.app)
    assert client.get("/api/health").json()["supports_async"] is True

    r = client.post("/api/compress_async", files={"file": ("clip.mov", b"\x00" * 2048, "video/quicktime")}, headers={"x-ip-token": "tok_initial"})
    assert r.status_code == 200
    jid = r.json()["job_id"]
    for _ in range(40):
        st = client.get(f"/api/job/{jid}", headers={"x-ip-token": "tok_refreshed_secret"}).json()
        assert "tok_refreshed_secret" not in json.dumps(st) and "_req_headers" not in st
        if st.get("has_exact_pct") and st.get("pct", 0) >= 40:
            assert "128 / 300" in st["stage"]
            break
        import time; time.sleep(0.05)
    else:
        raise AssertionError("Did not observe live progress.json stage update")
    gate.set()
    for _ in range(40):
        st = client.get(f"/api/job/{jid}").json()
        if st["status"] == "done": break
        import time; time.sleep(0.05)
    assert st["status"] == "done" and seen_tokens == ["tok_refreshed_secret"]

    html = (REPO / "omnicodec/server/static/index.html").read_text(encoding="utf-8")
    assert "Almost done" not in html and "Math.min(0.95," not in html
    assert "Waiting for GPU" in html and "fr && fr.rgba" in html

