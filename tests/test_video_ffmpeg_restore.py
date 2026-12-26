"""Regression tests for OmniVideo ffmpeg encoder probing, pipe error handling, and iPhone MOV/HDR restore."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import pytest
import torch

import omnicodec.codecs.video as vid_mod
from omnicodec.codecs.hdr_metadata import probe_video_color_info
from omnicodec.codecs.mp4_hdr_boxes import extract_mp4_hdr_boxes
from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute


@pytest.fixture(autouse=True)
def _force_cpu_and_fresh_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforce CPU-only execution (never MPS) and reset ffmpeg capability cache per test."""
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    vid_mod._clear_ffmpeg_encoder_cache()
    yield
    vid_mod._clear_ffmpeg_encoder_cache()


def _ffprobe_json(path: Path) -> dict[str, Any]:
    return json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)], text=True))


def _make_stub_video_container(
    ew: int, eh: int, n_frames: int = 5, fps: float = 30.0,
    color_meta: dict[str, Any] | None = None, hdr_payload: dict[str, Any] | None = None, with_audio: bool = False,
) -> OmniContainer:
    valids, chunks, resets = ([n_frames - 1], [b"\x00" * 16], [False]) if n_frames > 1 else ([], [], [])
    stub_kf = OmniContainer(header=OmniHeader(route=OmniRoute.IMAGE_PHOTO)).to_bytes()
    packed = msgpack.packb({"gops": [{"i_frame": stub_kf, "chunks": chunks, "valids": valids, "resets": resets}], "ew": ew, "eh": eh, "qp": 28, "num_frames": n_frames}, use_bin_type=True)
    cm = color_meta or {"pix_fmt": "yuv420p", "codec_name": "h264", "color_range": "tv", "color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709", "is_hdr": False, "is_dovi": False}
    hdr = OmniHeader(
        route=OmniRoute.VIDEO_GENERAL, quality=32, width=ew, height=eh, fps=fps,
        duration_ms=int(round((n_frames / max(1.0, fps)) * 1000.0)), original_size_bytes=100_000, original_format="mov",
        model_id="omni-video-dcvc-uf-htl", extra={"codec": "omni_video_dcvc_uf", "model_sha8": "testsha8", "encoded_size": [ew, eh], "num_frames": n_frames, "color_meta": cm},
    )
    c = OmniContainer(header=hdr)
    c.add_chunk(ChunkType.VIDEO_BASE_STREAM, packed, compress=False)
    if with_audio:
        c.add_chunk(ChunkType.VIDEO_AUDIO_STREAM, OmniContainer(header=OmniHeader(route=OmniRoute.AUDIO_MUSIC)).to_bytes(), compress=False)
    if hdr_payload is not None:
        c.add_chunk(ChunkType.VIDEO_HDR_METADATA, msgpack.packb(hdr_payload, use_bin_type=True), compress=True)
    return c


class _StubDCVCModel(torch.nn.Module):
    def __init__(self, ew: int, eh: int, n_out: int = 4) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.ew, self.eh, self.n_out = ew, eh, n_out

    def set_keyframe_rgb(self, kf: torch.Tensor) -> None:
        self._kf = kf

    def prefetch_rans_chunk_batch(self, blobs: list[bytes], r_pool: Any = None) -> list[None]:
        return [None for _ in blobs]

    def decompress_chunk_batch(self, blobs: list[bytes], **kwargs: Any) -> torch.Tensor:
        out = torch.zeros(len(blobs), self.n_out, 3, self.eh, self.ew, dtype=torch.float32)
        for fi in range(self.n_out):
            out[:, fi, 0], out[:, fi, 1], out[:, fi, 2] = 0.2 + 0.15 * fi, 0.4, 0.7 - 0.1 * fi
        return out

    def decompress_chunk(self, blob: bytes, **kwargs: Any) -> list[torch.Tensor]:
        t = self.decompress_chunk_batch([blob])[0]
        return [t[i : i + 1] for i in range(t.shape[0])]


def _patch_stub_decode(monkeypatch: pytest.MonkeyPatch, ew: int, eh: int, n_out: int = 4) -> None:
    from PIL import Image
    stub = _StubDCVCModel(ew, eh, n_out=n_out).eval()
    monkeypatch.setattr(vid_mod, "_get_video_dcvc_uf_model", lambda target_sha8=None: (stub, "testsha8"))
    monkeypatch.setattr(vid_mod, "decode_video_keyframes_batch", lambda i_frames, r_pool=None, quantize_u8=True: torch.full((len(i_frames), 3, eh, ew), 0.5, dtype=torch.float32))
    monkeypatch.setattr(vid_mod, "decode_photo_image", lambda _c: (Image.new("RGB", (ew, eh), (128, 128, 128)), {}))
    monkeypatch.setattr(vid_mod, "decode_audio_container", lambda _c: (np.zeros((24000, 2), dtype=np.float32), 48000))


def test_sanitize_fps_and_audio_stream_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    assert vid_mod._sanitize_fps(30.0) == 30.0
    assert vid_mod._sanitize_fps(0.0, default=24.0) == 24.0
    assert vid_mod._sanitize_fps(float("nan"), default=24.0) == 24.0
    assert vid_mod._sanitize_fps(90000.0) == 240.0
    assert math.isclose(vid_mod._sanitize_fps("29.97"), 29.97)
    monkeypatch.setattr(vid_mod, "probe_video", lambda _p: {"streams": [
        {"index": 0, "codec_type": "video", "codec_name": "hevc"},
        {"index": 1, "codec_type": "audio", "codec_name": None, "codec_tag_string": "apac", "channels": 4},
        {"index": 2, "codec_type": "audio", "codec_name": "aac", "codec_tag_string": "mp4a", "channels": 2},
    ]})
    assert vid_mod._first_decodable_audio_stream_index(Path("iphone.mov")) == 2
    monkeypatch.setattr(vid_mod, "probe_video", lambda _p: {"streams": [
        {"index": 0, "codec_type": "video", "codec_name": "hevc"},
        {"index": 1, "codec_type": "audio", "codec_name": None, "codec_tag_string": "apac", "channels": 4},
    ]})
    assert vid_mod._first_decodable_audio_stream_index(Path("apac_only.mov")) is None


def test_zerogpu_missing_libnvidia_encode_falls_back_to_software(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduce exact HF ZeroGPU bug: `ffmpeg -encoders` lists nvenc, but runtime fails loading libnvidia-encode.so.1."""
    real_run = subprocess.run
    def _fake_co(cmd: list[str], *a: Any, **kw: Any) -> str:
        if "-encoders" in cmd:
            return " V..... h264_nvenc\n V..... hevc_nvenc\n V..... libx264\n V..... libx265\n"
        return "Supported pixel formats: yuv420p yuv420p10le nv12 p010le\n"
    def _fake_run(cmd: list[str], *a: Any, **kw: Any) -> subprocess.CompletedProcess:
        if isinstance(cmd, list) and "-c:v" in cmd and cmd[cmd.index("-c:v") + 1].endswith("_nvenc"):
            return subprocess.CompletedProcess(cmd, 1, b"", b"[h264_nvenc] Cannot load libnvidia-encode.so.1\n")
        return real_run(cmd, *a, **kw)
    monkeypatch.setattr(subprocess, "check_output", _fake_co)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    assert vid_mod._select_ffmpeg_video_encoder(is_hdr=False, use_cuda=True, width=1080, height=1920) == ("libx264", "yuv420p", None)
    assert vid_mod._select_ffmpeg_video_encoder(is_hdr=True, use_cuda=True, width=1080, height=1920) == ("libx265", "yuv420p10le", None)


def test_hdr_libx265_8bit_only_and_missing_libx265_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, *a, **kw: " V..... libx265\n V..... libx264\n" if "-encoders" in cmd else "Supported pixel formats: yuv420p yuv422p\n")
    monkeypatch.setattr(subprocess, "run", lambda cmd, *a, **kw: subprocess.CompletedProcess(cmd, 0, b"", b""))
    assert vid_mod._select_ffmpeg_video_encoder(is_hdr=True, use_cuda=False, width=1080, height=1920) == ("libx265", "yuv420p", None)
    vid_mod._clear_ffmpeg_encoder_cache()
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, *a, **kw: " V..... libx264\n" if "-encoders" in cmd else "Supported pixel formats: yuv420p\n")
    sel_enc, sel_pf, sel_dir = vid_mod._select_ffmpeg_video_encoder(is_hdr=True, use_cuda=False, width=1080, height=1920)
    assert (sel_enc, sel_pf, sel_dir) == ("libx264", "yuv420p", None)
    args = vid_mod._build_ffmpeg_video_out_args({"is_hdr": True, "color_space": "bt2020nc", "color_primaries": "bt2020", "color_transfer": "arib-std-b67"}, raw_hevc_inject=True, selected_encoder=sel_enc, out_pix_fmt=sel_pf)
    assert args[args.index("-c:v") + 1] == "libx264" and "hvc1" not in args and "-x265-params" not in args


def test_ffmpeg_frame_pipe_no_deadlock_and_captures_stderr(tmp_path: Path) -> None:
    cmd = [sys.executable, "-c", "import sys; sys.stderr.write('Cannot load libnvidia-encode.so.1\\n'); sys.exit(1)"]
    pipe = vid_mod._FFmpegFramePipe(cmd, tmp_path / "err.log", async_write=True)
    t0, aborted = time.monotonic(), False
    try:
        for _ in range(150):
            pipe.write(b"\x00" * 65536)
            time.sleep(0.005)
    except RuntimeError as exc:
        assert str(exc) == "__ffmpeg_pipe_abort__"
        aborted = True
    finally:
        rc, stderr_txt = pipe.close(aborted=aborted)
    assert time.monotonic() - t0 < 4.0 and rc == 1 and "Cannot load libnvidia-encode.so.1" in stderr_txt


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe required")
def test_decode_video_container_runtime_nvenc_failure_auto_retries_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ew, eh = 192, 320
    _patch_stub_decode(monkeypatch, ew, eh, n_out=4)
    c = _make_stub_video_container(ew, eh, n_frames=5, fps=30.0, with_audio=True)
    calls, real_select, real_popen = [], vid_mod._select_ffmpeg_video_encoder, subprocess.Popen
    def _mock_select(is_hdr: bool, use_cuda: bool, width: int, height: int) -> tuple[str, str, str | None]:
        calls.append(use_cuda)
        return ("h264_nvenc", "nv12", None) if len(calls) == 1 else real_select(is_hdr, False, width, height)
    def _mock_popen(cmd: list[str], *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, list) and "h264_nvenc" in cmd:
            return real_popen([sys.executable, "-c", "import sys; sys.stderr.write('[h264_nvenc] Cannot load libnvidia-encode.so.1\\n'); sys.exit(1)"], *a, **kw)
        return real_popen(cmd, *a, **kw)
    monkeypatch.setattr(vid_mod, "_select_ffmpeg_video_encoder", _mock_select)
    monkeypatch.setattr(subprocess, "Popen", _mock_popen)
    out_mp4 = tmp_path / "restored_sdr.mp4"
    vid_mod.decode_video_container(c, out_mp4)
    info = _ffprobe_json(out_mp4)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert len(calls) == 2 and calls[1] is False and v["codec_name"] == "h264" and (int(v["width"]), int(v["height"])) == (ew, eh) and a["codec_name"] == "aac"


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe required")
def test_iphone_hdr_hlg_dovi_portrait_restore_and_gop_segment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ew, eh = 192, 320
    _patch_stub_decode(monkeypatch, ew, eh, n_out=4)
    hdr_payload = {"v": 1, "stsd_boxes": {"dvvC": bytes([1, 0, 0x10, 0x16, 0x20] + [0] * 19), "amve": bytes([0, 0, 0, 16, 0x3D, 0x13, 0x40, 0x42])}, "prefix_seis": [], "dovi_rpus": [bytes([0x7C, 0x01, 0x19, 0x08, 0x09, 0x00, 0x80])] * 5, "hdr10p_seis": []}
    cm_hdr = {"pix_fmt": "yuv420p10le", "codec_name": "hevc", "color_range": "tv", "color_space": "bt2020nc", "color_primaries": "bt2020", "color_transfer": "arib-std-b67", "is_hdr": True, "is_dovi": True}
    c = _make_stub_video_container(ew, eh, n_frames=5, fps=30.0, color_meta=cm_hdr, hdr_payload=hdr_payload, with_audio=True)
    out_hdr = tmp_path / "iphone_hdr_restored.mp4"
    vid_mod.decode_video_container(c, out_hdr)
    info = _ffprobe_json(out_hdr)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert v["codec_name"] == "hevc" and v.get("codec_tag_string") == "hvc1" and (int(v["width"]), int(v["height"])) == (ew, eh)
    assert (v.get("color_space"), v.get("color_primaries"), v.get("color_transfer")) == ("bt2020nc", "bt2020", "arib-std-b67") and a["codec_name"] == "aac"
    boxes, _, _ = extract_mp4_hdr_boxes(out_hdr)
    assert "dvvC" in boxes and "amve" in boxes
    for ext, fmt in (("mp4", "mp4"), ("ts", "ts")):
        seg = tmp_path / f"seg0.{ext}"
        vid_mod.decode_video_gop_segment(c, 0, seg, fmt=fmt, include_audio=False)
        assert seg.exists() and seg.stat().st_size > 500


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe required")
def test_odd_dims_silent_sdr_and_invalid_color_tags_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ew, eh = 131, 195
    _patch_stub_decode(monkeypatch, ew, eh, n_out=4)
    cm_bad = {"pix_fmt": "yuv420p", "codec_name": "h264", "color_range": "unknown", "color_space": "reserved", "color_primaries": "reserved", "color_transfer": "unknown", "is_hdr": False}
    c = _make_stub_video_container(ew, eh, n_frames=5, fps=0.0, color_meta=cm_bad, with_audio=False)
    out_mp4 = tmp_path / "odd_silent.mp4"
    vid_mod.decode_video_container(c, out_mp4)
    v = next(s for s in _ffprobe_json(out_mp4)["streams"] if s["codec_type"] == "video")
    assert v["codec_name"] == "h264" and (int(v["width"]), int(v["height"])) == (130, 194) and probe_video_color_info(out_mp4)["color_space"] == "bt709"


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe required")
def test_real_cpu_synthetic_hlg_portrait_mov_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real CPU-only encode_video_dcvc_uf -> decode_video_container roundtrip on a synthetic portrait HLG MOV (no MPS)."""
    from PIL import Image
    from omnicodec.neural.video_dcvc_uf import OmniVideoDCVCUF
    src_mov = tmp_path / "synth_hlg_portrait.mov"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x192:rate=24:duration=0.45",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.45",
        "-c:v", "libx265", "-preset", "ultrafast", "-crf", "20", "-x265-params", "log-level=error",
        "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1", "-color_range", "tv",
        "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "arib-std-b67",
        "-c:a", "aac", "-ac", "2", "-ar", "48000", "-shortest", str(src_mov),
    ], check=True)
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
    monkeypatch.setattr(vid_mod, "_extract_and_compress_audio", lambda p, q, fs=False: None)
    cont, _ = vid_mod.encode_video_dcvc_uf(src_mov, quality=40)
    assert cont.header.extra["color_meta"]["is_hdr"] is True
    out_mp4 = tmp_path / "synth_hlg_restored.mp4"
    vid_mod.decode_video_container(cont, out_mp4)
    v = next(s for s in _ffprobe_json(out_mp4)["streams"] if s["codec_type"] == "video")
    assert v["codec_name"] == "hevc" and (int(v["width"]), int(v["height"])) == (128, 192)
    assert (v.get("color_space"), v.get("color_primaries"), v.get("color_transfer")) == ("bt2020nc", "bt2020", "arib-std-b67")
