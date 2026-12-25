"""Automated Bitter-Lesson, Zero-Legacy & 2026 Frontier Architecture Invariant Tests.

Verifies permanently that:
  1. Zero non-generalizable short-fix detectors/routers exist in `omnicodec/`.
  2. Zero legacy V4 neural files or silent classical AV1 / V4 fallbacks remain (`R168`).
  3. Training code contains zero cherry-picked language or synthetic edge-case patches (`R188`).
  4. Active 2026 frontier modules (`OmniImage-V5.5`, `OmniAudio-V7`, `OmniVideo-V5.4`) satisfy
     zero-drift Rust rANS and default `refiner=None` invariants.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def test_zero_short_fix_guards_in_codec_source() -> None:
    forbidden = [
        "detect_qr_and_barcode_boxes",
        "detect_exact_pixel_art",
        "detect_illusion_or_moire",
        "detect_starfield_night_sky",
        "detect_geometric_vector_image",
        "detect_tonal_or_transient_guard",
        "_detect_video_chaos_or_illusion",
        "_encode_av1_stream",
    ]
    for py_path in (REPO / "omnicodec").rglob("*.py"):
        src = py_path.read_text(encoding="utf-8", errors="ignore")
        for sym in forbidden:
            assert sym not in src, f"Forbidden symbol '{sym}' found in {py_path}"


def test_open_world_training_has_no_cherry_picked_patches() -> None:
    img_src = (REPO / "training" / "train_pulse_e2e_human.py").read_text(encoding="utf-8")
    ds_path = REPO / "training" / "datasets_open_world.py"
    combined = img_src + (ds_path.read_text(encoding="utf-8") if ds_path.exists() else "")
    assert "_build_universal_micro_stress_crops" not in combined
    assert "ml_train" not in combined
    assert "edge_hard_crops" not in combined


def test_zero_legacy_v4_files_and_no_silent_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify legacy V4 neural files are deleted and missing weights raise explicit errors (no silent fallbacks)."""
    for dead in ("image_dcvc_uf.py", "vision_qwen4.py", "entropy.py"):
        assert not (REPO / "omnicodec" / "neural" / dead).exists(), f"Dead legacy file {dead} must stay removed"

    import omnicodec.codecs.image_photo as ip_mod
    import omnicodec.codecs.video as vid_mod

    monkeypatch.setattr(ip_mod, "_load_v5_image_codec", lambda: (None, ""))
    with pytest.raises(RuntimeError, match="omni_image_v5_pulse"):
        ip_mod.encode_photo_image(Image.new("RGB", (64, 64), (10, 20, 30)))

    monkeypatch.setattr(vid_mod, "_get_video_dcvc_uf_model", lambda target_sha8=None: (None, ""))
    fake_mp4 = tmp_path / "dummy.mp4"
    fake_mp4.write_bytes(b"")
    with pytest.raises(RuntimeError, match="omni_video_dcvc_uf"):
        vid_mod.encode_video_file(fake_mp4)

    monkeypatch.delenv("OMNI_VIDEO_REFINER", raising=False)
    assert vid_mod._get_video_v5_refiner() is None, "Video refiner MUST be disabled by default to match benchmarked V5.4"


def test_omni_audio_v7_prior_and_48k_stereo_spec() -> None:
    from omnicodec.neural.audio_v7_codec import OUT_SR
    from omnicodec.neural.audio_v7_prior import BiHierAudioPriorV7, TOTAL_BOOKS, VOCAB_SIZE

    assert OUT_SR == 48000
    assert TOTAL_BOOKS == 18 and VOCAB_SIZE == 1024
    pred = BiHierAudioPriorV7(d_model=64, n_layers=1, n_heads=2).eval()
    t_len = 12
    codes = np.random.default_rng(7).integers(0, VOCAB_SIZE, size=(TOTAL_BOOKS, t_len), dtype=np.int64)
    nq_m = np.full(t_len, 4, dtype=np.int64)
    nq_s = np.full(t_len, 2, dtype=np.int64)
    blob = pred.compress_codes(codes, nq_m, nq_s, torch.device("cpu"))
    dec_codes, dec_m, dec_s = pred.decompress_codes(blob, torch.device("cpu"))
    mask = pred.build_active_mask(nq_m, nq_s)
    assert np.array_equal(dec_m, nq_m) and np.array_equal(dec_s, nq_s)
    assert np.array_equal(codes[mask], dec_codes[mask])


def test_security_internal_endpoints_and_cloudflare_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json, shutil, subprocess
    from fastapi.testclient import TestClient
    from omnicodec.server.app import app as studio_app

    monkeypatch.chdir(tmp_path)
    c = TestClient(studio_app)
    for var in ("SPACE_ID", "OMNI_PUBLIC_UI", "OMNI_INTERNAL_TOKEN"): monkeypatch.delenv(var, raising=False)
    for ep, kw in (("/api/internal/training_status", {"json": {"s": 1}}), ("/api/internal/sync_checkpoint", {"files": {"file": ("omni_x.pt", b"1")}, "data": {"filename": "omni_x.pt"}}),
                   ("/api/internal/chunk_upload/u1", {"content": b"x"}), ("/api/internal/compress_uploaded", {"json": {"upload_id": "u1"}})):
        assert c.post(ep, **kw).status_code == 403
    monkeypatch.setenv("OMNI_INTERNAL_TOKEN", "tok123")
    ok_h = {"Authorization": "Bearer tok123"}
    assert c.post("/api/internal/training_status", json={"s": 1}, headers={"Authorization": "Bearer bad"}).status_code == 403
    assert c.post("/api/internal/training_status", json={"s": 1}, headers={**ok_h, "X-Forwarded-For": "203.0.113.5"}).status_code == 403
    for pub_k, pub_v in (("SPACE_ID", "evan1liu/omnicodec-studio"), ("OMNI_PUBLIC_UI", "1")):
        monkeypatch.setenv(pub_k, pub_v)
        assert c.post("/api/internal/training_status", json={"s": 1}, headers=ok_h).status_code == 403
        assert c.post("/api/internal/sync_checkpoint", files={"file": ("omni_x.pt", b"1")}, data={"filename": "omni_x.pt"}, headers=ok_h).status_code == 403
        assert c.post("/api/presets", json={"presets": {}}).status_code == 403
        monkeypatch.delenv(pub_k, raising=False)
    assert c.post("/api/internal/training_status", json={"s": 1}, headers=ok_h).status_code == 200
    assert c.post("/api/internal/sync_checkpoint", files={"file": ("omni_x.metrics.json", b"{}")}, data={"filename": "omni_x.metrics.json"}, headers={"X-Omni-Internal-Token": "tok123"}).status_code == 200

    if shutil.which("node"):
        js = (f'import w from {json.dumps((REPO / "deploy/cloudflare/worker.js").as_uri())};'
              'const s=new Map(), e={OMNI_BACKEND_URL:"https://x.invalid",EVAL_KV:{get:async k=>s.get(k)??null,put:async(k,v)=>s.set(k,v)}};'
              'const r1=(await w.fetch(new Request("https://omnicodec.org/api/internal/sync_checkpoint",{method:"POST"}),e)).status;'
              'const r2=(await w.fetch(new Request("https://omnicodec.org/api/eval/submit",{method:"POST",headers:{Origin:"https://evil.example"},body:"{}"}),e)).status;'
              'const r3=(await w.fetch(new Request("https://omnicodec.org/api/eval/submit",{method:"POST",headers:{Origin:"https://omnicodec.org"},body:JSON.stringify({p:"x".repeat(17000)})}),e)).status;'
              'let r4,r61; for(let i=0;i<61;i++){const q=(await w.fetch(new Request("https://omnicodec.org/api/eval/submit",{method:"POST",headers:{Origin:"https://omnicodec.org","CF-Connecting-IP":"198.51.100.7"},body:"{}"}),e)).status; if(i===0)r4=q; if(i===60)r61=q;}'
              'console.log(JSON.stringify([r1,r2,r3,r4,r61]));')
        assert json.loads(subprocess.check_output(["node", "--input-type=module", "-e", js], text=True)) == [403, 403, 413, 200, 429]


def test_container_bounds_zstd_bombs_cli_presets_and_spec_compliance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io, json, struct, sys, wave, zlib, msgpack, zstandard as zstd
    from typer.testing import CliRunner
    from omnicodec import cli as cli_mod, container as cont_mod
    from omnicodec.codecs import image_photo as ip_mod
    from omnicodec.container import ChunkCompression, ChunkType, OmniContainer, OmniHeader, OmniRoute
    from omnicodec.neural import audio_v7_prior as p_mod
    from omnicodec.presets import PRESETS

    sys.path.insert(0, str(REPO / "adapters/native_player"))
    import decode_standalone as ds
    crc_frame = lambda b: b + struct.pack(">I", zlib.crc32(b) & 0xFFFFFFFF)
    hdr_z = zstd.ZstdCompressor().compress(msgpack.packb(OmniHeader(route=OmniRoute.IMAGE_PHOTO).to_dict(), use_bin_type=True))

    # 1. Oversized/truncated header & chunk lengths + Zstd bombs (known & streaming) rejected cleanly
    for bad in (crc_frame(b"OMNI" + struct.pack(">BBBI", 1, 0, 12, 99999) + b"tiny"),
                crc_frame(b"OMNI" + struct.pack(">BBBI", 1, 0, 12, len(hdr_z)) + hdr_z + struct.pack(">HBBI", 1, 1, 0, 50000) + b"x")):
        with pytest.raises(ValueError): OmniContainer.from_bytes(bad)
        with pytest.raises(ValueError): ds.parse_omni_bytes(bad)
    monkeypatch.setattr(cont_mod, "MAX_CHUNK_BYTES", 1024); monkeypatch.setattr(ds, "MAX_CHUNK_BYTES", 1024)
    buf = io.BytesIO()
    with zstd.ZstdCompressor().stream_writer(buf, closefd=False) as sw: sw.write(b"\x00" * 4096)
    for bomb in (zstd.ZstdCompressor().compress(b"\x00" * 4096), buf.getvalue()):
        raw = crc_frame(b"OMNI" + struct.pack(">BBBI", 1, 0, 12, len(hdr_z)) + hdr_z + struct.pack(">HBBI", 1, int(ChunkType.BASE_SCAFFOLD), int(ChunkCompression.ZSTD), len(bomb)) + bomb)
        with pytest.raises(ValueError): OmniContainer.from_bytes(raw)
        with pytest.raises(ValueError): ds.parse_omni_bytes(raw)

    # 2. Standalone alpha & mono WAV, image_photo error propagation, PG01 fallback warning
    ab = io.BytesIO(); Image.new("L", (16, 16), 90).save(ab, format="PNG")
    assert ds.restore_alpha_image(Image.new("RGB", (16, 16)), ab.getvalue()).getpixel((0, 0))[3] == 90
    wp = tmp_path / "m.wav"; ds.write_wav_16bit(wp, np.zeros((2, 480), dtype=np.float32), 48000, channels=1)
    with wave.open(str(wp), "rb") as wf: assert wf.getnchannels() == 1
    fb = tmp_path / "b"; fb.mkdir(); (fb / "model.pt").write_bytes(b"x"); (fb / "entropy_control_int.pt").write_bytes(b"x")
    ip_mod.clear_image_codec_cache(); monkeypatch.setattr(ip_mod, "_find_image_v5_bundle", lambda: fb)
    monkeypatch.setattr(ip_mod, "ensure_pulse_importable", lambda: (_ for _ in ()).throw(RuntimeError("boom_loader")))
    with pytest.raises(RuntimeError, match="boom_loader"): ip_mod._load_v5_image_codec()
    ip_mod.clear_image_codec_cache()
    monkeypatch.setattr(p_mod, "PG_ABS_MARGIN", 0.6)
    with pytest.warns(RuntimeWarning, match="PG01"):
        ph = p_mod.BiHierAudioPriorV7._find_guard_phases(np.full((4, 16), 1.0 / 16.0, dtype=np.float64))
    assert ph.shape == (1,) and ph.dtype == np.uint8

    # 3. CLI --preset, dead flag removal, Tauri MIME, pulse_rans v5, deploy pins, QuickLook UTI, ESC-50 guard
    img_p, aud_p, vid_p = tmp_path / "a.png", tmp_path / "a.wav", tmp_path / "a.mp4"
    Image.new("RGB", (64, 64)).save(img_p); aud_p.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt "); vid_p.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")
    assert (cli_mod.resolve_cli_quality(img_p), cli_mod.resolve_cli_quality(aud_p), cli_mod.resolve_cli_quality(vid_p)) == (42, 32, 32)
    assert cli_mod.resolve_cli_quality(img_p, preset="compact") == PRESETS["compact"]["image"] and cli_mod.resolve_cli_quality(aud_p, preset="high") == PRESETS["high"]["audio"]
    ch, dh = CliRunner().invoke(cli_mod.app, ["compress", "--help"]).output, CliRunner().invoke(cli_mod.app, ["decompress", "--help"]).output
    assert "--preset" in ch and all(f not in ch and f not in dh for f in ("--target-kb", "--no-roi", "--engine", "--scale", "--neural-video"))
    assert json.loads((REPO / "apps/omni_player/src-tauri/tauri.conf.json").read_text())["bundle"]["fileAssociations"][0]["mimeType"] == "application/vnd.omnicodec.omni"
    for p in (REPO / "web_player/pulse_rans.js", REPO / "apps/omni_player/dist-web/decoder/pulse_rans.js"):
        assert "pure_neural_v5: true" in p.read_text() and "pure_neural_v4" not in p.read_text()
    assert "@main" in (REPO / "deploy/hf_space/requirements.txt").read_text() and "build-essential" in (REPO / "deploy/Dockerfile").read_text()
    hf = (REPO / "deploy/hf_space/app.py").read_text(); assert "omni_image_v4_dcvc.pt" not in hf and "omni_video_v5_refiner_s2.pt" not in hf
    assert 'tag == "esc50" and int(ex.get("fold", 0)) == 5' in (REPO / "training/audio_v7_data.py").read_text()
    ql = (REPO / "adapters/macos_quicklook/OmniQuickLookExtension.swift").read_text()
    assert 'exportedAs: "org.omnicodec.omni"' in ql and "dev.omnicodec.omni" not in ql and all(k in ql for k in ("media_type", "route_name", "file_bytes", "crc32", "chunk_meta"))


def test_social_embed_cards_and_favicons_on_all_public_pages() -> None:
    """Every public omnicodec.org HTML route must ship X/Twitter + Open Graph cards and valid assets."""
    static = REPO / "omnicodec" / "server" / "static"
    og_png = static / "og-card.png"
    assert og_png.exists() and og_png.stat().st_size < 5 * 1024 * 1024
    with Image.open(og_png) as im:
        assert im.size == (1200, 630)
    assert (static / "favicon.ico").exists() and (static / "favicon.png").exists()
    assert "Allow: /" in (static / "robots.txt").read_text(encoding="utf-8")

    required_tags = (
        'name="twitter:card" content="summary_large_image"',
        'property="og:image" content="https://omnicodec.org/og-card.png"',
        'name="twitter:image" content="https://omnicodec.org/og-card.png"',
        'property="og:title"',
        'property="og:description"',
        'name="twitter:title"',
        'name="twitter:description"',
        'rel="icon"',
    )
    for rel in ("landing.html", "blind_eval.html", "mushra.html", "player.html", "index.html"):
        html = (static / rel).read_text(encoding="utf-8")
        for tag in required_tags:
            assert tag in html, f"Missing {tag} in {rel}"

    worker_js = (REPO / "deploy" / "cloudflare" / "worker.js").read_text(encoding="utf-8")
    for tag in required_tags:
        assert tag in worker_js, f"Missing {tag} in /paper HTML inside deploy/cloudflare/worker.js"
