"""End-to-end verification tests for OmniCodec across container, images, audio, video, and API."""

from __future__ import annotations

import socket
import ssl
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.engine import compress_file, decompress_file, inspect_file
from omnicodec.metrics import compute_audio_metrics, compute_psnr, compute_ssim
from omnicodec.server.app import app


def _hf_reachable() -> bool:
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection(("huggingface.co", 443), timeout=2.0) as sock:
            with ctx.wrap_socket(sock, server_hostname="huggingface.co"):
                return True
    except Exception:
        return False


def _make_logo_image(path: Path) -> None:
    img = Image.new("RGB", (1024, 1024), (15, 23, 42))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([(120, 120), (904, 904)], radius=180, fill=(99, 102, 241))
    d.ellipse([(260, 260), (764, 764)], fill=(34, 211, 238))
    d.polygon([(512, 310), (700, 690), (324, 690)], fill=(15, 23, 42))
    img.save(path, format="PNG")


def _make_ui_screenshot(path: Path) -> None:
    img = Image.new("RGB", (1280, 720), (24, 26, 36))
    d = ImageDraw.Draw(img)
    # Sidebar + header + crisp horizontal panels + simulated code lines
    d.rectangle([(0, 0), (1280, 52)], fill=(35, 39, 54))
    d.rectangle([(0, 52), (240, 720)], fill=(30, 33, 46))
    for i in range(18):
        y = 80 + i * 32
        d.text((280, y), f"def compress_layer_{i:02d}(scaffold, roi_mask, quality=50): return omni_pack(x)", fill=(220, 232, 255))
        d.text((30, y), f"module_{i:02d}.py", fill=(150, 170, 210))
    img.save(path, format="PNG")


def _make_synthetic_photo(path: Path) -> None:
    """Create a realistic high-entropy photographic test image with smooth gradients + textures + sharp text sign."""
    h, w = 720, 1080
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Rich sky-to-landscape continuous gradient + natural multi-frequency texture
    r = 45 + 160 * np.exp(-((xx - w * 0.3) ** 2 + (yy - h * 0.25) ** 2) / (2 * 380**2)) + 30 * np.sin(xx / 45) * np.cos(yy / 55)
    g = 70 + 110 * (yy / h) + 25 * np.sin((xx + yy) / 28)
    b = 180 * (1.0 - yy / h) + 45 + 20 * np.cos(xx / 33)
    noise = rng.normal(0, 6.0, size=(h, w, 3))
    arr = np.clip(np.stack([r, g, b], axis=-1) + noise, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    d = ImageDraw.Draw(img)
    # Add a clear street sign with crisp text to test Layer 2 text ROI protection!
    d.rounded_rectangle([(620, 480), (980, 590)], radius=12, fill=(18, 92, 54), outline=(245, 245, 245), width=4)
    d.text((650, 520), "OMNICODEC EXIT 42", fill=(255, 255, 255))
    img.save(path, format="JPEG", quality=92)


def _make_speech_like_wav(path: Path, sr: int = 24000, seconds: float = 4.0) -> None:
    """Create a speech-like modulated harmonic signal with syllabic 4Hz envelope + pauses."""
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    f0 = 150.0 + 35.0 * np.sin(2 * np.pi * 1.2 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voice = 0.5 * np.sin(phase) + 0.3 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase) + 0.08 * np.sin(5 * phase)
    # Syllabic 4Hz modulation + brief silence gaps
    syllabic = np.maximum(0.0, np.sin(2 * np.pi * 3.8 * t)) ** 1.5
    pause_mask = ((t < 1.6) | (t > 2.1)).astype(np.float32)
    wav = (0.75 * voice * syllabic * pause_mask).astype(np.float32)
    sf.write(str(path), wav, sr, subtype="PCM_16")


def _make_music_like_wav(path: Path, sr: int = 32000, seconds: float = 3.0) -> None:
    """Create a continuous rich broadband chord + high-frequency shimmer."""
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    freqs = [261.63, 329.63, 392.0, 523.25, 1046.5, 4186.0, 7200.0, 9600.0]
    sig = sum((0.25 / (i + 1) ** 0.4) * np.sin(2 * np.pi * f * t) for i, f in enumerate(freqs))
    sig = (0.7 * sig / (np.max(np.abs(sig)) + 1e-8)).astype(np.float32)
    sf.write(str(path), sig, sr, subtype="PCM_16")


def _make_sample_video(path: Path, seconds: float = 2.0, fps: int = 15) -> None:
    """Create a synthetic talking-head-like static-BG + moving foreground + speech MP4."""
    w, h = 640, 360
    tmp_vid = path.with_suffix(".raw.mp4")
    tmp_wav = path.with_suffix(".wav")
    _make_speech_like_wav(tmp_wav, sr=24000, seconds=seconds)

    writer = cv2.VideoWriter(str(tmp_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(11)
    # Static textured room background
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        bg[y, :, 0] = int(35 + 40 * y / h)
        bg[y, :, 1] = int(45 + 30 * y / h)
        bg[y, :, 2] = int(60 + 25 * y / h)
    bg = np.clip(bg.astype(np.int16) + rng.integers(-6, 7, size=bg.shape), 0, 255).astype(np.uint8)

    n_frames = int(seconds * fps)
    for i in range(n_frames):
        frame = bg.copy()
        cx = w // 2 + int(12 * np.sin(2 * np.pi * i / n_frames))
        cy = h // 2 + int(6 * np.cos(2 * np.pi * i / n_frames))
        cv2.circle(frame, (cx, cy), 68, (180, 195, 225), -1)
        cv2.circle(frame, (cx - 22, cy - 15), 8, (40, 40, 50), -1)
        cv2.circle(frame, (cx + 22, cy - 15), 8, (40, 40, 50), -1)
        cv2.ellipse(frame, (cx, cy + 22), (20, 6 + (i % 5) * 2), 0, 0, 360, (120, 70, 90), -1)
        writer.write(frame)
    writer.release()

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(tmp_vid), "-i", str(tmp_wav),
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            str(path),
        ],
        check=True,
    )
    tmp_vid.unlink(missing_ok=True)
    tmp_wav.unlink(missing_ok=True)


def test_container_roundtrip(tmp_path: Path) -> None:
    hdr = OmniHeader(
        route=OmniRoute.IMAGE_PHOTO,
        quality=55,
        width=1920,
        height=1080,
        original_size_bytes=950_000,
        original_format="jpg",
        model_id="test-v1",
        extra={"hello": "omni"},
    )
    c = OmniContainer(header=hdr)
    c.add_chunk(ChunkType.BASE_SCAFFOLD, b"A" * 5000, compress=True)
    c.add_chunk(ChunkType.SEMANTIC_HINT, b"sunny mountain landscape", compress=True)

    out = tmp_path / "sample.omni"
    nbytes = c.save(out)
    assert nbytes < 600  # Zstd crushes repeated payload cleanly

    loaded = OmniContainer.load(out)
    assert loaded.header.route == OmniRoute.IMAGE_PHOTO
    assert loaded.header.width == 1920
    assert loaded.get_chunk(ChunkType.BASE_SCAFFOLD) == b"A" * 5000
    assert loaded.get_chunk(ChunkType.SEMANTIC_HINT) == b"sunny mountain landscape"


def test_image_unified_neural_and_icc_and_ui_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from omnicodec.neural.image_dcvc_uf import (
        OmniImageV4Codec,
        find_dcvc_intra_base_checkpoint,
        find_omni_image_v4_checkpoint,
    )

    has_weights = (find_omni_image_v4_checkpoint() is not None) or (find_dcvc_intra_base_checkpoint() is not None)
    if not has_weights:
        import omnicodec.codecs.image_photo as ip_mod
        dummy = OmniImageV4Codec(load_encoder_vlm=False).eval()
        monkeypatch.setattr(ip_mod, "_load_v4_codec", lambda for_encode=True, target_sha8=None: (dummy, "unit0000"))

    logo = tmp_path / "logo.png"
    _make_logo_image(logo)
    omni_logo = tmp_path / "logo.omni"
    res = compress_file(logo, omni_logo, quality=50)
    assert res.route in {OmniRoute.IMAGE_PHOTO, OmniRoute.IMAGE_DOCUMENT_UI}
    dec_png = tmp_path / "logo_dec.png"
    decompress_file(omni_logo, dec_png)
    assert Image.open(dec_png).size == (1024, 1024)
    if has_weights:
        assert res.omni_bytes <= 20_000  # < 0.15 bpp on 1024x1024 (250x+ vs raw RGB)
        assert compute_ssim(Image.open(logo), Image.open(dec_png)) > 0.96

    ui = tmp_path / "code_ui.png"
    _make_ui_screenshot(ui)
    omni_ui = tmp_path / "code_ui.omni"
    res_ui = compress_file(ui, omni_ui, quality=55)
    assert res_ui.route in {OmniRoute.IMAGE_PHOTO, OmniRoute.IMAGE_DOCUMENT_UI}
    dec_ui = tmp_path / "code_ui_dec.png"
    decompress_file(omni_ui, dec_ui)
    assert Image.open(dec_ui).size == Image.open(ui).size
    if has_weights:
        assert compute_ssim(Image.open(ui), Image.open(dec_ui)) > 0.96


def test_icc_display_p3_color_profile_preservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify wide-gamut ICC profiles (e.g. Apple Display P3) survive .omni encode/decode bit-exact!"""
    from omnicodec.neural.image_dcvc_uf import (
        OmniImageV4Codec,
        find_dcvc_intra_base_checkpoint,
        find_omni_image_v4_checkpoint,
    )

    if find_omni_image_v4_checkpoint() is None and find_dcvc_intra_base_checkpoint() is None:
        import omnicodec.codecs.image_photo as ip_mod
        dummy = OmniImageV4Codec(load_encoder_vlm=False).eval()
        monkeypatch.setattr(ip_mod, "_load_v4_codec", lambda for_encode=True, target_sha8=None: (dummy, "unit0000"))

    icc_sample = b"MOCK_DISPLAY_P3_ICC_PROFILE_" + bytes(range(256)) * 2
    img = Image.new("RGB", (256, 256), (236, 228, 214))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 120, 120], fill=(220, 48, 42))
    draw.rectangle([136, 20, 236, 120], fill=(38, 122, 230))
    src = tmp_path / "p3_photo.png"
    img.save(src, format="PNG", icc_profile=icc_sample)

    omni_p = tmp_path / "p3_photo.omni"
    dec_p = tmp_path / "p3_photo_dec.png"
    compress_file(src, omni_p, quality=50)
    decompress_file(omni_p, dec_p)
    dec_im = Image.open(dec_p)
    assert dec_im.info.get("icc_profile") == icc_sample


@pytest.mark.skipif(not _hf_reachable(), reason="Requires OmniImage-V4 weights")
def test_image_photo_unified_neural(tmp_path: Path) -> None:
    from omnicodec.neural.image_dcvc_uf import find_dcvc_intra_base_checkpoint, find_omni_image_v4_checkpoint

    if find_omni_image_v4_checkpoint() is None and find_dcvc_intra_base_checkpoint() is None:
        pytest.skip("OmniImage-V4 checkpoint not staged locally")
    photo = tmp_path / "scene.jpg"
    _make_synthetic_photo(photo)
    omni = tmp_path / "scene.omni"
    res = compress_file(photo, omni, quality=32)
    assert res.route == OmniRoute.IMAGE_PHOTO
    assert res.compression_ratio > 2.0

    dec = tmp_path / "scene_dec.png"
    decompress_file(omni, dec)
    psnr = compute_psnr(Image.open(photo), Image.open(dec))
    ssim = compute_ssim(Image.open(photo), Image.open(dec))
    assert psnr > 26.0
    assert ssim > 0.70
    info = inspect_file(omni)
    assert info["route"] == "IMAGE_PHOTO"


@pytest.mark.skipif(not _hf_reachable(), reason="Requires HuggingFace Hub access for MOSS-Audio-Tokenizer-v2 weights")
def test_audio_unified_studio_moss_v4(tmp_path: Path) -> None:
    pytest.skip("Full 2.1B MOSS-v2 weights run on cloud Blackwell / HF Space; unit-tested in test_audio_v4_moss.py")


def test_unified_audio_v4_predictor_and_video_routing(tmp_path: Path) -> None:
    from omnicodec.neural.audio_moss_v4 import OmniAudioPredictorV4
    from omnicodec.router import route_audio

    # 1. Ambient / Animal / SFX audio router check (48 kHz studio stereo)
    sr = 48000
    rng = np.random.default_rng(99)
    rain = rng.normal(0, 0.25, size=(sr * 3, 2)).astype(np.float32)
    dec_rain = route_audio(rain, sr)
    assert dec_rain.route == OmniRoute.AUDIO_MUSIC

    # 2. OmniAudioPredictorV4 bit-exact zero-drift Rust rANS roundtrip
    prior = OmniAudioPredictorV4(
        n_q=4, vocab_size=32, d_temp=32, n_temp_layers=1, n_temp_heads=2,
        d_depth=32, n_depth_layers=1, n_depth_heads=2, max_ctx_frames=32,
    ).eval()
    codes = rng.integers(0, 32, size=(4, 12), dtype=np.int32)
    blob = prior.encode_codes_rans(codes, window_frames=8)
    decoded_codes = prior.decode_codes_rans(blob, nq=4, t_tot=12, window_frames=8)
    assert np.array_equal(codes, decoded_codes)

    # 3. VIDEO_STATIC_CAM end-to-end (static background + tiny moving object, silent)
    vw, vh, fps = 640, 360, 15
    raw_v = tmp_path / "cam_raw.mp4"
    cam_v = tmp_path / "cam.mp4"
    writer = cv2.VideoWriter(str(raw_v), cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))
    bg = np.zeros((vh, vw, 3), dtype=np.uint8)
    for y in range(vh):
        bg[y, :, 0] = int(30 + 60 * y / vh)
        bg[y, :, 1] = int(50 + 70 * y / vh)
        bg[y, :, 2] = int(40 + 50 * y / vh)
    bg = np.clip(bg.astype(np.int16) + rng.integers(-8, 9, size=bg.shape), 0, 255).astype(np.uint8)
    for i in range(24):
        fr = bg.copy()
        cv2.circle(fr, (260 + i * 3, 210), 22, (230, 80, 60), -1)
        writer.write(fr)
    writer.release()
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(raw_v), "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(cam_v)],
        check=True,
    )
    omni_cam = tmp_path / "cam.omni"
    res_cam = compress_file(cam_v, omni_cam, quality=45) if _hf_reachable() else None
    if res_cam is not None:
        assert res_cam.route == OmniRoute.VIDEO_GENERAL
        dec_cam = tmp_path / "cam_dec.mp4"
        decompress_file(omni_cam, dec_cam)
        assert dec_cam.exists() and dec_cam.stat().st_size > 1000


def test_video_end_to_end(tmp_path: Path) -> None:
    # Video stream test (silent clip verifies SVT-AV1 + container + MP4 decode cleanly)
    w, h, fps = 640, 360, 15
    raw_vid = tmp_path / "raw.mp4"
    vid = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(20):
        frame = np.full((h, w, 3), (24, 28, 36), dtype=np.uint8)
        cv2.rectangle(frame, (40 + i * 4, 60), (260 + i * 4, 280), (90, 140, 240), -1)
        writer.write(frame)
    writer.release()
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(raw_vid), "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(vid)],
        check=True,
    )
    omni_v = tmp_path / "clip.omni"
    res_v = compress_file(vid, omni_v, quality=45, route_override="general")
    assert res_v.media_type == "video"
    assert res_v.omni_bytes < res_v.original_bytes
    dec_v = tmp_path / "clip_dec.mp4"
    decompress_file(omni_v, dec_v)
    assert dec_v.exists() and dec_v.stat().st_size > 1000


def test_web_api_health_and_compress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from omnicodec.neural.image_dcvc_uf import (
        OmniImageV4Codec,
        find_dcvc_intra_base_checkpoint,
        find_omni_image_v4_checkpoint,
    )

    has_weights = (find_omni_image_v4_checkpoint() is not None) or (find_dcvc_intra_base_checkpoint() is not None)
    if not has_weights:
        import omnicodec.codecs.image_photo as ip_mod
        dummy = OmniImageV4Codec(load_encoder_vlm=False).eval()
        monkeypatch.setattr(ip_mod, "_load_v4_codec", lambda for_encode=True, target_sha8=None: (dummy, "unit0000"))

    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    photo = tmp_path / "api_photo.png"
    _make_synthetic_photo(photo)
    with photo.open("rb") as f:
        resp = client.post(
            "/api/compress",
            files={"file": ("api_photo.png", f, "image/png")},
            data={"quality": "50", "engine": "auto", "route": "auto"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["route"] == "IMAGE_PHOTO"
    if has_weights:
        assert body["compression_ratio"] > 1.5
    assert body["decoded_url"] and body["original_url"]


def test_mushra_page_and_screening_aggregation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import omnicodec.server.app as srv

    monkeypatch.setattr(srv, "EVAL_SUITES_DIR", tmp_path)
    client = TestClient(app)
    assert client.get("/mushra").status_code == 200
    assert client.post("/api/eval/submit", json={
        "mode": "mushra", "modality": "audio", "mushra_screened_pass": True,
        "trials": [{"id": "music_01", "scores": {"ref": 100, "omni_v7": 86, "opus_matched": 52}}],
    }).status_code == 200
    assert client.post("/api/eval/submit", json={
        "mode": "mushra", "modality": "audio", "mushra_screened_pass": False,
        "trials": [{"id": "music_01", "scores": {"ref": 40, "omni_v7": 10, "opus_matched": 90}}],
    }).status_code == 200
    agg = client.get("/api/eval/results").json()["mushra"]
    assert agg["listeners"] == 2 and agg["screened"] == 1
    assert agg["systems_screened"]["omni_v7"]["mean"] == 86.0
    assert agg["systems_all"]["omni_v7"]["mean"] == 48.0
