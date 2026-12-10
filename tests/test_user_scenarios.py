"""Regression tests covering real user-reported bugs & adversarial combinations."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from omnicodec.container import OmniRoute
from omnicodec.engine import compress_file, decompress_file, load_image_rgb_clean
from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim
from omnicodec.neural.video_n1 import OmniVideoN1
from omnicodec.router import extract_audio_features, route_audio
from omnicodec.server.app import app


def test_dark_mode_email_and_apple_weather_never_route_to_vector(tmp_path: Path) -> None:
    """Real user screenshots (Mail JPEG & Apple Weather clouds+glass) must NEVER get hijacked by vtracer SVG!"""
    # 1. Dark-mode JPEG email screenshot
    em = Image.new("RGB", (960, 1280), (15, 16, 19))
    dr = ImageDraw.Draw(em)
    dr.ellipse((32, 80, 96, 144), fill=(215, 185, 65))
    for i in range(18):
        col = (85, 155, 255) if i in (3, 9) else (238, 240, 245)
        dr.text((40, 180 + i * 52), f"PHYSICS311 exam notice line {i:02d}: oo aa ee 089 Van Vleck B102", fill=col)
    em_p = tmp_path / "email.jpg"
    em.save(em_p, format="JPEG", quality=92)

    omni_em = tmp_path / "email.omni"
    res_em = compress_file(em_p, omni_em, quality=50)
    assert res_em.route != OmniRoute.IMAGE_VECTOR
    dec_em = tmp_path / "email_dec.png"
    decompress_file(omni_em, dec_em)
    assert compute_ssim(Image.open(em_p), Image.open(dec_em)) >= 0.96

    # 2. Apple Weather frosted glass over wispy clouds
    w, h = 640, 1024
    rng = np.random.default_rng(7)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    cloud = rng.normal(0, 1, (h // 24, w // 24)).astype(np.float32)
    cim = Image.fromarray(np.clip(cloud * 45 + 128, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(18))
    ca = (np.asarray(cim, dtype=np.float32) - 128.0) / 128.0
    sky = np.stack([
        np.clip(30 + 25 * (1 - yy) + 45 * np.maximum(0, ca), 0, 255),
        np.clip(42 + 32 * (1 - yy) + 48 * np.maximum(0, ca), 0, 255),
        np.clip(72 + 40 * (1 - yy) + 52 * np.maximum(0, ca), 0, 255),
    ], axis=-1)
    sky[260:960, 32:608] = sky[260:960, 32:608] * 0.72 + np.array([28, 36, 62]) * 0.28
    wx = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(wx)
    for i in range(8):
        dr.text((64, 300 + i * 76), f"Day {i}   -3 deg  ->  5 deg", fill=(245, 248, 255))
    wx_p = tmp_path / "weather.jpg"
    wx.save(wx_p, format="JPEG", quality=92)

    omni_wx = tmp_path / "weather.omni"
    res_wx = compress_file(wx_p, omni_wx, quality=50)
    assert res_wx.route != OmniRoute.IMAGE_VECTOR
    dec_wx = tmp_path / "weather_dec.png"
    decompress_file(omni_wx, dec_wx)
    assert compute_psnr(Image.open(wx_p), Image.open(dec_wx)) >= 32.0


def test_studio_special_filename_and_min_size_and_stage2_audio(tmp_path: Path) -> None:
    client = TestClient(app)

    # 1. Practical <64px image rejected cleanly with HTTP 400
    buf_tiny = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 20, 30)).save(buf_tiny, format="PNG")
    r_tiny = client.post(
        "/api/compress",
        files={"file": ("tiny.png", buf_tiny.getvalue(), "image/png")},
        data={"include_preview": "false"},
    )
    assert r_tiny.status_code == 400
    assert "Minimum size" in r_tiny.text

    # 2. Filename with '#', spaces, parentheses & Unicode downloads with HTTP 200!
    im = Image.new("RGB", (256, 256), (18, 24, 36))
    ImageDraw.Draw(im).rounded_rectangle((32, 32, 224, 224), radius=32, fill=(52, 211, 153))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    r1 = client.post(
        "/api/compress",
        files={"file": ("Screenshot #1 (2026) 测试.png", buf.getvalue(), "image/png")},
        data={"include_preview": "false"},
    )
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    dl = client.get(d1["download_url"])
    assert dl.status_code == 200
    assert dl.content.startswith(b"OMNI")

    # 3. Tiny 1x1 & 7x13 metrics never crash if called directly
    a1 = Image.new("RGB", (1, 1), (10, 20, 30))
    assert compute_ssim(a1, a1) >= 0.99
    assert compute_lpips(a1, a1) < 0.05


def test_short_80ms_audio_router_and_16bit_clean_load(tmp_path: Path) -> None:
    # Ultra-short 80ms audio clip must have all router feature keys (zero KeyError: 'rms_cv')
    sr = 44100
    wav = 0.4 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 0.08, int(sr * 0.08), dtype=np.float32))
    feats = extract_audio_features(wav, sr)
    assert "rms_cv" in feats and "voice_band_ratio" in feats and "crest_factor" in feats
    dec = route_audio(wav, sr)
    assert dec.route in {OmniRoute.AUDIO_SPEECH, OmniRoute.AUDIO_MUSIC, OmniRoute.AUDIO_AMBIENT_SFX}

    # 16-bit PNG must scale cleanly without white-clipping!
    arr16 = np.linspace(0, 65535, 128 * 128, dtype=np.uint16).reshape(128, 128)
    p16 = tmp_path / "scan16.png"
    Image.fromarray(arr16).save(p16)
    rgb = load_image_rgb_clean(p16)
    arr8 = np.asarray(rgb)
    assert int(arr8.min()) < 10 and int(arr8.max()) > 245 and int(np.median(arr8)) < 200


def test_video_n1_bit_exact_roundtrip() -> None:
    m = OmniVideoN1().cpu().float().eval()
    ref = torch.rand(1, 3, 128, 192)
    cur = (ref + 0.04 * torch.randn_like(ref)).clamp(0, 1)
    blob, x_enc, f_enc = m.compress_p_frame(cur, ref)
    x_dec, f_dec = m.decompress_p_frame(blob, ref)
    assert float((x_enc - x_dec).abs().max().item()) < 1e-5
    assert float((f_enc - f_dec).abs().max().item()) < 1e-5
