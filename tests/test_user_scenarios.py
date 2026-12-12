"""Regression tests covering real user-reported bugs & unified Dual-System pipelines."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from omnicodec.container import OmniRoute
from omnicodec.engine import compress_file, decompress_file, load_image_rgb_clean
from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim
from omnicodec.neural.video_n1 import OmniVideoN1
from omnicodec.router import route_audio
from omnicodec.server.app import app


def test_dark_mode_email_and_apple_weather_unified_neural(tmp_path: Path) -> None:
    """Real screenshots & hybrid frosted-glass UI route cleanly through ONE unified neural image codec."""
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
    assert res_em.route == OmniRoute.IMAGE_PHOTO
    dec_em = tmp_path / "email_dec.png"
    decompress_file(omni_em, dec_em)
    assert compute_ssim(Image.open(em_p), Image.open(dec_em)) >= 0.94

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
    assert res_wx.route == OmniRoute.IMAGE_PHOTO
    dec_wx = tmp_path / "weather_dec.png"
    decompress_file(omni_wx, dec_wx)
    assert compute_psnr(Image.open(wx_p), Image.open(dec_wx)) >= 32.0


def test_studio_special_filename_and_min_size_and_stage2_audio(tmp_path: Path) -> None:
    client = TestClient(app)

    buf_tiny = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 20, 30)).save(buf_tiny, format="PNG")
    r_tiny = client.post(
        "/api/compress",
        files={"file": ("tiny.png", buf_tiny.getvalue(), "image/png")},
        data={"include_preview": "false"},
    )
    assert r_tiny.status_code == 400
    assert "Minimum size" in r_tiny.text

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

    a1 = Image.new("RGB", (1, 1), (10, 20, 30))
    assert compute_ssim(a1, a1) >= 0.99
    assert compute_lpips(a1, a1) < 0.05


def test_short_80ms_audio_unified_and_16bit_clean_load(tmp_path: Path) -> None:
    sr = 44100
    wav = 0.4 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 0.08, int(sr * 0.08), dtype=np.float32))
    dec = route_audio(wav, sr)
    assert dec.route == OmniRoute.AUDIO_MUSIC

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


def test_public_studio_safari_picker_and_zero_dev_clutter() -> None:
    """Rule R198 & R199: Public Studio (:8000) has zero dev clutter, native label picker with pure media MIME accept (zero .omni), plus unrestricted .omni input."""
    import re

    html = Path("omnicodec/server/static/index.html").read_text(encoding="utf-8")
    file_inputs = re.findall(r"<input[^>]*type=[\"']file[\"'][^>]*>", html, flags=re.I)
    assert len(file_inputs) >= 2, "Public Studio must have both media picker (#fileIn) and unrestricted .omni picker (#omniIn)"
    media_tag = next((t for t in file_inputs if 'id="fileIn"' in t), "")
    omni_tag = next((t for t in file_inputs if 'id="omniIn"' in t), "")
    assert media_tag and "accept=" not in media_tag.lower(), f"#fileIn must have zero accept= filter so macOS Safari never greys out .omni: {media_tag}"
    assert " hidden" not in media_tag.lower(), f"#fileIn must not have hidden attr: {media_tag}"
    assert omni_tag and "accept=" not in omni_tag.lower(), f"#omniIn must have zero accept= filter: {omni_tag}"
    assert 'for="fileIn"' in html and 'for="omniIn"' in html, "Must use native <label for=...> triggers for macOS Safari"
    assert "let quality = 16;" in html and "Maximum Compression" in html and "Balanced" in html and "Highest Quality" in html
    assert "99% Match" not in html and "Sharpest" not in html, "Must use clean owner-chosen names: Maximum Compression / Balanced / Highest Quality"
    assert "blindBtn" not in html and "Blind test" not in html, "Blind test toggle and quiz UI must be removed from Public Studio"
    for dev_tok in ("DEV ONLY", "Stop Cloud GPU", "Start Cloud GPU", "CLOUD TRAINING", "MODELS & EVENTUAL TARGETS"):
        assert dev_tok not in html, f"Public Studio index.html must not contain dev panel token: {dev_tok}"


def test_audio_v2_checkpoint_gate_and_local_ab_toggle(tmp_path: Path, monkeypatch) -> None:
    """Verify Audio v2 metrics gate parses JSON cleanly (zero silent NameError) and Studio uses zero-download local Originals."""
    import json
    from omnicodec.codecs import audio as audio_mod

    monkeypatch.chdir(tmp_path)
    mdir = tmp_path / "models"
    mdir.mkdir()
    ckpt = mdir / "omni_audio_v2_dac44k.pt"
    ckpt.write_bytes(b"\x00" * 21_000_000)
    mp = mdir / "omni_audio_v2_dac44k.metrics.json"
    mp.write_text(json.dumps({
        "epoch": 22, "real_rans_kbps": 14.4, "log_spec_l1": 0.0229, "si_sdr_db": 14.77,
        "baseline": {"si_sdr_db": 13.91, "log_spec_l1": 0.0229},
    }), encoding="utf-8")
    assert audio_mod._find_audio_v2_checkpoint() == Path("models/omni_audio_v2_dac44k.pt")

    # Degraded checkpoint must be rejected by the 99%-indistinguishable clarity floor
    mp.write_text(json.dumps({
        "epoch": 1, "real_rans_kbps": 14.0, "log_spec_l1": 0.0229, "si_sdr_db": 11.0,
        "baseline": {"si_sdr_db": 13.91, "log_spec_l1": 0.0229},
    }), encoding="utf-8")
    res_bad = audio_mod._find_audio_v2_checkpoint()
    assert res_bad is None or res_bad.resolve() != ckpt.resolve()

    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "omnicodec/server/static/index.html").read_text(encoding="utf-8")
    assert 'id="vCmpBtn"' in html and 'id="aCmpBtn"' in html
    assert "S.lastOriginals" in html
    assert "URL.createObjectURL(S.source)" in html
    assert "URL.createObjectURL(matchedOrig)" in html

