"""Regression tests covering real user-reported bugs & unified Dual-System pipelines."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from omnicodec.container import OmniRoute
from omnicodec.engine import compress_file, decompress_file, load_image_rgb_clean
from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim
from omnicodec.neural.image_dcvc_uf import (
    find_dcvc_intra_base_checkpoint,
    find_omni_image_v4_checkpoint,
)
from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, OmniVideoDCVCUF
from omnicodec.router import route_audio
from omnicodec.server.app import app


_HAS_IMG_V4 = (find_omni_image_v4_checkpoint() is not None) or (find_dcvc_intra_base_checkpoint() is not None)


@pytest.mark.skipif(not _HAS_IMG_V4, reason="Requires local OmniImage-V4 checkpoint")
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
    if _HAS_IMG_V4:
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
    sr = 48000
    wav = 0.4 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 0.08, int(sr * 0.08), dtype=np.float32))
    dec = route_audio(wav, sr)
    assert dec.route == OmniRoute.AUDIO_MUSIC

    arr16 = np.linspace(0, 65535, 128 * 128, dtype=np.uint16).reshape(128, 128)
    p16 = tmp_path / "scan16.png"
    Image.fromarray(arr16).save(p16)
    rgb = load_image_rgb_clean(p16)
    arr8 = np.asarray(rgb)
    assert int(arr8.min()) < 10 and int(arr8.max()) > 245 and int(np.median(arr8)) < 200


def test_video_htl_zero_drift_roundtrip() -> None:
    torch.manual_seed(5)
    m = OmniVideoDCVCUF("htl").cpu().float().eval()
    kf = torch.rand(1, 3, 64, 64)
    frames = [(kf + 0.02 * i * torch.randn_like(kf)).clamp(0, 1) for i in range(1, HT_FRAME_DELAY + 1)]
    m.set_keyframe_rgb(kf)
    blob, enc_rec = m.compress_chunk(frames, qp=44)
    m.set_keyframe_rgb(kf)
    dec_rec = m.decompress_chunk(blob)
    assert max(float((a - b).abs().max().item()) for a, b in zip(enc_rec, dec_rec)) < 1e-5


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
    assert "let quality = 55;" in html and "Maximum Compression" in html and "Balanced" in html and "Highest Quality" in html
    assert "99% Match" not in html and "Sharpest" not in html, "Must use clean owner-chosen names: Maximum Compression / Balanced / Highest Quality"
    assert "blindBtn" not in html and "Blind test" not in html, "Blind test toggle and quiz UI must be removed from Public Studio"
    for dev_tok in ("DEV ONLY", "Stop Cloud GPU", "Start Cloud GPU", "CLOUD TRAINING", "MODELS & EVENTUAL TARGETS"):
        assert dev_tok not in html, f"Public Studio index.html must not contain dev panel token: {dev_tok}"


def test_audio_v4_predictor_discovery_and_local_ab_toggle(tmp_path: Path, monkeypatch) -> None:
    """Verify OmniAudio-V4 predictor discovery works cleanly and Studio uses zero-download local Originals."""
    from omnicodec.neural.audio_moss_v4 import find_audio_v4_predictor_checkpoint

    monkeypatch.chdir(tmp_path)
    mdir = tmp_path / "models"
    mdir.mkdir()
    ckpt = mdir / "omni_audio_v4_predictor.pt"
    ckpt.write_bytes(b"\x00" * 12_000_000)
    assert find_audio_v4_predictor_checkpoint() == Path("models/omni_audio_v4_predictor.pt")

    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "omnicodec/server/static/index.html").read_text(encoding="utf-8")
    assert 'id="vCmpBtn"' in html and 'id="aCmpBtn"' in html
    assert "S.lastOriginals" in html
    assert "URL.createObjectURL(S.source)" in html
    assert "URL.createObjectURL(matchedOrig)" in html


def test_hdr_gainmap_rpu_exact_len_and_audio_v5_quality_floors(tmp_path: Path) -> None:
    """Verify HDR Gain Map round-trip, exact NAL 62 RPU bytes (no trailing 0x00), and Audio V5 quality floors."""
    import io, struct, torch
    from PIL import Image
    from omnicodec.codecs.hdr_metadata import (
        _find_annexb_nals, extract_image_hdr_gainmap, inject_hevc_hdr_nals, save_jpeg_with_hdr_gainmap,
    )
    from omnicodec.neural.audio_qwen3_omni import AudioDepthController

    # 1. Exact NAL 62 RPU preservation (ZERO trailing 0x00 byte corruption)
    rpu = b"\x7c\x01\x19\x08\x09\x08\x80"
    h_in = tmp_path / "in.h265"
    h_out = tmp_path / "out.h265"
    # IDR frame (nt=19, first_vcl bit=0x80) followed by PREFIX_SEI (nt=39) + P-frame (nt=1)
    h_in.write_bytes(b"\x00\x00\x00\x01\x26\x01\x80\xaa\x00\x00\x00\x01\x4e\x01\x01\x03\x00\x00\x00\x01\x02\x01\x80\xbb")
    inject_hevc_hdr_nals(h_in, h_out, {"dovi_rpus": [rpu, rpu], "prefix_seis": [], "hdr10p_seis": []})
    out_nals = [h_out.read_bytes()[ns:ne] for _, ns, ne in _find_annexb_nals(h_out.read_bytes())]
    rpu_out = [n for n in out_nals if ((n[0] >> 1) & 0x3F) == 62]
    assert len(rpu_out) == 2 and all(n == rpu for n in rpu_out)

    # 2. JPEG HDR Gain Map extract + re-embed round-trip
    b1, b2 = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (32, 24), (140, 130, 120)).save(b1, format="JPEG", quality=92)
    Image.new("L", (16, 12), 128).save(b2, format="JPEG", quality=85)
    xmp = b"http://ns.adobe.com/xap/1.0/\x00<HDRGainMapVersion>1.0</HDRGainMapVersion>"
    gm_j = b2.getvalue()[:2] + struct.pack(">BBH", 0xFF, 0xE1, len(xmp) + 2) + xmp + b2.getvalue()[2:]
    src_jpg = tmp_path / "hdr_src.jpg"
    src_jpg.write_bytes(b1.getvalue() + gm_j)
    blob = extract_image_hdr_gainmap(src_jpg)
    assert blob is not None
    dst_jpg = tmp_path / "hdr_dst.jpg"
    assert save_jpeg_with_hdr_gainmap(Image.new("RGB", (32, 24), (140, 130, 120)), blob, dst_jpg)
    assert b"MPF\x00" in dst_jpg.read_bytes() and extract_image_hdr_gainmap(dst_jpg) is not None

    # 3. Audio V5 quality knob floors never crush non-silent frames on Balanced (55) / Highest Quality (80)
    logits = torch.tensor([[[ -3.0, 2.0, 2.5, 1.0, 0.5, 0.2, 0.0, -0.5 ]]])
    assert int(AudioDepthController.apply_quality_bias(logits, 55).argmax(-1).item()) >= 4
    assert int(AudioDepthController.apply_quality_bias(logits, 80).argmax(-1).item()) >= 5

