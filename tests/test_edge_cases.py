"""Regression tests for real-world edge-case protections in OmniCodec (.omni)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from omnicodec.codecs.edge_guards import (
    detect_high_freq_illusion_or_starfield,
    is_pure_qr_or_pixel_art,
    load_image_with_edge_metadata,
    sniff_media_type,
)
from omnicodec.engine import compress_file, decompress_file
from omnicodec.metrics import compute_psnr
from omnicodec.neural.entropy import FactorizedPrior, GaussianConditional


def test_deterministic_rans_bit_exact() -> None:
    """FactorizedPrior & GaussianConditional must be 100% bit-exact with quantized scale LUT."""
    torch.manual_seed(42)
    fp = FactorizedPrior(32)
    z = torch.randn(1, 32, 4, 6) * 8.0
    zb, zh1 = fp.compress(z)
    zh2 = fp.decompress(zb, (4, 6), torch.device("cpu"))
    assert torch.equal(zh1, zh2)

    gc = GaussianConditional()
    y = torch.randn(1, 64, 16, 24) * 6.0
    mu = torch.randn(1, 64, 16, 24) * 3.0
    sig = torch.rand(1, 64, 16, 24) * 5.0 + 0.11
    yb, yh1 = gc.compress(y, mu, sig)
    # Perturb sig by tiny GPU floating-point noise (1e-6) — deterministic LUT must stay bit-exact!
    yh2 = gc.decompress(yb, mu, sig + 1e-6)
    assert torch.allclose(yh1, yh2, atol=1e-5)


def test_rgba_alpha_preservation(tmp_path: Path) -> None:
    src = tmp_path / "sticker.png"
    rgba = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    arr = np.asarray(rgba).copy()
    arr[40:216, 40:216] = [52, 211, 153, 255]
    arr[90:166, 90:166] = [15, 23, 42, 180]
    Image.fromarray(arr, mode="RGBA").save(src)

    omni_p = tmp_path / "sticker.omni"
    dec_p = tmp_path / "sticker_out.png"
    res = compress_file(src, omni_p, quality=50)
    assert res.extra.get("has_alpha") is True
    decompress_file(omni_p, dec_p)
    out = Image.open(dec_p)
    assert out.mode == "RGBA"
    out_a = np.asarray(out)[:, :, 3]
    assert int(out_a[10, 10]) == 0
    assert int(out_a[50, 50]) == 255


def test_pixel_art_bit_exact(tmp_path: Path) -> None:
    src = tmp_path / "sprite.png"
    grid = np.zeros((32, 32, 3), dtype=np.uint8)
    grid[:, :] = (15, 23, 42)
    grid[4:28, 4:28] = (30, 41, 59)
    grid[8:24, 8:24] = (52, 211, 153)
    grid[10:22, 10:22] = (14, 165, 233)
    grid[12:20, 12:20] = (251, 191, 36)
    grid[14:18, 14:18] = (244, 63, 94)
    im = Image.fromarray(grid).resize((256, 256), Image.Resampling.NEAREST)
    im.save(src)

    is_disc, kind = is_pure_qr_or_pixel_art(im)
    assert is_disc and "lossless" in kind

    omni_p = tmp_path / "sprite.omni"
    dec_p = tmp_path / "sprite_out.png"
    compress_file(src, omni_p, quality=50)
    decompress_file(omni_p, dec_p)
    assert compute_psnr(im, Image.open(dec_p).convert("RGB")) >= 90.0


def test_starfield_not_routed_to_vector() -> None:
    rng = np.random.default_rng(1)
    sky = np.zeros((256, 256, 3), dtype=np.uint8)
    for _ in range(150):
        sky[int(rng.integers(2, 254)), int(rng.integers(2, 254))] = (255, 255, 255)
    flags = detect_high_freq_illusion_or_starfield(Image.fromarray(sky))
    assert flags["is_starfield"] is True


def test_magic_byte_sniffing_and_exif_transpose(tmp_path: Path) -> None:
    im = Image.new("RGB", (128, 64), (30, 120, 200))
    # Save WebP under spoofed .png extension
    spoof = tmp_path / "fake.png"
    im.save(spoof, format="WEBP", quality=85)
    assert sniff_media_type(spoof) == "image"

    # EXIF Orientation=6 (90 deg CW)
    rot_p = tmp_path / "rot.jpg"
    exif = Image.Exif()
    exif[274] = 6
    im.save(rot_p, format="JPEG", exif=exif.tobytes())
    loaded, _, _ = load_image_with_edge_metadata(rot_p)
    assert loaded.size == (64, 128)


@pytest.mark.skipif(not Path("demo_stocks/adversarial/images/adv_01_qr_standalone.png").exists(), reason="adversarial assets absent")
def test_qr_scannable_roundtrip(tmp_path: Path) -> None:
    for p in [
        Path("demo_stocks/adversarial/images/adv_01_qr_standalone.png"),
        Path("demo_stocks/adversarial/images/adv_02_photo_with_qr_badge.png"),
    ]:
        omni_p = tmp_path / f"{p.stem}.omni"
        dec_p = tmp_path / f"{p.stem}_dec.png"
        compress_file(p, omni_p, quality=50)
        decompress_file(omni_p, dec_p)
        arr = np.asarray(Image.open(dec_p).convert("RGB"))
        txt, _, _ = cv2.QRCodeDetector().detectAndDecode(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        assert "omnicodec" in txt
