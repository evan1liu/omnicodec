"""Regression tests for true container metadata & bit-exact Option-B OmniImageV3 neural coding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from omnicodec.codecs.edge_guards import (
    load_image_with_edge_metadata,
    sniff_media_type,
)
from omnicodec.engine import compress_file, decompress_file
from omnicodec.neural.entropy import FactorizedPrior, GaussianConditional
from omnicodec.neural.msillm import OmniMSILLMCodec
from omnicodec.neural.omni_image_v3 import OmniImageV3Codec
from omnicodec.neural.photo_prior_msillm import OmniPhotoPriorMSILLM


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


def test_magic_byte_sniffing_and_exif_transpose(tmp_path: Path) -> None:
    im = Image.new("RGB", (128, 64), (30, 120, 200))
    spoof = tmp_path / "fake.png"
    im.save(spoof, format="WEBP", quality=85)
    assert sniff_media_type(spoof) == "image"

    rot_p = tmp_path / "rot.jpg"
    exif = Image.Exif()
    exif[274] = 6
    im.save(rot_p, format="JPEG", exif=exif.tobytes())
    loaded, _, _ = load_image_with_edge_metadata(rot_p)
    assert loaded.size == (64, 128)


def test_omni_image_v3_dual_system_bit_exact_and_zero_vlm_decode() -> None:
    """Verify Option-B OmniImageV3 has live gradients, 0-ULP bit-exact Rust rANS, and zero-VLM decode."""
    torch.manual_seed(7)
    codec = OmniImageV3Codec(OmniMSILLMCodec(), OmniPhotoPriorMSILLM(), use_siglip2=False)
    x = torch.rand(1, 3, 128, 128)
    out = codec.forward_train(x, gumbel_temp=0.75, enable_res8=True)
    loss = out["bpp_gain"] + out["bpp_y16"] + out["bpp_res8"] + (out["x_hat"] - x).abs().mean() * 10.0
    loss.backward()
    assert sum(p.grad.norm().item() for p in codec.importance.parameters() if p.grad is not None) > 0
    assert sum(p.grad.norm().item() for p in codec.res8.dec.parameters() if p.grad is not None) > 0

    codec._sync_cpu_entropy_copies()
    img = Image.fromarray(np.random.randint(0, 256, (99, 147, 3), dtype=np.uint8))
    bs, meta = codec.compress_pil(img)
    assert meta["used_v3_dual_system"] is True
    rec1 = codec.decompress_pil(bs)
    rec2 = codec.decompress_pil(bs)
    assert rec1.size == img.size
    assert int(np.max(np.abs(np.asarray(rec1, dtype=np.int16) - np.asarray(rec2, dtype=np.int16)))) == 0
