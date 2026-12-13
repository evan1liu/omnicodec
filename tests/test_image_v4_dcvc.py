"""Unit & zero-drift cross-device tests for OmniImage-V4 (Microsoft CVPR 2026 DCVC-UF-Intra + Qwen4)."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from omnicodec.neural.image_dcvc_uf import (
    MAGIC_V4,
    OmniImageV4Codec,
    quality_to_dcvc_intra_qp,
)


def test_v4_quality_dial_monotonic():
    qps = [quality_to_dcvc_intra_qp(q) for q in (0, 16, 32, 55, 80, 100)]
    assert qps == sorted(qps)
    assert qps[0] < qps[-1] <= 63


def test_v4_zero_drift_roundtrip_and_non_multiple_64_padding():
    torch.manual_seed(42)
    codec = OmniImageV4Codec(load_encoder_vlm=False).eval()
    assert codec.system2 is None

    # Non-multiple-of-64 dimensions verify mode="replicate" padding never crashes!
    img = Image.fromarray(np.random.default_rng(7).integers(0, 256, (137, 199, 3), dtype=np.uint8))
    blob, meta = codec.compress_pil(img, quality=32, return_recon=True)
    assert blob[:4] == MAGIC_V4
    assert meta["codec"] == "omni_image_v4_dcvc_uf_intra"
    assert meta["bpp"] > 0

    rec_a = codec.decompress_pil(blob)
    rec_b = codec.decompress_pil(blob)
    assert rec_a.size == img.size
    # Exact repeatability of zero-drift decoder
    diff = np.abs(np.asarray(rec_a, dtype=np.int16) - np.asarray(rec_b, dtype=np.int16)).max()
    assert diff == 0
    # Matches encoder's own return_recon!
    enc_rec = meta["recon_pil"]
    assert enc_rec.size == img.size
    diff_enc = np.abs(np.asarray(rec_a, dtype=np.int16) - np.asarray(enc_rec, dtype=np.int16)).max()
    assert diff_enc <= 1


def test_v4_forward_train_differentiable():
    torch.manual_seed(99)
    codec = OmniImageV4Codec(load_encoder_vlm=False).train()
    x = torch.rand(1, 3, 128, 128)
    qp = torch.tensor([36], dtype=torch.long)
    out = codec.forward_train(x, qp=qp, enable_res8=True)
    assert out["x_hat"].shape == x.shape
    loss = (out["x_hat"] - x).pow(2).mean() + 0.1 * out["bpp_total"].mean()
    loss.backward()
    # Verify gradients reach DMCI, SpatialImportanceController, AND Sparse8xDetailResidual!
    assert codec.dmci.dec.dec_2.dc[0].weight.grad is not None
    assert codec.controller.head[-1].weight.grad is not None
    assert codec.res8.dec[-1].weight.grad is not None
