"""Unit tests for OmniVideo-V4 (Microsoft CVPR 2026 DCVC-UF HT-L + pure-PyTorch + Universal Zero-Drift Rust rANS)."""

from __future__ import annotations

import torch

from omnicodec.neural.video_dcvc_uf import (
    HT_FRAME_DELAY,
    OmniVideoDCVCUF,
    pad_to_multiple_replicate,
    quality_to_dcvc_qp,
    rgb_to_ycbcr,
    ycbcr_to_rgb,
)


def test_quality_to_dcvc_qp_monotonic() -> None:
    qps = [quality_to_dcvc_qp(q) for q in (0, 15, 30, 50, 80, 100)]
    assert all(0 <= qp <= 63 for qp in qps)
    assert qps == sorted(qps)
    assert qps[2] < qps[3] < qps[4] < qps[5]


def test_ycbcr_rgb_roundtrip_and_replicate_padding() -> None:
    torch.manual_seed(7)
    x = torch.rand(1, 3, 73, 115)
    xp, oh, ow = pad_to_multiple_replicate(x, 64)
    assert (oh, ow) == (73, 115)
    assert xp.shape == (1, 3, 128, 128)
    y = rgb_to_ycbcr(x)
    x_rec = ycbcr_to_rgb(y)
    assert float((x - x_rec).abs().max()) < 1e-5


def test_dcvc_uf_htl_rust_rans_bit_exact_roundtrip() -> None:
    torch.manual_seed(123)
    model = OmniVideoDCVCUF("htl").eval()
    # Non-multiple-of-64 dimensions to verify mode="replicate" padding + cropping
    kf = torch.rand(1, 3, 70, 90)
    frames = [torch.clamp(kf + 0.02 * i * torch.randn_like(kf), 0.0, 1.0) for i in range(1, HT_FRAME_DELAY + 1)]
    qp = quality_to_dcvc_qp(50)

    model.set_keyframe_rgb(kf)
    blob, enc_recon = model.compress_chunk(frames, qp=qp, reset_feature_memory=False)
    assert len(blob) > 32
    assert len(enc_recon) == HT_FRAME_DELAY
    assert all(f.shape == (1, 3, 70, 90) for f in enc_recon)

    model.set_keyframe_rgb(kf)
    dec_recon = model.decompress_chunk(blob, reset_feature_memory=False)
    assert len(dec_recon) == HT_FRAME_DELAY
    max_diff = max(float((a - b).abs().max()) for a, b in zip(enc_recon, dec_recon))
    assert max_diff < 1e-5, f"Rust rANS roundtrip drift: {max_diff}"


def test_dcvc_uf_load_checkpoint_infers_htl_without_config(tmp_path) -> None:
    model = OmniVideoDCVCUF("htl").eval()
    ckpt = tmp_path / "omni_video_v53_like.pt"
    torch.save({"model_structure": "htl", "state_dict": {k: v.half() for k, v in model.state_dict().items()}}, ckpt)
    loaded = OmniVideoDCVCUF.load_checkpoint(ckpt, device="cpu")
    assert loaded.model_structure == "htl"


def test_sanitize_ffmpeg_color_tags_rejects_reserved() -> None:
    from omnicodec.codecs.hdr_metadata import sanitize_ffmpeg_color_tags

    assert sanitize_ffmpeg_color_tags({"color_space": "reserved", "color_primaries": "reserved", "color_transfer": "reserved", "is_hdr": False}) == ("bt709", "bt709", "bt709")
    assert sanitize_ffmpeg_color_tags({"color_space": "unspecified", "color_primaries": "unknown", "color_transfer": "reserved", "is_hdr": True}) == ("bt2020nc", "bt2020", "arib-std-b67")
    assert sanitize_ffmpeg_color_tags({"color_space": "bt2020nc", "color_primaries": "bt2020", "color_transfer": "smpte2084", "is_hdr": True}) == ("bt2020nc", "bt2020", "smpte2084")
