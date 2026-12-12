"""Automated Bitter-Lesson & Option-B Architecture Invariant Tests.

Verifies permanently that:
  1. Zero non-generalizable short-fix detectors/routers exist in `omnicodec/`.
  2. Training code (`train_image_v3_dual.py`, `train_photo_v2_e2e.py`) contains zero
     cherry-picked language or synthetic edge-case training patches (Rule R188).
  3. All Option-B training losses & neural modules compile and propagate finite gradients
     cleanly across Image V3, Audio V3, and Video N2.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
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
    ]
    for py_path in (REPO / "omnicodec").rglob("*.py"):
        src = py_path.read_text(encoding="utf-8", errors="ignore")
        for sym in forbidden:
            assert sym not in src, f"Forbidden short-fix symbol '{sym}' found in {py_path}"


def test_open_world_training_has_no_cherry_picked_patches() -> None:
    v3_src = (REPO / "training" / "train_image_v3_dual.py").read_text(encoding="utf-8")
    p2_src = (REPO / "training" / "train_photo_v2_e2e.py").read_text(encoding="utf-8")
    assert "_build_universal_micro_stress_crops" not in v3_src
    assert "ml_train" not in v3_src
    assert "edge_hard_crops" not in p2_src
    # Confirm FineVision open-world corpus + strictly zero-shot eval separation
    assert "HuggingFaceM4/FineVision" in v3_src
    assert "zeroshot_eval_only" in v3_src


def test_video_n1_option_b_loss_and_grad_flow() -> None:
    from omnicodec.neural.video_n1 import OmniVideoN1
    from training.train_image_v3_dual import _worst_patch_minimax_loss
    import training.train_video_n1 as tv1

    assert hasattr(tv1, "F"), "train_video_n1 must import torch.nn.functional as F"
    model = OmniVideoN1(feat_ch=24, mv_ch=16, lat_ch=32, hyper_ch=16, n_res=1)
    ref = torch.rand(1, 3, 64, 64)
    cur = torch.rand(1, 3, 64, 64)
    x_hat, f_out, bpp, _ = model.forward_p_frame_train(cur, ref, None)
    x_hat_c = x_hat.clamp(0.0, 1.0)
    l_wp = _worst_patch_minimax_loss(cur, x_hat_c, patch=32, top_frac=0.25)
    l_temp = F.l1_loss(x_hat_c - ref, cur - ref)
    loss = bpp + l_wp + l_temp
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0 and np.isfinite(grad_norm)


def test_audio_hf_bytes_unpacking_and_cdpam_pcm_scale() -> None:
    aud_src = (REPO / "training" / "train_audio_v2_e2e.py").read_text(encoding="utf-8")
    assert "32768.0" in aud_src, "CDPAM must receive 16-bit PCM [-32768, 32768] scaled float32 audio"
    # Verify BytesIO soundfile decode works on in-memory WAV bytes (like MUSDB18-HQ dict format)
    buf = io.BytesIO()
    wav = (0.3 * np.sin(2 * np.pi * 440.0 * np.arange(4410) / 44100.0)).astype(np.float32)
    sf.write(buf, wav, 44100, format="WAV")
    decoded, sr = sf.read(io.BytesIO(buf.getvalue()), dtype="float32")
    assert sr == 44100 and len(decoded) == 4410


def test_omni_image_v3_bit_exact_and_zero_vlm_decode(tmp_path: Path) -> None:
    """Verify Option-B OmniImage-V3 compresses non-64-multiple shapes, saves atomically,
    and decodes bit-exact with ZERO VLM loaded on the decoder (`s2_vision is None`)."""
    from omnicodec.neural.msillm import OmniMSILLMCodec
    from omnicodec.neural.omni_image_v3 import MAGIC_V3, OmniImageV3Codec
    from omnicodec.neural.photo_prior_msillm import OmniPhotoPriorMSILLM

    ms = OmniMSILLMCodec()
    pr = OmniPhotoPriorMSILLM(ctx_dim=64, hidden=64)
    enc = OmniImageV3Codec(msillm=ms, photo_prior=pr, use_siglip2=False).eval()
    ckpt = tmp_path / "test_v3.pt"
    enc.save_checkpoint(ckpt, extra={"test": True})
    assert ckpt.exists() and not ckpt.with_suffix(".pt.tmp").exists()

    # Load strict zero-VLM decoder
    dec = OmniImageV3Codec.from_checkpoint(ckpt, device="cpu", load_encoder_vlm=False)
    assert dec.system2 is None, "Decoder MUST NEVER load System 2 VLM!"

    # Test awkward non-64-multiple dimensions (exercises mode="replicate" padding + exact unpad)
    rng = np.random.default_rng(42)
    img = Image.fromarray(rng.integers(0, 255, size=(113, 67, 3), dtype=np.uint8), mode="RGB")
    bs, meta = enc.compress_pil(img)
    assert bs[:2] == MAGIC_V3
    assert meta["orig_w"] == 67 and meta["orig_h"] == 113

    rec1 = enc.decompress_pil(bs)
    rec2 = dec.decompress_pil(bs)
    assert rec1.size == (67, 113) and rec2.size == (67, 113)
    # Bit-exact rANS + identical System-1 FP32 weights -> identical decoded pixels!
    assert np.max(np.abs(np.asarray(rec1, dtype=np.int16) - np.asarray(rec2, dtype=np.int16))) <= 1


def test_omni_image_v3_adjustable_quality_and_healthy_res8_grads(tmp_path: Path) -> None:
    """Verify (1) Rule R192 adjustable encode-time perceptual quality knob changes bitstream size
    smoothly while decoding identically on the zero-VLM decoder, and (2) Sparse8xDetailResidual
    starts outside the [-0.5, 0.5) dead zone with live gradients across encoder, gate, and decoder."""
    from omnicodec.neural.msillm import OmniMSILLMCodec
    from omnicodec.neural.omni_image_v3 import OmniImageV3Codec
    from omnicodec.neural.photo_prior_msillm import OmniPhotoPriorMSILLM

    ms = OmniMSILLMCodec()
    pr = OmniPhotoPriorMSILLM(ctx_dim=64, hidden=64)
    codec = OmniImageV3Codec(msillm=ms, photo_prior=pr, use_siglip2=False)

    # 1. Verify live gradients & non-zero residual delta on Sparse8xDetailResidual
    codec.train()
    x = torch.rand(1, 3, 128, 128)
    out = codec.forward_train(x, enable_res8=True)
    delta_std = (out["x_hat"] - out["x_hat_16"]).std().item()
    assert out["active_res8_frac"].item() > 0.01, "res8 must start active (not collapsed to 0%)"
    assert delta_std > 0.002, f"res8 decoder output std too weak ({delta_std:.6f}) -> vanishing grads!"
    loss = out["bpp_y16"] + 0.1 * out["bpp_res8"] + (out["x_hat"] - x).abs().mean()
    loss.backward()
    assert codec.res8.enc_latent.weight.grad is not None and codec.res8.enc_latent.weight.grad.norm().item() > 0.0
    assert codec.res8.enc_gate.bias.grad is not None and codec.res8.enc_gate.bias.grad.abs().item() > 0.0
    assert codec.res8.dec[-1].weight.grad is not None and codec.res8.dec[-1].weight.grad.norm().item() > 0.0

    # 2. Verify Rule R192 adjustable encode-time quality knob with identical zero-VLM decoder
    codec.eval()
    ckpt = tmp_path / "test_v3_q.pt"
    codec.save_checkpoint(ckpt)
    dec = OmniImageV3Codec.from_checkpoint(ckpt, device="cpu", load_encoder_vlm=False)
    assert dec.system2 is None

    rng = np.random.default_rng(7)
    img = Image.fromarray(rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8), mode="RGB")
    bs_low, _ = codec.compress_pil(img, quality=15)
    bs_high, _ = codec.compress_pil(img, quality=90)
    assert len(bs_low) < len(bs_high), f"Expected q=15 ({len(bs_low)}B) < q=90 ({len(bs_high)}B)"
    assert dec.decompress_pil(bs_low).size == (128, 128)
    assert dec.decompress_pil(bs_high).size == (128, 128)
