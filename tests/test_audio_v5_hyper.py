"""Unit tests for OmniAudio-V5 (Dynamic Depth + Instant Per-File Adapter + Fast Active-Layer rANS)."""

from __future__ import annotations

import numpy as np
import torch

from omnicodec.neural.audio_qwen3_omni import (
    CHUNK_DRIFT_DIM,
    DEPTH_LUT,
    FILE_CODE_DIM,
    FILM_CODE_DIM,
    MAX_ACTIVE_NQ,
    NUM_DEPTH_LEVELS,
    AudioDecoderWeightAdapter,
    AudioDepthController,
    AudioHyperWeightEditor,
    downsample_48k_to_16k,
    extract_psychoacoustic_frame_features,
)
from omnicodec.neural.audio_v5_codec import OmniAudioV5Module
from omnicodec.neural.audio_v5_predictor import (
    FastVariableDepthPredictor,
    pack_variable_10bit,
    unpack_variable_10bit,
)


def test_audio_v5_psychoacoustic_and_downsample() -> None:
    wav = torch.randn(2, 2, 48000)
    w16 = downsample_48k_to_16k(wav)
    assert w16.shape == (2, 16000)
    pf = extract_psychoacoustic_frame_features(wav, t_frames=12)
    assert pf.shape == (2, 10, 12)
    assert torch.isfinite(pf).all()


def test_audio_v5_variable_10bit_pack_unpack_exact() -> None:
    rng = np.random.default_rng(42)
    t_len = 25
    depth_idx = rng.integers(0, NUM_DEPTH_LEVELS, size=(t_len,), dtype=np.uint8)
    codes = rng.integers(0, 1024, size=(MAX_ACTIVE_NQ, t_len), dtype=np.int32)
    blob = pack_variable_10bit(codes, depth_idx)
    rec = unpack_variable_10bit(blob, depth_idx)
    for t, di in enumerate(depth_idx):
        k = DEPTH_LUT[int(di)]
        if k > 0:
            assert np.array_equal(codes[:k, t], rec[:k, t])
        if k < MAX_ACTIVE_NQ:
            assert np.all(rec[k:, t] == 0)


def test_audio_v5_fast_predictor_bit_exact_rans_roundtrip() -> None:
    pred = FastVariableDepthPredictor(d_model=64, n_temp=1, n_depth=1, n_heads=2).eval()
    rng = np.random.default_rng(7)
    t_len = 14
    depth_idx = np.array([0, 2, 4, 0, 6, 3, 5, 1, 7, 2, 0, 4, 3, 2], dtype=np.uint8)
    codes = rng.integers(0, 1024, size=(MAX_ACTIVE_NQ, t_len), dtype=np.int32)
    fc = rng.uniform(-0.9, 0.9, size=(FILE_CODE_DIM,)).astype(np.float32)
    blob = pred.encode_variable_rans(codes, depth_idx, fc, window_frames=8)
    dec = pred.decode_variable_rans(blob, depth_idx, fc, window_frames=8)
    for t, di in enumerate(depth_idx):
        k = DEPTH_LUT[int(di)]
        if k > 0:
            assert np.array_equal(codes[:k, t], dec[:k, t])


def test_audio_v5_zero_init_identity_and_differentiable_end_to_end() -> None:
    mod = OmniAudioV5Module()
    b, t = 2, 16
    s2 = torch.randn(b, 2048, t)
    zm = torch.randn(b, 512, t)
    pf = torch.randn(b, 10, t)
    logits = mod.depth_controller(s2, zm, pf)
    assert logits.shape == (b, t, NUM_DEPTH_LEVELS)

    # Quality dial pushes mean depth monotonically higher with higher quality
    l_low = AudioDepthController.apply_quality_bias(logits, 16)
    l_hi = AudioDepthController.apply_quality_bias(logits, 55)
    lut_t = torch.tensor(DEPTH_LUT, dtype=torch.float32)
    assert float((torch.softmax(l_hi, -1) * lut_t).sum(-1).mean()) > float((torch.softmax(l_low, -1) * lut_t).sum(-1).mean())

    fc, flc, dr = mod.hyper_editor(s2, zm, pf)
    assert fc.shape == (b, FILE_CODE_DIM) and flc.shape == (b, FILM_CODE_DIM) and dr.shape == (b, 1, CHUNK_DRIFT_DIM)

    z768 = torch.randn(b, 768, t, requires_grad=True)
    probs = torch.softmax(logits, dim=-1)
    z_out = mod.decoder_adapter(z768, fc, flc, dr, probs)
    # Zero-init scales -> exact stock MOSS-v2 identity at step 0!
    assert torch.allclose(z_out, z768, atol=1e-6)
    # Gradients flow cleanly into adapter scales, hyper_editor, and depth_controller
    (z_out.pow(2).mean() + logits.pow(2).mean() * 0.01).backward()
    assert mod.decoder_adapter.weight_edit_scale.grad is not None
    assert mod.decoder_adapter.film_scale.grad is not None
