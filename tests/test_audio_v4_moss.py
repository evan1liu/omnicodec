"""Unit & bit-exact Rust rANS tests for OmniAudio-V4 (April 2026 MOSS-Audio-Tokenizer-v2 + Pretrained Causal Predictor)."""

from __future__ import annotations

import numpy as np
import torch

from omnicodec.neural.audio_moss_v4 import (
    OmniAudioPredictorV4,
    _pack_10bit_codes,
    _unpack_10bit_codes,
    quality_to_moss_nq,
)


def test_audio_v4_quality_dial_monotonic():
    nqs = [quality_to_moss_nq(q) for q in (0, 16, 32, 55, 80, 100)]
    assert nqs == sorted(nqs)
    assert 16 <= nqs[0] <= nqs[-1] == 32


def test_audio_v4_10bit_pack_unpack_exact():
    rng = np.random.default_rng(1234)
    for nq, t in ((20, 13), (28, 37), (32, 64)):
        codes = rng.integers(0, 1024, size=(nq, t), dtype=np.int32)
        packed = _pack_10bit_codes(codes)
        restored = _unpack_10bit_codes(packed, nq, t)
        assert np.array_equal(codes, restored)
        # Verify exact bit-tightness (<= 5 bytes padding)
        assert len(packed) <= (nq * t * 10 + 7) // 8 + 5


def test_audio_v4_causal_predictor_bit_exact_rans_roundtrip():
    torch.manual_seed(77)
    pred = OmniAudioPredictorV4(
        n_q=6,
        vocab_size=32,
        d_temp=32,
        n_temp_layers=2,
        n_temp_heads=4,
        d_depth=32,
        n_depth_layers=2,
        n_depth_heads=4,
        max_ctx_frames=32,
    ).eval()
    rng = np.random.default_rng(2026)
    codes = rng.integers(0, 32, size=(6, 15), dtype=np.int32)

    blob = pred.encode_codes_rans(codes, window_frames=8)
    decoded = pred.decode_codes_rans(blob, nq=6, t_tot=15, window_frames=8)
    assert np.array_equal(codes, decoded), "Causal audio rANS decode must be 100% bit-exact!"


def test_audio_v4_causal_predictor_training_loss_and_grads():
    torch.manual_seed(11)
    pred = OmniAudioPredictorV4(
        n_q=4,
        vocab_size=32,
        d_temp=32,
        n_temp_layers=1,
        n_temp_heads=2,
        d_depth=32,
        n_depth_layers=1,
        n_depth_heads=2,
        max_ctx_frames=16,
    ).train()
    codes = torch.randint(0, 32, (2, 4, 10), dtype=torch.long)
    ce, kbps = pred.forward_loss(codes)
    assert ce.item() > 0.0 and kbps > 0.0
    ce.backward()
    assert pred.temp_blocks[0].ffn[0].weight.grad is not None
    assert pred.depth_heads[0].weight.grad is not None
