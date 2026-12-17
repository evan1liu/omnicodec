"""Regression tests for OmniAudio-V7 chunked DAC encode/decode & mini-batched Prior."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import torch

from omnicodec.neural.audio_v7_codec import DAC_HOP, EDGE_PAD_44K, N_BOOKS_CH, OmniAudioV7Codec
from omnicodec.neural.audio_v7_prior import CHUNK_FRAMES, TOTAL_BOOKS, VOCAB_SIZE, BiHierAudioPriorV7


def test_bihier_prior_minibatched_roundtrip_bit_exact() -> None:
    torch.manual_seed(7)
    prior = BiHierAudioPriorV7(d_model=32, n_heads=2, n_layers=1).eval()
    t_total = CHUNK_FRAMES * 3 + 17
    rng = np.random.default_rng(7)
    codes = rng.integers(0, VOCAB_SIZE, size=(TOTAL_BOOKS, t_total), dtype=np.int64)
    nq_m = np.full(t_total, 4, dtype=np.uint8)
    nq_s = np.full(t_total, 2, dtype=np.uint8)

    orig_fn = prior._forward_pass_batched
    with patch.object(prior, "_forward_pass_batched", side_effect=lambda c, p, d: orig_fn(c, p, d, max_bs=1)):
        blob_batched = prior.compress_codes(codes, nq_m, nq_s, torch.device("cpu"))
    with patch.object(prior, "_forward_pass_batched", side_effect=lambda c, p, d: orig_fn(c, p, d, max_bs=64)):
        blob_single = prior.compress_codes(codes, nq_m, nq_s, torch.device("cpu"))
    assert blob_batched == blob_single

    with patch.object(prior, "_forward_pass_batched", side_effect=lambda c, p, d: orig_fn(c, p, d, max_bs=1)):
        rec, rec_m, rec_s = prior.decompress_codes(blob_batched, torch.device("cpu"))
    mask = BiHierAudioPriorV7.build_active_mask(nq_m, nq_s)
    assert np.array_equal(rec_m, nq_m) and np.array_equal(rec_s, nq_s) and np.array_equal(rec[mask], codes[mask])


def test_dac_chunked_encode_and_decode_exact_length_and_parity() -> None:
    class _FakeQuantizer:
        def decode_code(self, c: torch.Tensor) -> torch.Tensor:
            return c.float().unsqueeze(1) / 1024.0

        def out_proj(self, z: torch.Tensor) -> torch.Tensor:
            return z

    class _FakeDAC:
        def __init__(self) -> None:
            self.quantizer = type("Q", (), {"quantizers": [_FakeQuantizer() for _ in range(N_BOOKS_CH)]})()
            self.max_enc_len = self.max_dec_len = 0

        def encode(self, x: torch.Tensor):
            self.max_enc_len = max(self.max_enc_len, int(x.shape[-1]))
            t = x.shape[-1] // DAC_HOP
            codes = (torch.arange(t, dtype=torch.long) % 1024).view(1, 1, t).expand(1, N_BOOKS_CH, t).clone()
            return None, codes, None, None, None

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            self.max_dec_len = max(self.max_dec_len, int(z.shape[-1]))
            return z.repeat_interleave(DAC_HOP, dim=-1)

    codec = OmniAudioV7Codec.__new__(OmniAudioV7Codec)
    codec.device = torch.device("cpu")
    codec.dac = _FakeDAC()

    n_44 = 44100 * 18 + 137
    codes = codec._encode_mono_padded(torch.randn(1, n_44))
    expected_t = ((n_44 + 2 * EDGE_PAD_44K) + DAC_HOP - 1) // DAC_HOP
    assert codes.shape == (N_BOOKS_CH, expected_t) and codec.dac.max_enc_len <= (1024 + 64) * DAC_HOP

    wav = codec._decode_mono_var_depth(codes, np.full(expected_t, 4, dtype=np.uint8), n_44)
    assert wav.shape == (n_44,) and codec.dac.max_dec_len <= 1024 + 64


def test_polyphase_resample_48k_44k_without_torchaudio() -> None:
    from omnicodec.neural.audio_v7_codec import DAC_SR, OUT_SR, _resample_audio

    t = torch.arange(OUT_SR, dtype=torch.float32) / float(OUT_SR)
    sig = torch.stack([torch.sin(2.0 * np.pi * 440.0 * t), torch.cos(2.0 * np.pi * 880.0 * t)], dim=0)
    y44 = _resample_audio(sig, OUT_SR, DAC_SR)
    assert y44.shape == (2, DAC_SR) and y44.dtype == torch.float32
    y48 = _resample_audio(y44, DAC_SR, OUT_SR)
    assert y48.shape == (2, OUT_SR)
    # Interior 440/880 Hz tones should round-trip with >40 dB SNR
    diff = (sig[:, 1000:-1000] - y48[:, 1000:-1000]).pow(2).mean().item()
    assert diff < 1e-4
