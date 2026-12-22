"""Cross-hardware bit-exact parity tests for OmniAudio-V7 BiHierAudioPriorV7 rANS."""
from __future__ import annotations
import struct
from pathlib import Path
from unittest.mock import patch
import numpy as np, onnxruntime as ort, pytest, torch
from omnicodec.neural.audio_v7_codec import OmniAudioV7Codec, find_audio_v7_checkpoints
from omnicodec.neural.audio_v7_prior import CHUNK_FRAMES, TOTAL_BOOKS, VOCAB_SIZE, BiHierAudioPriorV7


def test_audio_prior_cross_device_and_perturbed_float32_zero_mismatches() -> None:
    torch.manual_seed(17)
    prior = BiHierAudioPriorV7(d_model=64, n_layers=2, n_heads=2).eval()
    rng, t_total = np.random.default_rng(17), CHUNK_FRAMES + 43
    codes = rng.integers(0, VOCAB_SIZE, size=(TOTAL_BOOKS, t_total), dtype=np.int64)
    nq_m, nq_s = rng.integers(2, 9, size=t_total, dtype=np.uint8), rng.integers(0, 6, size=t_total, dtype=np.uint8)
    mask = BiHierAudioPriorV7.build_active_mask(nq_m, nq_s)

    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    prior.to(dev)
    blob = prior.compress_codes(codes, nq_m, nq_s, dev)
    assert next(prior.parameters()).device.type == dev.type

    prior_cpu = BiHierAudioPriorV7(d_model=64, n_layers=2, n_heads=2).eval()
    prior_cpu.load_state_dict({k: v.cpu() for k, v in prior.state_dict().items()})
    orig_fwd, nrng = prior_cpu._forward_pass_batched, np.random.default_rng(999)
    noisy = lambda c, p, d, max_bs=32: {b: v + torch.from_numpy(nrng.uniform(-5e-5, 5e-5, size=v.shape).astype(np.float32)) for b, v in orig_fwd(c, p, d, max_bs=max_bs).items()}
    with patch.object(prior_cpu, "_forward_pass_batched", side_effect=noisy):
        dec_codes, dec_m, dec_s = prior_cpu.decompress_codes(blob, torch.device("cpu"))
    assert np.array_equal(dec_m, nq_m) and np.array_equal(dec_s, nq_s) and int((dec_codes[mask] != codes[mask]).sum()) == 0
    loss, bpt = prior.training_loss(torch.from_numpy(codes[:, :64]).unsqueeze(0).to(dev), torch.from_numpy(mask[:, :64]).unsqueeze(0).to(dev))
    assert loss.device.type == dev.type and np.isfinite(bpt)


def test_real_trained_audio_prior_mps_to_cpu_and_onnx_zero_mismatches() -> None:
    prior_p, flow_p = find_audio_v7_checkpoints()
    onnx_root = Path("models/exported_decoders")
    if prior_p is None or not (onnx_root / "audio_v7_prior/audio_v7_prior.fp32.onnx").exists():
        pytest.skip("Trained audio_v7 prior checkpoint or exported ONNX missing")

    ck = torch.load(prior_p, map_location="cpu", weights_only=False)
    prior_cpu = BiHierAudioPriorV7(**ck.get("cfg", {})).eval(); prior_cpu.load_state_dict(ck["state_dict"])
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    codec = OmniAudioV7Codec(device=dev, prior_ckpt=prior_p, flow_ckpt=flow_p)
    assert codec.prior is not None and next(codec.prior.parameters()).device.type == "cpu"

    t = np.arange(48_000 * 3, dtype=np.float32) / 48_000.0
    wav = np.stack([0.4 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1320 * t),
                    0.35 * np.sin(2 * np.pi * 554 * t) + 0.15 * np.cos(2 * np.pi * 880 * t)], axis=0)
    payload, _ = codec.encode(wav, sr=48_000, quality=32)
    _, _, _, _, b_len = struct.unpack("<4sBIII", payload[:17])
    body = payload[17 : 17 + b_len]
    ref_codes, ref_m, ref_s = prior_cpu.decompress_codes(body, torch.device("cpu"))
    mask = BiHierAudioPriorV7.build_active_mask(ref_m, ref_s)

    if dev.type == "mps":
        prior_mps = BiHierAudioPriorV7(**ck.get("cfg", {})).to("mps").eval(); prior_mps.load_state_dict(ck["state_dict"])
        mps_codes, _, _ = prior_mps.decompress_codes(body, torch.device("mps"), canonical_cpu=False)
        assert int((mps_codes[mask] != ref_codes[mask]).sum()) == 0

    from adapters.native_player.audio_video_numpy import decode_audio_v7_ort
    ref_wav, _ = codec.decode(payload, force_no_flow=True)
    prior_s = ort.InferenceSession(str(onnx_root / "audio_v7_prior/audio_v7_prior.fp32.onnx"), providers=["CPUExecutionProvider"])
    dac_s = ort.InferenceSession(str(onnx_root / "audio_v7_dac_decoder/audio_v7_dac_decoder.fp32.onnx"), providers=["CPUExecutionProvider"])
    ort_wav, sr = decode_audio_v7_ort(payload, prior_s, dac_s, None)
    assert sr == 48_000 and ort_wav.shape == ref_wav.shape
    psnr = 20.0 * np.log10(1.0 / max(float(np.sqrt(np.mean((ref_wav - ort_wav) ** 2))), 1e-12))
    assert psnr > 70.0, f"ONNX CPU audio decode PSNR too low ({psnr:.2f} dB) — rANS mismatch!"
