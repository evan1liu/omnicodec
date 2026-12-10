"""Audio Auto-Routing Neural Codecs (Zero Fake Fallbacks):
  - Route A-1 (AUDIO_SPEECH): Kyutai Mimi (24 kHz, 12.5 Hz, 0.55-2.2 kbps)
      + OmniAudioPrior (Causal Transformer future-predictor + bit-exact Rust rANS)
      -> ~80x-250x smaller than 128 kbps MP3, ~600x-1000x smaller than WAV!
  - Route A-2 (AUDIO_MUSIC): Descript Audio Codec (DAC 44.1 kHz, 3.4-7.8 kbps)
      -> Full 22 kHz hi-fi bandwidth, crisp cymbals & stereo/harmonic detail!
  - Route A-3 (AUDIO_AMBIENT_SFX): Descript Audio Codec (DAC 44.1 kHz, 1.7-4.3 kbps)
      -> Adaptive transient-preserving mode for animal sounds, rain/birds/nature
         ambience, and movie foley/SFX up to 22 kHz without metallic speech artifacts!
  (Legacy `encodec_32khz` `.omni` containers remain 100% decodable.)
"""

from __future__ import annotations

import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.neural.audio_prior import OmniAudioPrior, find_audio_prior_checkpoint
from omnicodec.router import RouteDecision, route_audio

MIMI_MODEL_ID = "kyutai/mimi"
DAC_44KHZ_MODEL_ID = "descript/dac_44khz"
ENCODEC_MUSIC_MODEL_ID = "facebook/encodec_32khz"


def load_audio_file(path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Load any audio format (.wav, .mp3, .m4a, .flac, .ogg, .aac, .opus) as float32 mono."""
    p = Path(path)
    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1).astype(np.float32)
        if target_sr is not None and sr != target_sr:
            data = _resample_np(data, sr, target_sr)
            sr = target_sr
        return data, sr
    except Exception:
        sr_out = target_sr or 24000
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(p),
                "-ac",
                "1",
                "-ar",
                str(sr_out),
                "-f",
                "wav",
                tmp.name,
            ]
            subprocess.run(cmd, check=True)
            data, sr = sf.read(tmp.name, dtype="float32", always_2d=False)
            return data.astype(np.float32), sr


def save_audio_file(path: str | Path, waveform: np.ndarray, sample_rate: int) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(waveform.astype(np.float32), -1.0, 1.0)
    if p.suffix.lower() == ".wav":
        sf.write(str(p), clipped, sample_rate, subtype="PCM_16")
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            sf.write(tmp.name, clipped, sample_rate, subtype="PCM_16")
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", tmp.name, str(p)],
                check=True,
            )


def _resample_np(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return resample_poly(audio.astype(np.float32), up, down).astype(np.float32)


def _pack_kbit_tokens(tokens: np.ndarray, bits: int) -> bytes:
    """Pack unsigned integer tokens (0 .. 2^bits - 1) tightly into bytes."""
    flat = tokens.astype(np.uint64).ravel()
    n = len(flat)
    if n == 0:
        return b""
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    bit_matrix = ((flat[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    packed = np.packbits(bit_matrix.ravel())
    return packed.tobytes()


def _unpack_kbit_tokens(blob: bytes, shape: tuple[int, ...], bits: int) -> np.ndarray:
    total = int(np.prod(shape))
    if total == 0:
        return np.zeros(shape, dtype=np.int64)
    raw_bits = np.unpackbits(np.frombuffer(blob, dtype=np.uint8))[: total * bits]
    bit_matrix = raw_bits.reshape((total, bits)).astype(np.int64)
    weights = 1 << np.arange(bits - 1, -1, -1, dtype=np.int64)
    vals = np.sum(bit_matrix * weights[None, :], axis=1)
    return vals.reshape(shape)


@lru_cache(maxsize=1)
def _load_mimi() -> tuple[Any, torch.device]:
    from transformers import MimiModel

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = MimiModel.from_pretrained(MIMI_MODEL_ID).to(device)
    model.eval()
    return model, device


@lru_cache(maxsize=2)
def _load_audio_prior(ckpt_path: str) -> OmniAudioPrior:
    return OmniAudioPrior.load_checkpoint(ckpt_path, device="cpu")


@lru_cache(maxsize=1)
def _load_dac_44khz() -> tuple[Any, torch.device]:
    from transformers import DacModel

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = DacModel.from_pretrained(DAC_44KHZ_MODEL_ID).to(device)
    model.eval()
    return model, device


@lru_cache(maxsize=1)
def _load_encodec_music() -> tuple[Any, Any, torch.device]:
    from transformers import AutoProcessor, EncodecModel

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    processor = AutoProcessor.from_pretrained(ENCODEC_MUSIC_MODEL_ID)
    model = EncodecModel.from_pretrained(ENCODEC_MUSIC_MODEL_ID).to(device)
    model.eval()
    return processor, model, device


@torch.no_grad()
def _encode_mimi(waveform: np.ndarray, sr: int, quality: int) -> tuple[bytes, dict[str, Any], bool]:
    """Encode human speech via Kyutai Mimi + optional OmniAudioPrior causal rANS."""
    model, device = _load_mimi()
    target_sr = int(model.config.sampling_rate)  # 24000
    wav = _resample_np(waveform, sr, target_sr)
    orig_samples = len(wav)

    q = max(1, min(100, int(quality)))
    if q <= 20:
        num_q = 4
    elif q <= 55:
        num_q = 8
    elif q <= 80:
        num_q = 12
    else:
        num_q = 16

    chunk_len = target_sr * 30
    all_codes: list[np.ndarray] = []
    for start in range(0, orig_samples, chunk_len):
        seg = wav[start : start + chunk_len]
        if len(seg) < 1920:
            seg = np.pad(seg, (0, 1920 - len(seg)))
        inp = torch.from_numpy(seg).float().unsqueeze(0).unsqueeze(0).to(device)
        enc = model.encode(inp, num_quantizers=num_q)
        codes = enc.audio_codes[0].cpu().numpy()  # (num_q, T)
        all_codes.append(codes)

    codes_cat = np.concatenate(all_codes, axis=1).astype(np.int64)  # (num_q, T_total)

    prior_ckpt = find_audio_prior_checkpoint("mimi")
    if prior_ckpt is not None:
        prior = _load_audio_prior(str(prior_ckpt))
        rans_blob = prior.compress_tokens(codes_cat)
        raw_packed = _pack_kbit_tokens(codes_cat, bits=11)
        if len(rans_blob) < len(raw_packed):
            meta = {
                "codec": "mimi",
                "entropy_coder": "omni_audio_prior_rans",
                "num_quantizers": int(num_q),
                "token_shape": [int(codes_cat.shape[0]), int(codes_cat.shape[1])],
                "token_bits": 11,
                "target_sr": target_sr,
                "num_samples": int(orig_samples),
                "raw_token_bytes": len(raw_packed),
                "rans_token_bytes": len(rans_blob),
            }
            return rans_blob, meta, False  # rANS bitstream is already entropy-coded

    packed = _pack_kbit_tokens(codes_cat, bits=11)
    meta = {
        "codec": "mimi",
        "entropy_coder": "bitpack_zstd",
        "num_quantizers": int(num_q),
        "token_shape": [int(codes_cat.shape[0]), int(codes_cat.shape[1])],
        "token_bits": 11,
        "target_sr": target_sr,
        "num_samples": int(orig_samples),
    }
    return packed, meta, True


@torch.no_grad()
def _decode_mimi(blob: bytes, meta: dict[str, Any]) -> tuple[np.ndarray, int]:
    model, device = _load_mimi()
    shape = tuple(meta["token_shape"])
    bits = int(meta.get("token_bits", 11))
    target_sr = int(meta.get("target_sr", 24000))
    orig_samples = int(meta.get("num_samples", 0))

    if meta.get("entropy_coder") == "omni_audio_prior_rans":
        prior_ckpt = find_audio_prior_checkpoint("mimi")
        if prior_ckpt is None:
            raise FileNotFoundError(
                "This .omni speech file was entropy-coded with OmniAudioPrior, "
                "but models/omni_audio_prior_mimi.pt was not found."
            )
        prior = _load_audio_prior(str(prior_ckpt))
        codes = prior.decompress_tokens(blob)
    else:
        codes = _unpack_kbit_tokens(blob, shape=shape, bits=bits)  # (Q, T)

    t_total = codes.shape[1]
    step = 375
    pieces: list[np.ndarray] = []
    for start in range(0, t_total, step):
        seg_codes = torch.from_numpy(codes[:, start : start + step]).long().unsqueeze(0).to(device)
        dec = model.decode(seg_codes)
        audio = dec.audio_values[0, 0].float().cpu().numpy()
        pieces.append(audio)

    out = np.concatenate(pieces, axis=0) if pieces else np.zeros(0, dtype=np.float32)
    if orig_samples > 0:
        out = out[:orig_samples]
    return out.astype(np.float32), target_sr


@torch.no_grad()
def _encode_dac_44khz(
    waveform: np.ndarray,
    sr: int,
    quality: int,
    ambient_mode: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Encode Music or Ambient/Animal/SFX audio via Descript Audio Codec (44.1 kHz RVQ)."""
    model, device = _load_dac_44khz()
    target_sr = int(getattr(model.config, "sampling_rate", 44100))
    wav = _resample_np(waveform, sr, target_sr)
    orig_samples = len(wav)

    q = max(1, min(100, int(quality)))
    if ambient_mode:
        # Animal sounds, nature ambience, rain, SFX: fewer codebooks still preserve 22 kHz transients!
        if q <= 25:
            num_q = 2
        elif q <= 55:
            num_q = 3
        elif q <= 80:
            num_q = 4
        else:
            num_q = 6
    else:
        # Rich music: higher codebook allocation for crystal-clear instruments & harmonics
        if q <= 25:
            num_q = 4
        elif q <= 55:
            num_q = 6
        elif q <= 80:
            num_q = 8
        else:
            num_q = 9

    chunk_len = target_sr * 15
    all_codes: list[np.ndarray] = []
    for start in range(0, orig_samples, chunk_len):
        seg = wav[start : start + chunk_len]
        if len(seg) < 1024:
            seg = np.pad(seg, (0, 1024 - len(seg)))
        inp = torch.from_numpy(seg).float().unsqueeze(0).unsqueeze(0).to(device)
        enc = model.encode(inp, n_quantizers=num_q)
        codes = enc.audio_codes[0].cpu().numpy()  # (num_q, T)
        all_codes.append(codes)

    codes_cat = np.concatenate(all_codes, axis=1)  # (num_q, T_total)
    packed = _pack_kbit_tokens(codes_cat, bits=10)  # DAC codebook size = 1024 -> 10 bits
    meta = {
        "codec": "dac_44khz",
        "mode": "ambient_sfx" if ambient_mode else "music_hifi",
        "num_quantizers": int(num_q),
        "token_shape": [int(codes_cat.shape[0]), int(codes_cat.shape[1])],
        "token_bits": 10,
        "target_sr": target_sr,
        "num_samples": int(orig_samples),
    }
    return packed, meta


@torch.no_grad()
def _decode_dac_44khz(blob: bytes, meta: dict[str, Any]) -> tuple[np.ndarray, int]:
    model, device = _load_dac_44khz()
    shape = tuple(meta["token_shape"])
    bits = int(meta.get("token_bits", 10))
    target_sr = int(meta.get("target_sr", 44100))
    orig_samples = int(meta.get("num_samples", 0))

    codes = _unpack_kbit_tokens(blob, shape=shape, bits=bits)  # (Q, T)
    t_total = codes.shape[1]
    step = 1300  # ~15s at 86.13 Hz
    pieces: list[np.ndarray] = []
    for start in range(0, t_total, step):
        seg_codes = torch.from_numpy(codes[:, start : start + step]).long().unsqueeze(0).to(device)
        dec = model.decode(audio_codes=seg_codes)
        audio = dec.audio_values[0].float().cpu().numpy()
        if audio.ndim > 1:
            audio = audio[0]
        pieces.append(audio)

    out = np.concatenate(pieces, axis=0) if pieces else np.zeros(0, dtype=np.float32)
    if orig_samples > 0:
        out = out[:orig_samples]
    return out.astype(np.float32), target_sr


@torch.no_grad()
def _encode_encodec_music(waveform: np.ndarray, sr: int, quality: int) -> tuple[bytes, dict[str, Any]]:
    processor, model, device = _load_encodec_music()
    target_sr = int(model.config.sampling_rate)  # 32000
    wav = _resample_np(waveform, sr, target_sr)
    orig_samples = len(wav)

    q = max(1, min(100, int(quality)))
    supported = list(getattr(model.config, "target_bandwidths", [2.2, 4.4, 8.8]))
    if q <= 30:
        bw = supported[0]
    elif q <= 70:
        bw = supported[min(1, len(supported) - 1)]
    else:
        bw = supported[-1]

    chunk_len = target_sr * 20
    all_codes: list[np.ndarray] = []
    scales: list[float] = []
    for start in range(0, orig_samples, chunk_len):
        seg = wav[start : start + chunk_len]
        if len(seg) < 1024:
            seg = np.pad(seg, (0, 1024 - len(seg)))
        inputs = processor(raw_audio=seg, sampling_rate=target_sr, return_tensors="pt")
        inp = inputs["input_values"].to(device)
        enc = model.encode(inp, inputs.get("padding_mask", None), bandwidth=bw)
        codes = enc.audio_codes[0, 0].cpu().numpy()
        all_codes.append(codes)
        if enc.audio_scales and enc.audio_scales[0] is not None:
            scales.append(float(enc.audio_scales[0].item()))
        else:
            scales.append(1.0)

    codes_cat = np.concatenate(all_codes, axis=1)
    packed = _pack_kbit_tokens(codes_cat, bits=10)
    meta = {
        "codec": "encodec_32khz",
        "bandwidth_kbps": float(bw),
        "token_shape": [int(codes_cat.shape[0]), int(codes_cat.shape[1])],
        "chunk_frame_lengths": [int(c.shape[1]) for c in all_codes],
        "scales": scales,
        "token_bits": 10,
        "target_sr": target_sr,
        "num_samples": int(orig_samples),
    }
    return packed, meta


@torch.no_grad()
def _decode_encodec_music(blob: bytes, meta: dict[str, Any]) -> tuple[np.ndarray, int]:
    _, model, device = _load_encodec_music()
    shape = tuple(meta["token_shape"])
    bits = int(meta.get("token_bits", 10))
    target_sr = int(meta.get("target_sr", 32000))
    orig_samples = int(meta.get("num_samples", 0))
    chunk_lens = meta.get("chunk_frame_lengths", [shape[1]])
    scales = meta.get("scales", [1.0] * len(chunk_lens))

    codes = _unpack_kbit_tokens(blob, shape=shape, bits=bits)
    pieces: list[np.ndarray] = []
    offset = 0
    for clen, sc in zip(chunk_lens, scales):
        seg = codes[:, offset : offset + clen]
        offset += clen
        c_tensor = torch.from_numpy(seg).long().unsqueeze(0).unsqueeze(0).to(device)
        s_tensor = [torch.tensor([[sc]], device=device, dtype=torch.float32)]
        dec = model.decode(c_tensor, s_tensor)
        audio = dec.audio_values[0, 0].float().cpu().numpy()
        pieces.append(audio)

    out = np.concatenate(pieces, axis=0) if pieces else np.zeros(0, dtype=np.float32)
    if orig_samples > 0:
        out = out[:orig_samples]
    return out.astype(np.float32), target_sr


def _encode_single_audio_segment(
    waveform: np.ndarray,
    sample_rate: int,
    quality: int,
    route: OmniRoute,
) -> tuple[bytes, dict[str, Any], bool, str]:
    if route == OmniRoute.AUDIO_SPEECH:
        token_blob, meta, compress_chunk = _encode_mimi(waveform, sample_rate, quality=quality)
        model_id = (
            f"{MIMI_MODEL_ID}+omni-audio-prior-rans"
            if meta.get("entropy_coder") == "omni_audio_prior_rans"
            else MIMI_MODEL_ID
        )
        return token_blob, meta, compress_chunk, model_id
    if route == OmniRoute.AUDIO_AMBIENT_SFX:
        token_blob, meta = _encode_dac_44khz(waveform, sample_rate, quality=quality, ambient_mode=True)
        return token_blob, meta, True, f"{DAC_44KHZ_MODEL_ID} (ambient/sfx)"
    token_blob, meta = _encode_dac_44khz(waveform, sample_rate, quality=quality, ambient_mode=False)
    return token_blob, meta, True, DAC_44KHZ_MODEL_ID


def _decode_single_audio_segment(blob: bytes, meta: dict[str, Any]) -> tuple[np.ndarray, int]:
    codec = meta.get("codec", "mimi")
    if codec == "mimi":
        return _decode_mimi(blob, meta)
    if codec == "dac_44khz":
        return _decode_dac_44khz(blob, meta)
    if codec == "encodec_32khz":
        return _decode_encodec_music(blob, meta)
    raise ValueError(f"Unknown audio codec in container: {codec!r}")


def _segment_mixed_audio(
    waveform: np.ndarray,
    sample_rate: int,
    window_sec: float = 6.0,
) -> list[tuple[int, int, RouteDecision]]:
    """Slice long audio (>12s) into energy-aligned segments, route each independently,
    and merge adjacent segments that share the same optimal neural route (Opus-style!).
    """
    n = len(waveform)
    win = int(round(window_sec * sample_rate))
    if n < int(sample_rate * 12.0) or win < sample_rate * 2:
        return [(0, n, route_audio(waveform, sample_rate))]

    # Find quiet cut points near each window boundary (+/- 0.75s) to prevent splice clicks
    cuts = [0]
    pos = win
    margin = int(sample_rate * 0.75)
    while pos < n - int(sample_rate * 3.0):
        lo = max(cuts[-1] + sample_rate, pos - margin)
        hi = min(n - sample_rate, pos + margin)
        seg = np.abs(waveform[lo:hi])
        if len(seg) > 256:
            # 20ms smoothed energy minimum
            k = max(16, int(sample_rate * 0.02))
            csum = np.cumsum(np.pad(seg, (1, 0)))
            smooth = (csum[k:] - csum[:-k]) / float(k)
            best_idx = lo + int(np.argmin(smooth)) + k // 2
        else:
            best_idx = pos
        cuts.append(best_idx)
        pos = best_idx + win
    cuts.append(n)

    raw_segs: list[tuple[int, int, RouteDecision]] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        dec = route_audio(waveform[a:b], sample_rate)
        if raw_segs and raw_segs[-1][2].route == dec.route:
            # Merge adjacent same-route segments cleanly
            prev_a, _, prev_dec = raw_segs[-1]
            raw_segs[-1] = (prev_a, b, prev_dec)
        else:
            raw_segs.append((a, b, dec))
    return raw_segs


def encode_audio_array(
    waveform: np.ndarray,
    sample_rate: int,
    quality: int = 50,
    route_override: str | None = None,
    original_size_bytes: int = 0,
    original_format: str = "",
) -> tuple[OmniContainer, RouteDecision]:
    """Auto-route (including per-segment mixed dialogue+music+ambience switching!)
    and compress an audio waveform using real neural audio codecs (no fallback).
    """
    duration_ms = int(round((len(waveform) / float(max(1, sample_rate))) * 1000.0))

    # Per-segment mixed-content routing for long tracks (e.g., movie dialogue + music + nature)
    if route_override is None and len(waveform) >= int(sample_rate * 12.0):
        segs = _segment_mixed_audio(waveform, sample_rate)
        if len(segs) > 1:
            seg_metas: list[dict[str, Any]] = []
            chunks_to_add: list[tuple[bytes, bool]] = []
            max_sr = 24000
            routes_used: list[str] = []
            for a, b, seg_dec in segs:
                blob, smeta, comp_flag, _ = _encode_single_audio_segment(
                    waveform[a:b], sample_rate, quality=quality, route=seg_dec.route
                )
                smeta["route"] = seg_dec.route.name
                smeta["start_sec"] = round(a / float(sample_rate), 2)
                smeta["end_sec"] = round(b / float(sample_rate), 2)
                seg_metas.append(smeta)
                chunks_to_add.append((blob, comp_flag))
                max_sr = max(max_sr, int(smeta.get("target_sr", 24000)))
                routes_used.append(seg_dec.route.name)

            # Pick dominant route by duration as container headline route
            dom_seg = max(segs, key=lambda x: x[1] - x[0])
            dom_dec = RouteDecision(
                route=dom_seg[2].route,
                confidence=0.92,
                reason=(
                    f"Mixed-audio scene switching ({len(segs)} segments: "
                    f"{' -> '.join(routes_used[:5])}{'...' if len(routes_used) > 5 else ''})"
                ),
                features=dom_seg[2].features,
            )
            header = OmniHeader(
                route=dom_dec.route,
                quality=max(1, min(100, int(quality))),
                sample_rate=max_sr,
                channels=1,
                duration_ms=duration_ms,
                original_size_bytes=original_size_bytes,
                original_format=original_format,
                model_id="omni-audio-segmented (mimi+prior / dac44k)",
                extra={
                    "segmented": True,
                    "segments": seg_metas,
                    "router_reason": dom_dec.reason,
                    "router_confidence": dom_dec.confidence,
                    "router_features": dom_dec.features,
                },
            )
            container = OmniContainer(header=header)
            for blob, comp_flag in chunks_to_add:
                container.add_chunk(ChunkType.AUDIO_TOKENS, blob, compress=comp_flag)
            return container, dom_dec

    decision = route_audio(waveform, sample_rate, override=route_override)
    token_blob, meta, compress_chunk, model_id = _encode_single_audio_segment(
        waveform, sample_rate, quality=quality, route=decision.route
    )

    header = OmniHeader(
        route=decision.route,
        quality=max(1, min(100, int(quality))),
        sample_rate=int(meta["target_sr"]),
        channels=1,
        duration_ms=duration_ms,
        original_size_bytes=original_size_bytes,
        original_format=original_format,
        model_id=model_id,
        extra={
            **meta,
            "router_reason": decision.reason,
            "router_confidence": decision.confidence,
            "router_features": decision.features,
        },
    )
    container = OmniContainer(header=header)
    container.add_chunk(ChunkType.AUDIO_TOKENS, token_blob, compress=compress_chunk)
    return container, decision


def decode_audio_container(container: OmniContainer) -> tuple[np.ndarray, int]:
    """Decode a single-route or multi-segment mixed audio .omni container cleanly."""
    if container.header.extra.get("segmented"):
        blobs = container.get_chunks(ChunkType.AUDIO_TOKENS)
        seg_metas = container.header.extra.get("segments", [])
        if not blobs or len(blobs) != len(seg_metas):
            raise ValueError("Corrupted segmented audio .omni container")
        target_sr = int(container.header.sample_rate or 44100)
        xfade = max(16, int(target_sr * 0.015))  # 15 ms smooth cosine crossfade
        decoded_parts: list[np.ndarray] = []
        for blob, smeta in zip(blobs, seg_metas):
            w, sr = _decode_single_audio_segment(blob, smeta)
            if sr != target_sr:
                w = _resample_np(w, sr, target_sr)
            decoded_parts.append(w)

        out = decoded_parts[0]
        for nxt in decoded_parts[1:]:
            ov = min(xfade, len(out) // 2, len(nxt) // 2)
            if ov > 8:
                t = np.linspace(0.0, np.pi, ov, dtype=np.float32)
                fade_out = 0.5 * (1.0 + np.cos(t))
                fade_in = 1.0 - fade_out
                blended = out[-ov:] * fade_out + nxt[:ov] * fade_in
                out = np.concatenate([out[:-ov], blended, nxt[ov:]], axis=0)
            else:
                out = np.concatenate([out, nxt], axis=0)
        return out.astype(np.float32), target_sr

    blob = container.get_chunk(ChunkType.AUDIO_TOKENS)
    if blob is None:
        raise ValueError("Missing AUDIO_TOKENS chunk in audio .omni container")
    return _decode_single_audio_segment(blob, container.header.extra)
