"""Audio Auto-Routing Neural Codecs:
  - Route A-1 (AUDIO_SPEECH): Kyutai Mimi (24kHz, 0.55-2.2 kbps) + bitpacking + Zstd
    -> ~80x-200x smaller than 128kbps MP3, ~1000x smaller than WAV!
  - Route A-2 (AUDIO_MUSIC): Meta EnCodec 32kHz (3-12 kbps) + bitpacking + Zstd
    -> ~12x-35x smaller than MP3, ~150x-300x smaller than WAV!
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
from omnicodec.metrics import get_device
from omnicodec.router import RouteDecision, route_audio

MIMI_MODEL_ID = "kyutai/mimi"
ENCODEC_MUSIC_MODEL_ID = "facebook/encodec_32khz"


def load_audio_file(path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Load any audio format (.wav, .mp3, .m4a, .flac, .ogg) as float32 mono array."""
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
        # Fallback to ffmpeg for MP3 / M4A / AAC / WebM audio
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
    # Convert to bit array (MSB first) and packbits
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
    weights = (1 << np.arange(bits - 1, -1, -1, dtype=np.int64))
    vals = np.sum(bit_matrix * weights[None, :], axis=1)
    return vals.reshape(shape)


@lru_cache(maxsize=1)
def _load_mimi() -> tuple[Any, torch.device]:
    from transformers import MimiModel

    # Mimi runs fastest and most reliably on CUDA or CPU (MPS has occasional conv1d quirks)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = MimiModel.from_pretrained(MIMI_MODEL_ID).to(device)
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
def _encode_mimi(waveform: np.ndarray, sr: int, quality: int) -> tuple[bytes, dict[str, Any]]:
    model, device = _load_mimi()
    target_sr = int(model.config.sampling_rate)  # 24000
    wav = _resample_np(waveform, sr, target_sr)
    orig_samples = len(wav)

    # Map quality 1..100 -> Mimi RVQ codebooks (4..16; 8 = 1.1 kbps sweet spot)
    q = max(1, min(100, int(quality)))
    if q <= 20:
        num_q = 4
    elif q <= 55:
        num_q = 8
    elif q <= 80:
        num_q = 12
    else:
        num_q = 16

    # Process in 30-second chunks to bound peak RAM cleanly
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

    codes_cat = np.concatenate(all_codes, axis=1)  # (num_q, T_total)
    packed = _pack_kbit_tokens(codes_cat, bits=11)  # codebook size 2048 -> 11 bits
    meta = {
        "codec": "mimi",
        "num_quantizers": int(num_q),
        "token_shape": [int(codes_cat.shape[0]), int(codes_cat.shape[1])],
        "token_bits": 11,
        "target_sr": target_sr,
        "num_samples": int(orig_samples),
    }
    return packed, meta


@torch.no_grad()
def _decode_mimi(blob: bytes, meta: dict[str, Any]) -> tuple[np.ndarray, int]:
    model, device = _load_mimi()
    shape = tuple(meta["token_shape"])
    bits = int(meta.get("token_bits", 11))
    target_sr = int(meta.get("target_sr", 24000))
    orig_samples = int(meta.get("num_samples", 0))

    codes = _unpack_kbit_tokens(blob, shape=shape, bits=bits)  # (Q, T)
    # Decode in chunks of 375 frames (~30s at 12.5 Hz)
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
def _encode_encodec_music(waveform: np.ndarray, sr: int, quality: int) -> tuple[bytes, dict[str, Any]]:
    processor, model, device = _load_encodec_music()
    target_sr = int(model.config.sampling_rate)  # 32000
    wav = _resample_np(waveform, sr, target_sr)
    orig_samples = len(wav)

    # EnCodec 32kHz supports bandwidths: 2.2, 4.4, 8.8 kbps (or 1.5/3/6/12 on 24kHz)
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
        # audio_codes: (num_chunks, batch, Q, T)
        codes = enc.audio_codes[0, 0].cpu().numpy()
        all_codes.append(codes)
        if enc.audio_scales and enc.audio_scales[0] is not None:
            scales.append(float(enc.audio_scales[0].item()))
        else:
            scales.append(1.0)

    codes_cat = np.concatenate(all_codes, axis=1)  # (Q, T_total)
    packed = _pack_kbit_tokens(codes_cat, bits=10)  # codebook size 1024 -> 10 bits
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


def encode_audio_array(
    waveform: np.ndarray,
    sample_rate: int,
    quality: int = 50,
    route_override: str | None = None,
    original_size_bytes: int = 0,
    original_format: str = "",
) -> tuple[OmniContainer, RouteDecision]:
    """Auto-route and compress an audio waveform using real neural audio codecs (no fallback)."""
    decision = route_audio(waveform, sample_rate, override=route_override)
    duration_ms = int(round((len(waveform) / float(max(1, sample_rate))) * 1000.0))

    if decision.route == OmniRoute.AUDIO_SPEECH:
        token_blob, meta = _encode_mimi(waveform, sample_rate, quality=quality)
        model_id = MIMI_MODEL_ID
    else:
        token_blob, meta = _encode_encodec_music(waveform, sample_rate, quality=quality)
        model_id = ENCODEC_MUSIC_MODEL_ID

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
    container.add_chunk(ChunkType.AUDIO_TOKENS, token_blob, compress=True)
    return container, decision


def decode_audio_container(container: OmniContainer) -> tuple[np.ndarray, int]:
    """Decode an audio .omni container back into a float32 waveform and sample rate."""
    blob = container.get_chunk(ChunkType.AUDIO_TOKENS)
    if blob is None:
        raise ValueError("Missing AUDIO_TOKENS chunk in audio .omni container")
    codec = container.header.extra.get("codec", "mimi")
    if codec == "mimi":
        return _decode_mimi(blob, container.header.extra)
    if codec == "encodec_32khz":
        return _decode_encodec_music(blob, container.header.extra)
    raise ValueError(f"Unknown audio codec in container: {codec!r}")
