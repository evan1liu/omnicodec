"""Unified Neural Audio Codec (OmniAudio-V4: April 2026 OpenMOSS MOSS-Audio-Tokenizer-v2 + Pretrained Causal Predictor).

ONE generalized end-to-end 48 kHz Native Stereo neural audio codec for ALL real-world sound
(studio music, speech, meetings, movies, ambient nature, sound effects) — ZERO legacy models,
ZERO hand-coded speech/music/silence routers, and native streaming chunk decode (<0.2s start!).
"""

from __future__ import annotations

import hashlib
import math
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import soundfile as sf

from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.metrics import get_device
from omnicodec.neural.audio_moss_v4 import (
    AUDIO_V4_CHANNELS,
    AUDIO_V4_DOWNSAMPLE,
    AUDIO_V4_SAMPLE_RATE,
    MAGIC_AUD4,
    OmniAudioV4Codec,
    _unpack_10bit_codes,
    find_audio_v4_predictor_checkpoint,
)
from omnicodec.router import RouteDecision, route_audio

_AUDIO_PROGRESS_CB: Callable[[float, str], None] | None = None
_AUDIO_V4_CODEC: OmniAudioV4Codec | None = None
_AUDIO_V4_PRED_MTIME: float = 0.0


def set_audio_progress_callback(cb: Callable[[float, str], None] | None) -> None:
    global _AUDIO_PROGRESS_CB
    _AUDIO_PROGRESS_CB = cb


def _emit_audio_progress(pct: float, msg: str) -> None:
    if _AUDIO_PROGRESS_CB is not None:
        try:
            _AUDIO_PROGRESS_CB(float(pct), str(msg))
        except Exception:
            pass


def clear_audio_codec_cache() -> None:
    global _AUDIO_V4_CODEC, _AUDIO_V4_PRED_MTIME
    _AUDIO_V4_CODEC = None
    _AUDIO_V4_PRED_MTIME = 0.0


def _get_audio_v4_codec() -> OmniAudioV4Codec:
    global _AUDIO_V4_CODEC, _AUDIO_V4_PRED_MTIME
    pred_p = find_audio_v4_predictor_checkpoint()
    mt = pred_p.stat().st_mtime if pred_p is not None else 0.0
    if _AUDIO_V4_CODEC is None or mt != _AUDIO_V4_PRED_MTIME:
        _AUDIO_V4_CODEC = OmniAudioV4Codec(device=get_device(), load_predictor=True)
        _AUDIO_V4_PRED_MTIME = mt
    return _AUDIO_V4_CODEC


def _resample_np(data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or data.size == 0:
        return data.astype(np.float32, copy=False)
    import scipy.signal as sig

    g = math.gcd(int(orig_sr), int(target_sr))
    up, down = int(target_sr) // g, int(orig_sr) // g
    if data.ndim == 1:
        return sig.resample_poly(data, up, down).astype(np.float32)
    ch_out = [sig.resample_poly(data[:, c], up, down) for c in range(data.shape[1])]
    return np.stack(ch_out, axis=1).astype(np.float32)


def load_audio_file(
    path: str | Path,
    target_sr: int | None = AUDIO_V4_SAMPLE_RATE,
    preserve_stereo: bool = True,
    max_seconds: float | None = None,
) -> tuple[np.ndarray, int]:
    """Load any audio format (.wav, .mp3, .m4a, .flac, .ogg, .aac, .opus) as float32."""
    p = Path(path)
    try:
        info = sf.info(str(p))
        use_sf = target_sr is None or info.samplerate == target_sr or info.duration <= 60.0
        if use_sf:
            frames_to_read = int(round(max_seconds * info.samplerate)) if max_seconds is not None else -1
            data, sr = sf.read(str(p), frames=frames_to_read, dtype="float32", always_2d=False)
            if data.ndim > 1:
                if preserve_stereo and data.shape[1] >= 2:
                    data = data[:, :2].astype(np.float32)
                else:
                    data = np.mean(data, axis=1).astype(np.float32)
            if target_sr is not None and sr != target_sr:
                data = _resample_np(data, sr, target_sr)
                sr = target_sr
            return data, sr
    except Exception:
        pass

    sr_out = target_sr or AUDIO_V4_SAMPLE_RATE
    cmd = ["ffmpeg", "-y", "-v", "error", "-threads", "0", "-i", str(p)]
    if max_seconds is not None:
        cmd += ["-t", f"{max_seconds:.3f}"]
    ch_out = 2 if preserve_stereo else 1
    cmd += ["-ac", str(ch_out), "-ar", str(sr_out), "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
    raw = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)
    if ch_out == 2:
        n_frames = len(raw) // 2
        return raw[: n_frames * 2].reshape(n_frames, 2), sr_out
    return raw, sr_out


def save_audio_file(path: str | Path, waveform: np.ndarray, sample_rate: int) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(waveform.astype(np.float32), -1.0, 1.0)
    if p.suffix.lower() == ".wav":
        sf.write(str(p), clipped, sample_rate, subtype="PCM_16")
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            sf.write(tmp.name, clipped, sample_rate, subtype="PCM_16")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp.name, str(p)], check=True)


def _to_stereo_48k_channels_first(waveform: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
    """Normalize `(N,)` or `(N, C)` float32 audio -> `(2, N_48k)` float32 stereo at 48 kHz."""
    w = np.asarray(waveform, dtype=np.float32)
    orig_ch = 1 if w.ndim == 1 else int(w.shape[1])
    if sample_rate != AUDIO_V4_SAMPLE_RATE:
        w = _resample_np(w, sample_rate, AUDIO_V4_SAMPLE_RATE)
    if w.ndim == 1:
        stereo = np.stack([w, w], axis=0)
    else:
        if w.shape[1] >= 2:
            stereo = w[:, :2].T.copy()
        else:
            stereo = np.stack([w[:, 0], w[:, 0]], axis=0)
    return stereo, orig_ch


def encode_audio_array(
    waveform: np.ndarray,
    sample_rate: int,
    quality: int = 32,
    route_override: str | None = None,
    original_size_bytes: int = 0,
    original_format: str = "",
) -> tuple[OmniContainer, RouteDecision]:
    """Encode any waveform into `.omni` via OmniAudio-V4 (April 2026 MOSS-Audio-Tokenizer-v2 + Causal Predictor)."""
    decision = route_audio(waveform, sample_rate, override=route_override)
    _emit_audio_progress(15.0, "Preparing 48 kHz stereo audio stream…")
    stereo, orig_ch = _to_stereo_48k_channels_first(waveform, sample_rate)
    orig_samples = int(stereo.shape[1])
    dur_ms = int(round((orig_samples / float(AUDIO_V4_SAMPLE_RATE)) * 1000.0))

    codec = _get_audio_v4_codec()
    _emit_audio_progress(40.0, "Encoding 48 kHz stereo neural tokens (MOSS-v2)…")
    blob, meta = codec.encode_stereo_48k(stereo, quality=quality)
    _emit_audio_progress(95.0, "Finalizing .omni audio container…")

    pred_p = find_audio_v4_predictor_checkpoint()
    model_sha8 = hashlib.sha256(pred_p.read_bytes()).hexdigest()[:8] if pred_p is not None else "raw10bit"
    header = OmniHeader(
        route=decision.route,
        quality=int(quality),
        sample_rate=AUDIO_V4_SAMPLE_RATE,
        channels=orig_ch,
        duration_ms=dur_ms,
        original_size_bytes=int(original_size_bytes),
        original_format=str(original_format),
        model_id="omni-audio-v4-moss-v2-predictor-rans",
        extra={
            "codec": "omni_audio_v4_moss_v2",
            "actual_engine": "OmniAudio-V4 (April 2026 OpenMOSS MOSS-Audio-Tokenizer-v2 48 kHz Stereo + Pretrained Causal Predictor)",
            "orig_channels": orig_ch,
            "model_sha8": model_sha8,
            **meta,
        },
    )
    container = OmniContainer(header=header)
    container.add_chunk(ChunkType.AUDIO_TOKENS, blob, compress=False)
    return container, decision


def decode_audio_container(container: OmniContainer, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
    """Decode an OmniAudio-V4 `.omni` container -> `(N, 2)` or `(N,)` float32 waveform at 48 kHz."""
    blob = container.get_chunk(ChunkType.AUDIO_TOKENS)
    if blob is None:
        raise ValueError("Missing AUDIO_TOKENS chunk in .omni container")
    if blob[:4] != MAGIC_AUD4:
        raise ValueError("Unsupported legacy audio stream; re-compress with OmniAudio-V4.")
    codec = _get_audio_v4_codec()
    wav_2n, sr = codec.decode_stereo_48k(blob, max_seconds=max_seconds)
    orig_ch = int(container.header.extra.get("orig_channels", container.header.channels or 2))
    if orig_ch == 1:
        return np.mean(wav_2n, axis=0).astype(np.float32), sr
    return wav_2n.T.copy(), sr


# ---------------------------------------------------------------------------
# Real Streaming Audio Playback (<0.2s first-byte WAV chunks + random seek!)
# ---------------------------------------------------------------------------


def make_streaming_wav_header(sample_rate: int, channels: int, total_samples: int | None = None) -> bytes:
    """Build a valid RIFF PCM16 WAV header suitable for immediate progressive browser playback."""
    bits_per_sample = 16
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    data_bytes = (
        int(total_samples) * block_align
        if total_samples is not None and total_samples > 0
        else 0x7FFFF000
    )
    riff_size = min(0xFFFFFFFF, 36 + data_bytes)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        min(0xFFFFFFFF, data_bytes),
    )


def get_audio_stream_info(container: OmniContainer) -> dict[str, Any]:
    blob = container.get_chunk(ChunkType.AUDIO_TOKENS)
    if blob is None or blob[:4] != MAGIC_AUD4:
        return {
            "sample_rate": int(container.header.sample_rate or AUDIO_V4_SAMPLE_RATE),
            "channels": int(container.header.channels or AUDIO_V4_CHANNELS),
            "duration_sec": round(float(container.header.duration_ms or 0) / 1000.0, 3),
            "codec": "omni_audio_v4_moss_v2",
            "streamable": False,
        }
    _, nq, coded_flag, window_frames, t_len, _, orig_samples = struct.unpack(">4sBBHIfI", blob[:20])
    ch = int(container.header.extra.get("orig_channels", container.header.channels or 2))
    return {
        "sample_rate": AUDIO_V4_SAMPLE_RATE,
        "channels": ch,
        "total_samples": int(orig_samples),
        "duration_sec": round(float(orig_samples) / float(AUDIO_V4_SAMPLE_RATE), 3),
        "n_q": int(nq),
        "frames_12_5hz": int(t_len),
        "window_frames": int(window_frames),
        "coded_with_predictor": bool(coded_flag),
        "codec": "omni_audio_v4_moss_v2",
        "streamable": True,
    }


def iter_decode_audio_chunks(
    container: OmniContainer,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    chunk_sec: float = 1.6,
) -> Iterator[bytes]:
    """Yield progressive PCM16 stereo/mono chunks directly from MOSS-v2 causal streaming decode."""
    blob = container.get_chunk(ChunkType.AUDIO_TOKENS)
    if blob is None or blob[:4] != MAGIC_AUD4:
        raise ValueError("Unsupported legacy audio stream; re-compress with OmniAudio-V4.")
    _, nq, coded_flag, window_frames, t_len, scale, orig_samples = struct.unpack(">4sBBHIfI", blob[:20])
    payload = blob[20:]
    codec = _get_audio_v4_codec()
    if coded_flag == 1:
        assert codec.predictor is not None
        codes_np = codec.predictor.decode_codes_rans(payload, nq=nq, t_tot=t_len, window_frames=window_frames)
    else:
        codes_np = _unpack_10bit_codes(payload, nq=nq, t_len=t_len)

    orig_ch = int(container.header.extra.get("orig_channels", container.header.channels or 2))
    tok = codec._ensure_tokenizer()
    import torch

    f_start = max(0, int(math.floor(max(0.0, start_sec) * 12.5)))
    f_end = t_len if end_sec is None else min(t_len, max(f_start + 1, int(math.ceil(end_sec * 12.5))))
    step_f = max(4, int(round(chunk_sec * 12.5)))
    ctx_pad = 4  # 320 ms left causal warm-up for seamless chunk boundaries

    for f0 in range(f_start, f_end, step_f):
        f1 = min(f_end, f0 + step_f)
        c0 = max(0, f0 - ctx_pad)
        sub_codes = torch.from_numpy(codes_np[:, c0:f1].astype(np.int64)).to(codec.device)
        with torch.no_grad():
            wav_2n = tok.decode(sub_codes, num_quantizers=nq, return_dict=True).audio.squeeze(0).detach().cpu().float().numpy()
        trim_left = (f0 - c0) * AUDIO_V4_DOWNSAMPLE
        wav_slice = wav_2n[:, trim_left : trim_left + (f1 - f0) * AUDIO_V4_DOWNSAMPLE]
        abs_start = f0 * AUDIO_V4_DOWNSAMPLE
        remain = max(0, orig_samples - abs_start)
        wav_slice = wav_slice[:, :remain]
        if wav_slice.shape[1] == 0:
            break
        if scale > 0 and abs(scale - 1.0) > 1e-4:
            wav_slice = wav_slice / scale
        arr = np.mean(wav_slice, axis=0) if orig_ch == 1 else wav_slice.T
        pcm16 = np.clip(np.round(np.clip(arr, -1.0, 1.0) * 32767.0), -32768, 32767).astype("<i2")
        yield pcm16.tobytes()
