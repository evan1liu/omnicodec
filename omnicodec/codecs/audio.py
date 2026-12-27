"""Unified Neural Audio Codec (OmniAudio-V7: Descript DAC-44k + 8-Pass BiHier Rust rANS + 48 kHz Stereo Rectified Flow).

ONE generalized end-to-end 48 kHz Native Stereo neural audio codec for ALL real-world sound
(studio music, speech, meetings, movies, ambient nature, sound effects) — ZERO legacy models,
ZERO hand-coded speech/music/silence routers, with chunked PCM16 WAV delivery on decode.
"""

from __future__ import annotations

import hashlib
import math
import struct
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import soundfile as sf

from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.metrics import get_device
from omnicodec.neural._pg_fast import same_device
from omnicodec.neural.audio_v7_codec import MAGIC_V7, OmniAudioV7Codec, find_audio_v7_checkpoints
from omnicodec.router import RouteDecision, route_audio

AUDIO_V4_SAMPLE_RATE = 48_000
_AUDIO_PROGRESS_TLS = threading.local()
_AUDIO_V7_CODEC: OmniAudioV7Codec | None = None
_AUDIO_V7_MTIME: tuple[float, float] = (0.0, 0.0)
_AUDIO_V7_SHA8: str = "v7"


def set_audio_progress_callback(cb: Callable[[float, str], None] | None) -> None:
    _AUDIO_PROGRESS_TLS.cb = cb


def _emit_audio_progress(pct: float, msg: str) -> None:
    cb = getattr(_AUDIO_PROGRESS_TLS, "cb", None)
    if cb is not None:
        try:
            cb(float(pct), str(msg))
        except Exception:
            pass


def clear_audio_codec_cache() -> None:
    global _AUDIO_V7_CODEC, _AUDIO_V7_MTIME, _AUDIO_V7_SHA8
    _AUDIO_V7_CODEC, _AUDIO_V7_MTIME, _AUDIO_V7_SHA8 = None, (0.0, 0.0), "v7"


def _get_audio_v7_codec(target_device: Any | None = None) -> OmniAudioV7Codec | None:
    global _AUDIO_V7_CODEC, _AUDIO_V7_MTIME, _AUDIO_V7_SHA8
    prior_p, flow_p = find_audio_v7_checkpoints()
    if prior_p is None:
        return None
    mt = (prior_p.stat().st_mtime, flow_p.stat().st_mtime if flow_p is not None else 0.0)
    dev = target_device if target_device is not None else get_device()
    if _AUDIO_V7_CODEC is None or mt != _AUDIO_V7_MTIME:
        _AUDIO_V7_CODEC = OmniAudioV7Codec(device=dev, prior_ckpt=prior_p, flow_ckpt=flow_p)
        _AUDIO_V7_MTIME = mt
        _AUDIO_V7_SHA8 = hashlib.sha256(prior_p.read_bytes()).hexdigest()[:8]
    elif not same_device(_AUDIO_V7_CODEC.device, dev):
        _AUDIO_V7_CODEC.to(dev)
    return _AUDIO_V7_CODEC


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
    if p.suffix.lower() in {".wav", ".flac"}:
        sf.write(str(p), clipped, sample_rate, subtype="PCM_16")
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            sf.write(tmp.name, clipped, sample_rate, subtype="PCM_16")
            b_args = [] if p.suffix.lower() in {".flac", ".wav", ".aiff", ".alac"} else ["-b:a", "320k"]
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp.name, *b_args, str(p)], check=True)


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
    """Encode any waveform into `.omni` via OmniAudio-V7 (Descript DAC-44k + BiHierAudioPriorV7 + 48 kHz Stereo Flow)."""
    decision = route_audio(waveform, sample_rate, override=route_override)
    _emit_audio_progress(15.0, "Preparing 48 kHz stereo audio stream…")
    stereo, orig_ch = _to_stereo_48k_channels_first(waveform, sample_rate)
    orig_samples = int(stereo.shape[1])
    dur_ms = int(round((orig_samples / float(AUDIO_V4_SAMPLE_RATE)) * 1000.0))

    v7 = _get_audio_v7_codec()
    if v7 is None:
        raise RuntimeError("Missing models/omni_audio_v7_prior.pt required for OmniAudio-V7 encoding.")
    _emit_audio_progress(40.0, "Encoding 48 kHz stereo neural audio (OmniAudio-V7)…")
    blob, meta = v7.encode(stereo, sr=AUDIO_V4_SAMPLE_RATE, quality=quality)
    model_sha8 = _AUDIO_V7_SHA8
    model_id, codec_name = "omni-audio-v7-bihier-flow-rans", "omni_audio_v7_flow"
    eng = "OmniAudio-V7 (Descript DAC-44k + 8-Pass BiHier Rust rANS + 48 kHz Stereo Rectified Flow)"
    _emit_audio_progress(95.0, "Finalizing .omni audio container…")

    header = OmniHeader(
        route=decision.route, quality=int(quality), sample_rate=AUDIO_V4_SAMPLE_RATE, channels=orig_ch,
        duration_ms=dur_ms, original_size_bytes=int(original_size_bytes), original_format=str(original_format),
        model_id=model_id, extra={"codec": codec_name, "actual_engine": eng, "orig_channels": orig_ch, "model_sha8": model_sha8, **meta},
    )
    container = OmniContainer(header=header)
    container.add_chunk(ChunkType.AUDIO_TOKENS, blob, compress=False)
    return container, decision


def decode_audio_container(container: OmniContainer, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
    """Decode an OmniAudio-V7 `.omni` container -> `(N, 2)` or `(N,)` float32 waveform at 48 kHz."""
    blob = container.get_chunk(ChunkType.AUDIO_TOKENS)
    if blob is None:
        raise ValueError("Missing AUDIO_TOKENS chunk in .omni container")
    if blob[:4] != MAGIC_V7:
        raise ValueError("Unsupported legacy audio stream; re-compress with OmniAudio-V7.")
    v7 = _get_audio_v7_codec()
    if v7 is None:
        raise RuntimeError("Missing models/omni_audio_v7_prior.pt required to decode OAV7 audio stream.")
    wav_2n, sr = v7.decode(blob)
    if max_seconds is not None and max_seconds > 0:
        wav_2n = wav_2n[:, : int(round(max_seconds * sr))]
    orig_ch = int(container.header.extra.get("orig_channels", container.header.channels or 2))
    if orig_ch == 1:
        return np.mean(wav_2n, axis=0).astype(np.float32), sr
    return wav_2n.T.copy(), sr


# ---------------------------------------------------------------------------
# Chunked PCM16 WAV Slicing & Progressive Delivery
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
    ch = int(container.header.extra.get("orig_channels", container.header.channels or 2))
    if blob is not None and blob[:4] == MAGIC_V7:
        _, _, n_48, _, _ = struct.unpack("<4sBIII", blob[:17])
        return {"sample_rate": AUDIO_V4_SAMPLE_RATE, "channels": ch, "total_samples": int(n_48),
                "duration_sec": round(float(n_48) / float(AUDIO_V4_SAMPLE_RATE), 3),
                "codec": "omni_audio_v7_flow", "streamable": True}
    return {"sample_rate": int(container.header.sample_rate or AUDIO_V4_SAMPLE_RATE), "channels": ch,
            "duration_sec": round(float(container.header.duration_ms or 0) / 1000.0, 3), "codec": "unknown", "streamable": False}


def iter_decode_audio_chunks(container: OmniContainer, *, start_sec: float = 0.0, end_sec: float | None = None, chunk_sec: float = 1.6) -> Iterator[bytes]:
    """Decode the OmniAudio-V7 container and yield chunked PCM16 stereo/mono slices for [start_sec, end_sec]."""
    blob = container.get_chunk(ChunkType.AUDIO_TOKENS)
    if blob is None or blob[:4] != MAGIC_V7:
        raise ValueError("Unsupported legacy audio stream; re-compress with OmniAudio-V7.")
    wav_np, sr = decode_audio_container(container)
    s0 = max(0, int(round(max(0.0, start_sec) * sr)))
    s1 = len(wav_np) if end_sec is None else min(len(wav_np), max(s0, int(round(end_sec * sr))))
    step = max(4096, int(round(chunk_sec * sr)))
    for p0 in range(s0, s1, step):
        sl = wav_np[p0 : min(s1, p0 + step)]
        yield np.clip(np.round(np.clip(sl, -1.0, 1.0) * 32767.0), -32768, 32767).astype("<i2").tobytes()
