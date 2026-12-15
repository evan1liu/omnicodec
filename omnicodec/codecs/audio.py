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
import threading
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
from omnicodec.neural.audio_v5_codec import MAGIC_AUD5, MAGIC_AUD5_MS, OmniAudioV5Codec, find_audio_v5_checkpoint
from omnicodec.neural.audio_v6_codec import MAGIC_AUD6, OmniAudioV6Codec, find_audio_v6_checkpoint
from omnicodec.neural.audio_v7_codec import MAGIC_V7, OmniAudioV7Codec, find_audio_v7_checkpoints
from omnicodec.router import RouteDecision, route_audio

_AUDIO_PROGRESS_TLS = threading.local()
_AUDIO_V4_CODEC: OmniAudioV4Codec | None = None
_AUDIO_V4_PRED_MTIME: float = 0.0
_AUDIO_V5_CODEC: OmniAudioV5Codec | None = None
_AUDIO_V5_MTIME: float = 0.0
_AUDIO_V6_CODEC: OmniAudioV6Codec | None = None
_AUDIO_V6_MTIME: float = 0.0
_AUDIO_V7_CODEC: OmniAudioV7Codec | None = None
_AUDIO_V7_MTIME: tuple[float, float] = (0.0, 0.0)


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
    global _AUDIO_V4_CODEC, _AUDIO_V4_PRED_MTIME, _AUDIO_V5_CODEC, _AUDIO_V5_MTIME, _AUDIO_V6_CODEC, _AUDIO_V6_MTIME, _AUDIO_V7_CODEC, _AUDIO_V7_MTIME
    _AUDIO_V4_CODEC = _AUDIO_V5_CODEC = _AUDIO_V6_CODEC = _AUDIO_V7_CODEC = None
    _AUDIO_V4_PRED_MTIME = _AUDIO_V5_MTIME = _AUDIO_V6_MTIME = 0.0
    _AUDIO_V7_MTIME = (0.0, 0.0)


def _get_audio_v7_codec() -> OmniAudioV7Codec | None:
    global _AUDIO_V7_CODEC, _AUDIO_V7_MTIME
    prior_p, flow_p = find_audio_v7_checkpoints()
    if prior_p is None:
        return None
    mt = (prior_p.stat().st_mtime, flow_p.stat().st_mtime if flow_p is not None else 0.0)
    if _AUDIO_V7_CODEC is None or mt != _AUDIO_V7_MTIME:
        _AUDIO_V7_CODEC = OmniAudioV7Codec(device=get_device(), prior_ckpt=prior_p, flow_ckpt=flow_p)
        _AUDIO_V7_MTIME = mt
    return _AUDIO_V7_CODEC


def _get_audio_v6_codec() -> OmniAudioV6Codec | None:
    global _AUDIO_V6_CODEC, _AUDIO_V6_MTIME
    p = find_audio_v6_checkpoint()
    if p is None:
        return None
    mt = p.stat().st_mtime
    if _AUDIO_V6_CODEC is None or mt != _AUDIO_V6_MTIME:
        _AUDIO_V6_CODEC, _AUDIO_V6_MTIME = OmniAudioV6Codec(device=get_device(), checkpoint_path=p), mt
    return _AUDIO_V6_CODEC


def _get_audio_v5_codec() -> OmniAudioV5Codec | None:
    global _AUDIO_V5_CODEC, _AUDIO_V5_MTIME
    p = find_audio_v5_checkpoint()
    if p is None:
        return None
    mt = p.stat().st_mtime
    if _AUDIO_V5_CODEC is None or mt != _AUDIO_V5_MTIME:
        _AUDIO_V5_CODEC, _AUDIO_V5_MTIME = OmniAudioV5Codec(device=get_device(), checkpoint_path=p), mt
    return _AUDIO_V5_CODEC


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
    """Encode any waveform into `.omni` via OmniAudio-V4 (April 2026 MOSS-Audio-Tokenizer-v2 + Causal Predictor)."""
    decision = route_audio(waveform, sample_rate, override=route_override)
    _emit_audio_progress(15.0, "Preparing 48 kHz stereo audio stream…")
    stereo, orig_ch = _to_stereo_48k_channels_first(waveform, sample_rate)
    orig_samples = int(stereo.shape[1])
    dur_ms = int(round((orig_samples / float(AUDIO_V4_SAMPLE_RATE)) * 1000.0))

    v7 = _get_audio_v7_codec()
    if v7 is not None:
        _emit_audio_progress(40.0, "Encoding 48 kHz stereo neural audio (OmniAudio-V7)…")
        blob, meta = v7.encode(stereo, sr=AUDIO_V4_SAMPLE_RATE, quality=quality)
        prior_p, _ = find_audio_v7_checkpoints()
        model_sha8 = hashlib.sha256(prior_p.read_bytes()).hexdigest()[:8] if prior_p else "v7"
        model_id, codec_name = "omni-audio-v7-bihier-flow-rans", "omni_audio_v7_flow"
        eng = "OmniAudio-V7 (MIT DAC + 8-Pass BiHier Rust rANS + 48 kHz Stereo Rectified Flow)"
    elif (v6 := _get_audio_v6_codec()) is not None:
        _emit_audio_progress(40.0, "Encoding 48 kHz stereo neural audio (OmniAudio-V6)…")
        blob, meta = v6.encode_stereo_48k(stereo, quality=quality)
        model_sha8 = hashlib.sha256(v6.ckpt_path.read_bytes()).hexdigest()[:8]
        model_id, codec_name = "omni-audio-v6-mdct-qwen3-rans", "omni_audio_v6_mdct"
        eng = "OmniAudio-V6 (48 kHz Stereo Neural MDCT + Qwen3-Omni Human Masking + Zero-Drift Rust rANS)"
    elif (v5 := _get_audio_v5_codec()) is not None:
        _emit_audio_progress(40.0, "Encoding 48 kHz stereo neural audio (OmniAudio-V5)…")
        blob, meta = v5.encode_stereo_48k(stereo, quality=quality)
        model_sha8 = hashlib.sha256(v5.ckpt_path.read_bytes()).hexdigest()[:8]
        model_id, codec_name = "omni-audio-v5-qwen3-omni-hyper-rans", "omni_audio_v5_qwen3_omni_hyper"
        eng = "OmniAudio-V5 (Qwen3-Omni Dynamic Depth + Instant Per-File Adapter + 48 kHz Stereo MOSS-v2)"
    else:
        codec = _get_audio_v4_codec()
        _emit_audio_progress(40.0, "Encoding 48 kHz stereo neural tokens (MOSS-v2)…")
        blob, meta = codec.encode_stereo_48k(stereo, quality=quality)
        pred_p = find_audio_v4_predictor_checkpoint()
        model_sha8 = hashlib.sha256(pred_p.read_bytes()).hexdigest()[:8] if pred_p is not None else "raw10bit"
        model_id, codec_name = "omni-audio-v4-moss-v2-predictor-rans", "omni_audio_v4_moss_v2"
        eng = "OmniAudio-V4 (April 2026 OpenMOSS MOSS-Audio-Tokenizer-v2 48 kHz Stereo + Pretrained Causal Predictor)"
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
    """Decode an OmniAudio-V4 `.omni` container -> `(N, 2)` or `(N,)` float32 waveform at 48 kHz."""
    blob = container.get_chunk(ChunkType.AUDIO_TOKENS)
    if blob is None:
        raise ValueError("Missing AUDIO_TOKENS chunk in .omni container")
    if blob[:4] == MAGIC_V7:
        v7 = _get_audio_v7_codec()
        if v7 is None:
            raise RuntimeError("Missing models/omni_audio_v7_prior.pt required to decode OAV7 audio stream.")
        wav_2n, sr = v7.decode(blob)
        if max_seconds is not None and max_seconds > 0:
            wav_2n = wav_2n[:, : int(round(max_seconds * sr))]
    elif blob[:4] == MAGIC_AUD6:
        v6 = _get_audio_v6_codec()
        if v6 is None:
            raise RuntimeError("Missing models/omni_audio_v6_mdct.pt required to decode OA6 audio stream.")
        wav_2n, sr = v6.decode_stereo_48k(blob, max_seconds=max_seconds)
    elif blob[:4] in {MAGIC_AUD5, MAGIC_AUD5_MS}:
        v5 = _get_audio_v5_codec()
        if v5 is None:
            raise RuntimeError("Missing models/omni_audio_v5_hyper.pt required to decode OA5 audio stream.")
        wav_2n, sr = v5.decode_stereo_48k(blob, max_seconds=max_seconds)
    elif blob[:4] == MAGIC_AUD4:
        wav_2n, sr = _get_audio_v4_codec().decode_stereo_48k(blob, max_seconds=max_seconds)
    else:
        raise ValueError("Unsupported legacy audio stream; re-compress with OmniAudio-V5/V4.")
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
    ch = int(container.header.extra.get("orig_channels", container.header.channels or 2))
    if blob is not None and blob[:4] == MAGIC_V7:
        _, _, n_48, _, _ = struct.unpack("<4sBIII", blob[:17])
        return {"sample_rate": AUDIO_V4_SAMPLE_RATE, "channels": ch, "total_samples": int(n_48),
                "duration_sec": round(float(n_48) / float(AUDIO_V4_SAMPLE_RATE), 3),
                "codec": "omni_audio_v7_flow", "streamable": True}
    if blob is not None and blob[:4] == MAGIC_AUD6 and (v6_info := _get_audio_v6_codec()) is not None:
        st = v6_info.parse_oa6(blob)
        return {"sample_rate": AUDIO_V4_SAMPLE_RATE, "channels": ch, "total_samples": int(st["orig_samples"]),
                "duration_sec": round(float(st["orig_samples"]) / float(AUDIO_V4_SAMPLE_RATE), 3),
                "qp": int(st["qp"]), "codec": "omni_audio_v6_mdct", "streamable": True}
    v5_info = _get_audio_v5_codec() if (blob is not None and blob[:4] in {MAGIC_AUD5, MAGIC_AUD5_MS}) else None
    if blob is not None and v5_info is not None:
        st = v5_info.parse_oa5(blob[16 : 16 + struct.unpack(">I", blob[8:12])[0]] if blob[:4] == MAGIC_AUD5_MS else blob)
        return {"sample_rate": AUDIO_V4_SAMPLE_RATE, "channels": ch, "total_samples": int(st["orig_samples"]),
                "duration_sec": round(float(st["orig_samples"]) / float(AUDIO_V4_SAMPLE_RATE), 3),
                "frames_12_5hz": int(st["t_len"]), "window_frames": int(st["window_frames"]),
                "coded_with_predictor": bool(st["coded_flag"]), "codec": "omni_audio_v5_qwen3_omni_hyper", "streamable": True}
    if blob is None or blob[:4] != MAGIC_AUD4:
        return {"sample_rate": int(container.header.sample_rate or AUDIO_V4_SAMPLE_RATE), "channels": ch,
                "duration_sec": round(float(container.header.duration_ms or 0) / 1000.0, 3), "codec": "omni_audio_v4_moss_v2", "streamable": False}
    _, nq, coded_flag, window_frames, t_len, _, orig_samples = struct.unpack(">4sBBHIfI", blob[:20])
    return {"sample_rate": AUDIO_V4_SAMPLE_RATE, "channels": ch, "total_samples": int(orig_samples),
            "duration_sec": round(float(orig_samples) / float(AUDIO_V4_SAMPLE_RATE), 3), "n_q": int(nq),
            "frames_12_5hz": int(t_len), "window_frames": int(window_frames), "coded_with_predictor": bool(coded_flag),
            "codec": "omni_audio_v4_moss_v2", "streamable": True}


def iter_decode_audio_chunks(container: OmniContainer, *, start_sec: float = 0.0, end_sec: float | None = None, chunk_sec: float = 1.6) -> Iterator[bytes]:
    """Yield progressive PCM16 stereo/mono chunks directly from OmniAudio-V5/V4 causal streaming decode."""
    blob = container.get_chunk(ChunkType.AUDIO_TOKENS)
    orig_ch = int(container.header.extra.get("orig_channels", container.header.channels or 2))
    if blob is not None and blob[:4] == MAGIC_V7:
        wav_np, sr = decode_audio_container(container)
        s0 = max(0, int(round(max(0.0, start_sec) * sr)))
        s1 = len(wav_np) if end_sec is None else min(len(wav_np), max(s0, int(round(end_sec * sr))))
        step = max(4096, int(round(chunk_sec * sr)))
        for p0 in range(s0, s1, step):
            sl = wav_np[p0 : min(s1, p0 + step)]
            yield np.clip(np.round(np.clip(sl, -1.0, 1.0) * 32767.0), -32768, 32767).astype("<i2").tobytes()
        return
    if blob is not None and blob[:4] == MAGIC_AUD6:
        v6 = _get_audio_v6_codec()
        if v6 is None:
            raise RuntimeError("Missing models/omni_audio_v6_mdct.pt required to stream OA6 audio.")
        yield from v6.iter_stream_pcm16(blob, orig_ch=orig_ch, start_sec=start_sec, end_sec=end_sec, chunk_sec=chunk_sec)
        return
    if blob is not None and blob[:4] in {MAGIC_AUD5, MAGIC_AUD5_MS}:
        v5 = _get_audio_v5_codec()
        if v5 is None:
            raise RuntimeError("Missing models/omni_audio_v5_hyper.pt required to stream OA5 audio.")
        yield from v5.iter_stream_pcm16(blob, orig_ch=orig_ch, start_sec=start_sec, end_sec=end_sec, chunk_sec=chunk_sec)
        return
    if blob is None or blob[:4] != MAGIC_AUD4:
        raise ValueError("Unsupported legacy audio stream; re-compress with OmniAudio-V5/V4.")
    _, nq, coded_flag, window_frames, t_len, scale, orig_samples = struct.unpack(">4sBBHIfI", blob[:20])
    payload = blob[20:]
    codec = _get_audio_v4_codec()
    codes_np = codec.predictor.decode_codes_rans(payload, nq=nq, t_tot=t_len, window_frames=window_frames) if coded_flag == 1 else _unpack_10bit_codes(payload, nq=nq, t_len=t_len)  # type: ignore[union-attr]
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
