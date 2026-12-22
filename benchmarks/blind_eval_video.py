"""Audiovisual helper utilities for HD blind-eval clips (stereo muxing, audio extraction, scene-cut GOP splitting)."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def _extract_audio_48k_stereo(mp: Path, start_sec: float, duration_sec: float, min_rms: float = 0.012) -> np.ndarray | None:
    try:
        has_a = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(mp)],
            text=True, timeout=15,
        ).strip()
        if not has_a:
            return None
        raw = subprocess.check_output(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, start_sec):.3f}", "-i", str(mp),
             "-t", f"{duration_sec + 0.25:.3f}", "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "pipe:1"],
            timeout=30,
        )
    except Exception:
        return None
    n_want = max(4800, int(round(duration_sec * 48000)))
    arr = np.frombuffer(raw, dtype="<f4").copy()
    n_fr = len(arr) // 2
    if n_fr < int(n_want * 0.85):
        return None
    wav = arr[: n_fr * 2].reshape(n_fr, 2).T
    wav = wav[:, :n_want] if wav.shape[1] >= n_want else np.pad(wav, ((0, 0), (0, n_want - wav.shape[1])))
    rms = float(np.sqrt(np.mean(wav * wav)))
    if not np.isfinite(rms) or rms < min_rms:
        return None
    pk = float(np.max(np.abs(wav)))
    return (wav * (0.95 / pk) if pk > 0.95 else wav).astype(np.float32)


def _write_mp4(frames: list[np.ndarray], fps: float, out_path: Path, audio_48k: np.ndarray | None = None) -> None:
    h2, w2 = frames[0].shape[0] & ~1, frames[0].shape[1] & ~1
    tmp_wav: Path | None = None
    try:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w2}x{h2}", "-r", f"{fps:.3f}", "-i", "pipe:0"]
        if audio_48k is not None:
            fd, nm = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            tmp_wav = Path(nm)
            sf.write(tmp_wav, np.clip(audio_48k.T, -1.0, 1.0), 48000, subtype="PCM_16")
            cmd += ["-i", str(tmp_wav), "-map", "0:v:0", "-map", "1:a:0"]
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p"]
        if audio_48k is not None:
            cmd += ["-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2", "-shortest"]
        cmd += ["-movflags", "+faststart", str(out_path)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert p.stdin is not None
        for fr in frames:
            p.stdin.write(np.ascontiguousarray(fr[:h2, :w2]).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {out_path.name}")
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)


def _split_scene_gops(frs: list[np.ndarray]) -> list[list[np.ndarray]]:
    """Split frame sequence into scene-cut GOPs (matching production omnicodec/codecs/video.py)."""
    gops: list[list[np.ndarray]] = []
    cur: list[np.ndarray] = []
    for fr in frs:
        if len(cur) >= 9:
            a_s, b_s = fr[::8, ::8].astype(np.float32), cur[-1][::8, ::8].astype(np.float32)
            diff = np.abs(a_s - b_s)
            mad = float(diff.mean())
            if mad > 32.0 or (mad > 22.0 and float(np.percentile(diff, 98)) > 110.0):
                gops.append(cur)
                cur = []
        cur.append(fr)
    if cur:
        gops.append(cur)
    return gops
