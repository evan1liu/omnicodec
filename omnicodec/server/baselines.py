"""Standard industry codec baselines & quality comparisons for Audio (MP3/Opus) and Video (H.264/H.265)."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from omnicodec.codecs.audio import load_audio_file, save_audio_file
from omnicodec.metrics import compute_audio_metrics, compute_color_delta_e_stats, compute_psnr, compute_ssim
from omnicodec.router import probe_video


def _align_audio_pair(ref: np.ndarray, est: np.ndarray, max_lag: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """FFT cross-correlation lag alignment so MP3/Opus encoder priming delay never biases SI-SDR."""
    n = min(len(ref), len(est))
    if n < 512:
        return ref[:n], est[:n]
    r1 = np.mean(ref[:n], axis=1) if ref.ndim > 1 else ref[:n]
    e1 = np.mean(est[:n], axis=1) if est.ndim > 1 else est[:n]
    m = min(n, 48000 * 8)
    nfft = 1 << int(np.ceil(np.log2(m + max_lag * 2 + 1)))
    cc = np.fft.irfft(np.fft.rfft(e1[:m], nfft) * np.conj(np.fft.rfft(r1[:m], nfft)), nfft)
    lags = np.concatenate([np.arange(-max_lag, 0), np.arange(0, max_lag + 1)])
    lag = int(lags[int(np.argmax(np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])))])
    if lag > 0:
        return ref[: n - lag], est[lag:n]
    if lag < 0:
        return ref[-lag:n], est[: n + lag]
    return ref[:n], est[:n]


def _run_ffmpeg(cmd: list[str], timeout: int = 120) -> bool:
    try:
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout, check=False).returncode == 0
    except Exception:
        return False


def build_audio_baselines(
    job_id: str, job_dir: Path, orig_wav_path: Path, ref_wav: np.ndarray,
    sr: int, full_dur_s: float, original_bytes: int, preview_only: bool = False,
) -> dict[str, Any]:
    """Encode standard MP3 (192 kbps) & Opus (96 kbps) baselines in parallel and score fairly."""
    ch = 2 if (ref_wav.ndim > 1 and ref_wav.shape[1] >= 2) else 1
    prev_dur_s = max(1e-3, len(ref_wav) / float(sr))
    scale_full = (full_dur_s / prev_dur_s) if (preview_only and full_dur_s > prev_dur_s + 1.0) else 1.0
    eff_dur_s = full_dur_s if full_dur_s > 0.1 else prev_dur_s
    raw_wav_full = int(round(eff_dur_s * sr)) * 2 * ch

    def _encode_one(fmt: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        is_mp3 = fmt == "mp3"
        out_p = job_dir / ("baseline_mp3.mp3" if is_mp3 else "baseline_opus.opus")
        args = ["-c:a", "libmp3lame", "-b:a", "192k"] if is_mp3 else ["-c:a", "libopus", "-b:a", "96k"]
        if not _run_ffmpeg(["ffmpeg", "-y", "-v", "error", "-i", str(orig_wav_path), *args, str(out_p)]) or not out_p.exists() or out_p.stat().st_size == 0:
            return None
        est, _ = load_audio_file(out_p, target_sr=sr, preserve_stereo=True)
        wire_bytes = int(round(out_p.stat().st_size * scale_full))
        if is_mp3:
            url, label, setting = f"/api/files/{job_id}/{out_p.name}", "MP3", "Standard (192 kbps)"
        else:
            view_ext = ".flac" if eff_dur_s > 45.0 else ".wav"
            view_p = job_dir / f"baseline_opus_view{view_ext}"
            save_audio_file(view_p, est, sr)
            url, label, setting = f"/api/files/{job_id}/{view_p.name}", "Opus", "Standard (96 kbps)"
        r_al, e_al = _align_audio_pair(ref_wav, est)
        m = compute_audio_metrics(r_al, e_al, sr, wire_bytes, original_bytes)
        if eff_dur_s > 0.1:
            m.update({"duration_s": round(eff_dur_s, 2), "bitrate_kbps": round((wire_bytes * 8.0) / (eff_dur_s * 1000.0), 2), "ratio_vs_wav": round(raw_wav_full / max(1, wire_bytes), 2)})
        m["setting"] = setting
        return {"format": fmt, "label": label, "setting": setting, "url": url, "bytes": wire_bytes}, m

    baselines, metrics = [], {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {fmt: pool.submit(_encode_one, fmt) for fmt in ("mp3", "opus")}
        for fmt in ("mp3", "opus"):
            try:
                if (res := futs[fmt].result()) is not None:
                    baselines.append(res[0]); metrics[fmt] = res[1]
            except Exception:
                pass
    return {"baselines": baselines, "metrics": metrics}


def _sample_video_frames(path: Path, indices: list[int]) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    total, frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), []
    try:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, idx), max(0, total - 1)) if total > 0 else max(0, idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    return frames


def _eval_video_vs_frames(orig_frames: list[Image.Image], indices: list[int], cmp_path: Path, cmp_bytes: int, original_bytes: int, duration_s: float) -> dict[str, Any]:
    cmp_frames = _sample_video_frames(cmp_path, indices)
    n = min(len(orig_frames), len(cmp_frames))
    psnrs = [compute_psnr(orig_frames[i], cmp_frames[i]) for i in range(n)]
    ssims = [compute_ssim(orig_frames[i], cmp_frames[i], max_side=720) for i in range(n)]
    des = [compute_color_delta_e_stats(orig_frames[i], cmp_frames[i])[0] for i in range(n)]
    kbps = (cmp_bytes * 8.0) / (max(0.05, duration_s) * 1000.0) if duration_s > 0.05 else None
    return {
        "compressed_bytes": int(cmp_bytes), "original_bytes": int(original_bytes),
        "ratio_vs_original": round(original_bytes / max(1, cmp_bytes), 2),
        "bitrate_kbps": round(kbps, 1) if kbps is not None else None,
        "psnr_db": round(float(np.mean(psnrs)), 2) if psnrs else None,
        "ssim": round(float(np.mean(ssims)), 4) if ssims else None,
        "color_delta_e": round(float(np.mean(des)), 2) if des else None,
    }


def _parse_video_probe(info: dict[str, Any]) -> tuple[int, int, float, float, int, bool]:
    streams = info.get("streams") or []
    v_s = next((s for s in streams if s.get("codec_type") == "video"), {})
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    w, h = int(v_s.get("width") or 0), int(v_s.get("height") or 0)
    parts = str(v_s.get("avg_frame_rate") or v_s.get("r_frame_rate") or "0/1").split("/")
    num, den = float(parts[0] or 0), float(parts[1] if len(parts) > 1 and parts[1] else 1)
    fps = (num / den) if den > 0 else 0.0
    dur = float(v_s.get("duration") or (info.get("format") or {}).get("duration") or 0.0)
    nb = int(v_s.get("nb_frames") or 0) or (max(1, int(round(dur * fps))) if dur > 0 and fps > 0 else 0)
    return w, h, fps, dur, nb, has_audio


def build_video_baselines(
    job_id: str, job_dir: Path, in_path: Path, decoded_path: Path,
    omni_bytes: int, original_bytes: int, use_cuda: bool = False,
) -> dict[str, Any]:
    """Encode standard H.264 & H.265 baselines in parallel and score .omni, H.264, and H.265."""
    try:
        w, h, fps, dur, n_frames, has_audio = _parse_video_probe(probe_video(in_path))
    except Exception:
        w, h, fps, dur, n_frames, has_audio = 0, 0, 0.0, 0.0, 0, False
    n_samp = max(1, min(10, n_frames or 1))
    indices = sorted({int(round(i * max(0, (n_frames or 1) - 1) / max(1, n_samp - 1))) for i in range(n_samp)})
    base_in = ["ffmpeg", "-y", "-v", "error", "-i", str(in_path), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", "-movflags", "+faststart", "-pix_fmt", "yuv420p"]
    a_args = ["-c:a", "aac", "-b:a", "128k"] if has_audio else ["-an"]

    def _encode_vid(fmt: str) -> tuple[str, Path, str] | None:
        out_p = job_dir / f"baseline_{fmt}.mp4"
        if fmt == "h264":
            trials = ([(["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "24", "-b:v", "0"], "Standard (CQ 24)")] if use_cuda else []) + [(["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"], "Standard (CRF 23)")]
        else:
            trials = ([(["-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "28", "-b:v", "0", "-tag:v", "hvc1"], "Standard (CQ 28)")] if use_cuda else []) + [(["-c:v", "libx265", "-preset", "fast", "-crf", "26", "-tag:v", "hvc1"], "Standard (CRF 26)")]
        for v_args, setting in trials:
            if _run_ffmpeg(base_in + v_args + a_args + [str(out_p)], timeout=180) and out_p.exists() and out_p.stat().st_size > 0:
                return fmt, out_p, setting
        return None

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_orig, f_h264, f_h265 = pool.submit(_sample_video_frames, in_path, indices), pool.submit(_encode_vid, "h264"), pool.submit(_encode_vid, "h265")
        orig_frames, res_264, res_265 = f_orig.result(), f_h264.result(), f_h265.result()
    if orig_frames:
        w, h = orig_frames[0].width, orig_frames[0].height
    metrics: dict[str, Any] = {"omni": _eval_video_vs_frames(orig_frames, indices, decoded_path, omni_bytes, original_bytes, dur)}
    baselines: list[dict[str, Any]] = []
    for res, label in ((res_264, "H.264"), (res_265, "H.265")):
        if res is None:
            continue
        fmt, path, setting = res
        sz = path.stat().st_size
        m = _eval_video_vs_frames(orig_frames, indices, path, sz, original_bytes, dur)
        m["setting"] = setting
        metrics[fmt] = m
        baselines.append({"format": fmt, "label": label, "setting": setting, "url": f"/api/files/{job_id}/{path.name}", "bytes": sz})
    return {"width": w or None, "height": h or None, "fps": round(fps, 2) if fps > 0 else None, "duration_s": round(dur, 2) if dur > 0 else None, "baselines": baselines, "metrics": metrics}
