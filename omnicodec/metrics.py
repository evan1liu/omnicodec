"""Perceptual, fidelity, and bitrate evaluation metrics for OmniCodec."""

from __future__ import annotations

from functools import lru_cache
import math
import os
from typing import Any

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as skimage_ssim


def get_device() -> torch.device:
    if os.environ.get("OMNI_FORCE_CPU", "").strip().lower() in {"1", "true", "yes"}:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@lru_cache(maxsize=1)
def _get_lpips_model() -> tuple[Any, torch.device]:
    import os
    import lpips

    device = torch.device("cpu") if os.environ.get("OMNI_CPU_METRICS") == "1" else get_device()
    model = lpips.LPIPS(net="alex", verbose=False).to(device)
    model.eval()
    return model, device


def compute_psnr(img_a: Image.Image | np.ndarray, img_b: Image.Image | np.ndarray) -> float:
    a = np.asarray(img_a, dtype=np.float32)
    b = np.asarray(img_b, dtype=np.float32)
    if a.shape != b.shape:
        b = np.asarray(Image.fromarray(b.astype(np.uint8)).resize((a.shape[1], a.shape[0]), Image.Resampling.LANCZOS), dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse < 1e-6 else float(10.0 * np.log10((255.0**2) / mse))


def compute_ssim(img_a: Image.Image | np.ndarray, img_b: Image.Image | np.ndarray, max_side: int = 1024) -> float:
    a_pil = img_a.convert("RGB") if isinstance(img_a, Image.Image) else Image.fromarray(np.asarray(img_a, dtype=np.uint8)).convert("RGB")
    b_pil = img_b.convert("RGB") if isinstance(img_b, Image.Image) else Image.fromarray(np.asarray(img_b, dtype=np.uint8)).convert("RGB")
    if a_pil.size != b_pil.size:
        b_pil = b_pil.resize(a_pil.size, Image.Resampling.LANCZOS)
    if max(a_pil.size) > max_side:
        sc = max_side / float(max(a_pil.size))
        ns = (max(8, int(a_pil.width * sc)), max(8, int(a_pil.height * sc)))
        a_pil = a_pil.resize(ns, Image.Resampling.BOX)
        b_pil = b_pil.resize(ns, Image.Resampling.BOX)
    min_side = min(a_pil.width, a_pil.height)
    if min_side < 3:
        a_np = np.asarray(a_pil, dtype=np.float32)
        b_np = np.asarray(b_pil, dtype=np.float32)
        return float(max(0.0, 1.0 - float(np.mean(np.abs(a_np - b_np))) / 255.0))
    win = min(7, min_side if min_side % 2 == 1 else min_side - 1)
    return float(skimage_ssim(np.asarray(a_pil, dtype=np.uint8), np.asarray(b_pil, dtype=np.uint8), win_size=win, channel_axis=2, data_range=255))


def _pil_to_lpips_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    return t


@torch.no_grad()
def compute_lpips(img_a: Image.Image, img_b: Image.Image, max_side: int = 1024) -> float:
    """Compute AlexNet LPIPS perceptual distance (lower is better)."""
    model, device = _get_lpips_model()
    a = img_a.convert("RGB")
    b = img_b.convert("RGB")
    if a.size != b.size:
        b = b.resize(a.size, Image.Resampling.LANCZOS)
    if max(a.size) > max_side:
        scale = max_side / max(a.size)
        new_sz = (max(64, int(a.width * scale)), max(64, int(a.height * scale)))
        a = a.resize(new_sz, Image.Resampling.LANCZOS)
        b = b.resize(new_sz, Image.Resampling.LANCZOS)
    if min(a.size) < 64:
        # AlexNet LPIPS requires >= 64px on both sides so pooled feature maps stay >= 1x1
        new_sz = (max(64, a.width), max(64, a.height))
        a = a.resize(new_sz, Image.Resampling.NEAREST)
        b = b.resize(new_sz, Image.Resampling.NEAREST)
    ta = _pil_to_lpips_tensor(a, device)
    tb = _pil_to_lpips_tensor(b, device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        return float(model(ta, tb).float().item())


@torch.no_grad()
def compute_spatial_lpips_map(
    img_a: Image.Image,
    img_b: Image.Image,
    grid_size: int = 16,
    eval_side: int = 512,
) -> np.ndarray:
    """Compute a spatial perceptual error map (grid_h x grid_w) via LPIPS spatial mode."""
    a = img_a.convert("RGB")
    b = img_b.convert("RGB")
    if a.size != b.size:
        b = b.resize(a.size, Image.Resampling.LANCZOS)

    w, h = a.size
    scale = min(1.0, eval_side / max(w, h))
    ew = max(64, (int(w * scale) // 16) * 16)
    eh = max(64, (int(h * scale) // 16) * 16)
    a_s = a.resize((ew, eh), Image.Resampling.LANCZOS)
    b_s = b.resize((ew, eh), Image.Resampling.LANCZOS)
    grid_h = max(4, min(grid_size, round(grid_size * (h / max(w, h)))))
    grid_w = max(4, min(grid_size, round(grid_size * (w / max(w, h)))))

    device = get_device()
    spatial_model = _get_spatial_lpips_model(device)
    ta = _pil_to_lpips_tensor(a_s, device)
    tb = _pil_to_lpips_tensor(b_s, device)
    dist_map = spatial_model(ta, tb)[0, 0]
    pooled = torch.nn.functional.adaptive_avg_pool2d(
        dist_map.unsqueeze(0).unsqueeze(0), (grid_h, grid_w)
    )[0, 0]
    return pooled.cpu().numpy().astype(np.float32)


@lru_cache(maxsize=1)
def _get_spatial_lpips_model(device: torch.device) -> Any:
    import lpips

    m = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device)
    m.eval()
    return m


def evaluate_image_pair(
    original: Image.Image,
    decoded: Image.Image,
    compressed_bytes: int,
    original_bytes: int,
) -> dict[str, Any]:
    w, h = original.size
    pixels = max(1, w * h)
    bpp = (compressed_bytes * 8.0) / pixels
    raw_rgb_bytes = w * h * 3
    return {
        "psnr_db": round(compute_psnr(original, decoded), 2),
        "ssim": round(compute_ssim(original, decoded), 4),
        "lpips": round(compute_lpips(original, decoded), 4),
        "bpp": round(bpp, 4),
        "compressed_bytes": int(compressed_bytes),
        "original_bytes": int(original_bytes),
        "ratio_vs_original": round(original_bytes / max(1, compressed_bytes), 2),
        "ratio_vs_raw_rgb": round(raw_rgb_bytes / max(1, compressed_bytes), 2),
    }


def compute_audio_metrics(
    ref: np.ndarray,
    est: np.ndarray,
    sample_rate: int,
    compressed_bytes: int,
    original_bytes: int,
) -> dict[str, Any]:
    """Compute SI-SDR, log-spectral L1, bitrate (kbps), and compression ratio (mono & stereo safe)."""
    r_raw = np.mean(ref, axis=1) if ref.ndim > 1 else ref
    e_raw = np.mean(est, axis=1) if est.ndim > 1 else est
    channels = 2 if (est.ndim > 1 and est.shape[1] >= 2) else 1
    min_len = min(len(r_raw), len(e_raw))
    # Cap expensive STFT/SI-SDR evaluation on huge multi-minute/hour clips to first 60s
    eval_len = min(min_len, sample_rate * 60)
    r = r_raw[:eval_len].astype(np.float64)
    e = e_raw[:eval_len].astype(np.float64)

    # Scale-Invariant SDR (dB)
    r_zm = r - np.mean(r)
    e_zm = e - np.mean(e)
    proj = (np.dot(e_zm, r_zm) / (np.dot(r_zm, r_zm) + 1e-12)) * r_zm
    noise = e_zm - proj
    si_sdr = float(10.0 * np.log10((np.sum(proj**2) + 1e-12) / (np.sum(noise**2) + 1e-12)))

    # Log-mel / magnitude STFT correlation
    n_fft = min(1024, max(64, eval_len))
    hop = max(32, n_fft // 4)
    if eval_len >= n_fft:
        frames_r = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(r, n_fft)[::hop], axis=1))
        frames_e = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(e, n_fft)[::hop], axis=1))
        spec_l1 = float(np.mean(np.abs(np.log1p(frames_r) - np.log1p(frames_e))))
    else:
        spec_l1 = 0.0

    duration_s = max(1e-3, min_len / float(sample_rate))
    kbps = (compressed_bytes * 8.0) / (duration_s * 1000.0)
    raw_wav_bytes = min_len * 2 * channels

    return {
        "si_sdr_db": round(si_sdr, 2),
        "log_spec_l1": round(spec_l1, 4),
        "bitrate_kbps": round(kbps, 2),
        "duration_s": round(duration_s, 2),
        "channels": channels,
        "compressed_bytes": int(compressed_bytes),
        "original_bytes": int(original_bytes),
        "ratio_vs_original": round(original_bytes / max(1, compressed_bytes), 2),
        "ratio_vs_wav": round(raw_wav_bytes / max(1, compressed_bytes), 2),
    }


def compute_worst_subtile_psnr(original: Image.Image, decoded: Image.Image, tile: int = 128) -> float:
    """Compute the worst (minimum) local tile PSNR across an image (catches localized text/edge blur)."""
    aa = np.asarray(original.convert("RGB"), dtype=np.float32)
    bb = np.asarray(decoded.convert("RGB"), dtype=np.float32)
    if aa.shape != bb.shape:
        bb = np.asarray(decoded.convert("RGB").resize(original.size, Image.Resampling.LANCZOS), dtype=np.float32)
    sq = (aa - bb) ** 2
    h, w = aa.shape[:2]
    worst = 99.0
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y2, x2 = min(h, y + tile), min(w, x + tile)
            mse = float(np.mean(sq[y:y2, x:x2]))
            psnr = 99.0 if mse < 1e-6 else float(10.0 * math.log10((255.0**2) / mse))
            if psnr < worst:
                worst = psnr
    return worst


def compute_color_delta_e_stats(original: Image.Image, decoded: Image.Image) -> tuple[float, float, float]:
    """Compute true float32 CIELAB Delta-E (mean, p99) and max per-channel RGB bias."""
    import cv2

    aa = np.asarray(original.convert("RGB"), dtype=np.float32)
    bb = np.asarray(decoded.convert("RGB"), dtype=np.float32)
    if aa.shape != bb.shape:
        bb = np.asarray(decoded.convert("RGB").resize(original.size, Image.Resampling.LANCZOS), dtype=np.float32)
    ch_bias = float(np.max(np.abs(np.mean(aa, axis=(0, 1)) - np.mean(bb, axis=(0, 1)))))
    la = cv2.cvtColor(aa / 255.0, cv2.COLOR_RGB2Lab)
    lb = cv2.cvtColor(bb / 255.0, cv2.COLOR_RGB2Lab)
    de = np.sqrt(np.sum((la - lb) ** 2, axis=-1))
    return float(np.mean(de)), float(np.percentile(de, 99)), ch_bias
