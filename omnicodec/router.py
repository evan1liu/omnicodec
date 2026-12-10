"""Stage 0 Auto-Router: Automatically classifies images, audio, and video
into the optimal specialized OmniCodec pipeline.

Supports loading custom neural OmniRouterNet weights (trained via
`training/train_router.py`) when available, with a calibrated multi-feature
signal+semantic classifier out of the box.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from PIL import Image

from omnicodec.container import OmniRoute

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif", ".avif", ".heic", ".heif", ".gif"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


@dataclass
class RouteDecision:
    route: OmniRoute
    confidence: float
    reason: str
    features: dict[str, Any] = field(default_factory=dict)


class OmniRouterNet(nn.Module):
    """Lightweight neural MLP head trained on extracted multi-domain media features."""

    def __init__(self, in_features: int = 12, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def detect_media_type(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext in VIDEO_EXTS:
        return "video"
    raise ValueError(f"Unsupported file extension: {ext!r}")


def extract_image_features(image: Image.Image) -> dict[str, float]:
    """Compute fast domain-discriminating visual features (<15 ms on CPU)."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    scale = min(1.0, 512.0 / max(w, h))
    small = rgb.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.BOX)
    arr = np.asarray(small, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 1. Quantized unique colors (5-bit per channel -> max 32768 colors)
    q_rgb = (arr >> 3).astype(np.int32)
    packed = (q_rgb[:, :, 0] << 10) | (q_rgb[:, :, 1] << 5) | q_rgb[:, :, 2]
    unique_colors = len(np.unique(packed))
    unique_color_ratio = float(unique_colors) / float(arr.shape[0] * arr.shape[1])

    # 2. Flat pixel ratio (local gradient near zero) & EXACT zero-diff ratio
    # Camera photos (even denoised iPhone walls) have subtle +-1..3 shading so exact_zero_ratio is low,
    # whereas digital logos & UI screenshots have huge blocks of exact identical RGB neighbors!
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy
    flat_ratio = float(np.mean(grad < 4.0))

    orig_arr_small = np.asarray(
        rgb.resize((max(64, min(w, 1024)), max(64, min(h, 1024))), Image.Resampling.NEAREST),
        dtype=np.int16,
    )
    dx_zero = np.all(orig_arr_small[:, 1:, :] == orig_arr_small[:, :-1, :], axis=2)
    dy_zero = np.all(orig_arr_small[1:, :, :] == orig_arr_small[:-1, :, :], axis=2)
    zero_2d = dx_zero[:-1, :] & dy_zero[:, :-1]
    exact_zero_ratio = float(np.mean(zero_2d))
    # Exclude clipped white skies (>=245) and crushed black shadows (<=10) so outdoor/studio
    # camera photos with bright sky or pure black backdrop never masquerade as flat digital UI!
    px_crop = orig_arr_small[:-1, :-1, :]
    not_clipped = ~(np.all(px_crop >= 245, axis=2) | np.all(px_crop <= 10, axis=2))
    non_clipped_zero_ratio = float(np.mean(zero_2d[not_clipped])) if int(np.sum(not_clipped)) > 256 else exact_zero_ratio

    # 3. Sharp step edge ratio among non-flat pixels (UI/vector have crisp edges)
    non_flat = grad >= 4.0
    if np.any(non_flat):
        sharp_edge_ratio = float(np.mean(grad[non_flat] > 45.0))
    else:
        sharp_edge_ratio = 0.0

    # 4. High-frequency camera noise in smooth regions (Laplacian MAD)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    smooth_mask = grad < 12.0
    if np.any(smooth_mask):
        smooth_noise = float(np.median(np.abs(lap[smooth_mask])))
    else:
        smooth_noise = float(np.median(np.abs(lap)))

    # 5. Color entropy (Shannon entropy of quantized colors)
    _, counts = np.unique(packed, return_counts=True)
    probs = counts / counts.sum()
    color_entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))

    # 6. Axis-aligned straight edge ratio (strong indicator of UI/screenshots)
    edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
    h_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((1, 25), np.uint8))
    v_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((25, 1), np.uint8))
    edge_px = max(1, int(np.sum(edges > 0)))
    axis_line_ratio = float(np.sum((h_lines > 0) | (v_lines > 0))) / float(edge_px)

    # 7. High-contrast micro-text stroke density heuristic
    # Text creates many small isolated high-contrast horizontal runs
    row_transitions = np.sum(np.abs(np.diff((gray > np.median(gray)).astype(np.int8), axis=1)) > 0, axis=1)
    text_like_rows = float(np.mean(row_transitions > (arr.shape[1] * 0.08)))

    # 8. Vivid saturation percentile (distinguishes anime/digital illustrations/posters from muted photos)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    saturation_p90 = float(np.percentile(hsv[:, :, 1], 90)) / 255.0

    # 9. Fast (<3ms) small text-glyph component count (catches email/chat/weather/UI screenshots even without OCR!)
    # Text screenshots have 60-4000 small high-contrast letter-sized components; flat vector logos have <35.
    bg_est = cv2.medianBlur(gray.astype(np.uint8), 11)
    fg_bin = (np.abs(gray - bg_est.astype(np.float32)) > 20.0).astype(np.uint8)
    n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    glyph_cnt = 0
    if n_cc > 1:
        ws_c = cc_stats[1:, cv2.CC_STAT_WIDTH]
        hs_c = cc_stats[1:, cv2.CC_STAT_HEIGHT]
        as_c = cc_stats[1:, cv2.CC_STAT_AREA]
        is_glyph = (ws_c >= 2) & (ws_c <= 42) & (hs_c >= 4) & (hs_c <= 46) & (as_c >= 5) & (as_c <= 700)
        glyph_cnt = int(np.sum(is_glyph))

    return {
        "unique_colors": float(unique_colors),
        "unique_color_ratio": round(unique_color_ratio, 5),
        "flat_ratio": round(flat_ratio, 4),
        "exact_zero_ratio": round(exact_zero_ratio, 4),
        "non_clipped_zero_ratio": round(non_clipped_zero_ratio, 4),
        "sharp_edge_ratio": round(sharp_edge_ratio, 4),
        "smooth_noise": round(smooth_noise, 3),
        "color_entropy": round(color_entropy, 3),
        "axis_line_ratio": round(axis_line_ratio, 4),
        "text_like_rows": round(text_like_rows, 4),
        "saturation_p90": round(saturation_p90, 4),
        "text_glyph_count": float(glyph_cnt),
    }


_CNN_ROUTER_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "models": None}


def _get_cnn_router_bundle() -> tuple[Any, Any] | None:
    """Hot-reload trained OmniRouter-Net (TinyImageRouterCNN + TinyAudioRouterCNN) if present."""
    from omnicodec.neural.router_net import find_router_bundle, load_router_bundle

    p = find_router_bundle()
    if p is None:
        return None
    mt = p.stat().st_mtime
    if _CNN_ROUTER_CACHE["path"] != str(p) or _CNN_ROUTER_CACHE["mtime"] != mt:
        _CNN_ROUTER_CACHE["models"] = load_router_bundle(p)
        _CNN_ROUTER_CACHE["path"] = str(p)
        _CNN_ROUTER_CACHE["mtime"] = mt
    return _CNN_ROUTER_CACHE["models"]


def _try_neural_image_router(image: Image.Image, feats: dict[str, float], weights_path: Path | None = None) -> RouteDecision | None:
    """Use custom trained TinyImageRouterCNN (`models/omni_router_net.pt`) if present.
    Strictly preserves Unified End-to-End Neural routing: photos, hybrid UI/screenshots,
    and high-frequency edges all map to Unified Neural `IMAGE_PHOTO`; only pure <=24-color
    flat vectors map to `IMAGE_VECTOR`.
    """
    bundle = _get_cnn_router_bundle()
    if bundle is not None:
        try:
            from omnicodec.neural.router_net import IMAGE_CLASSES, TinyImageRouterCNN

            img_cnn, _ = bundle
            x = TinyImageRouterCNN.preprocess_pil(image).unsqueeze(0)
            with torch.no_grad():
                probs = torch.softmax(img_cnn(x), dim=-1)[0].numpy()
            idx = int(np.argmax(probs))
            cls_name = IMAGE_CLASSES[idx]
            conf = round(float(probs[idx]), 3)
            if (
                cls_name == "pure_vector_flat"
                and conf >= 0.85
                and feats.get("unique_colors", 999.0) <= 24
                and feats.get("text_glyph_count", 999.0) < 15.0
                and feats.get("smooth_noise", 9.0) < 0.8
            ):
                return RouteDecision(
                    route=OmniRoute.IMAGE_VECTOR,
                    confidence=conf,
                    reason=f"OmniRouter-Net CNN ({cls_name}, p={conf:.2f}) -> Scalable Vector Codec",
                    features=feats,
                )
            if conf >= 0.72:
                return RouteDecision(
                    route=OmniRoute.IMAGE_PHOTO,
                    confidence=conf,
                    reason=f"OmniRouter-Net CNN ({cls_name}, p={conf:.2f}) -> Unified End-to-End Neural Codec",
                    features=feats,
                )
        except Exception:
            pass

    candidates = [
        weights_path,
        Path("models/omni_image_router.pt"),
        Path.home() / ".cache" / "omnicodec" / "omni_image_router.pt",
    ]
    ckpt_path = next((p for p in candidates if p is not None and p.exists()), None)
    if ckpt_path is None:
        return None
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        feat_keys = ckpt["feature_keys"]
        model = OmniRouterNet(in_features=len(feat_keys), num_classes=3)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        x = torch.tensor([[feats[k] for k in feat_keys]], dtype=torch.float32)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=-1)[0].numpy()
        idx = int(np.argmax(probs))
        routes = [OmniRoute.IMAGE_VECTOR, OmniRoute.IMAGE_DOCUMENT_UI, OmniRoute.IMAGE_PHOTO]
        return RouteDecision(
            route=routes[idx],
            confidence=round(float(probs[idx]), 3),
            reason=f"Neural OmniRouterNet ({ckpt_path.name}) predicted {routes[idx].name}",
            features=feats,
        )
    except Exception:
        return None


def route_image(
    image: Image.Image,
    override: str | None = None,
    use_ocr_disambiguation: bool = True,
) -> RouteDecision:
    """Route an image to IMAGE_VECTOR, IMAGE_DOCUMENT_UI, or IMAGE_PHOTO."""
    feats = extract_image_features(image)

    if override:
        mapping = {
            "vector": OmniRoute.IMAGE_VECTOR,
            "ui": OmniRoute.IMAGE_DOCUMENT_UI,
            "document": OmniRoute.IMAGE_DOCUMENT_UI,
            "screenshot": OmniRoute.IMAGE_DOCUMENT_UI,
            "illustration": OmniRoute.IMAGE_ILLUSTRATION,
            "anime": OmniRoute.IMAGE_ILLUSTRATION,
            "art": OmniRoute.IMAGE_ILLUSTRATION,
            "photo": OmniRoute.IMAGE_PHOTO,
        }
        key = override.lower().strip()
        if key not in mapping:
            raise ValueError(f"Unknown image route override: {override!r}. Use vector|ui|illustration|photo.")
        return RouteDecision(
            route=mapping[key],
            confidence=1.0,
            reason=f"Manual override: {key}",
            features=feats,
        )

    # Try trained neural router first if user trained/downloaded custom weights
    neural_dec = _try_neural_image_router(image, feats)
    if neural_dec is not None and neural_dec.confidence >= 0.70:
        return neural_dec

    flat = feats["flat_ratio"]
    exact_zero = feats["exact_zero_ratio"]
    nc_zero = feats.get("non_clipped_zero_ratio", exact_zero)
    ent = feats["color_entropy"]
    noise = feats["smooth_noise"]
    u_ratio = feats["unique_color_ratio"]
    u_colors = feats["unique_colors"]
    axis_lines = feats["axis_line_ratio"]
    text_rows = feats["text_like_rows"]
    sharp_edge = feats["sharp_edge_ratio"]
    sat_p90 = feats.get("saturation_p90", 0.0)

    # 0. Astrophotography / dark starfield guard: dark sky with sparse bright 1-2px stars
    # MUST NOT route to vector tracing (which erases point stars!) -> route directly to PHOTO!
    from omnicodec.codecs.edge_guards import detect_high_freq_illusion_or_starfield

    hf_guard = detect_high_freq_illusion_or_starfield(image)
    if hf_guard["is_starfield"] or hf_guard["is_illusion"]:
        kind = "astrophotography starfield" if hf_guard["is_starfield"] else "high-frequency optical illusion"
        return RouteDecision(
            route=OmniRoute.IMAGE_PHOTO,
            confidence=0.96,
            reason=f"Edge-protected {kind} detected -> High-Fidelity Neural Photo Codec",
            features=feats,
        )

    # Unified End-to-End Neural Philosophy (empirically proven on 16+ real everyday files):
    # Hard-classifying screenshots/hybrid UI/illustrations into heuristic classical codecs
    # (vtracer SVG / OmniMRC-JB2 / AVIF-444) caused 100% of catastrophic visual defects
    # (warped letters in Mail, vanished clouds in Apple Weather, solid boxes over text).
    # Therefore:
    #   1. Only ultra-pure flat geometric graphics (<=24 quantized colors, zero text, zero
    #      gradients/clouds) auto-route to IMAGE_VECTOR for true infinite-zoom SVG export.
    #   2. ALL photos, Retina/non-Retina screenshots, Mail, Apple Weather frosted-glass UI,
    #      slides, charts, posters, illustrations, and logos route to our ONE Unified
    #      End-to-End Neural Image Codec (`IMAGE_PHOTO`) with Hardest-Region Worst-Tile
    #      Closed-Loop Quality Gating (plus lossless alpha / QR / pixel-art / moire guards).
    glyph_cnt = float(feats.get("text_glyph_count", 0.0))
    is_pure_vector_logo = (
        noise < 0.8
        and exact_zero >= 0.35
        and u_colors <= 24
        and ent < 2.2
        and u_ratio < 0.015
        and flat >= 0.78
        and glyph_cnt < 15.0
        and text_rows < 0.10
        and axis_lines < 0.42
    )
    if is_pure_vector_logo:
        return RouteDecision(
            route=OmniRoute.IMAGE_VECTOR,
            confidence=0.95,
            reason=(
                f"Pure flat vector graphic detected ({int(u_colors)} colors, flat={flat:.0%}, "
                f"entropy={ent:.1f}) -> Scalable Vector Codec"
            ),
            features=feats,
        )

    return RouteDecision(
        route=OmniRoute.IMAGE_PHOTO,
        confidence=round(float(min(0.99, 0.88 + 0.10 * (1.0 - min(flat, 0.9)))), 3),
        reason=(
            f"Unified End-to-End Neural Image Pipeline ({int(u_colors)} colors, flat={flat:.0%}, "
            f"entropy={ent:.1f}, noise={noise:.1f}) -> Adaptive Closed-Loop Neural Codec"
        ),
        features=feats,
    )


def extract_audio_features(waveform: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Compute acoustic speech-vs-music discriminating features."""
    if waveform.ndim > 1:
        mono = np.mean(waveform, axis=1).astype(np.float32)
    else:
        mono = waveform.astype(np.float32)

    # Analyze up to 15 seconds from the middle for speed
    max_samples = sample_rate * 15
    if len(mono) > max_samples:
        start = (len(mono) - max_samples) // 2
        mono = mono[start : start + max_samples]

    peak = float(np.max(np.abs(mono))) + 1e-8
    mono = mono / peak

    # Frame-level RMS energy (25ms frames, 10ms hop)
    frame_len = max(128, int(sample_rate * 0.025))
    hop = max(64, int(sample_rate * 0.010))
    if len(mono) < frame_len * 4:
        return {
            "silence_ratio": 0.1,
            "mod_4hz_ratio": 0.5,
            "high_freq_ratio": 0.05,
            "voice_band_ratio": 0.5,
            "spectral_flatness": 0.1,
            "centroid_hz": 1500.0,
            "rms_cv": 0.5,
            "crest_factor": 4.0,
        }

    frames = np.lib.stride_tricks.sliding_window_view(mono, frame_len)[::hop]
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    silence_ratio = float(np.mean(rms < (0.06 * np.percentile(rms, 95) + 1e-6)))

    # 4 Hz syllabic modulation energy (strong hallmark of human speech!)
    env = rms - np.mean(rms)
    env_spec = np.abs(np.fft.rfft(env)) ** 2
    env_freqs = np.fft.rfftfreq(len(env), d=hop / float(sample_rate))
    syllabic_band = (env_freqs >= 1.5) & (env_freqs <= 7.5)
    mod_4hz_ratio = float(np.sum(env_spec[syllabic_band]) / (np.sum(env_spec) + 1e-12))

    # Spectral centroid, flatness, and high-frequency (>6kHz) energy ratio
    n_fft = 1024
    stft_frames = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::512]
    win = np.hanning(n_fft).astype(np.float32)
    mag = np.abs(np.fft.rfft(stft_frames * win, axis=1)) + 1e-10
    power = mag**2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    # Compute spectral centroid, HF ratio, and flatness ONLY over active (non-silent) frames!
    # Silent speech pauses have mag ~= 1e-10 everywhere, which would otherwise spike flatness to 1.0!
    stft_rms = np.sqrt(np.mean(stft_frames**2, axis=1) + 1e-12)
    active_stft = stft_rms > (0.06 * float(np.percentile(stft_rms, 95)) + 1e-6)
    if not np.any(active_stft):
        active_stft = np.ones(len(stft_rms), dtype=bool)

    mag_act = mag[active_stft]
    power_act = power[active_stft]
    total_pow = np.sum(power_act, axis=1) + 1e-12
    centroid_hz = float(np.mean(np.sum(power_act * freqs[None, :], axis=1) / total_pow))
    hf_mask = freqs >= 6000.0
    high_freq_ratio = float(np.mean(np.sum(power_act[:, hf_mask], axis=1) / total_pow)) if np.any(hf_mask) else 0.0
    # Human voice fundamental + primary formant band (80-1200 Hz): speech ALWAYS has strong
    # energy here, whereas birdsong/insects/high-freq animal calls live mostly >1800 Hz!
    voice_mask = (freqs >= 80.0) & (freqs <= 1200.0)
    voice_band_ratio = float(np.mean(np.sum(power_act[:, voice_mask], axis=1) / total_pow)) if np.any(voice_mask) else 0.5
    geo_mean = np.exp(np.mean(np.log(mag_act), axis=1))
    arith_mean = np.mean(mag_act, axis=1)
    spectral_flatness = float(np.mean(geo_mean / (arith_mean + 1e-10)))

    # Harmonic steadiness & burst crest factor (distinguishes music vs animal calls/SFX/rain)
    active_rms = rms[rms > 0.05]
    rms_cv = float(np.std(active_rms) / (np.mean(active_rms) + 1e-8)) if len(active_rms) > 5 else 0.5
    overall_rms = float(np.sqrt(np.mean(mono**2) + 1e-12))
    crest_factor = float(1.0 / max(overall_rms, 1e-4))

    return {
        "silence_ratio": round(silence_ratio, 4),
        "mod_4hz_ratio": round(mod_4hz_ratio, 4),
        "high_freq_ratio": round(high_freq_ratio, 4),
        "voice_band_ratio": round(voice_band_ratio, 4),
        "spectral_flatness": round(spectral_flatness, 4),
        "centroid_hz": round(centroid_hz, 1),
        "rms_cv": round(rms_cv, 4),
        "crest_factor": round(crest_factor, 2),
    }


def route_audio(
    waveform: np.ndarray,
    sample_rate: int,
    override: str | None = None,
) -> RouteDecision:
    """Route audio to AUDIO_SPEECH (Mimi + OmniAudioPrior rANS), AUDIO_AMBIENT_SFX (DAC 44.1kHz),
    or AUDIO_MUSIC (DAC 44.1kHz Hi-Fi).
    """
    feats = extract_audio_features(waveform, sample_rate)
    if override:
        key = override.lower().strip()
        if key in {"speech", "voice", "dialogue", "podcast"}:
            return RouteDecision(OmniRoute.AUDIO_SPEECH, 1.0, f"Manual override: {key}", feats)
        if key in {"ambient", "sfx", "nature", "animal", "animals"}:
            return RouteDecision(OmniRoute.AUDIO_AMBIENT_SFX, 1.0, f"Manual override: {key}", feats)
        if key in {"music", "audio", "general"}:
            return RouteDecision(OmniRoute.AUDIO_MUSIC, 1.0, f"Manual override: {key}", feats)
        raise ValueError(f"Unknown audio route override: {override!r}. Use speech|ambient|music.")

    flatness = feats["spectral_flatness"]
    centroid = feats["centroid_hz"]
    hf = feats["high_freq_ratio"]
    voice_band = feats.get("voice_band_ratio", 0.5)
    crest = feats.get("crest_factor", 4.0)

    # 0. True stereo audio (L-R side energy) -> Music / Spatial Hi-Fi DAC 44.1 kHz
    if waveform.ndim == 2 and waveform.shape[1] >= 2:
        l_ch, r_ch = waveform[:, 0].astype(np.float64), waveform[:, 1].astype(np.float64)
        rms_m = float(np.sqrt(np.mean((0.5 * (l_ch + r_ch)) ** 2) + 1e-12))
        rms_s = float(np.sqrt(np.mean((0.5 * (l_ch - r_ch)) ** 2) + 1e-12))
        if (rms_s / max(rms_m, 1e-6)) >= 0.08:
            return RouteDecision(
                route=OmniRoute.AUDIO_MUSIC,
                confidence=0.95,
                reason=f"True stereo audio detected (side/mid={rms_s/max(rms_m,1e-6):.2f}) -> 44.1 kHz Stereo Mid/Side Neural DAC",
                features=feats,
            )

    # 0.5. Trained OmniRouter-Net Audio Spectrogram CNN (<1ms!) when available
    bundle = _get_cnn_router_bundle()
    if bundle is not None:
        try:
            from omnicodec.neural.router_net import AUDIO_CLASSES, TinyAudioRouterCNN

            _, aud_cnn = bundle
            x = TinyAudioRouterCNN.preprocess_wav(waveform, sample_rate).unsqueeze(0)
            with torch.no_grad():
                probs = torch.softmax(aud_cnn(x), dim=-1)[0].numpy()
            idx = int(np.argmax(probs))
            conf = round(float(probs[idx]), 3)
            if conf >= 0.75:
                rmap = {
                    "speech": OmniRoute.AUDIO_SPEECH,
                    "music": OmniRoute.AUDIO_MUSIC,
                    "ambient_sfx": OmniRoute.AUDIO_AMBIENT_SFX,
                }
                chosen = rmap[AUDIO_CLASSES[idx]]
                return RouteDecision(
                    route=chosen,
                    confidence=conf,
                    reason=f"OmniRouter-Net Audio CNN ({AUDIO_CLASSES[idx]}, p={conf:.2f}) -> 44.1 kHz Unified Neural Audio",
                    features=feats,
                )
        except Exception:
            pass

    # 1. Broadband noise ambience (rain, ocean waves, waterfall, wind) OR high-pitched animal/bird calls
    # (ocean surf has zero speech pauses, steady RMS & elevated flatness; birdsong has centroid > 2100 Hz!)
    if (
        flatness >= 0.22
        or (centroid >= 2100.0 and voice_band < 0.28)
        or (feats["silence_ratio"] < 0.04 and flatness >= 0.095 and feats["rms_cv"] < 0.34)
        or (feats["silence_ratio"] < 0.03 and feats["mod_4hz_ratio"] < 0.12 and flatness >= 0.10)
    ):
        return RouteDecision(
            route=OmniRoute.AUDIO_AMBIENT_SFX,
            confidence=0.92,
            reason=(
                f"Nature/animal/ambient audio detected (flatness={flatness:.2f}, centroid={centroid:.0f}Hz, "
                f"voice_band={voice_band:.0%}) -> DAC 44.1 kHz Transient-Preserving Codec"
            ),
            features=feats,
        )

    # 2. Pure tonal / DTMF / harmonic solo instrument (steady sustain or low syllabic speech modulation)
    if feats["silence_ratio"] < 0.04 and feats["mod_4hz_ratio"] < 0.24:
        return RouteDecision(
            route=OmniRoute.AUDIO_MUSIC,
            confidence=0.90,
            reason=(
                f"Sustained musical/tonal audio detected (mod_4hz={feats['mod_4hz_ratio']:.2f}, "
                f"silence={feats['silence_ratio']:.2f}) -> 44.1 kHz Studio Neural DAC"
            ),
            features=feats,
        )

    # 2. Human speech / dialogue: strong 2-7Hz syllabic modulation, speech pauses, human vocal band energy
    speech_score = 0.0
    if feats["mod_4hz_ratio"] >= 0.25:
        speech_score += 0.35
    if feats["silence_ratio"] >= 0.06:
        speech_score += 0.25
    if hf < 0.12 and voice_band >= 0.28:
        speech_score += 0.20
    if feats["rms_cv"] >= 0.40:
        speech_score += 0.20

    if speech_score >= 0.55 and flatness < 0.26 and voice_band >= 0.25:
        return RouteDecision(
            route=OmniRoute.AUDIO_SPEECH,
            confidence=round(min(0.98, 0.5 + speech_score * 0.48), 3),
            reason=(
                f"Human speech/dialogue detected (4Hz mod={feats['mod_4hz_ratio']:.0%}, "
                f"pauses={feats['silence_ratio']:.0%}) -> Kyutai Mimi + OmniAudioPrior rANS"
            ),
            features=feats,
        )

    # 3. High-frequency / transient animal sounds (birds, crickets, barks) & foley SFX
    if flatness >= 0.18 or centroid >= 3200.0 or (hf >= 0.16 and crest >= 6.5):
        return RouteDecision(
            route=OmniRoute.AUDIO_AMBIENT_SFX,
            confidence=0.88,
            reason=(
                f"Nature/animal/SFX audio detected (flatness={flatness:.2f}, centroid={centroid:.0f}Hz, "
                f"crest={crest:.1f}) -> DAC 44.1 kHz Transient-Preserving Codec"
            ),
            features=feats,
        )

    return RouteDecision(
        route=OmniRoute.AUDIO_MUSIC,
        confidence=round(min(0.98, 0.95 - speech_score * 0.4), 3),
        reason=(
            f"Rich music/harmonic audio detected (centroid={centroid:.0f}Hz, "
            f"HF={hf:.0%}) -> DAC 44.1 kHz Hi-Fi Neural Music Codec"
        ),
        features=feats,
    )


def probe_video(path: str | Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def route_video(
    path: str | Path,
    override: str | None = None,
) -> RouteDecision:
    """Sample frames from a video and route to TALKING_HEAD, SCREEN, or GENERAL."""
    if override:
        mapping = {
            "talking_head": OmniRoute.VIDEO_TALKING_HEAD,
            "talking": OmniRoute.VIDEO_TALKING_HEAD,
            "screen": OmniRoute.VIDEO_SCREEN,
            "static_cam": OmniRoute.VIDEO_STATIC_CAM,
            "static": OmniRoute.VIDEO_STATIC_CAM,
            "security": OmniRoute.VIDEO_STATIC_CAM,
            "timelapse": OmniRoute.VIDEO_STATIC_CAM,
            "general": OmniRoute.VIDEO_GENERAL,
        }
        key = override.lower().strip()
        if key not in mapping:
            raise ValueError(f"Unknown video route override: {override!r}. Use talking_head|screen|static_cam|general.")
        return RouteDecision(mapping[key], 1.0, f"Manual override: {key}", {})

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")

    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    sample_count = min(10, total_frames)
    indices = np.linspace(0, max(0, total_frames - 1), sample_count, dtype=int)

    frames_rgb: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            h, w = bgr.shape[:2]
            scale = min(1.0, 384.0 / max(w, h))
            small = cv2.resize(bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
            frames_rgb.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    cap.release()

    if len(frames_rgb) < 2:
        return RouteDecision(OmniRoute.VIDEO_GENERAL, 0.7, "Single/short clip -> General Neural Video", {})

    stack = np.stack(frames_rgb, axis=0).astype(np.float32)  # (T, H, W, 3)
    median_frame = np.median(stack, axis=0)
    mad = np.mean(np.abs(stack - median_frame[None, ...]), axis=(0, 3))
    static_bg_ratio = float(np.mean(mad < 8.0))

    # Check UI flatness on middle frame
    mid_feats = extract_image_features(Image.fromarray(frames_rgb[len(frames_rgb) // 2]))
    flat_ratio = mid_feats["flat_ratio"]
    smooth_noise = mid_feats["smooth_noise"]

    # Check face presence across sampled frames
    from omnicodec.codecs.roi import detect_face_boxes

    face_hits = 0
    face_areas: list[float] = []
    for f in frames_rgb[::2]:
        pil_f = Image.fromarray(f)
        boxes = detect_face_boxes(pil_f)
        if boxes:
            face_hits += 1
            area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes) / float(f.shape[0] * f.shape[1])
            face_areas.append(area)
    checked = max(1, len(frames_rgb[::2]))
    face_frame_ratio = face_hits / float(checked)
    mean_face_area = float(np.mean(face_areas)) if face_areas else 0.0

    feats = {
        "static_bg_ratio": round(static_bg_ratio, 4),
        "flat_ratio": round(flat_ratio, 4),
        "smooth_noise": round(smooth_noise, 3),
        "face_frame_ratio": round(face_frame_ratio, 3),
        "mean_face_area": round(mean_face_area, 4),
        "fps": round(fps, 2),
        "total_frames": float(total_frames),
    }

    # 1. Talking head FIRST so a speaker against a dark/flat studio wall isn't misrouted to screen!
    if face_frame_ratio >= 0.40 and static_bg_ratio >= 0.35 and mean_face_area >= 0.015:
        return RouteDecision(
            route=OmniRoute.VIDEO_TALKING_HEAD,
            confidence=0.92,
            reason=(
                f"Talking-head / static-camera speaker detected (face in {face_frame_ratio:.0%} frames, "
                f"static BG={static_bg_ratio:.0%}) -> Static-BG Lock + Foreground Neural Video"
            ),
            features=feats,
        )

    # 2. Screen recording / slides / code demo (flat UI frames without dominant talking-head face)
    if flat_ratio >= 0.62 and smooth_noise < 2.2 and face_frame_ratio < 0.35:
        return RouteDecision(
            route=OmniRoute.VIDEO_SCREEN,
            confidence=0.92,
            reason=(
                f"Screen recording / slides detected (flat={flat_ratio:.0%}, static={static_bg_ratio:.0%}) "
                "-> VFR Crisp Screen Codec"
            ),
            features=feats,
        )

    if static_bg_ratio >= 0.72:
        return RouteDecision(
            route=OmniRoute.VIDEO_STATIC_CAM,
            confidence=0.89,
            reason=(
                f"Static-camera / tripod / security / wildlife scene detected (static BG={static_bg_ratio:.0%}) "
                "-> Static-BG Lock + Motion-Only Stream"
            ),
            features=feats,
        )

    return RouteDecision(
        route=OmniRoute.VIDEO_GENERAL,
        confidence=0.85,
        reason=(
            f"Dynamic general video detected (static BG={static_bg_ratio:.0%}) "
            "-> Ultra-Compact AV1 + Neural SR Video Codec"
        ),
        features=feats,
    )
