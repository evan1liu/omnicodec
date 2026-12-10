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
    exact_zero_ratio = float(np.mean(dx_zero[:-1, :] & dy_zero[:, :-1]))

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

    return {
        "unique_colors": float(unique_colors),
        "unique_color_ratio": round(unique_color_ratio, 5),
        "flat_ratio": round(flat_ratio, 4),
        "exact_zero_ratio": round(exact_zero_ratio, 4),
        "sharp_edge_ratio": round(sharp_edge_ratio, 4),
        "smooth_noise": round(smooth_noise, 3),
        "color_entropy": round(color_entropy, 3),
        "axis_line_ratio": round(axis_line_ratio, 4),
        "text_like_rows": round(text_like_rows, 4),
        "saturation_p90": round(saturation_p90, 4),
    }


def _try_neural_image_router(feats: dict[str, float], weights_path: Path | None = None) -> RouteDecision | None:
    """Use custom trained OmniRouterNet weights if present."""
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
    neural_dec = _try_neural_image_router(feats)
    if neural_dec is not None and neural_dec.confidence >= 0.70:
        return neural_dec

    flat = feats["flat_ratio"]
    exact_zero = feats["exact_zero_ratio"]
    ent = feats["color_entropy"]
    noise = feats["smooth_noise"]
    u_ratio = feats["unique_color_ratio"]
    u_colors = feats["unique_colors"]
    axis_lines = feats["axis_line_ratio"]
    text_rows = feats["text_like_rows"]
    sharp_edge = feats["sharp_edge_ratio"]
    sat_p90 = feats.get("saturation_p90", 0.0)

    # Digital graphics / screenshots have large runs of exact identical RGB pixels
    # (exact_zero >= 0.42) or tiny discrete color palettes (u_colors <= 160).
    # Real camera photos (even iPhone portraits against plain walls) have smooth
    # lighting gradients so exact_zero is low and unique quantized colors are high!
    is_synthetic = (
        (exact_zero >= 0.42 and flat >= 0.62 and noise < 2.5)
        or (u_colors <= 160 and exact_zero >= 0.25 and flat >= 0.50)
        or (ent < 3.6 and exact_zero >= 0.35)
    )

    if not is_synthetic:
        # Check for Anime / Digital Art / Posters: clean digital shading (low camera noise),
        # high smooth regions, rich gradients, crisp ink lines or vivid cel saturation, low UI boxes
        is_illustration = (
            noise < 1.6
            and flat >= 0.62
            and axis_lines < 0.16
            and exact_zero >= 0.12
            and (sharp_edge >= 0.14 or sat_p90 >= 0.58)
        )
        if is_illustration:
            return RouteDecision(
                route=OmniRoute.IMAGE_ILLUSTRATION,
                confidence=0.88,
                reason=(
                    f"Digital illustration / anime / art detected (flat={flat:.0%}, "
                    f"noise={noise:.2f}, sat={sat_p90:.0%}) -> Edge-Preserving 4:4:4 Codec"
                ),
                features=feats,
            )

        return RouteDecision(
            route=OmniRoute.IMAGE_PHOTO,
            confidence=round(float(min(0.99, 0.72 + (1.0 - flat) * 0.25)), 3),
            reason=(
                f"Continuous-tone photo detected (flat={flat:.0%}, entropy={ent:.1f} bits, "
                f"noise={noise:.1f}) -> Foveated Semantic Neural Codec"
            ),
            features=feats,
        )

    # Fast-path obvious UI screenshots without paying ~600ms RapidOCR overhead!
    if axis_lines >= 0.16 and exact_zero >= 0.45 and u_colors > 120:
        return RouteDecision(
            route=OmniRoute.IMAGE_DOCUMENT_UI,
            confidence=0.94,
            reason=(
                f"Text/UI screenshot detected (flat={flat:.0%}, exact_flat={exact_zero:.0%}, "
                f"axis_lines={axis_lines:.0%}) -> OmniMRC-JB2 Crisp UI Codec"
            ),
            features=feats,
        )

    # Synthetic image: distinguish Vector Graphic (logo/icon/diagram) vs UI/Code/Document
    text_boxes = 0
    if use_ocr_disambiguation and u_colors <= 380:
        try:
            from omnicodec.codecs.roi import detect_text_boxes

            boxes = detect_text_boxes(image, max_side=640)
            text_boxes = len(boxes)
            feats["detected_text_boxes"] = float(text_boxes)
        except Exception:
            text_boxes = 0

    is_ui_doc = (
        text_boxes >= 5
        or (text_rows >= 0.16 and text_boxes >= 2)
        or (axis_lines >= 0.22 and text_boxes >= 3)
        or (axis_lines >= 0.48)
        or (u_colors > 450 and axis_lines >= 0.18)
    )

    if is_ui_doc:
        return RouteDecision(
            route=OmniRoute.IMAGE_DOCUMENT_UI,
            confidence=0.90,
            reason=(
                f"Text/UI screenshot detected ({text_boxes} text regions, flat={flat:.0%}, "
                f"axis_lines={axis_lines:.0%}) -> Crisp UI/Text Codec"
            ),
            features=feats,
        )

    if u_colors <= 350 and u_ratio < 0.025 and flat >= 0.58:
        return RouteDecision(
            route=OmniRoute.IMAGE_VECTOR,
            confidence=0.92,
            reason=(
                f"Flat graphic/logo detected ({int(u_colors)} quantized colors, flat={flat:.0%}, "
                f"noise={noise:.1f}) -> Scalable Vector Codec"
            ),
            features=feats,
        )

    return RouteDecision(
        route=OmniRoute.IMAGE_DOCUMENT_UI,
        confidence=0.80,
        reason=(
            f"Clean digital graphic detected (flat={flat:.0%}, entropy={ent:.1f}) -> Crisp UI Codec"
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
            "spectral_flatness": 0.1,
            "centroid_hz": 1500.0,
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
    crest = feats.get("crest_factor", 4.0)

    # 1. Pure broadband noise ambience (rain, waterfall, wind, white/pink noise)
    if flatness >= 0.32:
        return RouteDecision(
            route=OmniRoute.AUDIO_AMBIENT_SFX,
            confidence=0.92,
            reason=(
                f"Broadband nature/ambient audio detected (flatness={flatness:.2f}, centroid={centroid:.0f}Hz) "
                "-> DAC 44.1 kHz Transient-Preserving Codec"
            ),
            features=feats,
        )

    # 2. Human speech / dialogue: strong 2-7Hz syllabic modulation, speech pauses, dynamic RMS, low >6kHz energy
    speech_score = 0.0
    if feats["mod_4hz_ratio"] >= 0.25:
        speech_score += 0.35
    if feats["silence_ratio"] >= 0.06:
        speech_score += 0.25
    if hf < 0.12:
        speech_score += 0.20
    if feats["rms_cv"] >= 0.40:
        speech_score += 0.20

    if speech_score >= 0.55 and flatness < 0.26:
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

    if flat_ratio >= 0.62 and smooth_noise < 2.2:
        return RouteDecision(
            route=OmniRoute.VIDEO_SCREEN,
            confidence=0.92,
            reason=(
                f"Screen recording / slides detected (flat={flat_ratio:.0%}, static={static_bg_ratio:.0%}) "
                "-> VFR Crisp Screen Codec"
            ),
            features=feats,
        )

    if face_frame_ratio >= 0.50 and static_bg_ratio >= 0.35 and mean_face_area >= 0.015:
        return RouteDecision(
            route=OmniRoute.VIDEO_TALKING_HEAD,
            confidence=0.90,
            reason=(
                f"Talking-head / static-camera speaker detected (face in {face_frame_ratio:.0%} frames, "
                f"static BG={static_bg_ratio:.0%}) -> Static-BG Lock + Foreground Neural Video"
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
