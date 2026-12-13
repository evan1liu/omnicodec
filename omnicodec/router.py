"""Unified Modality Dispatch for OmniCodec (.omni).

ZERO hand-coded content classifiers or subcategory splitters!
Dispatches strictly by physical media modality (Image / Audio / Video):
  - All Images -> ONE Generalized Dual-System Neural Image Codec (`OmniImage-V4`: Microsoft 2026 DCVC-UF-Intra + Dec-2026 Qwen4 Vision)
  - All Audio  -> ONE Generalized 48 kHz Stereo Neural Audio Codec (`OmniAudio-V4`: April 2026 OpenMOSS MOSS-Audio-Tokenizer-v2 + Pretrained Causal Predictor)
  - All Video  -> ONE Generalized Neural Video Codec (`OmniVideo-V4`: Microsoft 2026 DCVC-UF HT-L + Equal Paused-Frame Fix + Dec-2026 Qwen4 3D Vision)
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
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


def detect_media_type(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext in VIDEO_EXTS:
        return "video"
    raise ValueError(f"Unsupported file extension: {ext!r}")


def route_image(
    image: Image.Image,
    override: str | None = None,
    use_ocr_disambiguation: bool = False,
) -> RouteDecision:
    """All images dispatch to ONE generalized Dual-System neural image codec."""
    _ = (image, use_ocr_disambiguation)
    if override and override.lower().strip() not in {"vector", "ui", "document", "screenshot", "illustration", "anime", "art", "photo", "auto"}:
        raise ValueError(f"Unknown image override: {override!r}")
    return RouteDecision(
        route=OmniRoute.IMAGE_PHOTO,
        confidence=1.0,
        reason="Unified Dual-System Neural Image Codec",
    )


def route_audio(
    waveform: np.ndarray,
    sample_rate: int,
    override: str | None = None,
) -> RouteDecision:
    """All audio dispatches to ONE generalized 48 kHz Stereo neural audio codec."""
    _ = (waveform, sample_rate)
    if override and override.lower().strip() not in {"speech", "music", "ambient", "sfx", "auto"}:
        raise ValueError(f"Unknown audio override: {override!r}")
    return RouteDecision(
        route=OmniRoute.AUDIO_MUSIC,
        confidence=1.0,
        reason="Unified 48 kHz Stereo Neural Audio Codec (OmniAudio-V4)",
    )


def probe_video(video_path: str | Path) -> dict[str, Any]:
    """Read technical container stream metadata (width, height, fps, color/HDR tags) via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def route_video(
    video_path: str | Path,
    override: str | None = None,
) -> RouteDecision:
    """All video dispatches to ONE generalized neural video codec (zero scene-category splitters)."""
    _ = video_path
    if override and override.lower().strip() not in {"talking_head", "screen", "static", "general", "auto"}:
        raise ValueError(f"Unknown video override: {override!r}")
    return RouteDecision(
        route=OmniRoute.VIDEO_GENERAL,
        confidence=1.0,
        reason="Unified Dual-System Neural Video Codec (OmniVideo-V4 HT-L)",
    )
