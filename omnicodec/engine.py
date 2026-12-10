"""High-level OmniCodec SDK: unified compress / decompress / inspect / matched-baseline."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pillow_avif  # noqa: F401
from PIL import Image, ImageOps

from omnicodec.codecs.audio import (
    decode_audio_container,
    encode_audio_array,
    load_audio_file,
    save_audio_file,
)
from omnicodec.codecs.image_illustration import decode_illustration_image, encode_illustration_image
from omnicodec.codecs.image_photo import decode_photo_image, encode_photo_image
from omnicodec.codecs.image_ui import decode_ui_image, encode_ui_image
from omnicodec.codecs.image_vector import decode_vector_image, encode_vector_image
from omnicodec.codecs.video import decode_video_container, encode_video_file
from omnicodec.container import OmniContainer, OmniRoute
from omnicodec.router import detect_media_type, route_image


@dataclass
class CompressResult:
    input_path: Path
    output_path: Path
    media_type: str
    route: OmniRoute
    router_reason: str
    original_bytes: int
    omni_bytes: int
    compression_ratio: float
    encode_seconds: float
    layer_breakdown: dict[str, int] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DecompressResult:
    input_path: Path
    output_path: Path
    media_type: str
    route: OmniRoute
    decode_seconds: float
    extra: dict[str, Any] = field(default_factory=dict)


def compress_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    quality: int = 50,
    target_kb: float | None = None,
    route_override: str | None = None,
    photo_engine: str = "swin2sr",
    prompt: str = "",
    enable_roi: bool = True,
) -> CompressResult:
    """Auto-route and compress any Image, Audio, or Video file into `.omni`."""
    t0 = time.perf_counter()
    in_p = Path(input_path)
    if not in_p.exists():
        raise FileNotFoundError(f"Input file not found: {in_p}")

    out_p = Path(output_path) if output_path else in_p.with_suffix(".omni")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    media_type = detect_media_type(in_p)
    orig_bytes = in_p.stat().st_size
    orig_fmt = in_p.suffix.lstrip(".").lower()
    router_reason = ""

    if media_type == "image":
        img = ImageOps.exif_transpose(Image.open(in_p)).convert("RGB")
        decision = route_image(img, override=route_override)
        router_reason = decision.reason

        if decision.route == OmniRoute.IMAGE_VECTOR:
            container, _ = encode_vector_image(
                img,
                quality=quality,
                original_size_bytes=orig_bytes,
                original_format=orig_fmt,
            )
            # Safety fallback if vectorization exploded or lost crisp detail (e.g., small UI text)
            est_psnr = float(container.header.extra.get("estimated_psnr", 0.0))
            vec_size = len(container.to_bytes())
            if route_override is None and (est_psnr < 31.0 or (orig_bytes > 0 and vec_size > orig_bytes * 0.7)):
                container, _ = encode_ui_image(
                    img,
                    quality=quality,
                    original_size_bytes=orig_bytes,
                    original_format=orig_fmt,
                )
                router_reason = f"{router_reason} -> auto-fallback to UI codec (PSNR/size guard)"

        elif decision.route == OmniRoute.IMAGE_DOCUMENT_UI:
            container, _ = encode_ui_image(
                img,
                quality=quality,
                original_size_bytes=orig_bytes,
                original_format=orig_fmt,
            )
        elif decision.route == OmniRoute.IMAGE_ILLUSTRATION:
            container, _ = encode_illustration_image(
                img,
                quality=quality,
                original_size_bytes=orig_bytes,
                original_format=orig_fmt,
            )
        else:
            container, _ = encode_photo_image(
                img,
                quality=quality,
                target_kb=target_kb,
                engine=photo_engine,
                prompt=prompt,
                enable_roi=enable_roi,
                original_size_bytes=orig_bytes,
                original_format=orig_fmt,
            )

        container.header.extra["router_reason"] = router_reason
        container.header.extra["router_confidence"] = decision.confidence
        container.header.extra["router_features"] = decision.features

    elif media_type == "audio":
        wav, sr = load_audio_file(in_p)
        container, decision = encode_audio_array(
            wav,
            sr,
            quality=quality,
            route_override=route_override,
            original_size_bytes=orig_bytes,
            original_format=orig_fmt,
        )
        router_reason = decision.reason

    elif media_type == "video":
        container, decision = encode_video_file(
            in_p,
            quality=quality,
            route_override=route_override,
            photo_engine=photo_engine,
        )
        router_reason = decision.reason

    else:
        raise ValueError(f"Unsupported media type: {media_type}")

    omni_bytes = container.save(out_p)
    elapsed = time.perf_counter() - t0

    return CompressResult(
        input_path=in_p,
        output_path=out_p,
        media_type=media_type,
        route=container.header.route,
        router_reason=router_reason,
        original_bytes=orig_bytes,
        omni_bytes=omni_bytes,
        compression_ratio=round(orig_bytes / max(1, omni_bytes), 2),
        encode_seconds=round(elapsed, 3),
        layer_breakdown=dict(container.stored_chunk_sizes),
        extra=dict(container.header.extra),
    )


def decompress_file(
    omni_path: str | Path,
    output_path: str | Path | None = None,
    scale: float = 1.0,
    photo_engine_override: str | None = None,
    neural_video_frames: bool = False,
) -> DecompressResult:
    """Decompress any `.omni` file back into a standard playable/viewable file."""
    t0 = time.perf_counter()
    in_p = Path(omni_path)
    container = OmniContainer.load(in_p)
    route = container.header.route
    media_type = route.media_type

    if output_path is None:
        default_ext = {"image": ".png", "audio": ".wav", "video": ".mp4"}.get(media_type, ".bin")
        out_p = in_p.with_name(f"{in_p.stem}_decoded{default_ext}")
    else:
        out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    extra: dict[str, Any] = {}

    if route == OmniRoute.IMAGE_VECTOR:
        img, svg_text = decode_vector_image(container, scale=scale)
        if out_p.suffix.lower() == ".svg":
            out_p.write_text(svg_text, encoding="utf-8")
        else:
            img.save(out_p)
        extra["scalable"] = True

    elif route == OmniRoute.IMAGE_DOCUMENT_UI:
        img = decode_ui_image(container)
        img.save(out_p)

    elif route == OmniRoute.IMAGE_ILLUSTRATION:
        img = decode_illustration_image(container)
        img.save(out_p)

    elif route == OmniRoute.IMAGE_PHOTO:
        img, _layer1 = decode_photo_image(container, engine_override=photo_engine_override)
        img.save(out_p)

    elif route in {OmniRoute.AUDIO_SPEECH, OmniRoute.AUDIO_MUSIC, OmniRoute.AUDIO_AMBIENT_SFX}:
        wav, sr = decode_audio_container(container)
        save_audio_file(out_p, wav, sr)
        extra["sample_rate"] = sr
        extra["num_samples"] = len(wav)

    elif route in {
        OmniRoute.VIDEO_TALKING_HEAD,
        OmniRoute.VIDEO_SCREEN,
        OmniRoute.VIDEO_STATIC_CAM,
        OmniRoute.VIDEO_GENERAL,
    }:
        decode_video_container(container, out_p, neural_upscale_frames=neural_video_frames)

    else:
        raise ValueError(f"Unsupported route in container: {route}")

    elapsed = time.perf_counter() - t0
    return DecompressResult(
        input_path=in_p,
        output_path=out_p,
        media_type=media_type,
        route=route,
        decode_seconds=round(elapsed, 3),
        extra=extra,
    )


def inspect_file(omni_path: str | Path) -> dict[str, Any]:
    p = Path(omni_path)
    container = OmniContainer.load(p)
    return container.inspect_dict(total_bytes=p.stat().st_size)


def make_matched_size_baseline(
    image: Image.Image,
    target_bytes: int,
    fmt: str = "JPEG",
) -> tuple[Image.Image, bytes, int]:
    """Binary-search JPEG/WEBP/AVIF quality to match a target byte budget rapidly.

    Uses fast encoder presets and fewer iterations for AVIF so Web Studio stays snappy.
    """
    rgb = image.convert("RGB")
    is_avif = fmt.upper() == "AVIF"
    lo, hi = 1, 95
    iters = 4 if is_avif else 7
    best_bytes = b""
    best_q = 1
    best_diff = 10**12

    for _ in range(iters):
        mid = (lo + hi) // 2
        buf = io.BytesIO()
        if is_avif:
            rgb.save(buf, format="AVIF", quality=mid, speed=10)
        elif fmt.upper() == "WEBP":
            rgb.save(buf, format="WEBP", quality=mid, method=1)
        else:
            rgb.save(buf, format="JPEG", quality=mid, optimize=True, progressive=True)
        raw = buf.getvalue()
        diff = abs(len(raw) - target_bytes)
        if diff < best_diff:
            best_diff = diff
            best_bytes = raw
            best_q = mid
        if len(raw) > target_bytes:
            hi = max(lo, mid - 1)
        else:
            lo = min(hi, mid + 1)

    decoded = Image.open(io.BytesIO(best_bytes)).convert("RGB")
    return decoded, best_bytes, best_q
