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
from omnicodec.codecs.edge_guards import (
    apply_lossless_patches,
    detect_high_freq_illusion_or_starfield,
    detect_qr_and_barcode_boxes,
    encode_lossless_discrete_bytes,
    is_pure_qr_or_pixel_art,
    load_image_with_edge_metadata,
    pack_lossless_qr_patches,
    restore_alpha_channel,
    sniff_media_type,
)
from omnicodec.codecs.image_illustration import decode_illustration_image, encode_illustration_image
from omnicodec.codecs.image_photo import decode_photo_image, encode_photo_image
from omnicodec.codecs.image_ui import decode_ui_image, encode_ui_image
from omnicodec.codecs.image_vector import decode_vector_image, encode_vector_image
from omnicodec.codecs.video import decode_video_container, encode_video_file
from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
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


def load_image_rgb_clean(path: str | Path) -> Image.Image:
    """Load any image with EXIF orientation fix, 16-bit scaling, CMYK, and white RGBA compositing."""
    rgb, _, _ = load_image_with_edge_metadata(path)
    return rgb


def compress_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    quality: int = 50,
    target_kb: float | None = None,
    route_override: str | None = None,
    photo_engine: str = "auto",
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

    media_type = sniff_media_type(in_p)
    if media_type == "omni":
        raise ValueError("Input file is already a .omni archive; use decompress_file() instead.")
    orig_bytes = in_p.stat().st_size
    orig_fmt = in_p.suffix.lstrip(".").lower()
    router_reason = ""

    if media_type == "image":
        img, alpha_blob, edge_meta = load_image_with_edge_metadata(in_p)
        is_discrete_lossless, discrete_reason = is_pure_qr_or_pixel_art(img)

        if is_discrete_lossless and route_override is None:
            raw_discrete = encode_lossless_discrete_bytes(img)
            router_reason = f"Bit-exact discrete graphic detected ({discrete_reason}) -> Lossless Palette/1-Bit Codec"
            header = OmniHeader(
                route=OmniRoute.IMAGE_DOCUMENT_UI,
                quality=100,
                width=img.width,
                height=img.height,
                original_size_bytes=orig_bytes,
                original_format=orig_fmt,
                model_id=f"omni-lossless-{discrete_reason}-v1",
                extra={
                    "lossless_discrete": True,
                    "discrete_kind": discrete_reason,
                    "ui_mode": discrete_reason,
                    "has_alpha": bool(alpha_blob),
                    "router_reason": router_reason,
                    "router_confidence": 0.99,
                },
            )
            container = OmniContainer(header=header)
            container.add_chunk(ChunkType.BASE_SCAFFOLD, raw_discrete, compress=False)
            if alpha_blob:
                container.add_chunk(ChunkType.ALPHA_MASK, alpha_blob, compress=False)
        else:
            decision = route_image(img, override=route_override)
            router_reason = decision.reason
            qr_boxes = detect_qr_and_barcode_boxes(img)

            if decision.route == OmniRoute.IMAGE_VECTOR:
                container, _ = encode_vector_image(
                    img,
                    quality=quality,
                    original_size_bytes=orig_bytes,
                    original_format=orig_fmt,
                )
                # Strict 4-way closed-loop vector fidelity guard: never let vtracer warp letters,
                # erase clouds/gradients, or bloat SVG >30KB!
                est_psnr = float(container.header.extra.get("estimated_psnr", 99.0))
                worst_tile = float(container.header.extra.get("worst_tile_psnr", est_psnr))
                nonflat_mae = float(container.header.extra.get("nonflat_mae", 0.0))
                vec_bytes = len(container.to_bytes())
                if (
                    est_psnr < 31.0
                    or worst_tile < 26.0
                    or nonflat_mae > 32.0
                    or vec_bytes > 25_000
                    or (orig_bytes > 4096 and vec_bytes > orig_bytes * 0.85)
                ):
                    container, _ = encode_ui_image(
                        img,
                        quality=quality,
                        original_size_bytes=orig_bytes,
                        original_format=orig_fmt,
                    )
                    router_reason = (
                        f"Vector fidelity guard triggered (PSNR={est_psnr:.1f}dB, worstTile={worst_tile:.1f}dB, "
                        f"edgeMAE={nonflat_mae:.1f}, {vec_bytes//1024}KB) -> Crisp UI/Document Codec"
                    )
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
                hf_ill = detect_high_freq_illusion_or_starfield(img)
                raw_ill = encode_lossless_discrete_bytes(img) if hf_ill.get("is_illusion") else None
                if raw_ill is not None and len(raw_ill) <= max(45_000, int(orig_bytes * 1.15)):
                    router_reason = "Optical illusion / Nyquist moire pattern detected -> Bit-Exact Lossless Guard"
                    header = OmniHeader(
                        route=OmniRoute.IMAGE_DOCUMENT_UI,
                        quality=100,
                        width=img.width,
                        height=img.height,
                        original_size_bytes=orig_bytes,
                        original_format=orig_fmt,
                        model_id="omni-discrete-lossless-v1",
                        extra={
                            "engine": "discrete-lossless",
                            "actual_engine": "OmniCodec Bit-Exact Optical-Illusion Guard",
                            "lossless_discrete": True,
                            "edge_guard": "optical_illusion_lossless",
                            "has_alpha": bool(alpha_blob),
                            "router_reason": router_reason,
                            "router_confidence": 0.99,
                        },
                    )
                    container = OmniContainer(header=header)
                    container.add_chunk(ChunkType.BASE_SCAFFOLD, raw_ill, compress=False)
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
                        edge_flags=edge_meta,
                    )

            if alpha_blob:
                container.add_chunk(ChunkType.ALPHA_MASK, alpha_blob, compress=False)
                container.header.extra["has_alpha"] = True
            if qr_boxes:
                qr_blob, qr_meta = pack_lossless_qr_patches(img, qr_boxes)
                if qr_blob:
                    container.add_chunk(ChunkType.LOSSLESS_PATCHES, qr_blob, compress=False)
                    container.header.extra["qr_boxes"] = qr_meta

            container.header.extra["router_reason"] = router_reason
            container.header.extra["router_confidence"] = decision.confidence
            container.header.extra["router_features"] = decision.features

    elif media_type == "audio":
        from omnicodec.codecs.audio import _emit_audio_progress

        _emit_audio_progress(5.0, "Decoding audio stream to 44.1 kHz…")
        wav, sr = load_audio_file(in_p, target_sr=44100, preserve_stereo=True)
        _emit_audio_progress(10.0, "Analyzing stereo & silence spans…")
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

    def _save_img(im: Image.Image, dst: Path) -> None:
        if dst.suffix.lower() == ".svg":
            raise ValueError(
                "Cannot export .svg from a neural/raster .omni container (only IMAGE_VECTOR files contain SVG paths; use .png or .jpg instead)."
            )
        if dst.suffix.lower() in {".jpg", ".jpeg"} and im.mode != "RGB":
            if im.mode in {"RGBA", "LA"}:
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                im = bg
            else:
                im = im.convert("RGB")
        im.save(dst)

    if route == OmniRoute.IMAGE_VECTOR:
        img, svg_text = decode_vector_image(container, scale=scale)
        img = apply_lossless_patches(img, container.get_chunk(ChunkType.LOSSLESS_PATCHES))
        img = restore_alpha_channel(img, container.get_chunk(ChunkType.ALPHA_MASK))
        if out_p.suffix.lower() == ".svg":
            out_p.write_text(svg_text, encoding="utf-8")
        else:
            _save_img(img, out_p)
        extra["scalable"] = True

    elif route == OmniRoute.IMAGE_DOCUMENT_UI:
        if container.header.extra.get("lossless_discrete"):
            raw_d = container.get_chunk(ChunkType.BASE_SCAFFOLD)
            if raw_d is None:
                raise ValueError("Missing lossless discrete chunk")
            img = Image.open(io.BytesIO(raw_d)).convert("RGB")
        else:
            img = decode_ui_image(container)
            img = apply_lossless_patches(img, container.get_chunk(ChunkType.LOSSLESS_PATCHES))
        img = restore_alpha_channel(img, container.get_chunk(ChunkType.ALPHA_MASK))
        _save_img(img, out_p)

    elif route == OmniRoute.IMAGE_ILLUSTRATION:
        img = decode_illustration_image(container)
        img = apply_lossless_patches(img, container.get_chunk(ChunkType.LOSSLESS_PATCHES))
        img = restore_alpha_channel(img, container.get_chunk(ChunkType.ALPHA_MASK))
        _save_img(img, out_p)

    elif route == OmniRoute.IMAGE_PHOTO:
        img, _layer1 = decode_photo_image(container, engine_override=photo_engine_override)
        img = apply_lossless_patches(img, container.get_chunk(ChunkType.LOSSLESS_PATCHES))
        img = restore_alpha_channel(img, container.get_chunk(ChunkType.ALPHA_MASK))
        _save_img(img, out_p)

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
