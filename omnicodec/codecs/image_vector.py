"""Route I-A: Vector graphics codec (logos, icons, diagrams, flat illustrations).

Converts clean flat raster graphics into minified SVG paths packed with Zstd
inside the .omni container, achieving 50x-200x size reductions with infinite
resolution scalability on decode.
"""

from __future__ import annotations

import io
import re
from typing import Any

import numpy as np
import resvg_py
import vtracer
from PIL import Image

from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute


def _minify_svg(svg: str, decimals: int = 1) -> str:
    """Aggressively compact SVG text before Zstd entropy coding."""
    # Remove XML declaration and comments
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg)
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.DOTALL)
    # Round long floats to compact precision
    fmt = f"{{:.{decimals}f}}"

    def _round_num(m: re.Match[str]) -> str:
        val = float(m.group(0))
        if abs(val - round(val)) < 10 ** (-decimals):
            return str(int(round(val)))
        s = fmt.format(val).rstrip("0").rstrip(".")
        return s or "0"

    svg = re.sub(r"-?\d+\.\d{2,}", _round_num, svg)
    # Shorten 6-digit hex colors like #ffffff -> #fff when possible
    svg = re.sub(
        r"#([0-9a-fA-F])\1([0-9a-fA-F])\2([0-9a-fA-F])\3\b",
        r"#\1\2\3",
        svg,
    )
    # Collapse redundant whitespace
    svg = re.sub(r"\s+", " ", svg).strip()
    svg = re.sub(r">\s+<", "><", svg)
    return svg


def _render_svg_to_image(svg_text: str, width: int, height: int) -> Image.Image:
    png_bytes = resvg_py.svg_to_bytes(
        svg_string=svg_text,
        width=width,
        height=height,
    )
    im = Image.open(io.BytesIO(png_bytes))
    if im.mode in {"RGBA", "LA"}:
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return im.convert("RGB")


def encode_vector_image(
    image: Image.Image,
    quality: int = 50,
    original_size_bytes: int = 0,
    original_format: str = "",
) -> tuple[OmniContainer, Image.Image]:
    """Vectorize a flat graphic/logo/diagram into an .omni container.

    Returns both the container and the rendered preview image so the caller can
    verify fidelity (and fall back to UI/Photo route if vectorization is not
    beneficial for this particular image).
    """
    rgb = image.convert("RGBA")
    width, height = rgb.size

    # Map quality 1..100 -> vectorization detail settings
    q = max(1, min(100, int(quality)))
    if q >= 80:
        filter_speckle = 2
        color_precision = 7
        layer_diff = 12
        corner_threshold = 45
        path_precision = 2
        decimals = 2
    elif q >= 45:
        filter_speckle = 4
        color_precision = 6
        layer_diff = 16
        corner_threshold = 60
        path_precision = 2
        decimals = 1
    else:
        filter_speckle = 8
        color_precision = 5
        layer_diff = 24
        corner_threshold = 70
        path_precision = 1
        decimals = 1

    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    if hasattr(vtracer, "convert_bytes") and hasattr(vtracer, "Config"):
        cfg = vtracer.Config(
            mode="spline",
            hierarchical="stacked",
            filter_speckle=filter_speckle,
            color_precision=color_precision,
            layer_difference=layer_diff,
            corner_threshold=corner_threshold,
            length_threshold=4.0,
            max_iterations=10,
            splice_threshold=45,
            path_precision=path_precision,
        )
        svg_raw = vtracer.convert_bytes(png_bytes, cfg)
    else:
        svg_raw = vtracer.convert_raw_image_to_svg(
            png_bytes,
            img_format="png",
            colormode="color",
            hierarchical="stacked",
            mode="spline",
            filter_speckle=filter_speckle,
            color_precision=color_precision,
            layer_difference=layer_diff,
            corner_threshold=corner_threshold,
            length_threshold=4.0,
            max_iterations=10,
            splice_threshold=45,
            path_precision=path_precision,
        )

    svg_min = _minify_svg(svg_raw, decimals=decimals)
    # Ensure explicit viewBox for crisp arbitrary-scale decoding
    if "viewBox=" not in svg_min:
        svg_min = svg_min.replace(
            "<svg ",
            f'<svg viewBox="0 0 {width} {height}" ',
            1,
        )

    preview = _render_svg_to_image(svg_min, width, height)

    # Compute strict whole-image PSNR + worst 128x128 tile PSNR + active-edge MAE!
    # Whole-image PSNR alone is blind to mangled letters or erased clouds on a flat backdrop.
    orig_arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    prev_arr = np.asarray(preview, dtype=np.float32)
    sq_diff = (orig_arr - prev_arr) ** 2
    mse = float(np.mean(sq_diff))
    psnr = 99.0 if mse < 1e-6 else float(10.0 * np.log10((255.0**2) / mse))

    worst_tile_psnr = psnr
    th_sz = 128
    for ty in range(0, height, th_sz):
        for tx in range(0, width, th_sz):
            tmse = float(np.mean(sq_diff[ty : min(height, ty + th_sz), tx : min(width, tx + th_sz)]))
            tpsnr = 99.0 if tmse < 1e-6 else float(10.0 * np.log10((255.0**2) / tmse))
            if tpsnr < worst_tile_psnr:
                worst_tile_psnr = tpsnr

    gx = np.abs(np.diff(orig_arr, axis=1, prepend=orig_arr[:, :1, :])).max(axis=2)
    gy = np.abs(np.diff(orig_arr, axis=0, prepend=orig_arr[:1, :, :])).max(axis=2)
    edge_mask = (gx + gy) > 12.0
    nonflat_mae = float(np.mean(np.abs(orig_arr[edge_mask] - prev_arr[edge_mask]))) if np.any(edge_mask) else 0.0

    header = OmniHeader(
        route=OmniRoute.IMAGE_VECTOR,
        quality=q,
        width=width,
        height=height,
        original_size_bytes=original_size_bytes,
        original_format=original_format,
        model_id="vtracer-spline-zstd-v1",
        extra={
            "svg_chars": len(svg_min),
            "estimated_psnr": round(psnr, 2),
            "worst_tile_psnr": round(worst_tile_psnr, 2),
            "nonflat_mae": round(nonflat_mae, 2),
            "scalable": True,
        },
    )
    container = OmniContainer(header=header)
    container.add_chunk(ChunkType.VECTOR_SVG, svg_min.encode("utf-8"), compress=True)
    return container, preview


def decode_vector_image(
    container: OmniContainer,
    scale: float = 1.0,
) -> tuple[Image.Image, str]:
    """Decode a Route I-A vector .omni container at any scale factor.

    Returns (PIL RGB Image, raw SVG string).
    """
    svg_bytes = container.get_chunk(ChunkType.VECTOR_SVG)
    if svg_bytes is None:
        raise ValueError("Missing VECTOR_SVG chunk in .omni container")
    svg_text = svg_bytes.decode("utf-8")
    target_w = max(1, int(round(container.header.width * scale)))
    target_h = max(1, int(round(container.header.height * scale)))
    img = _render_svg_to_image(svg_text, target_w, target_h)
    return img, svg_text


def vector_metadata(container: OmniContainer) -> dict[str, Any]:
    return dict(container.header.extra)
