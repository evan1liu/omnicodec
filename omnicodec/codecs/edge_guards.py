"""True Container Format Metadata Helpers for OmniCodec (.omni).

Preserves strictly format-level container metadata that lives outside neural RGB pixels:
  1. Magic-byte media format sniffing (PNG/JPEG/WebP/AVIF/HEIC/WAV/FLAC/MP3/MP4/animated GIF)
  2. EXIF orientation normalization (so rotated phone photos decode upright)
  3. 16-bit / grayscale / CMYK safe loading to clean RGB
  4. Wide-gamut ICC color profiles (e.g. Apple Display P3 -> zero color shift!)
  5. Straight (un-premultiplied) RGBA transparency plane preservation & restoration

ZERO hand-coded content classifiers or edge-case patch heuristics (QR, pixel art, optical
illusions, starfields, CJK, etc.) — all image content is handled end-to-end by OmniImage-V3!
"""

from __future__ import annotations

import importlib
import io
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import msgpack
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass
try:
    importlib.import_module("pillow_avif")
except Exception:
    pass


def sniff_media_type(path: Path) -> str:
    """Detect media modality (image / audio / video / omni) strictly from magic bytes & container headers."""
    head = b""
    if path.exists():
        try:
            with path.open("rb") as f:
                head = f.read(32)
        except OSError:
            head = b""
    ext = path.suffix.lower()

    if head.startswith(b"OMNI"):
        return "omni"

    # Animated GIF / Animated WebP / APNG -> route through video modality so frames aren't lost
    if head.startswith((b"GIF87a", b"GIF89a")) or ext in {".gif", ".webp", ".png", ".apng"}:
        try:
            with Image.open(path) as im:
                if getattr(im, "is_animated", False) and getattr(im, "n_frames", 1) > 1:
                    return "video"
        except Exception:
            pass

    if head.startswith(b"\x89PNG\r\n\x1a\n") or head.startswith(b"\xff\xd8\xff") or head.startswith((b"BM", b"II*\x00", b"MM\x00*")):
        return "image"
    if head[:4] == b"RIFF" and len(head) >= 12:
        if head[8:12] == b"WEBP":
            return "image"
        if head[8:12] == b"WAVE":
            return "audio"
        if head[8:12] == b"AVI ":
            return "video"
    if head.startswith((b"fLaC", b"OggS", b"ID3")) or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return "audio"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in {b"avif", b"avis", b"heic", b"heix", b"mif1", b"msf1"}:
            return "image"
        if brand in {b"M4A ", b"M4B "}:
            return "audio"
        return "video"

    from omnicodec.router import AUDIO_EXTS, IMAGE_EXTS, VIDEO_EXTS

    if ext in IMAGE_EXTS:
        return "image"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext in VIDEO_EXTS:
        return "video"
    raise ValueError(f"Unsupported file format: {path.name!r}")


def open_image_any(path: str | Path) -> Image.Image:
    """Open any image format (JPEG/PNG/WebP/AVIF/HEIC/HEIF/TIFF/etc.) with ffmpeg fallback."""
    try:
        return Image.open(path)
    except Exception as orig_exc:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_p = Path(tmp.name)
        try:
            res = subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-frames:v", "1", str(tmp_p)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, check=False,
            )
            if res.returncode == 0 and tmp_p.exists() and tmp_p.stat().st_size > 0:
                with Image.open(tmp_p) as im_tmp:
                    return im_tmp.copy()
        finally:
            tmp_p.unlink(missing_ok=True)
        raise orig_exc


def load_image_with_edge_metadata(path: str | Path) -> tuple[Image.Image, bytes | None, dict[str, Any]]:
    """Load any image while preserving true container metadata (EXIF rotation, ICC profile, straight RGBA alpha)."""
    raw = open_image_any(path)
    icc_profile: bytes | None = raw.info.get("icc_profile")
    orig_mode = raw.mode
    is_16bit = orig_mode in {"I;16", "I;16B", "I;16L", "I", "F"}

    im = ImageOps.exif_transpose(raw)
    if not icc_profile:
        icc_profile = im.info.get("icc_profile")

    if is_16bit:
        arr = np.asarray(im, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        arr8 = np.clip(np.round((arr - lo) / (hi - lo) * 255.0), 0, 255).astype(np.uint8) if hi > lo else np.zeros_like(arr, dtype=np.uint8)
        im = Image.fromarray(arr8, mode="L")

    alpha_blob: bytes | None = None
    has_real_alpha = False
    if im.mode in {"RGBA", "LA"} or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        alpha_ch = rgba.split()[3]
        a_np = np.asarray(alpha_ch, dtype=np.uint8)
        if int(a_np.min()) < 250:
            has_real_alpha = True
            buf_png = io.BytesIO()
            if np.all((a_np <= 4) | (a_np >= 251)):
                Image.fromarray((a_np >= 128).astype(np.uint8) * 255, mode="L").convert("1").save(buf_png, format="PNG", optimize=True)
            else:
                alpha_ch.save(buf_png, format="PNG", optimize=True, compress_level=9)
            cand_png = buf_png.getvalue()
            buf_wp = io.BytesIO()
            alpha_ch.convert("RGB").save(buf_wp, format="WEBP", lossless=True, quality=100, method=4)
            cand_wp = buf_wp.getvalue()
            alpha_blob = cand_wp if len(cand_wp) < len(cand_png) else cand_png

            # Straight (un-premultiplied) RGB with nearest-opaque bleed into fully transparent pixels (zero edge halo)
            rgba_np = np.asarray(rgba, dtype=np.uint8)
            rgb_np = rgba_np[:, :, :3].copy()
            zero_mask = a_np == 0
            if np.any(zero_mask) and not np.all(zero_mask):
                _, labels = cv2.distanceTransformWithLabels(
                    zero_mask.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
                )
                opaque_coords = np.argwhere(~zero_mask)
                idx = np.clip(labels[zero_mask] - 1, 0, len(opaque_coords) - 1)
                nearest_yx = opaque_coords[idx]
                rgb_np[zero_mask] = rgb_np[nearest_yx[:, 0], nearest_yx[:, 1]]
            rgb = Image.fromarray(rgb_np, mode="RGB")
        else:
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=alpha_ch)
            rgb = bg
    elif im.mode == "CMYK":
        # Convert CMYK accurately via ICC profile into sRGB (never attach a CMYK ICC profile to RGB pixels!)
        try:
            from PIL import ImageCms
            srgb_prof = ImageCms.createProfile("sRGB")
            if icc_profile:
                src_prof = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
                rgb = ImageCms.profileToProfile(im, src_prof, srgb_prof, outputMode="RGB")
            else:
                rgb = im.convert("RGB")
            icc_profile = ImageCms.ImageCmsProfile(srgb_prof).tobytes()
        except Exception:
            rgb = im.convert("RGB")
            icc_profile = None
    else:
        rgb = im.convert("RGB")

    from omnicodec.codecs.hdr_metadata import extract_image_hdr_gainmap
    gm_blob = extract_image_hdr_gainmap(path)
    if icc_profile:
        rgb.info["icc_profile"] = icc_profile
    if gm_blob:
        rgb.info["hdr_gainmap"] = gm_blob

    meta = {
        "orig_mode": orig_mode,
        "has_alpha": has_real_alpha,
        "has_icc_profile": bool(icc_profile),
        "icc_profile_bytes": len(icc_profile) if icc_profile else 0,
        "has_hdr_gainmap": bool(gm_blob),
        "is_16bit": is_16bit,
    }
    return rgb, alpha_blob, meta


def restore_alpha_channel(rgb: Image.Image, alpha_blob: bytes | None) -> Image.Image:
    if not alpha_blob:
        return rgb
    icc = rgb.info.get("icc_profile")
    alpha = Image.open(io.BytesIO(alpha_blob)).convert("L")
    if alpha.size != rgb.size:
        alpha = alpha.resize(rgb.size, Image.Resampling.LANCZOS)
    rgba = rgb.convert("RGBA")
    rgba.putalpha(alpha)
    if icc:
        rgba.info["icc_profile"] = icc
    return rgba


def apply_lossless_patches(decoded: Image.Image, blob: bytes | None) -> Image.Image:
    """Backward-compat decoder only for legacy .omni containers containing LOSSLESS_PATCHES."""
    if not blob:
        return decoded
    icc = decoded.info.get("icc_profile")
    records = msgpack.unpackb(blob, raw=False)
    out = decoded.convert("RGB").copy()
    for rec in records:
        box = rec["box"]
        patch = Image.open(io.BytesIO(rec["data"])).convert("RGB")
        tw, th = box["x2"] - box["x1"], box["y2"] - box["y1"]
        if patch.size != (tw, th):
            patch = patch.resize((tw, th), Image.Resampling.NEAREST)
        out.paste(patch, (box["x1"], box["y1"]))
    if icc:
        out.info["icc_profile"] = icc
    return out
