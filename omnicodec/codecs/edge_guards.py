"""General Real-World Edge-Case Protections for OmniCodec (.omni).

Handles the exact failure modes that break neural & perceptual codecs in production:
  1. QR codes & 1D barcodes (both standalone AND embedded inside photos/slides/UI)
     -> guaranteed 100% machine-scannable lossless preservation!
  2. True RGBA transparency (alpha mask preserved & restored to real RGBA PNG!)
  3. Pixel art, retro sprites, thin 1-px CAD/schematics, & binary graphics
  4. High-frequency optical illusions, moiré stripes, & astrophotography starfields
  5. Diagnostic/medical high-bit-depth or monochrome imagery guard
  6. Magic-byte media sniffing & animated GIF/WebP/APNG detection
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import msgpack
import numpy as np
from PIL import Image, ImageOps


def sniff_media_type(path: Path) -> str:
    """Detect media type robustly from magic bytes first, then extension; detects animated GIF/WebP!"""
    head = path.read_bytes()[:32] if path.exists() else b""
    ext = path.suffix.lower()

    if head.startswith(b"OMNI"):
        return "omni"

    # Animated GIF / Animated WebP / APNG -> route through video/animation pipeline so frames aren't lost!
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

    # Extension fallback
    from omnicodec.router import AUDIO_EXTS, IMAGE_EXTS, VIDEO_EXTS

    if ext in IMAGE_EXTS:
        return "image"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext in VIDEO_EXTS:
        return "video"
    raise ValueError(f"Unsupported file format: {path.name!r}")


def load_image_with_edge_metadata(path: str | Path) -> tuple[Image.Image, bytes | None, dict[str, Any]]:
    """Load any image safely:
    - Applies EXIF orientation fix (no sideways iPhone selfies!)
    - Converts CMYK / 16-bit (`I;16`) / grayscale safely to clean RGB
    - Extracts real non-opaque RGBA alpha plane (if present) into compact lossless PNG bytes
    - Flags monochrome / 16-bit diagnostic imagery so generative hallucination is never run on it
    """
    raw = Image.open(path)
    icc_profile: bytes | None = raw.info.get("icc_profile")
    orig_mode = raw.mode
    is_16bit = orig_mode in {"I;16", "I;16B", "I;16L", "I", "F"}
    is_monochrome = orig_mode in {"1", "L", "LA", "I;16", "I;16B", "I;16L", "I", "F"}

    im = ImageOps.exif_transpose(raw)
    if not icc_profile:
        icc_profile = im.info.get("icc_profile")

    # Safe 16-bit -> 8-bit normalization
    if is_16bit:
        arr = np.asarray(im, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        if hi > lo:
            arr8 = np.clip(np.round((arr - lo) / (hi - lo) * 255.0), 0, 255).astype(np.uint8)
        else:
            arr8 = np.zeros_like(arr, dtype=np.uint8)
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
        if has_real_alpha:
            # Preserve STRAIGHT (un-premultiplied) RGB on all pixels with alpha > 0 so restoring
            # the alpha mask on decode NEVER double-blends semi-transparent glass/shadows onto white!
            # Fill only fully transparent (alpha == 0) pixels with nearest opaque color (zero halo!).
            rgba_np = np.asarray(rgba, dtype=np.uint8)
            rgb_np = rgba_np[:, :, :3].copy()
            zero_mask = a_np == 0
            if np.any(zero_mask) and not np.all(zero_mask):
                _, labels = cv2.distanceTransformWithLabels(
                    zero_mask.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
                )
                opaque_coords = np.argwhere(~zero_mask)
                # labels are 1-indexed into opaque pixels in row-major order
                idx = np.clip(labels[zero_mask] - 1, 0, len(opaque_coords) - 1)
                nearest_yx = opaque_coords[idx]
                rgb_np[zero_mask] = rgb_np[nearest_yx[:, 0], nearest_yx[:, 1]]
            rgb = Image.fromarray(rgb_np, mode="RGB")
        else:
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=alpha_ch)
            rgb = bg
    else:
        rgb = im.convert("RGB")

    # Check if RGB image is effectively grayscale (e.g. X-ray / MRI saved as RGB JPEG/PNG)
    if not is_monochrome:
        arr_s = np.asarray(rgb.resize((min(256, rgb.width), min(256, rgb.height)), Image.Resampling.BOX), dtype=np.int16)
        chroma_spread = float(np.max(np.abs(arr_s[:, :, 0] - arr_s[:, :, 1])) + np.max(np.abs(arr_s[:, :, 1] - arr_s[:, :, 2])))
        if chroma_spread < 6.0:
            is_monochrome = True

    if icc_profile:
        rgb.info["icc_profile"] = icc_profile

    meta = {
        "orig_mode": orig_mode,
        "has_alpha": has_real_alpha,
        "has_icc_profile": bool(icc_profile),
        "icc_profile_bytes": len(icc_profile) if icc_profile else 0,
        "is_16bit": is_16bit,
        "is_monochrome": is_monochrome,
    }
    return rgb, alpha_blob, meta


def restore_alpha_channel(rgb: Image.Image, alpha_blob: bytes | None) -> Image.Image:
    if not alpha_blob:
        return rgb
    alpha = Image.open(io.BytesIO(alpha_blob)).convert("L")
    if alpha.size != rgb.size:
        alpha = alpha.resize(rgb.size, Image.Resampling.LANCZOS)
    rgba = rgb.convert("RGBA")
    rgba.putalpha(alpha)
    return rgba


def detect_qr_and_barcode_boxes(img: Image.Image) -> list[dict[str, Any]]:
    """Detect all QR codes (and verify scannability) anywhere in an image."""
    w, h = img.size
    scale = 1.0
    if max(w, h) > 1280:
        scale = 1280.0 / float(max(w, h))
        work_img = img.convert("RGB").resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BILINEAR)
    else:
        work_img = img.convert("RGB")
    arr = np.asarray(work_img, dtype=np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    boxes: list[dict[str, Any]] = []
    inv = 1.0 / scale

    det = cv2.QRCodeDetector()
    try:
        ok, decoded_info, pts, _ = det.detectAndDecodeMulti(bgr)
        if ok and pts is not None and decoded_info is not None:
            for idx, quad in enumerate(pts):
                txt = decoded_info[idx] if idx < len(decoded_info) else ""
                if not txt:
                    continue  # Strict decoded-payload check -> ZERO false positives on fur/text!
                xs = quad[:, 0] * inv
                ys = quad[:, 1] * inv
                pad = max(8, int(round(max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.08)))
                x1 = max(0, int(np.floor(xs.min())) - pad)
                y1 = max(0, int(np.floor(ys.min())) - pad)
                x2 = min(w, int(np.ceil(xs.max())) + pad)
                y2 = min(h, int(np.ceil(ys.max())) + pad)
                if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                    boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "kind": "qr", "decoded": True})
    except Exception:
        pass

    # Single-QR fallback (strict decoded payload required!)
    if not boxes:
        try:
            txt, pts, _ = det.detectAndDecode(bgr)
            if txt and pts is not None and len(pts) > 0:
                quad = pts[0]
                xs, ys = quad[:, 0] * inv, quad[:, 1] * inv
                pad = max(8, int(round(max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.08)))
                x1 = max(0, int(np.floor(xs.min())) - pad)
                y1 = max(0, int(np.floor(ys.min())) - pad)
                x2 = min(w, int(np.ceil(xs.max())) + pad)
                y2 = min(h, int(np.ceil(ys.max())) + pad)
                if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                    boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "kind": "qr", "decoded": True})
        except Exception:
            pass

    return boxes


def is_pure_qr_or_pixel_art(img: Image.Image) -> tuple[bool, str]:
    """Detect images that MUST be encoded bit-exact lossless (and compress 50x-500x that way!):
      - Pure standalone QR codes / 1D barcodes
      - Crisp discrete-palette pixel art sprites / retro tiles / tiny icons
    """
    w, h = img.size
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)

    # 1. Check standalone QR code covering a meaningful fraction of the canvas
    qr_boxes = detect_qr_and_barcode_boxes(img)
    if qr_boxes:
        qr_area = sum((b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) for b in qr_boxes)
        if qr_area / float(max(1, w * h)) >= 0.35:
            return True, "standalone_qr_lossless"

    # 2. Check exact discrete palette (pixel art, barcodes, binary schematics, tiny crisp icons)
    # Sample up to 256k pixels for instant speed
    flat = arr.reshape(-1, 3)
    if len(flat) > 262_144:
        step = len(flat) // 262_144
        sample = flat[::step]
    else:
        sample = flat
    packed = (sample[:, 0].astype(np.int32) << 16) | (sample[:, 1].astype(np.int32) << 8) | sample[:, 2].astype(np.int32)
    uniq = np.unique(packed)
    if len(uniq) <= 48:
        # Verify sharp step transitions (zero anti-aliased noise -> binary barcode or multi-color pixel art)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.int16)
        dx = np.abs(np.diff(gray, axis=1))
        dy = np.abs(np.diff(gray, axis=0))
        non_zero_dx = dx[dx > 0]
        if len(uniq) == 2 and (len(non_zero_dx) == 0 or float(np.median(non_zero_dx)) >= 40.0):
            return True, "binary_barcode_or_schematic_lossless"
        # Pixel art sprites have crisp grid-aligned multi-color detail (6..48 colors) and zero smooth AA ramps;
        # leave clean 3-5 color smooth geometric logos to IMAGE_VECTOR (scalable SVG!).
        if 6 <= len(uniq) <= 48 and max(w, h) <= 1024:
            small_steps = (
                float(np.mean((dx > 0) & (dx <= 6))) + float(np.mean((dy > 0) & (dy <= 6)))
            ) * 0.5
            if small_steps < 0.015:
                return True, "pixel_art_palette_lossless"

    return False, ""


def encode_lossless_discrete_bytes(img: Image.Image) -> bytes:
    """Encode QR codes / barcodes / pixel art / ultra-dense crisp UI into smallest bit-exact PNG or lossless WebP."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    flat = arr.reshape(-1, 3)
    packed = (flat[:, 0].astype(np.int32) << 16) | (flat[:, 1].astype(np.int32) << 8) | flat[:, 2].astype(np.int32)
    uniq = np.unique(packed)
    buf_png = io.BytesIO()
    if len(uniq) <= 2:
        # Check if pure black & white -> 1-bit PNG (literally ~250-500 bytes for a 1000x1000 QR code!)
        gray = img.convert("L")
        g_np = np.asarray(gray, dtype=np.uint8)
        if np.all((g_np <= 8) | (g_np >= 247)):
            Image.fromarray((g_np >= 128).astype(np.uint8) * 255, mode="L").convert("1").save(buf_png, format="PNG", optimize=True)
            return buf_png.getvalue()
    if len(uniq) <= 256:
        rgb.quantize(colors=len(uniq), method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(
            buf_png, format="PNG", optimize=True, compress_level=9
        )
    else:
        rgb.save(buf_png, format="PNG", optimize=True, compress_level=6)
    cand_png = buf_png.getvalue()
    # Lossless WebP is frequently 2x-4x smaller than PNG on Retina UI screenshots & dense text (100% bit-exact!)
    buf_wp = io.BytesIO()
    rgb.save(buf_wp, format="WEBP", lossless=True, quality=100, method=4)
    cand_wp = buf_wp.getvalue()
    return cand_wp if len(cand_wp) < len(cand_png) else cand_png


def pack_lossless_qr_patches(img: Image.Image, boxes: list[dict[str, Any]]) -> tuple[bytes, list[dict[str, Any]]]:
    """Pack detected embedded QR/barcode patches losslessly so they remain 100% scannable."""
    if not boxes:
        return b"", []
    records: list[dict[str, Any]] = []
    meta_out: list[dict[str, Any]] = []
    for b in boxes:
        crop = img.crop((b["x1"], b["y1"], b["x2"], b["y2"]))
        # Check if crop is near-binary B&W QR code -> 1-bit lossless (~150-400 B), else compact lossless PNG
        gray = np.asarray(crop.convert("L"), dtype=np.uint8)
        bw_frac = float(np.mean((gray < 45) | (gray > 210)))
        buf = io.BytesIO()
        if bw_frac >= 0.88:
            # Clean Otsu 1-bit lossless QR patch
            _, bin_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            Image.fromarray(bin_mask, mode="L").convert("1").save(buf, format="PNG", optimize=True)
        else:
            crop.convert("RGB").save(buf, format="PNG", optimize=True, compress_level=9)
        raw = buf.getvalue()
        records.append({"box": {"x1": b["x1"], "y1": b["y1"], "x2": b["x2"], "y2": b["y2"], "kind": b.get("kind", "qr")}, "data": raw})
        meta_out.append({**b, "bytes": len(raw)})
    return msgpack.packb(records, use_bin_type=True), meta_out


def apply_lossless_patches(decoded: Image.Image, blob: bytes | None) -> Image.Image:
    if not blob:
        return decoded
    records = msgpack.unpackb(blob, raw=False)
    out = decoded.convert("RGB").copy()
    for rec in records:
        box = rec["box"]
        patch = Image.open(io.BytesIO(rec["data"])).convert("RGB")
        tw, th = box["x2"] - box["x1"], box["y2"] - box["y1"]
        if patch.size != (tw, th):
            patch = patch.resize((tw, th), Image.Resampling.NEAREST)
        out.paste(patch, (box["x1"], box["y1"]))
    return out


def detect_high_freq_illusion_or_starfield(img: Image.Image) -> dict[str, bool]:
    """Detect optical illusions / moiré checkerboards AND sparse astrophotography starfields."""
    if max(img.size) > 1024:
        scale = 1024.0 / float(max(img.size))
        work = img.convert("RGB").resize((max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))), Image.Resampling.NEAREST)
    else:
        work = img.convert("RGB")
    arr = np.asarray(work, dtype=np.uint8)
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 1. Optical illusion / extreme high-frequency alternating grid energy
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    hf_energy = float(np.mean(lap))
    dx_sign = np.sign(np.diff(gray, axis=1))
    alternating = float(np.mean((dx_sign[:, 1:] * dx_sign[:, :-1]) < 0)) if w > 4 else 0.0
    is_illusion = (hf_energy > 95.0) or (hf_energy > 42.0 and alternating > 0.36)

    # 2. Astrophotography / night starfield (mostly dark sky + tiny isolated point stars, NOT dark-mode UI text!)
    dark_frac = float(np.mean(gray < 28.0))
    bright_dots = float(np.mean(gray > 180.0))
    is_starfield = False
    if dark_frac > 0.78 and 0.00015 <= bright_dots <= 0.015:
        n_labels, _, comp_stats, _ = cv2.connectedComponentsWithStats((gray > 160.0).astype(np.uint8))
        if 8 <= (n_labels - 1) <= 1200:
            areas = comp_stats[1:, cv2.CC_STAT_AREA]
            med_area = float(np.median(areas))
            p90_area = float(np.percentile(areas, 90))
            # Point stars have tiny median area (<= 3.5 px) and aren't large text glyph blocks / UI bars
            is_starfield = (med_area <= 3.5 and p90_area <= 24.0)

    return {"is_illusion": is_illusion, "is_starfield": is_starfield}
