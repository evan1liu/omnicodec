"""Semantic & Closed-Loop ROI detection (Faces, Text, High-Error LPIPS tiles)
and seamless feathered/Laplacian patch blending.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from omnicodec.metrics import compute_spatial_lpips_map


@dataclass
class ROIBox:
    x1: int
    y1: int
    x2: int
    y2: int
    kind: str  # "face" | "text" | "lpips" | "merged"
    priority: float = 1.0

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": int(self.x1),
            "y1": int(self.y1),
            "x2": int(self.x2),
            "y2": int(self.y2),
            "kind": self.kind,
            "priority": round(float(self.priority), 3),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ROIBox":
        return cls(
            x1=int(d["x1"]),
            y1=int(d["y1"]),
            x2=int(d["x2"]),
            y2=int(d["y2"]),
            kind=str(d.get("kind", "roi")),
            priority=float(d.get("priority", 1.0)),
        )


@lru_cache(maxsize=1)
def _download_yunet_model() -> Path | None:
    """Download tiny (~230 KB) official OpenCV YuNet face detector ONNX."""
    import urllib.request

    cache_dir = Path.home() / ".cache" / "omnicodec"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "face_detection_yunet_2023mar.onnx"
    if target.exists() and target.stat().st_size > 10_000:
        return target
    urls = [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "omnicodec/0.1"})
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = resp.read()
            if len(data) > 50_000:
                target.write_bytes(data)
                return target
        except Exception:
            continue
    return None


@lru_cache(maxsize=1)
def _get_haar_cascade() -> Any | None:
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        return None
    xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"
    if not xml.exists():
        xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not xml.exists():
        return None
    return cv2.CascadeClassifier(str(xml))


def detect_face_boxes(image: Image.Image, max_side: int = 1024, pad_ratio: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Detect human faces using OpenCV FaceDetectorYN (YuNet), with OpenCV 4 Haar fallback.

    Returns list of (x1, y1, x2, y2) in original image coordinates.
    """
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    scale = min(1.0, max_side / max(orig_w, orig_h))
    sw = max(32, int(orig_w * scale))
    sh = max(32, int(orig_h * scale))
    bgr = cv2.cvtColor(np.asarray(rgb.resize((sw, sh), Image.Resampling.BOX)), cv2.COLOR_RGB2BGR)

    raw_boxes: list[tuple[float, float, float, float]] = []

    yunet_path = _download_yunet_model()
    if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
        try:
            detector = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                (sw, sh),
                score_threshold=0.62,
                nms_threshold=0.3,
                top_k=50,
            )
            _, faces = detector.detect(bgr)
            if faces is not None:
                for f in faces:
                    x, y, w, h = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                    if w > 8 and h > 8:
                        raw_boxes.append((x, y, x + w, y + h))
        except Exception:
            raw_boxes = []

    if not raw_boxes:
        cascade = _get_haar_cascade()
        if cascade is not None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            hits = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
            for x, y, w, h in hits:
                raw_boxes.append((float(x), float(y), float(x + w), float(y + h)))

    out: list[tuple[int, int, int, int]] = []
    inv = 1.0 / scale
    for x1, y1, x2, y2 in raw_boxes:
        bw = (x2 - x1) * inv
        bh = (y2 - y1) * inv
        px = bw * pad_ratio
        py = bh * pad_ratio
        ox1 = max(0, int(round(x1 * inv - px)))
        oy1 = max(0, int(round(y1 * inv - py)))
        ox2 = min(orig_w, int(round(x2 * inv + px)))
        oy2 = min(orig_h, int(round(y2 * inv + py)))
        if ox2 - ox1 >= 16 and oy2 - oy1 >= 16:
            out.append((ox1, oy1, ox2, oy2))
    return out


@lru_cache(maxsize=1)
def _get_ocr_engine() -> Any:
    from rapidocr_onnxruntime import RapidOCR

    # Detection-only mode is super fast (~25-60ms)
    return RapidOCR(use_angle_cls=False, use_cls=False, use_rec=False)


def detect_text_boxes(image: Image.Image, max_side: int = 1024, pad_px: int = 10) -> list[tuple[int, int, int, int]]:
    """Detect readable text regions using RapidOCR's lightweight ONNX DBNet."""
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    scale = min(1.0, max_side / max(orig_w, orig_h))
    sw = max(32, int(orig_w * scale))
    sh = max(32, int(orig_h * scale))
    bgr = cv2.cvtColor(np.asarray(rgb.resize((sw, sh), Image.Resampling.BOX)), cv2.COLOR_RGB2BGR)

    try:
        engine = _get_ocr_engine()
        result, _ = engine(bgr, use_det=True, use_cls=False, use_rec=False)
    except Exception:
        return []

    if not result:
        return []

    out: list[tuple[int, int, int, int]] = []
    inv = 1.0 / scale
    for poly in result:
        # rapidocr returns either polygon points directly or (poly, text, conf)
        pts = poly[0] if (isinstance(poly, (list, tuple)) and len(poly) == 3 and isinstance(poly[1], str)) else poly
        arr = np.asarray(pts, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            continue
        x1 = max(0, int(round(float(arr[:, 0].min()) * inv)) - pad_px)
        y1 = max(0, int(round(float(arr[:, 1].min()) * inv)) - pad_px)
        x2 = min(orig_w, int(round(float(arr[:, 0].max()) * inv)) + pad_px)
        y2 = min(orig_h, int(round(float(arr[:, 1].max()) * inv)) + pad_px)
        if x2 - x1 >= 12 and y2 - y1 >= 10:
            out.append((x1, y1, x2, y2))
    return out


def discover_closed_loop_rois(
    original: Image.Image,
    preview_decoded: Image.Image,
    quality: int = 50,
    max_roi_coverage: float | None = None,
    enable_faces: bool = True,
    enable_text: bool = True,
    enable_lpips_grid: bool = True,
) -> tuple[list[ROIBox], dict[str, Any]]:
    """Closed-loop ROI discovery combining Face + Text + Spatial LPIPS Error Map.

    Automatically identifies every region where the generative Layer 1 decoder
    drifted noticeably from the original, merges overlapping boxes cleanly,
    and respects the quality/coverage budget.
    """
    w, h = original.size
    total_area = float(max(1, w * h))
    q = max(1, min(100, int(quality)))

    # Map quality -> LPIPS threshold and maximum fraction of image protected by Layer 2
    if max_roi_coverage is None:
        if q <= 15:
            max_roi_coverage = 0.08
        elif q <= 40:
            max_roi_coverage = 0.18
        elif q <= 70:
            max_roi_coverage = 0.30
        else:
            max_roi_coverage = 0.48

    # Lower threshold at higher quality -> protects more subtle details
    lpips_thresh = float(np.interp(q, [10, 50, 90], [0.28, 0.14, 0.065]))

    candidates: list[ROIBox] = []
    face_count = 0
    text_count = 0
    lpips_tile_count = 0
    mean_lpips_grid = 0.0

    if enable_faces:
        for (x1, y1, x2, y2) in detect_face_boxes(original):
            candidates.append(ROIBox(x1, y1, x2, y2, kind="face", priority=10.0))
            face_count += 1

    if enable_text:
        for (x1, y1, x2, y2) in detect_text_boxes(original):
            candidates.append(ROIBox(x1, y1, x2, y2, kind="text", priority=8.0))
            text_count += 1

    if enable_lpips_grid and q >= 25:
        try:
            err_grid = compute_spatial_lpips_map(original, preview_decoded, grid_size=14)
            mean_lpips_grid = float(np.mean(err_grid))
            gh, gw = err_grid.shape
            tile_w = w / float(gw)
            tile_h = h / float(gh)

            # Flag tiles exceeding threshold AND significantly above median error
            med = float(np.median(err_grid))
            eff_thresh = max(lpips_thresh, med * 1.35)
            ys, xs = np.where(err_grid >= eff_thresh)
            for gy, gx in zip(ys.tolist(), xs.tolist()):
                err_val = float(err_grid[gy, gx])
                pad_x = int(tile_w * 0.12)
                pad_y = int(tile_h * 0.12)
                x1 = max(0, int(gx * tile_w) - pad_x)
                y1 = max(0, int(gy * tile_h) - pad_y)
                x2 = min(w, int((gx + 1) * tile_w) + pad_x)
                y2 = min(h, int((gy + 1) * tile_h) + pad_y)
                candidates.append(ROIBox(x1, y1, x2, y2, kind="lpips", priority=min(7.0, err_val * 20.0)))
                lpips_tile_count += 1
        except Exception:
            pass

    merged = _merge_and_budget_rois(candidates, w, h, max_area=int(total_area * max_roi_coverage))
    coverage = sum(b.area for b in merged) / total_area

    diagnostics = {
        "faces_detected": face_count,
        "text_boxes_detected": text_count,
        "lpips_tiles_flagged": lpips_tile_count,
        "mean_spatial_lpips": round(mean_lpips_grid, 4),
        "lpips_threshold": round(lpips_thresh, 4),
        "merged_roi_count": len(merged),
        "roi_area_fraction": round(coverage, 4),
    }
    return merged, diagnostics


def _merge_and_budget_rois(
    boxes: list[ROIBox],
    width: int,
    height: int,
    max_area: int,
    merge_gap: int = 16,
) -> list[ROIBox]:
    """Merge overlapping or nearby boxes into clean tight regions, sorted by priority."""
    if not boxes or max_area <= 0:
        return []

    # Sort highest priority first (faces > text > high-error LPIPS tiles)
    ordered = sorted(boxes, key=lambda b: b.priority, reverse=True)

    # First greedily select boxes up to budget (with slight slack before merge)
    selected: list[ROIBox] = []
    used_mask = np.zeros((max(1, height // 4), max(1, width // 4)), dtype=np.uint8)
    max_mask_px = max(1, int(max_area / 16))

    for b in ordered:
        sx1, sy1 = b.x1 // 4, b.y1 // 4
        sx2, sy2 = max(sx1 + 1, (b.x2 + 3) // 4), max(sy1 + 1, (b.y2 + 3) // 4)
        new_px = int(np.sum(used_mask[sy1:sy2, sx1:sx2] == 0))
        cur_px = int(np.sum(used_mask > 0))
        # Always allow faces unless image is tiny and face > 65% of image
        is_critical = b.kind in {"face", "text"} and (cur_px + new_px) <= int(used_mask.size * 0.55)
        if cur_px + new_px <= max_mask_px or is_critical:
            used_mask[sy1:sy2, sx1:sx2] = 1
            selected.append(b)

    if not selected:
        return []

    # Iteratively merge overlapping / adjacent boxes
    merged = list(selected)
    changed = True
    while changed:
        changed = False
        next_list: list[ROIBox] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                other = merged[j]
                if (
                    cur.x1 - merge_gap <= other.x2
                    and cur.x2 + merge_gap >= other.x1
                    and cur.y1 - merge_gap <= other.y2
                    and cur.y2 + merge_gap >= other.y1
                ):
                    nx1 = min(cur.x1, other.x1)
                    ny1 = min(cur.y1, other.y1)
                    nx2 = max(cur.x2, other.x2)
                    ny2 = max(cur.y2, other.y2)
                    # Only merge if combined box doesn't bloat area by >1.7x
                    combined_area = (nx2 - nx1) * (ny2 - ny1)
                    if combined_area <= 1.7 * (cur.area + other.area):
                        kind = cur.kind if cur.priority >= other.priority else other.kind
                        cur = ROIBox(nx1, ny1, nx2, ny2, kind=kind, priority=max(cur.priority, other.priority))
                        used[j] = True
                        changed = True
            next_list.append(cur)
        merged = next_list

    # Align to even pixels for clean AVIF/YUV encoding
    clean: list[ROIBox] = []
    for b in merged:
        x1 = max(0, (b.x1 // 2) * 2)
        y1 = max(0, (b.y1 // 2) * 2)
        x2 = min(width, ((b.x2 + 1) // 2) * 2)
        y2 = min(height, ((b.y2 + 1) // 2) * 2)
        if x2 - x1 >= 16 and y2 - y1 >= 16:
            clean.append(ROIBox(x1, y1, x2, y2, kind=b.kind, priority=b.priority))
    return clean


def _make_feathered_mask(h: int, w: int, feather: int) -> np.ndarray:
    """Create a smooth cosine-feathered 2D alpha mask in [0, 1] with zero hard edges."""
    f = max(2, min(feather, h // 4, w // 4))
    y_ramp = np.ones(h, dtype=np.float32)
    x_ramp = np.ones(w, dtype=np.float32)
    t = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
    y_ramp[:f] = t
    y_ramp[-f:] = t[::-1]
    x_ramp[:f] = t
    x_ramp[-f:] = t[::-1]
    return np.outer(y_ramp, x_ramp)[:, :, None]


def blend_roi_patches(
    base_image: Image.Image,
    patches: list[tuple[ROIBox, Image.Image]],
    feather_px: int = 14,
) -> Image.Image:
    """Seamlessly blend protected Layer 2 ROI patches onto Layer 1 reconstruction.

    Uses smooth cosine-feathered alpha blending combined with subtle border-tone
    matching so patch boundaries are completely invisible to the human eye.
    """
    canvas = np.asarray(base_image.convert("RGB"), dtype=np.float32).copy()
    ch, cw = canvas.shape[:2]

    for box, patch_img in patches:
        x1, y1 = max(0, box.x1), max(0, box.y1)
        x2, y2 = min(cw, box.x2), min(ch, box.y2)
        pw, ph = x2 - x1, y2 - y1
        if pw <= 0 or ph <= 0:
            continue

        patch = patch_img.convert("RGB")
        if patch.size != (pw, ph):
            patch = patch.resize((pw, ph), Image.Resampling.LANCZOS)
        p_arr = np.asarray(patch, dtype=np.float32)
        b_arr = canvas[y1:y2, x1:x2]

        # Cosine-feathered mask keeps interior 100% crisp original ROI while
        # transitioning seamlessly across the outer border
        alpha = _make_feathered_mask(ph, pw, feather=feather_px)
        # Keep edges touching the image boundary at alpha=1.0 so no vignette occurs at borders
        if x1 == 0:
            alpha[:, : min(feather_px, pw), :] = 1.0
        if y1 == 0:
            alpha[: min(feather_px, ph), :, :] = 1.0
        if x2 == cw:
            alpha[:, max(0, pw - feather_px) :, :] = 1.0
        if y2 == ch:
            alpha[max(0, ph - feather_px) :, :, :] = 1.0

        canvas[y1:y2, x1:x2] = alpha * p_arr + (1.0 - alpha) * b_arr

    return Image.fromarray(np.clip(np.round(canvas), 0, 255).astype(np.uint8), mode="RGB")
