"""Route I-C: Foveated Semantic Neural Photo Codec.

Supports two operating modes inside the same unified .omni container:
  1. Pure End-to-End Neural Codec (`neural-n1` / `neural-n1-diff`):
     ZERO classical codecs (no JPEG/AVIF). Uses our custom-trained OmniCodec-N1
     (4-channel [RGB + Saliency] encoder -> hyperprior -> bit-exact Rust rANS
     bitstream -> Distilled Student Decoder OR 1-Step LoRA Diffusion Decoder).
  2. Pretrained Hybrid Foveated Mode (`swin2sr` / `sd-turbo` / `hybrid`):
     Works out of the box before training custom N1 weights via downsampled AVIF
     scaffold + neural restoration + closed-loop Face/Text/LPIPS ROI protection.
"""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import msgpack
import numpy as np
import pillow_avif  # noqa: F401
import torch
from PIL import Image

from omnicodec.codecs.restorer import get_last_restorer_used, restore_scaffold
from omnicodec.codecs.roi import (
    ROIBox,
    blend_roi_patches,
    detect_face_boxes,
    detect_text_boxes,
    discover_closed_loop_rois,
)
from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.metrics import get_device


def find_n2_dir() -> Path | None:
    for p in [
        Path("models/omnicodec_n2"),
        Path.home() / ".cache" / "omnicodec" / "omnicodec_n2",
    ]:
        if p.exists() and (p / "n2_core.pt").exists():
            return p
    return None


def find_n2_fast_ready(n2_dir: Path | None = None) -> bool:
    d = n2_dir or find_n2_dir()
    return d is not None and (d / "n2_fast_encoder.pt").exists() and (d / "n2_fast_student.pt").exists()


@lru_cache(maxsize=2)
def _load_n2_system(n2_dir: str) -> Any:
    from omnicodec.neural.codec_n2 import OmniCodecN2System

    device = get_device()
    sys_m = OmniCodecN2System(device=device)
    sys_m.load_all(n2_dir)
    return sys_m


@lru_cache(maxsize=2)
def _load_n2_fast_system(n2_dir: str) -> Any:
    from omnicodec.neural.codec_n2 import OmniCodecN2FastSystem

    device = get_device()
    return OmniCodecN2FastSystem(n2_dir, device=device)


def _encode_photo_neural_n2(
    rgb: Image.Image,
    quality: int,
    original_size_bytes: int,
    original_format: str,
    n2_dir: Path | None = None,
    fast_mode: bool = False,
) -> tuple[OmniContainer, Image.Image]:
    """Pure end-to-end OmniCodec-N2 (zero external ROI detectors needed at inference!)."""
    d = n2_dir or find_n2_dir()
    if d is None:
        raise FileNotFoundError(
            "OmniCodec-N2 weights not found at models/omnicodec_n2/n2_core.pt."
        )
    use_fast = fast_mode or (find_n2_fast_ready(d) and not torch.cuda.is_available())
    orig_w, orig_h = rgb.size
    work = rgb
    if max(orig_w, orig_h) > 1536:
        sc = 1536.0 / float(max(orig_w, orig_h))
        work = rgb.resize((max(128, int(round(orig_w * sc))), max(128, int(round(orig_h * sc)))), Image.Resampling.LANCZOS)

    if use_fast:
        sys_f = _load_n2_fast_system(str(d))
        bitstream, neural_meta = sys_f.compress_pil(work, saliency_np=None, quality=quality)
        rec = sys_f.decompress_pil(bitstream)
        actual_eng = "neural-n2-fast (standalone ~26 MB distilled pure neural + rANS)"
    else:
        sys_m = _load_n2_system(str(d))
        bitstream, neural_meta = sys_m.compress_pil(work, saliency_np=None, quality=quality)
        rec = sys_m.decompress_pil(bitstream, use_diffusion=True)
        actual_eng = "neural-n2 (OneDC+DiffO 1-step diffusion + rANS)"

    if rec.size != (orig_w, orig_h):
        rec = rec.resize((orig_w, orig_h), Image.Resampling.LANCZOS)

    header = OmniHeader(
        route=OmniRoute.IMAGE_PHOTO,
        quality=max(1, min(100, int(quality))),
        width=orig_w,
        height=orig_h,
        original_size_bytes=original_size_bytes,
        original_format=original_format,
        model_id="omnicodec-n2-onedc-diffo-rans-v1",
        extra={
            "engine": "neural-n2-fast" if use_fast else "neural-n2",
            "actual_engine": actual_eng,
            "pure_neural_n2": True,
            "work_w": work.width,
            "work_h": work.height,
            **neural_meta,
            "roi_boxes": [],
        },
    )
    container = OmniContainer(header=header)
    container.add_chunk(ChunkType.BASE_SCAFFOLD, bitstream, compress=False)
    return container, rec


def _decode_photo_neural_n2(
    container: OmniContainer,
    n2_dir: Path | None = None,
    fast_mode: bool = False,
) -> tuple[Image.Image, Image.Image]:
    bitstream = container.get_chunk(ChunkType.BASE_SCAFFOLD)
    if bitstream is None:
        raise ValueError("Missing BASE_SCAFFOLD neural bitstream in OmniCodec-N2 .omni container")
    d = n2_dir or find_n2_dir()
    if d is None:
        raise FileNotFoundError("OmniCodec-N2 weights not found at models/omnicodec_n2/n2_core.pt")
    use_fast = fast_mode or (find_n2_fast_ready(d) and not torch.cuda.is_available())
    if use_fast:
        sys_f = _load_n2_fast_system(str(d))
        rec = sys_f.decompress_pil(bitstream)
    else:
        sys_m = _load_n2_system(str(d))
        rec = sys_m.decompress_pil(bitstream, use_diffusion=True)
    if rec.size != (container.header.width, container.header.height):
        rec = rec.resize((container.header.width, container.header.height), Image.Resampling.LANCZOS)
    return rec, rec


def find_n1_checkpoint() -> Path | None:
    for p in [
        Path("models/omnicodec_n1.pt"),
        Path.home() / ".cache" / "omnicodec" / "omnicodec_n1.pt",
    ]:
        if p.exists():
            return p
    return None


def find_n1_diff_dir() -> Path | None:
    for p in [
        Path("models/omnicodec_n1_diff"),
        Path.home() / ".cache" / "omnicodec" / "omnicodec_n1_diff",
    ]:
        if p.exists() and (p / "adapter.pt").exists():
            return p
    return None


@lru_cache(maxsize=2)
def _load_n1_model(ckpt_path: str) -> tuple[Any, torch.device]:
    from omnicodec.neural.codec_n1 import OmniCodecN1

    device = get_device()
    model = OmniCodecN1.load_checkpoint(ckpt_path, device=device)
    return model, device


@lru_cache(maxsize=2)
def _load_n1_diff_decoder(diff_dir: str, latent_channels: int) -> Any:
    from omnicodec.neural.diffusion_decoder import OmniDiffDecoder

    device = get_device()
    dec = OmniDiffDecoder(latent_channels=latent_channels, device=device)
    dec.load_weights(diff_dir)
    dec.eval()
    return dec


def _build_saliency_mask(image: Image.Image) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Generate smooth foveated saliency map in [0, 1] highlighting faces & text."""
    w, h = image.size
    mask = np.zeros((h, w), dtype=np.float32)
    meta: list[dict[str, Any]] = []

    for (x1, y1, x2, y2) in detect_face_boxes(image):
        mask[y1:y2, x1:x2] = 1.0
        meta.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "kind": "face", "bytes": 0})
    for (x1, y1, x2, y2) in detect_text_boxes(image):
        mask[y1:y2, x1:x2] = np.maximum(mask[y1:y2, x1:x2], 0.9)
        meta.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "kind": "text", "bytes": 0})

    if np.any(mask > 0):
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(4.0, min(w, h) * 0.012))
        mask = np.clip(mask / max(1e-6, float(mask.max())), 0.0, 1.0)
    return mask, meta


def _encode_photo_neural_n1(
    rgb: Image.Image,
    quality: int,
    engine: str,
    original_size_bytes: int,
    original_format: str,
    checkpoint_path: Path | None = None,
) -> tuple[OmniContainer, Image.Image]:
    """Pure end-to-end neural encoding (RGB + Saliency -> rANS neural bitstream)."""
    from omnicodec.neural.codec_n1 import pil_to_tensor, tensor_to_pil

    ckpt = checkpoint_path or find_n1_checkpoint()
    if ckpt is None:
        raise FileNotFoundError(
            "OmniCodec-N1 trained weights not found at models/omnicodec_n1.pt. "
            "Train them on Colab via training/train_omnicodec_n1_colab.ipynb or use --engine swin2sr."
        )

    model, device = _load_n1_model(str(ckpt))
    w, h = rgb.size
    sal_np, roi_meta = _build_saliency_mask(rgb)

    x_t = pil_to_tensor(rgb, device)
    sal_t = torch.from_numpy(sal_np).unsqueeze(0).unsqueeze(0).to(device)
    bitstream, neural_meta = model.compress_tensor(x_t, saliency=sal_t, quality=quality)

    use_diff = engine == "neural-n1-diff"
    diff_dir = find_n1_diff_dir() if use_diff else None

    if use_diff and diff_dir is not None:
        y_hat, oh, ow = model.decompress_latents(bitstream, device=device)
        diff_dec = _load_n1_diff_decoder(str(diff_dir), model.cfg.latent_channels)
        with torch.no_grad():
            rec_t = diff_dec(y_hat)[:, :, :oh, :ow]
        preview = tensor_to_pil(rec_t)
        model_id = "omnicodec-n1-diff-rans-v1"
    else:
        rec_t = model.decompress_tensor_fast(bitstream, device=device)
        preview = tensor_to_pil(rec_t)
        model_id = "omnicodec-n1-student-rans-v1"

    header = OmniHeader(
        route=OmniRoute.IMAGE_PHOTO,
        quality=max(1, min(100, int(quality))),
        width=w,
        height=h,
        original_size_bytes=original_size_bytes,
        original_format=original_format,
        model_id=model_id,
        extra={
            "engine": engine,
            "pure_neural_n1": True,
            **neural_meta,
            "roi_boxes": roi_meta,
        },
    )
    container = OmniContainer(header=header)
    container.add_chunk(ChunkType.BASE_SCAFFOLD, bitstream, compress=False)
    return container, preview


def _decode_photo_neural_n1(
    container: OmniContainer,
    engine_override: str | None = None,
    checkpoint_path: Path | None = None,
) -> tuple[Image.Image, Image.Image]:
    from omnicodec.neural.codec_n1 import tensor_to_pil

    bitstream = container.get_chunk(ChunkType.BASE_SCAFFOLD)
    if bitstream is None:
        raise ValueError("Missing BASE_SCAFFOLD neural bitstream in .omni container")

    ckpt = checkpoint_path or find_n1_checkpoint()
    if ckpt is None:
        raise FileNotFoundError("OmniCodec-N1 weights not found at models/omnicodec_n1.pt")

    model, device = _load_n1_model(str(ckpt))
    eng = engine_override or str(container.header.extra.get("engine", "neural-n1"))
    diff_dir = find_n1_diff_dir() if eng == "neural-n1-diff" else None

    if eng == "neural-n1-diff" and diff_dir is not None:
        y_hat, oh, ow = model.decompress_latents(bitstream, device=device)
        diff_dec = _load_n1_diff_decoder(str(diff_dir), model.cfg.latent_channels)
        with torch.no_grad():
            rec_t = diff_dec(y_hat)[:, :, :oh, :ow]
    else:
        rec_t = model.decompress_tensor_fast(bitstream, device=device)

    img = tensor_to_pil(rec_t)
    return img, img


def _encode_avif(img: Image.Image, quality: int, speed: int = 9) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="AVIF", quality=int(np.clip(quality, 5, 95)), speed=speed)
    return buf.getvalue()


def _decode_avif(raw: bytes) -> Image.Image:
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _quality_to_photo_params(quality: int, width: int, height: int, engine: str) -> dict[str, Any]:
    q = max(1, min(100, int(quality)))
    max_dim = max(width, height)

    if max_dim >= 2400:
        scale_div = float(np.interp(q, [1, 30, 60, 90, 100], [8.5, 6.0, 4.5, 2.8, 1.8]))
    elif max_dim >= 1400:
        scale_div = float(np.interp(q, [1, 30, 60, 90, 100], [6.5, 4.5, 3.5, 2.2, 1.5]))
    elif max_dim >= 700:
        scale_div = float(np.interp(q, [1, 30, 60, 90, 100], [5.0, 4.0, 3.0, 2.0, 1.4]))
    else:
        scale_div = float(np.interp(q, [1, 30, 60, 90, 100], [3.5, 2.8, 2.2, 1.5, 1.2]))

    scaffold_q = int(round(np.interp(q, [1, 50, 100], [24, 48, 76])))
    roi_q = int(round(np.interp(q, [1, 50, 100], [45, 68, 86])))
    diff_strength = float(np.interp(q, [1, 50, 100], [0.38, 0.28, 0.20]))

    sw = max(64, (int(round(width / scale_div)) // 2) * 2)
    sh = max(64, (int(round(height / scale_div)) // 2) * 2)
    sw = min(width, sw)
    sh = min(height, sh)

    return {
        "scaffold_w": sw,
        "scaffold_h": sh,
        "scale_div": round(scale_div, 2),
        "scaffold_q": scaffold_q,
        "roi_q": roi_q,
        "diffusion_strength": round(diff_strength, 3),
        "engine": engine,
    }


def _pack_roi_patches(
    original: Image.Image,
    rois: list[ROIBox],
    roi_q: int,
    max_roi_bytes: int | None = None,
) -> tuple[bytes, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    meta_records: list[dict[str, Any]] = []
    used_bytes = 0

    ordered = sorted(rois, key=lambda b: b.priority, reverse=True)
    for box in ordered:
        crop = original.crop((box.x1, box.y1, box.x2, box.y2))
        eff_q = min(90, roi_q + 6) if box.kind in {"face", "text"} else roi_q
        patch_bytes = _encode_avif(crop, quality=eff_q)

        if max_roi_bytes is not None and (used_bytes + len(patch_bytes)) > max_roi_bytes:
            if box.kind in {"face", "text"}:
                patch_bytes = _encode_avif(crop, quality=max(32, eff_q - 18))
            if (used_bytes + len(patch_bytes)) > max_roi_bytes:
                continue

        used_bytes += len(patch_bytes)
        records.append({"box": box.to_dict(), "data": patch_bytes})
        meta_records.append({**box.to_dict(), "bytes": len(patch_bytes)})

    if not records:
        return b"", []
    packed = msgpack.packb(records, use_bin_type=True)
    return packed, meta_records


def _unpack_roi_patches(blob: bytes) -> list[tuple[ROIBox, Image.Image]]:
    if not blob:
        return []
    records = msgpack.unpackb(blob, raw=False)
    out: list[tuple[ROIBox, Image.Image]] = []
    for rec in records:
        box = ROIBox.from_dict(rec["box"])
        img = _decode_avif(rec["data"])
        out.append((box, img))
    return out


def encode_photo_image(
    image: Image.Image,
    quality: int = 50,
    target_kb: float | None = None,
    engine: str = "auto",
    prompt: str = "",
    enable_roi: bool = True,
    original_size_bytes: int = 0,
    original_format: str = "",
) -> tuple[OmniContainer, Image.Image]:
    """Encode a natural photograph into .omni.

    When `engine == "auto"`, uses pure end-to-end OmniCodec-N1 if trained
    weights exist at `models/omnicodec_n1.pt`, otherwise falls back to `swin2sr`.
    """
    rgb = image.convert("RGB")
    eng = engine.lower().strip()
    if eng == "auto":
        if find_n2_dir() is not None:
            eng = "neural-n2"
        elif find_n1_checkpoint() is not None:
            eng = "neural-n1-diff" if find_n1_diff_dir() is not None else "neural-n1"
        else:
            eng = "swin2sr"

    if eng in {"neural-n2", "neural-n2-fast"}:
        return _encode_photo_neural_n2(
            rgb,
            quality=quality,
            original_size_bytes=original_size_bytes,
            original_format=original_format,
            fast_mode=(eng == "neural-n2-fast"),
        )

    if eng in {"neural-n1", "neural-n1-diff"}:
        return _encode_photo_neural_n1(
            rgb,
            quality=quality,
            engine=eng,
            original_size_bytes=original_size_bytes,
            original_format=original_format,
        )

    width, height = rgb.size
    q = max(1, min(100, int(quality)))
    params = _quality_to_photo_params(q, width, height, engine=eng)

    max_roi_bytes: int | None = None
    if target_kb is not None and target_kb > 0:
        target_bytes = int(target_kb * 1024)
        scaffold_budget = max(1200, int(target_bytes * 0.45))
        sw, sh = params["scaffold_w"], params["scaffold_h"]
        sq = params["scaffold_q"]
        scaffold_bytes = b""
        for _ in range(6):
            sc_img = rgb.resize((sw, sh), Image.Resampling.LANCZOS)
            scaffold_bytes = _encode_avif(sc_img, quality=sq)
            if len(scaffold_bytes) <= scaffold_budget or (sq <= 16 and max(sw, sh) <= 160):
                break
            if sq > 22:
                sq = max(16, sq - 10)
            else:
                sw = max(64, (int(sw * 0.78) // 2) * 2)
                sh = max(64, (int(sh * 0.78) // 2) * 2)
        params["scaffold_w"], params["scaffold_h"], params["scaffold_q"] = sw, sh, sq
        max_roi_bytes = max(0, target_bytes - len(scaffold_bytes) - 320)
    else:
        sc_img = rgb.resize((params["scaffold_w"], params["scaffold_h"]), Image.Resampling.LANCZOS)
        scaffold_bytes = _encode_avif(sc_img, quality=params["scaffold_q"])

    decoded_scaffold = _decode_avif(scaffold_bytes)
    layer1_preview = restore_scaffold(
        decoded_scaffold,
        target_size=(width, height),
        engine=eng,
        prompt=prompt,
        diffusion_strength=params["diffusion_strength"],
        seed=42,
    )

    roi_blob = b""
    roi_meta: list[dict[str, Any]] = []
    roi_diag: dict[str, Any] = {"merged_roi_count": 0, "roi_area_fraction": 0.0}
    final_preview = layer1_preview

    if enable_roi and (max_roi_bytes is None or max_roi_bytes >= 600):
        rois, roi_diag = discover_closed_loop_rois(
            original=rgb,
            preview_decoded=layer1_preview,
            quality=q,
        )
        if rois:
            roi_blob, roi_meta = _pack_roi_patches(
                rgb,
                rois,
                roi_q=params["roi_q"],
                max_roi_bytes=max_roi_bytes,
            )
            if roi_blob:
                unpacked = _unpack_roi_patches(roi_blob)
                final_preview = blend_roi_patches(layer1_preview, unpacked, feather_px=14)

    header = OmniHeader(
        route=OmniRoute.IMAGE_PHOTO,
        quality=q,
        width=width,
        height=height,
        original_size_bytes=original_size_bytes,
        original_format=original_format,
        model_id=f"foveated-{get_last_restorer_used()}-v1",
        extra={
            "engine": eng,
            "actual_engine": get_last_restorer_used(),
            "pure_neural_n1": False,
            "scaffold_w": params["scaffold_w"],
            "scaffold_h": params["scaffold_h"],
            "scale_div": params["scale_div"],
            "scaffold_q": params["scaffold_q"],
            "diffusion_strength": params["diffusion_strength"],
            "seed": 42,
            "scaffold_bytes": len(scaffold_bytes),
            "roi_bytes": len(roi_blob),
            "roi_boxes": roi_meta,
            "roi_diagnostics": roi_diag,
            "prompt": prompt,
        },
    )

    container = OmniContainer(header=header)
    container.add_chunk(ChunkType.BASE_SCAFFOLD, scaffold_bytes, compress=False)
    if prompt:
        container.add_chunk(ChunkType.SEMANTIC_HINT, prompt.encode("utf-8"), compress=True)
    if roi_blob:
        container.add_chunk(ChunkType.ROI_PATCHES, roi_blob, compress=False)

    return container, final_preview


def decode_photo_image(
    container: OmniContainer,
    engine_override: str | None = None,
) -> tuple[Image.Image, Image.Image]:
    """Decode either a Pure Neural OmniCodec-N1 or Hybrid Foveated photo container."""
    if container.header.extra.get("pure_neural_n2", False):
        return _decode_photo_neural_n2(container)
    if container.header.extra.get("pure_neural_n1", False):
        return _decode_photo_neural_n1(container, engine_override=engine_override)

    scaffold_bytes = container.get_chunk(ChunkType.BASE_SCAFFOLD)
    if scaffold_bytes is None:
        raise ValueError("Missing BASE_SCAFFOLD chunk in photo .omni container")

    extra = container.header.extra
    engine = engine_override or str(extra.get("engine", "swin2sr"))
    prompt_chunk = container.get_chunk(ChunkType.SEMANTIC_HINT)
    prompt = prompt_chunk.decode("utf-8") if prompt_chunk else str(extra.get("prompt", ""))
    diff_strength = float(extra.get("diffusion_strength", 0.28))
    seed = int(extra.get("seed", 42))

    scaffold = _decode_avif(scaffold_bytes)
    layer1 = restore_scaffold(
        scaffold,
        target_size=(container.header.width, container.header.height),
        engine=engine,
        prompt=prompt,
        diffusion_strength=diff_strength,
        seed=seed,
    )

    roi_blob = container.get_chunk(ChunkType.ROI_PATCHES)
    if roi_blob:
        patches = _unpack_roi_patches(roi_blob)
        final_img = blend_roi_patches(layer1, patches, feather_px=14)
    else:
        final_img = layer1

    return final_img, layer1
