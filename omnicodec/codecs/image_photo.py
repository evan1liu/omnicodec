"""Unified Dual-System Neural Image Codec (OmniImage-V3 + Bit-Exact Rust rANS).

ONE generalized end-to-end neural image codec for ALL images (photos, screenshots, multilingual
documents, CAD blueprints, charts, UI, artwork, pixel grids, QR codes, starfields) with ZERO
hand-coded edge-case detectors, ZERO heuristic tier switchers, and ZERO lossless WebP fallbacks:
  - Primary (when `models/omni_image_v3_dual.pt` is present):
      Asymmetric Dual-System `OmniImageV3Codec`:
        * Encoder: System 2 (`SigLIP-2 NaFlex` open-world vision tower) + System 1
          (Spatially-Adaptive Quantization-Gain MS-ILLM + Sparse 8x Detail Residual)
        * Decoder: Pure System 1 ONLY (ZERO VLM required on decode!)
  - Base neural fallback (while V3 trains):
      Pure neural `OmniMSILLMCodec` + 5-slice Checkerboard `OmniPhotoPriorMSILLM` (controlled
      strictly by `quality` slider, zero heuristic category probes).
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import pillow_avif  # noqa: F401
import torch
from PIL import Image

from omnicodec.codecs.roi import ROIBox, blend_roi_patches
from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.metrics import get_device
from omnicodec.neural.image_dcvc_uf import MAGIC_V4, OmniImageV4Codec, find_omni_image_v4_checkpoint
from omnicodec.neural.omni_image_v3 import MAGIC_V3, OmniImageV3Codec, find_omni_image_v3_checkpoint


def find_msillm_ckpt(tier: str = "0.3bpp") -> Path | None:
    fname = f"msillm_target_{tier}.ckpt"
    for p in [
        Path("models/msillm") / fname,
        Path.home() / ".cache" / "omnicodec" / "msillm" / fname,
    ]:
        if p.exists() and p.stat().st_size > 500_000_000:
            return p
    return None


@lru_cache(maxsize=3)
def _load_msillm(tier: str) -> Any:
    from omnicodec.neural.msillm import OmniMSILLMCodec, find_or_download_msillm

    ckpt = find_msillm_ckpt(tier) or find_or_download_msillm(tier)
    return OmniMSILLMCodec.from_checkpoint(ckpt, device=get_device(), tier=tier)


_V4_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "sha8": "", "enc": None, "dec": None}
_V4_ARCHIVE: dict[str, OmniImageV4Codec] = {}
_V3_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "sha8": "", "enc": None, "dec": None}
_V3_ARCHIVE: dict[str, OmniImageV3Codec] = {}


def _file_sha8(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:8]


def _load_v4_codec(for_encode: bool = True, target_sha8: str | None = None) -> tuple[OmniImageV4Codec | None, str]:
    if not for_encode and target_sha8:
        if target_sha8 == _V4_CACHE.get("sha8") and (_V4_CACHE.get("dec") is not None or _V4_CACHE.get("enc") is not None):
            return (_V4_CACHE["dec"] or _V4_CACHE["enc"]), target_sha8
        if target_sha8 in _V4_ARCHIVE:
            return _V4_ARCHIVE[target_sha8], target_sha8
        arch_p = Path(tempfile.gettempdir()) / "omnicodec_ckpt_archive" / f"omni_image_v4_{target_sha8}.pt"
        if arch_p.exists() and arch_p.stat().st_size > 20_000_000:
            m = OmniImageV4Codec.from_checkpoint(arch_p, device=get_device(), load_encoder_vlm=False)
            if len(_V4_ARCHIVE) >= 2:
                _V4_ARCHIVE.clear()
            _V4_ARCHIVE[target_sha8] = m
            return m, target_sha8

    p = find_omni_image_v4_checkpoint()
    if p is None:
        return None, ""
    mt = p.stat().st_mtime
    if _V4_CACHE["path"] != str(p) or _V4_CACHE["mtime"] != mt:
        sha8 = _file_sha8(p)
        try:
            arch_dir = Path(tempfile.gettempdir()) / "omnicodec_ckpt_archive"
            arch_dir.mkdir(parents=True, exist_ok=True)
            dst = arch_dir / f"omni_image_v4_{sha8}.pt"
            if not dst.exists():
                shutil.copy2(p, dst)
            snaps = sorted(arch_dir.glob("omni_image_v4_*.pt"), key=lambda q: q.stat().st_mtime, reverse=True)
            for old in snaps[24:]:
                old.unlink(missing_ok=True)
        except Exception:
            pass
        _V4_CACHE["path"] = str(p)
        _V4_CACHE["mtime"] = mt
        _V4_CACHE["sha8"] = sha8
        _V4_CACHE["enc"] = None
        _V4_CACHE["dec"] = None
    key = "enc" if for_encode else "dec"
    if _V4_CACHE[key] is None:
        if not for_encode and _V4_CACHE["enc"] is not None:
            return _V4_CACHE["enc"], str(_V4_CACHE["sha8"])
        use_vlm = for_encode and (os.environ.get("OMNI_DISABLE_VLM", "0") != "1")
        _V4_CACHE[key] = OmniImageV4Codec.from_checkpoint(p, device=get_device(), load_encoder_vlm=use_vlm)
    return _V4_CACHE[key], str(_V4_CACHE["sha8"])


def _load_v3_codec(for_encode: bool = True, target_sha8: str | None = None) -> tuple[OmniImageV3Codec | None, str]:
    if not for_encode and target_sha8:
        if target_sha8 == _V3_CACHE.get("sha8") and (_V3_CACHE.get("dec") is not None or _V3_CACHE.get("enc") is not None):
            return (_V3_CACHE["dec"] or _V3_CACHE["enc"]), target_sha8
        if target_sha8 in _V3_ARCHIVE:
            return _V3_ARCHIVE[target_sha8], target_sha8
        arch_p = Path(tempfile.gettempdir()) / "omnicodec_ckpt_archive" / f"omni_image_v3_{target_sha8}.pt"
        if arch_p.exists() and arch_p.stat().st_size > 20_000_000:
            m = OmniImageV3Codec.from_checkpoint(arch_p, device=get_device(), load_encoder_vlm=False)
            if len(_V3_ARCHIVE) >= 2:
                _V3_ARCHIVE.clear()
            _V3_ARCHIVE[target_sha8] = m
            return m, target_sha8

    p = find_omni_image_v3_checkpoint()
    if p is None:
        return None, ""
    mt = p.stat().st_mtime
    if _V3_CACHE["path"] != str(p) or _V3_CACHE["mtime"] != mt:
        sha8 = _file_sha8(p)
        try:
            arch_dir = Path(tempfile.gettempdir()) / "omnicodec_ckpt_archive"
            arch_dir.mkdir(parents=True, exist_ok=True)
            dst = arch_dir / f"omni_image_v3_{sha8}.pt"
            if not dst.exists():
                shutil.copy2(p, dst)
            snaps = sorted(arch_dir.glob("omni_image_v3_*.pt"), key=lambda q: q.stat().st_mtime, reverse=True)
            for old in snaps[24:]:
                old.unlink(missing_ok=True)
        except Exception:
            pass
        _V3_CACHE["path"] = str(p)
        _V3_CACHE["mtime"] = mt
        _V3_CACHE["sha8"] = sha8
        _V3_CACHE["enc"] = None
        _V3_CACHE["dec"] = None
    key = "enc" if for_encode else "dec"
    if _V3_CACHE[key] is None:
        # Decoder NEVER loads SigLIP-2 VLM! (Reuse encoder's System 1 if already loaded!)
        if not for_encode and _V3_CACHE["enc"] is not None:
            return _V3_CACHE["enc"], str(_V3_CACHE["sha8"])
        use_vlm = for_encode and (os.environ.get("OMNI_DISABLE_VLM", "0") != "1")
        _V3_CACHE[key] = OmniImageV3Codec.from_checkpoint(p, device=get_device(), load_encoder_vlm=use_vlm)
    return _V3_CACHE[key], str(_V3_CACHE["sha8"])


def _encode_neural_tiled(
    codec: Any,
    rgb: Image.Image,
    need_rec: bool = False,
    max_tile: int | None = None,
    quality: int = 50,
) -> tuple[bytes, Image.Image | None, dict[str, Any]]:
    """Run neural image codec at full native resolution (smooth feathered overlap tiling ONLY on >2560px)."""
    w, h = rgb.size
    if max_tile is None:
        dev = getattr(codec, "device_obj", torch.device("cpu"))
        if dev.type == "cuda":
            try:
                vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024**3)
            except Exception:
                vram_gb = 16.0
            max_tile = 2560 if vram_gb >= 18 else 2048
        else:
            max_tile = 2048

    def _compress_one(im_tile: Image.Image) -> tuple[bytes, dict[str, Any]]:
        if isinstance(codec, (OmniImageV4Codec, OmniImageV3Codec)):
            return codec.compress_pil(im_tile, quality=quality, return_recon=need_rec)
        return codec.compress_pil(im_tile)

    if max(w, h) <= max_tile:
        bs, meta = _compress_one(rgb)
        rec = meta.pop("recon_pil", None)
        if need_rec and rec is None:
            rec = codec.decompress_pil(bs)
        return bs, rec, {**meta, "tiled": False}

    nx = max(1, math.ceil(w / float(max_tile)))
    ny = max(1, math.ceil(h / float(max_tile)))
    xs = [int(round(i * w / nx)) for i in range(nx + 1)]
    ys = [int(round(j * h / ny)) for j in range(ny + 1)]
    ov = 32

    tiles_meta: list[dict[str, Any]] = []
    tile_blobs: list[bytes] = []
    acc = np.zeros((h, w, 3), dtype=np.float32) if need_rec else None
    wgt = np.zeros((h, w, 1), dtype=np.float32) if need_rec else None
    for j in range(ny):
        y0_base, y1_base = ys[j], ys[j + 1]
        y0 = max(0, y0_base - ov) if j > 0 else 0
        y1 = min(h, y1_base + ov) if j < ny - 1 else h
        for i in range(nx):
            x0_base, x1_base = xs[i], xs[i + 1]
            x0 = max(0, x0_base - ov) if i > 0 else 0
            x1 = min(w, x1_base + ov) if i < nx - 1 else w
            crop = rgb.crop((x0, y0, x1, y1))
            tb, tm = _compress_one(crop)
            if acc is not None and wgt is not None:
                rec_tile = tm.pop("recon_pil", None) or codec.decompress_pil(tb)
                tarr = np.asarray(rec_tile, dtype=np.float32)
                th, tw = tarr.shape[:2]
                wy = np.ones((th, 1), dtype=np.float32)
                wx = np.ones((1, tw), dtype=np.float32)
                if j > 0:
                    r = min(ov * 2, th)
                    wy[:r, 0] = np.linspace(0.0, 1.0, r, dtype=np.float32)
                if j < ny - 1:
                    r = min(ov * 2, th)
                    wy[th - r :, 0] = np.minimum(wy[th - r :, 0], np.linspace(1.0, 0.0, r, dtype=np.float32))
                if i > 0:
                    r = min(ov * 2, tw)
                    wx[0, :r] = np.linspace(0.0, 1.0, r, dtype=np.float32)
                if i < nx - 1:
                    r = min(ov * 2, tw)
                    wx[0, tw - r :] = np.minimum(wx[0, tw - r :], np.linspace(1.0, 0.0, r, dtype=np.float32))
                mw = (wy * wx)[:, :, None]
                acc[y0:y1, x0:x1] += tarr * mw
                wgt[y0:y1, x0:x1] += mw
            tile_blobs.append(tb)
            tiles_meta.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "ov": ov, "l": i > 0, "r": i < nx - 1, "t": j > 0, "b": j < ny - 1})
    canvas = Image.fromarray(np.clip(np.round(acc / np.maximum(wgt, 1e-6)), 0, 255).astype(np.uint8), mode="RGB") if acc is not None and wgt is not None else None
    packed = msgpack.packb({"tiled": True, "w": w, "h": h, "tiles": tiles_meta, "blobs": tile_blobs}, use_bin_type=True)
    return packed, canvas, {
        "orig_h": h,
        "orig_w": w,
        "total_neural_bytes": len(packed),
        "bpp": round((len(packed) * 8.0) / float(w * h), 4),
        "tiled": True,
        "num_tiles": len(tile_blobs),
    }


def _decode_neural_tiled(codec: Any, bitstream: bytes, tiled: bool) -> Image.Image:
    if not tiled:
        return codec.decompress_pil(bitstream)
    rec = msgpack.unpackb(bitstream, raw=False)
    w, h = int(rec["w"]), int(rec["h"])
    has_ov = any(int(tm.get("ov", 0)) > 0 for tm in rec["tiles"])
    if not has_ov:
        canvas = Image.new("RGB", (w, h))
        for tm, tb in zip(rec["tiles"], rec["blobs"]):
            canvas.paste(codec.decompress_pil(tb), (int(tm["x0"]), int(tm["y0"])))
        return canvas
    acc = np.zeros((h, w, 3), dtype=np.float32)
    wgt = np.zeros((h, w, 1), dtype=np.float32)
    for tm, tb in zip(rec["tiles"], rec["blobs"]):
        x0, y0, x1, y1 = int(tm["x0"]), int(tm["y0"]), int(tm["x1"]), int(tm["y1"])
        ov = int(tm.get("ov", 32))
        tarr = np.asarray(codec.decompress_pil(tb), dtype=np.float32)
        th, tw = tarr.shape[:2]
        wy = np.ones((th, 1), dtype=np.float32)
        wx = np.ones((1, tw), dtype=np.float32)
        if tm.get("t"):
            r = min(ov * 2, th)
            wy[:r, 0] = np.linspace(0.0, 1.0, r, dtype=np.float32)
        if tm.get("b"):
            r = min(ov * 2, th)
            wy[th - r :, 0] = np.minimum(wy[th - r :, 0], np.linspace(1.0, 0.0, r, dtype=np.float32))
        if tm.get("l"):
            r = min(ov * 2, tw)
            wx[0, :r] = np.linspace(0.0, 1.0, r, dtype=np.float32)
        if tm.get("r"):
            r = min(ov * 2, tw)
            wx[0, tw - r :] = np.minimum(wx[0, tw - r :], np.linspace(1.0, 0.0, r, dtype=np.float32))
        mw = (wy * wx)[:, :, None]
        acc[y0:y1, x0:x1] += tarr * mw
        wgt[y0:y1, x0:x1] += mw
    return Image.fromarray(np.clip(np.round(acc / np.maximum(wgt, 1e-6)), 0, 255).astype(np.uint8), mode="RGB")


def _unpack_legacy_roi_patches(blob: bytes) -> list[tuple[ROIBox, Image.Image]]:
    if not blob:
        return []
    return [
        (ROIBox.from_dict(rec["box"]), Image.open(io.BytesIO(rec["data"])).convert("RGB"))
        for rec in msgpack.unpackb(blob, raw=False)
    ]


def encode_photo_image(
    image: Image.Image,
    quality: int = 50,
    target_kb: float | None = None,
    engine: str = "auto",
    prompt: str = "",
    enable_roi: bool = False,
    original_size_bytes: int = 0,
    original_format: str = "",
    edge_flags: dict[str, Any] | None = None,
    return_recon: bool = False,
) -> tuple[OmniContainer, Image.Image]:
    """Encode ANY image through ONE generalized End-to-End Neural Image Codec (zero edge-case short-fixes!)."""
    _ = (target_kb, engine, prompt, enable_roi)
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    q = max(1, min(100, int(quality)))
    ef = edge_flags or {}

    # 0. Primary Dual-System OmniImage-V4 (Microsoft CVPR 2026 DCVC-UF-Intra + Dec-2026 Qwen4 Vision + Sparse 8x)
    v4, v4_sha8 = _load_v4_codec(for_encode=True)
    if v4 is not None:
        bitstream, rec, neural_meta = _encode_neural_tiled(v4, rgb, need_rec=return_recon, quality=q)
        header = OmniHeader(
            route=OmniRoute.IMAGE_PHOTO,
            quality=q,
            width=orig_w,
            height=orig_h,
            original_size_bytes=original_size_bytes,
            original_format=original_format,
            model_id="omni-image-v4-dcvc-uf-qwen4-rans",
            extra={
                "engine": "omni-image-v4",
                "actual_engine": "OmniImage-V4 (Microsoft CVPR 2026 DCVC-UF-Intra + Dec-2026 Qwen4 Vision + Sparse 8x · Zero-Drift rANS)",
                "pure_neural_v4": True,
                "model_sha8": v4_sha8,
                **neural_meta,
                "edge_flags": ef,
            },
        )
        container = OmniContainer(header=header)
        container.add_chunk(ChunkType.BASE_SCAFFOLD, bitstream, compress=False)
        return container, (rec if rec is not None else rgb)

    # 1. Dual-System OmniImage-V3 (backwards-compatible serving while V4 trains)
    v3, v3_sha8 = _load_v3_codec(for_encode=True)
    if v3 is not None:
        bitstream, rec, neural_meta = _encode_neural_tiled(v3, rgb, need_rec=return_recon, quality=q)
        header = OmniHeader(
            route=OmniRoute.IMAGE_PHOTO,
            quality=q,
            width=orig_w,
            height=orig_h,
            original_size_bytes=original_size_bytes,
            original_format=original_format,
            model_id="omni-image-v3-dual-system-rans",
            extra={
                "engine": "omni-image-v3",
                "actual_engine": "OmniImage-V3 (Dual-System SigLIP-2 Encoder + Spatially-Adaptive MS-ILLM + Sparse 8x Residual · Rust rANS)",
                "pure_neural_v3": True,
                "model_sha8": v3_sha8,
                **neural_meta,
                "edge_flags": ef,
            },
        )
        container = OmniContainer(header=header)
        container.add_chunk(ChunkType.BASE_SCAFFOLD, bitstream, compress=False)
        return container, (rec if rec is not None else rgb)

    # 2. Pure neural base fallback (while V3 checkpoint trains — zero heuristic tier probes or lossless fallbacks!)
    chosen_tier = "0.14bpp" if (q <= 65 and find_msillm_ckpt("0.14bpp") is not None) else "0.3bpp"
    codec = _load_msillm(chosen_tier)
    bitstream, rec, neural_meta = _encode_neural_tiled(codec, rgb, need_rec=False)
    header = OmniHeader(
        route=OmniRoute.IMAGE_PHOTO,
        quality=q,
        width=orig_w,
        height=orig_h,
        original_size_bytes=original_size_bytes,
        original_format=original_format,
        model_id=f"omni-msillm-{chosen_tier}-rans-v2",
        extra={
            "engine": "neural-msillm",
            "msillm_tier": chosen_tier,
            "actual_engine": f"OmniImage-v2 ({chosen_tier} + Checkerboard Rust rANS)",
            "pure_neural_msillm": True,
            **neural_meta,
            "edge_flags": ef,
        },
    )
    container = OmniContainer(header=header)
    container.add_chunk(ChunkType.BASE_SCAFFOLD, bitstream, compress=False)
    return container, (rec if rec is not None else rgb)


def decode_photo_image(
    container: OmniContainer,
    engine_override: str | None = None,
) -> tuple[Image.Image, Image.Image]:
    """Decode any `.omni` neural image container (ZERO VLM required on decode!)."""
    _ = engine_override
    bitstream = container.get_chunk(ChunkType.BASE_SCAFFOLD)
    if bitstream is None:
        raise ValueError("Missing BASE_SCAFFOLD neural bitstream in .omni container")
    # Backward compat for older lossless-fallback .omni archives
    if container.header.extra.get("lossless_fallback"):
        layer1 = Image.open(io.BytesIO(bitstream)).convert("RGB")
        return layer1, layer1

    tiled = bool(container.header.extra.get("tiled", False))
    is_v4 = bool(container.header.extra.get("pure_neural_v4")) or (not tiled and bitstream[:4] == MAGIC_V4)
    is_v3 = bool(container.header.extra.get("pure_neural_v3")) or (not tiled and bitstream[:2] == MAGIC_V3)
    if is_v4:
        want_sha8 = str(container.header.extra.get("model_sha8") or "").strip()
        v4_dec, loaded_sha8 = _load_v4_codec(for_encode=False, target_sha8=want_sha8 or None)
        if v4_dec is None:
            raise RuntimeError("This .omni file uses OmniImage-V4, but models/omni_image_v4_dcvc.pt is not available.")
        if want_sha8 and loaded_sha8 and loaded_sha8 != want_sha8:
            raise ValueError(
                f"This .omni file was created with an earlier training checkpoint ({want_sha8}) that has since been "
                f"replaced by newer training passes ({loaded_sha8}). Please re-compress the original file with the "
                "current model — once training finishes and weights are locked, every .omni file will decode forever."
            )
        layer1 = _decode_neural_tiled(v4_dec, bitstream, tiled=tiled)
    elif is_v3:
        want_sha8 = str(container.header.extra.get("model_sha8") or "").strip()
        v3_dec, loaded_sha8 = _load_v3_codec(for_encode=False, target_sha8=want_sha8 or None)
        if v3_dec is None:
            raise RuntimeError("This .omni file uses OmniImage-V3, but models/omni_image_v3_dual.pt is not available.")
        if want_sha8 and loaded_sha8 and loaded_sha8 != want_sha8:
            raise ValueError(
                f"This .omni file was created with an earlier training checkpoint ({want_sha8}) that has since been "
                f"replaced by newer training passes ({loaded_sha8}). Please re-compress the original file with the "
                "current model — once training finishes and weights are locked, every .omni file will decode forever."
            )
        layer1 = _decode_neural_tiled(v3_dec, bitstream, tiled=tiled)
    else:
        tier = str(container.header.extra.get("msillm_tier", "0.3bpp"))
        codec = _load_msillm(tier)
        layer1 = _decode_neural_tiled(codec, bitstream, tiled=tiled)

    roi_blob = container.get_chunk(ChunkType.ROI_PATCHES)
    final_img = blend_roi_patches(layer1, _unpack_legacy_roi_patches(roi_blob), feather_px=6) if roi_blob else layer1
    return final_img, layer1
