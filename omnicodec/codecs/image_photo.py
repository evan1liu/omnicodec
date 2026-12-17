"""Unified Dual-System Neural Image Codec (OmniImage-V4: Microsoft CVPR 2026 DCVC-UF-Intra + Dec-2026 Qwen4 Vision).

ONE generalized end-to-end neural image codec for ALL images (photos, screenshots, multilingual
documents, CAD blueprints, charts, UI, artwork, pixel grids) with ZERO legacy models, ZERO
hand-coded edge-case detectors, and ZERO lossless fallbacks:
  - Encoder: Frozen Dec-2026 Qwen4 Vision (446.6M, encoder-only) + SpatialImportanceController
             + Microsoft CVPR 2026 DCVC-UF-Intra (42.2M) + Sparse 8x Detail Residual
  - Decoder: Pure System 1 ONLY (~25 MB 8-bit, ZERO VLM required on decode!) + Universal Zero-Drift rANS
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import importlib

try:
    importlib.import_module("pillow_avif")
except ImportError:
    pass
import torch
from PIL import Image

from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.metrics import get_device
from omnicodec.neural.image_dcvc_uf import (
    MAGIC_V4,
    OmniImageV4Codec,
    find_dcvc_intra_base_checkpoint,
    find_omni_image_v4_checkpoint,
)
from omnicodec.neural.image_v5_pulse_roi import MAGIC_IMG5, OmniImageV5PulseROI, ensure_pulse_importable
from omnicodec.neural.image_v5_refiner import OmniImageRefinerV5, find_image_v5_refiner_checkpoint

_V4_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "sha8": "", "enc": None, "dec": None}
_V4_ARCHIVE: dict[str, OmniImageV4Codec] = {}
_V5_IMG_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "sha8": "", "model": None, "is_e2e": False}


def _find_image_v5_bundle() -> Path | None:
    for r in (
        Path("models/omni_image_v5_pulse"),
        Path(__file__).resolve().parents[2] / "models/omni_image_v5_pulse",
        Path("/workspace/hf_models/pulse_repo/pulse-l-perceptual"),
    ):
        if (r / "model.pt").exists() and (r / "entropy_control_int.pt").exists():
            return r
    return None


def _load_v5_image_codec() -> tuple[OmniImageV5PulseROI | None, str]:
    bdir = _find_image_v5_bundle()
    if bdir is None:
        return None, ""
    ref_p = find_image_v5_refiner_checkpoint()
    mt = (bdir / "model.pt").stat().st_mtime + (ref_p.stat().st_mtime if ref_p is not None else 0.0)
    if _V5_IMG_CACHE["path"] != str(bdir) or _V5_IMG_CACHE["mtime"] != mt:
        try:
            ensure_pulse_importable()
            from codec.checkpoint import load_model

            dev = get_device()
            pulse = load_model(bdir, device=dev, entropy=True)
            is_e2e = (bdir / "e2e_human.flag").exists()
            e2e_tag = "v5.4" if is_e2e and "v54" in (bdir / "e2e_human.flag").read_text(encoding="utf-8", errors="ignore").lower() else "v5.3"
            refiner = None
            if ref_p is not None and not is_e2e:
                ck = torch.load(ref_p, map_location="cpu", weights_only=False)
                refiner = OmniImageRefinerV5(**ck.get("cfg", {"base_ch": 64})).to(dev).eval()
                refiner.load_state_dict(ck["state_dict"])
            m = OmniImageV5PulseROI(pulse, refiner=refiner).to(dev).eval()
            _V5_IMG_CACHE.update(
                {"path": str(bdir), "mtime": mt, "sha8": _file_sha8(bdir / "model.pt"), "model": m, "is_e2e": is_e2e, "e2e_tag": e2e_tag}
            )
        except Exception:
            return None, ""
    return _V5_IMG_CACHE["model"], str(_V5_IMG_CACHE["sha8"])


def _quality_to_pulse_qp(q: int, w: int = 0, h: int = 0) -> int:
    """Smoothly map continuous quality knob (1..100) across all 8 PULSE-L QPs (0..7)
    with general viewing-acuity scaling (smaller <1 MP images magnify each pixel more on screen;
    q=1..12 always exposes raw qp=0/1 manual extreme squeeze with zero floor)."""
    q_c = max(1, min(100, int(q)))
    if q_c <= 6:
        return 0
    if q_c <= 12:
        return 1
    if q_c <= 20:
        base = 2
    elif q_c <= 38:
        base = 3
    elif q_c <= 58:
        base = 4
    elif q_c <= 74:
        base = 5
    elif q_c <= 88:
        base = 6
    else:
        base = 7
    mp = (int(w) * int(h)) / 1_000_000.0 if (w > 0 and h > 0) else 4.0
    boost = 2 if mp < 0.6 else (1 if mp < 2.5 else 0)
    return min(7, base + boost)


def _file_sha8(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:8]


def clear_image_codec_cache() -> None:
    _V4_CACHE.update({"path": None, "mtime": 0.0, "sha8": "", "enc": None, "dec": None})
    _V4_ARCHIVE.clear()


def _load_v4_codec(for_encode: bool = True, target_sha8: str | None = None) -> tuple[OmniImageV4Codec, str]:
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

    p = find_omni_image_v4_checkpoint() or find_dcvc_intra_base_checkpoint()
    if p is None:
        raise FileNotFoundError(
            "OmniImage-V4 weights not found (expected models/omni_image_v4_dcvc.pt or "
            "models/base_weights/cvpr2026_image.pth.tar)."
        )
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


def _encode_neural_tiled(
    codec: OmniImageV4Codec,
    rgb: Image.Image,
    need_rec: bool = False,
    max_tile: int | None = None,
    quality: int = 32,
) -> tuple[bytes, Image.Image | None, dict[str, Any]]:
    """Run OmniImage-V4 at full native resolution (feathered overlap tiling ONLY on >2560px images)."""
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

    if max(w, h) <= max_tile:
        bs, meta = codec.compress_pil(rgb, quality=quality, return_recon=need_rec)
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
            tb, tm = codec.compress_pil(crop, quality=quality, return_recon=need_rec)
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
            tiles_meta.append(
                {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "ov": ov, "l": i > 0, "r": i < nx - 1, "t": j > 0, "b": j < ny - 1}
            )
    canvas = (
        Image.fromarray(np.clip(np.round(acc / np.maximum(wgt, 1e-6)), 0, 255).astype(np.uint8), mode="RGB")
        if acc is not None and wgt is not None
        else None
    )
    packed = msgpack.packb({"tiled": True, "w": w, "h": h, "tiles": tiles_meta, "blobs": tile_blobs}, use_bin_type=True)
    return packed, canvas, {
        "orig_h": h,
        "orig_w": w,
        "total_neural_bytes": len(packed),
        "bpp": round((len(packed) * 8.0) / float(w * h), 4),
        "tiled": True,
        "num_tiles": len(tile_blobs),
    }


def _decode_neural_tiled(codec: OmniImageV4Codec, bitstream: bytes, tiled: bool) -> Image.Image:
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


def encode_photo_image(
    image: Image.Image,
    quality: int = 32,
    target_kb: float | None = None,
    engine: str = "auto",
    prompt: str = "",
    enable_roi: bool = False,
    original_size_bytes: int = 0,
    original_format: str = "",
    edge_flags: dict[str, Any] | None = None,
    return_recon: bool = False,
    fast_video_keyframe: bool = False,
) -> tuple[OmniContainer, Image.Image]:
    """Encode ANY image via ONE generalized OmniImage-V4 Dual-System Neural Codec (Microsoft 2026 + Qwen4)."""
    _ = (target_kb, engine, prompt, enable_roi)
    icc_blob = image.info.get("icc_profile")
    gm_blob = image.info.get("hdr_gainmap")
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    q = max(1, min(100, int(quality)))
    ef = edge_flags or {}

    v5, v5_sha8 = _load_v5_image_codec()
    if v5 is not None:
        pqp = _quality_to_pulse_qp(q, orig_w, orig_h)
        bitstream, v5_meta = v5.compress_rgb_u8(np.asarray(rgb, dtype=np.uint8), qp=pqp, use_roi=False)
        rec = Image.fromarray(v5.decompress_rgb_u8(bitstream), mode="RGB") if return_recon else None
        is_e2e = bool(_V5_IMG_CACHE.get("is_e2e"))
        e2e_tag = str(_V5_IMG_CACHE.get("e2e_tag", "v5.4"))
        header = OmniHeader(
            route=OmniRoute.IMAGE_PHOTO, quality=q, width=orig_w, height=orig_h,
            original_size_bytes=original_size_bytes, original_format=original_format,
            model_id=f"omni-image-{e2e_tag}-e2e-pulse-rans" if is_e2e else "omni-image-v5-pulse-refiner-rans",
            extra={
                "engine": "omni-image-v5",
                "actual_engine": (
                    f"OmniImage-{e2e_tag.upper()} (End-to-End Unfrozen PULSE-L + Human JND & DINOv2 Surprise)"
                    if is_e2e
                    else "OmniImage-V5 (Frozen MIT PULSE-L + Band-Separated Human-JND Post-Enhancer)"
                ),
                "pure_neural_v4": True, "model_sha8": v5_sha8, "pulse_qp": pqp, **v5_meta, "edge_flags": ef,
            },
        )
    else:
        v4, v4_sha8 = _load_v4_codec(for_encode=not fast_video_keyframe)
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
    if icc_blob:
        container.add_chunk(ChunkType.ICC_PROFILE, icc_blob, compress=True)
        container.header.extra["has_icc_profile"] = True
    if gm_blob:
        container.add_chunk(ChunkType.EXTRA_BLOB, gm_blob, compress=True)
        container.header.extra["has_hdr_gainmap"] = True
    out_im = rec if rec is not None else rgb
    if icc_blob:
        out_im.info["icc_profile"] = icc_blob
    if gm_blob:
        out_im.info["hdr_gainmap"] = gm_blob
    return container, out_im


def decode_photo_image(
    container: OmniContainer,
    engine_override: str | None = None,
) -> tuple[Image.Image, Image.Image]:
    """Decode any OmniImage-V4 `.omni` container (ZERO VLM required on decode!)."""
    _ = engine_override
    bitstream = container.get_chunk(ChunkType.BASE_SCAFFOLD)
    if bitstream is None:
        raise ValueError("Missing BASE_SCAFFOLD neural bitstream in .omni container")
    tiled = bool(container.header.extra.get("tiled", False))
    if not tiled and bitstream[:4] == MAGIC_IMG5:
        v5_dec, _ = _load_v5_image_codec()
        if v5_dec is None:
            raise RuntimeError("Missing models/omni_image_v5_pulse bundle required to decode OI5P image.")
        img = Image.fromarray(v5_dec.decompress_rgb_u8(bitstream), mode="RGB")
    else:
        if not tiled and bitstream[:4] != MAGIC_V4:
            raise ValueError("Unsupported legacy image stream; re-compress with OmniImage-V5/V4.")
        want_sha8 = str(container.header.extra.get("model_sha8") or "").strip()
        v4_dec, loaded_sha8 = _load_v4_codec(for_encode=False, target_sha8=want_sha8 or None)
        if want_sha8 and loaded_sha8 and loaded_sha8 != want_sha8:
            raise ValueError(
                f"This .omni file was created with an earlier training checkpoint ({want_sha8}) replaced by ({loaded_sha8}). "
                "Please re-compress the original file with the current model."
            )
        img = _decode_neural_tiled(v4_dec, bitstream, tiled=tiled)
    icc_blob = container.get_chunk(ChunkType.ICC_PROFILE)
    if icc_blob:
        img.info["icc_profile"] = icc_blob
    if container.header.extra.get("has_hdr_gainmap"):
        gm_blob = container.get_chunk(ChunkType.EXTRA_BLOB)
        if gm_blob:
            img.info["hdr_gainmap"] = gm_blob
    return img, img


def encode_video_keyframes_batch(
    frames_rgb: list[np.ndarray],
    quality: int = 32,
    r_pool: Any | None = None,
) -> tuple[list[bytes], torch.Tensor]:
    """Encode a batch of equal-sized video keyframes on GPU via OmniImage-V5 (or V4 fallback)."""
    q = max(1, min(100, int(quality)))
    v5, v5_sha8 = _load_v5_image_codec()
    if v5 is not None:
        fh, fw = int(frames_rgb[0].shape[0]), int(frames_rgb[0].shape[1])
        pqp = _quality_to_pulse_qp(q, fw, fh)
        is_e2e = bool(getattr(v5, "is_e2e_v53", False))
        mid = "omni-image-v5.4-e2e-pulse-rans" if is_e2e else "omni-image-v5-pulse-refiner-rans"
        out_bytes, recs = [], []
        for fr in frames_rgb:
            eh, ew = int(fr.shape[0]), int(fr.shape[1])
            bs, _ = v5.compress_rgb_u8(fr, qp=pqp, use_roi=False)
            recs.append(torch.from_numpy(v5.decompress_rgb_u8(bs).astype(np.float32) / 255.0).permute(2, 0, 1))
            hdr = OmniHeader(
                route=OmniRoute.IMAGE_PHOTO, quality=q, width=ew, height=eh,
                model_id=mid,
                extra={"engine": "omni-image-v5", "pure_neural_v4": True, "model_sha8": v5_sha8, "tiled": False, "v5_e2e": is_e2e},
            )
            c = OmniContainer(header=hdr)
            c.add_chunk(ChunkType.BASE_SCAFFOLD, bs, compress=False)
            out_bytes.append(c.to_bytes())
        return out_bytes, torch.stack(recs, dim=0)

    v4, v4_sha8 = _load_v4_codec(for_encode=False)
    arr = np.stack(frames_rgb, axis=0)
    eh, ew = int(arr.shape[1]), int(arr.shape[2])
    x_t = torch.from_numpy(arr).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
    blobs, recon_t = v4.compress_batch_rgb(x_t, quality=q, r_pool=r_pool)
    out_bytes = []
    for bs in blobs:
        hdr = OmniHeader(
            route=OmniRoute.IMAGE_PHOTO, quality=q, width=ew, height=eh,
            model_id="omni-image-v4-dcvc-uf-qwen4-rans",
            extra={"engine": "omni-image-v4", "pure_neural_v4": True, "model_sha8": v4_sha8, "tiled": False},
        )
        c = OmniContainer(header=hdr)
        c.add_chunk(ChunkType.BASE_SCAFFOLD, bs, compress=False)
        out_bytes.append(c.to_bytes())
    return out_bytes, recon_t


def decode_video_keyframes_batch(
    kf_omni_bytes: list[bytes],
    r_pool: Any | None = None,
) -> torch.Tensor:
    """Decode a batch of equal-sized video keyframes (supports both OI5P V5 & V4 bitstreams)."""
    containers = [OmniContainer.from_bytes(b) for b in kf_omni_bytes]
    if any((c.get_chunk(ChunkType.BASE_SCAFFOLD) or b"")[:4] == MAGIC_IMG5 for c in containers):
        ts = []
        for c in containers:
            im, _ = decode_photo_image(c)
            ts.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0))
        return torch.cat(ts, dim=0)
    sha8s = {str(c.header.extra.get("model_sha8") or "").strip() for c in containers}
    want_sha8 = next(iter(sha8s)) if len(sha8s) == 1 else None
    tiled_any = any(bool(c.header.extra.get("tiled", False)) for c in containers)
    v4_dec, _ = _load_v4_codec(for_encode=False, target_sha8=want_sha8 or None)
    if tiled_any or len(sha8s) > 1:
        ts = []
        for c in containers:
            im, _ = decode_photo_image(c)
            ts.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0))
        return torch.cat(ts, dim=0)
    blobs = [c.get_chunk(ChunkType.BASE_SCAFFOLD) or b"" for c in containers]
    return v4_dec.decompress_batch_blobs(blobs, r_pool=r_pool)
