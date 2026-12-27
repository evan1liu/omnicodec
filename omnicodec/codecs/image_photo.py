"""Unified Neural Image Codec (OmniImage-V5.5: End-to-End Unfrozen Microsoft PULSE-L + 64-Bank MetaPrior rANS).

ONE generalized end-to-end neural image codec for ALL images (photos, screenshots, documents,
charts, UI, artwork) with ZERO legacy V4 models, ZERO hand-coded edge-case detectors, and ZERO
lossless fallbacks. Decoder runs pure System 1 (`17.74M` PULSE-L, `refiner=None`, ZERO VLM!).
"""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any

try:
    importlib.import_module("pillow_avif")
except ImportError:
    pass
import numpy as np
import torch
from PIL import Image

from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.metrics import get_device
from omnicodec.neural._pg_fast import same_device
from omnicodec.neural.image_v5_pulse_roi import MAGIC_IMG5, OmniImageV5PulseROI, ensure_pulse_importable

_V5_IMG_CACHE: dict[str, Any] = {
    "path": None, "mtime": 0.0, "sha8": "", "model": None, "is_e2e": False, "e2e_tag": "v5.5",
}


def _find_image_v5_bundle() -> Path | None:
    for r in (
        Path("models/omni_image_v5_pulse"),
        Path(__file__).resolve().parents[2] / "models/omni_image_v5_pulse",
    ):
        if (r / "model.pt").exists() and (r / "entropy_control_int.pt").exists():
            return r
    return None


def _detect_e2e_tag(flag_path: Path) -> str:
    if not flag_path.exists():
        return "v5.3"
    txt = flag_path.read_text(encoding="utf-8", errors="ignore").lower()
    if "v5.5" in txt or "v55" in txt:
        return "v5.5"
    if "v5.4" in txt or "v54" in txt:
        return "v5.4"
    return "v5.3"


def _file_sha8(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:8]


def _load_v5_image_codec(target_device: Any | None = None) -> tuple[OmniImageV5PulseROI | None, str]:
    bdir = _find_image_v5_bundle()
    if bdir is None:
        return None, ""
    mt = (bdir / "model.pt").stat().st_mtime
    dev = target_device if target_device is not None else get_device()
    if _V5_IMG_CACHE["path"] != str(bdir) or _V5_IMG_CACHE["mtime"] != mt:
        try:
            ensure_pulse_importable()
            from codec.checkpoint import load_model

            pulse = load_model(bdir, device=dev, entropy=True)
            is_e2e = (bdir / "e2e_human.flag").exists()
            e2e_tag = _detect_e2e_tag(bdir / "e2e_human.flag") if is_e2e else "v5.3"
            m = OmniImageV5PulseROI(pulse, refiner=None).to(dev).eval()
            _V5_IMG_CACHE.update(
                {"path": str(bdir), "mtime": mt, "sha8": _file_sha8(bdir / "model.pt"), "model": m, "is_e2e": is_e2e, "e2e_tag": e2e_tag}
            )
        except FileNotFoundError:
            return None, ""
    elif _V5_IMG_CACHE["model"] is not None:
        m = _V5_IMG_CACHE["model"]
        if not same_device(next(m.parameters()).device, dev):
            m.to(dev)
            if hasattr(m.pulse, "entropy_model") and hasattr(m.pulse.entropy_model, "masks"):
                m.pulse.entropy_model.masks.clear()
    return _V5_IMG_CACHE["model"], str(_V5_IMG_CACHE["sha8"])


def _quality_to_pulse_qp(q: int, w: int = 0, h: int = 0) -> int:
    """Smoothly map continuous quality knob (1..100) across all 8 PULSE-L QPs (0..7)
    with viewing-acuity scaling (q=1..12 always exposes raw qp=0/1 extreme squeeze)."""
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


def clear_image_codec_cache() -> None:
    _V5_IMG_CACHE.update({"path": None, "mtime": 0.0, "sha8": "", "model": None, "is_e2e": False, "e2e_tag": "v5.5"})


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
    """Encode ANY image via ONE generalized OmniImage-V5.5 neural codec (Microsoft PULSE-L + 64-Bank MetaPrior rANS)."""
    _ = (target_kb, engine, prompt, enable_roi, fast_video_keyframe)
    icc_blob = image.info.get("icc_profile")
    gm_blob = image.info.get("hdr_gainmap")
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    q = max(1, min(100, int(quality)))
    ef = edge_flags or {}

    v5, v5_sha8 = _load_v5_image_codec()
    if v5 is None:
        raise RuntimeError(
            "Missing models/omni_image_v5_pulse bundle required for OmniImage-V5.5 encoding (zero silent fallback)."
        )
    pqp = _quality_to_pulse_qp(q, orig_w, orig_h)
    bitstream, v5_meta = v5.compress_rgb_u8(np.asarray(rgb, dtype=np.uint8), qp=pqp, use_roi=False, return_recon_f01=return_recon)
    rec_f01 = v5_meta.pop("recon_f01", None)
    if return_recon:
        rec_u8 = (rec_f01.mul(255.0).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy() if rec_f01 is not None else v5.decompress_rgb_u8(bitstream))
        rec = Image.fromarray(rec_u8, mode="RGB")
    else:
        rec = None
    is_e2e = bool(_V5_IMG_CACHE.get("is_e2e"))
    e2e_tag = str(_V5_IMG_CACHE.get("e2e_tag", "v5.5"))
    header = OmniHeader(
        route=OmniRoute.IMAGE_PHOTO,
        quality=q,
        width=orig_w,
        height=orig_h,
        original_size_bytes=original_size_bytes,
        original_format=original_format,
        model_id=f"omni-image-{e2e_tag}-e2e-pulse-rans" if is_e2e else "omni-image-v5.5-e2e-pulse-rans",
        extra={
            "engine": "omni-image-v5",
            "actual_engine": (
                f"OmniImage-{e2e_tag.upper()} (End-to-End Unfrozen Microsoft PULSE-L + 64-Bank MetaPrior, C++ MLCodec rANS)"
                if is_e2e
                else "OmniImage-V5.5 (Microsoft PULSE-L + 64-Bank MetaPrior, C++ MLCodec rANS)"
            ),
            "pure_neural_v5": True,
            "model_sha8": v5_sha8,
            "pulse_qp": pqp,
            **v5_meta,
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
    """Decode any OmniImage-V5.5 (`OI5P`) `.omni` container (ZERO VLM required on decode!)."""
    _ = engine_override
    bitstream = container.get_chunk(ChunkType.BASE_SCAFFOLD)
    if bitstream is None:
        raise ValueError("Missing BASE_SCAFFOLD neural bitstream in .omni container")
    if bitstream[:4] != MAGIC_IMG5:
        raise ValueError("Unsupported legacy image stream; re-compress with OmniImage-V5.5 (OI5P).")
    v5_dec, _ = _load_v5_image_codec()
    if v5_dec is None:
        raise RuntimeError("Missing models/omni_image_v5_pulse bundle required to decode OI5P image.")
    img = Image.fromarray(v5_dec.decompress_rgb_u8(bitstream), mode="RGB")
    icc_blob = container.get_chunk(ChunkType.ICC_PROFILE)
    if icc_blob:
        img.info["icc_profile"] = icc_blob
    if container.header.extra.get("has_hdr_gainmap"):
        gm_blob = container.get_chunk(ChunkType.EXTRA_BLOB)
        if gm_blob:
            img.info["hdr_gainmap"] = gm_blob
    return img, img


def encode_video_keyframes_batch(
    frames_rgb: list[np.ndarray], quality: int = 32, r_pool: Any | None = None, *, quantize_u8: bool = False,
) -> tuple[list[bytes], torch.Tensor]:
    """Encode a batch of equal-sized video keyframes via OmniImage-V5.5 (unquantized FP32 rec for OVY5 zero-drift)."""
    _ = r_pool
    q = max(1, min(100, int(quality)))
    v5, v5_sha8 = _load_v5_image_codec()
    if v5 is None:
        raise RuntimeError("Missing models/omni_image_v5_pulse required for video keyframes.")
    fh, fw = int(frames_rgb[0].shape[0]), int(frames_rgb[0].shape[1])
    pqp = _quality_to_pulse_qp(q, fw, fh)
    e2e_tag = str(_V5_IMG_CACHE.get("e2e_tag", "v5.5")) if _V5_IMG_CACHE.get("is_e2e") else "v5.5"
    kf_model_id = f"omni-image-{e2e_tag}-e2e-pulse-rans"
    out_bytes, recs = [], []
    for fr in frames_rgb:
        eh, ew = int(fr.shape[0]), int(fr.shape[1])
        bs, v5m = v5.compress_rgb_u8(fr, qp=pqp, use_roi=False, return_recon_f01=True, exact_fp32=(not quantize_u8))
        rec_f01 = v5m.pop("recon_f01", None)
        if rec_f01 is None:
            rec_f01 = v5.decompress_rgb_float01(bs, exact_fp32=(not quantize_u8))
        if quantize_u8:
            recs.append(rec_f01.mul(255.0).round().clamp(0, 255).div(255.0).cpu())
        else:
            recs.append(rec_f01.cpu())
        c = OmniContainer(header=OmniHeader(
            route=OmniRoute.IMAGE_PHOTO, quality=q, width=ew, height=eh, model_id=kf_model_id,
            extra={"engine": "omni-image-v5", "pure_neural_v5": True, "model_sha8": v5_sha8, "tiled": False, "v5_e2e": True},
        ))
        c.add_chunk(ChunkType.BASE_SCAFFOLD, bs, compress=False)
        out_bytes.append(c.to_bytes())
    return out_bytes, torch.stack(recs, dim=0)


def decode_video_keyframes_batch(
    kf_omni_bytes: list[bytes], r_pool: Any | None = None, *, quantize_u8: bool = False,
) -> torch.Tensor:
    """Decode a batch of equal-sized video keyframes (unquantized FP32 for OVY5 zero-drift; uint8 for legacy v4)."""
    _ = r_pool
    ts = []
    if not quantize_u8:
        v5_dec, _ = _load_v5_image_codec()
        if v5_dec is None:
            raise RuntimeError("Missing models/omni_image_v5_pulse bundle required to decode OI5P keyframe.")
        for b in kf_omni_bytes:
            bs = OmniContainer.from_bytes(b).get_chunk(ChunkType.BASE_SCAFFOLD)
            if bs is None or bs[:4] != MAGIC_IMG5:
                raise ValueError("Unsupported legacy keyframe stream; expected OI5P.")
            ts.append(v5_dec.decompress_rgb_float01(bs, exact_fp32=True).cpu().unsqueeze(0))
        return torch.cat(ts, dim=0)
    for b in kf_omni_bytes:
        im, _ = decode_photo_image(OmniContainer.from_bytes(b))
        ts.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0))
    return torch.cat(ts, dim=0)
