"""Pluggable Neural Restoration Backbones for OmniCodec Photo & Video routes.

Supports three production-grade neural restoration engines:
  1. `swin2sr` (48 MB, default): caidas/swin2SR-compressed-sr-x4-48 —
     specifically trained for 4x super-resolution of compressed images.
     Fast, deterministic, zero hallucination, works on M3 MPS / CUDA / CPU.
  2. `sd-turbo` (~1.5 GB): stabilityai/sd-turbo 1-step generative diffusion
     with Wavelet Low-Frequency Color Lock + optional custom Compression-Aware LoRA.
     Best for extreme 40x-150x photorealistic texture synthesis.
  3. `hybrid`: Swin2SR 4x structural restoration -> 1-step SD-Turbo micro-texture
     refinement + Wavelet Color Lock.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from omnicodec.metrics import get_device

SWIN2SR_MODEL_ID = "caidas/swin2SR-compressed-sr-x4-48"
SD_TURBO_MODEL_ID = "stabilityai/sd-turbo"


def wavelet_color_lock(restored: Image.Image, reference: Image.Image, sigma: float = 12.0) -> Image.Image:
    """Lock low-frequency colors & illumination to the reference scaffold while
    preserving crisp high-frequency micro-textures synthesized by diffusion.
    """
    r_arr = np.asarray(restored.convert("RGB"), dtype=np.float32)
    ref_resized = reference.convert("RGB").resize(restored.size, Image.Resampling.BICUBIC)
    ref_arr = np.asarray(ref_resized, dtype=np.float32)

    k = max(3, int(round(sigma * 4)) | 1)
    r_low = cv2.GaussianBlur(r_arr, (k, k), sigma)
    ref_low = cv2.GaussianBlur(ref_arr, (k, k), sigma)

    # High-freq from diffusion + low-freq from exact structural scaffold
    fused = (r_arr - r_low) + ref_low
    return Image.fromarray(np.clip(np.round(fused), 0, 255).astype(np.uint8), mode="RGB")


@lru_cache(maxsize=1)
def _load_swin2sr() -> tuple[Any, Any, torch.device]:
    from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor

    device = get_device()
    processor = Swin2SRImageProcessor.from_pretrained(SWIN2SR_MODEL_ID)
    model = Swin2SRForImageSuperResolution.from_pretrained(SWIN2SR_MODEL_ID)
    model.to(device)
    model.eval()
    return processor, model, device


@torch.no_grad()
def _run_swin2sr_single(img: Image.Image, processor: Any, model: Any, device: torch.device) -> Image.Image:
    inputs = processor(img.convert("RGB"), return_tensors="pt").to(device)
    outputs = model(**inputs)
    out = outputs.reconstruction.data.squeeze().float().cpu().clamp_(0.0, 1.0).numpy()
    out = np.transpose(out, (1, 2, 0))
    # Swin2SR pads internally to multiples of window size; crop back to exact 4x
    ew, eh = img.width * 4, img.height * 4
    out = out[:eh, :ew, :]
    return Image.fromarray((out * 255.0).round().astype(np.uint8), mode="RGB")


def restore_with_swin2sr(
    scaffold: Image.Image,
    target_size: tuple[int, int],
    tile_size: int = 192,
    tile_overlap: int = 24,
) -> Image.Image:
    """Restore a downsampled compressed scaffold using tiled 4x Swin2SR."""
    processor, model, device = _load_swin2sr()
    rgb = scaffold.convert("RGB")
    w, h = rgb.size

    if max(w, h) <= tile_size:
        up = _run_swin2sr_single(rgb, processor, model, device)
    else:
        scale = 4
        out_canvas = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
        weight_canvas = np.zeros((h * scale, w * scale, 1), dtype=np.float32)

        step = max(32, tile_size - tile_overlap)
        xs = list(range(0, max(1, w - tile_size + 1), step))
        if not xs or xs[-1] + tile_size < w:
            xs.append(max(0, w - tile_size))
        ys = list(range(0, max(1, h - tile_size + 1), step))
        if not ys or ys[-1] + tile_size < h:
            ys.append(max(0, h - tile_size))

        for y0 in ys:
            for x0 in xs:
                x1 = min(w, x0 + tile_size)
                y1 = min(h, y0 + tile_size)
                tile = rgb.crop((x0, y0, x1, y1))
                tile_up = _run_swin2sr_single(tile, processor, model, device)
                arr = np.asarray(tile_up, dtype=np.float32)
                th, tw = arr.shape[:2]

                # Smooth feathering weight across overlap borders
                wy = np.ones(th, dtype=np.float32)
                wx = np.ones(tw, dtype=np.float32)
                ov = min(tile_overlap * scale, th // 4, tw // 4)
                if ov > 1:
                    ramp = np.linspace(0.05, 1.0, ov, dtype=np.float32)
                    if y0 > 0:
                        wy[:ov] = ramp
                    if y1 < h:
                        wy[-ov:] = ramp[::-1]
                    if x0 > 0:
                        wx[:ov] = ramp
                    if x1 < w:
                        wx[-ov:] = ramp[::-1]
                w2d = np.outer(wy, wx)[:, :, None]

                ox0, oy0 = x0 * scale, y0 * scale
                out_canvas[oy0 : oy0 + th, ox0 : ox0 + tw] += arr * w2d
                weight_canvas[oy0 : oy0 + th, ox0 : ox0 + tw] += w2d

        blended = out_canvas / np.maximum(weight_canvas, 1e-6)
        up = Image.fromarray(np.clip(np.round(blended), 0, 255).astype(np.uint8), mode="RGB")

    if up.size != target_size:
        up = up.resize(target_size, Image.Resampling.LANCZOS)
    return wavelet_color_lock(up, scaffold, sigma=10.0)


@lru_cache(maxsize=2)
def _load_sd_turbo(lora_path: str = "") -> tuple[Any, torch.device]:
    from diffusers import AutoPipelineForImage2Image

    device = get_device()
    dtype = torch.float16 if device.type in {"cuda", "mps"} else torch.float32
    pipe = AutoPipelineForImage2Image.from_pretrained(
        SD_TURBO_MODEL_ID,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
    )
    pipe.set_progress_bar_config(disable=True)
    if lora_path and Path(lora_path).exists():
        pipe.load_lora_weights(lora_path)
    pipe.to(device)
    # Keep VAE in float32 on MPS to avoid occasional NaN black images
    if device.type == "mps":
        pipe.vae.to(dtype=torch.float32)
    return pipe, device


def _find_custom_lora() -> str:
    candidates = [
        Path("models/omnicodec_lora"),
        Path.home() / ".cache" / "omnicodec" / "omnicodec_lora",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return ""


@torch.no_grad()
def restore_with_sd_turbo(
    scaffold: Image.Image,
    target_size: tuple[int, int],
    prompt: str = "",
    strength: float = 0.34,
    seed: int = 42,
    lora_path: str | None = None,
) -> Image.Image:
    """1-step generative diffusion restoration via SD-Turbo + Wavelet Color Lock.

    Produces photorealistic high-frequency micro-textures (foliage, fabric, skin,
    architecture) in a single UNet pass while locking macro color/structure to
    the scaffold.
    """
    resolved_lora = lora_path if lora_path is not None else _find_custom_lora()
    pipe, device = _load_sd_turbo(resolved_lora)

    tw, th = target_size
    # Keep diffusion working resolution <= 1024px (multiple of 8) for speed & VRAM
    max_work = 1024
    scale = min(1.0, max_work / float(max(tw, th)))
    ww = max(64, (int(round(tw * scale)) // 8) * 8)
    wh = max(64, (int(round(th * scale)) // 8) * 8)

    base_up = scaffold.convert("RGB").resize((ww, wh), Image.Resampling.LANCZOS)

    # SD-Turbo achieves 1 actual denoising step when num_inference_steps * strength >= 1
    steps = max(2, int(math.ceil(1.0 / max(0.15, strength))))
    full_prompt = (
        f"{prompt}, sharp natural photograph, fine realistic texture, high detail, crisp focus"
        if prompt
        else "sharp natural photograph, fine realistic texture, high detail, crisp focus"
    )

    gen_device = "cpu" if device.type == "mps" else device.type
    generator = torch.Generator(device=gen_device).manual_seed(seed)

    result = pipe(
        prompt=full_prompt,
        image=base_up,
        num_inference_steps=steps,
        strength=float(np.clip(strength, 0.18, 0.55)),
        guidance_scale=0.0,
        generator=generator,
    ).images[0]

    if result.size != target_size:
        result = result.resize(target_size, Image.Resampling.LANCZOS)

    # Lock low-frequency colors & illumination strictly to the structural scaffold
    return wavelet_color_lock(result, scaffold, sigma=14.0)


_LAST_RESTORER_USED: str = "unknown"


def get_last_restorer_used() -> str:
    return _LAST_RESTORER_USED


def restore_scaffold(
    scaffold: Image.Image,
    target_size: tuple[int, int],
    engine: str = "swin2sr",
    prompt: str = "",
    diffusion_strength: float = 0.30,
    seed: int = 42,
) -> Image.Image:
    """Dispatch real neural restoration to the requested engine. No fake fallbacks."""
    global _LAST_RESTORER_USED
    eng = engine.lower().strip()

    if eng == "swin2sr":
        _LAST_RESTORER_USED = "swin2sr"
        return restore_with_swin2sr(scaffold, target_size)
    if eng == "sd-turbo":
        _LAST_RESTORER_USED = "sd-turbo"
        return restore_with_sd_turbo(
            scaffold,
            target_size,
            prompt=prompt,
            strength=diffusion_strength,
            seed=seed,
        )
    if eng == "hybrid":
        _LAST_RESTORER_USED = "hybrid"
        sr = restore_with_swin2sr(scaffold, target_size)
        return restore_with_sd_turbo(
            sr,
            target_size,
            prompt=prompt,
            strength=min(0.28, diffusion_strength),
            seed=seed,
        )

    raise ValueError(f"Unknown neural restoration engine: {engine!r}. Use swin2sr|sd-turbo|hybrid.")
