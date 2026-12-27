"""OmniImage-V5.5 Production Wrapper: Unfrozen Microsoft Research Asia PULSE-L + C++ MLCodec rANS."""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omnicodec.neural._pg_fast import strict_fp32_cuda

MAGIC_IMG5 = b"OI5P"
PAD_MULT = 64


def ensure_pulse_importable(pulse_repo: str | Path = "/workspace/GenCodec/PULSE") -> None:
    import importlib, importlib.util, subprocess

    if importlib.util.find_spec("codec") is not None:
        return
    def _activate(cand: Path) -> bool:
        if not (cand / "codec").is_dir():
            return False
        p = str(cand.resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
        try:
            importlib.import_module("MLCodec_extensions_cpp")
            return True
        except Exception:
            if (cand / "setup.py").is_file():
                try:
                    subprocess.run(
                        [sys.executable, "setup.py", "build_ext", "--inplace"],
                        cwd=str(cand), check=True, capture_output=True, timeout=180,
                    )
                    importlib.invalidate_caches()
                except Exception:
                    pass
            return True

    for cand in (Path(pulse_repo), Path.home() / ".cache" / "omnicodec" / "GenCodec" / "PULSE"):
        if _activate(cand):
            return
    cache_root = Path.home() / ".cache" / "omnicodec" / "GenCodec"
    try:
        cache_root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", "https://github.com/microsoft/GenCodec.git", str(cache_root)],
            check=True, capture_output=True, timeout=60,
        )
        subprocess.run(["git", "-C", str(cache_root), "sparse-checkout", "set", "PULSE"], check=True, capture_output=True, timeout=30)
        _activate(cache_root / "PULSE")
    except Exception:
        pass


def pad_to_64(img: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Replicate-pad [B, 3, H, W] to multiples of 64 (never mode='reflect')."""
    _, _, h, w = img.shape
    ph = (PAD_MULT - h % PAD_MULT) % PAD_MULT
    pw = (PAD_MULT - w % PAD_MULT) % PAD_MULT
    if ph or pw:
        img = F.pad(img, (0, pw, 0, ph), mode="replicate")
    return img, h, w


class OmniImageV5PulseROI(nn.Module):
    """Microsoft Research Asia PULSE-L Perceptual wrapper (`refiner=None` in production V5.4)."""

    def __init__(self, pulse_model: nn.Module, roi_net: nn.Module | None = None, refiner: nn.Module | None = None) -> None:
        super().__init__()
        self.pulse = pulse_model
        self.roi_net = roi_net
        self.refiner = refiner

    def forward_train(
        self, img01: torch.Tensor, qp: torch.Tensor | int, use_roi: bool = False
    ) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
        """Differentiable forward pass on `[0, 1]` RGB images returning `(rec_m11, codec_res, g_map)`."""
        bsz, _, h, w = img01.shape
        qp_idx = self.pulse._qp_index(qp, bsz, img01.device)
        q_scale = self.pulse._encoder_q_scale(qp_idx)
        y = self.pulse.encoder(img01, q_scale)
        g_map = torch.ones((bsz, 1, y.shape[2], y.shape[3]), device=img01.device, dtype=y.dtype)
        y_hat_roi, codec_res = self.pulse.entropy_model(y, num_pixels=h * w, qp=qp_idx)
        rec = self.pulse.decoder(y_hat_roi, qp_idx=qp_idx)
        return rec, codec_res, g_map

    @torch.no_grad()
    def compress_rgb_u8(self, rgb_u8: np.ndarray, qp: int = 1, use_roi: bool = False, *, return_recon_f01: bool = False, exact_fp32: bool = False) -> tuple[bytes, dict[str, Any]]:
        """Encode uint8 `[H, W, 3]` RGB image -> `.omni` V5 image payload (optional zero-rANS-decode recon)."""
        self.eval()
        dev = next(self.pulse.parameters()).device
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        x01 = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
        x_pad, orig_h, orig_w = pad_to_64(x01)
        qp_idx = self.pulse._qp_index(int(qp), 1, dev)
        q_scale = self.pulse._encoder_q_scale(qp_idx).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            y_enc = self.pulse.encoder(x_pad.float(), q_scale)
        with strict_fp32_cuda(dev.type == "cuda"):
            res = self.pulse.entropy_model.compress(y_enc.float(), qp=qp_idx)
        stream = res["stream"] if isinstance(res, dict) else res.stream
        z_sh = res["z_shape"] if isinstance(res, dict) else res.z_shape
        y_sh = res["y_shape"] if isinstance(res, dict) else res.y_shape
        cz, zh, zw = (int(z_sh[1]), int(z_sh[2]), int(z_sh[3])) if len(z_sh) == 4 else (0, int(z_sh[0]), int(z_sh[1]))
        cy, yh, yw = (int(y_sh[1]), int(y_sh[2]), int(y_sh[3])) if len(y_sh) == 4 else (0, int(y_sh[0]), int(y_sh[1]))
        hdr = struct.pack("<4sBBHHHHHHHHII", MAGIC_IMG5, 0, int(qp), orig_h, orig_w, cz, zh, zw, cy, yh, yw, 0, len(stream))
        payload = hdr + stream
        meta: dict[str, Any] = {"bpp": len(payload) * 8.0 / (orig_h * orig_w), "roi_bytes": 0, "used_roi": False}
        if return_recon_f01 and isinstance(res, dict) and res.get("y_hat_local") is not None:
            if exact_fp32:
                with strict_fp32_cuda(dev.type == "cuda"):
                    rec = self.pulse.decode(res["y_hat_local"].float(), qp=int(qp))[:, :, :orig_h, :orig_w]
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    rec = self.pulse.decode(res["y_hat_local"], qp=int(qp))[:, :, :orig_h, :orig_w]
            rec01 = ((rec.float().clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
            if self.refiner is not None:
                rec01 = self.refiner(rec01, qp_norm=float(qp) / 7.0).clamp(0.0, 1.0)
            meta["recon_f01"] = rec01[0].contiguous()
        return payload, meta

    @torch.no_grad()
    def decompress_rgb_float01(
        self, payload: bytes, *, use_refiner: bool = True, y_scale: float | None = None, exact_fp32: bool = False
    ) -> torch.Tensor:
        """Decode `.omni` V5 payload -> `[3, H, W]` RGB tensor in `[0, 1]` (strict FP32 rANS; FP32 decoder when `exact_fp32`)."""
        self.eval()
        magic, _flags, qp, orig_h, orig_w, cz, zh, zw, cy, yh, yw, r_len, s_len = struct.unpack("<4sBBHHHHHHHHII", payload[:30])
        assert magic == MAGIC_IMG5, f"Bad OmniImage-V5 magic: {magic!r}"
        stream = payload[30 + r_len : 30 + r_len + s_len]
        z_shape = (1, cz, zh, zw) if cz > 0 else (zh, zw)
        y_shape = (1, cy, yh, yw) if cy > 0 else (yh, yw)
        dev = next(self.pulse.parameters()).device
        use_bf16 = (not exact_fp32) and dev.type == "cuda" and torch.cuda.is_bf16_supported()
        with strict_fp32_cuda(dev.type == "cuda"):
            y_hat = self.pulse.decompress(stream, z_shape, y_shape, qp=int(qp))
            if exact_fp32:
                rec = self.pulse.decode(y_hat.float(), qp=int(qp))[:, :, :orig_h, :orig_w]
                rec01 = ((rec.float().clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
                if use_refiner and self.refiner is not None:
                    rec01 = self.refiner(rec01, qp_norm=float(qp) / 7.0, y_scale=y_scale).clamp(0.0, 1.0)
                return rec01[0].float().contiguous()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            rec = self.pulse.decode(y_hat, qp=int(qp))[:, :, :orig_h, :orig_w]
            rec01 = ((rec.float().clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
            if use_refiner and self.refiner is not None:
                rec01 = self.refiner(rec01, qp_norm=float(qp) / 7.0, y_scale=y_scale).clamp(0.0, 1.0)
        return rec01[0].float().contiguous()

    @torch.no_grad()
    def decompress_rgb_u8(self, payload: bytes, *, use_refiner: bool = True, y_scale: float | None = None) -> np.ndarray:
        """Decode `.omni` V5 payload -> uint8 `[H, W, 3]` RGB image."""
        rec01 = self.decompress_rgb_float01(payload, use_refiner=use_refiner, y_scale=y_scale)
        u8 = (rec01 * 255.0).round().clamp(0, 255).byte()
        return u8.permute(1, 2, 0).cpu().numpy()
