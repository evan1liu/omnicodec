"""OmniCodec-N1: Pure End-to-End Foveated Variable-Rate Neural Image Codec.

ZERO classical image codecs (no JPEG, no AVIF, no PNG) anywhere in the pipeline:
  Raw RGB + Saliency Mask -> OmniNeuralEncoder (16x) -> Continuous Gain Unit
  -> Hyperprior (64x) -> Bit-Exact Rust rANS Bitstream (.omni)
  -> Dual Decoders sharing the exact same bitstream:
       1. OmniFastStudentDecoder (~10 MB, ONNX-exportable, instant CPU/WebGPU)
       2. OmniDiffDecoder (1-Step LoRA SD-Turbo Diffusion, extreme 0.01-0.06 bpp)
"""

from __future__ import annotations

import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from omnicodec.neural.entropy import FactorizedPrior, GaussianConditional


@dataclass
class OmniCodecN1Config:
    in_channels: int = 4  # [R, G, B, saliency_mask]
    base_channels: int = 64
    latent_channels: int = 96
    hyper_channels: int = 64
    num_gain_levels: int = 8  # Continuous interpolation across quality 1..100


class ResConvNeXtBlock(nn.Module):
    """Lightweight modern residual block with depthwise 5x5 receptive field + GroupNorm."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels)
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(channels * 2, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.norm(h)
        h = self.pw2(self.act(self.pw1(h)))
        return x + h


class SpatialAttentionBlock(nn.Module):
    """Lightweight residual channel+spatial attention at 1/16 latent resolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        mid = max(16, channels // 2)
        self.trunk = nn.Sequential(
            ResConvNeXtBlock(channels),
            ResConvNeXtBlock(channels),
        )
        self.mask = nn.Sequential(
            nn.Conv2d(channels, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid),
            nn.GELU(),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.trunk(x) * self.mask(x)


class ContinuousGainUnit(nn.Module):
    """Cui et al. Asymmetric Gain Unit enabling continuous variable-rate coding in ONE model."""

    def __init__(self, channels: int, num_levels: int = 8) -> None:
        super().__init__()
        self.num_levels = num_levels
        # Initialize smoothly spanning 0.35x (extreme low bitrate) -> 2.4x (high quality)
        init_vals = torch.linspace(0.35, 2.40, num_levels).unsqueeze(1).repeat(1, channels)
        self.gains = nn.Parameter(init_vals)

    def get_gain(self, quality_01: torch.Tensor) -> torch.Tensor:
        """Interpolate channel gain vector smoothly for any quality_01 in [0, 1]."""
        q = quality_01.clamp(0.0, 1.0) * (self.num_levels - 1)
        idx0 = torch.floor(q).long().clamp(0, self.num_levels - 2)
        idx1 = idx0 + 1
        frac = (q - idx0.float()).view(-1, 1)
        g0 = self.gains[idx0]
        g1 = self.gains[idx1]
        g = (1.0 - frac) * g0 + frac * g1
        return F.softplus(g).clamp(min=0.05).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)


class OmniNeuralEncoder(nn.Module):
    """Analysis transform g_a: 4xHxW [RGB + Saliency] -> 96 x (H/16) x (W/16)."""

    def __init__(self, cfg: OmniCodecN1Config) -> None:
        super().__init__()
        c = cfg.base_channels
        self.net = nn.Sequential(
            nn.Conv2d(cfg.in_channels, c, kernel_size=5, stride=2, padding=2),
            ResConvNeXtBlock(c),
            nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1),
            ResConvNeXtBlock(c * 2),
            nn.Conv2d(c * 2, c * 3, kernel_size=3, stride=2, padding=1),
            ResConvNeXtBlock(c * 3),
            ResConvNeXtBlock(c * 3),
            nn.Conv2d(c * 3, cfg.latent_channels, kernel_size=3, stride=2, padding=1),
            SpatialAttentionBlock(cfg.latent_channels),
        )

    def forward(self, x_with_sal: torch.Tensor) -> torch.Tensor:
        return self.net(x_with_sal)


class OmniHyperEncoder(nn.Module):
    """Hyper-analysis transform h_a: 96 x (H/16) x (W/16) -> 64 x (H/64) x (W/64)."""

    def __init__(self, cfg: OmniCodecN1Config) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cfg.latent_channels, cfg.latent_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(cfg.latent_channels, cfg.latent_channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(cfg.latent_channels, cfg.hyper_channels, kernel_size=3, stride=2, padding=1),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return self.net(y)


class OmniHyperDecoder(nn.Module):
    """Hyper-synthesis transform h_s: z_hat -> per-element Gaussian (mu, sigma)."""

    def __init__(self, cfg: OmniCodecN1Config) -> None:
        super().__init__()
        lc = cfg.latent_channels
        self.net = nn.Sequential(
            nn.ConvTranspose2d(cfg.hyper_channels, lc, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(lc, lc * 2, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(lc * 2, lc * 2, kernel_size=3, padding=1),
        )
        self.lc = lc

    def forward(self, z_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        params = self.net(z_hat)
        mu, raw_scale = torch.split(params, self.lc, dim=1)
        sigma = F.softplus(raw_scale) + 0.11
        return mu, sigma


class OmniFastStudentDecoder(nn.Module):
    """Level 3 Distilled Edge/Browser Decoder (~10 MB FP16, ONNX-exportable).

    Maps quantized neural latent y_hat (96 x H/16 x W/16) directly to RGB [-1, 1]
    in a single fast forward pass (<25ms on Apple M3, <5ms on CUDA).
    """

    def __init__(self, cfg: OmniCodecN1Config) -> None:
        super().__init__()
        c = cfg.base_channels
        self.net = nn.Sequential(
            SpatialAttentionBlock(cfg.latent_channels),
            nn.Conv2d(cfg.latent_channels, c * 3 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),  # /8
            ResConvNeXtBlock(c * 3),
            ResConvNeXtBlock(c * 3),
            nn.Conv2d(c * 3, c * 2 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),  # /4
            ResConvNeXtBlock(c * 2),
            nn.Conv2d(c * 2, c * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),  # /2
            ResConvNeXtBlock(c),
            nn.Conv2d(c, 3 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),  # 1x RGB
            nn.Tanh(),
        )

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        return self.net(y_hat)


class OmniCodecN1(nn.Module):
    """Complete pure-neural image codec with real rANS coding & continuous variable rate."""

    def __init__(self, cfg: OmniCodecN1Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or OmniCodecN1Config()
        self.g_a = OmniNeuralEncoder(self.cfg)
        self.enc_gain = ContinuousGainUnit(self.cfg.latent_channels, self.cfg.num_gain_levels)
        self.dec_gain = ContinuousGainUnit(self.cfg.latent_channels, self.cfg.num_gain_levels)
        self.h_a = OmniHyperEncoder(self.cfg)
        self.h_s = OmniHyperDecoder(self.cfg)
        self.z_prior = FactorizedPrior(self.cfg.hyper_channels)
        self.y_cond = GaussianConditional()
        self.g_s_fast = OmniFastStudentDecoder(self.cfg)

    def forward(
        self,
        x: torch.Tensor,
        saliency: torch.Tensor | None = None,
        quality_01: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """End-to-end differentiable forward pass for Stage 1 / Stage 3 training."""
        bsz, _, h, w = x.shape
        if saliency is None:
            saliency = torch.zeros((bsz, 1, h, w), device=x.device, dtype=x.dtype)
        if quality_01 is None:
            quality_01 = torch.full((bsz,), 0.5, device=x.device, dtype=torch.float32)

        x_in = torch.cat([x, saliency], dim=1)
        y = self.g_a(x_in)
        y_scaled = y * self.enc_gain.get_gain(quality_01)

        z = self.h_a(y_scaled)
        z_hat, z_lik = self.z_prior(z)
        mu, sigma = self.h_s(z_hat)
        y_hat_scaled, y_lik = self.y_cond(y_scaled, mu, sigma)

        y_hat = y_hat_scaled / self.dec_gain.get_gain(quality_01)
        x_hat = self.g_s_fast(y_hat)

        num_pixels = float(h * w)
        bpp_y = (-torch.log2(y_lik)).sum(dim=(1, 2, 3)) / num_pixels
        bpp_z = (-torch.log2(z_lik)).sum(dim=(1, 2, 3)) / num_pixels
        bpp = bpp_y + bpp_z

        return {
            "x_hat": x_hat,
            "y_hat": y_hat,
            "bpp": bpp,
            "bpp_y": bpp_y,
            "bpp_z": bpp_z,
        }

    @staticmethod
    def _pad_to_64(t: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        _, _, h, w = t.shape
        pad_h = (64 - (h % 64)) % 64
        pad_w = (64 - (w % 64)) % 64
        if pad_h or pad_w:
            t = F.pad(t, (0, pad_w, 0, pad_h), mode="replicate")
        return t, h, w

    @torch.no_grad()
    def compress_tensor(
        self,
        x: torch.Tensor,
        saliency: torch.Tensor | None = None,
        quality: int = 50,
    ) -> tuple[bytes, dict[str, Any]]:
        """Encode RGB tensor [-1, 1] into a compact bit-exact rANS neural bitstream."""
        self.eval()
        x_pad, orig_h, orig_w = self._pad_to_64(x)
        _, _, ph, pw = x_pad.shape
        if saliency is None:
            sal_pad = torch.zeros((1, 1, ph, pw), device=x.device, dtype=x.dtype)
        else:
            sal_pad, _, _ = self._pad_to_64(saliency)

        q01 = torch.tensor([max(1, min(100, quality)) / 100.0], device=x.device, dtype=torch.float32)

        y = self.g_a(torch.cat([x_pad, sal_pad], dim=1))
        y_scaled = y * self.enc_gain.get_gain(q01)
        z = self.h_a(y_scaled)

        z_bytes, z_hat = self.z_prior.compress(z)
        mu, sigma = self.h_s(z_hat)
        y_bytes, _y_hat_scaled = self.y_cond.compress(y_scaled, mu, sigma)

        # Pack minimal binary bitstream: (orig_h, orig_w, quality, len(z_bytes), len(y_bytes)) + z_bytes + y_bytes
        header = struct.pack(">HHBII", orig_h, orig_w, int(quality), len(z_bytes), len(y_bytes))
        bitstream = header + z_bytes + y_bytes
        meta = {
            "orig_h": orig_h,
            "orig_w": orig_w,
            "z_bytes": len(z_bytes),
            "y_bytes": len(y_bytes),
            "total_neural_bytes": len(bitstream),
            "bpp": round((len(bitstream) * 8.0) / float(orig_h * orig_w), 4),
        }
        return bitstream, meta

    @torch.no_grad()
    def decompress_latents(self, bitstream: bytes, device: torch.device) -> tuple[torch.Tensor, int, int]:
        """Bit-exact rANS decode of bitstream -> continuous latent tensor y_hat."""
        self.eval()
        orig_h, orig_w, quality, z_len, y_len = struct.unpack(">HHBII", bitstream[:13])
        z_bytes = bitstream[13 : 13 + z_len]
        y_bytes = bitstream[13 + z_len : 13 + z_len + y_len]

        ph = orig_h + (64 - (orig_h % 64)) % 64
        pw = orig_w + (64 - (orig_w % 64)) % 64
        zh, zw = ph // 64, pw // 64

        q01 = torch.tensor([quality / 100.0], device=device, dtype=torch.float32)
        z_hat = self.z_prior.decompress(z_bytes, (zh, zw), device=device)
        mu, sigma = self.h_s(z_hat)
        y_hat_scaled = self.y_cond.decompress(y_bytes, mu, sigma)
        y_hat = y_hat_scaled / self.dec_gain.get_gain(q01)
        return y_hat, orig_h, orig_w

    @torch.no_grad()
    def decompress_tensor_fast(self, bitstream: bytes, device: torch.device) -> torch.Tensor:
        """Decode bitstream directly to RGB [-1, 1] using the lightweight fast student decoder."""
        y_hat, orig_h, orig_w = self.decompress_latents(bitstream, device=device)
        x_hat = self.g_s_fast(y_hat)
        return x_hat[:, :, :orig_h, :orig_w]

    def save_checkpoint(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.cfg),
                "state_dict": self.state_dict(),
            },
            p,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: torch.device | str = "cpu") -> "OmniCodecN1":
        ckpt = torch.load(path, map_location=device, weights_only=True)
        cfg = OmniCodecN1Config(**ckpt["config"])
        model = cls(cfg).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model

    def export_student_onnx(self, onnx_path: str | Path, sample_hw: tuple[int, int] = (512, 512)) -> Path:
        """Export the lightweight Level 3 student decoder to ONNX for browser/mobile/CPU."""
        out = Path(onnx_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.g_s_fast.eval()
        device = next(self.g_s_fast.parameters()).device
        lh, lw = max(4, sample_hw[0] // 16), max(4, sample_hw[1] // 16)
        dummy = torch.randn(1, self.cfg.latent_channels, lh, lw, device=device)
        torch.onnx.export(
            self.g_s_fast,
            dummy,
            str(out),
            input_names=["y_hat"],
            output_names=["rgb"],
            dynamic_axes={"y_hat": {0: "batch", 2: "lh", 3: "lw"}, "rgb": {0: "batch", 2: "h", 3: "w"}},
            opset_version=17,
        )
        return out


def pil_to_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = t[0].detach().float().cpu().clamp(-1.0, 1.0).permute(1, 2, 0).numpy()
    arr = np.clip(np.round((arr + 1.0) * 127.5), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")
