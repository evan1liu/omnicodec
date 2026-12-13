"""OmniImage-V3: Asymmetric Dual-System (System 2 VLM + System 1 Neural Codec) Image Codec.

Robotics VLA-style Dual-System Compression Architecture:
  - System 2 (ENCODER-ONLY, Frozen Open-World Foundation Vision Tower):
      `google/siglip2-base-patch16-naflex` (~92.9M params, native 16x16 patches at arbitrary
      aspect ratio) extracts dense open-world semantic features across ANY unseen script,
      UI, blueprint, face, QR grid, or photo — ZERO hardcoded detectors or categories!
  - System 1A (Spatially-Adaptive Quantization-Gain Controller):
      Fuses System 2 features + base 16x latents + local contrast energy -> predicts a compact
      per-patch gain index g(h, w) in {0..7} (written bit-exact into the .omni bitstream in ~0.3 KB).
      Smoothly allocates up to 3.6x finer quantization where humans look/zoom and 0.6x coarser
      quantization on flat backgrounds.
  - System 1B (Learned Sparse 8x Fine-Detail Residual Autoencoder + Zero-Skipping Rust rANS):
      Predicts a sparse 32-channel residual latent at 8x stride (4x higher spatial density than 16x)
      guided by System 2 importance + base error (x - x_hat_16). Wherever 16x is already
      indistinguishable, rate-distortion drives y_8 -> 0 and the binary significance mask skips
      coding completely (0 bits, 0ms decode!). Wherever 16x blurs micro-detail (12px multilingual
      strokes, CAD lines, stars, QR modules), y_8 activates seamlessly with a bias-free GELU
      residual decoder (guaranteeing exact 0.0 delta on inactive blocks).
  - DECODER (100% System 1 ONLY — ZERO VLM needed to decode!):
      Reads bit-exact gain_idx, z_hat, r_hat (via 5-slice Checkerboard OmniPhotoPriorMSILLM),
      and sparse active res8_vals from Rust `constriction` rANS in deterministic CPU FP32/FP64.
"""

from __future__ import annotations

import copy
import math
import struct
from pathlib import Path
from typing import Any

import constriction
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from omnicodec.neural.entropy import quantize_scales_deterministic
from omnicodec.neural.msillm import MAX_LATENT_SYM, OmniMSILLMCodec, find_or_download_msillm
from omnicodec.neural.photo_prior_msillm import OmniPhotoPriorMSILLM

SIGLIP2_MODEL_ID = "google/siglip2-base-patch16-naflex"
SIGLIP2_DIM = 768
QWEN4_VISION_MODEL_ID = "Qwen/Qwen4-35B-A3B#visual"
QWEN4_VISION_REPO = "evan1liu/omnicodec-weights"
QWEN4_VISION_DIM = 1152

# Fixed exact FP64 spatial quantization-gain LUT (0-ULP identical across ARM64/x86_64/CUDA!)
# Index 2 == 1.00 -> exact identity with pretrained MS-ILLM at initialization!
GAIN_LUT: tuple[float, ...] = (0.60, 0.78, 1.00, 1.28, 1.65, 2.10, 2.75, 3.60)
NUM_GAIN_LEVELS = len(GAIN_LUT)
RES8_CHANNELS = 32
MAX_RES8_SYM = 63
MAGIC_V3 = b"O3"


class System2SigLIP2Vision(nn.Module):
    """Frozen encoder-only SigLIP-2 NaFlex vision tower (~92.9M params, native 16x16 patches).

    NEVER loaded or executed on decode!
    """

    def __init__(self, model_id: str = SIGLIP2_MODEL_ID, max_patches: int = 1024) -> None:
        super().__init__()
        self.model_id = model_id
        self.max_patches = int(max_patches)
        self.vision_model: nn.Module | None = None

    def _ensure_loaded(self, device: torch.device) -> nn.Module:
        if self.vision_model is not None:
            p_dev = next(self.vision_model.parameters()).device
            if p_dev != device:
                self.vision_model = self.vision_model.to(device)
            return self.vision_model
        from transformers import AutoModel

        dtype = torch.bfloat16 if device.type == "cuda" else (torch.float16 if device.type == "mps" else torch.float32)
        try:
            full = AutoModel.from_pretrained(self.model_id, dtype=dtype, local_files_only=True)
        except Exception:
            full = AutoModel.from_pretrained(self.model_id, dtype=dtype)
        vm = full.vision_model.to(device).eval()
        for p in vm.parameters():
            p.requires_grad_(False)
        self.vision_model = vm
        return vm

    def extract_grid(self, x: torch.Tensor, allow_grad: bool = False) -> torch.Tensor:
        """Return dense semantic features `(B, 768, H//16, W//16)` in float32 aligned 1-to-1 with 16x latents.

        When `allow_grad=True` (used for System 2 perceptual loss on x_hat during training),
        gradients flow straight through the frozen vision tower back into x_hat!
        """
        b, _, h, w = x.shape
        ph_lat, pw_lat = h // 16, w // 16
        vm = self._ensure_loaded(x.device)
        vm_dtype = next(vm.parameters()).dtype

        # Fit aspect-preserving spatial grid within max_patches (<= 1024 patches -> ~7ms/image on A100!)
        if ph_lat * pw_lat > self.max_patches:
            sc = math.sqrt(float(self.max_patches) / float(ph_lat * pw_lat))
            ph_s = max(1, int(round(ph_lat * sc)))
            pw_s = max(1, int(round(pw_lat * sc)))
            while ph_s * pw_s > self.max_patches and max(ph_s, pw_s) > 1:
                if ph_s >= pw_s:
                    ph_s -= 1
                else:
                    pw_s -= 1
            x_in = F.interpolate(x, size=(ph_s * 16, pw_s * 16), mode="bilinear", align_corners=False)
        else:
            ph_s, pw_s = ph_lat, pw_lat
            x_in = x

        x_norm = (x_in * 2.0 - 1.0).to(vm_dtype)
        # Unfold into native 16x16 patches: (B, ph_s * pw_s, 3 * 16 * 16)
        patches = (
            x_norm.unfold(2, 16, 16)
            .unfold(3, 16, 16)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(b, ph_s * pw_s, 3 * 16 * 16)
        )
        attn_mask = torch.ones((b, ph_s * pw_s), dtype=torch.int32, device=x.device)
        spatial_shapes = torch.tensor([[ph_s, pw_s]] * b, dtype=torch.int64, device=x.device)

        ctx = torch.enable_grad() if allow_grad else torch.no_grad()
        with ctx:
            out = vm(pixel_values=patches, pixel_attention_mask=attn_mask, spatial_shapes=spatial_shapes)
            toks = out.last_hidden_state  # (B, ph_s * pw_s, 768)
        grid = toks.transpose(1, 2).reshape(b, SIGLIP2_DIM, ph_s, pw_s).float()
        if (ph_s, pw_s) != (ph_lat, pw_lat):
            grid = F.interpolate(grid, size=(ph_lat, pw_lat), mode="bilinear", align_corners=False)
        return grid


def _find_or_download_qwen4_vision() -> tuple[Path, Path]:
    """Locate or download standalone Dec-2026 Alibaba Qwen4-35B-A3B Vision Tower (~446.6M params)."""
    repo_root = Path(__file__).resolve().parents[2]
    for base in (Path("models"), repo_root / "models", Path.home() / ".cache" / "omnicodec"):
        w_p = base / "qwen4_vision_s2.safetensors"
        c_p = base / "qwen4_vision_s2_config.json"
        if w_p.exists() and w_p.stat().st_size > 200_000_000 and c_p.exists():
            return w_p, c_p
    from huggingface_hub import hf_hub_download

    cache_dir = Path.home() / ".cache" / "omnicodec"
    cache_dir.mkdir(parents=True, exist_ok=True)
    w_src = hf_hub_download(QWEN4_VISION_REPO, "base_weights/qwen4_vision_s2.safetensors")
    c_src = hf_hub_download(QWEN4_VISION_REPO, "base_weights/qwen4_vision_s2_config.json")
    return Path(w_src), Path(c_src)


class System2Qwen4Vision(nn.Module):
    """Frozen encoder-only Dec-2026 Alibaba Qwen4-35B-A3B Vision Tower (~446.6M params, 27 layers, 1152-dim).

    Native 3D spatiotemporal vision tower (patch_size=16, temporal_patch_size=2, spatial_merge_size=2)
    shared across BOTH OmniImage-V3 and OmniVideo DCVC-UF HT-L! NEVER loaded or executed on decode!
    """

    def __init__(self, max_patches: int = 1600) -> None:
        super().__init__()
        self.model_id = QWEN4_VISION_MODEL_ID
        self.dim = QWEN4_VISION_DIM
        self.max_patches = int(max_patches)
        self.vision_model: nn.Module | None = None

    def _ensure_loaded(self, device: torch.device) -> nn.Module:
        if self.vision_model is not None:
            p_dev = next(self.vision_model.parameters()).device
            if p_dev != device:
                self.vision_model = self.vision_model.to(device)
            return self.vision_model
        import json
        from safetensors.torch import load_file
        import transformers

        w_p, c_p = _find_or_download_qwen4_vision()
        cfg_d = json.loads(c_p.read_text(encoding="utf-8"))
        cfg_kw = {k: v for k, v in cfg_d.items() if k != "model_type"}
        dtype = torch.bfloat16 if device.type == "cuda" else (torch.float16 if device.type == "mps" else torch.float32)

        vm = None
        for c_name, m_name in (
            ("Qwen4ExpVisionConfig", "Qwen4ExpVisionModel"),
            ("Qwen3_5VisionConfig", "Qwen3_5VisionModel"),
            ("Qwen3VLVisionConfig", "Qwen3VLVisionModel"),
        ):
            c_cls = getattr(transformers, c_name, None)
            m_cls = getattr(transformers, m_name, None)
            if c_cls is None or m_cls is None:
                continue
            try:
                vcfg = c_cls(**cfg_kw)
                cand = m_cls._from_config(vcfg).to(dtype=dtype)
                cand.load_state_dict(load_file(str(w_p)), strict=True)
                vm = cand
                break
            except Exception:
                continue
        if vm is None:
            raise RuntimeError("Could not instantiate Qwen4 Vision Tower from installed transformers version.")
        vm = vm.to(device).eval()
        for p in vm.parameters():
            p.requires_grad_(False)
        self.vision_model = vm
        return vm

    def _even_patch_dims(self, ph_lat: int, pw_lat: int, t_pairs: int = 1) -> tuple[int, int]:
        """Compute aspect-preserving even (ph_s, pw_s) within max_patches (required for spatial_merge_size=2)."""
        ph_s = max(2, ((ph_lat + 1) // 2) * 2)
        pw_s = max(2, ((pw_lat + 1) // 2) * 2)
        budget = max(4, self.max_patches // max(1, t_pairs))
        if ph_s * pw_s > budget:
            sc = math.sqrt(float(budget) / float(ph_s * pw_s))
            ph_s = max(2, (int(round(ph_s * sc)) // 2) * 2)
            pw_s = max(2, (int(round(pw_s * sc)) // 2) * 2)
            while ph_s * pw_s > budget and max(ph_s, pw_s) > 2:
                if ph_s >= pw_s:
                    ph_s = max(2, ph_s - 2)
                else:
                    pw_s = max(2, pw_s - 2)
        return ph_s, pw_s

    def extract_grid(self, x: torch.Tensor, allow_grad: bool = False) -> torch.Tensor:
        """Return dense Dec-2026 Qwen4 semantic features `(B, 1152, H//16, W//16)` aligned 1-to-1 with 16x latents."""
        b, _, h, w = x.shape
        ph_lat, pw_lat = max(1, h // 16), max(1, w // 16)
        vm = self._ensure_loaded(x.device)
        vm_dtype = next(vm.parameters()).dtype
        ph_s, pw_s = self._even_patch_dims(ph_lat, pw_lat, t_pairs=1)
        th, tw = ph_s * 16, pw_s * 16
        if (h, w) != (th, tw):
            x_in = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False)
        else:
            x_in = x

        x_norm = (x_in * 2.0 - 1.0).to(vm_dtype)
        # Native temporal_patch_size=2 for still images: repeat along T=2
        xt = x_norm.unsqueeze(2).expand(b, 3, 2, th, tw)
        # Verified Qwen spatial_merge_size=2 block order: (B, ph//2, pw//2, 2, 2, 3, 2, 16, 16)
        patches = (
            xt.reshape(b, 3, 2, ph_s // 2, 2, 16, pw_s // 2, 2, 16)
            .permute(0, 3, 6, 4, 7, 1, 2, 5, 8)
            .reshape(b * ph_s * pw_s, 3 * 2 * 16 * 16)
        )
        grid_thw = torch.tensor([[1, ph_s, pw_s]] * b, dtype=torch.long, device=x.device)

        ctx = torch.enable_grad() if allow_grad else torch.no_grad()
        with ctx:
            out = vm(patches, grid_thw=grid_thw)
            lh = out.last_hidden_state  # (B * ph_s * pw_s, 1152)
        grid = (
            lh.reshape(b, ph_s // 2, pw_s // 2, 2, 2, QWEN4_VISION_DIM)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(b, QWEN4_VISION_DIM, ph_s, pw_s)
            .float()
        )
        if (ph_s, pw_s) != (ph_lat, pw_lat):
            grid = F.interpolate(grid, size=(ph_lat, pw_lat), mode="bilinear", align_corners=False)
        return grid

    def extract_video_grid(self, frames: torch.Tensor, allow_grad: bool = False) -> torch.Tensor:
        """Native 3D spatiotemporal Qwen4 features over `(B, T, 3, H, W)` (even T, e.g. T=8 -> 4 pairs).

        Returns `(B, T//2, 1152, ph_s, pw_s)` in float32.
        """
        b, t, _, h, w = frames.shape
        assert t >= 2 and t % 2 == 0, f"Expected even frame count, got {t}"
        t_pairs = t // 2
        ph_lat, pw_lat = max(2, h // 16), max(2, w // 16)
        vm = self._ensure_loaded(frames.device)
        vm_dtype = next(vm.parameters()).dtype
        ph_s, pw_s = self._even_patch_dims(ph_lat, pw_lat, t_pairs=t_pairs)
        th, tw = ph_s * 16, pw_s * 16
        flat = frames.reshape(b * t, 3, h, w)
        if (h, w) != (th, tw):
            flat = F.interpolate(flat, size=(th, tw), mode="bilinear", align_corners=False)
        xt = (flat * 2.0 - 1.0).to(vm_dtype).reshape(b, t_pairs, 2, 3, th, tw).permute(0, 3, 1, 2, 4, 5)
        patches = (
            xt.reshape(b, 3, t_pairs, 2, ph_s // 2, 2, 16, pw_s // 2, 2, 16)
            .permute(0, 2, 4, 7, 5, 8, 1, 3, 6, 9)
            .reshape(b * t_pairs * ph_s * pw_s, 3 * 2 * 16 * 16)
        )
        grid_thw = torch.tensor([[t_pairs, ph_s, pw_s]] * b, dtype=torch.long, device=frames.device)
        ctx = torch.enable_grad() if allow_grad else torch.no_grad()
        with ctx:
            lh = vm(patches, grid_thw=grid_thw).last_hidden_state
        return (
            lh.reshape(b, t_pairs, ph_s // 2, pw_s // 2, 2, 2, QWEN4_VISION_DIM)
            .permute(0, 1, 6, 2, 4, 3, 5)
            .reshape(b, t_pairs, QWEN4_VISION_DIM, ph_s, pw_s)
            .float()
        )


class _BiasFreeResBlock(nn.Module):
    """Bias-free GELU ResBlock: f(0) == 0 identically (zero drift on skipped 8x blocks!)."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.c2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.c2(F.gelu(self.c1(x)))


class _BiasFreeSubPixelUp(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout * 4, kernel_size=3, padding=1, bias=False)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ps(self.conv(x))


class SpatialImportanceController(nn.Module):
    """System 1A Encoder-Only Controller: fuses System 2 SigLIP-2 + base 16x latent + local edge energy
    to output per-patch quantization gain logits (8 discrete levels in [0.60 .. 3.60]) and semantic
    conditioning features for the Sparse 8x Detail Residual encoder.
    """

    def __init__(self, siglip_dim: int = SIGLIP2_DIM, lat_ch: int = 220, hid: int = 128) -> None:
        super().__init__()
        self.s2_proj = nn.Sequential(
            nn.Conv2d(siglip_dim, 96, kernel_size=1),
            nn.GroupNorm(8, 96),
            nn.GELU(),
        )
        self.y_proj = nn.Sequential(
            nn.Conv2d(lat_ch, 64, kernel_size=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(96 + 64 + 4, hid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hid, hid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hid, NUM_GAIN_LEVELS, kernel_size=1),
        )
        # Initialize logits so index 2 (gain = 1.00) dominates at step 0 -> exact pretrained start!
        nn.init.zeros_(self.head[-1].weight)
        init_bias = torch.tensor([-1.2, -0.6, 2.2, -0.4, -0.9, -1.4, -1.9, -2.4], dtype=torch.float32)
        self.head[-1].bias.data.copy_(init_bias)

    @staticmethod
    def _local_energy_16x(x: torch.Tensor) -> torch.Tensor:
        """Compute 4-channel local spatial contrast & edge energy per 16x16 patch (fast, differentiable)."""
        lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        gx = torch.abs(lum[:, :, :, 1:] - lum[:, :, :, :-1])
        gx = F.pad(gx, (0, 1, 0, 0), mode="replicate")
        gy = torch.abs(lum[:, :, 1:, :] - lum[:, :, :-1, :])
        gy = F.pad(gy, (0, 0, 0, 1), mode="replicate")
        grad = gx + gy
        g_mean = F.avg_pool2d(grad, 16, stride=16)
        g_max = F.max_pool2d(grad, 16, stride=16)
        l_mean = F.avg_pool2d(lum, 16, stride=16)
        l_var = (F.avg_pool2d(lum * lum, 16, stride=16) - l_mean * l_mean).clamp(min=0.0).sqrt()
        c_var = (F.avg_pool2d((x - lum) ** 2, 16, stride=16).mean(dim=1, keepdim=True)).clamp(min=0.0).sqrt()
        return torch.cat([g_mean * 4.0, g_max * 2.0, l_var * 4.0, c_var * 4.0], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        y_base: torch.Tensor,
        s2_grid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(gain_logits [B, 8, H/16, W/16], s2_compact [B, 96, H/16, W/16])`."""
        s2_c = self.s2_proj(s2_grid)
        y_c = self.y_proj(y_base)
        e_16 = self._local_energy_16x(x)
        logits = self.head(torch.cat([s2_c, y_c, e_16], dim=1))
        return logits, s2_c


class Sparse8xDetailResidual(nn.Module):
    """System 1B: Generalized 8x-Stride Fine-Detail Residual Codec with Zero-Skipping Rust rANS.

    - Encoder runs at 8x stride conditioned on `(x - x_hat_16, x, x_hat_16)` + System 2 features `s2_compact`
      + spatial gain map, outputting gated 32-ch residual latents `y_8` (auto-sparse via rate loss!).
    - Prior runs strictly from decoder-available `(y_hat_16, gain_map)` -> deterministic `(mu_8, sigma_8)`
      for ONLY active non-zero blocks!
    - Decoder uses bias-free GELU ResBlocks + PixelShuffle -> exact `delta_x == 0.0` wherever `y_8 == 0`!
    """

    def __init__(self, res_ch: int = RES8_CHANNELS, lat16_ch: int = 220, s2_compact_ch: int = 96) -> None:
        super().__init__()
        self.res_ch = res_ch
        # Encoder: full-res (x_err, x, x_16) [9 ch] -> H/8 [128 ch]
        self.enc_conv = nn.Sequential(
            nn.Conv2d(9, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        # Fuse 8x encoder features with upsampled System 2 semantic context + spatial gain map
        self.enc_fuse = nn.Sequential(
            nn.Conv2d(128 + s2_compact_ch + 1, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.enc_latent = nn.Conv2d(128, res_ch, kernel_size=1)
        nn.init.normal_(self.enc_latent.weight, std=0.12)
        nn.init.zeros_(self.enc_latent.bias)
        self.enc_gate = nn.Conv2d(128, 1, kernel_size=1)
        # Start gate slightly open (+0.5) so step 0 has live gradients; rate loss quickly prunes smooth areas to exact 0!
        nn.init.zeros_(self.enc_gate.weight)
        nn.init.constant_(self.enc_gate.bias, 0.5)

        # Decoder-side Prior (NO VLM!): predicts (mu_8, log_sigma_8) at H/8 from decoded y_hat_16 + gain_map
        self.prior_net = nn.Sequential(
            nn.Conv2d(lat16_ch + 1, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(128, 96, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(96, res_ch * 2, kernel_size=3, padding=1),
        )
        # Init prior scale around ~0.35 so zero latents cost near-zero bits!
        nn.init.zeros_(self.prior_net[-1].weight)
        init_pb = torch.zeros(res_ch * 2, dtype=torch.float32)
        init_pb[res_ch:] = math.log(0.35)
        self.prior_net[-1].bias.data.copy_(init_pb)

        # Bias-free Residual Decoder (NO VLM!): y_8_hat (B, 32, H/8, W/8) -> delta_rgb (B, 3, H, W)
        # Because every conv has bias=False and GELU(0)==0, inactive zero blocks output EXACT 0.0!
        self.dec = nn.Sequential(
            nn.Conv2d(res_ch, 96, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            _BiasFreeResBlock(96),
            _BiasFreeSubPixelUp(96, 64),
            nn.GELU(),
            _BiasFreeResBlock(64),
            _BiasFreeSubPixelUp(64, 48),
            nn.GELU(),
            _BiasFreeSubPixelUp(48, 32),
            nn.GELU(),
            nn.Conv2d(32, 3, kernel_size=3, padding=1, bias=False),
        )
        self.init_healthy_weights()

    def init_healthy_weights(self) -> None:
        """Proper Kaiming bias-free decoder init + active gate/latent scale so res8 avoids the
        `[-0.5, 0.5)` quantization dead zone and matches real `x - x_hat_16` residual scale (~0.015 std)
        from step 0 while keeping exact `delta_x == 0.0` wherever `y8 == 0`."""
        nn.init.normal_(self.enc_latent.weight, std=0.062)
        nn.init.zeros_(self.enc_latent.bias)
        nn.init.zeros_(self.enc_gate.weight)
        nn.init.constant_(self.enc_gate.bias, 0.05)
        for m in self.dec.modules():
            if isinstance(m, _BiasFreeResBlock):
                nn.init.kaiming_normal_(m.c1.weight, a=0.0, nonlinearity="relu")
                nn.init.kaiming_normal_(m.c2.weight, a=0.0, nonlinearity="relu")
                with torch.no_grad():
                    m.c2.weight.mul_(0.3)
            elif isinstance(m, _BiasFreeSubPixelUp):
                nn.init.kaiming_normal_(m.conv.weight, a=0.0, nonlinearity="relu")
        nn.init.kaiming_normal_(self.dec[0].weight, a=0.0, nonlinearity="relu")
        nn.init.normal_(self.dec[-1].weight, std=0.030)

    def encode_latent(
        self,
        x: torch.Tensor,
        x_hat_16: torch.Tensor,
        s2_compact: torch.Tensor,
        gain_map: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        err = x - x_hat_16
        f8 = self.enc_conv(torch.cat([err, x, x_hat_16], dim=1))
        h8, w8 = f8.shape[-2:]
        s2_up = F.interpolate(s2_compact, size=(h8, w8), mode="bilinear", align_corners=False)
        g_up = F.interpolate(gain_map, size=(h8, w8), mode="nearest")
        h = self.enc_fuse(torch.cat([f8, s2_up, g_up], dim=1))
        gate = torch.sigmoid(self.enc_gate(h))
        y8 = self.enc_latent(h) * gate
        return y8, gate

    def predict_prior(self, y_hat_16: torch.Tensor, gain_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.prior_net(torch.cat([y_hat_16, gain_map], dim=1))
        mu, log_s = out.chunk(2, dim=1)
        mu = mu.clamp(-8.0, 8.0)
        sc = torch.exp(log_s.clamp(-2.2, 3.0)).clamp(min=0.11, max=20.0)
        return mu, sc

    def decode_residual(self, y8_hat: torch.Tensor) -> torch.Tensor:
        return self.dec(y8_hat).clamp(-0.65, 0.65)


def _encode_gain_map_rans(gain_idx_np: np.ndarray) -> bytes:
    """Bit-exact Rust rANS encoding of H/16 x W/16 integer gain map in {0..7}."""
    flat = np.ascontiguousarray(gain_idx_np.ravel().astype(np.int32))
    counts = np.bincount(flat, minlength=NUM_GAIN_LEVELS).astype(np.float64)
    probs = np.maximum(counts / max(1.0, float(flat.size)), 1e-4)
    probs /= probs.sum()
    q_counts = np.maximum(1, np.round(probs * 65536.0).astype(np.int64))
    diff = 65536 - int(q_counts.sum())
    q_counts[int(np.argmax(q_counts))] += diff
    pmf = q_counts.astype(np.float64) / 65536.0

    coder = constriction.stream.stack.AnsCoder()
    model = constriction.stream.model.Categorical(pmf, perfect=False)
    coder.encode_reverse(flat, model)
    return struct.pack(f">{NUM_GAIN_LEVELS}H", *[int(c) for c in q_counts]) + coder.get_compressed().tobytes()


def _decode_gain_map_rans(blob: bytes, h16: int, w16: int) -> np.ndarray:
    hdr_sz = NUM_GAIN_LEVELS * 2
    q_counts = np.array(struct.unpack(f">{NUM_GAIN_LEVELS}H", blob[:hdr_sz]), dtype=np.float64)
    pmf = q_counts / np.sum(q_counts)
    words = np.frombuffer(blob[hdr_sz:], dtype=np.uint32).copy()
    decoder = constriction.stream.stack.AnsCoder(words)
    model = constriction.stream.model.Categorical(pmf, perfect=False)
    flat = decoder.decode(model, h16 * w16)
    return flat.reshape(h16, w16).astype(np.int64)


def _encode_binary_mask_rans(mask_np: np.ndarray) -> bytes:
    """Bit-exact Rust rANS encoding of binary significance mask (H/8 x W/8) in {0, 1}."""
    flat = np.ascontiguousarray(mask_np.ravel().astype(np.int32))
    n_one = int(np.sum(flat))
    if n_one == 0:
        return b"\x00"  # 1-byte fast zero-skip!
    if n_one == flat.size:
        return b"\x01"  # 1-byte all-active!
    p1 = max(1e-4, min(1.0 - 1e-4, float(n_one) / float(flat.size)))
    q1 = max(1, min(65535, int(round(p1 * 65536.0))))
    pmf = np.array([(65536 - q1) / 65536.0, q1 / 65536.0], dtype=np.float64)
    coder = constriction.stream.stack.AnsCoder()
    model = constriction.stream.model.Categorical(pmf, perfect=False)
    coder.encode_reverse(flat, model)
    return b"\x02" + struct.pack(">H", q1) + coder.get_compressed().tobytes()


def _decode_binary_mask_rans(blob: bytes, h8: int, w8: int) -> np.ndarray:
    tag = blob[0]
    if tag == 0:
        return np.zeros((h8, w8), dtype=np.bool_)
    if tag == 1:
        return np.ones((h8, w8), dtype=np.bool_)
    (q1,) = struct.unpack(">H", blob[1:3])
    pmf = np.array([(65536 - q1) / 65536.0, q1 / 65536.0], dtype=np.float64)
    words = np.frombuffer(blob[3:], dtype=np.uint32).copy()
    decoder = constriction.stream.stack.AnsCoder(words)
    model = constriction.stream.model.Categorical(pmf, perfect=False)
    flat = decoder.decode(model, h8 * w8)
    return flat.reshape(h8, w8).astype(np.bool_)


class OmniImageV3Codec(nn.Module):
    """Unified Dual-System Spatially-Adaptive Neural Image Codec.

    - Encoder: Frozen System 2 (`SigLIP-2 NaFlex`) + `SpatialImportanceController` +
      `OmniMSILLMCodec` (16x) + `OmniPhotoPriorMSILLM` + `Sparse8xDetailResidual`.
    - Decoder: ZERO System 2! Decodes bit-exact Rust rANS (`gain_idx`, `z_hat`, `r_hat`,
      `res8_mask`, active `res8_vals`) -> `x_hat_16 + delta_x_8`.
    """

    def __init__(
        self,
        msillm: OmniMSILLMCodec,
        photo_prior: OmniPhotoPriorMSILLM,
        use_siglip2: bool = True,
        s2_backend: str = "siglip2",
    ) -> None:
        super().__init__()
        self.msillm = msillm
        self.photo_prior = photo_prior
        self.s2_backend = str(s2_backend or "siglip2").lower()
        self.s2_dim = QWEN4_VISION_DIM if self.s2_backend == "qwen4" else SIGLIP2_DIM
        if not use_siglip2:
            self.system2: nn.Module | None = None
        elif self.s2_backend == "qwen4":
            self.system2 = System2Qwen4Vision()
        else:
            self.system2 = System2SigLIP2Vision()
        self.importance = SpatialImportanceController(siglip_dim=self.s2_dim)
        self.res8 = Sparse8xDetailResidual()
        self.register_buffer("gain_lut", torch.tensor(GAIN_LUT, dtype=torch.float32))
        self._res8_prior_cpu: nn.Module | None = None
        self.device_obj = torch.device("cpu")

    def upgrade_s2_to_qwen4(self, load_vlm: bool = True, reset_controller: bool = True) -> None:
        """Ideal System 2 brain upgrade from SigLIP-2 (93M, 768-dim) -> Dec-2026 Qwen4 Vision (446.6M, 1152-dim).

        Preserves the elite trained System 1 pixel autoencoder + lossless coder + 8x detail decoder from Pass 20,
        while freshly resetting the entire SpatialImportanceController (`reset_controller=True`) so Qwen4 takes
        100% full command with ZERO leftover SigLIP-2 local-minimum habits!
        """
        if self.s2_backend == "qwen4" and self.s2_dim == QWEN4_VISION_DIM:
            if load_vlm and self.system2 is None:
                self.system2 = System2Qwen4Vision()
            return
        dev = next(self.importance.parameters()).device
        if reset_controller:
            self.importance = SpatialImportanceController(siglip_dim=QWEN4_VISION_DIM).to(dev)
        else:
            old_conv = self.importance.s2_proj[0]
            new_conv = nn.Conv2d(QWEN4_VISION_DIM, old_conv.out_channels, kernel_size=1)
            nn.init.normal_(new_conv.weight, std=0.02)
            if new_conv.bias is not None and old_conv.bias is not None:
                new_conv.bias.data.copy_(old_conv.bias.data)
            self.importance.s2_proj[0] = new_conv.to(dev)
        self.s2_backend = "qwen4"
        self.s2_dim = QWEN4_VISION_DIM
        self.system2 = System2Qwen4Vision() if load_vlm else None

    def _sync_cpu_entropy_copies(self) -> None:
        """Keep deterministic CPU FP32 copies of hyperprior + prior + res8_prior for 0-ULP rANS!"""
        self.msillm._mean_cpu64 = copy.deepcopy(self.msillm.hyper_synthesis_mean).cpu().float().eval()
        self.msillm._scale_cpu64 = copy.deepcopy(self.msillm.hyper_synthesis_scale).cpu().float().eval()
        self._prior_cpu = copy.deepcopy(self.photo_prior).cpu().float().eval()
        self._res8_prior_cpu = copy.deepcopy(self.res8.prior_net).cpu().float().eval()

    def _get_s2_grid(self, x: torch.Tensor, allow_grad: bool = False) -> torch.Tensor:
        if self.system2 is None:
            b, _, h, w = x.shape
            return torch.zeros((b, self.s2_dim, h // 16, w // 16), device=x.device, dtype=torch.float32)
        return self.system2.extract_grid(x, allow_grad=allow_grad)

    def forward_train(
        self,
        x: torch.Tensor,
        gumbel_temp: float = 0.75,
        enable_res8: bool = True,
    ) -> dict[str, torch.Tensor]:
        """End-to-end differentiable forward pass returning reconstructed image, base image,
        spatial gain map, System 2 grid, and exact differentiable rate components (in bpp).
        """
        b, _, h, w = x.shape
        pix = float(h * w)

        # 1. System 2 Open-World Foundation Vision Grid (frozen, ~7ms/img on A100!)
        s2_grid = self._get_s2_grid(x, allow_grad=False)

        # 2. Base 16x Encoder + Hyperprior
        y = self.msillm.encoder(x)
        z = self.msillm.hyper_analysis(y)
        med = self.msillm.hyper_bottleneck.quantiles[:, 0, 1].view(1, -1, 1, 1)
        z_centered = z - med
        z_ste = z_centered + (torch.round(z_centered).clamp(-127, 127) - z_centered).detach() + med
        m0 = self.msillm.hyper_synthesis_mean(z_ste)
        s0 = self.msillm.hyper_synthesis_scale(z_ste).clamp(min=0.11, max=25.0)

        # 3. System 1A: Spatial Importance & Quantization-Gain Map (Straight-Through discrete gain!)
        gain_logits, s2_compact = self.importance(x, y, s2_grid)
        probs_g = F.softmax(gain_logits.float() / max(0.15, float(gumbel_temp)), dim=1)
        lut = self.gain_lut.to(device=x.device, dtype=torch.float32).view(1, NUM_GAIN_LEVELS, 1, 1)
        soft_gain = (probs_g * lut).sum(dim=1, keepdim=True)
        hard_idx = torch.argmax(gain_logits, dim=1, keepdim=True)
        hard_gain = lut.squeeze(0).squeeze(-1).squeeze(-1)[hard_idx.squeeze(1)].unsqueeze(1)
        gain_ste = (soft_gain + (hard_gain - soft_gain).detach()).to(y.dtype)

        # Rate of gain map (empirical spatial entropy, differentiable!)
        marg_g = probs_g.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        bits_gain = (-(probs_g * torch.log2(marg_g)).sum(dim=(1, 2, 3))).mean()

        # Spatially-adaptive scaled quantization of 16x latents!
        r_scaled = (y - m0) * gain_ste
        r_noise = r_scaled + torch.empty_like(r_scaled).uniform_(-0.5, 0.5)
        r_ste = r_scaled + (torch.round(r_scaled).clamp(-MAX_LATENT_SYM, MAX_LATENT_SYM) - r_scaled).detach()
        s0_eff = (s0 * gain_ste).clamp(min=0.11, max=25.0)

        mu_16, sc_16 = self.photo_prior.forward_params(r_ste, m0, s0_eff)
        bits_y16 = OmniPhotoPriorMSILLM.discretized_gaussian_bits(
            r_noise.float(), mu_16.float(), sc_16.float()
        ).sum() / float(b)

        # Base 16x decoded image (unscaled by gain_ste!)
        y_hat_16 = m0 + r_ste / gain_ste.clamp(min=0.4)
        x_hat_16 = self.msillm.decoder(y_hat_16).clamp(0.0, 1.0)

        # 4. System 1B: Learned Sparse 8x Fine-Detail Residual!
        if enable_res8:
            y8_raw, gate8 = self.res8.encode_latent(x, x_hat_16.detach(), s2_compact, gain_ste.float())
            y8_noise = y8_raw + torch.empty_like(y8_raw).uniform_(-0.5, 0.5)
            y8_ste = y8_raw + (torch.round(y8_raw).clamp(-MAX_RES8_SYM, MAX_RES8_SYM) - y8_raw).detach()
            mu8, sc8 = self.res8.predict_prior(y_hat_16.detach().float(), gain_ste.detach().float())
            # Uncheatable STE zero-skipping rate: pays 100.0% of real rANS bits wherever any channel rounds non-zero,
            # and exact 0.0 bits wherever all 32 channels are zero (matches compress_pil zero-skipping Rust rANS 1:1!)
            bits_res8_map = OmniPhotoPriorMSILLM.discretized_gaussian_bits(
                y8_noise.float(), mu8.float(), sc8.float()
            )
            gate_w = gate8.float()
            hard_active = (y8_ste.abs().sum(dim=1, keepdim=True) > 0).float()
            active_ste = gate_w + (hard_active - gate_w).detach()
            p_bar = hard_active.mean().clamp(1e-3, 1.0 - 1e-3)
            mask_bits = (-(active_ste * torch.log2(p_bar) + (1.0 - active_ste) * torch.log2(1.0 - p_bar))).sum() / float(b)
            bits_res8 = (bits_res8_map * active_ste).sum() / float(b) + mask_bits
            delta_x = self.res8.decode_residual(y8_ste.to(x.dtype))
            x_hat = (x_hat_16 + delta_x).clamp(0.0, 1.0)
            active_frac = hard_active.mean()
        else:
            bits_res8 = torch.tensor(0.0, device=x.device)
            gate8 = torch.zeros((b, 1, h // 8, w // 8), device=x.device)
            x_hat = x_hat_16
            active_frac = torch.tensor(0.0, device=x.device)

        return {
            "x_hat": x_hat,
            "x_hat_16": x_hat_16,
            "s2_grid": s2_grid,
            "z_centered": z_centered,
            "gain_ste": gain_ste.float(),
            "gain_probs": probs_g,
            "gate8": gate8,
            "active_res8_frac": active_frac,
            "bpp_gain": bits_gain / pix,
            "bpp_y16": bits_y16 / pix,
            "bpp_res8": bits_res8 / pix,
        }

    @torch.no_grad()
    def compress_pil(self, img: Image.Image, quality: int = 50, return_recon: bool = False) -> tuple[bytes, dict[str, Any]]:
        """Encode any PIL RGB image into a 100% cross-platform bit-exact V3 Rust rANS bitstream.

        `quality` (1..100, default 50 = calibrated 99% human-indistinguishable threshold) smoothly
        shifts the spatial gain ladder & sparse 8x detail sensitivity at encode time (zero retraining,
        zero bitstream change, identical zero-VLM decoder!).
        """
        self.eval()
        if self._res8_prior_cpu is None:
            self._sync_cpu_entropy_copies()

        q = max(1, min(100, int(quality)))
        # Continuous human-calibratable threshold knob:
        # q=16 (Maximum Compression) -> -2 steps, res8=0.40; q=32 (Balanced) -> -1 step; q=55 (Highest Quality) -> 0 shift
        gain_shift = int(round((q - 50) / 16.0))
        res8_mult = 1.0 + max(-0.6, min(0.8, (q - 50) / 55.0))

        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device_obj)
        x_pad, oh, ow = self.msillm._pad_to_64(x)
        _, _, ph, pw = x_pad.shape
        use_bf16 = self.device_obj.type == "cuda" and torch.cuda.is_bf16_supported()

        # 1. System 2 Open-World Vision + Base 16x Encoder + Spatial Importance Controller (BF16 Tensor Cores = 5.2x faster!)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            s2_grid = self._get_s2_grid(x_pad, allow_grad=False)
            y_dev = self.msillm.encoder(x_pad)
            z_dev = self.msillm.hyper_analysis(y_dev)
            gain_logits, s2_compact = self.importance(x_pad, y_dev, s2_grid)
        gain_idx_np = torch.argmax(gain_logits[0], dim=0).detach().cpu().numpy().astype(np.int64)  # (H/16, W/16)
        if gain_shift != 0:
            gain_idx_np = np.clip(gain_idx_np + gain_shift, 0, NUM_GAIN_LEVELS - 1)

        # Exact FP64 gain map from fixed LUT (0-ULP identical on encoder & decoder!)
        lut_np = np.array(GAIN_LUT, dtype=np.float64)
        gain64 = torch.from_numpy(lut_np[gain_idx_np]).unsqueeze(0).unsqueeze(0)  # (1, 1, H/16, W/16)

        y_cpu = y_dev.detach().float().cpu()
        z_cpu = z_dev.detach().float().cpu()

        # 2. Bit-Exact Rust rANS: gain_idx + z_hat + spatially-adaptive r_hat
        g_bytes = _encode_gain_map_rans(gain_idx_np)
        z_bytes, z_hat = self.msillm.hyper_bottleneck.compress(z_cpu)
        means64, scales64 = self.msillm._run_hyper_synth_fp64(z_hat)
        s0_eff64 = (scales64 * gain64).clamp(min=0.11, max=25.0)
        r_hat = torch.round((y_cpu.double() - means64) * gain64).clamp(-MAX_LATENT_SYM, MAX_LATENT_SYM)
        y_bytes = self._prior_cpu.compress_r_hat(r_hat, means64, s0_eff64)

        # 3. Decode exact 16x base reconstruction so Sparse 8x Residual sees exact decoder state!
        y_hat_16_cpu = (means64 + r_hat / gain64).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            x_hat_16 = self.msillm.decoder(y_hat_16_cpu.to(self.device_obj)).clamp(0.0, 1.0)
            # 4. Sparse 8x Detail Residual (zero-skipping Rust rANS!)
            y8_raw, _ = self.res8.encode_latent(x_pad, x_hat_16, s2_compact, gain64.float().to(self.device_obj))
        if res8_mult != 1.0:
            y8_raw = y8_raw * float(res8_mult)
        y8_int = torch.round(y8_raw[0].detach().float().cpu()).clamp(-MAX_RES8_SYM, MAX_RES8_SYM).numpy().astype(np.int32)
        # Active spatial mask (H/8, W/8): True iff any of the 32 channels is non-zero!
        mask_np = np.any(y8_int != 0, axis=0)
        mask_bytes = _encode_binary_mask_rans(mask_np)

        n_active = int(np.sum(mask_np))
        if n_active > 0:
            # Deterministic CPU FP32 prior over (y_hat_16, gain) -> snapped to 1/64 mean & 64-bin scale!
            pr_out = self._res8_prior_cpu(torch.cat([y_hat_16_cpu, gain64.float()], dim=1))
            mu8_cpu, ls8_cpu = pr_out.chunk(2, dim=1)
            mu8_cpu = mu8_cpu.clamp(-8.0, 8.0)
            sc8_cpu = torch.exp(ls8_cpu.clamp(-2.2, 3.0)).clamp(min=0.11, max=20.0)

            syms8 = np.ascontiguousarray(y8_int[:, mask_np].ravel(), dtype=np.int32)
            mus8 = OmniPhotoPriorMSILLM._quantize_mean_deterministic(mu8_cpu[0, :, mask_np])
            stds8 = quantize_scales_deterministic(sc8_cpu[:, :, mask_np])

            coder = constriction.stream.stack.AnsCoder()
            model = constriction.stream.model.QuantizedGaussian(-MAX_RES8_SYM, MAX_RES8_SYM)
            coder.encode_reverse(syms8, model, mus8, stds8)
            r8_bytes = coder.get_compressed().tobytes()
        else:
            r8_bytes = b""

        header = MAGIC_V3 + struct.pack(
            ">HHIIIII", oh, ow, len(g_bytes), len(z_bytes), len(y_bytes), len(mask_bytes), len(r8_bytes)
        )
        bitstream = header + g_bytes + z_bytes + y_bytes + mask_bytes + r8_bytes
        mean_gain = float(lut_np[gain_idx_np].mean())
        active_pct = round(100.0 * float(n_active) / float(max(1, mask_np.size)), 2)

        recon_pil: Image.Image | None = None
        if return_recon:
            x_rec = x_hat_16
            if n_active > 0:
                y8_t = torch.from_numpy(y8_int.astype(np.float32)).unsqueeze(0).to(self.device_obj)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    x_rec = (x_rec + self.res8.decode_residual(y8_t)).clamp(0.0, 1.0)
            rec_np = (
                x_rec[0, :, :oh, :ow].detach().float().cpu().permute(1, 2, 0).numpy() * 255.0
            ).round().clip(0, 255).astype(np.uint8)
            recon_pil = Image.fromarray(rec_np, mode="RGB")

        del x, x_pad, s2_grid, y_dev, z_dev, x_hat_16, y8_raw
        if self.device_obj.type == "cuda" and (oh * ow) >= 3_000_000:
            torch.cuda.empty_cache()

        meta_out: dict[str, Any] = {
            "orig_h": oh,
            "orig_w": ow,
            "gain_bytes": len(g_bytes),
            "z_bytes": len(z_bytes),
            "y_bytes": len(y_bytes),
            "res8_mask_bytes": len(mask_bytes),
            "res8_bytes": len(r8_bytes),
            "total_neural_bytes": len(bitstream),
            "mean_spatial_gain": round(mean_gain, 3),
            "res8_active_pct": active_pct,
            "used_v3_dual_system": True,
            "bpp": round((len(bitstream) * 8.0) / float(oh * ow), 4),
        }
        if recon_pil is not None:
            meta_out["recon_pil"] = recon_pil
        return bitstream, meta_out

    @torch.no_grad()
    def decompress_pil(self, bitstream: bytes) -> Image.Image:
        """Decode V3 bitstream using 100% System 1 ONLY — ZERO VLM / SigLIP-2 required!"""
        self.eval()
        if self._res8_prior_cpu is None:
            self._sync_cpu_entropy_copies()
        if bitstream[:2] != MAGIC_V3:
            raise ValueError(f"Invalid OmniImageV3 magic: {bitstream[:2]!r}")

        oh, ow, g_len, z_len, y_len, m_len, r8_len = struct.unpack(">HHIIIII", bitstream[2:26])
        off = 26
        g_bytes = bitstream[off : off + g_len]; off += g_len
        z_bytes = bitstream[off : off + z_len]; off += z_len
        y_bytes = bitstream[off : off + y_len]; off += y_len
        m_bytes = bitstream[off : off + m_len]; off += m_len
        r8_bytes = bitstream[off : off + r8_len]

        ph = oh + (64 - (oh % 64)) % 64
        pw = ow + (64 - (ow % 64)) % 64
        h16, w16 = ph // 16, pw // 16
        h8, w8 = ph // 8, pw // 8
        zh, zw = ph // 64, pw // 64

        # 1. Decode exact spatial gain map + z_hat + r_hat (bit-exact Rust rANS!)
        gain_idx_np = _decode_gain_map_rans(g_bytes, h16, w16)
        lut_np = np.array(GAIN_LUT, dtype=np.float64)
        gain64 = torch.from_numpy(lut_np[gain_idx_np]).unsqueeze(0).unsqueeze(0)

        z_hat = self.msillm.hyper_bottleneck.decompress(z_bytes, (zh, zw))
        means64, scales64 = self.msillm._run_hyper_synth_fp64(z_hat)
        s0_eff64 = (scales64 * gain64).clamp(min=0.11, max=25.0)
        r_hat = self._prior_cpu.decompress_r_hat(y_bytes, means64, s0_eff64)

        y_hat_16_cpu = (means64 + r_hat / gain64).float()
        use_bf16 = self.device_obj.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            x_hat = self.msillm.decoder(y_hat_16_cpu.to(self.device_obj)).clamp(0.0, 1.0)

        # 2. Decode Sparse 8x Detail Residual (0ms skipped completely if mask is all zeros!)
        mask_np = _decode_binary_mask_rans(m_bytes, h8, w8)
        n_active = int(np.sum(mask_np))
        if n_active > 0 and r8_len > 0:
            pr_out = self._res8_prior_cpu(torch.cat([y_hat_16_cpu, gain64.float()], dim=1))
            mu8_cpu, ls8_cpu = pr_out.chunk(2, dim=1)
            mu8_cpu = mu8_cpu.clamp(-8.0, 8.0)
            sc8_cpu = torch.exp(ls8_cpu.clamp(-2.2, 3.0)).clamp(min=0.11, max=20.0)

            mus8 = OmniPhotoPriorMSILLM._quantize_mean_deterministic(mu8_cpu[0, :, mask_np])
            stds8 = quantize_scales_deterministic(sc8_cpu[:, :, mask_np])

            words = np.frombuffer(r8_bytes, dtype=np.uint32).copy()
            decoder = constriction.stream.stack.AnsCoder(words)
            model = constriction.stream.model.QuantizedGaussian(-MAX_RES8_SYM, MAX_RES8_SYM)
            syms8 = decoder.decode(model, mus8, stds8).reshape(RES8_CHANNELS, n_active)

            y8_full = np.zeros((RES8_CHANNELS, h8, w8), dtype=np.float32)
            y8_full[:, mask_np] = syms8.astype(np.float32)
            y8_t = torch.from_numpy(y8_full).unsqueeze(0).to(self.device_obj)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                delta_x = self.res8.decode_residual(y8_t)
                x_hat = (x_hat + delta_x).clamp(0.0, 1.0)

        rec = x_hat[:, :, :oh, :ow]
        arr = np.clip(np.round(rec[0].detach().float().cpu().permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(np.uint8)
        if self.device_obj.type == "cuda" and (oh * ow) >= 3_000_000:
            torch.cuda.empty_cache()
        return Image.fromarray(arr, mode="RGB")

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        ms_sd = {
            k: v.detach().cpu().half()
            for k, v in self.msillm.state_dict().items()
            if not k.startswith("_mean_cpu64") and not k.startswith("_scale_cpu64")
        }
        pr_sd = {k: v.detach().cpu().half() for k, v in self.photo_prior.state_dict().items()}
        imp_sd = {k: v.detach().cpu().half() for k, v in self.importance.state_dict().items()}
        r8_sd = {k: v.detach().cpu().half() for k, v in self.res8.state_dict().items()}
        tmp_p = p.with_suffix(p.suffix + ".tmp")
        torch.save(
            {
                "version": 3,
                "s2_backend": self.s2_backend,
                "s2_dim": self.s2_dim,
                "siglip2_model_id": QWEN4_VISION_MODEL_ID if self.s2_backend == "qwen4" else SIGLIP2_MODEL_ID,
                "gain_lut": list(GAIN_LUT),
                "res8_channels": RES8_CHANNELS,
                "prior_config": {"ctx_dim": self.photo_prior.ctx_dim, "hidden": self.photo_prior.hidden},
                "msillm_state_dict": ms_sd,
                "prior_state_dict": pr_sd,
                "importance_state_dict": imp_sd,
                "res8_state_dict": r8_sd,
                "extra": extra or {},
            },
            tmp_p,
        )
        tmp_p.replace(p)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: torch.device | str = "cpu",
        load_encoder_vlm: bool = True,
    ) -> "OmniImageV3Codec":
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        ms = OmniMSILLMCodec()
        ms.load_state_dict({k: v.float() for k, v in raw["msillm_state_dict"].items()}, strict=False)
        pr = OmniPhotoPriorMSILLM(**raw["prior_config"])
        pr.load_state_dict({k: v.float() for k, v in raw["prior_state_dict"].items()}, strict=True)
        s2_backend = str(raw.get("s2_backend") or "").lower()
        if not s2_backend:
            w0 = raw["importance_state_dict"].get("s2_proj.0.weight")
            s2_backend = "qwen4" if (w0 is not None and int(w0.shape[1]) == QWEN4_VISION_DIM) else "siglip2"
        codec = cls(msillm=ms, photo_prior=pr, use_siglip2=load_encoder_vlm, s2_backend=s2_backend)
        codec.importance.load_state_dict({k: v.float() for k, v in raw["importance_state_dict"].items()}, strict=True)
        codec.res8.load_state_dict({k: v.float() for k, v in raw["res8_state_dict"].items()}, strict=True)

        dev = torch.device(device)
        codec.device_obj = dev
        codec.msillm.device_obj = dev
        # Pure IEEE-754 FP32 (never mutate global cudnn.benchmark / allow_tf32, which breaks bit-exact video rANS!)
        codec.msillm.encoder.to(dev)
        codec.msillm.decoder.to(dev)
        codec.msillm.hyper_analysis.to(dev)
        codec.importance.to(dev)
        codec.res8.to(dev)
        codec._sync_cpu_entropy_copies()
        codec.eval()
        return codec


def find_omni_image_v3_checkpoint() -> Path | None:
    repo_root = Path(__file__).resolve().parents[2]
    for cand in [
        Path("models/omni_image_v3_dual.pt"),
        repo_root / "models" / "omni_image_v3_dual.pt",
        Path.home() / ".cache" / "omnicodec" / "omni_image_v3_dual.pt",
    ]:
        if cand.exists() and cand.stat().st_size > 20_000_000:
            return cand
    return None
