"""Dec-2026 Alibaba Qwen4-35B-A3B Standalone Vision Tower & Spatial Detail Modules (ZERO legacy SigLIP-2).

Shared System 2 semantic brain across BOTH OmniImage-V4 (Microsoft CVPR 2026 DCVC-UF-Intra)
and OmniVideo-V4 (Microsoft CVPR 2026 DCVC-UF HT-L):
  - `System2Qwen4Vision`: Frozen encoder-only Dec-2026 Qwen4 Vision (446.6M, 27 layers, 1152-dim,
    native 3D spatiotemporal patch_size=16, temporal_patch_size=2, spatial_merge_size=2).
    NEVER loaded or executed on decode (0 MB on viewers!).
  - `SpatialImportanceController`: Encoder-only 16x16 importance controller mapping Qwen4 features
    + base latents + local edge energy -> 8 discrete quantization-gain levels (`GAIN_LUT`).
  - `Sparse8xDetailResidual`: Bias-free GELU 8x-stride fine-detail residual (`delta_x == 0.0`
    identically on smooth skipped areas) for razor-sharp 8px multilingual text & thin hairlines.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import constriction
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QWEN4_VISION_MODEL_ID = "Qwen/Qwen4-35B-A3B#visual"
QWEN4_VISION_REPO = "evan1liu/omnicodec-weights"
QWEN4_VISION_DIM = 1152

# Fixed exact FP64 spatial quantization-gain LUT (0-ULP identical across ARM64/x86_64/CUDA!)
# Index 2 == 1.00 -> exact identity with pretrained Microsoft CVPR 2026 DCVC-UF-Intra at step 0!
GAIN_LUT: tuple[float, ...] = (0.60, 0.78, 1.00, 1.28, 1.65, 2.10, 2.75, 3.60)
NUM_GAIN_LEVELS = len(GAIN_LUT)
RES8_CHANNELS = 32


def find_or_download_qwen4_vision() -> tuple[Path, Path]:
    """Locate standalone Dec-2026 Qwen4 Vision weights (~893 MB bf16), auto-downloading from HF Hub if needed."""
    repo_root = Path(__file__).resolve().parents[2]
    for base in (
        Path("models"),
        Path("models/base_weights"),
        repo_root / "models",
        repo_root / "models/base_weights",
        Path.home() / ".cache" / "omnicodec",
    ):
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
    """Frozen encoder-only Dec-2026 Alibaba Qwen4-35B-A3B Vision Tower (446.6M params, 27 layers, 1152-dim).

    Native 3D spatiotemporal vision tower shared across OmniImage-V4 and OmniVideo-V4.
    NEVER loaded or executed on decode!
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
        from safetensors.torch import load_file
        import transformers

        w_p, c_p = find_or_download_qwen4_vision()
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
            raise RuntimeError("Could not instantiate Dec-2026 Qwen4 Vision Tower from installed transformers version.")
        vm = vm.to(device).eval()
        for p in vm.parameters():
            p.requires_grad_(False)
        self.vision_model = vm
        return vm

    def _even_patch_dims(self, ph_lat: int, pw_lat: int, t_pairs: int = 1) -> tuple[int, int]:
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
        """Dense Dec-2026 Qwen4 semantic features `(B, 1152, H//16, W//16)` aligned 1-to-1 with 16x latents."""
        b, _, h, w = x.shape
        ph_lat, pw_lat = max(1, h // 16), max(1, w // 16)
        vm = self._ensure_loaded(x.device)
        vm_dtype = next(vm.parameters()).dtype
        ph_s, pw_s = self._even_patch_dims(ph_lat, pw_lat, t_pairs=1)
        th, tw = ph_s * 16, pw_s * 16
        x_in = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False) if (h, w) != (th, tw) else x

        x_norm = (x_in * 2.0 - 1.0).to(vm_dtype)
        xt = x_norm.unsqueeze(2).expand(b, 3, 2, th, tw)
        patches = (
            xt.reshape(b, 3, 2, ph_s // 2, 2, 16, pw_s // 2, 2, 16)
            .permute(0, 3, 6, 4, 7, 1, 2, 5, 8)
            .reshape(b * ph_s * pw_s, 3 * 2 * 16 * 16)
        )
        grid_thw = torch.tensor([[1, ph_s, pw_s]] * b, dtype=torch.long, device=x.device)

        ctx = torch.enable_grad() if allow_grad else torch.no_grad()
        with ctx:
            lh = vm(patches, grid_thw=grid_thw).last_hidden_state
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
        """Native 3D spatiotemporal Qwen4 features over `(B, T, 3, H, W)` -> `(B, T//2, 1152, ph_s, pw_s)`."""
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
    """Encoder-only Controller fusing Dec-2026 Qwen4 Vision + 16x latent + local edge energy -> 8 gain levels."""

    def __init__(self, s2_dim: int = QWEN4_VISION_DIM, lat_ch: int = 256, hid: int = 128) -> None:
        super().__init__()
        self.s2_proj = nn.Sequential(
            nn.Conv2d(s2_dim, 96, kernel_size=1),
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
        nn.init.zeros_(self.head[-1].weight)
        init_bias = torch.tensor([-1.2, -0.6, 2.2, -0.4, -0.9, -1.4, -1.9, -2.4], dtype=torch.float32)
        self.head[-1].bias.data.copy_(init_bias)

    @staticmethod
    def _local_energy_16x(x: torch.Tensor) -> torch.Tensor:
        lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        gx = F.pad(torch.abs(lum[:, :, :, 1:] - lum[:, :, :, :-1]), (0, 1, 0, 0), mode="replicate")
        gy = F.pad(torch.abs(lum[:, :, 1:, :] - lum[:, :, :-1, :]), (0, 0, 0, 1), mode="replicate")
        grad = gx + gy
        g_mean = F.avg_pool2d(grad, 16, stride=16)
        g_max = F.max_pool2d(grad, 16, stride=16)
        l_mean = F.avg_pool2d(lum, 16, stride=16)
        l_var = (F.avg_pool2d(lum * lum, 16, stride=16) - l_mean * l_mean).clamp(min=0.0).sqrt()
        c_var = F.avg_pool2d((x - lum) ** 2, 16, stride=16).mean(dim=1, keepdim=True).clamp(min=0.0).sqrt()
        return torch.cat([g_mean * 4.0, g_max * 2.0, l_var * 4.0, c_var * 4.0], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        y_base: torch.Tensor,
        s2_grid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s2_c = self.s2_proj(s2_grid)
        y_c = self.y_proj(y_base)
        e_16 = self._local_energy_16x(x)
        logits = self.head(torch.cat([s2_c, y_c, e_16], dim=1))
        return logits, s2_c


class Sparse8xDetailResidual(nn.Module):
    """Generalized 8x-stride fine-detail residual codec with bias-free GELU decoder (`delta_x == 0` when skipped)."""

    def __init__(self, res_ch: int = RES8_CHANNELS, lat16_ch: int = 256, s2_compact_ch: int = 96) -> None:
        super().__init__()
        self.res_ch = res_ch
        self.enc_conv = nn.Sequential(
            nn.Conv2d(9, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.enc_fuse = nn.Sequential(
            nn.Conv2d(128 + s2_compact_ch + 1, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.enc_latent = nn.Conv2d(128, res_ch, kernel_size=1)
        self.enc_gate = nn.Conv2d(128, 1, kernel_size=1)

        self.prior_net = nn.Sequential(
            nn.Conv2d(lat16_ch + 1, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(128, 96, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(96, res_ch * 2, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.prior_net[-1].weight)
        init_pb = torch.zeros(res_ch * 2, dtype=torch.float32)
        init_pb[res_ch:] = math.log(0.35)
        self.prior_net[-1].bias.data.copy_(init_pb)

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
        return self.enc_latent(h) * gate, gate

    def predict_prior(self, y_hat_16: torch.Tensor, gain_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_s = self.prior_net(torch.cat([y_hat_16, gain_map], dim=1)).chunk(2, dim=1)
        return mu.clamp(-8.0, 8.0), torch.exp(log_s.clamp(-2.2, 3.0)).clamp(min=0.11, max=20.0)

    def decode_residual(self, y8_hat: torch.Tensor) -> torch.Tensor:
        return self.dec(y8_hat).clamp(-0.65, 0.65)


def encode_gain_map_rans(gain_idx_np: np.ndarray) -> bytes:
    """Bit-exact Rust rANS encoding of H/16 x W/16 integer gain map in {0..7}."""
    flat = np.ascontiguousarray(gain_idx_np.ravel().astype(np.int32))
    counts = np.bincount(flat, minlength=NUM_GAIN_LEVELS).astype(np.float64)
    probs = np.maximum(counts / max(1.0, float(flat.size)), 1e-4)
    probs = probs / probs.sum()
    q_probs = np.maximum(1, np.round(probs * 65535.0)).astype(np.uint16)
    p_norm = q_probs.astype(np.float64) / float(q_probs.sum())
    model = constriction.stream.model.Categorical(p_norm, perfect=False)
    coder = constriction.stream.stack.AnsCoder()
    coder.encode_reverse(flat, model)
    return q_probs.tobytes() + coder.get_compressed().tobytes()


def decode_gain_map_rans(blob: bytes, h16: int, w16: int) -> np.ndarray:
    """Bit-exact Rust rANS decoding of H/16 x W/16 integer gain map in {0..7}."""
    q_probs = np.frombuffer(blob[: NUM_GAIN_LEVELS * 2], dtype=np.uint16)
    p_norm = q_probs.astype(np.float64) / float(q_probs.sum())
    model = constriction.stream.model.Categorical(p_norm, perfect=False)
    dec = constriction.stream.stack.AnsCoder(np.frombuffer(blob[NUM_GAIN_LEVELS * 2 :], dtype=np.uint32).copy())
    return dec.decode(model, h16 * w16).reshape(h16, w16).astype(np.int64)
