"""Exact differentiable entropy models & bit-exact Rust rANS coding (constriction).

Implements:
  - FactorizedPrior (Ballé et al. monotonic neural CDF) for hyper-latents z_hat
  - GaussianConditional (per-element N(mu, sigma^2)) for main latents y_hat

During training: differentiable rate estimation in float32 + Straight-Through
Estimator (STE) quantization so decoders see exact integers during training.
During inference: true bit-exact lossless rANS entropy coding via `constriction`.
"""

from __future__ import annotations

import math

import constriction
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_SYMBOL = 127  # Quantized integer range [-127, 127] (255 symbols)
MIN_SCALE = 0.11
MAX_SCALE = 25.0
SCALE_TABLE_SIZE = 64
SCALE_TABLE = np.exp(np.linspace(np.log(MIN_SCALE), np.log(MAX_SCALE), SCALE_TABLE_SIZE)).astype(np.float64)


def quantize_scales_deterministic(scales: torch.Tensor) -> np.ndarray:
    """Quantize continuous Gaussian scales onto a fixed 64-level logarithmic table.

    Prevents single-ULP floating-point differences across CUDA / Apple MPS / CPU
    from desynchronizing the rANS entropy decoder (Ballé et al., ICLR 2019).
    """
    arr = scales[0].detach().cpu().numpy().astype(np.float64).ravel()
    arr = np.clip(arr, MIN_SCALE, MAX_SCALE)
    log_min = math.log(MIN_SCALE)
    log_span = math.log(MAX_SCALE) - log_min
    idx = np.clip(
        np.round(((np.log(arr) - log_min) / log_span) * (SCALE_TABLE_SIZE - 1)).astype(np.int32),
        0,
        SCALE_TABLE_SIZE - 1,
    )
    return SCALE_TABLE[idx]


class _MonotonicLayer(nn.Module):
    """Single monotonic transformation layer for Ballé's factorized neural CDF."""

    def __init__(self, channels: int, in_dim: int, out_dim: int, final: bool = False) -> None:
        super().__init__()
        self.final = final
        init_scale = 1.0 / math.sqrt(out_dim)
        self.matrix = nn.Parameter(torch.empty(channels, out_dim, in_dim).uniform_(-init_scale, init_scale))
        self.bias = nn.Parameter(torch.zeros(channels, out_dim, 1))
        if not final:
            self.factor = nn.Parameter(torch.zeros(channels, out_dim, 1))
        else:
            self.register_parameter("factor", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (C, in_dim, N)
        w = F.softplus(self.matrix)
        y = torch.bmm(w, x) + self.bias
        if self.factor is not None:
            y = y + torch.tanh(self.factor) * torch.tanh(y)
        return y


class FactorizedPrior(nn.Module):
    """Learnable per-channel monotonic neural CDF prior with real rANS coding."""

    def __init__(self, channels: int, hidden: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.layers = nn.ModuleList(
            [
                _MonotonicLayer(channels, 1, hidden),
                _MonotonicLayer(channels, hidden, hidden),
                _MonotonicLayer(channels, hidden, 1, final=True),
            ]
        )

    def _cdf(self, x: torch.Tensor) -> torch.Tensor:
        # x: (C, 1, N) -> sigmoid CDF in (0, 1)
        h = x
        for layer in self.layers:
            h = layer(h)
        return torch.sigmoid(h)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable forward pass returning (z_hat_ste, likelihoods)."""
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            zf = z.float()
            bsz, ch, h, w = zf.shape
            if self.training:
                noise = torch.empty_like(zf).uniform_(-0.5, 0.5)
                z_tilde = zf + noise
                z_hat = zf + (torch.round(zf) - zf).detach()
            else:
                z_hat = torch.round(zf).clamp(-MAX_SYMBOL, MAX_SYMBOL)
                z_tilde = z_hat

            # Evaluate probability mass: CDF(z + 0.5) - CDF(z - 0.5)
            perm = z_tilde.permute(1, 0, 2, 3).contiguous().view(ch, 1, -1)
            upper = self._cdf(perm + 0.5)
            lower = self._cdf(perm - 0.5)
            probs = (upper - lower).clamp(min=1e-9)
            likelihoods = probs.view(ch, bsz, h, w).permute(1, 0, 2, 3).contiguous()
            return z_hat, likelihoods

    @torch.no_grad()
    def _build_channel_pmfs(self) -> np.ndarray:
        """Build cross-platform deterministic discrete PMFs over [-MAX_SYMBOL, MAX_SYMBOL]."""
        import copy

        if not hasattr(self, "_cpu_fp64_layers") or self._cpu_fp64_layers is None:
            self._cpu_fp64_layers = copy.deepcopy(self.layers).cpu().double().eval()
        grid = torch.arange(-MAX_SYMBOL, MAX_SYMBOL + 1, dtype=torch.float64, device="cpu")
        x = grid.view(1, 1, -1).expand(self.channels, 1, -1)

        def _cdf64(inp: torch.Tensor) -> torch.Tensor:
            h = inp
            for layer in self._cpu_fp64_layers:
                h = layer(h)
            return torch.sigmoid(h)

        upper = _cdf64(x + 0.5)
        lower = _cdf64(x - 0.5)
        probs = (upper - lower).squeeze(1).numpy().astype(np.float64)
        probs[:, 0] += lower[:, 0, 0].numpy().astype(np.float64)
        probs[:, -1] += (1.0 - upper[:, 0, -1].numpy().astype(np.float64))
        probs = np.maximum(probs, 1e-7)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs

    def _load_from_state_dict(self, *args, **kwargs) -> None:  # type: ignore[override]
        self._cpu_fp64_layers = None
        super()._load_from_state_dict(*args, **kwargs)

    @torch.no_grad()
    def compress(self, z: torch.Tensor) -> tuple[bytes, torch.Tensor]:
        """Bit-exact rANS compression of quantized hyper-latent z."""
        z_hat = torch.round(z.float()).clamp(-MAX_SYMBOL, MAX_SYMBOL)
        z_int = z_hat[0].cpu().numpy().astype(np.int32)  # (C, H, W)
        ch, h, w = z_int.shape
        pmfs = self._build_channel_pmfs()

        coder = constriction.stream.stack.AnsCoder()
        # Encode channels in reverse order because rANS is LIFO stack
        for c in range(ch - 1, -1, -1):
            syms = (z_int[c].ravel() + MAX_SYMBOL).astype(np.int32)
            model = constriction.stream.model.Categorical(pmfs[c], perfect=False)
            coder.encode_reverse(syms, model)

        words = coder.get_compressed()  # uint32 array
        return words.tobytes(), z_hat

    @torch.no_grad()
    def decompress(self, blob: bytes, shape_hw: tuple[int, int], device: torch.device) -> torch.Tensor:
        """Bit-exact rANS decompression of hyper-latent z_hat."""
        h, w = shape_hw
        ch = self.channels
        pmfs = self._build_channel_pmfs()

        words = np.frombuffer(blob, dtype=np.uint32).copy()
        decoder = constriction.stream.stack.AnsCoder(words)

        out = np.zeros((ch, h * w), dtype=np.int32)
        for c in range(ch):
            model = constriction.stream.model.Categorical(pmfs[c], perfect=False)
            syms = decoder.decode(model, h * w)
            out[c] = syms - MAX_SYMBOL

        arr = out.reshape((1, ch, h, w)).astype(np.float32)
        return torch.from_numpy(arr).to(device)


class GaussianConditional(nn.Module):
    """Per-element conditional Gaussian likelihood & bit-exact rANS coder for y_hat."""

    def __init__(self, min_scale: float = MIN_SCALE, max_scale: float = MAX_SCALE) -> None:
        super().__init__()
        self.min_scale = min_scale
        self.max_scale = max_scale

    @staticmethod
    def _std_normal_cdf(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.erfc(-x * (0.5**0.5))

    def forward(
        self,
        y: torch.Tensor,
        means: torch.Tensor,
        scales: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable forward returning (y_hat_ste, likelihoods)."""
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            yf = y.float()
            mf = means.float()
            sf = scales.float().clamp(self.min_scale, self.max_scale)

            residual = yf - mf
            if self.training:
                noise = torch.empty_like(residual).uniform_(-0.5, 0.5)
                r_tilde = residual + noise
                # STE quantization centered at predicted mean mu (ELIC / CompressAI best practice)
                r_hat = residual + (torch.round(residual) - residual).detach()
                y_hat = r_hat + mf
            else:
                r_hat = torch.round(residual).clamp(-MAX_SYMBOL, MAX_SYMBOL)
                r_tilde = r_hat
                y_hat = r_hat + mf

            upper = self._std_normal_cdf((r_tilde + 0.5) / sf)
            lower = self._std_normal_cdf((r_tilde - 0.5) / sf)
            probs = (upper - lower).clamp(min=1e-9)
            return y_hat, probs

    @torch.no_grad()
    def compress(
        self,
        y: torch.Tensor,
        means: torch.Tensor,
        scales: torch.Tensor,
    ) -> tuple[bytes, torch.Tensor]:
        """Bit-exact rANS compression of residual r_hat = round(y - mu)."""
        yf = y.float()
        mf = means.float()
        sf = scales.float().clamp(self.min_scale, self.max_scale)

        r_hat = torch.round(yf - mf).clamp(-MAX_SYMBOL, MAX_SYMBOL)
        y_hat = r_hat + mf

        syms = r_hat[0].cpu().numpy().astype(np.int32).ravel()
        stds = quantize_scales_deterministic(sf)
        zeros = np.zeros_like(stds)

        coder = constriction.stream.stack.AnsCoder()
        model = constriction.stream.model.QuantizedGaussian(-MAX_SYMBOL, MAX_SYMBOL)
        coder.encode_reverse(syms, model, zeros, stds)
        words = coder.get_compressed()
        return words.tobytes(), y_hat

    @torch.no_grad()
    def decompress(
        self,
        blob: bytes,
        means: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        """Bit-exact rANS decompression of y_hat given hyperprior (means, scales)."""
        mf = means.float()
        sf = scales.float().clamp(self.min_scale, self.max_scale)

        stds = quantize_scales_deterministic(sf)
        zeros = np.zeros_like(stds)

        words = np.frombuffer(blob, dtype=np.uint32).copy()
        decoder = constriction.stream.stack.AnsCoder(words)
        model = constriction.stream.model.QuantizedGaussian(-MAX_SYMBOL, MAX_SYMBOL)
        syms = decoder.decode(model, zeros, stds)

        r_hat = torch.from_numpy(syms.reshape(mf.shape).astype(np.float32)).to(mf.device)
        return r_hat + mf
