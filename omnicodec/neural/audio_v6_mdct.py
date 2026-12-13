"""OmniAudio-V6 Core Neural Model: Critically-Sampled 48 kHz Stereo MDCT + 2D TF ConvNeXt."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omnicodec.neural.audio_moss_v4 import AUDIO_V4_SAMPLE_RATE

MDCT_N = 1024
MDCT_HOP = 512  # 48000 / 512 = 93.75 Hz, 512 real spectral bins (46.875 Hz width)
NUM_BARK_BANDS = 24
LATENT_CH = 12
LATENT_F = 64  # 512 / 8
NUM_QP = 64
V6_MAX_SYM = 127
AUD6_GAIN_LUT = np.array([0.62, 0.78, 0.94, 1.12, 1.34, 1.60, 1.92, 2.30], dtype=np.float32)

_BARK_EDGES_HZ = (
    0, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480,
    1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 13000, 24000,
)


def build_bark_bin_slices(n_bins: int = MDCT_HOP, sr: int = AUDIO_V4_SAMPLE_RATE) -> list[tuple[int, int]]:
    nyq, edges = sr / 2.0, [0]
    for hz in _BARK_EDGES_HZ[1:-1]:
        idx = max(edges[-1] + 1, min(n_bins - (NUM_BARK_BANDS - len(edges)), int(round((hz / nyq) * n_bins))))
        edges.append(idx)
    edges.append(n_bins)
    return [(edges[i], edges[i + 1]) for i in range(NUM_BARK_BANDS)]


BARK_SLICES = build_bark_bin_slices()


class OrthogonalMDCT(nn.Module):
    """Vectorized 100% lossless-invertible critically-sampled Orthogonal MDCT (`N=1024, hop=512`)."""

    def __init__(self, n_fft: int = MDCT_N) -> None:
        super().__init__()
        self.n_fft, self.hop = int(n_fft), int(n_fft) // 2
        n = torch.arange(self.n_fft, dtype=torch.float64)
        k = torch.arange(self.hop, dtype=torch.float64).unsqueeze(1)
        win = torch.sin(math.pi / self.n_fft * (n + 0.5))
        basis = torch.cos(math.pi / self.hop * (n.unsqueeze(0) + 0.5 + self.hop / 2.0) * (k + 0.5)) * math.sqrt(2.0 / self.hop)
        self.register_buffer("fwd_mat", (basis * win.unsqueeze(0)).T.float(), persistent=False)
        self.register_buffer("inv_mat", (basis * win.unsqueeze(0)).float(), persistent=False)

    def forward(self, wav_bcn: torch.Tensor) -> tuple[torch.Tensor, int]:
        n_orig = int(wav_bcn.shape[-1])
        rem = (self.hop - (n_orig % self.hop)) % self.hop
        nf = (n_orig + rem) // self.hop + 1
        x_pad = F.pad(wav_bcn, (self.hop, rem + self.hop + ((4 - (nf % 4)) % 4) * self.hop), mode="constant", value=0.0)
        return torch.matmul(x_pad.unfold(-1, self.n_fft, self.hop), self.fwd_mat).permute(0, 1, 3, 2).contiguous(), n_orig

    def inverse(self, spec_bcft: torch.Tensor, orig_len: int) -> torch.Tensor:
        b, c, _, t = spec_bcft.shape
        frames = torch.matmul(spec_bcft.permute(0, 1, 3, 2), self.inv_mat)
        out_len = (t - 1) * self.hop + self.n_fft
        cols = frames.reshape(b * c, t, self.n_fft).transpose(1, 2)
        wav = F.fold(cols, output_size=(1, out_len), kernel_size=(1, self.n_fft), stride=(1, self.hop)).reshape(b, c, out_len)
        return wav[:, :, self.hop : self.hop + orig_len]


def compute_bark_envelope(spec_ms: torch.Tensor, quantize: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, c, f, t = spec_ms.shape
    t2 = t // 2
    p2 = spec_ms.pow(2).reshape(b, c, f, t2, 2).mean(dim=-1)
    rms_24 = torch.cat([torch.sqrt(p2[:, :, f0:f1, :].mean(dim=2, keepdim=True) + 1e-11) for f0, f1 in BARK_SLICES], dim=2)
    db_24 = 20.0 * torch.log10(rms_24.clamp(min=1e-6))
    idx_q = torch.round(((db_24 + 108.0) / 1.5).clamp(0.0, 84.0)).to(torch.uint8)
    db_hat = (idx_q.float() * 1.5 - 108.0) if quantize else db_24
    rms_hat = torch.pow(10.0, db_hat / 20.0).clamp(min=1e-5)
    env_half = torch.cat([rms_hat[:, :, bi : bi + 1, :].expand(b, c, f1 - f0, t2) for bi, (f0, f1) in enumerate(BARK_SLICES)], dim=2)
    env_full = F.interpolate(env_half, size=(f, t), mode="bilinear", align_corners=False).clamp(min=1e-5)
    log_env_64 = F.interpolate((db_hat + 60.0) / 40.0, size=(LATENT_F, t2), mode="bilinear", align_corners=False)
    return env_full, log_env_64, idx_q


def reconstruct_bark_envelope(env_idx: torch.Tensor, t_full: int) -> tuple[torch.Tensor, torch.Tensor]:
    b, c, _, t2 = env_idx.shape
    db_hat = env_idx.float() * 1.5 - 108.0
    rms_hat = torch.pow(10.0, db_hat / 20.0).clamp(min=1e-5)
    env_half = torch.cat([rms_hat[:, :, bi : bi + 1, :].expand(b, c, f1 - f0, t2) for bi, (f0, f1) in enumerate(BARK_SLICES)], dim=2)
    env_full = F.interpolate(env_half, size=(MDCT_HOP, t_full), mode="bilinear", align_corners=False).clamp(min=1e-5)
    log_env_64 = F.interpolate((db_hat + 60.0) / 40.0, size=(LATENT_F, t2), mode="bilinear", align_corners=False)
    return env_full, log_env_64


class TFConvNeXtBlock(nn.Module):
    def __init__(self, ch: int, k_f: int = 5, k_t: int = 5, dil_f: int = 1, dil_t: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, (k_f, k_t), padding=((k_f - 1) * dil_f // 2, (k_t - 1) * dil_t // 2), dilation=(dil_f, dil_t), groups=ch)
        self.norm = nn.GroupNorm(8, ch)
        self.pw1, self.pw2 = nn.Conv2d(ch, ch * 2, 1), nn.Conv2d(ch * 2, ch, 1)
        self.gamma = nn.Parameter(torch.full((1, ch, 1, 1), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))


class AudioV6ImportanceController(nn.Module):
    """Encode-Only System 2: Qwen3-Omni (2048-d) + Bark Envelope -> 8-level Perceptual Gain Map."""

    def __init__(self, s2_dim: int = 2048) -> None:
        super().__init__()
        self.s2_proj = nn.Sequential(nn.Conv1d(s2_dim, 64, 1), nn.GELU(), nn.Conv1d(64, 32, 3, padding=1), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Conv2d(34, 48, (5, 3), padding=(2, 1)), nn.GELU(),
            nn.Conv2d(48, 32, (3, 3), padding=(1, 1)), nn.GELU(),
            nn.Conv2d(32, len(AUD6_GAIN_LUT), 1),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        with torch.no_grad():
            self.fuse[-1].bias.copy_(torch.tensor([-0.6, -0.2, 0.5, 0.4, 0.0, -0.4, -0.8, -1.2]))

    def forward(self, log_env_64: torch.Tensor, s2_seq: torch.Tensor | None = None) -> torch.Tensor:
        b, _, f64, t2 = log_env_64.shape
        if s2_seq is not None:
            s2_2d = F.interpolate(self.s2_proj(s2_seq.float()), size=t2, mode="linear", align_corners=False).unsqueeze(2).expand(b, 32, f64, t2)
        else:
            s2_2d = torch.zeros((b, 32, f64, t2), device=log_env_64.device, dtype=log_env_64.dtype)
        return self.fuse(torch.cat([log_env_64, s2_2d], dim=1))


class OmniAudioV6Net(nn.Module):
    """Unified 48 kHz Native Stereo Neural MDCT Codec (~8.8M total / ~4.6M viewer decoder)."""

    def __init__(self, base_ch: int = 96, latent_ch: int = LATENT_CH) -> None:
        super().__init__()
        self.base_ch, self.latent_ch = base_ch, latent_ch
        self.mdct = OrthogonalMDCT(MDCT_N)
        self.register_buffer("gain_lut", torch.tensor(AUD6_GAIN_LUT, dtype=torch.float32), persistent=False)

        init_s = torch.exp(torch.linspace(math.log(0.28), math.log(4.20), NUM_QP))
        self.q_enc = nn.Parameter(init_s.unsqueeze(1).repeat(1, latent_ch))
        self.q_dec = nn.Parameter((1.0 / init_s).unsqueeze(1).repeat(1, latent_ch))
        f_prior = (1.15 - 0.55 * (torch.linspace(0.0, 24.0, LATENT_F) / 24.0).pow(1.4)).clamp(0.45, 1.25)
        self.q_freq_enc = nn.Parameter(f_prior.unsqueeze(0).repeat(NUM_QP, 1))
        self.q_freq_dec = nn.Parameter((1.0 / f_prior).unsqueeze(0).repeat(NUM_QP, 1))
        self.s2_controller = AudioV6ImportanceController()

        c1, c2, c3 = base_ch // 2, base_ch, int(base_ch * 1.5)
        self.enc_stem = nn.Conv2d(4, c1, (5, 3), stride=(2, 1), padding=(2, 1))
        self.enc_b1 = nn.Sequential(TFConvNeXtBlock(c1, 5, 3), TFConvNeXtBlock(c1, 3, 5))
        self.enc_d2 = nn.Conv2d(c1, c2, (4, 4), stride=(2, 2), padding=(1, 1))
        self.enc_b2 = nn.Sequential(TFConvNeXtBlock(c2, 5, 3), TFConvNeXtBlock(c2, 5, 5, dil_f=2))
        self.enc_d3 = nn.Conv2d(c2, c3, (4, 3), stride=(2, 1), padding=(1, 1))
        self.enc_b3 = nn.Sequential(TFConvNeXtBlock(c3, 5, 5), TFConvNeXtBlock(c3, 5, 5, dil_f=2, dil_t=2), TFConvNeXtBlock(c3, 3, 3))
        self.enc_out = nn.Conv2d(c3, latent_ch, 3, padding=1)

        self.dec_in = nn.Conv2d(latent_ch + 2, c3, 3, padding=1)
        self.dec_b3 = nn.Sequential(TFConvNeXtBlock(c3, 5, 5), TFConvNeXtBlock(c3, 5, 5, dil_f=2, dil_t=2), TFConvNeXtBlock(c3, 3, 3))
        self.dec_u2 = nn.ConvTranspose2d(c3, c2, (4, 3), stride=(2, 1), padding=(1, 1))
        self.dec_b2 = nn.Sequential(TFConvNeXtBlock(c2, 5, 3), TFConvNeXtBlock(c2, 5, 5, dil_f=2))
        self.dec_u1 = nn.ConvTranspose2d(c2, c1, (4, 4), stride=(2, 2), padding=(1, 1))
        self.dec_b1 = nn.Sequential(TFConvNeXtBlock(c1, 5, 3), TFConvNeXtBlock(c1, 3, 5))
        self.dec_u0 = nn.ConvTranspose2d(c1, c1, (4, 3), stride=(2, 1), padding=(1, 1))
        self.dec_refine = nn.Sequential(TFConvNeXtBlock(c1, 5, 3), nn.Conv2d(c1, 3, 3, padding=1))

    def encode_latents(self, wav_b2n: torch.Tensor, qp: torch.Tensor, s2_seq: torch.Tensor | None = None, quantize_env: bool = True) -> dict[str, torch.Tensor]:
        ms = torch.cat([0.5 * (wav_b2n[:, 0:1] + wav_b2n[:, 1:2]), 0.5 * (wav_b2n[:, 0:1] - wav_b2n[:, 1:2])], dim=1)
        spec_ms, orig_len = self.mdct(ms)
        env_full, log_env_64, env_idx = compute_bark_envelope(spec_ms, quantize=quantize_env)
        x_norm = torch.asinh(spec_ms / env_full)
        log_env_512 = F.interpolate(log_env_64, size=(MDCT_HOP, spec_ms.shape[-1]), mode="bilinear", align_corners=False)

        h = self.enc_b1(F.gelu(self.enc_stem(torch.cat([x_norm, log_env_512], dim=1))))
        h = self.enc_b2(F.gelu(self.enc_d2(h)))
        y_raw = self.enc_out(self.enc_b3(F.gelu(self.enc_d3(h))))

        s2_logits = self.s2_controller(log_env_64, s2_seq)
        if self.training:
            probs = F.gumbel_softmax(s2_logits, tau=0.65, hard=True, dim=1)
            g_map, g_idx = (probs * self.gain_lut.view(1, -1, 1, 1)).sum(dim=1, keepdim=True), probs.argmax(dim=1)
        else:
            g_idx = s2_logits.argmax(dim=1)
            g_map = self.gain_lut[g_idx].unsqueeze(1)

        qe = self.q_enc[qp].clamp(0.08, 12.0).view(-1, self.latent_ch, 1, 1)
        qfe = self.q_freq_enc[qp].clamp(0.20, 4.0).view(-1, 1, LATENT_F, 1)
        return {"y_scaled": y_raw * qe * qfe * g_map, "env_idx": env_idx, "g_idx": g_idx, "g_map": g_map, "spec_ms": spec_ms, "orig_len": torch.tensor(orig_len, device=wav_b2n.device)}

    def decode_latents(self, y_hat: torch.Tensor, qp: torch.Tensor, env_idx: torch.Tensor, g_idx: torch.Tensor, orig_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        env_full, log_env_64 = reconstruct_bark_envelope(env_idx, t_full=int(env_idx.shape[-1]) * 2)
        g_map = self.gain_lut[g_idx.long()].unsqueeze(1)
        qd = self.q_dec[qp].clamp(0.05, 16.0).view(-1, self.latent_ch, 1, 1)
        qfd = self.q_freq_dec[qp].clamp(0.20, 5.0).view(-1, 1, LATENT_F, 1)
        y_rec = (y_hat / g_map.clamp(min=0.3)) * qd * qfd

        h = self.dec_b3(F.gelu(self.dec_in(torch.cat([y_rec, log_env_64], dim=1))))
        h = self.dec_b2(F.gelu(self.dec_u2(h)))
        h = self.dec_b1(F.gelu(self.dec_u1(h)))
        out3 = self.dec_refine(F.gelu(self.dec_u0(h)))
        shimmer = torch.sigmoid(out3[:, 2:3] - 2.5) * 0.35
        hf_mask = ((torch.linspace(0.0, 1.0, MDCT_HOP, device=y_hat.device, dtype=y_hat.dtype).view(1, 1, MDCT_HOP, 1) - 0.42) / 0.18).clamp(0.0, 1.0)
        noise = torch.randn_like(out3[:, :2]) if self.training else torch.randn(out3[:, :2].shape, generator=torch.Generator(device="cpu").manual_seed(20260601), dtype=torch.float32).to(y_hat.device, dtype=y_hat.dtype)
        spec_ms_hat = torch.sinh(out3[:, :2].clamp(-4.5, 4.5)) * env_full + (shimmer * hf_mask * noise * env_full)
        ms_wav = self.mdct.inverse(spec_ms_hat, orig_len=orig_len)
        return torch.cat([ms_wav[:, 0:1] + ms_wav[:, 1:2], ms_wav[:, 0:1] - ms_wav[:, 1:2]], dim=1), spec_ms_hat

    def forward_train(self, wav_b2n: torch.Tensor, qp: torch.Tensor, s2_seq: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        enc = self.encode_latents(wav_b2n, qp=qp, s2_seq=s2_seq, quantize_env=True)
        y = enc["y_scaled"].clamp(-float(V6_MAX_SYM), float(V6_MAX_SYM))
        y_ste, y_noisy = y + (torch.round(y) - y).detach(), y + torch.empty_like(y).uniform_(-0.5, 0.5)
        _, _, h, w = y.shape
        yp = F.pad(y_noisy, (0, (4 - (w % 4)) % 4, 0, (4 - (h % 4)) % 4), mode="constant", value=0.0)
        sigma = F.interpolate(torch.sqrt(F.avg_pool2d(yp.pow(2), 4, 4) + 1e-4), size=(yp.shape[2], yp.shape[3]), mode="nearest")[:, :, :h, :w].clamp(0.14, 24.0)
        inv_s = 1.0 / (sigma * math.sqrt(2.0))
        prob = 0.5 * (torch.erf((y_noisy.abs() + 0.5) * inv_s) - torch.erf((y_noisy.abs() - 0.5) * inv_s))
        kbps_est = (-torch.log2(prob.clamp(min=1e-7)).sum(dim=(1, 2, 3)) / max(1e-3, float(wav_b2n.shape[-1]) / float(AUDIO_V4_SAMPLE_RATE))) / 1000.0 + 2.2
        wav_hat, spec_ms_hat = self.decode_latents(y_ste, qp=qp, env_idx=enc["env_idx"], g_idx=enc["g_idx"], orig_len=int(wav_b2n.shape[-1]))
        return {"wav_hat": wav_hat, "spec_ms_orig": enc["spec_ms"], "spec_ms_hat": spec_ms_hat, "kbps_est": kbps_est, "y_q": torch.round(y), "g_map": enc["g_map"]}

    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        torch.save({
            "version": 6, "arch": "omni_audio_v6_mdct_tf", "base_ch": self.base_ch, "latent_ch": self.latent_ch,
            "state_dict": {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in self.state_dict().items()},
            "meta": extra_meta or {},
        }, str(tmp))
        tmp.replace(p)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "OmniAudioV6Net":
        raw = torch.load(str(path), map_location="cpu", weights_only=False)
        m = cls(base_ch=int(raw.get("base_ch", 96)), latent_ch=int(raw.get("latent_ch", LATENT_CH)))
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in raw["state_dict"].items()}, strict=True)
        return m.to(device).eval()
