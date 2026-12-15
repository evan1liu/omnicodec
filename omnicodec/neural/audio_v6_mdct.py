"""OmniAudio-V6.3 Core Neural Model: Zero-Noise Psychoacoustic 48 kHz Stereo MDCT + Intensity Stereo + Qwen3-Omni."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omnicodec.neural.audio_moss_v4 import AUDIO_V4_SAMPLE_RATE

MDCT_N, MDCT_HOP = 1024, 512
F_CODED, SIDE_BAND_CUT, F_SIDE_CODED, F_SBR_TOP = 288, 18, 96, 448
NUM_BARK_BANDS, NUM_HI_BANDS, NUM_QP, V6_MAX_SYM = 25, 7, 64, 127
ENV_DB_MIN, ENV_DB_STEP, ENV_DB_MAX_IDX = -92.5, 2.5, 43
TR_DB_MIN, TR_DB_STEP, TR_MAX_IDX = -10.5, 1.5, 14
LAPLACE_PRIOR_CAL = 0.62

# Quality-safe symmetric 8-level System-2 Perceptual Step Multiplier LUT (NEVER collapses to 3.2x!)
AUD6_STEP_LUT = np.array([0.65, 0.76, 0.88, 1.00, 1.14, 1.30, 1.48, 1.70], dtype=np.float32)

_BARK_EDGES_HZ = (
    0, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480,
    1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12500, 16500, 24000,
)
_INIT_SMR_DB = (
    -16.5, -17.5, -18.5, -18.5, -19.5, -19.5, -20.5, -20.5, -20.5, -20.5, -20.5, -20.5,
    -19.5, -19.5, -18.5, -17.5, -16.5, -16.0, -15.0, -14.5, -13.5, -12.5, -11.5, -10.5, -9.5,
)


def build_bark_bin_slices(n_bins: int = MDCT_HOP, sr: int = AUDIO_V4_SAMPLE_RATE) -> list[tuple[int, int]]:
    nyq, edges = sr / 2.0, [0]
    for hz in _BARK_EDGES_HZ[1:-1]:
        edges.append(max(edges[-1] + 1, min(n_bins - (NUM_BARK_BANDS - len(edges)), int(round((hz / nyq) * n_bins)))))
    edges.append(n_bins)
    return [(edges[i], edges[i + 1]) for i in range(NUM_BARK_BANDS)]


BARK_SLICES = build_bark_bin_slices()


def _build_iso226_constants() -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(NUM_BARK_BANDS, dtype=np.float64)
    dz = idx[:, None] - idx[None, :]
    spread = np.power(10.0, np.where(dz >= 0.0, -14.0 * dz, 25.0 * dz) / 10.0)
    f_c = np.clip(np.array([(a + b) * 0.5 * 46.875 / 1000.0 for a, b in BARK_SLICES], dtype=np.float64), 0.05, 24.0)
    ath_db = 3.64 * np.power(f_c, -0.8) - 6.5 * np.exp(-0.6 * (f_c - 3.3) ** 2) + 1e-3 * np.power(f_c, 4.0)
    return spread, np.power(10.0, (ath_db - 124.0) / 10.0)


ISO_SPREAD_NP, ISO_ATH_P_NP = _build_iso226_constants()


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


def _expand_bark_piecewise(val_b: torch.Tensor, slices: list[tuple[int, int]] = BARK_SLICES) -> torch.Tensor:
    b, c, _, t = val_b.shape
    return torch.cat([val_b[:, :, bi : bi + 1, :].expand(b, c, f1 - f0, t) for bi, (f0, f1) in enumerate(slices)], dim=2)


def compute_v63_sideinfo(spec_ms: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute transient-preserving Bark envelopes (21.3 ms + 10.67 ms transient delta) & >4.5 kHz Intensity Stereo."""
    b, _, _, t = spec_ms.shape
    t2, t4 = t // 2, t // 4
    rms_b = torch.sqrt(torch.cat([spec_ms.pow(2)[:, :, f0:f1, :].mean(dim=2, keepdim=True) for f0, f1 in BARK_SLICES], dim=2) + 1e-12)
    rms_m2 = rms_b[:, 0:1].reshape(b, 1, NUM_BARK_BANDS, t2, 2).mean(dim=-1)
    idx_m2 = torch.round(((20.0 * torch.log10(rms_m2.clamp(min=1e-6)) - ENV_DB_MIN) / ENV_DB_STEP).clamp(0.0, float(ENV_DB_MAX_IDX))).to(torch.uint8)
    rms_s2 = rms_b[:, 1:2, :SIDE_BAND_CUT, :].reshape(b, 1, SIDE_BAND_CUT, t2, 2).mean(dim=-1)
    idx_s2 = torch.round(((20.0 * torch.log10(rms_s2.clamp(min=1e-6)) - ENV_DB_MIN) / ENV_DB_STEP).clamp(0.0, float(ENV_DB_MAX_IDX))).to(torch.uint8)

    fr_rms = torch.sqrt(spec_ms[:, 0:1].pow(2).mean(dim=2, keepdim=True) + 1e-12)
    fr_2 = fr_rms.reshape(b, 1, 1, t2, 2).mean(dim=-1, keepdim=True).expand(b, 1, 1, t2, 2).reshape(b, 1, 1, t)
    tr_db = (20.0 * torch.log10((fr_rms / (fr_2 + 1e-6)).clamp(0.15, 6.5))).clamp(TR_DB_MIN, -TR_DB_MIN)
    tr_q = torch.round((tr_db - TR_DB_MIN) / TR_DB_STEP).clamp(0.0, float(TR_MAX_IDX)).to(torch.uint8)

    spec_l, spec_r = spec_ms[:, 0:1] + spec_ms[:, 1:2], spec_ms[:, 0:1] - spec_ms[:, 1:2]
    rms_l = torch.cat([torch.sqrt(spec_l.pow(2)[:, :, f0:f1, :].mean(dim=2, keepdim=True) + 1e-12) for f0, f1 in BARK_SLICES[SIDE_BAND_CUT:]], dim=2)
    rms_r = torch.cat([torch.sqrt(spec_r.pow(2)[:, :, f0:f1, :].mean(dim=2, keepdim=True) + 1e-12) for f0, f1 in BARK_SLICES[SIDE_BAND_CUT:]], dim=2)
    theta_q = torch.round((torch.atan2(rms_r.reshape(b, 1, NUM_HI_BANDS, t4, 4).mean(-1), rms_l.reshape(b, 1, NUM_HI_BANDS, t4, 4).mean(-1)) / (math.pi * 0.5)) * 14.0).clamp(0.0, 14.0).to(torch.uint8)
    sm_q = torch.round(((rms_b[:, 1:2, SIDE_BAND_CUT:, :] / (rms_b[:, 0:1, SIDE_BAND_CUT:, :] + 1e-6)).reshape(b, 1, NUM_HI_BANDS, t4, 4).mean(-1).clamp(0.0, 1.5) / 1.5) * 15.0).clamp(0.0, 15.0).to(torch.uint8)
    return {"idx_m2": idx_m2, "idx_s2": idx_s2, "tr_q": tr_q, "theta_q": theta_q, "sm_q": sm_q}


def reconstruct_v63_envelopes(idx_m2: torch.Tensor, idx_s2: torch.Tensor, tr_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    db_m2, db_s2 = idx_m2.float() * ENV_DB_STEP + ENV_DB_MIN, idx_s2.float() * ENV_DB_STEP + ENV_DB_MIN
    tr_g = torch.pow(10.0, (tr_q.float() * TR_DB_STEP + TR_DB_MIN) / 20.0)
    # Apply broadband transient gain strictly below 6.4 kHz (bands 0..19) so bass attacks NEVER boost high-freq SBR hiss!
    tr_band = torch.cat([tr_g.expand(-1, -1, 20, -1), tr_g.clamp(0.65, 1.15).expand(-1, -1, NUM_BARK_BANDS - 20, -1)], dim=2)
    rms_m = (torch.pow(10.0, db_m2 / 20.0).repeat_interleave(2, dim=-1) * tr_band).clamp(min=3.0e-6)
    rms_s = (torch.pow(10.0, db_s2 / 20.0).repeat_interleave(2, dim=-1) * tr_g).clamp(min=3.0e-6)
    log_env_24 = (torch.cat([db_m2, F.pad(db_s2, (0, 0, 0, NUM_HI_BANDS), mode="constant", value=ENV_DB_MIN)], dim=1) + 55.0) / 35.0
    return rms_m, rms_s, log_env_24


class TFConvNeXtBlock(nn.Module):
    def __init__(self, ch: int, k_f: int = 5, k_t: int = 5, dil_f: int = 1, dil_t: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, (k_f, k_t), padding=((k_f - 1) * dil_f // 2, (k_t - 1) * dil_t // 2), dilation=(dil_f, dil_t), groups=ch)
        self.norm = nn.GroupNorm(8, ch)
        self.pw1, self.pw2 = nn.Conv2d(ch, ch * 2, 1), nn.Conv2d(ch * 2, ch, 1)
        self.gamma = nn.Parameter(torch.full((1, ch, 1, 1), 0.15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))


class AudioV6StepController(nn.Module):
    """Encode-Only System 2: Qwen3-Omni (2048-d) + QP + 24-band Bark Env -> 8-level Step Map `(B, 2, 8, 24, T/4)`."""

    def __init__(self, s2_dim: int = 2048) -> None:
        super().__init__()
        self.s2_proj = nn.Sequential(nn.Conv1d(s2_dim, 64, 1), nn.GELU(), nn.Conv1d(64, 32, 3, padding=1), nn.GELU())
        self.net = nn.Sequential(
            nn.Conv2d(35, 64, (5, 5), stride=(1, 2), padding=(2, 2)), nn.GELU(),
            nn.Conv2d(64, 64, (3, 3), padding=(1, 1)), nn.GELU(),
            nn.Conv2d(64, 2 * len(AUD6_STEP_LUT), 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([-1.0, -0.5, 0.2, 1.2, 0.2, -0.5, -1.0, -1.5]).repeat(2))

    def forward(self, log_env_24: torch.Tensor, qp: torch.Tensor, s2_seq: torch.Tensor | None = None) -> torch.Tensor:
        b, _, nb, t2 = log_env_24.shape
        qp_ch = (qp.float().view(b, 1, 1, 1) / float(NUM_QP - 1)).expand(b, 1, nb, t2).to(dtype=log_env_24.dtype)
        s2_2d = (F.interpolate(self.s2_proj(s2_seq.float()), size=t2, mode="linear", align_corners=False).to(dtype=log_env_24.dtype).unsqueeze(2).expand(b, 32, nb, t2)
                 if s2_seq is not None else torch.zeros((b, 32, nb, t2), device=log_env_24.device, dtype=log_env_24.dtype))
        return self.net(torch.cat([log_env_24, qp_ch, s2_2d], dim=1)).view(b, 2, len(AUD6_STEP_LUT), nb, t2 // 2)


class OmniAudioV6Net(nn.Module):
    """Zero-Noise Psychoacoustic 48 kHz Stereo Neural MDCT Codec (~2.8M viewer decoder = ~2.8 MB 8-bit!)."""

    def __init__(self, base_ch: int = 96) -> None:
        super().__init__()
        self.base_ch = int(base_ch)
        self.mdct = OrthogonalMDCT(MDCT_N)
        self.register_buffer("step_lut", torch.tensor(AUD6_STEP_LUT, dtype=torch.float32), persistent=False)
        self.register_buffer("iso_spread", torch.tensor(ISO_SPREAD_NP, dtype=torch.float32), persistent=False)
        self.register_buffer("iso_ath_p", torch.tensor(ISO_ATH_P_NP, dtype=torch.float32).view(1, 1, NUM_BARK_BANDS, 1), persistent=False)

        self.qp_step = nn.Parameter(torch.exp(torch.linspace(math.log(1.60), math.log(0.24), NUM_QP)))
        self.smr_db = nn.Parameter(torch.tensor(_INIT_SMR_DB, dtype=torch.float32))
        self.side_ratio = nn.Parameter(torch.tensor(1.42, dtype=torch.float32))
        self.deadzone = nn.Parameter(torch.tensor(0.22, dtype=torch.float32))
        self.s2_controller = AudioV6StepController()

        c1, c2 = base_ch, base_ch * 2
        self.dec_stem = nn.Conv2d(6, c1, (4, 3), stride=(2, 1), padding=(1, 1))
        self.dec_b1 = nn.Sequential(TFConvNeXtBlock(c1, 5, 3), TFConvNeXtBlock(c1, 3, 5))
        self.dec_d1 = nn.Conv2d(c1, c2, (4, 3), stride=(2, 1), padding=(1, 1))
        self.dec_b2 = nn.Sequential(TFConvNeXtBlock(c2, 5, 5), TFConvNeXtBlock(c2, 5, 5, dil_f=2, dil_t=2), TFConvNeXtBlock(c2, 5, 3, dil_f=4))
        self.dec_u1 = nn.ConvTranspose2d(c2, c1, (4, 3), stride=(2, 1), padding=(1, 1))
        self.dec_b3 = nn.Sequential(TFConvNeXtBlock(c1, 5, 3), TFConvNeXtBlock(c1, 3, 5))
        self.dec_out = nn.ConvTranspose2d(c1, 2, (4, 3), stride=(2, 1), padding=(1, 1))
        nn.init.zeros_(self.dec_out.weight)
        nn.init.zeros_(self.dec_out.bias)

    def _quantized_scalar_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        smr, qps, sr = self.smr_db.clamp(-24.0, -7.5), self.qp_step.clamp(0.18, 2.40), self.side_ratio.clamp(1.15, 1.85)
        if not self.training:
            smr, qps, sr = torch.round(smr * 4096.0) / 4096.0, torch.round(qps * 4096.0) / 4096.0, torch.round(sr * 4096.0) / 4096.0
        return smr, qps, sr

    def _compute_step_maps(self, qp: torch.Tensor, rms_m: torch.Tensor, rms_s: torch.Tensor, s2_mult: torch.Tensor, f_mid: int = F_CODED, f_side: int = F_SIDE_CODED) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        smr, qps, sr = self._quantized_scalar_params()
        q_s, s2_t = qps[qp].view(-1, 1, 1, 1), s2_mult.repeat_interleave(4, dim=-1)
        mask_p = torch.einsum("ij,bcjt->bcit", self.iso_spread.to(rms_m.dtype), rms_m.pow(2))
        thr_m_24 = torch.sqrt(mask_p * torch.pow(10.0, smr.view(1, 1, NUM_BARK_BANDS, 1) / 10.0) + self.iso_ath_p.to(rms_m.dtype)) * math.sqrt(12.0) * q_s
        step_m_24 = (thr_m_24 * s2_t[:, 0:1]).clamp(min=3.0e-6)
        s_ath = torch.sqrt(self.iso_ath_p[:, :, :SIDE_BAND_CUT, :].to(rms_m.dtype)) * (6.0 * q_s)
        step_s_18 = (torch.maximum(torch.minimum(thr_m_24[:, :, :SIDE_BAND_CUT, :] * sr, rms_s * (0.78 * q_s)), s_ath) * s2_t[:, 1:2, :SIDE_BAND_CUT, :]).clamp(min=3.0e-6)
        env_m_512 = _expand_bark_piecewise(rms_m, BARK_SLICES)
        step_m = _expand_bark_piecewise(step_m_24, BARK_SLICES)[:, :, :f_mid, :]
        step_s = _expand_bark_piecewise(torch.cat([step_s_18, step_s_18[:, :, -1:, :]], dim=2), BARK_SLICES[: SIDE_BAND_CUT + 1])[:, :, :f_side, :]
        env_s = _expand_bark_piecewise(torch.cat([rms_s, rms_s[:, :, -1:, :]], dim=2), BARK_SLICES[: SIDE_BAND_CUT + 1])[:, :, :f_side, :]
        return step_m, step_s, env_m_512, env_s

    def encode_mdct(self, wav_b2n: torch.Tensor, qp: torch.Tensor, s2_seq: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        ms = torch.cat([0.5 * (wav_b2n[:, 0:1] + wav_b2n[:, 1:2]), 0.5 * (wav_b2n[:, 0:1] - wav_b2n[:, 1:2])], dim=1)
        spec_ms, orig_len = self.mdct(ms)
        si = compute_v63_sideinfo(spec_ms)
        rms_m, rms_s, log_env_24 = reconstruct_v63_envelopes(si["idx_m2"], si["idx_s2"], si["tr_q"])
        logits = self.s2_controller(log_env_24, qp=qp, s2_seq=s2_seq)
        if self.training:
            probs = F.gumbel_softmax(logits, tau=0.65, hard=True, dim=2)
            s2_mult, s2_idx = (probs * self.step_lut.view(1, 1, -1, 1, 1)).sum(dim=2), probs.argmax(dim=2)
        else:
            s2_idx = logits.argmax(dim=2)
            s2_mult = self.step_lut[s2_idx]
        step_m, step_s, env_m_512, env_s_low = self._compute_step_maps(qp, rms_m, rms_s, s2_mult)
        dz = self.deadzone.clamp(0.12, 0.35)
        rm, rs = spec_ms[:, 0:1, :F_CODED, :] / step_m, spec_ms[:, 1:2, :F_SIDE_CODED, :] / step_s
        qm = (torch.sign(rm) * F.relu(rm.abs() - dz)).clamp(-float(V6_MAX_SYM), float(V6_MAX_SYM))
        qs = (torch.sign(rs) * F.relu(rs.abs() - dz)).clamp(-float(V6_MAX_SYM), float(V6_MAX_SYM))
        return {**si, "qm_cont": qm, "qs_cont": qs, "step_m": step_m, "step_s": step_s, "env_m_512": env_m_512, "env_s_low": env_s_low,
                "s2_idx": s2_idx, "s2_mult": s2_mult, "spec_ms": spec_ms, "orig_len": torch.tensor(orig_len, device=wav_b2n.device)}

    def _run_restorer(self, dec_in: torch.Tensor, chunk_t: int = 1536, halo_t: int = 32) -> torch.Tensor:
        t_tot = int(dec_in.shape[-1])
        if self.training or t_tot <= chunk_t:
            h1 = self.dec_b1(F.gelu(self.dec_stem(dec_in)))
            return self.dec_out(self.dec_b3(h1 + F.gelu(self.dec_u1(self.dec_b2(F.gelu(self.dec_d1(h1)))))))
        parts = []
        for t0 in range(0, t_tot, chunk_t):
            t1, c0, c1 = min(t_tot, t0 + chunk_t), max(0, t0 - halo_t), min(t_tot, min(t_tot, t0 + chunk_t) + halo_t)
            h1 = self.dec_b1(F.gelu(self.dec_stem(dec_in[:, :, :, c0:c1])))
            out = self.dec_out(self.dec_b3(h1 + F.gelu(self.dec_u1(self.dec_b2(F.gelu(self.dec_d1(h1)))))))
            parts.append(out[:, :, :, (t0 - c0) : (t1 - c0)])
        return torch.cat(parts, dim=-1)

    def decode_mdct(self, qm_hat: torch.Tensor, qs_hat: torch.Tensor, qp: torch.Tensor, idx_m2: torch.Tensor, idx_s2: torch.Tensor, tr_q: torch.Tensor, theta_q: torch.Tensor, sm_q: torch.Tensor, s2_idx: torch.Tensor, orig_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, f_mid, t_full = qm_hat.shape
        f_side = int(qs_hat.shape[2])
        rms_m, rms_s, log_env_24 = reconstruct_v63_envelopes(idx_m2, idx_s2, tr_q)
        step_m, step_s, env_m_512, env_s_low = self._compute_step_maps(qp, rms_m, rms_s, self.step_lut[s2_idx.long()], f_mid=f_mid, f_side=f_side)
        dz = self.deadzone.clamp(0.12, 0.35)
        qm_nz, qs_nz = (qm_hat.abs() > 0.5).to(qm_hat.dtype), (qs_hat.abs() > 0.5).to(qs_hat.dtype)
        rec_m_core = (qm_hat + torch.sign(qm_hat) * (0.42 * dz * qm_nz)) * step_m
        rec_s_core = (qs_hat + torch.sign(qs_hat) * (0.42 * dz * qs_nz)) * step_s

        # 1) Phase-Coherent Harmonic SBR on Mid 13.5..21.0 kHz — ZERO white-noise injection!
        sbr_src, sbr_parts = rec_m_core[:, :, f_mid - max(0, F_SBR_TOP - f_mid) : f_mid, :], []
        for f0, f1 in BARK_SLICES:
            s0, s1 = max(f0, f_mid), min(f1, F_SBR_TOP)
            if s1 > s0:
                sl = sbr_src[:, :, s0 - f_mid : s1 - f_mid, :]
                sbr_parts.append(sl * (env_m_512[:, :, s0:s1, :] / torch.sqrt(sl.pow(2).mean(dim=2, keepdim=True) + 1e-12)).clamp(0.0, 2.2))
        rec_m = torch.cat([rec_m_core, *sbr_parts, torch.zeros((b, 1, MDCT_HOP - F_SBR_TOP, t_full), device=qm_hat.device, dtype=qm_hat.dtype)], dim=2)

        # 2) Binaural Intensity Stereo + Clean 1-Frame Decorrelated Width on Side 4.5..21.0 kHz!
        th = (theta_q.float() / 14.0 * (math.pi * 0.5)).repeat_interleave(4, dim=-1)[:, :, :, :t_full]
        sm = (sm_q.float() / 15.0 * 1.5).repeat_interleave(4, dim=-1)[:, :, :, :t_full]
        pan_hi = ((torch.cos(th) - torch.sin(th)) / (torch.cos(th) + torch.sin(th) + 1e-6)).to(qm_hat.dtype)
        pan_ext = _expand_bark_piecewise(pan_hi, BARK_SLICES[SIDE_BAND_CUT:])[:, :, (f_side - BARK_SLICES[SIDE_BAND_CUT][0]) :, :]
        sm_ext = _expand_bark_piecewise(sm.to(qm_hat.dtype), BARK_SLICES[SIDE_BAND_CUT:])[:, :, (f_side - BARK_SLICES[SIDE_BAND_CUT][0]) :, :]
        m_hi = rec_m[:, :, f_side:, :]
        m_hi_del = torch.cat([torch.zeros_like(m_hi[:, :, :, :1]), m_hi[:, :, :, :-1]], dim=-1)
        rec_s = torch.cat([rec_s_core, m_hi * pan_ext + m_hi_del * (torch.sqrt(F.relu(sm_ext.pow(2) - pan_ext.pow(2)) + 1e-12) * 0.85)], dim=2)
        spec_hat = torch.cat([rec_m, rec_s], dim=1)

        # 3) System-1 Residual MDCT Refiner (masked to active frames so silence stays dead-silent!)
        env_ms = torch.cat([env_m_512, torch.cat([env_s_low, (env_m_512[:, :, f_side:, :] * sm_ext.clamp(min=0.05)).clamp(min=3.0e-6)], dim=2)], dim=1)
        log_env_512 = _expand_bark_piecewise(log_env_24.repeat_interleave(2, dim=-1), BARK_SLICES)
        nz_512 = torch.cat([F.pad(qm_nz, (0, 0, 0, MDCT_HOP - f_mid)), F.pad(qs_nz, (0, 0, 0, MDCT_HOP - f_side))], dim=1)
        has_e = (env_m_512 > 1.5e-5).to(qm_hat.dtype)
        spec_clean = spec_hat + (self._run_restorer(torch.cat([torch.asinh(spec_hat / env_ms), log_env_512, nz_512], dim=1)).clamp(-2.0, 2.0) * env_ms * has_e)

        if f_mid < F_SBR_TOP:
            sbr_out = []
            for f0, f1 in BARK_SLICES:
                s0, s1 = max(f0, f_mid), min(f1, F_SBR_TOP)
                if s1 > s0:
                    cur = spec_clean[:, 0:1, s0:s1, :]
                    g = (env_m_512[:, :, s0:s1, :] / torch.sqrt(cur.pow(2).mean(dim=2, keepdim=True) + 1e-12)).clamp(0.85, 1.15)
                    sbr_out.append(cur * (1.0 + (g - 1.0) * has_e[:, :, s0:s1, :]))
            spec_clean = torch.cat([torch.cat([spec_clean[:, 0:1, :f_mid, :], *sbr_out, spec_clean[:, 0:1, F_SBR_TOP:, :]], dim=2), spec_clean[:, 1:2]], dim=1)

        ms_wav = self.mdct.inverse(spec_clean, orig_len=orig_len)
        return torch.cat([ms_wav[:, 0:1] + ms_wav[:, 1:2], ms_wav[:, 0:1] - ms_wav[:, 1:2]], dim=1), spec_clean

    @staticmethod
    def _laplace_block_bits(q_noisy: torch.Tensor, prior_b: torch.Tensor) -> torch.Tensor:
        b_s, aq = prior_b.clamp(0.06, 32.0), q_noisy.abs()
        prob = torch.where(aq < 0.5, 1.0 - torch.exp(-0.5 / b_s), 0.5 * (torch.exp(-F.relu(aq - 0.5) / b_s) - torch.exp(-(aq + 0.5) / b_s))).clamp(min=1e-7)
        act_mask = F.interpolate(torch.sigmoid((F.max_pool2d(aq, 4, 4) - 0.45) * 12.0), size=(q_noisy.shape[2], q_noisy.shape[3]), mode="nearest")
        return (-torch.log2(prob) * act_mask).sum(dim=(1, 2, 3))

    def forward_train(self, wav_b2n: torch.Tensor, qp: torch.Tensor, s2_seq: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        enc = self.encode_mdct(wav_b2n, qp=qp, s2_seq=s2_seq)
        qm, qs = enc["qm_cont"], enc["qs_cont"]
        qm_ste, qs_ste = qm + (torch.round(qm) - qm).detach(), qs + (torch.round(qs) - qs).detach()
        bits_tot = self._laplace_block_bits(qm + torch.empty_like(qm).uniform_(-0.5, 0.5), (enc["env_m_512"][:, :, :F_CODED, :] / enc["step_m"]) * LAPLACE_PRIOR_CAL) + self._laplace_block_bits(qs + torch.empty_like(qs).uniform_(-0.5, 0.5), (enc["env_s_low"] / enc["step_s"]) * LAPLACE_PRIOR_CAL)
        kbps_est = (bits_tot / max(1e-3, float(wav_b2n.shape[-1]) / float(AUDIO_V4_SAMPLE_RATE))) / 1000.0 + 7.5
        wav_hat, spec_hat = self.decode_mdct(qm_ste, qs_ste, qp=qp, idx_m2=enc["idx_m2"], idx_s2=enc["idx_s2"], tr_q=enc["tr_q"], theta_q=enc["theta_q"], sm_q=enc["sm_q"], s2_idx=enc["s2_idx"], orig_len=int(wav_b2n.shape[-1]))
        return {"wav_hat": wav_hat, "spec_ms_orig": enc["spec_ms"], "spec_ms_hat": spec_hat, "kbps_est": kbps_est, "s2_mult": enc["s2_mult"]}

    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        torch.save({"version": 63, "arch": "omni_audio_v63_psycho_mdct", "base_ch": self.base_ch,
                    "state_dict": {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in self.state_dict().items()},
                    "meta": extra_meta or {}}, str(tmp))
        tmp.replace(p)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "OmniAudioV6Net":
        raw = torch.load(str(path), map_location="cpu", weights_only=False)
        m = cls(base_ch=int(raw.get("base_ch", 96)))
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in raw["state_dict"].items()}, strict=True)
        return m.to(device).eval()
