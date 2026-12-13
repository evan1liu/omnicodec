"""Differentiable 2025-2026 Human-Perception & Auditory-Masking Audio Losses for OmniAudio-V5.

1. `DifferentiableAudioboxLoss`: Live gradients through frozen Meta 2025 `facebook/audiobox-aesthetics`
   (trained on tens of thousands of real human listening ratings across speech, music, and SFX)
   optimizing Production Quality (`PQ`), Content Enjoyment (`CE`), Production Complexity (`PC`),
   Content Usefulness (`CU`) + all 13 WavLM human-perceptual layers!
2. `PsychoacousticMaskedAudioLoss`: 48 kHz human-ear ISO-226 sensitivity + Schroeder auditory masking
   across 5 STFT resolutions + Mid/Side stereo soundstage + sharp transient attack preservation!
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from omnicodec.neural.audio_qwen3_omni import downsample_48k_to_16k


class DifferentiableAudioboxLoss(nn.Module):
    """Live Differentiable Meta 2025 Audiobox Aesthetics Human-Listening Loss."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        from audiobox_aesthetics.infer import initialize_predictor

        m = initialize_predictor().model.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.model = m
        self.axes_name = list(m.axes_name)

    def _extract_scores_and_feats(self, wav_16k: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        m = self.model
        wav_n = F.layer_norm(wav_16k.float(), wav_16k.shape)
        (_, all_out), embed_pad = m.wavlm_model.extract_features(
            source=wav_n,
            padding_mask=torch.zeros_like(wav_n, dtype=torch.bool),
            output_layer=m.nth_layer,
            ret_layer_results=True,
        )
        feats = torch.stack([g[0] for g in all_out], dim=-1).float()  # (T, B, C, L)
        embed_mask = (~embed_pad).unsqueeze(-1).float()
        denom = embed_mask.sum(dim=1).clamp(min=1.0)
        preds: dict[str, torch.Tensor] = {}
        for name in self.axes_name:
            if m.use_weighted_layer_sum:
                emb = torch.einsum("tbcl,l->btc", feats, F.softmax(m.layer_weights[name].float(), dim=-1))
            else:
                emb = feats[:, :, :, -1].transpose(1, 0)
            pooled = (emb * embed_mask).sum(dim=1) / denom
            if m.normalize_embed:
                pooled = F.normalize(pooled, dim=-1)
            preds[name] = m.proj_layer[name](pooled.to(next(m.proj_layer[name].parameters()).dtype)).squeeze(-1).float()
        return preds, feats

    def forward(self, wav_rec_48k: torch.Tensor, wav_ref_48k: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        rec_16 = downsample_48k_to_16k(wav_rec_48k)
        with torch.no_grad():
            ref_preds, ref_feats = self._extract_scores_and_feats(downsample_48k_to_16k(wav_ref_48k))
        rec_preds, rec_feats = self._extract_scores_and_feats(rec_16)

        score_loss = (
            1.5 * F.relu(ref_preds["PQ"] - rec_preds["PQ"]).mean()
            + 1.0 * F.relu(ref_preds["CE"] - rec_preds["CE"]).mean()
            + 0.35 * (ref_preds["PC"] - rec_preds["PC"]).abs().mean()
            + 0.35 * F.relu(ref_preds["CU"] - rec_preds["CU"]).mean()
        )
        lw = 0.6 * F.softmax(self.model.layer_weights["PQ"].float(), dim=-1) + 0.4 * F.softmax(self.model.layer_weights["CE"].float(), dim=-1)
        feat_loss = ((rec_feats - ref_feats.detach()).abs().mean(dim=(0, 1, 2)) * lw).sum()
        return score_loss + 2.5 * feat_loss, {
            "pq_delta": float((rec_preds["PQ"] - ref_preds["PQ"]).mean().detach().item()),
            "ce_delta": float((rec_preds["CE"] - ref_preds["CE"]).mean().detach().item()),
            "abx_feat": float(feat_loss.detach().item()),
        }


class PsychoacousticMaskedAudioLoss(nn.Module):
    """48 kHz Human-Ear ISO-226 + Auditory Masking + Stereo Mid/Side + Transient Loss."""

    def __init__(self, sample_rate: int = 48000) -> None:
        super().__init__()
        self.sr = int(sample_rate)
        self.fft_sizes = (256, 512, 1024, 2048, 4096)
        for n_fft in self.fft_sizes:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(n_fft), persistent=False)
            self.register_buffer(f"ear_{n_fft}", self._iso_ear_weight(n_fft, self.sr), persistent=False)
        spread = torch.tensor([0.08, 0.22, 0.55, 1.0, 0.70, 0.35, 0.14], dtype=torch.float32)
        self.register_buffer("spread_kern", (spread / spread.sum()).view(1, 1, -1), persistent=False)

    @staticmethod
    def _iso_ear_weight(n_fft: int, sr: int) -> torch.Tensor:
        freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
        f_khz = freqs / 1000.0
        voice_peak = 1.0 + 0.9 * torch.exp(-0.5 * ((torch.log1p(f_khz) - math.log1p(2.2)) / 0.75) ** 2)
        ultra_roll = torch.sigmoid(-(f_khz - 17.0) * 0.75) * 0.75 + 0.25
        sub_roll = torch.sigmoid((freqs - 35.0) * 0.08) * 0.6 + 0.4
        w = voice_peak * ultra_roll * sub_roll
        return (w / w.mean()).view(1, -1, 1)

    def _masked_stft_loss(self, rec: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        tot, sk = rec.new_tensor(0.0), self.spread_kern.to(rec.device)
        for n_fft in self.fft_sizes:
            hop, p_half = n_fft // 4, n_fft // 2
            win, ear = getattr(self, f"win_{n_fft}").to(rec.device), getattr(self, f"ear_{n_fft}").to(rec.device)
            r_mag = torch.stft(F.pad(rec, (p_half, p_half), mode="replicate"), n_fft=n_fft, hop_length=hop, window=win, center=False, return_complex=True).abs().clamp(min=1e-7)
            t_mag = torch.stft(F.pad(ref, (p_half, p_half), mode="replicate"), n_fft=n_fft, hop_length=hop, window=win, center=False, return_complex=True).abs().clamp(min=1e-7)
            with torch.no_grad():
                t_pow = t_mag.pow(2)
                b, fb, tb = t_pow.shape
                thr = F.conv1d(F.pad(t_pow.permute(0, 2, 1).reshape(b * tb, 1, fb), (3, 3), mode="replicate"), sk).reshape(b, tb, fb).permute(0, 2, 1)
                aud = 0.35 + 1.65 * torch.sigmoid(((t_pow / (thr * 0.15 + 1e-8)).clamp(0.0, 4.0) - 0.8) * 2.2)
                w = ear * aud
                w = w / w.mean().clamp(min=1e-6)
            log_l1 = ((torch.log(r_mag) - torch.log(t_mag)).abs() * w).mean()
            mag_sc = (torch.norm((t_mag - r_mag) * w.sqrt(), p="fro", dim=(1, 2)) / torch.norm(t_mag * w.sqrt(), p="fro", dim=(1, 2)).clamp(min=1e-5)).mean()
            tot = tot + log_l1 + 0.5 * mag_sc
        return tot / float(len(self.fft_sizes))

    def forward(self, wav_rec_48k: torch.Tensor, wav_ref_48k: torch.Tensor) -> torch.Tensor:
        l_mid = self._masked_stft_loss(0.5 * (wav_rec_48k[:, 0] + wav_rec_48k[:, 1]), 0.5 * (wav_ref_48k[:, 0] + wav_ref_48k[:, 1]))
        l_side = self._masked_stft_loss(0.5 * (wav_rec_48k[:, 0] - wav_rec_48k[:, 1]), 0.5 * (wav_ref_48k[:, 0] - wav_ref_48k[:, 1]))
        l_trans = F.l1_loss(wav_rec_48k[:, :, 1:] - wav_rec_48k[:, :, :-1], wav_ref_48k[:, :, 1:] - wav_ref_48k[:, :, :-1])
        return l_mid + 0.45 * l_side + 4.0 * l_trans
