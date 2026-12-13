"""OmniAudio-V5 System 2 Brain & Instant Per-File Adaptation Modules.

Encode-only Qwen3-Omni-30B-A3B Audio Tower (647.93M, Apache 2.0, 0 MB on viewers!) +
Human-Ear Dynamic Per-Moment Bit Depth (`AudioDepthController`) +
Instant Single-Pass Weight-Space Editing (`AudioHyperWeightEditor` -> `AudioDecoderWeightAdapter`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omnicodec.neural.audio_moss_v4 import AUDIO_V4_DOWNSAMPLE

QWEN3_OMNI_AUDIO_REPO = "evan1liu/omnicodec-weights"
QWEN3_OMNI_AUDIO_DIM = 2048
MOSS_RVQ_DIM = 512
MOSS_OUT_DIM = 768

# Fixed discrete per-frame RLFQ depths (0-ULP identical across all devices!)
# Raw 12.5 Hz x 10-bit rates: 0.00, 0.25, 0.50, 0.75, 1.00, 1.50, 2.25, 3.50 kbps
DEPTH_LUT: tuple[int, ...] = (0, 2, 4, 6, 8, 12, 18, 28)
NUM_DEPTH_LEVELS = len(DEPTH_LUT)
MAX_ACTIVE_NQ = DEPTH_LUT[-1]

FILE_CODE_DIM = 64
FILM_CODE_DIM = 64
CHUNK_DRIFT_DIM = 16
CHUNK_FRAMES = 32  # 2.56s per adaptive drift chunk


def find_or_download_qwen3_omni_audio() -> tuple[Path, Path]:
    repo_root = Path(__file__).resolve().parents[2]
    for base in (Path("models/base_weights"), Path("models"), repo_root / "models/base_weights", repo_root / "models", Path.home() / ".cache/omnicodec"):
        w_p, c_p = base / "qwen3_omni_audio_s2.safetensors", base / "qwen3_omni_audio_s2_config.json"
        if w_p.exists() and w_p.stat().st_size > 400_000_000 and c_p.exists():
            return w_p, c_p
    from huggingface_hub import hf_hub_download
    return (
        Path(hf_hub_download(QWEN3_OMNI_AUDIO_REPO, "base_weights/qwen3_omni_audio_s2.safetensors")),
        Path(hf_hub_download(QWEN3_OMNI_AUDIO_REPO, "base_weights/qwen3_omni_audio_s2_config.json")),
    )


def _slaney_mel_filterbank(sr: int = 16000, n_fft: int = 400, n_mels: int = 128, fmin: float = 0.0, fmax: float = 8000.0) -> torch.Tensor:
    f_sp, min_log_hz, logstep = 200.0 / 3.0, 1000.0, math.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    hz2m = lambda hz: np.where(hz >= min_log_hz, min_log_mel + np.log(np.maximum(hz, 1e-8) / min_log_hz) / logstep, hz / f_sp)
    m2hz = lambda m: np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    f_pts = m2hz(np.linspace(float(hz2m(np.array([fmin]))[0]), float(hz2m(np.array([fmax]))[0]), n_mels + 2))
    f_diff, slopes = np.diff(f_pts), f_pts[None, :] - freqs[:, None]
    fb = np.maximum(0.0, np.minimum(-slopes[:, :-2] / np.maximum(f_diff[:-1], 1e-12), slopes[:, 2:] / np.maximum(f_diff[1:], 1e-12)))
    fb *= (2.0 / np.maximum(f_pts[2 : n_mels + 2] - f_pts[:n_mels], 1e-12))[None, :]
    return torch.from_numpy(fb.T.astype(np.float32))


def downsample_48k_to_16k(wav_48k: torch.Tensor) -> torch.Tensor:
    mono = wav_48k.mean(dim=1) if wav_48k.ndim == 3 else wav_48k
    t = torch.arange(-7, 8, device=mono.device, dtype=torch.float32)
    sinc = torch.where(t == 0, torch.ones_like(t), torch.sin(2.0 * math.pi * 0.15625 * t) / (2.0 * math.pi * 0.15625 * t))
    kern = sinc * (0.5 - 0.5 * torch.cos(2.0 * math.pi * (t + 7.0) / 14.0))
    kern = (kern / kern.sum()).view(1, 1, -1)
    return F.conv1d(F.pad(mono.float().unsqueeze(1), (7, 7), mode="replicate"), kern, stride=3).squeeze(1)


def extract_psychoacoustic_frame_features(wav_48k: torch.Tensor, t_frames: int) -> torch.Tensor:
    """10 human-ear psychoacoustic cues per 80ms frame `(B, 10, T)` from 48 kHz stereo audio."""
    b, _, n = wav_48k.shape
    target_n = t_frames * AUDIO_V4_DOWNSAMPLE
    wav = F.pad(wav_48k.float(), (0, target_n - n), mode="replicate") if n < target_n else wav_48k[:, :, :target_n].float()
    mid = (0.5 * (wav[:, 0] + wav[:, 1])).reshape(b, t_frames, AUDIO_V4_DOWNSAMPLE)
    side = (0.5 * (wav[:, 0] - wav[:, 1])).reshape(b, t_frames, AUDIO_V4_DOWNSAMPLE)
    rms = mid.pow(2).mean(dim=-1).clamp(min=1e-10).sqrt()
    rms_db = (20.0 * torch.log10(rms) + 60.0) / 60.0
    peak_db = (20.0 * torch.log10(mid.abs().amax(dim=-1).clamp(min=1e-10)) + 60.0) / 60.0
    stereo_ratio = (side.pow(2).mean(dim=-1).clamp(min=1e-10).sqrt() / (rms + 1e-4)).clamp(0.0, 2.0)

    win = torch.hann_window(960, device=wav.device, dtype=torch.float32)
    spec = torch.fft.rfft(mid.reshape(b * t_frames, 4, 960) * win, dim=-1).abs().pow(2).reshape(b, t_frames, 4, 481)
    flux = torch.log1p((spec[:, :, 1:].sqrt() - spec[:, :, :-1].sqrt()).clamp(min=0.0).mean(dim=(-1, -2)) * 10.0)
    pm = spec.mean(dim=2).clamp(min=1e-12)
    e_bass = torch.log10(pm[:, :, 1:7].mean(dim=-1) + 1e-10) * 0.1 + 1.0
    e_voice = torch.log10(pm[:, :, 7:71].mean(dim=-1) + 1e-10) * 0.1 + 1.0
    e_pres = torch.log10(pm[:, :, 71:201].mean(dim=-1) + 1e-10) * 0.1 + 1.0
    e_air = torch.log10(pm[:, :, 201:401].mean(dim=-1) + 1e-10) * 0.1 + 1.0
    flatness = (torch.exp(torch.log(pm[:, :, 1:401]).mean(dim=-1)) / pm[:, :, 1:401].mean(dim=-1).clamp(min=1e-12)).clamp(0.0, 1.0)
    log_p, delta = torch.log1p(pm[:, :, 1:241]), torch.zeros_like(rms_db)
    if t_frames > 1:
        delta[:, 1:] = (log_p[:, 1:] - log_p[:, :-1]).abs().mean(dim=-1)
    return torch.stack([rms_db, peak_db, stereo_ratio, flux, e_bass, e_voice, e_pres, e_air, flatness, delta], dim=1).clamp(-4.0, 4.0)


def ste_int8_quant(x: torch.Tensor) -> torch.Tensor:
    xc = torch.tanh(x)
    return xc + (torch.round(xc * 127.0) / 127.0 - xc).detach()


class System2Qwen3OmniAudio(nn.Module):
    """Frozen encoder-only 647.93M Qwen3-Omni-30B-A3B Audio Tower (NEVER loaded on decode!)."""

    def __init__(self, max_chunk_sec: float = 28.0) -> None:
        super().__init__()
        self.dim, self.max_chunk_sec = QWEN3_OMNI_AUDIO_DIM, float(max_chunk_sec)
        self.audio_encoder: nn.Module | None = None
        self.register_buffer("_mel_fb", _slaney_mel_filterbank(), persistent=False)
        self.register_buffer("_hann400", torch.hann_window(400), persistent=False)

    def _ensure_loaded(self, device: torch.device) -> nn.Module:
        if self.audio_encoder is not None:
            if next(self.audio_encoder.parameters()).device != device:
                self.audio_encoder = self.audio_encoder.to(device)
            return self.audio_encoder
        from safetensors.torch import load_file
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

        w_p, c_p = find_or_download_qwen3_omni_audio()
        cfg = Qwen3OmniMoeAudioEncoderConfig(**{k: v for k, v in json.loads(c_p.read_text()).items() if k != "model_type"})
        dtype = torch.bfloat16 if device.type == "cuda" else (torch.float16 if device.type == "mps" else torch.float32)
        enc = Qwen3OmniMoeAudioEncoder._from_config(cfg).to(dtype=dtype)
        enc.load_state_dict(load_file(str(w_p)), strict=True)
        enc = enc.to(device).eval()
        for p in enc.parameters():
            p.requires_grad_(False)
        self.audio_encoder = enc
        return enc

    def _wav48k_to_whisper_mel(self, wav_48k: torch.Tensor) -> torch.Tensor:
        w16 = downsample_48k_to_16k(wav_48k)
        if w16.shape[1] < 400:
            w16 = F.pad(w16, (0, 400 - w16.shape[1]), mode="replicate")
        stft = torch.stft(F.pad(w16, (200, 200), mode="replicate"), n_fft=400, hop_length=160, win_length=400, window=self._hann400.to(w16.device), center=False, return_complex=True)
        mel = torch.einsum("mf,bft->bmt", self._mel_fb.to(w16.device), stft[:, :, :-1].abs().pow(2))
        log_spec = torch.log10(mel.clamp(min=1e-10))
        return (torch.maximum(log_spec, log_spec.amax(dim=(1, 2), keepdim=True) - 8.0) + 4.0) / 4.0

    @torch.no_grad()
    def extract_aligned(self, wav_48k: torch.Tensor, t_moss: int) -> torch.Tensor:
        b, dev = wav_48k.shape[0], wav_48k.device
        enc = self._ensure_loaded(dev)
        enc_dtype, mel_all = next(enc.parameters()).dtype, self._wav48k_to_whisper_mel(wav_48k)
        max_mel, chunks = max(400, int(round(self.max_chunk_sec * 100.0))), []
        for s in range(0, mel_all.shape[2], max_mel):
            sub = mel_all[:, :, s : min(mel_all.shape[2], s + max_mel)]
            if sub.shape[2] < 8:
                sub = F.pad(sub, (0, 8 - sub.shape[2]), mode="replicate")
            tc = int(sub.shape[2])
            hs = enc(input_features=sub.permute(1, 0, 2).reshape(128, b * tc).to(enc_dtype), feature_lens=torch.full((b,), tc, device=dev, dtype=torch.long)).last_hidden_state.float()
            chunks.append(hs.reshape(b, hs.shape[0] // b, self.dim).permute(0, 2, 1))
        seq = torch.cat(chunks, dim=2)
        return F.interpolate(seq, size=t_moss, mode="linear", align_corners=False) if seq.shape[2] != t_moss else seq


class _ResConv1d(nn.Module):
    def __init__(self, ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.pad = dilation
        self.c1, self.gn1 = nn.Conv1d(ch, ch, 3, dilation=dilation), nn.GroupNorm(8, ch)
        self.c2, self.gn2 = nn.Conv1d(ch, ch, 3), nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.c1(F.pad(x, (self.pad, self.pad), mode="replicate"))))
        return F.gelu(x + self.gn2(self.c2(F.pad(h, (1, 1), mode="replicate"))))


class AudioDepthController(nn.Module):
    def __init__(self, s2_dim: int = QWEN3_OMNI_AUDIO_DIM, z_dim: int = MOSS_RVQ_DIM, psycho_dim: int = 10, hid: int = 256) -> None:
        super().__init__()
        self.s2_proj = nn.Sequential(nn.Conv1d(s2_dim, 128, 1), nn.GroupNorm(8, 128), nn.GELU())
        self.z_proj = nn.Sequential(nn.Conv1d(z_dim, 96, 1), nn.GroupNorm(8, 96), nn.GELU())
        self.p_proj = nn.Sequential(nn.Conv1d(psycho_dim, 32, 1), nn.GroupNorm(4, 32), nn.GELU())
        self.blocks = nn.Sequential(nn.Conv1d(256, hid, 1), nn.GroupNorm(8, hid), nn.GELU(), _ResConv1d(hid, 1), _ResConv1d(hid, 2), _ResConv1d(hid, 4))
        self.head = nn.Conv1d(hid, NUM_DEPTH_LEVELS, 1)
        nn.init.zeros_(self.head.weight)
        self.head.bias.data.copy_(torch.tensor([-1.8, -1.0, -0.2, 0.4, 1.0, 1.4, 0.2, -0.6]))

    def forward(self, s2_seq: torch.Tensor, z_moss: torch.Tensor, psycho: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(torch.cat([self.s2_proj(s2_seq), self.z_proj(z_moss), self.p_proj(psycho)], dim=1))).permute(0, 2, 1)

    @staticmethod
    def apply_quality_bias(depth_logits: torch.Tensor, quality: int) -> torch.Tensor:
        q = max(0, min(100, int(quality)))
        idx = torch.linspace(-2.0, 2.0, NUM_DEPTH_LEVELS, device=depth_logits.device, dtype=depth_logits.dtype)
        # Quality knob strictly steers along the 99% human-indistinguishable curve (32=compact, 55=balanced, 80=studio)
        out = depth_logits + (((q - 24.0) / 16.0) * idx).view(1, 1, NUM_DEPTH_LEVELS)
        # Enforce non-silent quality floor on higher quality presets so complex music never gets crushed!
        min_idx = 5 if q >= 75 else (4 if q >= 50 else (3 if q >= 30 else 0))
        if min_idx > 0:
            non_silent = out[:, :, 0:1] < out[:, :, 1:].amax(dim=-1, keepdim=True)
            mask = torch.zeros(NUM_DEPTH_LEVELS, device=out.device, dtype=torch.bool)
            mask[1:min_idx] = True
            out = torch.where(non_silent & mask.view(1, 1, NUM_DEPTH_LEVELS), out - 1e4, out)
        return out


class AudioHyperWeightEditor(nn.Module):
    def __init__(self, s2_dim: int = QWEN3_OMNI_AUDIO_DIM, z_dim: int = MOSS_RVQ_DIM, psycho_dim: int = 10) -> None:
        super().__init__()
        self.global_mlp = nn.Sequential(
            nn.Linear(s2_dim * 3 + z_dim * 2 + psycho_dim * 2, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, FILE_CODE_DIM + FILM_CODE_DIM),
        )
        self.chunk_mlp = nn.Sequential(nn.Linear(s2_dim + z_dim + psycho_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, CHUNK_DRIFT_DIM))

    def forward(self, s2_seq: torch.Tensor, z_moss: torch.Tensor, psycho: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_out = self.global_mlp(torch.cat([
            s2_seq.mean(-1), s2_seq.var(-1, unbiased=False).clamp(min=1e-6).sqrt(), s2_seq.amax(-1),
            z_moss.mean(-1), z_moss.var(-1, unbiased=False).clamp(min=1e-6).sqrt(), psycho.mean(-1), psycho.amax(-1),
        ], dim=-1))
        b, _, t = s2_seq.shape
        n_c = max(1, (t + CHUNK_FRAMES - 1) // CHUNK_FRAMES)
        pad_t = n_c * CHUNK_FRAMES - t
        p = lambda x: F.pad(x, (0, pad_t), mode="replicate") if pad_t > 0 else x
        c_in = torch.cat([
            p(s2_seq).reshape(b, s2_seq.shape[1], n_c, CHUNK_FRAMES).mean(-1).permute(0, 2, 1),
            p(z_moss).reshape(b, z_moss.shape[1], n_c, CHUNK_FRAMES).mean(-1).permute(0, 2, 1),
            p(psycho).reshape(b, psycho.shape[1], n_c, CHUNK_FRAMES).mean(-1).permute(0, 2, 1),
        ], dim=-1)
        return ste_int8_quant(g_out[:, :FILE_CODE_DIM]), ste_int8_quant(g_out[:, FILE_CODE_DIM:]), ste_int8_quant(self.chunk_mlp(c_in))


class AudioDecoderWeightAdapter(nn.Module):
    def __init__(self, d_latent: int = MOSS_OUT_DIM, rank: int = 128) -> None:
        super().__init__()
        self.d_latent, self.rank = int(d_latent), int(rank)
        self.u_down, self.v_up = nn.Linear(d_latent, rank, bias=False), nn.Linear(rank, d_latent, bias=False)
        self.core_diag, self.core_l1, self.core_l2 = nn.Linear(FILE_CODE_DIM, rank), nn.Linear(FILE_CODE_DIM, rank * 8), nn.Linear(FILE_CODE_DIM, rank * 8)
        self.file_film, self.chunk_film = nn.Linear(FILM_CODE_DIM, d_latent * 2), nn.Linear(CHUNK_DRIFT_DIM, d_latent * 2)
        self.depth_emb, self.temp_conv = nn.Embedding(NUM_DEPTH_LEVELS, rank), nn.Conv1d(rank, rank, 3, groups=8)
        self.weight_edit_scale, self.film_scale = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))

    def forward(self, z: torch.Tensor, file_code: torch.Tensor, film_code: torch.Tensor, chunk_drift: torch.Tensor, depth_probs: torch.Tensor) -> torch.Tensor:
        b, d, t = z.shape
        h = self.u_down(z.permute(0, 2, 1)) + torch.matmul(depth_probs.to(z.dtype), self.depth_emb.weight)
        inv_s = 1.0 / math.sqrt(self.rank)
        l1, l2 = self.core_l1(file_code).reshape(b, self.rank, 8) * inv_s, self.core_l2(file_code).reshape(b, 8, self.rank) * inv_s
        h_mix = F.gelu(h * (1.0 + 0.5 * torch.tanh(self.core_diag(file_code))).unsqueeze(1) + torch.bmm(torch.bmm(h, l2.transpose(1, 2)), l1.transpose(1, 2)))
        delta_z = self.v_up(h_mix + F.gelu(self.temp_conv(F.pad(h_mix.permute(0, 2, 1), (1, 1), mode="replicate"))).permute(0, 2, 1)).permute(0, 2, 1)
        cg = self.chunk_film(chunk_drift).permute(0, 2, 1)
        if cg.shape[-1] != t:
            cg = F.interpolate(cg, size=t, mode="linear", align_corners=False)
        gb = self.file_film(film_code).unsqueeze(-1) + 0.5 * cg
        ns = (1.0 - depth_probs[:, :, 0]).unsqueeze(1).to(z.dtype)
        return z * (1.0 + self.film_scale * torch.tanh(gb[:, :d, :]) * ns) + (self.film_scale * gb[:, d:, :] + self.weight_edit_scale * delta_z) * ns
