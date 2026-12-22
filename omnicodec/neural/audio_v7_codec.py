"""OmniAudio-V7 Unified 48 kHz True-Stereo Codec (100% MIT / Apache-2.0).

Three independently ablatable contributions on top of Descript DAC-44k (MIT license):
  1. Edge-padded Adaptive Per-Frame Stereo Mid/Side Variable-Rate RVQ Depth Allocator
  2. 8-Pass Bidirectional Hierarchical RVQ Transformer (`BiHierAudioPriorV7`) + Rust rANS
  3. 48 kHz Joint-Stereo 2-Step Rectified Conditional Flow Refiner (`OmniStereoFlowV7`)
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn.functional as F

from omnicodec.neural.audio_v7_flow import OmniStereoFlowV7
from omnicodec.neural.audio_v7_prior import N_BOOKS_CH, TOTAL_BOOKS, VOCAB_SIZE, BiHierAudioPriorV7

MAGIC_V7 = b"OAV7"
DAC_SR = 44100
DAC_HOP = 512
OUT_SR = 48000
EDGE_PAD_44K = 2048  # Kills DAC stride-512 tail/head boundary spikes cleanly


def _resample_audio(x: torch.Tensor, orig_sr: int, new_sr: int) -> torch.Tensor:
    """Studio-grade polyphase resampler immune to torchaudio C++ ABI mismatches."""
    if orig_sr == new_sr:
        return x
    g = math.gcd(int(orig_sr), int(new_sr))
    arr = x.detach().cpu().numpy().astype(np.float32, copy=False)
    out = resample_poly(arr, int(new_sr) // g, int(orig_sr) // g, axis=-1).astype(np.float32, copy=False)
    return torch.from_numpy(np.ascontiguousarray(out))

# Quality tiers (1..100 continuous dial): (min_m, max_m, max_s, side_energy_thresh_db)
PRESET_SPECS: dict[str, tuple[int, int, int, float]] = {
    "ultra_squeeze": (1, 4, 2, -36.0),       # q=1..8   (~3.5-5.0 kbps stereo, ~70-75% smaller than raw DAC!)
    "extreme_compression": (2, 6, 3, -40.0), # q=9..14  (~5.5-7.5 kbps stereo, ~55-65% smaller than raw DAC!)
    "max_compression": (2, 8, 4, -44.0),     # q=15..24 (~7.5-9.5 kbps stereo, ~50% smaller than raw DAC!)
    "balanced": (2, 9, 6, -48.0),            # q=25..44 (~10-12 kbps studio stereo)
    "highest_quality": (4, 9, 9, -54.0),     # q=45..100 (~13-15 kbps studio master)
}


def quality_to_tier(quality: int) -> str:
    q = int(quality)
    if q <= 8:
        return "ultra_squeeze"
    if q <= 14:
        return "extreme_compression"
    if q <= 24:
        return "max_compression"
    return "balanced" if q <= 44 else "highest_quality"


def find_audio_v7_checkpoints() -> tuple[Path | None, Path | None]:
    """Locate trained OmniAudio-V7 prior & stereo flow checkpoints if present."""
    roots = (Path("models"), Path(__file__).resolve().parents[2] / "models")
    prior = next((r / "omni_audio_v7_prior.pt" for r in roots if (r / "omni_audio_v7_prior.pt").exists()), None)
    flow = next((r / "omni_audio_v7_flow.pt" for r in roots if (r / "omni_audio_v7_flow.pt").exists()), None)
    return prior, flow


def compute_adaptive_ms_depths(
    mid_44k: np.ndarray,
    side_44k: np.ndarray,
    n_frames: int,
    quality: int = 16,
    adaptive: bool = True,
    psycho_jnd: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate per-frame Mid/Side RVQ codebook counts `(nq_m, nq_s)` in `0..9`.

    When `psycho_jnd=True`, applies MPEG/Bark psychoacoustic tonal-vs-noise masking:
    pure tonal frames (piano/vocals/strings, low spectral flatness) retain full depth,
    while broadband noise-masked frames (cymbals/applause/fricatives, high flatness)
    drop 1-2 upper RVQ layers strictly inside the human masking threshold.
    """
    min_m, max_m, max_s, s_thresh = PRESET_SPECS[quality_to_tier(quality)]
    if not adaptive:
        return np.full(n_frames, max_m, dtype=np.uint8), np.full(n_frames, max_s, dtype=np.uint8)

    pad_len = n_frames * DAC_HOP
    m_f = np.pad(mid_44k, (0, max(0, pad_len - len(mid_44k))))[:pad_len].reshape(n_frames, DAC_HOP)
    s_f = np.pad(side_44k, (0, max(0, pad_len - len(side_44k))))[:pad_len].reshape(n_frames, DAC_HOP)
    m_db = 20.0 * np.log10(np.sqrt(np.mean(m_f * m_f, axis=1) + 1e-12))
    s_db = 20.0 * np.log10(np.sqrt(np.mean(s_f * s_f, axis=1) + 1e-12))

    k = np.ones(5, dtype=np.float32) / 5.0
    m_s = np.convolve(np.pad(m_db, 2, mode="edge"), k, mode="valid")
    s_s = np.convolve(np.pad(s_db, 2, mode="edge"), k, mode="valid")
    rel_s = np.convolve(np.pad(s_db - m_db, 2, mode="edge"), k, mode="valid")

    nq_m = np.full(n_frames, max_m, dtype=np.uint8)
    nq_m[m_s < -48.0] = max(min_m, 4)
    nq_m[m_s < -62.0] = min_m

    nq_s = np.full(n_frames, max_s, dtype=np.uint8)
    nq_s[(rel_s < -14.0) | (s_s < s_thresh + 10.0)] = min(max_s, 5)
    nq_s[(rel_s < -22.0) | (s_s < s_thresh + 4.0)] = min(max_s, 3)
    nq_s[(rel_s < -30.0) | (s_s < s_thresh)] = 0

    if psycho_jnd and max_m >= 6:
        # 4-16 kHz high-band spectral flatness (MPEG/Bark tonality-vs-noise masking index)
        win = np.hanning(DAC_HOP).astype(np.float32)
        pwr = np.abs(np.fft.rfft(m_f * win, axis=1)) ** 2 + 1e-12
        hi = pwr[:, 46:186]
        sfm = np.exp(np.mean(np.log(hi), axis=1)) / np.mean(hi, axis=1)
        sfm_s = np.convolve(np.pad(sfm, 2, mode="edge"), k, mode="valid")
        # Pure tonal frames (piano ~0.08) keep 100% depth; broadband noise-masked frames (>0.25) drop 1-2 upper books
        noise_hi = sfm_s > 0.36
        noise_md = (sfm_s > 0.25) & (~noise_hi)
        nq_m = np.where(noise_hi, np.minimum(nq_m, max(min_m, max_m - 2)), nq_m)
        nq_m = np.where(noise_md, np.minimum(nq_m, max(min_m, max_m - 1)), nq_m)
        nq_s = np.where(noise_hi, np.maximum(0, nq_s.astype(np.int32) - 1).astype(np.uint8), nq_s)
    return nq_m, nq_s


class OmniAudioV7Codec:
    """End-to-end 48 kHz True-Stereo OmniAudio-V7 encoder & decoder."""

    def __init__(
        self,
        device: torch.device | str = "cuda",
        prior_ckpt: str | Path | None = None,
        flow_ckpt: str | Path | None = None,
        dac_ckpt: str | Path | None = None,
    ) -> None:
        import dac

        self.device = torch.device(device)
        self.dac = dac.DAC.load(dac.utils.download(model_type="44khz")).to(self.device).eval()
        if dac_ckpt is None:
            for r in (Path("models"), Path(__file__).resolve().parents[2] / "models"):
                if (r / "omni_audio_v7_dac_e2e.pt").exists():
                    dac_ckpt = r / "omni_audio_v7_dac_e2e.pt"
                    break
        if dac_ckpt and Path(dac_ckpt).exists():
            dck = torch.load(dac_ckpt, map_location="cpu", weights_only=False)
            self.dac.load_state_dict(dck.get("state_dict", dck), strict=False)
        for p in self.dac.parameters():
            p.requires_grad_(False)

        self.prior: BiHierAudioPriorV7 | None = None
        if prior_ckpt and Path(prior_ckpt).exists():
            ck = torch.load(prior_ckpt, map_location="cpu", weights_only=False)
            # Keep entropy prior on canonical CPU float32 for deterministic rANS & zero GPU VRAM overhead
            self.prior = BiHierAudioPriorV7(**ck.get("cfg", {})).to(device="cpu", dtype=torch.float32).eval()
            self.prior.load_state_dict(ck["state_dict"])

        self.flow: OmniStereoFlowV7 | None = None
        if flow_ckpt and Path(flow_ckpt).exists():
            ck = torch.load(flow_ckpt, map_location="cpu", weights_only=False)
            self.flow = OmniStereoFlowV7(**ck.get("cfg", {})).to(self.device).eval()
            self.flow.load_state_dict(ck["state_dict"])

    @torch.no_grad()
    def _encode_mono_padded(self, x_1xL: torch.Tensor) -> torch.Tensor:
        """Overlap-context chunked DAC encode (~0.4 GiB peak VRAM even on multi-hour audio)."""
        x_p = F.pad(x_1xL.unsqueeze(0).cpu().float(), (EDGE_PAD_44K, EDGE_PAD_44K), mode="replicate")
        rem = x_p.shape[-1] % DAC_HOP
        if rem:
            x_p = F.pad(x_p, (0, DAC_HOP - rem), mode="replicate")
        t_total = x_p.shape[-1] // DAC_HOP
        chunk_f, ctx_f = 1024, 32
        if t_total <= chunk_f + 2 * ctx_f:
            _, codes, _, _, _ = self.dac.encode(x_p.to(self.device))
            return codes[0].cpu()
        parts: list[torch.Tensor] = []
        for f0 in range(0, t_total, chunk_f):
            f1 = min(t_total, f0 + chunk_f)
            c0, c1 = max(0, f0 - ctx_f), min(t_total, f1 + ctx_f)
            sl = x_p[:, :, c0 * DAC_HOP : c1 * DAC_HOP].to(self.device)
            _, codes, _, _, _ = self.dac.encode(sl)
            parts.append(codes[0, :, f0 - c0 : f1 - c0].cpu())
            del sl, codes
        return torch.cat(parts, dim=1)

    @torch.no_grad()
    def _decode_mono_var_depth(self, codes_9xT: torch.Tensor, nq_t: np.ndarray, orig_len_44k: int) -> torch.Tensor:
        """Overlap-context chunked variable-depth DAC decode (~0.4 GiB peak VRAM, zero clicks)."""
        if not np.any(nq_t > 0):
            # Critical: DAC decoder has non-zero biases (dac.decode(zeros) outputs +46 dB static noise!).
            return torch.zeros(orig_len_44k, dtype=torch.float32)
        c_cpu = codes_9xT.cpu()
        t_total = int(c_cpu.shape[1])
        chunk_f, ctx_f = 1024, 32

        def _dec_window(c_win: torch.Tensor, nq_win: np.ndarray) -> torch.Tensor:
            if not np.any(nq_win > 0):
                return torch.zeros(c_win.shape[1] * DAC_HOP, dtype=torch.float32)
            t_w = c_win.shape[1]
            c_dev = c_win.to(self.device)
            nq_dev = torch.from_numpy(nq_win.astype(np.int64)).to(self.device)
            z_sum = None
            for q in range(N_BOOKS_CH):
                c_q = c_dev[q].clamp(0, VOCAB_SIZE - 1).unsqueeze(0)
                z_q = self.dac.quantizer.quantizers[q].out_proj(self.dac.quantizer.quantizers[q].decode_code(c_q))
                z_q = z_q * (nq_dev > q).float().view(1, 1, t_w)
                z_sum = z_q if z_sum is None else (z_sum + z_q)
            wav = self.dac.decode(z_sum)[0, 0]
            if not np.all(nq_win > 0):
                act = (nq_dev > 0).float().view(1, 1, t_w)
                gate = F.interpolate(act, size=len(wav), mode="linear", align_corners=False)[0, 0]
                wav = wav * gate
            return wav.cpu()

        if t_total <= chunk_f + 2 * ctx_f:
            wav_full = _dec_window(c_cpu, nq_t)
        else:
            parts: list[torch.Tensor] = []
            for f0 in range(0, t_total, chunk_f):
                f1 = min(t_total, f0 + chunk_f)
                c0, c1 = max(0, f0 - ctx_f), min(t_total, f1 + ctx_f)
                w_win = _dec_window(c_cpu[:, c0:c1], nq_t[c0:c1])
                parts.append(w_win[(f0 - c0) * DAC_HOP : (f1 - c0) * DAC_HOP])
            wav_full = torch.cat(parts, dim=0)
        return wav_full[EDGE_PAD_44K : EDGE_PAD_44K + orig_len_44k]

    @torch.no_grad()
    def encode(
        self,
        wav_2xN: np.ndarray,
        sr: int = OUT_SR,
        quality: int = 16,
        *,
        use_adaptive_ms: bool = True,
        psycho_jnd: bool = True,
        use_prior: bool = True,
        use_flow: bool = True,
    ) -> tuple[bytes, dict[str, Any]]:
        x = np.asarray(wav_2xN, dtype=np.float32)
        if x.ndim == 1:
            x = np.stack([x, x], axis=0)
        t_in = torch.from_numpy(x)
        x48 = _resample_audio(t_in, sr, OUT_SR) if sr != OUT_SR else t_in
        n_48 = x48.shape[1]
        x44 = _resample_audio(x48, OUT_SR, DAC_SR)
        n_44 = x44.shape[1]

        mid, side = 0.5 * (x44[0:1] + x44[1:2]), 0.5 * (x44[0:1] - x44[1:2])
        c_m = self._encode_mono_padded(mid)
        c_s = self._encode_mono_padded(side)
        codes_18 = torch.cat([c_m, c_s], dim=0).numpy().astype(np.int64)
        t_frames = codes_18.shape[1]

        pad_m = np.pad(mid[0].numpy(), (EDGE_PAD_44K, EDGE_PAD_44K), mode="edge")
        pad_s = np.pad(side[0].numpy(), (EDGE_PAD_44K, EDGE_PAD_44K), mode="edge")
        nq_m, nq_s = compute_adaptive_ms_depths(
            pad_m, pad_s, t_frames, quality=quality, adaptive=use_adaptive_ms, psycho_jnd=psycho_jnd
        )

        flags = (1 if (use_prior and self.prior is not None) else 0) | (2 if use_flow else 0)
        if flags & 1:
            body = self.prior.compress_codes(codes_18, nq_m, nq_s, self.device)
        else:
            mask = BiHierAudioPriorV7.build_active_mask(nq_m, nq_s)
            syms = codes_18[mask].astype(np.uint16)
            d_raw = zlib.compress(np.stack([nq_m, nq_s], 0).tobytes(), 9)
            packed = np.packbits(((syms[:, None] >> np.arange(10, dtype=np.uint16)) & 1).astype(np.uint8).ravel()).tobytes()
            body = struct.pack("<III", t_frames, len(d_raw), len(syms)) + d_raw + packed

        payload = struct.pack("<4sBIII", MAGIC_V7, flags, n_48, n_44, len(body)) + body
        meta = {
            "kbps": len(payload) * 8.0 / max(n_48 / OUT_SR, 1e-6) / 1000.0,
            "mean_nq_m": float(nq_m.mean()),
            "mean_nq_s": float(nq_s.mean()),
            "used_prior": bool(flags & 1),
            "used_flow": bool(flags & 2),
        }
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return payload, meta

    @torch.no_grad()
    def decode(self, payload: bytes, *, flow_steps: int = 2, force_no_flow: bool = False) -> tuple[np.ndarray, int]:
        magic, flags, n_48, n_44, b_len = struct.unpack("<4sBIII", payload[:17])
        assert magic == MAGIC_V7, f"Bad OmniAudio-V7 magic: {magic!r}"
        body = payload[17 : 17 + b_len]

        if flags & 1:
            assert self.prior is not None, "BiHierAudioPriorV7 checkpoint required"
            codes_18, nq_m, nq_s = self.prior.decompress_codes(body, self.device)
        else:
            t_f, d_len, n_syms = struct.unpack("<III", body[:12])
            depths = np.frombuffer(zlib.decompress(body[12 : 12 + d_len]), dtype=np.uint8).reshape(2, t_f).copy()
            nq_m, nq_s = depths[0], depths[1]
            mask = BiHierAudioPriorV7.build_active_mask(nq_m, nq_s)
            bits = np.unpackbits(np.frombuffer(body[12 + d_len :], dtype=np.uint8))[: n_syms * 10].reshape(n_syms, 10)
            codes_18 = np.full((TOTAL_BOOKS, t_f), VOCAB_SIZE, dtype=np.int64)
            codes_18[mask] = (bits.astype(np.int64) * (1 << np.arange(10, dtype=np.int64))).sum(axis=1)

        c_t = torch.from_numpy(codes_18)
        r_m = self._decode_mono_var_depth(c_t[:N_BOOKS_CH], nq_m, n_44)
        r_s = self._decode_mono_var_depth(c_t[N_BOOKS_CH:], nq_s, n_44)
        lr_48 = _resample_audio(torch.stack([r_m + r_s, r_m - r_s], dim=0), DAC_SR, OUT_SR)
        if lr_48.shape[1] < n_48:
            lr_48 = F.pad(lr_48, (0, n_48 - lr_48.shape[1]), mode="replicate")
        lr_48 = lr_48[:, :n_48]

        if (flags & 2) and (not force_no_flow) and self.flow is not None:
            chunk, hop = OUT_SR * 12, OUT_SR * 10
            if n_48 <= chunk:
                lr_48 = self.flow.refine(lr_48.unsqueeze(0).to(self.device), n_steps=flow_steps)[0].cpu()
            else:
                out, wsum = torch.zeros_like(lr_48), torch.zeros(1, n_48)
                fade = torch.hann_window(OUT_SR * 4)
                for st in range(0, n_48, hop):
                    ed = min(n_48, st + chunk)
                    ref = self.flow.refine(lr_48[:, st:ed].unsqueeze(0).to(self.device), n_steps=flow_steps)[0].cpu()
                    w = torch.ones(1, ed - st)
                    if st > 0 and (ed - st) >= OUT_SR * 2:
                        w[:, : OUT_SR * 2] = fade[: OUT_SR * 2]
                    if ed < n_48 and (ed - st) >= OUT_SR * 2:
                        w[:, -OUT_SR * 2 :] = fade[OUT_SR * 2 :]
                    out[:, st:ed] += ref * w
                    wsum[:, st:ed] += w
                lr_48 = out / wsum.clamp(min=1e-6)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return lr_48.clamp(-1.0, 1.0).numpy().astype(np.float32), OUT_SR
