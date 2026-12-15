"""OmniAudio-V6.3 Bitstream (`OA6\x02`), Bit-Exact Zero-Drift Laplace Rust `rANS`, & Seamless Codec."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any, Iterator

import constriction
import numpy as np
import torch
import zstandard as zstd

from omnicodec.neural.audio_moss_v4 import AUDIO_V4_SAMPLE_RATE
from omnicodec.neural.audio_v6_mdct import (
    AUD6_STEP_LUT, BARK_SLICES, ENV_DB_MIN, ENV_DB_STEP, F_CODED, F_SIDE_CODED,
    ISO_ATH_P_NP, ISO_SPREAD_NP, LAPLACE_PRIOR_CAL, NUM_BARK_BANDS, NUM_HI_BANDS,
    SIDE_BAND_CUT, TR_DB_MIN, TR_DB_STEP, V6_MAX_SYM, OmniAudioV6Net,
)

MAGIC_AUD6 = b"OA6\x02"
_OA6_HDR_FMT = ">4sBBHHHfIIIIIIIIIII"
_OA6_HDR_SZ = struct.calcsize(_OA6_HDR_FMT)
V6_BLOCK_SCALES = np.array([0.0, 0.30, 0.65, 1.25, 2.30, 4.20, 7.50, 14.0], dtype=np.float64)
V6_LAPLACE_LUT = np.exp(np.linspace(math.log(0.06), math.log(32.0), 32)).astype(np.float64)


def find_audio_v6_checkpoint() -> Path | None:
    root = Path(__file__).resolve().parents[2]
    for p in (Path("models/omni_audio_v6_mdct.pt"), root / "models/omni_audio_v6_mdct.pt",
              Path("models/omni_audio_v6_mdct.best.pt"), root / "models/omni_audio_v6_mdct.best.pt"):
        if p.exists() and p.stat().st_size > 500_000:
            return p
    return None


def quality_to_audio_v6_qp(quality: int) -> int:
    return int(round(float(np.interp(float(max(1, min(100, int(quality)))), [1.0, 16.0, 32.0, 55.0, 100.0], [8.0, 18.0, 30.0, 44.0, 62.0]))))


def _q_laplace_scale(s: np.ndarray) -> np.ndarray:
    idx = np.clip(np.round((np.log(np.clip(s, 0.06, 32.0)) - math.log(0.06)) / (math.log(32.0) - math.log(0.06)) * 31.0), 0, 31).astype(np.int32)
    return V6_LAPLACE_LUT[idx]


def encode_v6_laplace_rans(q_2d: np.ndarray, prior_2d: np.ndarray) -> bytes:
    """Bit-Exact Zero-Drift 4x4 Zero-Block-Skip + QuantizedLaplace Rust `rANS`."""
    h, w = q_2d.shape
    bh, bw = (h + 3) // 4, (w + 3) // 4
    qp = np.zeros((bh * 4, bw * 4), dtype=np.int32); qp[:h, :w] = q_2d
    sp = np.full((bh * 4, bw * 4), 0.10, dtype=np.float64); sp[:h, :w] = np.clip(prior_2d, 0.06, 32.0)
    qb, sb = qp.reshape(bh, 4, bw, 4).transpose(0, 2, 1, 3), sp.reshape(bh, 4, bw, 4).transpose(0, 2, 1, 3)
    nz = np.max(np.abs(qb), axis=(2, 3)) > 0
    mask_z = zstd.ZstdCompressor(level=6).compress(np.packbits(nz.astype(np.uint8).ravel()).tobytes())
    rans_b = b""
    if np.any(nz):
        scs = _q_laplace_scale(sb[nz].ravel())
        coder = constriction.stream.stack.AnsCoder()
        coder.encode_reverse(qb[nz].ravel(), constriction.stream.model.QuantizedLaplace(-V6_MAX_SYM, V6_MAX_SYM), np.zeros_like(scs), scs)
        rans_b = coder.get_compressed().tobytes()
    return struct.pack(">BI", 3, len(mask_z)) + mask_z + rans_b


def decode_v6_laplace_rans(blob: bytes, h: int, w: int, prior_2d: np.ndarray) -> np.ndarray:
    ver, m_len = struct.unpack(">BI", blob[:5])
    if ver != 3:
        raise ValueError(f"Unsupported OmniAudio-V6.3 Laplace rANS version: {ver}")
    bh, bw = (h + 3) // 4, (w + 3) // 4
    nz = np.unpackbits(np.frombuffer(zstd.ZstdDecompressor().decompress(blob[5 : 5 + m_len]), dtype=np.uint8))[: bh * bw].reshape(bh, bw).astype(bool)
    qb = np.zeros((bh, bw, 4, 4), dtype=np.int8)
    if np.any(nz):
        sp = np.full((bh * 4, bw * 4), 0.10, dtype=np.float64); sp[:h, :w] = np.clip(prior_2d, 0.06, 32.0)
        scs = _q_laplace_scale(sp.reshape(bh, 4, bw, 4).transpose(0, 2, 1, 3)[nz].ravel())
        coder = constriction.stream.stack.AnsCoder(np.frombuffer(blob[5 + m_len :], dtype=np.uint32).copy())
        qb[nz] = coder.decode(constriction.stream.model.QuantizedLaplace(-V6_MAX_SYM, V6_MAX_SYM), np.zeros_like(scs), scs).astype(np.int8).reshape(-1, 4, 4)
    return qb.transpose(0, 2, 1, 3).reshape(bh * 4, bw * 4)[:h, :w].copy()


def encode_v6_y_rans(y_i8: np.ndarray) -> bytes:
    """Universal Zero-Drift 4x4 block-skip Rust rANS helper."""
    c, h, w = y_i8.shape
    bh, bw = (h + 3) // 4, (w + 3) // 4
    yp = np.zeros((c, bh * 4, bw * 4), dtype=np.int8); yp[:, :h, :w] = y_i8
    blocks = yp.reshape(c, bh, 4, bw, 4).transpose(0, 1, 3, 2, 4)
    nz = np.max(np.abs(blocks), axis=(3, 4)) > 0
    idx, rans_b = np.zeros((c, bh, bw), dtype=np.uint8), b""
    if np.any(nz):
        rms = np.sqrt(np.mean(blocks[nz].astype(np.float64) ** 2, axis=(1, 2)))
        idx[nz] = (np.argmin(np.abs(rms[:, None] - V6_BLOCK_SCALES[None, 1:]), axis=1) + 1).astype(np.uint8)
        scales = np.repeat(V6_BLOCK_SCALES[idx[nz]], 16).astype(np.float64)
        coder = constriction.stream.stack.AnsCoder()
        coder.encode_reverse(blocks[nz].reshape(-1).astype(np.int32), constriction.stream.model.QuantizedGaussian(-V6_MAX_SYM, V6_MAX_SYM), np.zeros_like(scales), scales)
        rans_b = coder.get_compressed().tobytes()
    idx_z = zstd.ZstdCompressor(level=6).compress(idx.tobytes())
    return struct.pack(">BI", 2, len(idx_z)) + idx_z + rans_b


def decode_v6_y_rans(blob: bytes, c: int, h: int, w: int) -> np.ndarray:
    ver, idx_len = struct.unpack(">BI", blob[:5])
    if ver != 2:
        raise ValueError(f"Unsupported OmniAudio-V6 rANS version: {ver}")
    bh, bw = (h + 3) // 4, (w + 3) // 4
    idx = np.frombuffer(zstd.ZstdDecompressor().decompress(blob[5 : 5 + idx_len]), dtype=np.uint8).reshape(c, bh, bw)
    blocks = np.zeros((c, bh, bw, 4, 4), dtype=np.int8)
    nz = idx > 0
    if int(np.sum(nz)) > 0:
        scales = np.repeat(V6_BLOCK_SCALES[idx[nz]], 16).astype(np.float64)
        coder = constriction.stream.stack.AnsCoder(np.frombuffer(blob[5 + idx_len :], dtype=np.uint32).copy())
        blocks[nz] = coder.decode(constriction.stream.model.QuantizedGaussian(-V6_MAX_SYM, V6_MAX_SYM), np.zeros_like(scales), scales).astype(np.int8).reshape(-1, 4, 4)
    return blocks.transpose(0, 1, 3, 2, 4).reshape(c, bh * 4, bw * 4)[:, :h, :w].copy()


def _pack_delta_u8(arr_u8: np.ndarray) -> bytes:
    arr = np.asarray(arr_u8, dtype=np.int16)
    d = np.empty_like(arr); d[..., 0], d[..., 1:] = arr[..., 0], arr[..., 1:] - arr[..., :-1]
    return zstd.ZstdCompressor(level=6).compress(((d << 1) ^ (d >> 15)).astype(np.uint8).tobytes())


def _unpack_delta_u8(blob: bytes, shape: tuple[int, ...], vmax: int) -> np.ndarray:
    zz = np.frombuffer(zstd.ZstdDecompressor().decompress(blob), dtype=np.uint8).reshape(shape).astype(np.int16)
    return np.clip(np.cumsum((zz >> 1) ^ -(zz & 1), axis=-1), 0, vmax).astype(np.uint8)


def compute_laplace_priors_np(net: OmniAudioV6Net, qp_val: int, idx_m2: np.ndarray, idx_s2: np.ndarray, tr_q: np.ndarray, s2_idx: np.ndarray, f_mid: int = F_CODED, f_side: int = F_SIDE_CODED) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic float64 CPU Laplace scale prior -> MATHEMATICALLY ZERO cross-device rANS drift!"""
    smr_t, qps_t, sr_t = net._quantized_scalar_params()
    smr, q_s, sr = smr_t.detach().cpu().numpy().astype(np.float64), float(qps_t[qp_val].detach().cpu().item()), float(sr_t.detach().cpu().item())
    lut = AUD6_STEP_LUT.astype(np.float64)
    tr_g = np.power(10.0, (tr_q.astype(np.float64) * TR_DB_STEP + TR_DB_MIN) / 20.0)
    tr_band = np.concatenate([np.repeat(tr_g, 20, axis=0), np.repeat(np.clip(tr_g, 0.65, 1.15), NUM_BARK_BANDS - 20, axis=0)], axis=0)
    rms_m = np.maximum(np.repeat(np.power(10.0, (idx_m2.astype(np.float64) * ENV_DB_STEP + ENV_DB_MIN) / 20.0), 2, axis=1) * tr_band, 3.0e-6)
    rms_s = np.maximum(np.repeat(np.power(10.0, (idx_s2.astype(np.float64) * ENV_DB_STEP + ENV_DB_MIN) / 20.0), 2, axis=1) * tr_g, 3.0e-6)
    thr_m_24 = np.sqrt((ISO_SPREAD_NP @ (rms_m ** 2)) * np.power(10.0, smr[:, None] / 10.0) + ISO_ATH_P_NP[:, None]) * math.sqrt(12.0) * q_s
    pr_m_24 = (rms_m / np.maximum(thr_m_24 * np.repeat(lut[s2_idx[0]], 4, axis=1), 3.0e-6)) * LAPLACE_PRIOR_CAL
    s_ath = np.sqrt(ISO_ATH_P_NP[:SIDE_BAND_CUT, None]) * (6.0 * q_s)
    step_s_18 = np.maximum(np.maximum(np.minimum(thr_m_24[:SIDE_BAND_CUT] * sr, rms_s * (0.78 * q_s)), s_ath) * np.repeat(lut[s2_idx[1, :SIDE_BAND_CUT]], 4, axis=1), 3.0e-6)
    pr_s_18 = (rms_s / step_s_18) * LAPLACE_PRIOR_CAL
    t_full = rms_m.shape[1]
    pr_m, pr_s = np.empty((f_mid, t_full), dtype=np.float64), np.empty((f_side, t_full), dtype=np.float64)
    for bi, (f0, f1) in enumerate(BARK_SLICES):
        if min(f1, f_mid) > f0: pr_m[f0 : min(f1, f_mid)] = pr_m_24[bi : bi + 1]
    for bi, (f0, f1) in enumerate(BARK_SLICES[: SIDE_BAND_CUT + 1]):
        if min(f1, f_side) > f0: pr_s[f0 : min(f1, f_side)] = pr_s_18[min(bi, SIDE_BAND_CUT - 1) : min(bi, SIDE_BAND_CUT - 1) + 1]
    return pr_m, pr_s


class OmniAudioV6Codec:
    """Production `OA6` Engine: 48 kHz True Stereo Zero-Noise Psychoacoustic MDCT + Qwen3-Omni + Laplace rANS."""

    def __init__(self, device: str | torch.device = "cpu", checkpoint_path: str | Path | None = None, load_s2: bool = True) -> None:
        self.device = torch.device(device)
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else find_audio_v6_checkpoint()
        if ckpt is None or not ckpt.exists():
            raise FileNotFoundError("Missing models/omni_audio_v6_mdct.pt")
        self.net, self.ckpt_path, self._load_s2, self._s2_audio = OmniAudioV6Net.from_checkpoint(ckpt, device=self.device), ckpt, load_s2, None

    def _get_s2(self) -> Any | None:
        if not self._load_s2: return None
        if self._s2_audio is None:
            try:
                from omnicodec.neural.audio_qwen3_omni import System2Qwen3OmniAudio
                self._s2_audio = System2Qwen3OmniAudio().to(self.device).eval()
            except Exception:
                self._load_s2 = False; return None
        return self._s2_audio

    def _extract_s2_full(self, w_in: np.ndarray) -> torch.Tensor | None:
        s2 = self._get_s2()
        if s2 is None: return None
        chunk_n, orig_n, seqs = AUDIO_V4_SAMPLE_RATE * 16, int(w_in.shape[1]), []
        for s0 in range(0, max(1, orig_n), chunk_n):
            seg = w_in[:, s0 : min(orig_n, s0 + chunk_n)]
            try: seqs.append(s2.extract_aligned(torch.from_numpy(seg).unsqueeze(0).to(self.device), t_moss=max(1, int(round(seg.shape[1] / 3840.0)))))
            except Exception: return None
        return torch.cat(seqs, dim=-1) if seqs else None

    @torch.no_grad()
    def encode_stereo_48k(self, wav_stereo: np.ndarray, quality: int = 32, s2_seq_override: torch.Tensor | None = None) -> tuple[bytes, dict[str, Any]]:
        orig_n = int(wav_stereo.shape[1])
        peak = float(np.max(np.abs(wav_stereo))) if orig_n > 0 else 0.0
        scale = 1.0 if peak <= 0.98 else (0.98 / peak)
        w_in, qp_val = (wav_stereo * scale).astype(np.float32), quality_to_audio_v6_qp(quality)
        s2_seq = s2_seq_override.to(self.device) if s2_seq_override is not None else self._extract_s2_full(w_in)
        enc = self.net.encode_mdct(torch.from_numpy(w_in).unsqueeze(0).to(self.device), qp=torch.tensor([qp_val], device=self.device, dtype=torch.long), s2_seq=s2_seq)

        qm_np = torch.round(enc["qm_cont"]).clamp(-V6_MAX_SYM, V6_MAX_SYM).to(torch.int8)[0, 0].cpu().numpy()
        qs_np = torch.round(enc["qs_cont"]).clamp(-V6_MAX_SYM, V6_MAX_SYM).to(torch.int8)[0, 0].cpu().numpy()
        idx_m2, idx_s2, tr_q = enc["idx_m2"][0, 0].cpu().numpy().astype(np.uint8), enc["idx_s2"][0, 0].cpu().numpy().astype(np.uint8), enc["tr_q"][0, 0].cpu().numpy().astype(np.uint8)
        th_q, sm_q, s2_idx = enc["theta_q"][0, 0].cpu().numpy().astype(np.uint8), enc["sm_q"][0, 0].cpu().numpy().astype(np.uint8), enc["s2_idx"][0].cpu().numpy().astype(np.uint8)
        t_full, t4_tot = int(qm_np.shape[1]), int(s2_idx.shape[2])

        pr_m, pr_s = compute_laplace_priors_np(self.net, qp_val, idx_m2, idx_s2, tr_q, s2_idx)
        bm2, bs2, btr, bth, bsm, bs2i = _pack_delta_u8(idx_m2), _pack_delta_u8(idx_s2), _pack_delta_u8(tr_q), _pack_delta_u8(th_q), _pack_delta_u8(sm_q), _pack_delta_u8(s2_idx)
        bqm, bqs = encode_v6_laplace_rans(qm_np, pr_m), encode_v6_laplace_rans(qs_np, pr_s)
        hdr = struct.pack(_OA6_HDR_FMT, MAGIC_AUD6, qp_val, 2, F_CODED, F_SIDE_CODED, NUM_BARK_BANDS, float(scale), t4_tot, orig_n, t_full, len(bm2), len(bs2), len(btr), len(bth), len(bsm), len(bs2i), len(bqm), len(bqs))
        blob, dur = hdr + bm2 + bs2 + btr + bth + bsm + bs2i + bqm + bqs, max(1e-3, orig_n / float(AUDIO_V4_SAMPLE_RATE))
        return blob, {"codec": "omni_audio_v6_mdct", "sample_rate": AUDIO_V4_SAMPLE_RATE, "channels": 2, "qp": qp_val, "t4_frames": t4_tot, "orig_samples": orig_n,
                      "kbps": round((len(blob) * 8.0) / dur / 1000.0, 2), "env_kbps": round(((len(bm2) + len(bs2) + len(btr) + len(bth) + len(bsm)) * 8.0) / dur / 1000.0, 2),
                      "s2_map_kbps": round((len(bs2i) * 8.0) / dur / 1000.0, 2), "s2_mean_mult": round(float(AUD6_STEP_LUT[s2_idx].mean()), 3),
                      "nonzero_pct": round(float((qm_np != 0).mean()) * 100.0, 2), "stereo_mode": "psycho_mdct_intensity_stereo"}

    def parse_oa6(self, blob: bytes) -> dict[str, Any]:
        magic, qp, ch, fm, fs, nb, sc, t4, n, tf, *lens = struct.unpack(_OA6_HDR_FMT, blob[:_OA6_HDR_SZ])
        if magic != MAGIC_AUD6: raise ValueError(f"Invalid OmniAudio-V6.3 magic: {magic!r}")
        p, out = _OA6_HDR_SZ, {"qp": int(qp), "ch": int(ch), "f_mid": int(fm), "f_side": int(fs), "n_bark": int(nb), "scale": float(sc), "t4_tot": int(t4), "orig_samples": int(n), "t_full": int(tf)}
        for k, ln in zip(("bm2", "bs2", "btr", "bth", "bsm", "bs2i", "bqm", "bqs"), lens):
            out[k] = blob[p : p + ln]; p += ln
        return out

    @torch.no_grad()
    def decode_stereo_48k(self, blob: bytes, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
        st = self.parse_oa6(blob)
        t4, tf = st["t4_tot"], st["t_full"]
        idx_m2, idx_s2 = _unpack_delta_u8(st["bm2"], (st["n_bark"], t4 * 2), 43), _unpack_delta_u8(st["bs2"], (SIDE_BAND_CUT, t4 * 2), 43)
        tr_q, th_q, sm_q = _unpack_delta_u8(st["btr"], (1, tf), 14), _unpack_delta_u8(st["bth"], (NUM_HI_BANDS, t4), 14), _unpack_delta_u8(st["bsm"], (NUM_HI_BANDS, t4), 15)
        s2_idx = _unpack_delta_u8(st["bs2i"], (2, st["n_bark"], t4), 7)
        pr_m, pr_s = compute_laplace_priors_np(self.net, st["qp"], idx_m2, idx_s2, tr_q, s2_idx, f_mid=st["f_mid"], f_side=st["f_side"])
        qm_np, qs_np = decode_v6_laplace_rans(st["bqm"], st["f_mid"], tf, pr_m), decode_v6_laplace_rans(st["bqs"], st["f_side"], tf, pr_s)
        tgt = min(st["orig_samples"], int(round(max_seconds * AUDIO_V4_SAMPLE_RATE))) if (max_seconds and max_seconds > 0) else st["orig_samples"]
        t4_use = min(t4, max(1, (tgt // 2048) + 4)) if tgt < st["orig_samples"] else t4
        tf_use = t4_use * 4
        wav_t, _ = self.net.decode_mdct(
            torch.from_numpy(qm_np[:, :tf_use].astype(np.float32)).view(1, 1, st["f_mid"], tf_use).to(self.device),
            torch.from_numpy(qs_np[:, :tf_use].astype(np.float32)).view(1, 1, st["f_side"], tf_use).to(self.device),
            qp=torch.tensor([st["qp"]], device=self.device, dtype=torch.long),
            idx_m2=torch.from_numpy(idx_m2[:, : t4_use * 2]).view(1, 1, st["n_bark"], t4_use * 2).to(self.device),
            idx_s2=torch.from_numpy(idx_s2[:, : t4_use * 2]).view(1, 1, SIDE_BAND_CUT, t4_use * 2).to(self.device),
            tr_q=torch.from_numpy(tr_q[:, :tf_use]).view(1, 1, 1, tf_use).to(self.device),
            theta_q=torch.from_numpy(th_q[:, :t4_use]).view(1, 1, NUM_HI_BANDS, t4_use).to(self.device),
            sm_q=torch.from_numpy(sm_q[:, :t4_use]).view(1, 1, NUM_HI_BANDS, t4_use).to(self.device),
            s2_idx=torch.from_numpy(s2_idx[:, :, :t4_use]).unsqueeze(0).to(self.device), orig_len=tgt,
        )
        wav = wav_t[0].float().cpu().numpy()[:, :tgt]
        return np.clip(wav / st["scale"] if (st["scale"] > 0 and abs(st["scale"] - 1.0) > 1e-4) else wav, -1.0, 1.0).astype(np.float32), AUDIO_V4_SAMPLE_RATE

    def iter_stream_pcm16(self, blob: bytes, orig_ch: int = 2, start_sec: float = 0.0, end_sec: float | None = None, chunk_sec: float = 2.0) -> Iterator[bytes]:
        wav_2n, sr = self.decode_stereo_48k(blob)
        s0, s1 = max(0, int(round(max(0.0, start_sec) * sr))), (wav_2n.shape[1] if end_sec is None else min(wav_2n.shape[1], int(round(end_sec * sr))))
        step = max(sr // 2, int(round(chunk_sec * sr)))
        for p in range(s0, max(s0, s1), step):
            sl = wav_2n[:, p : min(s1, p + step)]
            yield np.clip(np.round(np.clip(np.mean(sl, axis=0) if orig_ch == 1 else sl.T, -1.0, 1.0) * 32767.0), -32768, 32767).astype("<i2").tobytes()
