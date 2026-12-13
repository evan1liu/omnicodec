"""OmniAudio-V6 Bitstream (`OA6\x01`), Zero-Drift 4x4 Block-Skip Rust `rANS`, & Streaming Codec."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any, Iterator

import constriction
import numpy as np
import torch

from omnicodec.neural.audio_moss_v4 import AUDIO_V4_SAMPLE_RATE
from omnicodec.neural.audio_v6_mdct import LATENT_CH, LATENT_F, MDCT_HOP, NUM_BARK_BANDS, V6_MAX_SYM, OmniAudioV6Net

MAGIC_AUD6 = b"OA6\x01"
_OA6_HDR_FMT = ">4sBBHHfIIIIII"
_OA6_HDR_SZ = struct.calcsize(_OA6_HDR_FMT)
V6_BLOCK_SCALES = np.array([0.0, 0.25, 0.55, 1.05, 1.90, 3.30, 5.80, 11.0], dtype=np.float64)


def find_audio_v6_checkpoint() -> Path | None:
    root = Path(__file__).resolve().parents[2]
    for p in (Path("models/omni_audio_v6_mdct.pt"), root / "models/omni_audio_v6_mdct.pt",
              Path("models/omni_audio_v6_mdct.best.pt"), root / "models/omni_audio_v6_mdct.best.pt"):
        if p.exists() and p.stat().st_size > 1_000_000:
            return p
    return None


def quality_to_audio_v6_qp(quality: int) -> int:
    return int(round(float(np.interp(float(max(1, min(100, int(quality)))), [1.0, 32.0, 55.0, 80.0, 100.0], [8.0, 24.0, 38.0, 52.0, 63.0]))))


def encode_v6_y_rans(y_i8: np.ndarray) -> bytes:
    """Universal Zero-Drift 4x4 block-skip Rust rANS for `(C, H, W)` int8 audio latents."""
    c, h, w = y_i8.shape
    bh, bw = (h + 3) // 4, (w + 3) // 4
    yp = np.zeros((c, bh * 4, bw * 4), dtype=np.int8)
    yp[:, :h, :w] = y_i8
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
    idx_z = zlib.compress(idx.tobytes(), level=9)
    return struct.pack(">BI", 2, len(idx_z)) + idx_z + rans_b


def decode_v6_y_rans(blob: bytes, c: int, h: int, w: int) -> np.ndarray:
    ver, idx_len = struct.unpack(">BI", blob[:5])
    if ver != 2:
        raise ValueError(f"Unsupported OmniAudio-V6 rANS version: {ver}")
    bh, bw = (h + 3) // 4, (w + 3) // 4
    idx = np.frombuffer(zlib.decompress(blob[5 : 5 + idx_len]), dtype=np.uint8).reshape(c, bh, bw)
    blocks = np.zeros((c, bh, bw, 4, 4), dtype=np.int8)
    nz = idx > 0
    if int(np.sum(nz)) > 0:
        scales = np.repeat(V6_BLOCK_SCALES[idx[nz]], 16).astype(np.float64)
        coder = constriction.stream.stack.AnsCoder(np.frombuffer(blob[5 + idx_len :], dtype=np.uint32).copy())
        blocks[nz] = coder.decode(constriction.stream.model.QuantizedGaussian(-V6_MAX_SYM, V6_MAX_SYM), np.zeros_like(scales), scales).astype(np.int8).reshape(-1, 4, 4)
    return blocks.transpose(0, 1, 3, 2, 4).reshape(c, bh * 4, bw * 4)[:, :h, :w].copy()


def _pack_env_idx(env_u8: np.ndarray) -> bytes:
    arr = env_u8.astype(np.int16)
    d = np.empty_like(arr); d[:, :, 0], d[:, :, 1:] = arr[:, :, 0], arr[:, :, 1:] - arr[:, :, :-1]
    return zlib.compress(((d << 1) ^ (d >> 15)).astype(np.uint8).tobytes(), level=9)


def _unpack_env_idx(blob: bytes, t2: int) -> np.ndarray:
    zz = np.frombuffer(zlib.decompress(blob), dtype=np.uint8).reshape(2, NUM_BARK_BANDS, t2).astype(np.int16)
    return np.clip(np.cumsum((zz >> 1) ^ -(zz & 1), axis=2), 0, 84).astype(np.uint8)


class OmniAudioV6Codec:
    """Production `OA6` Engine: 48 kHz True Stereo MDCT + Qwen3-Omni Masking + Zero-Drift Rust `rANS`."""

    def __init__(self, device: str | torch.device = "cpu", checkpoint_path: str | Path | None = None, load_s2: bool = True) -> None:
        self.device = torch.device(device)
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else find_audio_v6_checkpoint()
        if ckpt is None or not ckpt.exists():
            raise FileNotFoundError("Missing models/omni_audio_v6_mdct.pt")
        self.net, self.ckpt_path, self._load_s2, self._s2_audio = OmniAudioV6Net.from_checkpoint(ckpt, device=self.device), ckpt, load_s2, None

    def _get_s2(self) -> Any | None:
        if not self._load_s2:
            return None
        if self._s2_audio is None:
            try:
                from omnicodec.neural.audio_qwen3_omni import System2Qwen3OmniAudio
                self._s2_audio = System2Qwen3OmniAudio().to(self.device).eval()
            except Exception:
                self._load_s2 = False; return None
        return self._s2_audio

    @torch.no_grad()
    def encode_stereo_48k(self, wav_stereo: np.ndarray, quality: int = 55) -> tuple[bytes, dict[str, Any]]:
        orig_n = int(wav_stereo.shape[1])
        peak = float(np.max(np.abs(wav_stereo))) if orig_n > 0 else 0.0
        scale = 1.0 if peak <= 0.98 else (0.98 / peak)
        w_in, qp_val = (wav_stereo * scale).astype(np.float32), quality_to_audio_v6_qp(quality)
        qp_t, chunk_n, s2 = torch.tensor([qp_val], device=self.device, dtype=torch.long), AUDIO_V4_SAMPLE_RATE * 16, self._get_s2()
        y_parts, env_parts, g_parts = [], [], []
        for s0 in range(0, max(1, orig_n), chunk_n):
            seg = w_in[:, s0 : min(orig_n, s0 + chunk_n)]
            t_wav = torch.from_numpy(seg).unsqueeze(0).to(self.device)
            s2_seq = None
            if s2 is not None:
                try: s2_seq = s2.extract_aligned(t_wav, t_moss=max(1, int(round(seg.shape[1] / 3840.0))))
                except Exception: s2_seq = None
            enc = self.net.encode_latents(t_wav, qp=qp_t, s2_seq=s2_seq, quantize_env=True)
            y_parts.append(torch.round(enc["y_scaled"]).clamp(-V6_MAX_SYM, V6_MAX_SYM).to(torch.int8)[0].cpu().numpy())
            env_parts.append(enc["env_idx"][0].cpu().numpy())
            g_parts.append(enc["g_idx"][0].cpu().numpy().astype(np.uint8))
        y_all, env_all, g_all = np.concatenate(y_parts, axis=2), np.concatenate(env_parts, axis=2), np.concatenate(g_parts, axis=1)
        t2_tot = int(y_all.shape[2])
        env_b, g_b, y_b = _pack_env_idx(env_all), zlib.compress(g_all.tobytes(), level=9), encode_v6_y_rans(y_all)
        hdr = struct.pack(_OA6_HDR_FMT, MAGIC_AUD6, qp_val, LATENT_CH, LATENT_F, NUM_BARK_BANDS, float(scale), t2_tot, orig_n, t2_tot * 2, len(env_b), len(g_b), len(y_b))
        blob, dur = hdr + env_b + g_b + y_b, max(1e-3, orig_n / float(AUDIO_V4_SAMPLE_RATE))
        return blob, {"codec": "omni_audio_v6_mdct", "sample_rate": AUDIO_V4_SAMPLE_RATE, "channels": 2, "qp": qp_val, "t2_frames": t2_tot,
                      "orig_samples": orig_n, "kbps": round((len(blob) * 8.0) / dur / 1000.0, 2), "env_kbps": round((len(env_b) * 8.0) / dur / 1000.0, 2),
                      "s2_map_kbps": round((len(g_b) * 8.0) / dur / 1000.0, 2), "nonzero_pct": round(float((y_all != 0).mean()) * 100.0, 2), "stereo_mode": "joint_mid_side_mdct"}

    def parse_oa6(self, blob: bytes) -> dict[str, Any]:
        magic, qp, c, f, nb, sc, t2, n, tf, el, gl, yl = struct.unpack(_OA6_HDR_FMT, blob[:_OA6_HDR_SZ])
        if magic != MAGIC_AUD6:
            raise ValueError(f"Invalid OmniAudio-V6 magic: {magic!r}")
        p = _OA6_HDR_SZ
        return {"qp": int(qp), "lat_c": int(c), "lat_f": int(f), "n_bark": int(nb), "scale": float(sc), "t2_tot": int(t2), "orig_samples": int(n), "t_full_tot": int(tf), "env_b": blob[p : p + el], "g_b": blob[p + el : p + el + gl], "y_b": blob[p + el + gl : p + el + gl + yl]}

    @torch.no_grad()
    def decode_stereo_48k(self, blob: bytes, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
        st = self.parse_oa6(blob)
        env_np, g_np = _unpack_env_idx(st["env_b"], st["t2_tot"]), np.frombuffer(zlib.decompress(st["g_b"]), dtype=np.uint8).reshape(st["lat_f"], st["t2_tot"]).copy()
        y_np = decode_v6_y_rans(st["y_b"], st["lat_c"], st["lat_f"], st["t2_tot"])
        tgt = min(st["orig_samples"], int(round(max_seconds * AUDIO_V4_SAMPLE_RATE))) if (max_seconds and max_seconds > 0) else st["orig_samples"]
        qp_t, chunk_n, out_chunks, t2_cur, rem_o, rem_n = torch.tensor([st["qp"]], device=self.device, dtype=torch.long), AUDIO_V4_SAMPLE_RATE * 16, [], 0, st["orig_samples"], tgt
        while rem_o > 0 and rem_n > 0 and t2_cur < st["t2_tot"]:
            seg_o = min(chunk_n, rem_o)
            nf = (seg_o + ((MDCT_HOP - (seg_o % MDCT_HOP)) % MDCT_HOP)) // MDCT_HOP + 1
            t2_s = min((nf + ((4 - (nf % 4)) % 4)) // 2, st["t2_tot"] - t2_cur)
            y_t = torch.from_numpy(y_np[:, :, t2_cur : t2_cur + t2_s].astype(np.float32)).unsqueeze(0).to(self.device)
            e_t = torch.from_numpy(env_np[:, :, t2_cur : t2_cur + t2_s]).unsqueeze(0).to(self.device)
            g_t = torch.from_numpy(g_np[:, t2_cur : t2_cur + t2_s]).unsqueeze(0).to(self.device)
            w_np = self.net.decode_latents(y_t, qp=qp_t, env_idx=e_t, g_idx=g_t, orig_len=seg_o)[0][0].float().cpu().numpy()[:, : min(seg_o, rem_n)]
            out_chunks.append(w_np); t2_cur += t2_s; rem_o -= seg_o; rem_n -= w_np.shape[1]
        wav = np.concatenate(out_chunks, axis=1) if out_chunks else np.zeros((2, 0), dtype=np.float32)
        return np.clip(wav / st["scale"] if (st["scale"] > 0 and abs(st["scale"] - 1.0) > 1e-4) else wav, -1.0, 1.0).astype(np.float32), AUDIO_V4_SAMPLE_RATE

    def iter_stream_pcm16(self, blob: bytes, orig_ch: int = 2, start_sec: float = 0.0, end_sec: float | None = None, chunk_sec: float = 2.0) -> Iterator[bytes]:
        wav_2n, sr = self.decode_stereo_48k(blob)
        s0, s1 = max(0, int(round(max(0.0, start_sec) * sr))), (wav_2n.shape[1] if end_sec is None else min(wav_2n.shape[1], int(round(end_sec * sr))))
        step = max(sr // 2, int(round(chunk_sec * sr)))
        for p in range(s0, max(s0, s1), step):
            sl = wav_2n[:, p : min(s1, p + step)]
            yield np.clip(np.round(np.clip(np.mean(sl, axis=0) if orig_ch == 1 else sl.T, -1.0, 1.0) * 32767.0), -32768, 32767).astype("<i2").tobytes()
