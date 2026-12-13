"""OmniAudio-V5 End-to-End `OA5` Codec Engine & Streaming Support."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omnicodec.neural.audio_moss_v4 import (
    AUDIO_V4_DOWNSAMPLE,
    AUDIO_V4_SAMPLE_RATE,
    MOSS_V2_REPO_ID,
)
from omnicodec.neural.audio_qwen3_omni import (
    CHUNK_DRIFT_DIM,
    CHUNK_FRAMES,
    DEPTH_LUT,
    FILE_CODE_DIM,
    FILM_CODE_DIM,
    MAX_ACTIVE_NQ,
    NUM_DEPTH_LEVELS,
    AudioDecoderWeightAdapter,
    AudioDepthController,
    AudioHyperWeightEditor,
    System2Qwen3OmniAudio,
    extract_psychoacoustic_frame_features,
)
from omnicodec.neural.audio_v5_predictor import (
    FastVariableDepthPredictor,
    pack_variable_10bit,
    unpack_variable_10bit,
)

MAGIC_AUD5 = b"OA5\x01"
MAGIC_AUD5_MS = b"OA5\x02"
_OA5_HDR_FMT = ">4sBBHHIfIHH"
_OA5_HDR_SZ = struct.calcsize(_OA5_HDR_FMT)
_OA5_MS_FMT = ">4sfII"
_OA5_MS_SZ = struct.calcsize(_OA5_MS_FMT)


def find_audio_v5_checkpoint() -> Path | None:
    repo_root = Path(__file__).resolve().parents[2]
    for p in (
        Path("models/omni_audio_v5_hyper.pt"),
        repo_root / "models/omni_audio_v5_hyper.pt",
        Path("models/omni_audio_v5_hyper.best.pt"),
        repo_root / "models/omni_audio_v5_hyper.best.pt",
        Path.home() / ".cache/omnicodec/omni_audio_v5_hyper.pt",
    ):
        if p.exists() and p.stat().st_size > 1_000_000:
            return p
    return None


def _pack_int8(x: torch.Tensor) -> bytes:
    return torch.round(torch.tanh(x).clamp(-1.0, 1.0) * 127.0).to(torch.int8).detach().cpu().numpy().tobytes()


def _unpack_int8(blob: bytes, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.from_numpy((np.frombuffer(blob, dtype=np.int8).astype(np.float32) / 127.0).copy()).reshape(shape).to(device)


def decode_variable_depth_latents(moss_tokenizer: Any, codes_bkt: torch.Tensor, depth_idx_bt: torch.Tensor) -> torch.Tensor:
    b, _, t = codes_bkt.shape
    dev, q = codes_bkt.device, moss_tokenizer.quantizer
    k_bt = torch.tensor(DEPTH_LUT, device=dev, dtype=torch.long)[depth_idx_bt]
    emb = torch.zeros((b, q.rvq_dim, t), device=dev, dtype=torch.float32)
    for i in range(int(k_bt.max().item())):
        mi = (i < k_bt).unsqueeze(1).float()
        if bool(mi.any().item()):
            emb = emb + q.quantizers[i].decode_code(codes_bkt[:, i, :]).float() * mi
    return q.output_proj(emb.float()).float()


def decode_latents_with_moss(moss_tokenizer: Any, z_768: torch.Tensor) -> torch.Tensor:
    b, _, t = z_768.shape
    clen = torch.full((b,), t, device=z_768.device, dtype=torch.long)
    with moss_tokenizer._codec_inference_autocast():
        audio, alen = z_768, clen
        for dm in moss_tokenizer.decoder:
            audio, alen = dm(audio, alen)
    audio, _ = moss_tokenizer._restore_channels_from_codec(audio, alen)
    return audio.float()


class OmniAudioV5Module(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.depth_controller = AudioDepthController()
        self.hyper_editor = AudioHyperWeightEditor()
        self.decoder_adapter = AudioDecoderWeightAdapter()
        self.entropy_predictor = FastVariableDepthPredictor()

    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        torch.save(
            {
                "version": 5,
                "arch": "omni_audio_v5_qwen3_omni_hyper",
                "depth_lut": list(DEPTH_LUT),
                "state_dict": {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in self.state_dict().items()},
                "meta": extra_meta or {},
            },
            str(tmp),
        )
        tmp.replace(p)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "OmniAudioV5Module":
        raw = torch.load(str(path), map_location="cpu", weights_only=False)
        m = cls()
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in raw["state_dict"].items()}, strict=True)
        return m.to(device).eval()


class OmniAudioV5Codec:
    """Production `OA5` Engine: Encode-Only Qwen3-Omni + Dynamic Depth + Instant File Adapter + Fast rANS."""

    def __init__(self, device: str | torch.device = "cpu", checkpoint_path: str | Path | None = None) -> None:
        self.device = torch.device(device)
        self._tokenizer: Any | None = None
        self._s2_audio: System2Qwen3OmniAudio | None = None
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else find_audio_v5_checkpoint()
        if ckpt is None or not ckpt.exists():
            raise FileNotFoundError("Missing models/omni_audio_v5_hyper.pt")
        self.module = OmniAudioV5Module.from_checkpoint(ckpt, device=self.device)
        self.module.entropy_predictor.cpu()
        self.ckpt_path = ckpt

    def _ensure_tokenizer(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoModel
            self._tokenizer = AutoModel.from_pretrained(MOSS_V2_REPO_ID, trust_remote_code=True, low_cpu_mem_usage=True).eval().to(self.device)
        return self._tokenizer

    def _ensure_s2_audio(self) -> System2Qwen3OmniAudio:
        if self._s2_audio is None:
            self._s2_audio = System2Qwen3OmniAudio().to(self.device).eval()
        return self._s2_audio

    @torch.no_grad()
    def _encode_single_stream(self, wav_stereo: np.ndarray, quality: int = 32, window_frames: int = 128) -> tuple[bytes, dict[str, Any]]:
        orig_samples = int(wav_stereo.shape[1])
        tok, s2 = self._ensure_tokenizer(), self._ensure_s2_audio()
        peak = float(np.max(np.abs(wav_stereo))) if orig_samples > 0 else 0.0
        scale = 1.0 if peak <= 0.98 else (0.98 / peak)
        w_in = (wav_stereo * scale).astype(np.float32)
        pad = (AUDIO_V4_DOWNSAMPLE - (orig_samples % AUDIO_V4_DOWNSAMPLE)) % AUDIO_V4_DOWNSAMPLE
        if pad:
            w_in = np.pad(w_in, ((0, 0), (0, pad)), mode="constant")
        t_wav = torch.from_numpy(w_in).unsqueeze(0).to(self.device)
        cd = 8.0 if t_wav.shape[-1] > AUDIO_V4_SAMPLE_RATE * 10 else None
        ac = tok.encode(t_wav, num_quantizers=MAX_ACTIVE_NQ, chunk_duration=cd, return_dict=True).audio_codes
        codes_t = (ac[:, 0, :] if ac.ndim == 3 else ac)[:MAX_ACTIVE_NQ].unsqueeze(0).long()
        t_len, q = int(codes_t.shape[2]), tok.quantizer
        z_moss = sum(q.quantizers[i].decode_code(codes_t[:, i, :]).float() for i in range(MAX_ACTIVE_NQ))
        s2_seq = s2.extract_aligned(t_wav, t_moss=t_len)
        psycho = extract_psychoacoustic_frame_features(t_wav, t_frames=t_len)
        depth_idx_np = AudioDepthController.apply_quality_bias(self.module.depth_controller(s2_seq, z_moss, psycho), quality).argmax(-1)[0].cpu().numpy().astype(np.uint8)
        file_c, film_c, drift_c = self.module.hyper_editor(s2_seq, z_moss, psycho)
        fb, flb, db = _pack_int8(file_c[0]), _pack_int8(film_c[0]), _pack_int8(drift_c[0])
        codes_np = codes_t[0].cpu().numpy().astype(np.int32)
        fc_np = np.frombuffer(fb, dtype=np.int8).astype(np.float32) / 127.0
        raw_tok = pack_variable_10bit(codes_np, depth_idx_np)
        rans_tok = self.module.entropy_predictor.encode_variable_rans(codes_np, depth_idx_np, fc_np, window_frames=window_frames)
        tok_payload, coded_flag = (rans_tok, 1) if len(rans_tok) < len(raw_tok) else (raw_tok, 0)
        dz = zlib.compress(depth_idx_np.tobytes(), level=9)
        hdr = struct.pack(_OA5_HDR_FMT, MAGIC_AUD5, coded_flag, len(DEPTH_LUT), window_frames, int(drift_c.shape[1]), t_len, float(scale), orig_samples, len(dz), len(db))
        blob = hdr + fb + flb + db + dz + tok_payload
        avg_nq = float(np.mean([DEPTH_LUT[int(d)] for d in depth_idx_np])) if t_len > 0 else 0.0
        return blob, {
            "codec": "omni_audio_v5_qwen3_omni_hyper", "sample_rate": AUDIO_V4_SAMPLE_RATE, "channels": 2,
            "avg_n_q": round(avg_nq, 2), "n_q": round(avg_nq, 1), "coded_with_predictor": bool(coded_flag),
            "frames_12_5hz": t_len, "orig_samples": orig_samples, "file_adapter_bytes": len(fb) + len(flb) + len(db),
            "kbps": round((len(blob) * 8.0) / max(1e-3, orig_samples / float(AUDIO_V4_SAMPLE_RATE)) / 1000.0, 2),
        }

    @torch.no_grad()
    def encode_stereo_48k(self, wav_stereo: np.ndarray, quality: int = 32, window_frames: int = 128) -> tuple[bytes, dict[str, Any]]:
        orig_samples = int(wav_stereo.shape[1])
        if orig_samples >= 4800 and wav_stereo.shape[0] == 2:
            mid = 0.5 * (wav_stereo[0] + wav_stereo[1])
            side = 0.5 * (wav_stereo[0] - wav_stereo[1])
            mid_rms = float(np.sqrt(np.mean(mid * mid)))
            side_rms = float(np.sqrt(np.mean(side * side)))
            # Adaptive Mid/Side Stereo: preserves 100% of wide stereo chords/instruments without collapsing side energy!
            if side_rms >= 0.04 * max(1e-5, mid_rms):
                s_gain = min(8.0, 0.90 / max(1e-5, float(np.max(np.abs(side)))))
                mid_b, m_meta = self._encode_single_stream(np.stack([mid, mid], axis=0), quality=quality, window_frames=window_frames)
                side_b, s_meta = self._encode_single_stream(np.stack([side * s_gain, side * s_gain], axis=0), quality=max(32, quality - 8), window_frames=window_frames)
                blob = struct.pack(_OA5_MS_FMT, MAGIC_AUD5_MS, float(s_gain), len(mid_b), len(side_b)) + mid_b + side_b
                return blob, {
                    **m_meta,
                    "stereo_mode": "mid_side",
                    "side_avg_n_q": s_meta["avg_n_q"],
                    "file_adapter_bytes": int(m_meta["file_adapter_bytes"]) + int(s_meta["file_adapter_bytes"]),
                    "kbps": round((len(blob) * 8.0) / max(1e-3, orig_samples / float(AUDIO_V4_SAMPLE_RATE)) / 1000.0, 2),
                }
        return self._encode_single_stream(wav_stereo, quality=quality, window_frames=window_frames)

    def parse_oa5(self, blob: bytes) -> dict[str, Any]:
        magic, coded_flag, _, wf, nc, t_len, scale, orig_samples, dz_len, db_len = struct.unpack(_OA5_HDR_FMT, blob[:_OA5_HDR_SZ])
        if magic != MAGIC_AUD5:
            raise ValueError(f"Invalid OmniAudio-V5 magic: {magic!r}")
        p = _OA5_HDR_SZ
        fb, flb = blob[p : p + FILE_CODE_DIM], blob[p + FILE_CODE_DIM : p + FILE_CODE_DIM + FILM_CODE_DIM]
        p2 = p + FILE_CODE_DIM + FILM_CODE_DIM
        db, dz, tok_payload = blob[p2 : p2 + db_len], blob[p2 + db_len : p2 + db_len + dz_len], blob[p2 + db_len + dz_len :]
        d_np = np.frombuffer(zlib.decompress(dz), dtype=np.uint8).copy()
        fc_np = np.frombuffer(fb, dtype=np.int8).astype(np.float32) / 127.0
        codes_np = self.module.entropy_predictor.decode_variable_rans(tok_payload, d_np, fc_np, window_frames=wf) if coded_flag == 1 else unpack_variable_10bit(tok_payload, d_np)
        return {"codes_np": codes_np, "depth_idx_np": d_np, "file_bytes": fb, "film_bytes": flb, "drift_bytes": db, "n_chunks": nc, "scale": scale, "orig_samples": orig_samples, "t_len": t_len, "window_frames": wf, "coded_flag": coded_flag}

    @torch.no_grad()
    def decode_frames(self, st: dict[str, Any], codes_np: np.ndarray, d_np: np.ndarray, f_offset: int = 0) -> np.ndarray:
        tok = self._ensure_tokenizer()
        t_cur = len(d_np)
        # Keep MOSS-v2 strictly within its native 10.0s (125-frame) causal transformer context window!
        if t_cur > 100:
            parts: list[np.ndarray] = []
            step, pad = 96, 8
            for f0 in range(0, t_cur, step):
                f1, c0 = min(t_cur, f0 + step), max(0, f0 - pad)
                w = self.decode_frames(st, codes_np[:, c0:f1], d_np[c0:f1], f_offset=f_offset + c0)
                parts.append(w[:, (f0 - c0) * AUDIO_V4_DOWNSAMPLE : (f1 - c0) * AUDIO_V4_DOWNSAMPLE])
            return np.concatenate(parts, axis=1)
        ct, dt = torch.from_numpy(codes_np.astype(np.int64)).unsqueeze(0).to(self.device), torch.from_numpy(d_np.astype(np.int64)).unsqueeze(0).to(self.device)
        z = decode_variable_depth_latents(tok, ct, dt)
        drift_full = _unpack_int8(st["drift_bytes"], (1, st["n_chunks"], CHUNK_DRIFT_DIM), self.device)
        c0 = min(st["n_chunks"] - 1, f_offset // CHUNK_FRAMES)
        c1 = min(st["n_chunks"], max(c0 + 1, (f_offset + t_cur + CHUNK_FRAMES - 1) // CHUNK_FRAMES))
        z = self.module.decoder_adapter(z, _unpack_int8(st["file_bytes"], (1, FILE_CODE_DIM), self.device), _unpack_int8(st["film_bytes"], (1, FILM_CODE_DIM), self.device), drift_full[:, c0:c1, :], F.one_hot(dt, NUM_DEPTH_LEVELS).float())
        return decode_latents_with_moss(tok, z).squeeze(0).detach().cpu().float().numpy()

    @torch.no_grad()
    def _decode_single_stream(self, blob: bytes, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
        st = self.parse_oa5(blob)
        codes_np, d_np, orig_samples = st["codes_np"], st["depth_idx_np"], st["orig_samples"]
        if max_seconds is not None and max_seconds > 0:
            mf = max(1, int(math.ceil(max_seconds * 12.5)))
            codes_np, d_np = codes_np[:, :mf], d_np[:mf]
            orig_samples = min(orig_samples, int(round(max_seconds * AUDIO_V4_SAMPLE_RATE)))
        wav = self.decode_frames(st, codes_np, d_np, f_offset=0)[:, :orig_samples]
        if st["scale"] > 0 and abs(st["scale"] - 1.0) > 1e-4:
            wav = wav / st["scale"]
        return np.clip(wav, -1.0, 1.0).astype(np.float32), AUDIO_V4_SAMPLE_RATE

    @torch.no_grad()
    def decode_stereo_48k(self, blob: bytes, max_seconds: float | None = None) -> tuple[np.ndarray, int]:
        if blob[:4] == MAGIC_AUD5_MS:
            _, s_gain, m_len, s_len = struct.unpack(_OA5_MS_FMT, blob[:_OA5_MS_SZ])
            mid_b = blob[_OA5_MS_SZ : _OA5_MS_SZ + m_len]
            side_b = blob[_OA5_MS_SZ + m_len : _OA5_MS_SZ + m_len + s_len]
            w_m, sr = self._decode_single_stream(mid_b, max_seconds=max_seconds)
            w_s, _ = self._decode_single_stream(side_b, max_seconds=max_seconds)
            n = min(w_m.shape[1], w_s.shape[1])
            mid = w_m[:, :n].mean(axis=0)
            side = w_s[:, :n].mean(axis=0) / max(1e-6, float(s_gain))
            return np.clip(np.stack([mid + side, mid - side], axis=0), -1.0, 1.0).astype(np.float32), sr
        return self._decode_single_stream(blob, max_seconds=max_seconds)

    def iter_stream_pcm16(self, blob: bytes, orig_ch: int, start_sec: float = 0.0, end_sec: float | None = None, chunk_sec: float = 1.6) -> Iterator[bytes]:
        if blob[:4] == MAGIC_AUD5_MS:
            _, s_gain, m_len, s_len = struct.unpack(_OA5_MS_FMT, blob[:_OA5_MS_SZ])
            st_m = self.parse_oa5(blob[_OA5_MS_SZ : _OA5_MS_SZ + m_len])
            st_s = self.parse_oa5(blob[_OA5_MS_SZ + m_len : _OA5_MS_SZ + m_len + s_len])
            t_len, orig_samples = min(st_m["t_len"], st_s["t_len"]), st_m["orig_samples"]
            f_start = max(0, int(math.floor(max(0.0, start_sec) * 12.5)))
            f_end = t_len if end_sec is None else min(t_len, max(f_start + 1, int(math.ceil(end_sec * 12.5))))
            step_f, ctx_pad = max(4, int(round(chunk_sec * 12.5))), 4
            for f0 in range(f_start, f_end, step_f):
                f1, c0 = min(f_end, f0 + step_f), max(0, f0 - ctx_pad)
                wm = self.decode_frames(st_m, st_m["codes_np"][:, c0:f1], st_m["depth_idx_np"][c0:f1], f_offset=c0)
                ws = self.decode_frames(st_s, st_s["codes_np"][:, c0:f1], st_s["depth_idx_np"][c0:f1], f_offset=c0)
                s0, s1 = (f0 - c0) * AUDIO_V4_DOWNSAMPLE, (f1 - c0) * AUDIO_V4_DOWNSAMPLE
                lim = max(0, orig_samples - f0 * AUDIO_V4_DOWNSAMPLE)
                sl_m, sl_s = wm[:, s0:s1][:, :lim], ws[:, s0:s1][:, :lim]
                if sl_m.shape[1] == 0:
                    break
                if st_m["scale"] > 0 and abs(st_m["scale"] - 1.0) > 1e-4:
                    sl_m = sl_m / st_m["scale"]
                if st_s["scale"] > 0 and abs(st_s["scale"] - 1.0) > 1e-4:
                    sl_s = sl_s / st_s["scale"]
                mid = sl_m.mean(axis=0)
                side = sl_s.mean(axis=0) / max(1e-6, float(s_gain))
                arr = mid if orig_ch == 1 else np.stack([mid + side, mid - side], axis=1)
                yield np.clip(np.round(np.clip(arr, -1.0, 1.0) * 32767.0), -32768, 32767).astype("<i2").tobytes()
            return
        st = self.parse_oa5(blob)
        t_len, orig_samples, scale = st["t_len"], st["orig_samples"], st["scale"]
        f_start = max(0, int(math.floor(max(0.0, start_sec) * 12.5)))
        f_end = t_len if end_sec is None else min(t_len, max(f_start + 1, int(math.ceil(end_sec * 12.5))))
        step_f, ctx_pad = max(4, int(round(chunk_sec * 12.5))), 4
        for f0 in range(f_start, f_end, step_f):
            f1, c0 = min(f_end, f0 + step_f), max(0, f0 - ctx_pad)
            wav_2n = self.decode_frames(st, st["codes_np"][:, c0:f1], st["depth_idx_np"][c0:f1], f_offset=c0)
            sl = wav_2n[:, (f0 - c0) * AUDIO_V4_DOWNSAMPLE : (f1 - c0) * AUDIO_V4_DOWNSAMPLE][:, : max(0, orig_samples - f0 * AUDIO_V4_DOWNSAMPLE)]
            if sl.shape[1] == 0:
                break
            if scale > 0 and abs(scale - 1.0) > 1e-4:
                sl = sl / scale
            arr = np.mean(sl, axis=0) if orig_ch == 1 else sl.T
            yield np.clip(np.round(np.clip(arr, -1.0, 1.0) * 32767.0), -32768, 32767).astype("<i2").tobytes()
