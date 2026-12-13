"""OmniAudio-V5 Fast Native-Token Variable-Depth Predictor & Bit-Tight 10-bit Packer."""

from __future__ import annotations

import math
import struct

import constriction
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omnicodec.neural.audio_moss_v4 import AUDIO_V4_VOCAB, _CausalBlock
from omnicodec.neural.audio_qwen3_omni import DEPTH_LUT, FILE_CODE_DIM, MAX_ACTIVE_NQ, NUM_DEPTH_LEVELS


def pack_variable_10bit(codes_np: np.ndarray, depth_idx_np: np.ndarray) -> bytes:
    vals: list[int] = []
    for t, di in enumerate(depth_idx_np):
        k = DEPTH_LUT[int(di)]
        if k > 0:
            vals.extend(codes_np[:k, t].tolist())
    if not vals:
        return b""
    flat = np.asarray(vals, dtype=np.uint16)
    pad = (-flat.size) % 4
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint16)])
    g = flat.reshape(-1, 4).astype(np.uint64)
    p40 = g[:, 0] | (g[:, 1] << 10) | (g[:, 2] << 20) | (g[:, 3] << 30)
    out = np.empty((g.shape[0], 5), dtype=np.uint8)
    for i in range(5):
        out[:, i] = ((p40 >> (8 * i)) & 0xFF).astype(np.uint8)
    return out.tobytes()


def unpack_variable_10bit(blob: bytes, depth_idx_np: np.ndarray) -> np.ndarray:
    t_len = int(depth_idx_np.shape[0])
    out = np.zeros((MAX_ACTIVE_NQ, t_len), dtype=np.int32)
    total_syms = int(sum(DEPTH_LUT[int(di)] for di in depth_idx_np))
    if total_syms == 0 or not blob:
        return out
    a = np.frombuffer(blob, dtype=np.uint8).reshape(-1, 5).astype(np.uint64)
    p40 = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16) | (a[:, 3] << 24) | (a[:, 4] << 32)
    flat = np.stack([p40 & 0x3FF, (p40 >> 10) & 0x3FF, (p40 >> 20) & 0x3FF, (p40 >> 30) & 0x3FF], axis=1).astype(np.int32).ravel()[:total_syms]
    pos = 0
    for t, di in enumerate(depth_idx_np):
        k = DEPTH_LUT[int(di)]
        if k > 0:
            out[:k, t] = flat[pos : pos + k]
            pos += k
    return out


class FastVariableDepthPredictor(nn.Module):
    """Lightweight causal native-audio-token predictor (~2.8M params) on active layers `0..k(t)-1` only."""

    def __init__(self, max_nq: int = MAX_ACTIVE_NQ, vocab_size: int = AUDIO_V4_VOCAB, d_model: int = 256, n_temp: int = 3, n_depth: int = 2, n_heads: int = 4, max_ctx: int = 128) -> None:
        super().__init__()
        self.max_nq, self.vocab_size, self.d_model, self.max_ctx = int(max_nq), int(vocab_size), int(d_model), int(max_ctx)
        self.tok_embs = nn.ModuleList([nn.Embedding(vocab_size + 1, d_model) for _ in range(max_nq)])
        self.file_proj = nn.Linear(FILE_CODE_DIM, d_model)
        self.depth_cond = nn.Embedding(NUM_DEPTH_LEVELS, d_model)
        self.temp_bos = nn.Parameter(torch.zeros(1, 1, d_model))
        self.temp_pos = nn.Embedding(max_ctx, d_model)
        self.temp_blocks = nn.ModuleList([_CausalBlock(d_model, n_heads, d_model * 3) for _ in range(n_temp)])
        self.temp_ln = nn.LayerNorm(d_model)
        self.depth_pos = nn.Embedding(max_nq, d_model)
        self.depth_blocks = nn.ModuleList([_CausalBlock(d_model, n_heads, d_model * 3) for _ in range(n_depth)])
        self.depth_ln = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, vocab_size, bias=False)
        self._masks: dict[tuple[int, str], torch.Tensor] = {}
        import threading
        self._rans_lock = threading.Lock()

    def _causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
        key = (length, str(device))
        if key not in self._masks:
            self._masks[key] = torch.triu(torch.full((length, length), float("-inf"), device=device), diagonal=1)
        return self._masks[key]

    def forward_temporal(self, codes_bkt: torch.Tensor, depth_idx_bt: torch.Tensor, file_code: torch.Tensor) -> torch.Tensor:
        b, nq, t = codes_bkt.shape
        dev = codes_bkt.device
        f_bias = self.file_proj(file_code).unsqueeze(1)
        x = torch.zeros((b, t, self.d_model), device=dev, dtype=f_bias.dtype)
        x[:, 0:1, :] = self.temp_bos.expand(b, 1, -1)
        if t > 1:
            prev_k = torch.tensor(DEPTH_LUT, device=dev, dtype=torch.long)[depth_idx_bt[:, :-1]]
            acc = torch.zeros((b, t - 1, self.d_model), device=dev, dtype=f_bias.dtype)
            for k in range(nq):
                acc = acc + self.tok_embs[k](codes_bkt[:, k, :-1]) * (k < prev_k).unsqueeze(-1).to(f_bias.dtype)
            x[:, 1:, :] = acc / prev_k.float().clamp(min=1.0).sqrt().unsqueeze(-1).to(f_bias.dtype)
        x = x + f_bias + self.depth_cond(depth_idx_bt) + self.temp_pos(torch.arange(t, device=dev) % self.max_ctx).unsqueeze(0)
        mask = self._causal_mask(t, dev)
        for blk in self.temp_blocks:
            x = blk(x, mask)
        return self.temp_ln(x)

    def forward_active_loss(self, codes_bkt: torch.Tensor, depth_idx_bt: torch.Tensor, file_code: torch.Tensor, label_smoothing: float = 0.01) -> tuple[torch.Tensor, float]:
        b, _, t = codes_bkt.shape
        dev = codes_bkt.device
        h_t = self.forward_temporal(codes_bkt, depth_idx_bt, file_code)
        k_bt = torch.tensor(DEPTH_LUT, device=dev, dtype=torch.long)[depth_idx_bt]
        max_k = int(k_bt.max().item())
        if max_k == 0:
            return h_t.sum() * 0.0, 0.0
        h_flat = h_t.reshape(b * t, 1, self.d_model)
        c_flat = codes_bkt[:, :max_k, :].permute(0, 2, 1).reshape(b * t, max_k)
        d_in = torch.empty((b * t, max_k, self.d_model), device=dev, dtype=h_flat.dtype)
        d_in[:, 0:1, :] = h_flat
        for k in range(1, max_k):
            d_in[:, k : k + 1, :] = h_flat + self.tok_embs[k - 1](c_flat[:, k - 1]).unsqueeze(1)
        d_x, d_mask = d_in + self.depth_pos(torch.arange(max_k, device=dev)).unsqueeze(0), self._causal_mask(max_k, dev)
        for blk in self.depth_blocks:
            d_x = blk(d_x, d_mask)
        logits = self.out_head(self.depth_ln(d_x))
        active = (torch.arange(max_k, device=dev).unsqueeze(0) < k_bt.reshape(b * t, 1)).float()
        per_tok = F.cross_entropy(logits.reshape(-1, self.vocab_size), c_flat.reshape(-1), reduction="none", label_smoothing=label_smoothing).reshape(b * t, max_k)
        loss = (per_tok * active).sum() / active.sum().clamp(min=1.0)
        with torch.no_grad():
            raw = F.cross_entropy(logits.reshape(-1, self.vocab_size), c_flat.reshape(-1), reduction="none").reshape(b * t, max_k)
            kbps = (float((raw * active).sum().item()) / math.log(2.0)) / max(1e-6, (b * t) / 12.5) / 1000.0
        return loss, kbps

    @staticmethod
    def _pmf(logits_1d: torch.Tensor) -> np.ndarray:
        p = F.softmax(logits_1d.detach().float(), dim=-1).cpu().numpy().astype(np.float64)
        q = np.maximum(1.0, np.round(p * 65536.0))
        return q / q.sum()

    def _depth_logits_step(self, hf: torch.Tensor, prev_syms: list[int]) -> torch.Tensor:
        """Exact shared depth-step kernel used identically by BOTH encode & decode (0-ULP drift!)."""
        k_len = len(prev_syms) + 1
        di = torch.empty((1, k_len, self.d_model), dtype=torch.float32)
        di[:, 0:1, :] = hf
        for i, s in enumerate(prev_syms):
            di[:, i + 1 : i + 2, :] = hf + self.tok_embs[i](torch.tensor([s], dtype=torch.long)).unsqueeze(1)
        dx = di + self.depth_pos(torch.arange(k_len)).unsqueeze(0)
        dm = self._causal_mask(k_len, torch.device("cpu"))
        for blk in self.depth_blocks:
            dx = blk(dx, dm)
        return self.out_head(self.depth_ln(dx)[:, k_len - 1, :])[0]

    def _get_cpu_copy(self) -> "FastVariableDepthPredictor":
        """Return a thread-safe CPU copy (only 11 MB) so rANS never mutates GPU module device in-place!"""
        if next(self.parameters()).device.type == "cpu":
            return self
        with self._rans_lock:
            cpu_m = FastVariableDepthPredictor(self.max_nq, self.vocab_size, self.d_model, len(self.temp_blocks), len(self.depth_blocks), 4, self.max_ctx)
            cpu_m.load_state_dict({k: v.detach().cpu().float() for k, v in self.state_dict().items()}, strict=True)
            return cpu_m.eval()

    @torch.no_grad()
    def encode_variable_rans(self, codes_np: np.ndarray, depth_idx_np: np.ndarray, file_code_np: np.ndarray, window_frames: int = 128) -> bytes:
        from concurrent.futures import ThreadPoolExecutor

        self.eval()
        m = self._get_cpu_copy()
        fc = torch.from_numpy(file_code_np.astype(np.float32)).unsqueeze(0)
        starts = list(range(0, int(depth_idx_np.shape[0]), window_frames))

        def _enc_win(s: int) -> bytes:
            d_sub, c_sub = depth_idx_np[s : s + window_frames], codes_np[:, s : s + window_frames]
            tw = int(d_sub.shape[0])
            ct = torch.from_numpy(c_sub.astype(np.int64)).unsqueeze(0)
            dt = torch.from_numpy(d_sub.astype(np.int64)).unsqueeze(0)
            per_f: list[list[torch.Tensor]] = []
            for ti in range(tw):
                km = DEPTH_LUT[int(d_sub[ti])]
                if km == 0:
                    per_f.append([])
                    continue
                hf = m.forward_temporal(ct[:, :, : ti + 1], dt[:, : ti + 1], fc)[:, ti : ti + 1, :]
                syms = [int(c_sub[k, ti]) for k in range(km)]
                per_f.append([m._depth_logits_step(hf, syms[:ki]) for ki in range(km)])
            coder = constriction.stream.stack.AnsCoder()
            for ti in range(tw - 1, -1, -1):
                for ki in range(len(per_f[ti]) - 1, -1, -1):
                    coder.encode_reverse(np.array([int(c_sub[ki, ti])], dtype=np.int32), constriction.stream.model.Categorical(self._pmf(per_f[ti][ki]), perfect=False))
            return coder.get_compressed().tobytes()

        if len(starts) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(starts))) as pool:
                blobs = list(pool.map(_enc_win, starts))
        else:
            blobs = [_enc_win(s) for s in starts]
        out = bytearray(struct.pack(">H", len(blobs)))
        for b in blobs:
            out.extend(struct.pack(">I", len(b)) + b)
        return bytes(out)

    @torch.no_grad()
    def decode_variable_rans(self, blob: bytes, depth_idx_np: np.ndarray, file_code_np: np.ndarray, window_frames: int = 128) -> np.ndarray:
        from concurrent.futures import ThreadPoolExecutor

        self.eval()
        m = self._get_cpu_copy()
        t_tot = int(depth_idx_np.shape[0])
        fc = torch.from_numpy(file_code_np.astype(np.float32)).unsqueeze(0)
        (n_c,) = struct.unpack(">H", blob[:2])
        pos, chunks = 2, []
        for _ in range(n_c):
            (cl,) = struct.unpack(">I", blob[pos : pos + 4])
            chunks.append(blob[pos + 4 : pos + 4 + cl])
            pos += 4 + cl

        def _dec_win(args: tuple[int, bytes]) -> tuple[int, np.ndarray]:
            ci, cb = args
            s = ci * window_frames
            tw = min(window_frames, t_tot - s)
            d_sub = depth_idx_np[s : s + tw]
            dt = torch.from_numpy(d_sub.astype(np.int64)).unsqueeze(0)
            dec = constriction.stream.stack.AnsCoder(np.frombuffer(cb, dtype=np.uint32).copy())
            dec_t = torch.zeros((1, MAX_ACTIVE_NQ, tw), dtype=torch.long)
            w_out = np.zeros((MAX_ACTIVE_NQ, tw), dtype=np.int32)
            for ti in range(tw):
                km = DEPTH_LUT[int(d_sub[ti])]
                if km == 0:
                    continue
                hf = m.forward_temporal(dec_t[:, :, : ti + 1], dt[:, : ti + 1], fc)[:, ti : ti + 1, :]
                prev_syms: list[int] = []
                for ki in range(km):
                    lg = m._depth_logits_step(hf, prev_syms)
                    sym = int(dec.decode(constriction.stream.model.Categorical(self._pmf(lg), perfect=False), 1)[0])
                    dec_t[0, ki, ti] = w_out[ki, ti] = sym
                    prev_syms.append(sym)
            return s, w_out

        out = np.zeros((MAX_ACTIVE_NQ, t_tot), dtype=np.int32)
        if len(chunks) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(chunks))) as pool:
                parts = list(pool.map(_dec_win, enumerate(chunks)))
        else:
            parts = [_dec_win(x) for x in enumerate(chunks)]
        for s, w_out in parts:
            out[:, s : s + w_out.shape[1]] = w_out
        return out
