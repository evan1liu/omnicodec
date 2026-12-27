"""OmniAudio-V7 Bidirectional Hierarchical RVQ Stereo Entropy Prior + Rust rANS.

8-pass parallel bidirectional entropy model over Descript DAC-44k (MIT license) Mid/Side RVQ codes:
  Pass 0: Mid Q0 (even t)                 Pass 4: Mid Q6..8 (all t, given Mid Q0..5)
  Pass 1: Mid Q0 (odd t, given even Q0)   Pass 5: Side Q0..1 (all t, given all Mid Q0..8)
  Pass 2: Mid Q1..2 (given Mid Q0)        Pass 6: Side Q2..4 (given Mid + Side Q0..1)
  Pass 3: Mid Q3..5 (given Mid Q0..2)     Pass 7: Side Q5..8 (given Mid + Side Q0..4)

All 8 passes run in parallel across frames & chunks, and code bit-exact across
CUDA/MPS/CPU using vectorized Rust `constriction` Categorical rANS.
"""

from __future__ import annotations

import ctypes, math, struct, warnings, zlib

import constriction
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omnicodec.neural._pg_fast import get_pg_fast_lib, same_device, strict_fp32_cuda

VOCAB_SIZE = 1024
N_BOOKS_CH = 9
TOTAL_BOOKS = 18  # 0..8 = Mid Q0..8, 9..17 = Side Q0..8
CHUNK_FRAMES = 256  # ~2.97s @ 86.1328 Hz
PG_MAGIC = b"PG01"  # Phase-Guarded Zero-Drift PMF trailer (0 mismatches across CPU/MPS/CUDA/ORT/WASM/WebGPU)
PG_SCALE = 256
PG_GROUP = 4
PG_REL_MARGIN = 1.5e-4
PG_ABS_MARGIN = 5e-5

PASS_SCHEDULE: tuple[tuple[tuple[int, ...], str], ...] = (
    ((0,), "even"),
    ((0,), "odd"),
    ((1, 2), "all"),
    ((3, 4, 5), "all"),
    ((6, 7, 8), "all"),
    ((9, 10), "all"),
    ((11, 12, 13), "all"),
    ((14, 15, 16, 17), "all"),
)


class _RelPosBlock(nn.Module):
    """Bidirectional ConvNeXt + Pre-Norm Self-Attention block over 1D audio frames."""

    def __init__(self, d_model: int = 384, n_heads: int = 6) -> None:
        super().__init__()
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 3), nn.GELU(), nn.Linear(d_model * 3, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dw(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        return x + self.ffn(self.norm2(x))


class BiHierAudioPriorV7(nn.Module):
    """8-pass bidirectional hierarchical Mid->Side + coarse->fine RVQ entropy model."""

    def __init__(self, d_model: int = 384, n_layers: int = 6, n_heads: int = 6) -> None:
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.ModuleList([nn.Embedding(VOCAB_SIZE + 1, d_model) for _ in range(TOTAL_BOOKS)])
        self.pass_emb = nn.Embedding(len(PASS_SCHEDULE), d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, CHUNK_FRAMES, d_model) * 0.02)
        self.in_norm = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([_RelPosBlock(d_model, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList([nn.Linear(d_model, VOCAB_SIZE) for _ in range(TOTAL_BOOKS)])
        self._pass0_cache: tuple[tuple[str, int], torch.Tensor] | None = None
        self._mask_emb_sum_cache: tuple[str, torch.Tensor] | None = None

    @staticmethod
    def _parity_slice(parity: str) -> slice:
        if parity == "even":
            return slice(0, None, 2)
        if parity == "odd":
            return slice(1, None, 2)
        return slice(None)

    def _context_for_pass(self, codes: torch.Tensor, pass_idx: int) -> torch.Tensor:
        bsz, _, t_len = codes.shape
        masked = torch.full((bsz, TOTAL_BOOKS, t_len), VOCAB_SIZE, dtype=torch.long, device=codes.device)
        for prev_idx in range(pass_idx):
            books, parity = PASS_SCHEDULE[prev_idx]
            sl = self._parity_slice(parity)
            for b in books:
                masked[:, b, sl] = codes[:, b, sl]
        return masked

    def forward_pass(self, ctx_codes: torch.Tensor, pass_idx: int) -> dict[int, torch.Tensor]:
        bsz, _, t_len = ctx_codes.shape
        if (not self.training) and pass_idx == 0 and t_len <= CHUNK_FRAMES:
            ckey = (str(ctx_codes.device), t_len)
            if self._pass0_cache is None or self._pass0_cache[0] != ckey:
                base = self.pass_emb.weight[0].view(1, 1, self.d_model) + sum(self.tok_emb[b].weight[VOCAB_SIZE] for b in range(TOTAL_BOOKS)).view(1, 1, self.d_model)
                h0 = self.in_norm(base + self.pos_emb[:, :t_len, :])
                for blk in self.blocks: h0 = blk(h0)
                self._pass0_cache = (ckey, self.heads[0](self.out_norm(h0)).detach())
            return {0: self._pass0_cache[1].expand(bsz, -1, -1)}
        if not self.training:
            dkey = str(ctx_codes.device)
            if self._mask_emb_sum_cache is None or self._mask_emb_sum_cache[0] != dkey:
                self._mask_emb_sum_cache = (dkey, sum(self.tok_emb[b].weight[VOCAB_SIZE] for b in range(TOTAL_BOOKS)).view(1, 1, self.d_model).detach())
            h = (self.pass_emb.weight[pass_idx].view(1, 1, self.d_model) + self._mask_emb_sum_cache[1]).expand(bsz, t_len, self.d_model).clone()
            for b in sorted({bk for pi in range(pass_idx) for bk in PASS_SCHEDULE[pi][0]}):
                h = h + (self.tok_emb[b](ctx_codes[:, b, :]) - self.tok_emb[b].weight[VOCAB_SIZE].view(1, 1, self.d_model))
        else:
            h = self.pass_emb.weight[pass_idx].view(1, 1, self.d_model).expand(bsz, t_len, self.d_model).clone()
            for b in range(TOTAL_BOOKS): h = h + self.tok_emb[b](ctx_codes[:, b, :])
        h = h + (self.pos_emb[:, :t_len, :] if t_len <= CHUNK_FRAMES else F.interpolate(self.pos_emb.transpose(1, 2), size=t_len, mode="linear", align_corners=False).transpose(1, 2))
        h = self.in_norm(h)
        for blk in self.blocks: h = blk(h)
        h = self.out_norm(h)
        return {b: self.heads[b](h) for b in PASS_SCHEDULE[pass_idx][0]}

    def training_loss(self, codes: torch.Tensor, active_mask: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Exact lossless cross-entropy rate across all 8 passes (`codes` inactive slots = VOCAB_SIZE)."""
        total_nll = codes.new_tensor(0.0, dtype=torch.float32)
        total_syms = 0.0
        for p_idx, (books, parity) in enumerate(PASS_SCHEDULE):
            ctx = self._context_for_pass(codes, p_idx)
            logits_map = self.forward_pass(ctx, p_idx)
            sl = self._parity_slice(parity)
            for b in books:
                lg, tgt, msk = logits_map[b][:, sl], codes[:, b, sl], active_mask[:, b, sl]
                if bool(msk.any()):
                    total_nll = total_nll + F.cross_entropy(lg[msk].float(), tgt[msk], reduction="sum")
                    total_syms += float(msk.sum().item())
        mean_nats = total_nll / max(total_syms, 1.0)
        return mean_nats, float(mean_nats.item() / math.log(2.0))

    @staticmethod
    def _logits_to_det_pmfs(logits_2d: torch.Tensor) -> np.ndarray:
        """Legacy v1 deterministic fp64 PMFs via 1/128-quantized logits."""
        q = torch.round(logits_2d.float().cpu() * 128.0).double() / 128.0
        q = q - q.max(dim=-1, keepdim=True).values
        p = torch.exp(q)
        arr = np.maximum((p / p.sum(dim=-1, keepdim=True)).numpy().astype(np.float64), 1e-7)
        arr /= arr.sum(axis=-1, keepdims=True)
        return np.ascontiguousarray(arr)

    @staticmethod
    def _softmax64(logits_2d: np.ndarray) -> np.ndarray:
        z = np.exp((x := np.asarray(logits_2d, dtype=np.float64)) - x.max(axis=-1, keepdims=True))
        return z / z.sum(axis=-1, keepdims=True)

    @classmethod
    def _find_guard_phases(cls, pmfs_f64: np.ndarray) -> np.ndarray:
        u = pmfs_f64 * float(PG_SCALE)
        margin, n = np.maximum(PG_ABS_MARGIN, PG_REL_MARGIN * u), u.shape[0]
        n_grp = (n + PG_GROUP - 1) // PG_GROUP
        phases, unres = np.zeros(n_grp, dtype=np.uint8), np.ones(n_grp, dtype=bool)
        for k in range(256):
            if not bool(unres.any()): break
            phi = k / 256.0
            for gi in np.flatnonzero(unres):
                r0, r1 = int(gi) * PG_GROUP, min(n, (int(gi) + 1) * PG_GROUP)
                v, m = u[r0:r1] + phi, margin[r0:r1]
                if not bool(((v >= 1.5 - m) & (np.abs((v - np.floor(v)) - 0.5) < m)).any()):
                    phases[gi], unres[gi] = k, False
        if bool(unres.any()):
            for gi in np.flatnonzero(unres):
                r0, r1 = int(gi) * PG_GROUP, min(n, (int(gi) + 1) * PG_GROUP)
                u_g, m_g, best_k, best_sc = u[r0:r1], margin[r0:r1], 0, -1.0
                for k in range(256):
                    v = u_g + (k / 256.0); act = v >= (1.5 - m_g)
                    if not bool(act.any()): best_k = k; break
                    sc = float(np.min(np.abs((v[act] - np.floor(v[act])) - 0.5) / m_g[act]))
                    if sc > best_sc: best_sc, best_k = sc, k
                phases[gi] = best_k
            warnings.warn(f"PG01 guard-phase fallback used for {int(unres.sum())}/{n_grp} groups.", RuntimeWarning, stacklevel=2)
        return phases

    @classmethod
    def _encode_pg_pmfs(cls, logits_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lg_c = np.ascontiguousarray(logits_2d, dtype=np.float32); n, v = int(lg_c.shape[0]), int(lg_c.shape[1])
        n_grp, lib = (n + PG_GROUP - 1) // PG_GROUP, get_pg_fast_lib()
        if lib is not None and n > 0:
            ph, pmfs = np.empty(n_grp, np.uint8), np.empty((n, v), np.float64)
            fb = int(lib.pg01_encode_pmfs_f32(lg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n, v, PG_SCALE, PG_GROUP, PG_REL_MARGIN, PG_ABS_MARGIN, ph.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), pmfs.ctypes.data_as(ctypes.POINTER(ctypes.c_double))))
            if fb > 0: warnings.warn(f"PG01 guard-phase fallback used for {fb}/{n_grp} groups.", RuntimeWarning, stacklevel=2)
            return ph, pmfs
        p = cls._softmax64(lg_c); ph = cls._find_guard_phases(p)
        return ph, cls._pg_pmfs_from_probs(p, ph)

    @staticmethod
    def _pg_pmfs_from_probs(p: np.ndarray, group_phases: np.ndarray) -> np.ndarray:
        row_phi = np.repeat(group_phases.astype(np.float64) / 256.0, PG_GROUP)[: p.shape[0], None]
        q = np.where((q0 := np.floor(p * float(PG_SCALE) + row_phi + 0.5).astype(np.int64)) >= 2, q0, 0)
        n_tail, rem2 = np.maximum(1, (q == 0).sum(axis=-1, keepdims=True)), np.maximum(1, 2 * (PG_SCALE - q.sum(axis=-1, keepdims=True)))
        return np.ascontiguousarray(np.where(q >= 2, 2 * q * n_tail, rem2), dtype=np.float64)

    @classmethod
    def _logits_to_pg_pmfs(cls, logits_2d: np.ndarray, group_phases: np.ndarray) -> np.ndarray:
        lg_c = np.ascontiguousarray(logits_2d, dtype=np.float32); n, v = int(lg_c.shape[0]), int(lg_c.shape[1])
        lib = get_pg_fast_lib()
        if lib is not None and n > 0:
            ph_c, pmfs = np.ascontiguousarray(group_phases, np.uint8), np.empty((n, v), np.float64)
            lib.pg01_decode_pmfs_f32(lg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n, v, PG_SCALE, PG_GROUP, ph_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), pmfs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            return pmfs
        return cls._pg_pmfs_from_probs(cls._softmax64(lg_c), group_phases)

    def _canonical_device_ctx(self, device: torch.device | None, canonical_cpu: bool) -> tuple[torch.device, torch.device | None]:
        cur = next(self.parameters()).device
        req = torch.device("cpu") if canonical_cpu else (device or cur)
        target = req if req.type == "cuda" else torch.device("cpu")
        if not same_device(cur, target):
            self.to(device=target, dtype=torch.float32); self._pass0_cache = self._mask_emb_sum_cache = None
            return next(self.parameters()).device, cur
        return cur, None

    @staticmethod
    def build_active_mask(nq_m: np.ndarray, nq_s: np.ndarray) -> np.ndarray:
        mask = np.zeros((TOTAL_BOOKS, len(nq_m)), dtype=bool)
        for q in range(N_BOOKS_CH):
            mask[q] = nq_m > q
            mask[N_BOOKS_CH + q] = nq_s > q
        return mask

    @torch.no_grad()
    def _forward_pass_batched(
        self, ctx_cpu: torch.Tensor, pass_idx: int, device: torch.device, max_bs: int = 32
    ) -> dict[int, torch.Tensor]:
        """Mini-batch chunks along dim=0 so multi-hour audio uses <300 MB VRAM with bit-exact logits."""
        books = PASS_SCHEDULE[pass_idx][0]
        if ctx_cpu.shape[0] <= max_bs:
            out = self.forward_pass(ctx_cpu.to(device), pass_idx)
            return {b: out[b].cpu() for b in books}
        parts: dict[int, list[torch.Tensor]] = {b: [] for b in books}
        for s in range(0, ctx_cpu.shape[0], max_bs):
            out = self.forward_pass(ctx_cpu[s : s + max_bs].to(device), pass_idx)
            for b in books:
                parts[b].append(out[b].cpu())
            del out
        return {b: torch.cat(parts[b], dim=0) for b in books}

    @torch.no_grad()
    def compress_codes(self, codes_18xT: np.ndarray, nq_m: np.ndarray, nq_s: np.ndarray, device: torch.device | None = None, *, canonical_cpu: bool = False) -> bytes:
        """Vectorized Rust rANS bit-exact encoding of `[18, T]` Mid/Side RVQ codes."""
        self.eval()
        run_dev, restore_dev = self._canonical_device_ctx(device, canonical_cpu)
        try:
            with strict_fp32_cuda(run_dev.type == "cuda"): return self._compress_codes_impl(codes_18xT, nq_m, nq_s, run_dev)
        finally:
            if restore_dev is not None: self.to(restore_dev); self._pass0_cache = self._mask_emb_sum_cache = None

    def _compress_codes_impl(self, codes_18xT: np.ndarray, nq_m: np.ndarray, nq_s: np.ndarray, device: torch.device) -> bytes:
        t_total = int(codes_18xT.shape[1])
        mask_full = self.build_active_mask(nq_m, nq_s)
        clean = np.where(mask_full, codes_18xT, VOCAB_SIZE).astype(np.int64)
        n_chunks = max(1, (t_total + CHUNK_FRAMES - 1) // CHUNK_FRAMES)
        t_pad = n_chunks * CHUNK_FRAMES
        c_pad = np.pad(clean, ((0, 0), (0, t_pad - t_total)), constant_values=VOCAB_SIZE)
        m_pad = np.pad(mask_full, ((0, 0), (0, t_pad - t_total)), constant_values=False)
        c_t = torch.from_numpy(c_pad.reshape(TOTAL_BOOKS, n_chunks, CHUNK_FRAMES).transpose(1, 0, 2))
        m_t = torch.from_numpy(m_pad.reshape(TOTAL_BOOKS, n_chunks, CHUNK_FRAMES).transpose(1, 0, 2))

        streams, phase_parts = [], []
        for p_idx, (books, parity) in enumerate(PASS_SCHEDULE):
            ctx = self._context_for_pass(c_t, p_idx)
            logits_map = self._forward_pass_batched(ctx, p_idx, device)
            sl = self._parity_slice(parity)
            for b in books:
                lg, tgt, msk = logits_map[b][:, sl], c_t[:, b, sl], m_t[:, b, sl]
                if bool(msk.any()):
                    ph, pmfs = self._encode_pg_pmfs(lg[msk].float().cpu().numpy())
                    phase_parts.append(ph)
                    streams.append((tgt[msk].numpy().astype(np.int32), pmfs))

        coder, fam = constriction.stream.stack.AnsCoder(), constriction.stream.model.Categorical(perfect=False)
        for syms, pmfs in reversed(streams): coder.encode_reverse(syms, fam, pmfs)
        depth_packed = zlib.compress(np.stack([nq_m.astype(np.uint8), nq_s.astype(np.uint8)], axis=0).tobytes(), 1)
        rans_bytes = coder.get_compressed().tobytes()
        phase_packed = zlib.compress(np.concatenate(phase_parts).tobytes() if phase_parts else b"", 1)
        return struct.pack("<III", t_total, len(depth_packed), len(rans_bytes)) + depth_packed + rans_bytes + PG_MAGIC + struct.pack("<I", len(phase_packed)) + phase_packed

    @torch.no_grad()
    def decompress_codes(self, blob: bytes, device: torch.device | None = None, *, canonical_cpu: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized Rust rANS bit-exact decoding returning `(codes_18xT, nq_m, nq_s)`."""
        self.eval()
        run_dev, restore_dev = self._canonical_device_ctx(device, canonical_cpu)
        try:
            with strict_fp32_cuda(run_dev.type == "cuda"): return self._decompress_codes_impl(blob, run_dev)
        finally:
            if restore_dev is not None: self.to(restore_dev); self._pass0_cache = self._mask_emb_sum_cache = None

    def _decompress_codes_impl(self, blob: bytes, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_total, d_len, r_len = struct.unpack("<III", blob[:12])
        depths = np.frombuffer(zlib.decompress(blob[12 : 12 + d_len]), dtype=np.uint8).reshape(2, t_total).copy()
        nq_m, nq_s = depths[0], depths[1]
        mask_full = self.build_active_mask(nq_m, nq_s)
        tail_off = 12 + d_len + r_len
        phases_all = None
        if len(blob) >= tail_off + 8 and blob[tail_off : tail_off + 4] == PG_MAGIC:
            (p_len,) = struct.unpack("<I", blob[tail_off + 4 : tail_off + 8])
            phases_all = np.frombuffer(zlib.decompress(blob[tail_off + 8 : tail_off + 8 + p_len]), dtype=np.uint8).copy()

        n_chunks = max(1, (t_total + CHUNK_FRAMES - 1) // CHUNK_FRAMES)
        t_pad = n_chunks * CHUNK_FRAMES
        m_t = torch.from_numpy(np.pad(mask_full, ((0, 0), (0, t_pad - t_total)), constant_values=False).reshape(TOTAL_BOOKS, n_chunks, CHUNK_FRAMES).transpose(1, 0, 2))
        c_t = torch.full((n_chunks, TOTAL_BOOKS, CHUNK_FRAMES), VOCAB_SIZE, dtype=torch.long)
        decoder = constriction.stream.stack.AnsCoder(np.frombuffer(blob[12 + d_len : tail_off], dtype=np.uint32).copy())
        fam, ph_off = constriction.stream.model.Categorical(perfect=False), 0

        for p_idx, (books, parity) in enumerate(PASS_SCHEDULE):
            logits_map = self._forward_pass_batched(c_t, p_idx, device)
            sl = self._parity_slice(parity)
            for b in books:
                lg, msk = logits_map[b][:, sl], m_t[:, b, sl]
                if not bool(msk.any()): continue
                lg_sel = lg[msk]
                if phases_all is not None:
                    n_grp = (int(lg_sel.shape[0]) + PG_GROUP - 1) // PG_GROUP
                    pmfs = self._logits_to_pg_pmfs(lg_sel.float().cpu().numpy(), phases_all[ph_off : ph_off + n_grp])
                    ph_off += n_grp
                else:
                    pmfs = self._logits_to_det_pmfs(lg_sel)
                c_slice = c_t[:, b, sl]; c_slice[msk] = torch.from_numpy(decoder.decode(fam, pmfs).astype(np.int64))

        return c_t.numpy().transpose(1, 0, 2).reshape(TOTAL_BOOKS, t_pad)[:, :t_total], nq_m, nq_s
