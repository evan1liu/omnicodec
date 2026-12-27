"""Universal Cross-Platform Zero-Drift Rust rANS coders for OmniVideo-V4/V5 (`v2`/`v3`/`v4`/`v5` `PGV5`)."""

from __future__ import annotations

import ctypes, math, struct
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import constriction, numpy as np, zstandard as zstd

from omnicodec.neural._pg_fast import get_pg_fast_lib

DCVC_MAX_Y_SYM, HT_CH_Y = 127, 256
DCVC_ZD_GRID = np.exp(np.linspace(math.log(0.05), math.log(16.0), 256)).astype(np.float64)
DCVC_ZD_SP_LUT = np.maximum(0.15, np.expm1(np.arange(16, dtype=np.float64) / 5.0) / 3.0)
DCVC_BLK_STDS = np.array([0.0, 0.22, 0.45, 0.85, 1.50, 2.75, 5.20, 10.5], dtype=np.float64)

MAGIC_OVY5, PGV5_HDR_FMT, PGV5_FLAG_ALL_ZERO = b"OVY5", ">4sBBHHIIII", 0x10
PGV5_HDR_SIZE = struct.calcsize(PGV5_HDR_FMT)  # 26 bytes
PGV5_NUM_BINS, PGV5_SCALE_MIN, PGV5_SCALE_MAX = 64, 0.11, 16.0  # Track 5 verified DCVC-UF bounds
PGV5_GROUP_SIZE, PGV5_MARGIN, PGV5_PHASE_STEP = 512, 0.002, 7.0 / 2048.0  # 17x FP32 margin; |phi|<=0.4375 (0 jump at u=0)
PGV5_N_SYM, PGV5_RANS_TOTAL = 2 * DCVC_MAX_Y_SYM + 1, 1 << 24
PGV5_FREE_W = PGV5_RANS_TOTAL - PGV5_N_SYM  # 16,776,961 -> exact scale=1.0 in constriction Categorical
_PGV5_LOG_MIN, _PGV5_LOG_SPAN = math.log(PGV5_SCALE_MIN), math.log(PGV5_SCALE_MAX) - math.log(PGV5_SCALE_MIN)


@lru_cache(maxsize=1)
def pgv5_phase_lut() -> np.ndarray:
    signed = np.array([0 if k == 0 else ((k + 1) // 2 if (k & 1) else -(k // 2)) for k in range(256)], dtype=np.int32)
    lut = signed.astype(np.float64) * PGV5_PHASE_STEP; lut.setflags(write=False); return lut


@lru_cache(maxsize=8)
def pgv5_scale_table(num_bins: int = PGV5_NUM_BINS) -> np.ndarray:
    d = float(max(1, num_bins - 1))
    t = np.array([math.exp(_PGV5_LOG_MIN + (b * _PGV5_LOG_SPAN) / d) for b in range(num_bins)], dtype=np.float64)
    t.setflags(write=False); return t


@lru_cache(maxsize=8)
def pgv5_gaussian_int_weights(num_bins: int = PGV5_NUM_BINS) -> np.ndarray:
    """Exact 24-bit integer discrete Gaussian weights (num_bins, 255) summing to PGV5_FREE_W (0-diff Python/NumPy/JS)."""
    tbl, w = pgv5_scale_table(num_bins), np.zeros((num_bins, PGV5_N_SYM), dtype=np.float64)
    jx = (np.arange(32, dtype=np.float64) + 0.5) / 32.0 - 0.5
    s_abs = np.abs(np.arange(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM + 1, dtype=np.float64))[:, None]
    x2 = (s_abs + jx[None, :]) ** 2
    for b in range(num_bins):
        t = x2 * (0.5 / (float(tbl[b]) ** 2))
        raw = np.where(t < 700.0, np.exp(-np.minimum(t, 700.0)), 0.0).sum(axis=1)
        wi = np.floor((raw / float(raw.sum())) * PGV5_FREE_W + 0.5)
        wi[DCVC_MAX_Y_SYM] += float(PGV5_FREE_W) - float(wi.sum())
        w[b] = wi
    w.setflags(write=False); return w


@lru_cache(maxsize=8)
def pgv5_categorical_models(num_bins: int = PGV5_NUM_BINS) -> tuple[Any, ...]:
    w = pgv5_gaussian_int_weights(num_bins)
    return tuple(constriction.stream.model.Categorical(w[b], perfect=False) for b in range(num_bins))


def pgv5_scales_to_u(scales: np.ndarray, num_bins: int = PGV5_NUM_BINS) -> np.ndarray:
    s = np.clip(np.asarray(scales, dtype=np.float64), PGV5_SCALE_MIN, PGV5_SCALE_MAX)
    return ((np.log(s) - _PGV5_LOG_MIN) / _PGV5_LOG_SPAN) * float(num_bins - 1)


def pgv5_quantize_encode(
    scales: np.ndarray, *, num_bins: int = PGV5_NUM_BINS, group_size: int = PGV5_GROUP_SIZE, margin: float = PGV5_MARGIN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s_raw = np.asarray(scales).ravel(); n = int(s_raw.size)
    if n == 0: return np.empty(0, np.uint8), np.empty(0, np.uint8), np.empty(0, np.uint32), np.empty(0, np.uint8)
    gs, ng, lib = max(1, int(group_size)), (n + max(1, int(group_size)) - 1) // max(1, int(group_size)), get_pg_fast_lib()
    if lib is not None and s_raw.dtype == np.float32:
        sc_c, lut = np.ascontiguousarray(s_raw, dtype=np.float32), pgv5_phase_lut()
        bins, ph, ov_cap = np.empty(n, np.uint8), np.empty(ng, np.uint8), max(1024, n // 32)
        ov_idx, ov_bins = np.empty(ov_cap, np.uint32), np.empty(ov_cap, np.uint8)
        ov_n = int(lib.pgv5_quantize_encode_f32(
            sc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n, int(num_bins), gs, float(margin), PGV5_SCALE_MIN, PGV5_SCALE_MAX,
            lut.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), bins.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ph.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ov_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), ov_bins.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ov_cap,
        ))
        if ov_n >= 0: return bins, ph, ov_idx[:ov_n].copy(), ov_bins[:ov_n].copy()
    u = pgv5_scales_to_u(s_raw, num_bins); pad = ng * gs - n
    u2 = (np.pad(u, (0, pad)) if pad else u).reshape(ng, gs); valid2 = np.ones((ng, gs), dtype=bool)
    if pad: valid2[-1, gs - pad :] = False
    lut, ph = pgv5_phase_lut(), np.zeros(ng, dtype=np.uint8)
    rem = (valid2 & (u2 > max(0.0, 0.5 - float(margin)))).any(axis=1)
    for k in range(256):
        if not bool(rem.any()): break
        ids = np.flatnonzero(rem); v = u2[ids] + lut[k]
        ok = ids[~(valid2[ids] & (np.abs((v - np.floor(v)) - 0.5) < margin)).any(axis=1)]
        if ok.size: ph[ok] = k; rem[ok] = False
    v_all = u + np.repeat(lut[ph], gs)[:n]
    bins = np.clip(np.floor(v_all + 0.5).astype(np.int32), 0, num_bins - 1).astype(np.uint8)
    if bool(rem.any()):
        ov_idx = np.flatnonzero(np.repeat(rem, gs)[:n] & (np.abs((v_all - np.floor(v_all)) - 0.5) < margin)).astype(np.uint32)
        return bins, ph, ov_idx, bins[ov_idx].copy()
    return bins, ph, np.empty(0, np.uint32), np.empty(0, np.uint8)


def pgv5_quantize_decode(
    scales: np.ndarray, phases_u8: np.ndarray, *, num_bins: int = PGV5_NUM_BINS, group_size: int = PGV5_GROUP_SIZE,
    elem_offset: int = 0, ov_idx: np.ndarray | None = None, ov_bins: np.ndarray | None = None,
) -> np.ndarray:
    u = pgv5_scales_to_u(scales, num_bins).ravel(); n = int(u.size)
    if n == 0: return np.empty(0, dtype=np.uint8)
    lut, gs = pgv5_phase_lut(), max(1, int(group_size))
    phi = np.repeat(lut[phases_u8[elem_offset // gs : elem_offset // gs + (n + gs - 1) // gs]], gs)[:n] if (elem_offset % gs == 0) else lut[phases_u8[np.arange(elem_offset, elem_offset + n, dtype=np.int64) // gs]]
    bins = np.clip(np.floor(u + phi + 0.5).astype(np.int32), 0, num_bins - 1).astype(np.uint8)
    if ov_idx is not None and ov_idx.size and ov_bins is not None:
        lo, hi = int(np.searchsorted(ov_idx, elem_offset, side="left")), int(np.searchsorted(ov_idx, elem_offset + n, side="left"))
        if hi > lo: bins[ov_idx[lo:hi] - elem_offset] = ov_bins[lo:hi]
    return bins


def is_video_y_v5(y_bytes: bytes | bytearray | memoryview) -> bool:
    return len(y_bytes) >= 4 and bytes(y_bytes[:4]) == MAGIC_OVY5


def encode_zd_video_y_v5(
    y_q: np.ndarray | Sequence[np.ndarray], scales_k: np.ndarray | Sequence[np.ndarray], *,
    num_bins: int = PGV5_NUM_BINS, group_size: int = PGV5_GROUP_SIZE, margin: float = PGV5_MARGIN, n_steps: int | None = None,
) -> bytes:
    """Zero-Drift v5 (`OVY5`) PGV5 Per-Element Quantized-Gaussian Rust rANS encoder."""
    if isinstance(y_q, (list, tuple)):
        if not isinstance(scales_k, (list, tuple)) or len(y_q) != len(scales_k): raise ValueError("Mismatched v5 step lists")
        y_steps = [np.asarray(a, np.int32).ravel() for a in y_q]
        s_steps = [np.asarray(a, np.float32 if np.asarray(a).dtype == np.float32 else np.float64).ravel() for a in scales_k]
    else:
        yf = np.asarray(y_q, np.int32).ravel()
        sf = np.asarray(scales_k, np.float32 if np.asarray(scales_k).dtype == np.float32 else np.float64).ravel()
        if yf.size != sf.size: raise ValueError(f"y_q size ({yf.size}) != scales_k size ({sf.size})")
        st = 1 if n_steps is None else int(n_steps)
        if st <= 1: y_steps, s_steps = [yf], [sf]
        else:
            if yf.size % st != 0: raise ValueError(f"n_elems ({yf.size}) not divisible by n_steps ({st})")
            c = yf.size // st; y_steps, s_steps = [yf[i * c : (i + 1) * c] for i in range(st)], [sf[i * c : (i + 1) * c] for i in range(st)]
    steps, slens = len(y_steps), [int(a.size) for a in y_steps]
    if not (1 <= steps <= 15) or (steps > 1 and len(set(slens)) != 1): raise ValueError(f"Invalid v5 steps={steps} lens={slens}")
    n_elems, me6 = sum(slens), min(65535, max(0, int(round(float(margin) * 1_000_000.0))))
    if n_elems == 0 or all(not np.any(a) for a in y_steps):
        return struct.pack(PGV5_HDR_FMT, MAGIC_OVY5, int(num_bins), int(steps) | PGV5_FLAG_ALL_ZERO, int(group_size), me6, n_elems, 0, 0, 0)
    bins_all, ph_u8, ov_idx, ov_bins = pgv5_quantize_encode(np.concatenate(s_steps) if steps > 1 else s_steps[0], num_bins=num_bins, group_size=group_size, margin=margin)
    cats, coder, sl, lib = pgv5_categorical_models(num_bins), constriction.stream.stack.AnsCoder(), slens[0], get_pg_fast_lib()
    sorted_buf = np.empty(sl, np.int32) if lib is not None else None
    cnts_buf = np.empty(num_bins, np.int64) if lib is not None else None
    for si in range(steps - 1, -1, -1):
        bs = np.ascontiguousarray(bins_all[si * sl : (si + 1) * sl], dtype=np.uint8)
        if lib is not None and sorted_buf is not None and cnts_buf is not None:
            ys_c = np.ascontiguousarray(y_steps[si], dtype=np.int32)
            lib.pgv5_bucket_syms_i32(bs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ys_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), sl, int(num_bins), DCVC_MAX_Y_SYM, sorted_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), cnts_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
            sorted_s, cnts = sorted_buf, cnts_buf
        else:
            ss = np.clip(y_steps[si], -DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM) + DCVC_MAX_Y_SYM
            sorted_s, cnts = np.ascontiguousarray(ss[np.argsort(bs, kind="stable")], dtype=np.int32), np.bincount(bs, minlength=num_bins)
        ends = np.cumsum(cnts); starts = ends - cnts
        for b in range(num_bins - 1, -1, -1):
            if cnts[b]: coder.encode_reverse(sorted_s[int(starts[b]) : int(ends[b])], cats[b])
    zc = zstd.ZstdCompressor(level=3); ph_z = zc.compress(ph_u8.tobytes())
    ov_z = zc.compress(np.concatenate([ov_idx[:1], ov_idx[1:] - ov_idx[:-1]]).astype("<u4").tobytes() + ov_bins.tobytes()) if ov_idx.size else b""
    return struct.pack(PGV5_HDR_FMT, MAGIC_OVY5, int(num_bins), int(steps), int(group_size), me6, n_elems, len(ph_z), int(ov_idx.size), len(ov_z)) + ph_z + ov_z + coder.get_compressed().tobytes()


class VideoV5YDecoder:
    """Stateful incremental decoder for `OVY5` (`v5`) supporting 4-step causal DCVC-UF decoding."""

    def __init__(self, y_bytes: bytes | bytearray | memoryview) -> None:
        buf = bytes(y_bytes)
        if len(buf) < PGV5_HDR_SIZE or buf[:4] != MAGIC_OVY5: raise ValueError(f"Expected OVY5 bitstream, got {buf[:4]!r}")
        _, nb, nsf, gs, me6, n_el, ph_l, ov_c, ov_l = struct.unpack_from(PGV5_HDR_FMT, buf, 0)
        self.num_bins, self.n_steps, self.all_zero = int(nb), int(nsf & 0x0F), bool(nsf & PGV5_FLAG_ALL_ZERO)
        self.group_size, self.margin, self.n_elems, self.pos = int(gs), float(me6) / 1e6, int(n_el), 0
        self.step_len = self.n_elems // max(1, self.n_steps)
        if self.all_zero or self.n_elems == 0:
            self.phases = self.ov_bins = np.empty(0, np.uint8); self.ov_idx = np.empty(0, np.uint32); self.coder, self.cat_models = None, (); return
        off, zd = PGV5_HDR_SIZE, zstd.ZstdDecompressor()
        with zd.stream_reader(buf[off : off + ph_l]) as r: self.phases = np.frombuffer(r.read(), dtype=np.uint8).copy()
        off += ph_l
        if ov_c > 0:
            with zd.stream_reader(buf[off : off + ov_l]) as r: ov_raw = r.read()
            self.ov_idx = np.cumsum(np.frombuffer(ov_raw[: ov_c * 4], dtype="<u4"), dtype=np.uint64).astype(np.uint32)
            self.ov_bins = np.frombuffer(ov_raw[ov_c * 4 : ov_c * 5], dtype=np.uint8).copy()
        else:
            self.ov_idx, self.ov_bins = np.empty(0, np.uint32), np.empty(0, np.uint8)
        self.coder = constriction.stream.stack.AnsCoder(np.frombuffer(buf[off + ov_l :], dtype=np.uint32).copy())
        self.cat_models = pgv5_categorical_models(self.num_bins)

    def decode_step(self, scales_step: np.ndarray, *, dtype: Any = np.float32) -> np.ndarray:
        s_arr = np.asarray(scales_step); shape, n = s_arr.shape, int(s_arr.size)
        if self.pos + n > self.n_elems: raise ValueError(f"OVY5 decode overflow: {self.pos}+{n} > {self.n_elems}")
        if self.all_zero or n == 0 or self.coder is None: self.pos += n; return np.zeros(shape, dtype=dtype)
        lib, off = get_pg_fast_lib(), self.pos
        self.pos += n
        if lib is not None and s_arr.dtype == np.float32:
            sc_c, lut = np.ascontiguousarray(s_arr.ravel(), dtype=np.float32), pgv5_phase_lut()
            order, cnts, s_out = np.empty(n, np.int32), np.empty(self.num_bins, np.int64), np.empty(n, np.int32)
            ov_p = self.ov_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if self.ov_idx.size else ctypes.POINTER(ctypes.c_uint32)()
            ovb_p = self.ov_bins.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if self.ov_bins.size else ctypes.POINTER(ctypes.c_uint8)()
            lib.pgv5_decode_quantize_and_order_f32(
                sc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n, self.phases.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.num_bins, self.group_size, off, PGV5_SCALE_MIN, PGV5_SCALE_MAX, lut.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ov_p, ovb_p, int(self.ov_idx.size), order.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            )
            cur = 0
            for b in range(self.num_bins):
                c = int(cnts[b])
                if c: s_out[cur : cur + c] = self.coder.decode(self.cat_models[b], c); cur += c
            if dtype == np.float32:
                out_f = np.empty(n, np.float32)
                lib.pgv5_scatter_decoded_f32(s_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), order.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), n, DCVC_MAX_Y_SYM, out_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
                return out_f.reshape(shape)
            out = np.empty(n, np.int32); out[order] = s_out - DCVC_MAX_Y_SYM
            return out.reshape(shape).astype(dtype, copy=False)
        bins = pgv5_quantize_decode(s_arr, self.phases, num_bins=self.num_bins, group_size=self.group_size, elem_offset=off, ov_idx=self.ov_idx, ov_bins=self.ov_bins)
        order, cnts, s_out, cur = np.argsort(bins, kind="stable"), np.bincount(bins, minlength=self.num_bins), np.empty(n, np.int32), 0
        for b in range(self.num_bins):
            c = int(cnts[b])
            if c: s_out[cur : cur + c] = self.coder.decode(self.cat_models[b], c); cur += c
        out = np.empty(n, np.int32); out[order] = s_out - DCVC_MAX_Y_SYM
        return out.reshape(shape).astype(dtype, copy=False)


def decode_zd_video_y_v5(y_bytes: bytes | bytearray | memoryview, scales_k: np.ndarray | Sequence[np.ndarray], *, dtype: Any = np.float32) -> np.ndarray:
    """Decode an `OVY5` (`v5`) bitstream in one shot given `scales_k`."""
    dec = VideoV5YDecoder(y_bytes)
    if isinstance(scales_k, (list, tuple)):
        parts = [dec.decode_step(s, dtype=dtype).ravel() for s in scales_k]
        return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)
    s_arr = np.asarray(scales_k)
    if dec.n_steps <= 1: return dec.decode_step(s_arr, dtype=dtype)
    flat, c = s_arr.ravel(), dec.step_len
    return np.concatenate([dec.decode_step(flat[i * c : (i + 1) * c], dtype=dtype) for i in range(dec.n_steps)]).reshape(s_arr.shape)


def zd_build_video_stds(ch_idx: np.ndarray, sp_q: np.ndarray) -> np.ndarray:
    """Hardware-independent float64 Gaussian stds from v2 integer headers."""
    sp_m = DCVC_ZD_SP_LUT[sp_q]
    sp_m = sp_m / max(1e-6, float(np.sum(sp_m, dtype=np.float64)) / float(max(1, sp_m.size)))
    return np.ascontiguousarray(np.clip(DCVC_ZD_GRID[ch_idx][:, None, None] * sp_m[None, :, :], 0.05, 16.0).ravel(), dtype=np.float64)


def encode_zd_video_y_v4(r_i8: np.ndarray) -> bytes:
    """Zero-Drift v4 4x4 Sparse-Bitmask + Sign + Empirical Categorical Mag Rust rANS (1.20-1.28x smaller than v3, 0 dB loss)."""
    nz_ch = (r_i8 != 0).any(axis=(1, 2))
    active = np.where(nz_ch)[0]
    if len(active) == 0:
        return b"\x00"
    _, yh, yw = r_i8.shape
    ph, pw = ((yh + 3) // 4) * 4, ((yw + 3) // 4) * 4
    ra = np.pad(r_i8[active], ((0, 0), (0, ph - yh), (0, pw - yw))) if (ph != yh or pw != yw) else r_i8[active]
    blks = ra.reshape(len(active), ph // 4, 4, pw // 4, 4).transpose(0, 1, 3, 2, 4)
    b_nz = (blks != 0).any(axis=(3, 4))
    act_blks = blks[b_nz]
    pos_nz = act_blks != 0
    vals = act_blks[pos_nz]
    signs_raw = np.packbits(vals < 0).tobytes()
    mags = np.clip(np.abs(vals).astype(np.int32) - 1, 0, DCVC_MAX_Y_SYM - 1)
    k_mag = int(mags.max()) + 1
    if k_mag <= 1:
        mag_tbl_b, mag_rans_b = b"", b""
    else:
        cnt = np.bincount(mags, minlength=k_mag).astype(np.float64)
        pr = np.maximum(cnt / max(1.0, float(cnt.sum())), 1e-5)
        q_probs = np.maximum(1, np.round((pr / pr.sum()) * 65535.0)).astype(np.uint16)
        cm = constriction.stream.stack.AnsCoder()
        cm.encode_reverse(mags, constriction.stream.model.Categorical(q_probs.astype(np.float64) / float(q_probs.sum(dtype=np.float64)), perfect=False))
        mag_tbl_b, mag_rans_b = q_probs.astype("<u2").tobytes(), cm.get_compressed().tobytes()

    zc = zstd.ZstdCompressor(level=6)
    base_hdr = np.packbits(nz_ch).tobytes() + np.packbits(b_nz.ravel()).tobytes()
    hdr_z0, hdr_z1 = zc.compress(base_hdr + np.packbits(pos_nz.ravel()).tobytes()), zc.compress(base_hdr)
    p1_q = int(np.clip(round(float(pos_nz.mean()) * 65535.0), 1, 65534))
    cp = constriction.stream.stack.AnsCoder()
    cp.encode_reverse(pos_nz.ravel().astype(np.int32), constriction.stream.model.Categorical(np.array([(65535 - p1_q) / 65535.0, p1_q / 65535.0]), perfect=False))
    pos_rans1 = cp.get_compressed().tobytes()
    if len(hdr_z1) + len(pos_rans1) < len(hdr_z0):
        pos_mode, hdr_z, pos_rans_b = 1, hdr_z1, pos_rans1
    else:
        pos_mode, p1_q, hdr_z, pos_rans_b = 0, 0, hdr_z0, b""
    return struct.pack(">BBBHIII", 3, pos_mode, k_mag, p1_q, len(hdr_z), len(pos_rans_b), len(signs_raw)) + mag_tbl_b + hdr_z + pos_rans_b + signs_raw + mag_rans_b


def decode_zd_video_y(y_bytes: bytes, yh: int, yw: int, qg_model: Any) -> np.ndarray:
    """Decode zero-drift v2 (tag=1), v3 (tag=2), or v4 (tag=3) y_q residuals bit-exact on every device."""
    r_full = np.zeros((HT_CH_Y, yh, yw), dtype=np.float32)
    if not y_bytes or y_bytes[0] == 0:
        return r_full
    if y_bytes[0] == 3:
        _, pos_mode, k_mag, p1_q, hdr_len, pos_len, sign_len = struct.unpack(">BBBHIII", y_bytes[:17])
        off, tbl_len = 17, (0 if k_mag <= 1 else k_mag * 2)
        mag_tbl_b = y_bytes[off : off + tbl_len]; off += tbl_len
        hdr_raw = zstd.ZstdDecompressor().decompress(y_bytes[off : off + hdr_len]); off += hdr_len
        pos_rans_b = y_bytes[off : off + pos_len]; off += pos_len
        signs_raw = y_bytes[off : off + sign_len]; mag_rans_b = y_bytes[off + sign_len :]
        active = np.where(np.unpackbits(np.frombuffer(hdr_raw[:32], dtype=np.uint8))[:HT_CH_Y])[0]
        ca = len(active)
        if ca == 0:
            return r_full
        ph, pw = ((yh + 3) // 4) * 4, ((yw + 3) // 4) * 4
        bh, bw = ph // 4, pw // 4
        n_blk, b_nz_len = ca * bh * bw, (ca * bh * bw + 7) // 8
        b_nz = np.unpackbits(np.frombuffer(hdr_raw[32 : 32 + b_nz_len], dtype=np.uint8))[:n_blk].astype(bool).reshape(ca, bh, bw)
        n_act = int(b_nz.sum())
        if n_act == 0:
            return r_full
        n_pos = n_act * 16
        if pos_mode == 1:
            pmf2 = np.array([(65535 - p1_q) / 65535.0, p1_q / 65535.0], dtype=np.float64)
            pos_nz = constriction.stream.stack.AnsCoder(np.frombuffer(pos_rans_b, dtype=np.uint32).copy()).decode(constriction.stream.model.Categorical(pmf2, perfect=False), n_pos).astype(bool).reshape(n_act, 4, 4)
        else:
            p_off = 32 + b_nz_len
            pos_nz = np.unpackbits(np.frombuffer(hdr_raw[p_off : p_off + (n_pos + 7) // 8], dtype=np.uint8))[:n_pos].astype(bool).reshape(n_act, 4, 4)
        n_nz = int(pos_nz.sum())
        if n_nz == 0:
            return r_full
        signs = np.unpackbits(np.frombuffer(signs_raw, dtype=np.uint8))[:n_nz].astype(bool)
        if k_mag <= 1:
            mags = np.zeros(n_nz, dtype=np.int32)
        else:
            qp = np.frombuffer(mag_tbl_b, dtype="<u2").astype(np.float64)
            mags = constriction.stream.stack.AnsCoder(np.frombuffer(mag_rans_b, dtype=np.uint32).copy()).decode(constriction.stream.model.Categorical(qp / float(qp.sum(dtype=np.float64)), perfect=False), n_nz).astype(np.int32)
        act_blks = np.zeros((n_act, 4, 4), dtype=np.float32)
        act_blks[pos_nz] = np.where(signs, -(mags + 1), mags + 1).astype(np.float32)
        blks = np.zeros((ca, bh, bw, 4, 4), dtype=np.float32)
        blks[b_nz] = act_blks
        r_full[active] = blks.transpose(0, 1, 3, 2, 4).reshape(ca, ph, pw)[:, :yh, :yw]
        return r_full

    (hdr_len,) = struct.unpack(">I", y_bytes[1:5])
    hdr_raw, rans_b = zstd.ZstdDecompressor().decompress(y_bytes[5 : 5 + hdr_len]), y_bytes[5 + hdr_len :]
    active = np.where(np.unpackbits(np.frombuffer(hdr_raw[:32], dtype=np.uint8))[:HT_CH_Y])[0]
    ca = len(active)
    if ca == 0:
        return r_full
    if y_bytes[0] == 2:
        ph, pw = ((yh + 3) // 4) * 4, ((yw + 3) // 4) * 4
        bh, bw = ph // 4, pw // 4
        b_cls = np.frombuffer(hdr_raw[32:], dtype=np.uint8).reshape(ca, bh, bw)
        b_nz = b_cls > 0
        stds = np.repeat(DCVC_BLK_STDS[b_cls[b_nz]], 16)
        syms = constriction.stream.stack.AnsCoder(np.frombuffer(rans_b, dtype=np.uint32).copy()).decode(qg_model, np.zeros_like(stds), stds).reshape(-1, 4, 4).astype(np.float32)
        blks = np.zeros((ca, bh, bw, 4, 4), dtype=np.float32); blks[b_nz] = syms
        r_full[active] = blks.transpose(0, 1, 3, 2, 4).reshape(ca, ph, pw)[:, :yh, :yw]
        return r_full
    stds = zd_build_video_stds(np.frombuffer(hdr_raw[32 : 32 + ca], dtype=np.uint8), np.frombuffer(hdr_raw[32 + ca : 32 + ca + yh * yw], dtype=np.uint8).reshape(yh, yw))
    r_full[active] = constriction.stream.stack.AnsCoder(np.frombuffer(rans_b, dtype=np.uint32).copy()).decode(qg_model, np.zeros_like(stds), stds).reshape(ca, yh, yw).astype(np.float32)
    return r_full
