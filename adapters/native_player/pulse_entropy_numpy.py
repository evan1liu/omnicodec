"""Zero-PyTorch bit-exact OmniImage-V5.4 (PULSE-L `OI5P`) entropy & rANS decoder."""

from __future__ import annotations

import struct
import zlib
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zstandard as zstd

MAGIC_OI5P, MAGIC_OMPE, MAGIC_MPRI = b"OI5P", b"OMPE", b"MPRI"
ROI_GAINS = np.array([0.74, 0.94, 1.16, 1.48], dtype=np.float32)


@dataclass
class PulseEntropyTables:
    qp_num: int; M: int; z_ch: int; up_factor: int; input_clip: int
    bank_count: int; skip_cutoff: int; im_shift: int; y_cdf_rows: int
    input_divisor: np.ndarray; weight_q: np.ndarray; multiplier: np.ndarray
    affine_bias: np.ndarray; im_probs: np.ndarray
    meta_prior_cdfs: list[list[list[int]]]; y_cdfs: list[list[int]]; z_cdfs: list[list[list[int]]]


def _unpack_cdf_block(buf: memoryview, off: int, rows: int) -> tuple[list[list[int]], int]:
    lens = np.frombuffer(buf[off : off + rows], dtype=np.uint8)
    off += rows
    cdfs: list[list[int]] = []
    for ln in lens:
        inner_n = int(ln) - 2
        inner = np.frombuffer(buf[off : off + inner_n * 2], dtype="<u2")
        off += inner_n * 2
        cdfs.append([0, *inner.tolist(), 65536])
    return cdfs, off


def load_ompe_sidecar(path: str | Path) -> PulseEntropyTables:
    with zstd.ZstdDecompressor().stream_reader(Path(path).read_bytes()) as r:
        raw = r.read()
    mv = memoryview(raw)
    magic, ver, qp_num, m_ch, z_ch, up_f, clip, banks, skip, shift, y_rows = struct.unpack_from("<4sHHHHHHHHHH", mv, 0)
    if magic != MAGIC_OMPE or ver != 1:
        raise ValueError(f"Unsupported OMPE sidecar: magic={magic!r}, version={ver}")
    off, out_ch = 24, m_ch * up_f * up_f
    input_divisor = np.frombuffer(mv[off : off + z_ch * 4], dtype="<i4").copy(); off += z_ch * 4
    weight_q = np.frombuffer(mv[off : off + out_ch * z_ch], dtype=np.int8).reshape(out_ch, z_ch).copy(); off += out_ch * z_ch
    multiplier = np.frombuffer(mv[off : off + out_ch * 4], dtype="<i4").copy(); off += out_ch * 4
    affine_bias = np.frombuffer(mv[off : off + qp_num * out_ch * 4], dtype="<i4").reshape(qp_num, out_ch).copy(); off += qp_num * out_ch * 4
    (im_len,) = struct.unpack_from("<I", mv, off); off += 4
    im_probs = np.frombuffer(mv[off : off + qp_num * im_len * 2], dtype="<u2").reshape(qp_num, im_len).copy(); off += qp_num * im_len * 2
    meta_cdfs: list[list[list[int]]] = []
    for _ in range(qp_num):
        blk, off = _unpack_cdf_block(mv, off, banks * z_ch); meta_cdfs.append(blk)
    y_cdfs, off = _unpack_cdf_block(mv, off, y_rows)
    (z_rows,) = struct.unpack_from("<H", mv, off); off += 2
    z_cdfs: list[list[list[int]]] = []
    for _ in range(qp_num):
        blk, off = _unpack_cdf_block(mv, off, z_rows); z_cdfs.append(blk)
    return PulseEntropyTables(
        qp_num, m_ch, z_ch, up_f, clip, banks, skip, shift, y_rows,
        input_divisor, weight_q, multiplier, affine_bias, im_probs, meta_cdfs, y_cdfs, z_cdfs,
    )


def parse_oi5p_bitstream(blob: bytes) -> dict[str, object]:
    magic, flags, qp, orig_h, orig_w, cz, zh, zw, cy, yh, yw, r_len, s_len = struct.unpack("<4sBBHHHHHHHHII", blob[:30])
    if magic != MAGIC_OI5P:
        raise ValueError(f"Expected OI5P bitstream, got {magic!r}")
    return {
        "flags": flags, "qp": qp, "orig_h": orig_h, "orig_w": orig_w, "cz": cz, "zh": zh, "zw": zw,
        "cy": cy, "yh": yh, "yw": yw, "roi_blob": blob[30 : 30 + r_len], "stream": blob[30 + r_len : 30 + r_len + s_len],
    }


def decode_meta_prior_prefix(stream: bytes, zh: int, zw: int, qp: int, tables: PulseEntropyTables) -> tuple[np.ndarray | None, bytes]:
    if len(stream) < 8 or stream[:4] != MAGIC_MPRI:
        return None, stream
    _, ver, bits, _ = struct.unpack("<4sBBH", stream[:8])
    n_pos = zh * zw
    if ver == 1:
        n_bytes = (n_pos * bits + 7) // 8
        raw = stream[8 : 8 + n_bytes]
        out = np.empty(n_pos, dtype=np.int32)
        bp = 0
        for i in range(n_pos):
            val = 0
            for _ in range(bits):
                bi = bp >> 3
                val = (val << 1) | (((raw[bi] >> (7 - (bp & 7))) & 1) if bi < len(raw) else 0); bp += 1
            out[i] = val
        return out, stream[8 + n_bytes :]
    if ver != 2:
        raise ValueError(f"Unsupported MPRI version {ver}")
    (pay_len,) = struct.unpack("<I", stream[8:12])
    payload, rans_bytes = stream[12 : 12 + pay_len], stream[12 + pay_len :]
    probs, shift, total_bits, bit_pos = tables.im_probs[qp].astype(np.int32).tolist(), tables.im_shift, len(payload) * 8, 0

    def _rbit() -> int:
        nonlocal bit_pos
        if bit_pos >= total_bits: bit_pos += 1; return 0
        v = (payload[bit_pos >> 3] >> (7 - (bit_pos & 7))) & 1; bit_pos += 1; return v

    low, high, code = 0, 0xFFFFFFFF, 0
    for _ in range(32): code = ((code << 1) | _rbit()) & 0xFFFFFFFF

    def _dec(ctx: int) -> int:
        nonlocal low, high, code
        p = probs[ctx]
        split = low + (((high - low + 1) * p) >> 11)
        bit = 1 if code >= split else 0
        if bit == 0: high = split - 1; p += (2048 - p) >> shift
        else: low = split; p -= p >> shift
        probs[ctx] = 1 if p < 1 else (2047 if p > 2047 else p)
        while True:
            if high < 0x80000000: pass
            elif low >= 0x80000000: low -= 0x80000000; high -= 0x80000000; code -= 0x80000000
            elif low >= 0x40000000 and high < 0xC0000000: low -= 0x40000000; high -= 0x40000000; code -= 0x40000000
            else: break
            low = (low << 1) & 0xFFFFFFFF; high = ((high << 1) | 1) & 0xFFFFFFFF; code = ((code << 1) | _rbit()) & 0xFFFFFFFF
        return bit

    out = [0] * n_pos
    for h in range(zh):
        row_off = h * zw
        for w in range(zw):
            has_l, has_u = w > 0, h > 0
            left = out[row_off + w - 1] if has_l else 0
            up = out[row_off - zw + w] if has_u else 0
            if has_l and _dec(1 if (has_u and up == left) else 0): val = left
            elif has_u and ((not has_l) or left != up) and _dec(3 if (has_l and left != up) else 2): val = up
            else:
                val, prefix = 0, 0
                for lv in range(bits):
                    bp = bits - 1 - lv
                    node = (1 << lv) - 1 + prefix
                    ctx = (1 if (has_l and ((left >> bp) & 1)) else 0) | (2 if (has_u and ((up >> bp) & 1)) else 0)
                    b = _dec(4 + node * 4 + ctx); val |= b << bp; prefix = (prefix << 1) | b
            out[row_off + w] = val
    return np.asarray(out, dtype=np.int32), rans_bytes


class PulseRansDecoder:
    """Bit-exact Python port of PULSE C++ 32-bit byte-oriented rANS (`rans.cpp`)."""

    def __init__(self, stream: bytes) -> None:
        self._buf, self._state, self._ptr = stream, int.from_bytes(stream[:4], "little"), 4

    def decode_one(self, cdf: list[int]) -> int:
        st, buf, ptr = self._state, self._buf, self._ptr
        cf = st & 0xFFFF
        s = bisect_right(cdf, cf) - 1
        lo = cdf[s]
        st = (cdf[s + 1] - lo) * (st >> 16) + cf - lo
        while st < 0x800000: st = (st << 8) | buf[ptr]; ptr += 1
        max_val = len(cdf) - 2
        if s == max_val:
            def _gb() -> int:
                nonlocal st, ptr
                v = st & 3; st >>= 2
                if st < 0x800000: st = (st << 8) | buf[ptr]; ptr += 1
                return v
            val = _gb(); nb = val
            while val == 3: val = _gb(); nb += val
            raw = 0
            for j in range(nb): raw |= _gb() << (j * 2)
            s = raw + max_val
        self._state, self._ptr = st, ptr
        return ((s + 1) >> 1) if (s & 1) else -((s + 1) >> 1)


def compute_scale_indexes_parts(z_hat_nchw: np.ndarray, qp: int, tables: PulseEntropyTables) -> tuple[np.ndarray, np.ndarray]:
    """Exact integer `IntegerLinearCDFIndexDecoder` + dual checkerboard split -> (part0, part1) NHWC uint8."""
    _, cz, zh, zw = z_hat_nchw.shape
    z_nhwc = np.ascontiguousarray(z_hat_nchw[0].transpose(1, 2, 0)).reshape(zh * zw, cz).astype(np.int64)
    div = tables.input_divisor.astype(np.int64)[None, :]
    mag = np.abs(z_nhwc)
    q = mag // div
    rem2 = (mag - q * div) * 2
    q += (rem2 > div) | ((rem2 == div) & ((q & 1) == 1))
    z_q = np.clip(np.where(z_nhwc < 0, -q, q), -tables.input_clip, tables.input_clip).astype(np.int32)
    acc = z_q @ tables.weight_q.astype(np.int32).T
    num = acc.astype(np.int64) * tables.multiplier.astype(np.int64)[None, :] + tables.affine_bias[qp].astype(np.int64)[None, :]
    bkt = np.clip((num + 512) >> 18, 0, 63).astype(np.uint8)
    up, yh, yw, m_ch = tables.up_factor, zh * tables.up_factor, zw * tables.up_factor, tables.M
    full = bkt.reshape(zh, zw, m_ch, up, up).transpose(0, 3, 1, 4, 2).reshape(yh, yw, m_ch)
    half = m_ch // 2
    even = (((np.arange(yh)[:, None] + np.arange(yw)[None, :]) & 1) == 0)[:, :, None]
    return np.ascontiguousarray(np.where(even, full[:, :, :half], full[:, :, half:])), np.ascontiguousarray(np.where(even, full[:, :, half:], full[:, :, :half]))


def decode_z_and_scales(stream: bytes, qp: int, cz: int, zh: int, zw: int, tables: PulseEntropyTables) -> tuple[np.ndarray, np.ndarray, np.ndarray, PulseRansDecoder]:
    meta_idx, rans_bytes = decode_meta_prior_prefix(stream, zh, zw, qp, tables)
    dec, n_pos = PulseRansDecoder(rans_bytes), zh * zw
    z_nhwc = np.empty((n_pos, cz), dtype=np.int16)
    cdfs = tables.meta_prior_cdfs[qp] if meta_idx is not None else tables.z_cdfs[qp]
    for pos in range(n_pos):
        base, row = (int(meta_idx[pos]) * cz if meta_idx is not None else 0), z_nhwc[pos]
        for ch in range(cz): row[ch] = dec.decode_one(cdfs[base + ch])
    z_nchw = np.ascontiguousarray(z_nhwc.reshape(zh, zw, cz).transpose(2, 0, 1)[None, :, :, :]).astype(np.float32)
    part0, part1 = compute_scale_indexes_parts(z_nchw, qp, tables)
    return z_nchw, part0, part1, dec


def decode_y_part_symbols(dec: PulseRansDecoder, part_scales: np.ndarray, part_idx: int, tables: PulseEntropyTables) -> tuple[np.ndarray, np.ndarray]:
    yh, yw, half = part_scales.shape
    m_ch, skip, cdfs = half * 2, tables.skip_cutoff, tables.y_cdfs
    y_out, mask = np.zeros((1, m_ch, yh, yw), dtype=np.float32), np.zeros((1, m_ch, yh, yw), dtype=np.float32)
    cdf_off = 64 if (part_idx == 1 and tables.y_cdf_rows >= 128) else 0
    even_grid = ((np.arange(yh)[:, None] + np.arange(yw)[None, :]) & 1) == 0
    mask[0, :half], mask[0, half:] = (even_grid, ~even_grid) if part_idx == 0 else (~even_grid, even_grid)
    flat = part_scales.ravel()
    for flat_i in np.flatnonzero(flat > skip).tolist():
        sym = dec.decode_one(cdfs[int(flat[flat_i]) + cdf_off])
        c_rel, rem = flat_i % half, flat_i // half
        y, x = rem // yw, rem % yw
        is_even = ((y + x) & 1) == 0
        c_abs = c_rel if ((part_idx == 0 and is_even) or (part_idx == 1 and not is_even)) else (c_rel + half)
        y_out[0, c_abs, y, x] = float(sym)
    return y_out, mask


def unpack_roi_gain(roi_blob: bytes, yh: int, yw: int) -> np.ndarray:
    raw, n = np.frombuffer(zlib.decompress(roi_blob), dtype=np.uint8), yh * yw
    q = np.empty(n, dtype=np.uint8)
    for k in range(4):
        sl = raw[: (n - k + 3) // 4]
        q[k : k + len(sl) * 4 : 4] = (sl >> (2 * k)) & 3
    return ROI_GAINS[q].reshape(1, 1, yh, yw)
