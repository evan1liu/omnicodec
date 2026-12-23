"""Zero-PyTorch pure-NumPy helpers for OmniAudio-V7 (`OAV7`) & OmniVideo-V5.3 (`DCVC-UF`)."""

from __future__ import annotations

import math
import struct
import zlib
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import constriction
import numpy as np
import scipy.signal as sig
import zstandard as zstd

MAGIC_OAV7, MAGIC_OMVT, MAGIC_OVY5 = b"OAV7", b"OMVT", b"OVY5"
PGV5_HDR_FMT, PGV5_FLAG_ALL_ZERO = ">4sBBHHIIII", 0x10
PGV5_HDR_SIZE = struct.calcsize(PGV5_HDR_FMT)
PGV5_NUM_BINS, PGV5_SCALE_MIN, PGV5_SCALE_MAX, PGV5_PHASE_STEP = 64, 0.11, 16.0, 7.0 / 2048.0
PGV5_N_SYM, PGV5_FREE_W = 255, (1 << 24) - 255
_PGV5_LOG_MIN, _PGV5_LOG_SPAN = math.log(PGV5_SCALE_MIN), math.log(PGV5_SCALE_MAX) - math.log(PGV5_SCALE_MIN)
DAC_SR, OUT_SR, DAC_HOP, EDGE_PAD_44K = 44_100, 48_000, 512, 2048
N_BOOKS_CH, TOTAL_BOOKS, VOCAB_SIZE, CHUNK_FRAMES = 9, 18, 1024, 256
N_FFT, HOP_FLOW, N_BINS = 2048, 512, 1025
HT_CH_Y, HT_CH_Z, DCVC_MAX_Y_SYM = 256, 128, 127
PASS_SCHEDULE = (((0,), "even"), ((0,), "odd"), ((1, 2), "all"), ((3, 4, 5), "all"), ((6, 7, 8), "all"), ((9, 10), "all"), ((11, 12, 13), "all"), ((14, 15, 16, 17), "all"))
_HANN_FLOW = np.hanning(N_FFT + 1)[:-1].astype(np.float32)  # exact match to torch.hann_window(2048, periodic=True)


def _logits_to_det_pmfs_np(logits_2d: np.ndarray) -> np.ndarray:
    q = np.round(logits_2d.astype(np.float32) * 128.0).astype(np.float64) / 128.0
    q -= q.max(axis=-1, keepdims=True)
    p = np.exp(q)
    p = np.maximum(p / p.sum(axis=-1, keepdims=True), 1e-7)
    p /= p.sum(axis=-1, keepdims=True)
    return np.ascontiguousarray(p, dtype=np.float64)


def _logits_to_pg_pmfs_np(logits_2d: np.ndarray, group_phases: np.ndarray) -> np.ndarray:
    x = logits_2d.astype(np.float64)
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    p = z / z.sum(axis=-1, keepdims=True)
    row_phi = np.repeat(group_phases.astype(np.float64) / 256.0, 4)[: p.shape[0], None]
    q = np.floor(p * 256.0 + row_phi + 0.5).astype(np.int64)
    q = np.where(q >= 2, q, 0)
    n_tail = np.maximum(1, (q == 0).sum(axis=-1, keepdims=True))
    rem2 = np.maximum(1, 2 * (256 - q.sum(axis=-1, keepdims=True)))
    return np.ascontiguousarray(np.where(q >= 2, 2 * q * n_tail, rem2).astype(np.float64), dtype=np.float64)


def _stft_torch_exact(x_1d: np.ndarray) -> np.ndarray:
    """Exact match to `torch.stft(x, 2048, 512, window=hann_window(2048), center=True, return_complex=True)`."""
    pad = N_FFT // 2
    n = len(x_1d)
    if n > pad:
        xp = np.concatenate([x_1d[pad:0:-1], x_1d, x_1d[-2 : -2 - pad : -1]]).astype(np.float32)
    else:
        xp = np.pad(x_1d.astype(np.float32), (pad, pad), mode="edge")
    n_frames = 1 + (len(xp) - N_FFT) // HOP_FLOW
    idx = np.arange(N_FFT)[None, :] + (np.arange(n_frames) * HOP_FLOW)[:, None]
    frames = xp[idx] * _HANN_FLOW[None, :]
    return np.fft.rfft(frames, n=N_FFT, axis=1).T.astype(np.complex64)  # [1025, T]


def _istft_torch_exact(spec: np.ndarray, length: int) -> np.ndarray:
    """Exact match to `torch.istft(spec, 2048, 512, window=hann_window(2048), center=True, length=length)`."""
    t_len = spec.shape[1]
    frames = np.fft.irfft(spec.T, n=N_FFT, axis=1).astype(np.float64) * _HANN_FLOW[None, :].astype(np.float64)
    out_len = N_FFT + (t_len - 1) * HOP_FLOW
    y = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    w2 = (_HANN_FLOW.astype(np.float64)) ** 2
    for t in range(t_len):
        s = t * HOP_FLOW
        y[s : s + N_FFT] += frames[t]
        wsum[s : s + N_FFT] += w2
    pad = N_FFT // 2
    y = y[pad : pad + length]
    wsum = np.maximum(wsum[pad : pad + length], 1e-8)
    return (y / wsum).astype(np.float32)


def decode_audio_v7_ort(payload: bytes, prior_sess: Any | None, dac_sess: Any, flow_sess: Any | None, flow_steps: int = 2) -> tuple[np.ndarray, int]:
    magic, flags, n_48, n_44, b_len = struct.unpack("<4sBIII", payload[:17])
    if magic != MAGIC_OAV7:
        raise ValueError(f"Expected OAV7 bitstream, got {magic!r}")
    body = payload[17 : 17 + b_len]
    t_total, d_len, third = struct.unpack("<III", body[:12])
    depths = np.frombuffer(zlib.decompress(body[12 : 12 + d_len]), dtype=np.uint8).reshape(2, t_total).copy()
    nq_m, nq_s = depths[0], depths[1]
    mask_full = np.zeros((TOTAL_BOOKS, t_total), dtype=bool)
    for q in range(N_BOOKS_CH):
        mask_full[q] = nq_m > q
        mask_full[N_BOOKS_CH + q] = nq_s > q

    if flags & 1:
        if prior_sess is None:
            raise RuntimeError("OAV7 stream requires audio_v7_prior ONNX model.")
        n_chunks = max(1, (t_total + CHUNK_FRAMES - 1) // CHUNK_FRAMES)
        t_pad = n_chunks * CHUNK_FRAMES
        m_t = np.pad(mask_full, ((0, 0), (0, t_pad - t_total)), constant_values=False).reshape(TOTAL_BOOKS, n_chunks, CHUNK_FRAMES).transpose(1, 0, 2)
        c_t = np.full((n_chunks, TOTAL_BOOKS, CHUNK_FRAMES), VOCAB_SIZE, dtype=np.int64)
        tail_off = 12 + d_len + third
        phases_all: np.ndarray | None = None
        if len(body) >= tail_off + 8 and body[tail_off : tail_off + 4] == b"PG01":
            (p_len,) = struct.unpack("<I", body[tail_off + 4 : tail_off + 8])
            phases_all = np.frombuffer(zlib.decompress(body[tail_off + 8 : tail_off + 8 + p_len]), dtype=np.uint8).copy()
        dec = constriction.stream.stack.AnsCoder(np.frombuffer(body[12 + d_len : tail_off], dtype=np.uint32).copy())
        fam = constriction.stream.model.Categorical(perfect=False)
        ph_off = 0
        for p_idx, (books, parity) in enumerate(PASS_SCHEDULE):
            sl = slice(0, None, 2) if parity == "even" else (slice(1, None, 2) if parity == "odd" else slice(None))
            b_arr = np.asarray(books, dtype=np.int64)
            p_arr = np.asarray([p_idx], dtype=np.int64)
            lg_parts = [prior_sess.run(None, {"ctx_codes": c_t[s : s + 32], "pass_idx": p_arr, "book_indices": b_arr})[0] for s in range(0, n_chunks, 32)]
            lg_all = np.concatenate(lg_parts, axis=0)
            for bi, b in enumerate(books):
                msk = m_t[:, b, sl]
                if np.any(msk):
                    lg_sel = lg_all[:, bi, sl][msk]
                    if phases_all is not None:
                        n_grp = (int(lg_sel.shape[0]) + 3) // 4
                        pmfs = _logits_to_pg_pmfs_np(lg_sel, phases_all[ph_off : ph_off + n_grp])
                        ph_off += n_grp
                    else:
                        pmfs = _logits_to_det_pmfs_np(lg_sel)
                    syms = dec.decode(fam, pmfs)
                    c_sl = c_t[:, b, sl]; c_sl[msk] = syms.astype(np.int64)
        codes_18 = c_t.transpose(1, 0, 2).reshape(TOTAL_BOOKS, t_pad)[:, :t_total]
    else:
        bits = np.unpackbits(np.frombuffer(body[12 + d_len :], dtype=np.uint8))[: third * 10].reshape(third, 10)
        codes_18 = np.full((TOTAL_BOOKS, t_total), VOCAB_SIZE, dtype=np.int64)
        codes_18[mask_full] = (bits.astype(np.int64) * (1 << np.arange(10, dtype=np.int64))).sum(axis=1)

    def _dec_mono(c9: np.ndarray, nq: np.ndarray) -> np.ndarray:
        if not np.any(nq > 0):
            return np.zeros(n_44, dtype=np.float32)
        chunk_f, ctx_f = 1024, 32
        def _win(cw: np.ndarray, nw: np.ndarray) -> np.ndarray:
            if not np.any(nw > 0): return np.zeros(cw.shape[1] * DAC_HOP, dtype=np.float32)
            msk = (nw[None, :] > np.arange(N_BOOKS_CH)[:, None]).astype(np.float32)[None, :, :]
            wav = dac_sess.run(None, {"codes": np.clip(cw, 0, VOCAB_SIZE - 1).astype(np.int64)[None, :, :], "nq_mask": msk})[0][0, 0]
            if not np.all(nw > 0):
                act = (nw > 0).astype(np.float32)
                xs = (np.arange(len(wav), dtype=np.float32) + 0.5) * (len(act) / float(len(wav))) - 0.5
                wav = wav * np.interp(xs, np.arange(len(act), dtype=np.float32), act).astype(np.float32)
            return wav.astype(np.float32)
        if t_total <= chunk_f + 2 * ctx_f:
            full = _win(c9, nq)
        else:
            parts = []
            for f0 in range(0, t_total, chunk_f):
                f1 = min(t_total, f0 + chunk_f)
                c0, c1 = max(0, f0 - ctx_f), min(t_total, f1 + ctx_f)
                parts.append(_win(c9[:, c0:c1], nq[c0:c1])[(f0 - c0) * DAC_HOP : (f1 - c0) * DAC_HOP])
            full = np.concatenate(parts, axis=0)
        return full[EDGE_PAD_44K : EDGE_PAD_44K + n_44]

    r_m, r_s = _dec_mono(codes_18[:N_BOOKS_CH], nq_m), _dec_mono(codes_18[N_BOOKS_CH:], nq_s)
    lr_48 = np.stack([sig.resample_poly(r_m + r_s, 160, 147), sig.resample_poly(r_m - r_s, 160, 147)], axis=0).astype(np.float32)
    if lr_48.shape[1] < n_48:
        lr_48 = np.pad(lr_48, ((0, 0), (0, n_48 - lr_48.shape[1])), mode="edge")
    lr_48 = lr_48[:, :n_48]

    if (flags & 2) and flow_sess is not None:
        freqs = np.linspace(0.0, OUT_SR * 0.5, N_BINS, dtype=np.float32)
        taper = (0.5 * (1.0 + np.cos(math.pi * np.clip((freqs - 5500.0) / 1000.0, 0.0, 1.0))))[None, None, :, None]
        def _ref_win(w_lr: np.ndarray) -> np.ndarray:
            mid, side = 0.5 * (w_lr[0] + w_lr[1]), 0.5 * (w_lr[0] - w_lr[1])
            sm, ss = _stft_torch_exact(mid), _stft_torch_exact(side)
            cpx = np.stack([sm, ss], axis=0)
            mag = np.maximum(np.abs(cpx), 1e-7)
            sc = np.power(mag, 0.35 - 1.0)
            y_spec = np.stack([cpx[0].real * sc[0], cpx[0].imag * sc[0], cpx[1].real * sc[1], cpx[1].imag * sc[1]], axis=0)[None, :, :, :].astype(np.float32)
            em = np.mean(y_spec[:, 0:2] ** 2, axis=(1, 2), keepdims=True)
            es = np.mean(y_spec[:, 2:4] ** 2, axis=(1, 2), keepdims=True)
            gm = 1.0 / (1.0 + np.exp(-((10.0 * np.log10(em + 1e-10) + 30.0) / 3.0)))
            gs = 1.0 / (1.0 + np.exp(-((10.0 * np.log10(es + 1e-10) + 36.0) / 3.0)))
            gate = np.concatenate([gm, gm, gs, gs], axis=1).astype(np.float32)
            x, dt = y_spec.copy(), (1.0 / max(1, flow_steps)) * 0.35
            for s in range(flow_steps):
                v = flow_sess.run(None, {"x_t": x, "y_dac": y_spec, "t": np.array([s / max(1, flow_steps)], dtype=np.float32)})[0]
                x = x + (dt * v * gate * taper).astype(np.float32)
            cm = np.sqrt(x[0, 0] ** 2 + x[0, 1] ** 2 + 1e-12); scm = np.power(cm, (1.0 / 0.35) - 1.0)
            cs = np.sqrt(x[0, 2] ** 2 + x[0, 3] ** 2 + 1e-12); scs = np.power(cs, (1.0 / 0.35) - 1.0)
            rm = _istft_torch_exact((x[0, 0] * scm + 1j * x[0, 1] * scm).astype(np.complex64), w_lr.shape[1])
            rs = _istft_torch_exact((x[0, 2] * scs + 1j * x[0, 3] * scs).astype(np.complex64), w_lr.shape[1])
            return np.stack([rm + rs, rm - rs], axis=0)
        chunk, hop = OUT_SR * 12, OUT_SR * 10
        if n_48 <= chunk:
            lr_48 = _ref_win(lr_48)
        else:
            out, wsum = np.zeros_like(lr_48), np.zeros((1, n_48), dtype=np.float32)
            fade = np.hanning(OUT_SR * 4 + 1)[:-1].astype(np.float32)
            for st in range(0, n_48, hop):
                ed = min(n_48, st + chunk)
                w = np.ones((1, ed - st), dtype=np.float32)
                if st > 0 and (ed - st) >= OUT_SR * 2: w[:, : OUT_SR * 2] = fade[: OUT_SR * 2]
                if ed < n_48 and (ed - st) >= OUT_SR * 2: w[:, -OUT_SR * 2 :] = fade[OUT_SR * 2 :]
                out[:, st:ed] += _ref_win(lr_48[:, st:ed]) * w; wsum[:, st:ed] += w
            lr_48 = out / np.maximum(wsum, 1e-6)
    return np.clip(lr_48, -1.0, 1.0).astype(np.float32), OUT_SR


def load_omvt_sidecar(path: str | Path) -> tuple[np.ndarray, int]:
    with zstd.ZstdDecompressor().stream_reader(Path(path).read_bytes()) as r:
        raw = r.read()
    magic, ver, qp_num, z_ch, max_z = struct.unpack_from("<4sHHHH", raw, 0)
    if magic != MAGIC_OMVT or ver != 1:
        raise ValueError(f"Unsupported OMVT sidecar: {magic!r} v{ver}")
    pmfs = np.frombuffer(raw[12:], dtype="<f4").reshape(qp_num, z_ch, 2 * max_z + 1).copy()
    return pmfs, max_z


def rgb_to_ycbcr_unshuffle8(rgb_hwc01: np.ndarray) -> np.ndarray:
    """Pad RGB [H,W,3] replicate to mult of 64 -> BT.709 YCbCr - 0.5 -> PixelUnshuffle(8) [1,192,pH/8,pW/8]."""
    h, w, _ = rgb_hwc01.shape
    ph, pw = ((h + 63) // 64) * 64, ((w + 63) // 64) * 64
    p = np.pad(rgb_hwc01, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    r, g, b = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556 + 0.5
    cr = (r - y) / 1.5748 + 0.5
    ycc = np.stack([y - 0.5, cb - 0.5, cr - 0.5], axis=0).astype(np.float32)  # [3, ph, pw]
    return ycc.reshape(3, ph // 8, 8, pw // 8, 8).transpose(0, 2, 4, 1, 3).reshape(1, 192, ph // 8, pw // 8)


def decode_video_v4_y(y_bytes: bytes, yh: int, yw: int) -> np.ndarray:
    """Zero-PyTorch bit-exact v4 (tag=3) video residual decoder."""
    r_full = np.zeros((HT_CH_Y, yh, yw), dtype=np.float32)
    if not y_bytes or y_bytes[0] == 0:
        return r_full
    if y_bytes[0] != 3:
        from omnicodec.neural.video_rans import decode_zd_video_y
        return decode_zd_video_y(y_bytes, yh, yw, constriction.stream.model.QuantizedGaussian(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM))
    _, pos_mode, k_mag, p1_q, hdr_len, pos_len, sign_len = struct.unpack(">BBBHIII", y_bytes[:17])
    off, tbl_len = 17, (0 if k_mag <= 1 else k_mag * 2)
    mag_tbl_b = y_bytes[off : off + tbl_len]; off += tbl_len
    with zstd.ZstdDecompressor().stream_reader(y_bytes[off : off + hdr_len]) as r:
        hdr_raw = r.read()
    off += hdr_len
    pos_rans_b = y_bytes[off : off + pos_len]; off += pos_len
    signs_raw, mag_rans_b = y_bytes[off : off + sign_len], y_bytes[off + sign_len :]
    active = np.where(np.unpackbits(np.frombuffer(hdr_raw[:32], dtype=np.uint8))[:HT_CH_Y])[0]
    ca = len(active)
    if ca == 0: return r_full
    ph, pw = ((yh + 3) // 4) * 4, ((yw + 3) // 4) * 4
    bh, bw = ph // 4, pw // 4
    n_blk, b_nz_len = ca * bh * bw, (ca * bh * bw + 7) // 8
    b_nz = np.unpackbits(np.frombuffer(hdr_raw[32 : 32 + b_nz_len], dtype=np.uint8))[:n_blk].astype(bool).reshape(ca, bh, bw)
    n_act = int(b_nz.sum())
    if n_act == 0: return r_full
    n_pos = n_act * 16
    if pos_mode == 1:
        pmf2 = np.array([(65535 - p1_q) / 65535.0, p1_q / 65535.0], dtype=np.float64)
        pos_nz = constriction.stream.stack.AnsCoder(np.frombuffer(pos_rans_b, dtype=np.uint32).copy()).decode(constriction.stream.model.Categorical(pmf2, perfect=False), n_pos).astype(bool).reshape(n_act, 4, 4)
    else:
        p_off = 32 + b_nz_len
        pos_nz = np.unpackbits(np.frombuffer(hdr_raw[p_off : p_off + (n_pos + 7) // 8], dtype=np.uint8))[:n_pos].astype(bool).reshape(n_act, 4, 4)
    n_nz = int(pos_nz.sum())
    if n_nz == 0: return r_full
    signs = np.unpackbits(np.frombuffer(signs_raw, dtype=np.uint8))[:n_nz].astype(bool)
    if k_mag <= 1: mags = np.zeros(n_nz, dtype=np.int32)
    else:
        qp = np.frombuffer(mag_tbl_b, dtype="<u2").astype(np.float64)
        mags = constriction.stream.stack.AnsCoder(np.frombuffer(mag_rans_b, dtype=np.uint32).copy()).decode(constriction.stream.model.Categorical(qp / float(qp.sum()), perfect=False), n_nz).astype(np.int32)
    act_blks = np.zeros((n_act, 4, 4), dtype=np.float32); act_blks[pos_nz] = np.where(signs, -(mags + 1), mags + 1).astype(np.float32)
    blks = np.zeros((ca, bh, bw, 4, 4), dtype=np.float32); blks[b_nz] = act_blks
    r_full[active] = blks.transpose(0, 1, 3, 2, 4).reshape(ca, ph, pw)[:, :yh, :yw]
    return r_full


@lru_cache(maxsize=1)
def _pgv5_phase_lut_np() -> np.ndarray:
    signed = np.array([0 if k == 0 else ((k + 1) // 2 if (k & 1) else -(k // 2)) for k in range(256)], dtype=np.int32)
    return signed.astype(np.float64) * PGV5_PHASE_STEP


@lru_cache(maxsize=8)
def _pgv5_cat_models_np(num_bins: int = PGV5_NUM_BINS) -> tuple[Any, ...]:
    d = float(max(1, num_bins - 1))
    jx = (np.arange(32, dtype=np.float64) + 0.5) / 32.0 - 0.5
    x2 = (np.abs(np.arange(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM + 1, dtype=np.float64))[:, None] + jx[None, :]) ** 2
    out = []
    for b in range(num_bins):
        sig_b = math.exp(_PGV5_LOG_MIN + (b * _PGV5_LOG_SPAN) / d)
        t = x2 * (0.5 / (sig_b * sig_b))
        raw = np.where(t < 700.0, np.exp(-np.minimum(t, 700.0)), 0.0).sum(axis=1)
        wi = np.floor((raw / float(raw.sum())) * PGV5_FREE_W + 0.5)
        wi[DCVC_MAX_Y_SYM] += float(PGV5_FREE_W) - float(wi.sum())
        out.append(constriction.stream.model.Categorical(wi, perfect=False))
    return tuple(out)


def is_video_v5_y(y_bytes: bytes | bytearray | memoryview) -> bool:
    return len(y_bytes) >= 4 and bytes(y_bytes[:4]) == MAGIC_OVY5


def build_dcvc_masks_4x_np(yh: int, yw: int) -> tuple[np.ndarray, ...]:
    """Return 4 boolean spatial masks `(1, HT_CH_Y, yh, yw)` matching `OmniVideoDCVCUF._get_masks_4x`."""
    c4 = HT_CH_Y // 4
    yy = (np.arange(yh)[:, None] & 1)
    xx = (np.arange(yw)[None, :] & 1)
    pat_grid = ((yy << 1) | xx)[None, :, :]  # [1, yh, yw] in {0,1,2,3}
    ch_grp = np.repeat(np.arange(4, dtype=np.int32), c4)[:, None, None]  # [256, 1, 1]
    return tuple((((ch_grp ^ xor_s) == pat_grid)[None, :, :, :]) for xor_s in (0, 3, 2, 1))


class VideoV5YDecoderNumpy:
    """Zero-PyTorch stateful incremental decoder for `OVY5` (`v5`) PGV5 quantized-Gaussian rANS."""

    def __init__(self, y_bytes: bytes | bytearray | memoryview) -> None:
        buf = bytes(y_bytes)
        if len(buf) < PGV5_HDR_SIZE or buf[:4] != MAGIC_OVY5: raise ValueError(f"Expected OVY5 bitstream, got {buf[:4]!r}")
        _, nb, nsf, gs, _me6, n_el, ph_l, ov_c, ov_l = struct.unpack_from(PGV5_HDR_FMT, buf, 0)
        self.num_bins, self.n_steps, self.all_zero = int(nb), int(nsf & 0x0F), bool(nsf & PGV5_FLAG_ALL_ZERO)
        self.group_size, self.n_elems, self.pos = int(gs), int(n_el), 0
        self.step_len = self.n_elems // max(1, self.n_steps)
        if self.all_zero or self.n_elems == 0:
            self.phases = self.ov_bins = np.empty(0, np.uint8); self.ov_idx = np.empty(0, np.uint32); self.coder, self.cats = None, (); return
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
        self.cats = _pgv5_cat_models_np(self.num_bins)

    def decode_step(self, scales_step: np.ndarray, *, dtype: Any = np.float32) -> np.ndarray:
        s_arr = np.asarray(scales_step); shape, n = s_arr.shape, int(s_arr.size)
        if self.pos + n > self.n_elems: raise ValueError(f"OVY5 overflow: {self.pos}+{n} > {self.n_elems}")
        if self.all_zero or n == 0 or self.coder is None: self.pos += n; return np.zeros(shape, dtype=dtype)
        u = ((np.log(np.clip(s_arr.astype(np.float64).ravel(), PGV5_SCALE_MIN, PGV5_SCALE_MAX)) - _PGV5_LOG_MIN) / _PGV5_LOG_SPAN) * float(self.num_bins - 1)
        lut, gs = _pgv5_phase_lut_np(), self.group_size
        phi = np.repeat(lut[self.phases[self.pos // gs : self.pos // gs + (n + gs - 1) // gs]], gs)[:n] if (self.pos % gs == 0) else lut[self.phases[np.arange(self.pos, self.pos + n, dtype=np.int64) // gs]]
        bins = np.clip(np.floor(u + phi + 0.5).astype(np.int32), 0, self.num_bins - 1).astype(np.uint8)
        if self.ov_idx.size:
            lo, hi = int(np.searchsorted(self.ov_idx, self.pos, side="left")), int(np.searchsorted(self.ov_idx, self.pos + n, side="left"))
            if hi > lo: bins[self.ov_idx[lo:hi] - self.pos] = self.ov_bins[lo:hi]
        self.pos += n
        order, cnts, s_out, cur = np.argsort(bins, kind="stable"), np.bincount(bins, minlength=self.num_bins), np.empty(n, np.int32), 0
        for b in range(self.num_bins):
            c = int(cnts[b])
            if c: s_out[cur : cur + c] = self.coder.decode(self.cats[b], c); cur += c
        out = np.empty(n, np.int32); out[order] = s_out - DCVC_MAX_Y_SYM
        return out.reshape(shape).astype(dtype, copy=False)


def decode_video_v5_y(y_bytes: bytes | bytearray | memoryview, scales_k: np.ndarray | Sequence[np.ndarray], *, dtype: Any = np.float32) -> np.ndarray:
    """Zero-PyTorch bit-exact `OVY5` (`v5`) video residual decoder."""
    dec = VideoV5YDecoderNumpy(y_bytes)
    if isinstance(scales_k, (list, tuple)):
        parts = [dec.decode_step(s, dtype=dtype).ravel() for s in scales_k]
        return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)
    s_arr = np.asarray(scales_k)
    if dec.n_steps <= 1: return dec.decode_step(s_arr, dtype=dtype)
    flat, c = s_arr.ravel(), dec.step_len
    return np.concatenate([dec.decode_step(flat[i * c : (i + 1) * c], dtype=dtype) for i in range(dec.n_steps)]).reshape(s_arr.shape)
