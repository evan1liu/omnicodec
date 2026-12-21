"""Brutal Programmatic Forensic QC Gate Across ALL 3 Modalities (Images, Audio, Video).

Exposes EVERY distortion hidden by global averages:
  - IMAGES: CIELAB Delta-E 2000 (mean/P99/worst-64x64), luma/dark/bright bias, RGB cast, Sobel edge retention,
    worst-64x64 tile PSNR, smooth-sky banding.
  - AUDIO: 250ms & 1.0s micro-slice worst spectral convergence, worst-slice SI-SDR, 6-band retention (20Hz..18kHz),
    stereo Side spectral error & width drift, transient attack retention, loudness drift.
  - VIDEO: Every-frame worst P-frame vs Keyframe gap, worst-64x64 PSNR & Delta-E 2000 across ALL frames,
    per-frame luma bias & GOP pumping, per-frame edge sharpness, temporal motion residual.
"""
from __future__ import annotations

import argparse, json, math, subprocess, tempfile, time
from pathlib import Path
from typing import Any

import numpy as np, soundfile as sf, torch
import torch.nn.functional as F
from PIL import Image

from omnicodec.engine import compress_file, decompress_file, load_image_rgb_clean

AUDIO_BANDS = [("sub", 20, 120), ("bass", 120, 500), ("mid", 500, 2000), ("pres", 2000, 6000), ("harm", 6000, 12000), ("air", 12000, 19000)]


def _ciede2000_rgb(o: np.ndarray, d: np.ndarray) -> np.ndarray:
    def _lab(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.clip(rgb.astype(np.float32), 0.0, 1.0)
        ln = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        X = (ln[..., 0] * 0.4124564 + ln[..., 1] * 0.3575761 + ln[..., 2] * 0.1804375) / 0.95047
        Y = ln[..., 0] * 0.2126729 + ln[..., 1] * 0.7151522 + ln[..., 2] * 0.0721750
        Z = (ln[..., 0] * 0.0193339 + ln[..., 1] * 0.1191920 + ln[..., 2] * 0.9503041) / 1.08883
        f = lambda t: np.where(t > 216 / 24389, np.cbrt(np.maximum(t, 0.0)), (24389 / 27 * t + 16) / 116)
        fx, fy, fz = f(X), f(Y), f(Z)
        return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)
    L1, a1, b1 = _lab(o); L2, a2, b2 = _lab(d)
    Cm = 0.5 * (np.hypot(a1, b1) + np.hypot(a2, b2))
    c7 = Cm ** 7
    G = 0.5 * (1 - np.sqrt(c7 / (c7 + 6103515625.0)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dh = h2p - h1p
    dhp = np.where(C1p * C2p == 0, 0.0, np.where(np.abs(dh) <= 180, dh, np.where(dh > 180, dh - 360, dh + 360)))
    dHp = 2 * np.sqrt(np.maximum(C1p * C2p, 0.0)) * np.sin(np.radians(0.5 * dhp))
    Lmp, Cmp, hs = 0.5 * (L1 + L2), 0.5 * (C1p + C2p), h1p + h2p
    hmp = np.where(C1p * C2p == 0, hs, np.where(np.abs(dh) <= 180, 0.5 * hs, np.where(hs < 360, 0.5 * (hs + 360), 0.5 * (hs - 360))))
    T = 1 - 0.17 * np.cos(np.radians(hmp - 30)) + 0.24 * np.cos(np.radians(2 * hmp)) + 0.32 * np.cos(np.radians(3 * hmp + 6)) - 0.20 * np.cos(np.radians(4 * hmp - 63))
    cm7 = Cmp ** 7
    RC = 2 * np.sqrt(cm7 / (cm7 + 6103515625.0))
    SL, SC, SH = 1 + 0.015 * ((Lmp - 50) ** 2) / np.sqrt(20 + (Lmp - 50) ** 2), 1 + 0.045 * Cmp, 1 + 0.015 * Cmp * T
    RT = -np.sin(np.radians(60 * np.exp(-(((hmp - 275) / 25) ** 2)))) * RC
    dLp, dCp = L2 - L1, C2p - C1p
    return np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)).astype(np.float32)


def _sobel(y: np.ndarray) -> np.ndarray:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3) / 4.0
    p = F.pad(torch.from_numpy(y)[None, None], (1, 1, 1, 1), mode="replicate")
    return torch.hypot(F.conv2d(p, kx), F.conv2d(p, kx.transpose(2, 3)))[0, 0].numpy()


def score_image_forensic(orig_u8: np.ndarray, dec_u8: np.ndarray) -> dict[str, Any]:
    res_mismatch = orig_u8.shape[:2] != dec_u8.shape[:2]
    h, w = min(orig_u8.shape[0], dec_u8.shape[0]), min(orig_u8.shape[1], dec_u8.shape[1])
    o, d = orig_u8[:h, :w, :3].astype(np.float32) / 255.0, dec_u8[:h, :w, :3].astype(np.float32) / 255.0
    psnr = 10.0 * math.log10(1.0 / max(float(np.mean((d - o) ** 2)), 1e-10))
    de = _ciede2000_rgb(o, d)
    yo, yd = 0.2126 * o[..., 0] + 0.7152 * o[..., 1] + 0.0722 * o[..., 2], 0.2126 * d[..., 0] + 0.7152 * d[..., 1] + 0.0722 * d[..., 2]
    luma_b = float((yd - yo).mean() * 255.0)
    rgb_b = max(abs(float((d[..., c] - o[..., c]).mean() * 255.0)) for c in range(3))
    dm, bm = yo < 40 / 255, yo > 200 / 255
    dark_b = float((yd[dm] - yo[dm]).mean() * 255.0) if dm.sum() > 200 else 0.0
    bright_b = float((yd[bm] - yo[bm]).mean() * 255.0) if bm.sum() > 200 else 0.0
    go, gd = _sobel(yo), _sobel(yd)
    em, sm = go >= max(float(np.percentile(go, 90)), 0.03), go < 3 / 255
    edge_ret = float((gd[em].mean() + 1e-6) / (go[em].mean() + 1e-6)) if em.sum() > 64 else 1.0
    # Fine high-contrast text/thin-line sharpness (top 2% sharpest edges!) + chroma-edge retention (colored text!)
    tm = go >= max(float(np.percentile(go, 98)), 0.08)
    text_edge_ret = float((gd[tm].mean() + 1e-6) / (go[tm].mean() + 1e-6)) if tm.sum() > 32 else 1.0
    cbo, cbd = o[..., 2] - yo, d[..., 2] - yd
    cro, crd = o[..., 0] - yo, d[..., 0] - yd
    gco, gcd = np.hypot(_sobel(cbo), _sobel(cro)), np.hypot(_sobel(cbd), _sobel(crd))
    cm_e = gco >= max(float(np.percentile(gco, 95)), 0.03)
    chroma_edge_ret = float((gcd[cm_e].mean() + 1e-6) / (gco[cm_e].mean() + 1e-6)) if cm_e.sum() > 32 else 1.0
    band_p99 = float(np.percentile(np.abs(yd[sm] - yo[sm]) * 255.0, 99)) if sm.sum() > 500 else 0.0
    ps, st = min(64, h, w), max(32, min(64, h, w) // 2)
    w64_psnr = float(10.0 * math.log10(1.0 / max(float(F.avg_pool2d(torch.from_numpy(((d - o) ** 2).mean(2))[None, None], ps, st).max().item()), 1e-10)))
    w64_de = float(F.avg_pool2d(torch.from_numpy(de)[None, None], ps, st).max().item())
    w64_lb = float(F.avg_pool2d(torch.from_numpy((yd - yo) * 255.0)[None, None], ps, st).abs().max().item())
    fails = [x for x in (
        f"resMismatch={orig_u8.shape[:2]}!={dec_u8.shape[:2]}" if res_mismatch else "",
        f"dE={de.mean():.2f}" if de.mean() > 1.2 else "", f"w64dE={w64_de:.2f}" if w64_de > 2.6 else "",
        f"luma={luma_b:+.2f}" if abs(luma_b) > 1.0 else "", f"rgbCast={rgb_b:.2f}" if rgb_b > 1.2 else "",
        f"bright={bright_b:+.2f}" if abs(bright_b) > 1.5 else "", f"dark={dark_b:+.2f}" if abs(dark_b) > 1.5 else "",
        f"w64Luma={w64_lb:.2f}" if w64_lb > 2.5 else "", f"edge={edge_ret:.3f}" if not (0.88 <= edge_ret <= 1.12) else "",
        f"textEdge={text_edge_ret:.3f}" if text_edge_ret < 0.85 else "",
        f"chromaEdge={chroma_edge_ret:.3f}" if chroma_edge_ret < 0.78 else "",
        f"w64PSNR={w64_psnr:.1f}" if w64_psnr < 30.0 else "", f"band={band_p99:.2f}" if band_p99 > 3.5 else "",
    ) if x]
    return {"psnr_db": round(psnr, 2), "mean_de2000": round(float(de.mean()), 3), "p99_de2000": round(float(np.percentile(de, 99)), 3), "w64_de2000": round(w64_de, 3), "luma_bias_255": round(luma_b, 3), "rgb_cast_255": round(rgb_b, 3), "dark_bias_255": round(dark_b, 3), "bright_bias_255": round(bright_b, 3), "w64_luma_255": round(w64_lb, 3), "edge_ret": round(edge_ret, 4), "text_edge_ret": round(text_edge_ret, 4), "chroma_edge_ret": round(chroma_edge_ret, 4), "band_p99": round(band_p99, 2), "w64_psnr_db": round(w64_psnr, 2), "passed": len(fails) == 0, "fails": fails}


def score_audio_forensic(o: np.ndarray, d: np.ndarray, sr: int = 48000) -> dict[str, Any]:
    n = min(o.shape[1], d.shape[1]); o, d = o[:, :n].astype(np.float32), d[:, :n].astype(np.float32)
    w2048, w512, freqs = torch.hann_window(2048), torch.hann_window(512), np.linspace(0.0, sr / 2.0, 1025)
    m_side_lo, m_hi_bal, m_hiss = (freqs >= 80) & (freqs <= 4500), (freqs > 4500) & (freqs <= 18000), (freqs >= 5500) & (freqs <= 16000)
    s1_sdr, s1_side, s1_sw, s1_lr, s1_lufs, b_worst = [], [], [], [], [], {b[0]: 0.0 for b in AUDIO_BANDS}
    w1_sc, w1_t, w250_sc, w250_t, w_hiss, w_hiss_t = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for st in range(0, max(1, n - sr + 1), sr // 2):
        os_, ds_ = o[:, st : st + sr], d[:, st : st + sr]
        if float(np.sqrt(np.mean(os_ ** 2))) < 5e-3: continue
        ot, dt = torch.from_numpy(os_), torch.from_numpy(ds_)
        So, Sd = torch.stft(ot, 2048, 512, window=w2048, return_complex=True).abs(), torch.stft(dt, 2048, 512, window=w2048, return_complex=True).abs()
        sc = float((torch.norm(So - Sd) / (torch.norm(So) + 1e-6)).item())
        if sc > w1_sc: w1_sc, w1_t = sc, st / float(sr)
        mo, md = 0.5 * (ot[0] + ot[1]), 0.5 * (dt[0] + dt[1])
        a = float((md * mo).sum() / (mo.pow(2).sum() + 1e-8))
        s1_sdr.append(10.0 * math.log10(float((a * mo).pow(2).sum() + 1e-8) / float((md - a * mo).pow(2).sum() + 1e-8)))
        s1_lufs.append(20.0 * math.log10((float(np.sqrt(np.mean(ds_ ** 2))) + 1e-8) / (float(np.sqrt(np.mean(os_ ** 2))) + 1e-8)))
        po, pd = So.pow(2).mean(dim=(0, 2)).numpy(), Sd.pow(2).mean(dim=(0, 2)).numpy(); rp = float(po.mean())
        for bn, f0, f1 in AUDIO_BANDS:
            bm = (freqs >= f0) & (freqs < f1); eo, ed = float(po[bm].mean()), float(pd[bm].mean())
            if eo > rp * 3e-5:
                ddb = 10.0 * math.log10((ed + 1e-12) / (eo + 1e-12))
                if abs(ddb) > abs(b_worst[bn]): b_worst[bn] = round(ddb, 2)
        so, sd = 0.5 * (ot[0] - ot[1]), 0.5 * (dt[0] - dt[1])
        if float(so.pow(2).mean().sqrt()) > 2e-3:
            Sso, Ssd = torch.stft(so.unsqueeze(0), 2048, 512, window=w2048, return_complex=True).abs(), torch.stft(sd.unsqueeze(0), 2048, 512, window=w2048, return_complex=True).abs()
            Sso_lo, Ssd_lo = Sso[:, m_side_lo, :], Ssd[:, m_side_lo, :]
            if float(torch.norm(Sso_lo)) > 1e-3:
                s1_side.append(float((torch.norm(Sso_lo - Ssd_lo) / (torch.norm(Sso_lo) + 1e-6)).item()))
            s1_sw.append(20.0 * math.log10((float(sd.pow(2).mean().sqrt()) + 1e-8) / (float(so.pow(2).mean().sqrt()) + 1e-8)))
        # Binaural L/R pan balance error on >4.5 kHz (Intensity Stereo band)
        p_ol, p_or = float(So[0, m_hi_bal].pow(2).mean()), float(So[1, m_hi_bal].pow(2).mean())
        p_dl, p_dr = float(Sd[0, m_hi_bal].pow(2).mean()), float(Sd[1, m_hi_bal].pow(2).mean())
        if max(p_ol, p_or) > rp * 1e-4:
            s1_lr.append(abs(10.0 * math.log10((p_dl + 1e-12) / (p_dr + 1e-12)) - 10.0 * math.log10((p_ol + 1e-12) / (p_or + 1e-12))))
    # Quiet-gap / pre-echo 100ms high-frequency hiss guard (5.5-16 kHz) — catches static hiss injection!
    h100 = sr // 10
    f512 = np.linspace(0.0, sr / 2.0, 257)
    m_hiss512 = (f512 >= 5500) & (f512 <= 16000)
    clip_p = float(np.mean(o ** 2)) + 1e-10
    for st in range(0, max(1, n - h100 + 1), h100):
        os_, ds_ = o[:, st : st + h100], d[:, st : st + h100]
        So5 = torch.stft(torch.from_numpy(os_), 512, 128, window=w512, return_complex=True).abs()
        Sd5 = torch.stft(torch.from_numpy(ds_), 512, 128, window=w512, return_complex=True).abs()
        eo_h, ed_h = float(So5[:, m_hiss512].pow(2).mean()), float(Sd5[:, m_hiss512].pow(2).mean())
        if ed_h > max(clip_p * 1.5e-4, 2.5e-5) and eo_h > clip_p * 1e-7:
            h_db = 10.0 * math.log10((ed_h + 1e-12) / (eo_h + 1e-12))
            if h_db > w_hiss: w_hiss, w_hiss_t = h_db, st / float(sr)
    for st in range(0, max(1, n - sr // 4 + 1), sr // 8):
        os_, ds_ = o[:, st : st + sr // 4], d[:, st : st + sr // 4]
        if float(np.sqrt(np.mean(os_ ** 2))) < 8e-3: continue
        So, Sd = torch.stft(torch.from_numpy(os_), 512, 128, window=w512, return_complex=True).abs(), torch.stft(torch.from_numpy(ds_), 512, 128, window=w512, return_complex=True).abs()
        sc = float((torch.norm(So - Sd) / (torch.norm(So) + 1e-6)).item())
        if sc > w250_sc: w250_sc, w250_t = sc, st / float(sr)
    h10 = sr // 100; nf = n // h10
    fo = np.maximum(0, np.diff(np.sqrt(np.mean(o[:, : nf * h10].reshape(2, nf, h10) ** 2, axis=(0, 2)))))
    fd = np.maximum(0, np.diff(np.sqrt(np.mean(d[:, : nf * h10].reshape(2, nf, h10) ** 2, axis=(0, 2)))))
    om = fo >= max(float(np.percentile(fo, 92)), 0.01)
    tr_ret = float((fd[om].mean() + 1e-6) / (fo[om].mean() + 1e-6)) if om.sum() >= 3 else 1.0
    w_sdr, w_side, w_sw, w_lr, w_lufs, max_bdb = float(min(s1_sdr, default=30.0)), float(max(s1_side, default=0.0)), float(max((abs(x) for x in s1_sw), default=0.0)), float(max(s1_lr, default=0.0)), float(max((abs(x) for x in s1_lufs), default=0.0)), max(abs(v) for v in b_worst.values())
    fails = [x for x in (
        f"w1s={w1_sc:.3f}@{w1_t:.1f}s" if w1_sc > 0.11 else "", f"w250={w250_sc:.3f}@{w250_t:.2f}s" if w250_sc > 0.15 else "",
        f"wSDR={w_sdr:+.1f}dB" if w_sdr < 15.0 else "", f"band={max_bdb:.1f}dB({b_worst})" if max_bdb > 1.8 else "",
        f"muffled(harm={b_worst.get('harm',0):+.1f},air={b_worst.get('air',0):+.1f})" if (b_worst.get("harm", 0.0) < -1.2 or b_worst.get("air", 0.0) < -1.5) else "",
        f"hiss={w_hiss:+.1f}dB@{w_hiss_t:.1f}s" if w_hiss > 2.5 else "",
        f"side={w_side:.3f}" if w_side > 0.25 else "", f"lrBal={w_lr:.1f}dB" if w_lr > 1.8 else "", f"width={w_sw:.1f}dB" if w_sw > 2.0 else "",
        f"lufs={w_lufs:.2f}dB" if w_lufs > 0.8 else "", f"trans={tr_ret:.2f}" if not (0.82 <= tr_ret <= 1.18) else "",
    ) if x]
    return {"w1s_sc": round(w1_sc, 4), "w250_sc": round(w250_sc, 4), "w1s_sisdr_db": round(w_sdr, 2), "w1s_side_sc": round(w_side, 4), "lr_bal_db": round(w_lr, 2), "hf_hiss_db": round(w_hiss, 2), "sw_drift_db": round(w_sw, 2), "lufs_drift_db": round(w_lufs, 2), "trans_ret": round(tr_ret, 3), "band_worst_db": b_worst, "passed": len(fails) == 0, "fails": fails}


