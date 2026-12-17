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


def score_video_forensic(orig_p: Path, dec_p: Path, max_frames: int = 80) -> dict[str, Any]:
    from omnicodec.codecs.hdr_metadata import probe_video_color_info
    from omnicodec.codecs.video import _iter_video_gops_stream, _probe_video_encode_dims
    def _frames(p: Path) -> list[np.ndarray]:
        cm = probe_video_color_info(p)
        _, _, ew, eh, _, _ = _probe_video_encode_dims(p, max_dim=4096)
        out: list[np.ndarray] = []
        for g in _iter_video_gops_stream(p, ew, eh, max_frames, color_meta=cm):
            out.extend(g)
            if len(out) >= max_frames: break
        return out[:max_frames]
    fo, fd = _frames(orig_p), _frames(dec_p); n = min(len(fo), len(fd))
    if n == 0: return {"passed": False, "fails": ["zero_frames"]}
    ps, w64, de, wde, lb, ed, ted, mot, po, pd = [], [], [], [], [], [], [], [], None, None
    res_bad = False
    for i in range(n):
        ou, du = fo[i], fd[i]
        if ou.shape[:2] != du.shape[:2]:
            res_bad = True
            du = np.array(Image.fromarray(du).resize((ou.shape[1], ou.shape[0]), Image.BICUBIC))
        sc = score_image_forensic(ou, du)
        ps.append(sc["psnr_db"]); w64.append(sc["w64_psnr_db"]); de.append(sc["mean_de2000"]); wde.append(sc["w64_de2000"]); lb.append(sc["luma_bias_255"]); ed.append(sc["edge_ret"]); ted.append(sc["text_edge_ret"])
        of, df = ou.astype(np.float32) / 255.0, du.astype(np.float32) / 255.0
        if po is not None: mot.append(float(np.mean(np.abs((df - pd) - (of - po))) * 255.0))
        po, pd = of, df
    kf_drop, jump = float(ps[0] - min(ps[1:] if n > 1 else ps)), max((abs(lb[i] - lb[i - 1]) for i in range(1, n)), default=0.0)
    fails = [x for x in (
        f"downscaled={fo[0].shape[:2]}!={fd[0].shape[:2]}" if res_bad else "",
        f"wF={min(ps):.1f}dB" if min(ps) < 33.0 else "", f"w64={min(w64):.1f}dB" if min(w64) < 27.5 else "",
        f"kfDrop={kf_drop:.1f}dB" if kf_drop > 3.5 else "", f"dE={max(de):.2f}" if max(de) > 1.5 else "",
        f"w64dE={max(wde):.2f}" if max(wde) > 3.2 else "", f"luma={max(lb, key=abs):+.2f}" if max(abs(x) for x in lb) > 1.2 else "",
        f"pump={jump:.2f}" if jump > 1.0 else "", f"edge={min(ed):.3f}" if min(ed) < 0.82 else "",
        f"textEdge={min(ted):.3f}" if min(ted) < 0.80 else "",
    ) if x]
    # End-to-end video soundtrack audit: catch 128k AAC mux rolloff or muffled video music automatically!
    aud_res: dict[str, Any] | None = None
    try:
        from omnicodec.codecs.video import _has_audio_stream
        if _has_audio_stream(orig_p):
            with tempfile.TemporaryDirectory(prefix="omni_vaud_") as atd:
                oa, da = Path(atd) / "o.wav", Path(atd) / "d.wav"
                for src_p, dst_p in ((orig_p, oa), (dec_p, da)):
                    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src_p), "-vn", "-ac", "2", "-ar", "48000", "-t", "12", str(dst_p)], check=True)
                ow, _ = sf.read(str(oa), always_2d=True, dtype="float32")
                dw, _ = sf.read(str(da), always_2d=True, dtype="float32")
                if min(ow.shape[0], dw.shape[0]) >= 24000:
                    aud_res = score_audio_forensic(ow.T[:2], dw.T[:2], sr=48000)
                    if not aud_res["passed"]:
                        fails.extend([f"vidAudio:{f}" for f in aud_res["fails"]])
    except Exception as exc:
        fails.append(f"vidAudioErr:{exc}")
    return {"frames": n, "mean_psnr": round(float(np.mean(ps)), 2), "worst_psnr": round(min(ps), 2), "kf_drop": round(kf_drop, 2), "w64_psnr": round(min(w64), 2), "max_de": round(max(de), 3), "max_w64_de": round(max(wde), 3), "max_luma": round(max(abs(x) for x in lb), 3), "max_pump": round(jump, 3), "min_edge": round(min(ed), 4), "min_text_edge": round(min(ted), 4), "motion_err": round(float(np.mean(mot)) if mot else 0.0, 3), "audio_qc": aud_res, "passed": len(fails) == 0, "fails": fails}


def _make_adv_images(tmp: Path) -> list[tuple[str, Path]]:
    y, x = np.linspace(0, 1, 512)[:, None], np.linspace(0, 1, 768)[None, :]
    sky = np.clip(np.stack([0.18 + 0.55 * y + 0.05 * x, 0.42 + 0.42 * y + 0.0 * x, 0.88 + 0.10 * (1 - y) + 0.0 * x], -1) * 255, 0, 255).astype(np.uint8)
    paper = np.full((512, 768, 3), [236, 232, 224], dtype=np.uint8)
    for r in range(40, 480, 28): paper[r : r + 2, 40:720] = [42, 48, 62]
    for c in range(60, 700, 48): paper[60:460, c : c + 1] = [28, 72, 168]
    dark = np.broadcast_to(np.linspace(6, 42, 768)[None, :, None].astype(np.uint8), (512, 768, 3)).copy()
    for i, col in enumerate([(220, 30, 30), (30, 200, 40), (30, 80, 230), (230, 210, 30), (210, 40, 200), (220, 160, 120)]):
        dark[140:340, 40 + i * 115 : 135 + i * 115] = col
    return [(nm, (tmp / f"{nm}.png")) for nm, arr in [("adv_sky_gradient", sky), ("adv_paper_lines", paper), ("adv_dark_saturated", dark)] if Image.fromarray(arr).save(tmp / f"{nm}.png") is None]


def run_all_qc(quality: int = 32, out_json: Path | None = None, modality: str = "all") -> dict[str, Any]:
    t0 = time.perf_counter(); rep: dict[str, Any] = {"quality": quality, "images": [], "audio": [], "video": []}
    mods = {"image", "audio", "video"} if modality == "all" else {modality}
    with tempfile.TemporaryDirectory(prefix="omni_qc_") as td:
        tmp = Path(td)
        imgs = (_make_adv_images(tmp) + [(p.name, p) for p in sorted(Path("demo_stocks/images").glob("*")) if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]) if "image" in mods else []
        if "image" in mods:
            for p in sorted(Path("/tmp/omnicodec_studio").glob("*/*")):
                if p.suffix.lower() in (".png", ".jpg", ".jpeg") and not any(k in p.name for k in ("decoded", "orig", "preview")):
                    imgs.append((f"studio/{p.name[:22]}", p))
                    if len(imgs) >= 14: break
            print(f"\n=== IMAGES FORENSIC QC (q={quality}) ===", flush=True)
        for nm, p in imgs[:14]:
            try:
                op, dp = tmp / f"i_{len(rep['images'])}.omni", tmp / f"i_{len(rep['images'])}.png"
                compress_file(p, op, quality=quality); decompress_file(op, dp)
                sc = score_image_forensic(np.array(load_image_rgb_clean(p)), np.array(load_image_rgb_clean(dp)))
                sc.update({"name": nm, "ratio": round(p.stat().st_size / max(1, op.stat().st_size), 2)}); rep["images"].append(sc)
                print(f"[{'PASS' if sc['passed'] else 'FAIL'}] {nm:<26} {sc['ratio']:5.2f}x | PSNR={sc['psnr_db']:5.2f} w64={sc['w64_psnr_db']:4.1f} | dE={sc['mean_de2000']:.2f} w64dE={sc['w64_de2000']:.2f} | luma={sc['luma_bias_255']:+.2f} brt={sc['bright_bias_255']:+.2f} edge={sc['edge_ret']:.3f} | {sc['fails']}", flush=True)
            except Exception as e: print(f"[ERR ] {nm}: {e}", flush=True)

        auds = [(p.name, p) for p in sorted(Path("demo_stocks/audio").glob("*.wav"))] if "audio" in mods else []
        hw = Path("/tmp/omnicodec_studio/3a01fe1f053d/hub_orig_10s.wav")
        if "audio" in mods and hw.exists(): auds.append(("hub_orig_10s.wav", hw))
        if "audio" in mods: print(f"\n=== AUDIO SLICED FORENSIC QC (q={quality}) ===", flush=True)
        for nm, p in auds[:10]:
            try:
                a, sr = sf.read(str(p), dtype="float32")
                w2 = (a.T[:2] if a.ndim == 2 else np.stack([a, a], 0))[:, : sr * 10]
                ip, op, dp = tmp / f"a_{len(rep['audio'])}.wav", tmp / f"a_{len(rep['audio'])}.omni", tmp / f"a_{len(rep['audio'])}_d.wav"
                sf.write(str(ip), w2.T, sr, subtype="PCM_16"); compress_file(ip, op, quality=quality); decompress_file(op, dp)
                da, dsr = sf.read(str(dp), dtype="float32"); dw2 = da.T[:2] if da.ndim == 2 else np.stack([da, da], 0)
                if sr != dsr:
                    from omnicodec.neural.audio_v7_codec import _resample_audio
                    w2 = _resample_audio(w2, sr, dsr); sr = dsr
                sc = score_audio_forensic(w2, dw2, sr=sr)
                sc.update({"name": nm, "kbps": round((op.stat().st_size * 8 / max(0.1, w2.shape[1] / sr)) / 1000, 1), "ratio_wav": round(ip.stat().st_size / max(1, op.stat().st_size), 1)}); rep["audio"].append(sc)
                print(f"[{'PASS' if sc['passed'] else 'FAIL'}] {nm:<26} {sc['kbps']:5.1f}k ({sc['ratio_wav']:4.1f}x) | w1s={sc['w1s_sc']:.3f} w250={sc['w250_sc']:.3f} wSDR={sc['w1s_sisdr_db']:+5.1f} side={sc['w1s_side_sc']:.3f} tr={sc['trans_ret']:.2f} | {sc['fails']}", flush=True)
            except Exception as e: print(f"[ERR ] {nm}: {e}", flush=True)

        vids = []
        if "video" in mods:
            for root in ("demo_stocks/video", "/workspace", "/tmp/omnicodec_studio"):
                rp = Path(root)
                if not rp.exists(): continue
                for ext in ("*.mp4", "*.mov"):
                    for p in sorted(rp.rglob(ext)):
                        if p.stat().st_size > 150_000 and not any(k in p.name for k in ("decoded", "preview")) and not any(x[0][:12] == p.name[:12] for x in vids):
                            vids.append((p.name, p))
                        if len(vids) >= 6: break
                    if len(vids) >= 6: break
            print(f"\n=== VIDEO FRAME-BY-FRAME FORENSIC QC (q={quality}) ===", flush=True)
        for nm, p in vids[:6]:
            try:
                cp, op, dp = tmp / f"v_{len(rep['video'])}.mp4", tmp / f"v_{len(rep['video'])}.omni", tmp / f"v_{len(rep['video'])}_d.mp4"
                subprocess.run(["ffmpeg", "-y", "-i", str(p), "-t", "2.5", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-an", str(cp)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                compress_file(cp, op, quality=quality); decompress_file(op, dp)
                sc = score_video_forensic(cp, dp, max_frames=80)
                sc.update({"name": nm, "ratio": round(cp.stat().st_size / max(1, op.stat().st_size), 2), "omni_kb": round(op.stat().st_size / 1024, 1)}); rep["video"].append(sc)
                print(f"[{'PASS' if sc['passed'] else 'FAIL'}] {nm:<26} {sc['ratio']:5.2f}x | f={sc['frames']} mean={sc['mean_psnr']:5.2f} wF={sc['worst_psnr']:5.2f}(drop={sc['kf_drop']:.1f}) w64={sc['w64_psnr']:4.1f} | dE={sc['max_de']:.2f} w64dE={sc['max_w64_de']:.2f} luma={sc['max_luma']:.2f} pump={sc['max_pump']:.2f} edge={sc['min_edge']:.3f} | {sc['fails']}", flush=True)
            except Exception as e: print(f"[ERR ] {nm}: {e}", flush=True)

    rep["summary"] = {"elapsed_s": round(time.perf_counter() - t0, 1), "images": f"{sum(r['passed'] for r in rep['images'])}/{len(rep['images'])}", "audio": f"{sum(r['passed'] for r in rep['audio'])}/{len(rep['audio'])}", "video": f"{sum(r['passed'] for r in rep['video'])}/{len(rep['video'])}"}
    print(f"\n=== SUMMARY (q={quality}, {rep['summary']['elapsed_s']}s): IMAGES={rep['summary']['images']} | AUDIO={rep['summary']['audio']} | VIDEO={rep['summary']['video']} ===", flush=True)
    if out_json: out_json.parent.mkdir(parents=True, exist_ok=True); out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quality", type=int, default=32); ap.add_argument("--modality", type=str, default="all"); ap.add_argument("--out", type=str, default="benchmark_results/forensic_qc_live.json"); args = ap.parse_args()
    run_all_qc(quality=args.quality, out_json=Path(args.out), modality=args.modality)
