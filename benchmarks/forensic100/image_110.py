"""110-criterion orthogonal forensic evaluator for compressed images."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from benchmarks.forensic_qc_all_modalities import _ciede2000_rgb, _sobel

_LPIPS_CACHE: dict[str, Any] = {}


def _get_lpips(device: torch.device) -> Any | None:
    key = str(device)
    if key not in _LPIPS_CACHE:
        try:
            import lpips

            _LPIPS_CACHE[key] = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        except Exception:
            _LPIPS_CACHE[key] = None
    return _LPIPS_CACHE[key]


def _rgb_to_lab(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    ln = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    X = (ln[..., 0] * 0.4124564 + ln[..., 1] * 0.3575761 + ln[..., 2] * 0.1804375) / 0.95047
    Y = ln[..., 0] * 0.2126729 + ln[..., 1] * 0.7151522 + ln[..., 2] * 0.0721750
    Z = (ln[..., 0] * 0.0193339 + ln[..., 1] * 0.1191920 + ln[..., 2] * 0.9503041) / 1.08883
    f = lambda t: np.where(t > 216 / 24389, np.cbrt(np.maximum(t, 0.0)), (24389 / 27 * t + 16) / 116)
    fx, fy, fz = f(X), f(Y), f(Z)
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def ssim_map(a: np.ndarray, b: np.ndarray, k: int = 11) -> np.ndarray:
    t1, t2 = torch.from_numpy(a.astype(np.float32))[None, None], torch.from_numpy(b.astype(np.float32))[None, None]
    p = k // 2
    ap = lambda t: F.avg_pool2d(F.pad(t, (p, p, p, p), mode="replicate"), k, 1)
    m1, m2 = ap(t1), ap(t2)
    s1, s2, s12 = (ap(t1 * t1) - m1 * m1).clamp_min(0), (ap(t2 * t2) - m2 * m2).clamp_min(0), ap(t1 * t2) - m1 * m2
    return (((2 * m1 * m2 + 1e-4) * (2 * s12 + 9e-4)) / ((m1 * m1 + m2 * m2 + 1e-4) * (s1 + s2 + 9e-4) + 1e-12))[0, 0].numpy()


def _ms_ssim(a: np.ndarray, b: np.ndarray) -> float:
    ta, tb = torch.from_numpy(a.astype(np.float32))[None, None], torch.from_numpy(b.astype(np.float32))[None, None]
    vals = []
    for w in (0.0448, 0.2856, 0.3001, 0.2363, 0.1333):
        if min(ta.shape[-2], ta.shape[-1]) < 16:
            break
        vals.append((w, float(ssim_map(ta[0, 0].numpy(), tb[0, 0].numpy(), k=7).mean())))
        ta, tb = F.avg_pool2d(ta, 2, 2), F.avg_pool2d(tb, 2, 2)
    return float(sum(w * v for w, v in vals) / (sum(w for w, _ in vals) or 1.0))


def _hist_emd(a: np.ndarray, b: np.ndarray) -> float:
    ha, _ = np.histogram(a, bins=64, range=(0.0, 1.0))
    hb, _ = np.histogram(b, bins=64, range=(0.0, 1.0))
    return float(np.mean(np.abs(np.cumsum(ha / max(ha.sum(), 1)) - np.cumsum(hb / max(hb.sum(), 1)))))


def _blockiness(y: np.ndarray, step: int) -> float:
    if y.shape[0] <= step * 2 or y.shape[1] <= step * 2:
        return 0.0
    dv = np.abs(y[:, step::step] - y[:, step - 1 :: step][:, : y[:, step::step].shape[1]]).mean()
    dh = np.abs(y[step::step, :] - y[step - 1 :: step, :][: y[step::step, :].shape[0], :]).mean()
    return float(0.5 * (dv / (np.abs(np.diff(y, axis=1)).mean() + 1e-6) + dh / (np.abs(np.diff(y, axis=0)).mean() + 1e-6)))


def _fft_stats(y: np.ndarray) -> tuple[list[float], float, float, float]:
    h, w = y.shape
    F2 = np.abs(np.fft.fftshift(np.fft.fft2((y - y.mean()) * (np.hanning(h)[:, None] * np.hanning(w)[None, :])))) ** 2
    fy, fx = np.fft.fftshift(np.fft.fftfreq(h))[:, None], np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    r = np.hypot(fx, fy)
    octs = [float(np.mean(F2[(r >= lo) & (r < hi)]) + 1e-12) for lo, hi in ((0.01, 0.08), (0.08, 0.18), (0.18, 0.34), (0.34, 0.50))]
    aniso = float(math.log2((float(np.mean(F2[(np.abs(fy) < 0.05) & (np.abs(fx) > 0.15)])) + 1e-12) / (float(np.mean(F2[(np.abs(fx) < 0.05) & (np.abs(fy) > 0.15)])) + 1e-12)))
    cb2 = float(np.mean(F2[(np.abs(fx) > 0.45) & (np.abs(fy) > 0.45)]) + 1e-12)
    cb4 = float(np.mean(F2[(np.abs(np.abs(fx) - 0.25) < 0.03) & (np.abs(np.abs(fy) - 0.25) < 0.03)]) + 1e-12)
    return octs, aniso, cb2, cb4


def score_image_100plus(
    orig_u8: np.ndarray, dec_u8: np.ndarray, *,
    compressed_bytes: int = 0, orig_bytes: int = 0, enc_ms: float = 0.0, dec_ms: float = 0.0, use_lpips: bool = True,
) -> dict[str, Any]:
    """Compute 110 orthogonal forensic measurements on a decoded image."""
    res_match = float(orig_u8.shape[:2] == dec_u8.shape[:2])
    h, w = min(orig_u8.shape[0], dec_u8.shape[0]), min(orig_u8.shape[1], dec_u8.shape[1])
    o, d = orig_u8[:h, :w, :3].astype(np.float32) / 255.0, dec_u8[:h, :w, :3].astype(np.float32) / 255.0
    diff, adiff = d - o, np.abs(d - o)
    yo, yd = 0.2126 * o[..., 0] + 0.7152 * o[..., 1] + 0.0722 * o[..., 2], 0.2126 * d[..., 0] + 0.7152 * d[..., 1] + 0.0722 * d[..., 2]
    cbo, cbd = (o[..., 2] - yo) / 1.8556 + 0.5, (d[..., 2] - yd) / 1.8556 + 0.5
    cro, crd = (o[..., 0] - yo) / 1.5748 + 0.5, (d[..., 0] - yd) / 1.5748 + 0.5
    psnr = lambda a, b: float(10.0 * math.log10(1.0 / max(float(np.mean((a - b) ** 2)), 1e-10)))
    corr = lambda u, v: float(np.corrcoef(u.ravel(), v.ravel())[0, 1]) if u.std() > 1e-5 and v.std() > 1e-5 else 1.0

    sm_y = ssim_map(yo, yd)
    go, gd = _sobel(yo), _sobel(yd)
    gms, gmax = (2.0 * go * gd + 0.0026) / (go * go + gd * gd + 0.0026), np.maximum(go, gd)
    tyo, tyd = torch.from_numpy(yo)[None, None], torch.from_numpy(yd)[None, None]
    ap9 = lambda t: F.avg_pool2d(F.pad(t, (4, 4, 4, 4), mode="replicate"), 9, 1)
    myo, myd = ap9(tyo), ap9(tyd)
    vyo, vyd = (ap9(tyo * tyo) - myo * myo).clamp_min(1e-6), (ap9(tyd * tyd) - myd * myd).clamp_min(1e-6)
    cov = ap9(tyo * tyd) - myo * myd
    gv = (cov / vyo).clamp_min(0)
    vif = float((torch.log2(1 + gv * gv * vyo / ((vyd - gv * cov).clamp_min(1e-6) + 4e-4)).sum() / (torch.log2(1 + vyo / 4e-4).sum() + 1e-8)).item())

    lp_val = 0.0
    if use_lpips:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if (lfn := _get_lpips(dev)) is not None:
            with torch.no_grad():
                ta, tb = torch.from_numpy(o).permute(2, 0, 1)[None].to(dev) * 2 - 1, torch.from_numpy(d).permute(2, 0, 1)[None].to(dev) * 2 - 1
                if max(h, w) > 1024:
                    sc = 1024.0 / max(h, w)
                    ta, tb = F.interpolate(ta, scale_factor=sc, mode="bilinear", align_corners=False), F.interpolate(tb, scale_factor=sc, mode="bilinear", align_corners=False)
                lp_val = float(lfn(ta, tb).item())

    dists = float(np.mean([
        1.0 - 0.5 * ((2 * so.mean() * sd.mean() + 1e-4) / (so.mean() ** 2 + sd.mean() ** 2 + 1e-4) + (2 * ((so - so.mean()) * (sd - sd.mean())).mean() + 1e-4) / (so.std().clamp_min(1e-6) ** 2 + sd.std().clamp_min(1e-6) ** 2 + 1e-4)).item()
        for so, sd in ((tyo, tyd), (F.avg_pool2d(tyo, 2, 2), F.avg_pool2d(tyd, 2, 2)), (F.avg_pool2d(tyo, 4, 4), F.avg_pool2d(tyd, 4, 4)))
    ]))

    L1, a1, b1 = _rgb_to_lab(o)
    L2, a2, b2 = _rgb_to_lab(d)
    de, c76 = _ciede2000_rgb(o, d), np.sqrt((L2 - L1) ** 2 + (a2 - a1) ** 2 + (b2 - b1) ** 2)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    dh = np.minimum(np.abs((np.degrees(np.arctan2(b2, a2)) % 360) - (np.degrees(np.arctan2(b1, a1)) % 360)), 360.0 - np.abs((np.degrees(np.arctan2(b2, a2)) % 360) - (np.degrees(np.arctan2(b1, a1)) % 360)))
    dm, mm, bm = yo < 40 / 255, (yo >= 40 / 255) & (yo <= 200 / 255), yo > 200 / 255
    sky_m, skin_m, gm = (o[..., 2] > o[..., 0] + 0.08) & (o[..., 2] > 0.45) & (yo > 0.30), (o[..., 0] > 0.35) & (o[..., 0] > o[..., 1] + 0.04) & (o[..., 1] > o[..., 2] + 0.02) & (C1 > 10) & (C1 < 45), C1 < 4.0

    lap_k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    lap_o, lap_d = ndimage.convolve(yo, lap_k, mode="nearest"), ndimage.convolve(yd, lap_k, mode="nearest")
    em90, em98 = go >= max(float(np.percentile(go, 90)), 0.03), go >= max(float(np.percentile(go, 98)), 0.08)
    gco, gcd = np.hypot(_sobel(cbo), _sobel(cro)), np.hypot(_sobel(cbd), _sobel(crd))
    cm95, b_o, b_d = gco >= max(float(np.percentile(gco, 95)), 0.025), go >= max(float(np.percentile(go, 88)), 0.04), gd >= max(float(np.percentile(go, 88)), 0.04)
    oct_o, an_o, cb2_o, cb4_o = _fft_stats(yo)
    oct_d, an_d, cb2_d, cb4_d = _fft_stats(yd)
    dil, sm = ndimage.binary_dilation(em98, iterations=2) & (~em98), go < 3 / 255
    ent = lambda x: float(-np.sum((p := np.histogram(x, bins=64, range=(0, 1))[0] / max(x.size, 1))[p > 0] * np.log2(p[p > 0])))

    ps64, st64, ps128, st128 = min(64, h, w), max(32, min(64, h, w) // 2), min(128, h, w), max(64, min(128, h, w) // 2)
    tmse = torch.from_numpy((diff ** 2).mean(2))[None, None]
    w64p = 10.0 * np.log10(1.0 / np.maximum(F.avg_pool2d(tmse, ps64, st64).numpy().ravel(), 1e-10))
    sg = F.avg_pool2d(torch.from_numpy(go)[None, None], ps64, st64)[0, 0].numpy()
    hr0, hc0 = (divmod(int(np.argmax(sg)), sg.shape[1])[0] * st64, divmod(int(np.argmax(sg)), sg.shape[1])[1] * st64)
    bpx, bmask, bwt = min(16, h // 4, w // 4), np.zeros((h, w), dtype=bool), em98 & (C1 < 8.0)
    bmask[:bpx, :] = bmask[-bpx:, :] = bmask[:, :bpx] = bmask[:, -bpx:] = True
    p_rgb, te98, mpix = psnr(o, d), float((gd[em98].mean() + 1e-6) / (go[em98].mean() + 1e-6)) if em98.sum() > 16 else 1.0, (h * w) / 1e6

    m: dict[str, float] = {
        "psnr_rgb": round(p_rgb, 3), "psnr_r": round(psnr(o[..., 0], d[..., 0]), 3), "psnr_g": round(psnr(o[..., 1], d[..., 1]), 3), "psnr_b": round(psnr(o[..., 2], d[..., 2]), 3),
        "psnr_y": round(psnr(yo, yd), 3), "psnr_cb": round(psnr(cbo, cbd), 3), "psnr_cr": round(psnr(cro, crd), 3),
        "mse_255": round(float(np.mean((diff * 255) ** 2)), 4), "rmse_255": round(math.sqrt(float(np.mean((diff * 255) ** 2))), 4),
        "mae_255": round(float(adiff.mean() * 255), 4), "p99_abs_err_255": round(float(np.percentile(adiff * 255, 99)), 3), "max_abs_err_255": round(float(adiff.max() * 255), 3),
        "ssim_y": round(float(sm_y.mean()), 5), "ssim_cb": round(float(ssim_map(cbo, cbd).mean()), 5), "ssim_cr": round(float(ssim_map(cro, crd).mean()), 5),
        "ms_ssim_y": round(_ms_ssim(yo, yd), 5), "gmsd": round(float(np.std(gms)), 5), "fsim_proxy": round(float(np.sum(gms * gmax) / (np.sum(gmax) + 1e-8)), 5),
        "lpips_alex": round(lp_val, 5), "dists_proxy": round(dists, 5),
        "cvvdp_normal_jod_proxy": round(float(np.clip(10 - 3.8 * lp_val - 0.14 * float(de.mean()) - 0.08 * max(0.0, 35 - p_rgb), 1, 10)), 3),
        "cvvdp_zoom_jod_proxy": round(float(np.clip(10 - 4.5 * lp_val - 2.5 * max(0.0, 1 - te98) - 0.18 * float(de.mean()), 1, 10)), 3),
        "vif_proxy": round(vif, 5), "haarpsi_proxy": round(float(np.sum((gms ** 2) * (gmax ** 0.5)) / (np.sum(gmax ** 0.5) + 1e-8)), 5),
        "de2000_mean": round(float(de.mean()), 4), "de2000_p90": round(float(np.percentile(de, 90)), 4), "de2000_p95": round(float(np.percentile(de, 95)), 4),
        "de2000_p99": round(float(np.percentile(de, 99)), 4), "de2000_max": round(float(de.max()), 4), "cie76_mean": round(float(c76.mean()), 4), "cie76_p99": round(float(np.percentile(c76, 99)), 4),
        "lab_l_bias": round(float((L2 - L1).mean()), 4), "lab_a_bias": round(float((a2 - a1).mean()), 4), "lab_b_bias": round(float((b2 - b1).mean()), 4),
        "rgb_r_bias_255": round(float(diff[..., 0].mean() * 255), 4), "rgb_g_bias_255": round(float(diff[..., 1].mean() * 255), 4), "rgb_b_bias_255": round(float(diff[..., 2].mean() * 255), 4),
        "luma_bias_255": round(float((yd - yo).mean() * 255), 4), "luma_std_ratio": round(float((yd.std() + 1e-6) / (yo.std() + 1e-6)), 5),
        "chroma_sat_bias": round(float((C2 - C1).mean()), 4), "hue_circ_err_deg": round(float(dh[C1 > 10].mean()) if (C1 > 10).sum() > 32 else 0.0, 4),
        "dark_luma_bias_255": round(float((yd[dm] - yo[dm]).mean() * 255) if dm.sum() > 64 else 0.0, 4),
        "mid_luma_bias_255": round(float((yd[mm] - yo[mm]).mean() * 255) if mm.sum() > 64 else 0.0, 4),
        "bright_luma_bias_255": round(float((yd[bm] - yo[bm]).mean() * 255) if bm.sum() > 64 else 0.0, 4),
        "sky_blue_de2000": round(float(de[sky_m].mean()) if sky_m.sum() > 64 else float(de.mean()), 4),
        "skin_tone_de2000": round(float(de[skin_m].mean()) if skin_m.sum() > 64 else float(de.mean()), 4),
        "hist_emd_r": round(_hist_emd(o[..., 0], d[..., 0]), 5), "hist_emd_g": round(_hist_emd(o[..., 1], d[..., 1]), 5),
        "hist_emd_b": round(_hist_emd(o[..., 2], d[..., 2]), 5), "hist_emd_luma": round(_hist_emd(yo, yd), 5),
        "shadow_clip_delta_pct": round(float(((yd < 3 / 255).mean() - (yo < 3 / 255).mean()) * 100), 4),
        "highlight_clip_delta_pct": round(float(((yd > 252 / 255).mean() - (yo > 252 / 255).mean()) * 100), 4),
        "neutral_gray_cast_255": round(float(np.hypot((a2[gm] - a1[gm]).mean(), (b2[gm] - b1[gm]).mean())) if gm.sum() > 64 else 0.0, 4),
        "red_sat_err": round(float(np.abs((d[..., 0] - yd) - (o[..., 0] - yo)).mean() * 255), 4), "green_sat_err": round(float(np.abs((d[..., 1] - yd) - (o[..., 1] - yo)).mean() * 255), 4),
        "blue_sat_err": round(float(np.abs((d[..., 2] - yd) - (o[..., 2] - yo)).mean() * 255), 4),
        "r_std_ratio": round(float((d[..., 0].std() + 1e-6) / (o[..., 0].std() + 1e-6)), 5), "g_std_ratio": round(float((d[..., 1].std() + 1e-6) / (o[..., 1].std() + 1e-6)), 5),
        "b_std_ratio": round(float((d[..., 2].std() + 1e-6) / (o[..., 2].std() + 1e-6)), 5), "lab_chroma_ratio": round(float((C2.mean() + 1e-6) / (C1.mean() + 1e-6)), 5),
        "color_corr_rg_err": round(abs(corr(d[..., 0], d[..., 1]) - corr(o[..., 0], o[..., 1])), 5), "color_corr_gb_err": round(abs(corr(d[..., 1], d[..., 2]) - corr(o[..., 1], o[..., 2])), 5),
        "laplacian_var_ratio": round(float((np.var(lap_d) + 1e-8) / (np.var(lap_o) + 1e-8)), 5), "sobel_mag_ratio": round(float((gd.mean() + 1e-6) / (go.mean() + 1e-6)), 5),
        "sobel_corr": round(corr(go, gd), 5), "edge_ret_p90": round(float((gd[em90].mean() + 1e-6) / (go[em90].mean() + 1e-6)) if em90.sum() > 32 else 1.0, 5),
        "text_edge_ret_p98": round(te98, 5), "chroma_edge_ret_p95": round(float((gcd[cm95].mean() + 1e-6) / (gco[cm95].mean() + 1e-6)) if cm95.sum() > 16 else 1.0, 5),
        "canny_edge_f1": round(float(2 * np.sum(b_o & b_d) / (np.sum(b_o) + np.sum(b_d) + 1e-8)), 5),
        "fft_oct0_low_db": round(10 * math.log10(oct_d[0] / oct_o[0]), 3), "fft_oct1_lmid_db": round(10 * math.log10(oct_d[1] / oct_o[1]), 3),
        "fft_oct2_hmid_db": round(10 * math.log10(oct_d[2] / oct_o[2]), 3), "fft_oct3_nyq_db": round(10 * math.log10(oct_d[3] / oct_o[3]), 3),
        "fft_anisotropy_hv_err": round(abs(an_d - an_o), 4), "edge_ringing_overshoot": round(float(np.percentile(np.abs(yd[dil] - yo[dil]) * 255, 95)) if dil.sum() > 32 else 0.0, 4),
        "blockiness_8x8_delta": round(_blockiness(yd, 8) - _blockiness(yo, 8), 5), "blockiness_16x16_delta": round(_blockiness(yd, 16) - _blockiness(yo, 16), 5),
        "checkerboard_2x2_db": round(10 * math.log10(cb2_d / cb2_o), 3), "checkerboard_4x4_db": round(10 * math.log10(cb4_d / cb4_o), 3),
        "local_contrast_ratio": round(float((torch.sqrt(vyd).mean().item() + 1e-6) / (torch.sqrt(vyo).mean().item() + 1e-6)), 5),
        "texture_entropy_delta": round(ent(yd) - ent(yo), 4),
        "hf_noise_injection_db": round(10 * math.log10((float(np.var(lap_d[sm])) + 1e-9) / (float(np.var(lap_o[sm])) + 1e-9)) if sm.sum() > 256 else 0.0, 3),
        "w64_psnr_min": round(float(w64p.min()), 3), "w64_psnr_p05": round(float(np.percentile(w64p, 5)), 3),
        "w64_de2000_max": round(float(F.avg_pool2d(torch.from_numpy(de)[None, None], ps64, st64).max().item()), 4),
        "w64_luma_bias_max": round(float(F.avg_pool2d(torch.from_numpy((yd - yo) * 255)[None, None], ps64, st64).abs().max().item()), 4),
        "w128_psnr_min": round(float(10 * math.log10(1.0 / max(float(F.avg_pool2d(tmse, ps128, st128).max().item()), 1e-10))), 3),
        "w128_ssim_min": round(float(F.avg_pool2d(torch.from_numpy(sm_y)[None, None], ps128, st128).min().item()), 5),
        "smooth_banding_p99": round(float(np.percentile(np.abs(yd[sm] - yo[sm]) * 255, 99)) if sm.sum() > 256 else 0.0, 4),
        "smooth_grad_step_ratio": round(float((gd[sm].mean() + 1e-6) / (go[sm].mean() + 1e-6)) if sm.sum() > 256 else 1.0, 5),
        "border_16px_psnr": round(psnr(o[bmask], d[bmask]), 3), "border_16px_luma_bias": round(float((yd[bmask] - yo[bmask]).mean() * 255), 4),
        "center_psnr": round(psnr(o[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4], d[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]), 3),
        "dark_tile_noise_delta": round(float((np.std(lap_d[dm]) - np.std(lap_o[dm])) * 255) if dm.sum() > 64 else 0.0, 4),
        "bright_tile_psnr": round(psnr(o[bm], d[bm]) if bm.sum() > 64 else p_rgb, 3),
        "text_fringe_chroma_bleed": round(float(np.mean(np.hypot(a2[bwt] - a1[bwt], b2[bwt] - b1[bwt]))) if bwt.sum() > 16 else 0.0, 4),
        "high_detail_tile_psnr": round(psnr(o[hr0 : hr0 + ps64, hc0 : hc0 + ps64], d[hr0 : hr0 + ps64, hc0 : hc0 + ps64]), 3),
        "high_detail_tile_edge_ret": round(float((gd[hr0 : hr0 + ps64, hc0 : hc0 + ps64].mean() + 1e-6) / (go[hr0 : hr0 + ps64, hc0 : hc0 + ps64].mean() + 1e-6)), 5),
        "bpp": round(float(compressed_bytes * 8.0 / max(1, h * w)) if compressed_bytes > 0 else 0.0, 5),
        "compressed_bytes": float(compressed_bytes), "orig_bytes": float(orig_bytes),
        "ratio_vs_orig": round(float(orig_bytes / max(1, compressed_bytes)), 3) if compressed_bytes else 0.0,
        "ratio_vs_raw_rgb": round(float((h * w * 3) / max(1, compressed_bytes)), 3) if compressed_bytes else 0.0,
        "enc_ms": round(float(enc_ms), 2), "dec_ms": round(float(dec_ms), 2),
        "enc_mpix_per_s": round(float(mpix / max(enc_ms / 1000, 1e-6)), 3) if enc_ms > 0 else 0.0,
        "dec_mpix_per_s": round(float(mpix / max(dec_ms / 1000, 1e-6)), 3) if dec_ms > 0 else 0.0,
        "res_exact_match": res_match, "width_px": float(w), "height_px": float(h),
    }
    fails = [x for x in (
        "resMismatch" if not res_match else "", f"dE={m['de2000_mean']:.2f}" if m["de2000_mean"] > 1.5 else "",
        f"luma={m['luma_bias_255']:+.2f}" if abs(m["luma_bias_255"]) > 1.0 else "", f"skyDE={m['sky_blue_de2000']:.2f}" if m["sky_blue_de2000"] > 2.2 else "",
        f"textEdge={m['text_edge_ret_p98']:.3f}" if m["text_edge_ret_p98"] < 0.80 else "",
        f"checker2x2={m['checkerboard_2x2_db']:+.1f}dB" if m["checkerboard_2x2_db"] > 6.0 else "",
        f"band={m['smooth_banding_p99']:.2f}" if m["smooth_banding_p99"] > 4.0 else "",
        f"lpips={m['lpips_alex']:.3f}" if (use_lpips and m["lpips_alex"] > 0.14) else "",
    ) if x]
    return {"modality": "image", "n_metrics": len(m), "metrics": m, "passed": len(fails) == 0, "fails": fails}
