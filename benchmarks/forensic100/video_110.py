"""110-criterion orthogonal spatial + temporal + soundtrack forensic evaluator for video."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from benchmarks.forensic100.audio_116 import score_audio_100plus
from benchmarks.forensic100.image_110 import score_image_100plus, ssim_map


def score_video_100plus(
    orig_frames: list[np.ndarray],
    dec_frames: list[np.ndarray],
    fps: float = 30.0,
    *,
    gop_size: int = 32,
    orig_audio: np.ndarray | None = None,
    dec_audio: np.ndarray | None = None,
    audio_sr: int = 48000,
    audio_bytes: int = 0,
    compressed_bytes: int = 0,
    orig_bytes: int = 0,
    enc_ms: float = 0.0,
    dec_ms: float = 0.0,
    use_lpips: bool = True,
) -> dict[str, Any]:
    """Compute 110 orthogonal forensic measurements on a decoded video sequence."""
    frame_match = float(len(orig_frames) == len(dec_frames))
    n = min(len(orig_frames), len(dec_frames))
    if n == 0:
        return {"modality": "video", "n_metrics": 0, "metrics": {}, "passed": False, "fails": ["zero_frames"]}

    step_lp = max(1, n // 12)
    f_rows = [score_image_100plus(orig_frames[i], dec_frames[i], use_lpips=(use_lpips and (i % step_lp == 0)))["metrics"] for i in range(n)]
    col = lambda k: np.array([r[k] for r in f_rows], dtype=np.float64)

    ps, ss, ms = col("psnr_rgb"), col("ssim_y"), col("ms_ssim_y")
    lp = np.array([r["lpips_alex"] for i, r in enumerate(f_rows) if (not use_lpips or i % step_lp == 0)], dtype=np.float64)
    w64, gms, de, wde, lb = col("w64_psnr_min"), col("gmsd"), col("de2000_mean"), col("w64_de2000_max"), col("luma_bias_255")
    ed, ted, ced = col("edge_ret_p90"), col("text_edge_ret_p98"), col("chroma_edge_ret_p95")
    i_idx = [i for i in range(n) if i % gop_size == 0]
    p_idx = [i for i in range(n) if i % gop_size != 0] or i_idx
    ip_mean, pp_mean, pp_min = float(ps[i_idx].mean()), float(ps[p_idx].mean()), float(ps[p_idx].min())

    h, w = min(orig_frames[0].shape[0], dec_frames[0].shape[0]), min(orig_frames[0].shape[1], dec_frames[0].shape[1])
    yo = np.stack([(0.2126 * f[:h, :w, 0] + 0.7152 * f[:h, :w, 1] + 0.0722 * f[:h, :w, 2]).astype(np.float32) / 255.0 for f in orig_frames[:n]], axis=0)
    yd = np.stack([(0.2126 * f[:h, :w, 0] + 0.7152 * f[:h, :w, 1] + 0.0722 * f[:h, :w, 2]).astype(np.float32) / 255.0 for f in dec_frames[:n]], axis=0)

    if n >= 2:
        do_t, dd_t = np.diff(yo, axis=0), np.diff(yd, axis=0)
        td_err = np.abs(dd_t - do_t) * 255.0
        t_mae, t_p95, t_max = float(td_err.mean()), float(np.percentile(td_err, 95)), float(td_err.max())
        t_psnr = float(10.0 * math.log10(1.0 / max(float(np.mean((dd_t - do_t) ** 2)), 1e-10)))
        t_ssim = float(np.mean([ssim_map(do_t[i] * 0.5 + 0.5, dd_t[i] * 0.5 + 0.5).mean() for i in range(0, n - 1, max(1, (n - 1) // 8))]))
        st_m = np.abs(do_t) < (2.0 / 255.0)
        boil_mean = float(np.abs(dd_t[st_m]).mean() * 255.0) if st_m.any() else 0.0
        boil_max = float(np.percentile(np.abs(dd_t[st_m]) * 255.0, 99)) if st_m.any() else 0.0
        mot_mag = np.mean(np.abs(do_t), axis=(1, 2))
        hi_m, lo_m = np.where(mot_mag >= np.percentile(mot_mag, 75))[0] + 1, np.where(mot_mag <= np.percentile(mot_mag, 25))[0] + 1
        hi_psnr, lo_psnr = float(ps[hi_m].min()) if len(hi_m) else float(ps.min()), float(ps[lo_m].min()) if len(lo_m) else float(ps.min())
        if n >= 8:
            ft_o = np.abs(np.fft.rfft(yo - yo.mean(axis=0, keepdims=True), axis=0)) ** 2
            ft_d = np.abs(np.fft.rfft(yd - yd.mean(axis=0, keepdims=True), axis=0)) ** 2
            hft = slice(max(1, ft_o.shape[0] // 2), ft_o.shape[0])
            t_flk = float(10.0 * math.log10((float(ft_d[hft].mean()) + 1e-10) / (float(ft_o[hft].mean()) + 1e-10)))
        else:
            t_flk = 0.0
        gb = [g for g in range(gop_size, n, gop_size)]
        gop_pp = float(max((abs(ps[g] - ps[g - 1]) for g in gb), default=0.0))
        gop_lp = float(max((abs(lb[g] - lb[g - 1]) for g in gb), default=0.0))
        gop_ep = float(max((abs(ed[g] - ed[g - 1]) for g in gb), default=0.0))
        cuts = np.where(mot_mag > max(0.18, float(np.percentile(mot_mag, 95)) * 2.0))[0] + 1
        cut_ps = float(min((ps[c : min(n, c + 3)].min() for c in cuts), default=float(ps.min())))
        fade_lb = float(np.max(np.abs(np.diff(lb))))
        mov_m = np.abs(do_t) > (15.0 / 255.0)
        ghost = float(np.mean(np.abs(yd[1:][mov_m] - yo[:-1][mov_m]) < np.abs(yd[1:][mov_m] - yo[1:][mov_m]))) if mov_m.sum() > 64 else 0.0
        gx, gy = np.diff(yo[:-1], axis=2, append=yo[:-1, :, -1:]), np.diff(yo[:-1], axis=1, append=yo[:-1, -1:, :])
        of_err = float(np.mean(np.abs(dd_t - do_t) / (np.hypot(gx, gy) + 1e-3)))
        exp_flk = np.abs(np.diff(np.mean(yd - yo, axis=(1, 2)) * 255.0))
        dup_d = int(np.sum(np.mean(np.abs(dd_t), axis=(1, 2)) < 1e-4)) - int(np.sum(mot_mag < 1e-4))
        ch_flk = float(np.max(np.abs(np.diff(col("lab_b_bias")))))
    else:
        t_mae = t_p95 = t_max = boil_mean = boil_max = t_flk = gop_pp = gop_lp = gop_ep = fade_lb = ghost = of_err = ch_flk = 0.0
        t_psnr, t_ssim, hi_psnr, lo_psnr, cut_ps, exp_flk, dup_d = 60.0, 1.0, float(ps.min()), float(ps.min()), float(ps.min()), np.array([0.0]), 0

    if orig_audio is not None and dec_audio is not None and min(orig_audio.shape[-1], dec_audio.shape[-1]) >= audio_sr // 4:
        am = score_audio_100plus(orig_audio, dec_audio, sr=audio_sr, compressed_bytes=audio_bytes)["metrics"]
        av_has, av_kbps, av_w1s, av_hiss, av_sdr, av_ch, av_pan, av_air = 1.0, am["kbps"], am["w1s_sc_max"], am["hf_hiss_5p5k_max_db"], am["w1s_sisdr_min"], am["chroma_12semi_cos_min"], am["pan_err_max_db"], am["band_airlo_12k_16k_db"]
        av_dur_ms, av_sync_ms = abs(orig_audio.shape[-1] - dec_audio.shape[-1]) * 1000.0 / audio_sr, am["delay_drift_samples"] * 1000.0 / audio_sr
    else:
        av_has = av_kbps = av_w1s = av_hiss = av_pan = av_air = av_dur_ms = av_sync_ms = 0.0
        av_sdr, av_ch = 30.0, 1.0

    dur_s = n / max(fps, 1.0)
    tot_kbps = float(compressed_bytes * 8.0 / dur_s / 1000.0) if compressed_bytes > 0 else 0.0
    m: dict[str, float] = {
        "psnr_mean": round(float(ps.mean()), 3), "psnr_min": round(float(ps.min()), 3), "psnr_p05": round(float(np.percentile(ps, 5)), 3),
        "psnr_p10": round(float(np.percentile(ps, 10)), 3), "psnr_median": round(float(np.median(ps)), 3), "psnr_max": round(float(ps.max()), 3), "psnr_std": round(float(ps.std()), 3),
        "iframe_psnr_mean": round(ip_mean, 3), "pframe_psnr_mean": round(pp_mean, 3), "pframe_psnr_min": round(pp_min, 3),
        "issue167_kf_drop_db": round(ip_mean - pp_min, 3), "issue167_mean_gap_db": round(ip_mean - pp_mean, 3),
        "ssim_mean": round(float(ss.mean()), 5), "ssim_min": round(float(ss.min()), 5), "ssim_p05": round(float(np.percentile(ss, 5)), 5),
        "ms_ssim_mean": round(float(ms.mean()), 5), "ms_ssim_min": round(float(ms.min()), 5),
        "lpips_mean": round(float(lp.mean()), 5), "lpips_p95": round(float(np.percentile(lp, 95)), 5), "lpips_max": round(float(lp.max()), 5),
        "w64_psnr_min_all_frames": round(float(w64.min()), 3), "w64_psnr_p05": round(float(np.percentile(w64, 5)), 3),
        "gmsd_mean": round(float(gms.mean()), 5), "gmsd_max": round(float(gms.max()), 5),
        "de2000_mean": round(float(de.mean()), 4), "de2000_p95": round(float(np.percentile(de, 95)), 4), "de2000_max_frame": round(float(de.max()), 4),
        "w64_de2000_max_all_frames": round(float(wde.max()), 4), "luma_bias_mean_255": round(float(lb.mean()), 4),
        "luma_bias_max_abs_255": round(float(np.max(np.abs(lb))), 4), "luma_bias_gop_drift_255": round(float(lb[-1] - lb[0]), 4),
        "rgb_cast_max_255": round(float(max(np.max(np.abs(col("rgb_r_bias_255"))), np.max(np.abs(col("rgb_g_bias_255"))), np.max(np.abs(col("rgb_b_bias_255"))))), 4),
        "dark_luma_bias_max_255": round(float(np.max(np.abs(col("dark_luma_bias_255")))), 4), "bright_luma_bias_max_255": round(float(np.max(np.abs(col("bright_luma_bias_255")))), 4),
        "chroma_cb_psnr_mean": round(float(col("psnr_cb").mean()), 3), "chroma_cr_psnr_mean": round(float(col("psnr_cr").mean()), 3),
        "chroma_sat_bias_mean": round(float(col("chroma_sat_bias").mean()), 4), "exposure_flicker_max_255": round(float(np.max(exp_flk)), 4),
        "exposure_flicker_p95_255": round(float(np.percentile(exp_flk, 95)), 4), "hist_emd_mean": round(float(col("hist_emd_luma").mean()), 5),
        "hist_emd_max": round(float(col("hist_emd_luma").max()), 5), "color_temp_drift_255": round(float(col("rgb_b_bias_255")[-1] - col("rgb_b_bias_255")[0]), 4),
        "temporal_diff_mae_255": round(t_mae, 4), "temporal_diff_p95_255": round(t_p95, 4), "temporal_diff_max_255": round(t_max, 4),
        "temporal_psnr_db": round(t_psnr, 3), "temporal_ssim": round(t_ssim, 5), "static_bg_boil_255": round(boil_mean, 4), "static_bg_boil_max_255": round(boil_max, 4),
        "high_motion_psnr_min": round(hi_psnr, 3), "low_motion_psnr_min": round(lo_psnr, 3), "motion_vs_static_psnr_gap": round(lo_psnr - hi_psnr, 3),
        "temporal_fft_hf_flicker_db": round(t_flk, 3), "gop_boundary_psnr_pop_db": round(gop_pp, 3), "gop_boundary_luma_pop_255": round(gop_lp, 4),
        "gop_boundary_edge_pop": round(gop_ep, 4), "scene_cut_recovery_psnr_min": round(cut_ps, 3), "fade_recovery_luma_err_255": round(fade_lb, 4),
        "trailing_ghost_index": round(ghost, 4), "optical_flow_consistency_err": round(of_err, 5),
        "frame_to_frame_psnr_jitter": round(float(np.std(np.diff(ps))) if n > 1 else 0.0, 4), "frame_to_frame_de_jitter": round(float(np.std(np.diff(de))) if n > 1 else 0.0, 4),
        "temporal_lpips_delta_max": round(float(np.max(np.abs(np.diff(lp)))) if len(lp) > 1 else 0.0, 5), "temporal_chroma_flicker_255": round(ch_flk, 4),
        "temporal_edge_flicker": round(float(np.max(np.abs(np.diff(ed)))) if n > 1 else 0.0, 4), "frame_count_exact_match": frame_match, "dup_frame_delta": float(dup_d), "fps_preserved": float(fps),
        "edge_ret_mean": round(float(ed.mean()), 5), "edge_ret_min": round(float(ed.min()), 5), "text_edge_ret_mean": round(float(ted.mean()), 5),
        "text_edge_ret_min": round(float(ted.min()), 5), "chroma_edge_ret_min": round(float(ced.min()), 5),
        "laplacian_ratio_mean": round(float(col("laplacian_var_ratio").mean()), 5), "laplacian_ratio_min": round(float(col("laplacian_var_ratio").min()), 5),
        "iframe_vs_pframe_edge_drop": round(float(ed[i_idx].mean() - ed[p_idx].min()), 5), "fft_hf_oct2_mean_db": round(float(col("fft_oct2_hmid_db").mean()), 3),
        "fft_hf_oct3_nyq_mean_db": round(float(col("fft_oct3_nyq_db").mean()), 3), "fft_hf_oct3_nyq_min_db": round(float(col("fft_oct3_nyq_db").min()), 3),
        "blockiness_8x8_max": round(float(col("blockiness_8x8_delta").max()), 5), "blockiness_16x16_max": round(float(col("blockiness_16x16_delta").max()), 5),
        "checkerboard_2x2_max_db": round(float(col("checkerboard_2x2_db").max()), 3), "mosquito_ringing_max": round(float(col("edge_ringing_overshoot").max()), 4),
        "smooth_banding_p99_max": round(float(col("smooth_banding_p99").max()), 4), "border_16px_psnr_min": round(float(col("border_16px_psnr").min()), 3),
        "text_fringe_chroma_max": round(float(col("text_fringe_chroma_bleed").max()), 4), "high_detail_tile_psnr_min": round(float(col("high_detail_tile_psnr").min()), 3),
        "res_exact_match": float(col("res_exact_match").min()),
        "av_has_audio": av_has, "av_audio_kbps": round(av_kbps, 2), "av_audio_w1s_sc": round(av_w1s, 5), "av_audio_hiss_max_db": round(av_hiss, 3),
        "av_audio_sisdr_min_db": round(av_sdr, 3), "av_audio_chroma_min": round(av_ch, 5), "av_audio_pan_err_max_db": round(av_pan, 4),
        "av_audio_air_db": round(av_air, 3), "av_duration_match_ms": round(av_dur_ms, 2), "av_sync_offset_ms": round(av_sync_ms, 2),
        "total_kbps": round(tot_kbps, 2), "video_only_kbps": round(max(0.0, tot_kbps - av_kbps), 2), "compressed_bytes": float(compressed_bytes), "orig_bytes": float(orig_bytes),
        "ratio_vs_orig": round(float(orig_bytes / max(1, compressed_bytes)), 3) if compressed_bytes else 0.0,
        "ratio_vs_raw_yuv420": round(float((n * h * w * 1.5) / max(1, compressed_bytes)), 3) if compressed_bytes else 0.0,
        "enc_ms": round(float(enc_ms), 2), "dec_ms": round(float(dec_ms), 2),
        "enc_fps": round(float(n / max(enc_ms / 1000, 1e-6)), 2) if enc_ms > 0 else 0.0, "dec_fps": round(float(n / max(dec_ms / 1000, 1e-6)), 2) if dec_ms > 0 else 0.0,
        "n_frames": float(n), "bpp_per_frame": round(float(compressed_bytes * 8.0 / max(1, n * h * w)), 5) if compressed_bytes else 0.0,
    }
    fails = [x for x in (
        f"kfDrop={m['issue167_kf_drop_db']:.1f}dB" if m["issue167_kf_drop_db"] > 3.5 else "",
        f"boil={m['static_bg_boil_255']:.2f}" if m["static_bg_boil_255"] > 2.5 else "",
        f"textEdge={m['text_edge_ret_min']:.3f}" if m["text_edge_ret_min"] < 0.78 else "",
        f"luma={m['luma_bias_max_abs_255']:.2f}" if m["luma_bias_max_abs_255"] > 1.2 else "",
        f"flicker={m['temporal_fft_hf_flicker_db']:+.1f}dB" if m["temporal_fft_hf_flicker_db"] > 4.0 else "",
        f"avHiss={m['av_audio_hiss_max_db']:+.1f}dB" if (av_has and m["av_audio_hiss_max_db"] > 2.5) else "",
    ) if x]
    return {"modality": "video", "n_metrics": len(m), "metrics": m, "passed": len(fails) == 0, "fails": fails}
