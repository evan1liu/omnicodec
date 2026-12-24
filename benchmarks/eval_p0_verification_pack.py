"""P0 Verification Pack: Exact pg64_fp32 Video BD-Rates + Shipped OVY5 (PGV5) & PG01 Microbench."""
from __future__ import annotations

import gc, json, math, os, platform, struct, subprocess, sys, time, zlib
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("MKL_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
REPO_ROOT = Path(__file__).resolve().parents[1]
[sys.path.append(_p) for _p in [str(REPO_ROOT), *(str(s) for s in sorted((REPO_ROOT / ".venv/lib").glob("python*/site-packages")))] if _p not in sys.path]

import constriction, numpy as np, torch
from benchmarks.eval_video_fullrigor_baselines import MSPECS, read_yuv_bt709_rgb_u8
from benchmarks.eval_xhe_aac_mac import load_eval_stocks_30
from benchmarks.standard_rd_benchmarks import CACHE_ROOT, OUT_DIR, bd_rate_pchip_checked
from omnicodec.neural.audio_v7_codec import DAC_SR, EDGE_PAD_44K, OUT_SR, OmniAudioV7Codec, _resample_audio, compute_adaptive_ms_depths, find_audio_v7_checkpoints
from omnicodec.neural.audio_v7_prior import CHUNK_FRAMES, PASS_SCHEDULE, PG_MAGIC, TOTAL_BOOKS, VOCAB_SIZE
from omnicodec.neural.video_dcvc_uf import DCVC_MAX_Z_SYM, HT_FRAME_DELAY, OmniVideoDCVCUF, pad_to_multiple_replicate, rgb_to_ycbcr
from omnicodec.neural.video_rans import (
    PGV5_GROUP_SIZE, PGV5_HDR_FMT, PGV5_HDR_SIZE, PGV5_MARGIN, PGV5_NUM_BINS,
    decode_zd_video_y, decode_zd_video_y_v5, encode_zd_video_y_v4, encode_zd_video_y_v5, pgv5_quantize_encode,
)

MIN_OV = 0.05


def _bd_pair(ref_c: list[dict[str, Any]], test_c: list[dict[str, Any]]) -> tuple[dict[str, float | None], dict[str, Any]]:
    fl, dt = {}, {}
    for mk, lib in MSPECS:
        bv, os_, of_ = bd_rate_pchip_checked([float(x["bpp"]) for x in ref_c], [float(x[mk]) for x in ref_c], [float(x["bpp"]) for x in test_c], [float(x[mk]) for x in test_c], lower_is_better=lib, min_overlap_frac=MIN_OV)
        fl[mk], dt[mk] = bv, {"bd_rate_pct": bv, "overlap_span": os_, "overlap_frac": of_}
    return fl, dt


def build_video_pg64_bdrates() -> dict[str, Any]:
    src = json.loads((OUT_DIR / "video_fullrigor_vvc_medium_neural.json").read_text(encoding="utf-8"))
    uvg, pc_uvg = src["datasets"]["uvg_7x1080p"], src["part_c_quantized_scale_gauss_rans_audit"]["uvg_7x1080p"]
    pc_q = {int(r["qp"]): r for r in pc_uvg["by_qp"]}
    curves: dict[str, list[dict[str, Any]]] = {k: list(v) for k, v in uvg["curves"].items()}
    tr_scale, mbps_k = 1413.0 / 1828.0, 1920.0 * 1080.0 * 30.0 / 1e6
    v54_pg64, v54_ovy5, sk_pg64, sk_pg64_add, sk_ovy5, audit = [], [], [], [], [], []
    for pt4, ptg, sk4, skg in zip(curves["omni_video_v54"], curves["omni_video_v54_gauss_rans"], curves["stock_dcvc_uf_htl_omni_kf"], curves["stock_dcvc_uf_htl_omni_kf_gauss_rans"]):
        qp = int(pt4["qp"]); pc = pc_q[qp]
        v4b, g128b, sp64, trp = float(pc["v4_bpp"]), float(pc["g128_bpp"]), float(pc["pg64_fp32_save_pct"]), float(pc["pg64_fp32_tr_pct"])
        p64b = v4b * (1.0 - sp64 / 100.0); tr256 = p64b * (trp / 100.0); o5b = (p64b - tr256) + tr256 * tr_scale
        r_pg, r_o5, skgb = p64b / g128b, o5b / g128b, float(skg["bpp"])
        v54_pg64.append({**pt4, "bpp": round(p64b, 6), "mbps_30fps": round(p64b * mbps_k, 4)})
        v54_ovy5.append({**pt4, "bpp": round(o5b, 6), "mbps_30fps": round(o5b * mbps_k, 4)})
        sk_pg64.append({**skg, "bpp": round(skgb * r_pg, 6), "mbps_30fps": round(skgb * r_pg * mbps_k, 4)})
        sk_pg64_add.append({**skg, "bpp": round(skgb + (p64b - g128b), 6), "mbps_30fps": round((skgb + (p64b - g128b)) * mbps_k, 4)})
        sk_ovy5.append({**skg, "bpp": round(skgb * r_o5, 6), "mbps_30fps": round(skgb * r_o5 * mbps_k, 4)})
        audit.append({"qp": qp, "v4_bpp": v4b, "g128_bpp": g128b, "pg64_fp32_bpp": round(p64b, 6), "pg64_fp32_save_pct": sp64, "pg64_fp32_tr_pct": trp, "ovy5_gs512_est_bpp": round(o5b, 6), "ovy5_gs512_est_save_pct": round((1.0 - o5b / v4b) * 100.0, 2), "pg64_over_g128_ratio": round(r_pg, 5), "stock_kf_g128_bpp": skgb, "stock_kf_pg64_bpp_ratio": round(skgb * r_pg, 6), "stock_kf_pg64_bpp_add": round(skgb + (p64b - g128b), 6)})
    curves.update({"omni_video_v54_pg64_fp32": v54_pg64, "omni_video_v54_shipped_ovy5_gs512_est": v54_ovy5, "stock_dcvc_uf_htl_omni_kf_pg64": sk_pg64, "stock_dcvc_uf_htl_omni_kf_pg64_additive_check": sk_pg64_add, "stock_dcvc_uf_htl_omni_kf_ovy5_est": sk_ovy5})
    anchors = ["vvc_medium_low_delay", "vvc_medium_random_access", "dcvc_rt_cvpr2025", "stock_dcvc_uf_htl_native_intra", "stock_dcvc_uf_htl_native_intra_v4rans", "stock_dcvc_uf_htl_omni_kf", "stock_dcvc_uf_htl_omni_kf_gauss_rans", "stock_dcvc_uf_htl_omni_kf_pg64", "stock_dcvc_uf_htl_omni_kf_pg64_additive_check", "svt_av1_ld", "svt_av1_ra", "x265_medium", "omni_video_v54", "omni_video_v54_gauss_rans"]
    pairs = [(f"omni_v54_pg64_fp32_vs_{r}", r, "omni_video_v54_pg64_fp32") for r in anchors] + [
        (f"omni_v54_shipped_ovy5_est_vs_{r}", r, "omni_video_v54_shipped_ovy5_gs512_est") for r in ("vvc_medium_low_delay", "vvc_medium_random_access", "dcvc_rt_cvpr2025", "stock_dcvc_uf_htl_native_intra", "stock_dcvc_uf_htl_omni_kf_gauss_rans", "stock_dcvc_uf_htl_omni_kf_ovy5_est", "svt_av1_ld", "svt_av1_ra", "x265_medium", "omni_video_v54", "omni_video_v54_pg64_fp32")
    ] + [("omni_v54_g128_vs_stock_dcvc_uf_htl_omni_kf_gauss_rans", "stock_dcvc_uf_htl_omni_kf_gauss_rans", "omni_video_v54_gauss_rans"), ("omni_v54_v4_vs_stock_dcvc_uf_htl_omni_kf", "stock_dcvc_uf_htl_omni_kf", "omni_video_v54"), ("omni_v54_g128_vs_vvc_medium_low_delay", "vvc_medium_low_delay", "omni_video_v54_gauss_rans"), ("omni_v54_g128_vs_dcvc_rt_cvpr2025", "dcvc_rt_cvpr2025", "omni_video_v54_gauss_rans"), ("omni_v54_g128_vs_stock_dcvc_uf_htl_native_intra", "stock_dcvc_uf_htl_native_intra", "omni_video_v54_gauss_rans")]
    bd_fl, bd_dt = {}, {}
    for pn, rk, tk in pairs: bd_fl[pn], bd_dt[pn] = _bd_pair(curves[rk], curves[tk])
    mcl = src["datasets"]["mcl_jcv_2x1080p_strict_unseen"]; mc = {k: list(v) for k, v in mcl["curves"].items()}
    mcl_p64 = [{**pg, "bpp": round(float(pg["bpp"]) * ((float(pc_q[int(p4["qp"])]["v4_bpp"]) * (1.0 - float(pc_q[int(p4["qp"])]["pg64_fp32_save_pct"]) / 100.0)) / float(pc_q[int(p4["qp"])]["g128_bpp"])), 6)} for p4, pg in zip(mc["omni_video_v54"], mc["omni_video_v54_gauss_rans"])]
    mcl_bd, mcl_dt = {}, {}
    for rk in ("vvc_medium_low_delay", "vvc_medium_random_access", "stock_dcvc_uf_htl_native_intra", "omni_video_v54"):
        mcl_bd[f"omni_v54_pg64_est_vs_{rk}"], mcl_dt[f"omni_v54_pg64_est_vs_{rk}"] = _bd_pair(mc[rk], mcl_p64)
        mcl_bd[f"omni_v54_g128_vs_{rk}"], mcl_dt[f"omni_v54_g128_vs_{rk}"] = _bd_pair(mc[rk], mc["omni_video_v54_gauss_rans"])
    print("\n=== UVG 7x1080p pg64_fp32 & Matched-KF BD-Rates ===", flush=True)
    for k in ("omni_v54_pg64_fp32_vs_vvc_medium_low_delay", "omni_v54_pg64_fp32_vs_vvc_medium_random_access", "omni_v54_pg64_fp32_vs_dcvc_rt_cvpr2025", "omni_v54_pg64_fp32_vs_stock_dcvc_uf_htl_native_intra", "omni_v54_pg64_fp32_vs_stock_dcvc_uf_htl_omni_kf_gauss_rans", "omni_v54_pg64_fp32_vs_stock_dcvc_uf_htl_omni_kf_pg64", "omni_v54_pg64_fp32_vs_stock_dcvc_uf_htl_omni_kf_pg64_additive_check", "omni_v54_pg64_fp32_vs_svt_av1_ld", "omni_v54_pg64_fp32_vs_svt_av1_ra", "omni_v54_pg64_fp32_vs_x265_medium", "omni_v54_g128_vs_stock_dcvc_uf_htl_omni_kf_gauss_rans", "omni_v54_shipped_ovy5_est_vs_vvc_medium_low_delay", "omni_v54_shipped_ovy5_est_vs_dcvc_rt_cvpr2025", "omni_v54_shipped_ovy5_est_vs_stock_dcvc_uf_htl_native_intra", "omni_v54_shipped_ovy5_est_vs_stock_dcvc_uf_htl_omni_kf_ovy5_est"):
        print(f"  {k:64s}: {bd_fl[k]}", flush=True)
    return {"benchmark": "video_pg64_fp32_and_matched_kf_bdrates_2026", "source_json": "benchmarks/results_standard_2026/video_fullrigor_vvc_medium_neural.json", "bd_rate_policy": {"method": "pareto_monotone_pchip", "min_overlap_frac": MIN_OV},
            "trailer_scaling_formula": {"pg64_fp32_exact": "v4_bpp * (1 - pg64_fp32_save_pct / 100)", "shipped_ovy5_gs512_est": "non_trailer_bpp + trailer_bpp_gs256 * (1413 / 1828)", "trailer_scale_ratio": round(tr_scale, 6), "mean_pg64_fp32_save_pct": pc_uvg["mean_pg64_fp32_save_pct"], "mean_ovy5_gs512_est_save_pct": round(float(np.mean([r["ovy5_gs512_est_save_pct"] for r in audit])), 2)},
            "uvg_7x1080p": {"per_qp_rate_audit": audit, "curves_derived": {k: curves[k] for k in ("omni_video_v54_pg64_fp32", "omni_video_v54_shipped_ovy5_gs512_est", "stock_dcvc_uf_htl_omni_kf_pg64", "stock_dcvc_uf_htl_omni_kf_pg64_additive_check", "stock_dcvc_uf_htl_omni_kf_ovy5_est")}, "bd_rate_pct": bd_fl, "bd_rate_detailed": bd_dt},
            "mcl_jcv_2x1080p_strict_unseen": {"note": "Part C ran pg64_fp32 on UVG only; MCL-JCV pg64 uses per-QP UVG pg64/g128 ratio estimate alongside exact MCL-JCV g128 and v4.", "bd_rate_pct": mcl_bd, "bd_rate_detailed": mcl_dt}}


def _read_mp4_rgb(p: Path, w: int, h: int, n: int) -> np.ndarray:
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(p), "-frames:v", str(n), "-vf", f"scale={w}:{h}:flags=lanczos", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    return np.frombuffer(raw, dtype=np.uint8).reshape(n, h, w, 3).copy()


def _ovy5_hdr(yb: bytes) -> dict[str, Any]:
    mg, nb, nsf, gs, me6, nel, phl, ovc, ovl = struct.unpack_from(PGV5_HDR_FMT, yb, 0); assert mg == b"OVY5"
    tb = PGV5_HDR_SIZE + phl + ovl
    return {"num_bins": int(nb), "n_steps": int(nsf & 15), "group_size": int(gs), "margin": round(me6 / 1e6, 6), "n_elements": int(nel), "ph_z_bytes": int(phl), "ov_count": int(ovc), "ov_z_bytes": int(ovl), "trailer_bytes": int(tb), "rans_bytes": int(len(yb) - tb), "total_y_bytes": int(len(yb))}


@torch.no_grad()
def bench_shipped_ovy5_video() -> dict[str, Any]:
    dev = torch.device("cpu"); model = OmniVideoDCVCUF.load_checkpoint(REPO_ROOT / "models/omni_video_dcvc_uf.pt", device=dev).eval()
    vid_p = REPO_ROOT / "demo_stocks/video/02_nature_action.mp4"; fr = _read_mp4_rgb(vid_p, 320, 192, 17)
    kf = torch.from_numpy(fr[0].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    chunks = [[torch.from_numpy(fr[1 + ci * 8 + i].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) for i in range(8)] for ci in range(2)]
    print(f"\n=== Shipped OVY5 (gs={PGV5_GROUP_SIZE}) vs v4 on 02_nature_action.mp4 (320x192, 17f) ===", flush=True)
    rows = []
    for qp in (24, 36, 48):
        model.set_keyframe_rgb(kf); t0 = time.perf_counter(); b5, er5 = [], []
        for ch in chunks: bl, r = model.compress_chunk(ch, qp=qp, return_recon=True, rans_version="v5"); b5.append(bl); er5.extend(r)
        t5e = time.perf_counter() - t0; model.set_keyframe_rgb(kf); t0 = time.perf_counter(); dr5 = [f for bl in b5 for f in model.decompress_chunk(bl)]; t5d = time.perf_counter() - t0
        model.set_keyframe_rgb(kf); t0 = time.perf_counter(); b4 = [model.compress_chunk(ch, qp=qp, return_recon=False, rans_version="v4")[0] for ch in chunks]; t4e = time.perf_counter() - t0
        model.set_keyframe_rgb(kf); t0 = time.perf_counter(); dr4 = [f for bl in b4 for f in model.decompress_chunk(bl)]; t4d = time.perf_counter() - t0
        d_ed = max(float((a - b).abs().max().item()) for a, b in zip(er5, dr5)); d_54 = max(float((a - b).abs().max().item()) for a, b in zip(dr5, dr4))
        zb = y5b = y4b = trb = ovc = 0
        for u5, u4 in zip(b5, b4):
            _, _, _, zl5, yl5 = struct.unpack(">HHBII", u5[:13]); _, _, _, zl4, yl4 = struct.unpack(">HHBII", u4[:13]); assert zl5 == zl4
            hi = _ovy5_hdr(u5[13 + zl5 : 13 + zl5 + yl5]); zb += zl5; y5b += yl5; y4b += yl4; trb += hi["trailer_bytes"]; ovc += hi["ov_count"]
        c5, c4 = sum(len(x) for x in b5), sum(len(x) for x in b4)
        row = {"qp": qp, "v4_p_chunks_bytes": c4, "v5_ovy5_p_chunks_bytes": c5, "z_bytes": zb, "v4_y_bytes": y4b, "v5_ovy5_y_bytes": y5b, "v5_trailer_bytes": trb, "v5_trailer_pct_of_y": round(trb / max(1, y5b) * 100.0, 3), "v5_overrides": ovc, "y_save_pct": round((1.0 - y5b / max(1, y4b)) * 100.0, 2), "p_chunk_save_pct": round((1.0 - c5 / max(1, c4)) * 100.0, 2), "max_abs_diff_v5_enc_vs_dec": d_ed, "max_abs_diff_v5_vs_v4_dec": d_54, "bit_exact_zero_drift": bool(d_ed == 0.0 and d_54 == 0.0), "v5_enc_s": round(t5e, 3), "v5_dec_s": round(t5d, 3), "v4_enc_s": round(t4e, 3), "v4_dec_s": round(t4d, 3)}
        rows.append(row); print(f"  [QP={qp}] v4={c4}B -> OVY5={c5}B (p_save={row['p_chunk_save_pct']:+.2f}%, y_save={row['y_save_pct']:+.2f}%, tr={trb}B, ov={ovc}, diff={d_ed}/{d_54})", flush=True)

    print("\n=== 1080p (2,088,960 elems) Real OVY5 Latency, Trailer & Drift Check ===", flush=True)
    uvg_b = CACHE_ROOT / "uvg_1080p/Beauty_1920x1080_49f.yuv"
    fr1080, src1080 = (read_yuv_bt709_rgb_u8(uvg_b, 1920, 1080, 9), "UVG Beauty_1920x1080 (frames 0..8, BT.709, QP=36)") if uvg_b.exists() else (_read_mp4_rgb(vid_p, 1920, 1080, 9), "02_nature_action 1920x1080 (frames 0..8, QP=36)")
    model.set_keyframe_rgb(torch.from_numpy(fr1080[0].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0))
    x1080 = torch.cat([rgb_to_ycbcr(pad_to_multiple_replicate(torch.from_numpy(fr1080[1 + i].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0), 64)[0]) - 0.5 for i in range(HT_FRAME_DELAY)], dim=1)
    with model._deterministic_fp32_ctx():
        model._apply_feature_adaptor(); y10 = model.encoder(x1080, model.ctx, model._idx_qp(model.q_encoder, 36))
        z10 = torch.round(model.hyper_encoder(y10).float()).clamp(-DCVC_MAX_Z_SYM, DCVC_MAX_Z_SYM)
        _, rt10, ps10, sc10 = model._encode_prior_4x_fp32(y10, z10, model._idx_qp(model.q_feature, 36).float(), collect_v5=True)
    model.clear_dpb(); syms4, scales4, r8 = ps10[0], sc10[0], rt10[0].to(torch.int8).cpu().numpy()
    nel = int(sum(a.size for a in syms4)); assert nel == 2_088_960
    gt = np.concatenate([a.astype(np.int32).ravel() for a in syms4]); rng = np.random.default_rng(2026); lspan = math.log(16.0) - math.log(0.11)
    pert_s = [np.clip(s.astype(np.float64) * np.exp(rng.uniform(-5e-4, 5e-4, size=s.shape) * (lspan / 63.0)), 0.11, 16.0).astype(np.float32) for s in scales4]
    by_gs: dict[str, Any] = {}
    for gs in (512, 256):
        y5b = encode_zd_video_y_v5(syms4, scales4, group_size=gs)
        em = int((decode_zd_video_y_v5(y5b, scales4, dtype=np.int32) != gt).sum())
        pm = int((decode_zd_video_y_v5(y5b, pert_s, dtype=np.int32) != gt).sum())
        et, dt = [], []
        for _ in range(5):
            t0 = time.perf_counter(); y5b = encode_zd_video_y_v5(syms4, scales4, group_size=gs); et.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter(); _ = decode_zd_video_y_v5(y5b, scales4, dtype=np.float32); dt.append((time.perf_counter() - t0) * 1e3)
        _, phu, _, _ = pgv5_quantize_encode(np.concatenate([s.ravel() for s in scales4]), group_size=gs)
        by_gs[f"gs_{gs}"] = {**_ovy5_hdr(y5b), "n_groups": int(phu.size), "zero_phase_pct": round(float((phu == 0).mean() * 100.0), 2), "exact_mismatches": em, "fp32_perturbation_du5e4_mismatches": pm, "encode_ms_median": round(float(np.median(et)), 2), "encode_ms_mean": round(float(np.mean(et)), 2), "decode_ms_median": round(float(np.median(dt)), 2), "decode_ms_mean": round(float(np.mean(dt)), 2)}
    y4b = encode_zd_video_y_v4(r8); v4e, v4d = [], []
    for _ in range(5):
        t0 = time.perf_counter(); y4b = encode_zd_video_y_v4(r8); v4e.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); _ = decode_zd_video_y(y4b, r8.shape[1], r8.shape[2], model._qg_model); v4d.append((time.perf_counter() - t0) * 1e3)
    g5, g2 = by_gs["gs_512"], by_gs["gs_256"]
    print(f"  [1080p QP=36 2,088,960 elems] v4_y={len(y4b)}B -> OVY5(gs=512)={g5['total_y_bytes']}B (tr={g5['trailer_bytes']}B, ov={g5['ov_count']}, zp={g5['zero_phase_pct']}%, enc={g5['encode_ms_median']}ms, dec={g5['decode_ms_median']}ms, mis={g5['exact_mismatches']}/{g5['fp32_perturbation_du5e4_mismatches']}) | gs=256 tr={g2['trailer_bytes']}B (ratio={g5['trailer_bytes']/max(1,g2['trailer_bytes']):.4f})", flush=True)
    del model; gc.collect()
    return {"shipped_ovy5_params": {"num_bins": PGV5_NUM_BINS, "group_size": PGV5_GROUP_SIZE, "margin": PGV5_MARGIN, "header_bytes": PGV5_HDR_SIZE},
            "demo_clip_02_nature_action_320x192_17f": {"clip": "demo_stocks/video/02_nature_action.mp4", "resolution": "320x192", "n_frames": 17, "n_p_chunks": 2, "by_qp": rows, "mean_y_save_pct": round(float(np.mean([r["y_save_pct"] for r in rows])), 2), "mean_p_chunk_save_pct": round(float(np.mean([r["p_chunk_save_pct"] for r in rows])), 2), "all_zero_drift": all(r["bit_exact_zero_drift"] for r in rows)},
            "full_hd_1080p_chunk_2088960_elems": {"source": src1080, "qp": 36, "n_elements": nel, "v4_y_bytes": len(y4b), "v4_encode_ms_median": round(float(np.median(v4e)), 2), "v4_decode_ms_median": round(float(np.median(v4d)), 2), "ovy5_gs512_vs_v4_y_save_pct": round((1.0 - g5["total_y_bytes"] / max(1, len(y4b))) * 100.0, 2), "ovy5_gs512_vs_gs256_trailer_ratio": round(g5["trailer_bytes"] / max(1, g2["trailer_bytes"]), 4), "by_group_size": by_gs}}


@torch.no_grad()
def bench_pg01_audio() -> dict[str, Any]:
    print("\n=== PG01 Audio Exact Bitrate Overhead vs Unguarded FP64 Softmax rANS (Set B N=30) ===", flush=True)
    dev_d = torch.device("mps" if torch.backends.mps.is_available() else "cpu"); pp, _ = find_audio_v7_checkpoints()
    v7 = OmniAudioV7Codec(device=dev_d, prior_ckpt=pp, flow_ckpt=None); assert v7.prior is not None
    prior = v7.prior.to(device="cpu", dtype=torch.float32).eval(); clips = load_eval_stocks_30()
    t0 = time.perf_counter(); prep = []
    for c in clips:
        w = c["wav"]; n48 = int(w.shape[1]); x44 = _resample_audio(torch.from_numpy(w), OUT_SR, DAC_SR); m, s = 0.5 * (x44[0:1] + x44[1:2]), 0.5 * (x44[0:1] - x44[1:2])
        c18 = torch.cat([v7._encode_mono_padded(m), v7._encode_mono_padded(s)], 0).numpy().astype(np.int64)
        prep.append((n48, np.pad(m[0].numpy(), (EDGE_PAD_44K, EDGE_PAD_44K), mode="edge"), np.pad(s[0].numpy(), (EDGE_PAD_44K, EDGE_PAD_44K), mode="edge"), c18))
    print(f"  [DAC pre-encoded 30 Set B clips in {time.perf_counter()-t0:.1f}s]", flush=True)
    fam, rng, rows = constriction.stream.model.Categorical(perfect=False), np.random.default_rng(2026), []
    for q in (8, 16, 32, 55):
        tq = time.perf_counter(); s_pg = s_pgr = s_pgt = s_hdr = s_un = s_unr = nsym = emis = pmis = 0; sh_b = 0.0; kp_pg, kp_un = [], []
        for n48, pm, ps, c18 in prep:
            dur = n48 / float(OUT_SR); tf = int(c18.shape[1]); nqm, nqs = compute_adaptive_ms_depths(pm, ps, tf, quality=q, adaptive=True, psycho_jnd=True)
            mf = prior.build_active_mask(nqm, nqs); cl = np.where(mf, c18, VOCAB_SIZE).astype(np.int64); nc = max(1, (tf + CHUNK_FRAMES - 1) // CHUNK_FRAMES); tp = nc * CHUNK_FRAMES
            ct = torch.from_numpy(np.pad(cl, ((0, 0), (0, tp - tf)), constant_values=VOCAB_SIZE).reshape(TOTAL_BOOKS, nc, CHUNK_FRAMES).transpose(1, 0, 2))
            mt = torch.from_numpy(np.pad(mf, ((0, 0), (0, tp - tf)), constant_values=False).reshape(TOTAL_BOOKS, nc, CHUNK_FRAMES).transpose(1, 0, 2))
            spg, sun, phs, lgs = [], [], [], []
            for pi, (bks, par) in enumerate(PASS_SCHEDULE):
                lmap, sl = prior._forward_pass_batched(prior._context_for_pass(ct, pi), pi, torch.device("cpu")), prior._parity_slice(par)
                for b in bks:
                    lg, tgt, msk = lmap[b][:, sl], ct[:, b, sl], mt[:, b, sl]
                    if not bool(msk.any()): continue
                    lnp, sy = lg[msk].float().cpu().numpy(), tgt[msk].numpy().astype(np.int32); sm = prior._softmax64(lnp)
                    sh_b += float(-np.sum(np.log2(np.maximum(sm[np.arange(len(sy)), sy], 1e-12))) / 8.0)
                    pu = np.maximum(sm, 1e-7); pu /= pu.sum(-1, keepdims=True); sun.append((sy, np.ascontiguousarray(pu, np.float64)))
                    ph = prior._find_guard_phases(sm); phs.append(ph); spg.append((sy, prior._logits_to_pg_pmfs(lnp, ph))); lgs.append((lnp, ph, sy)); nsym += int(sy.size)
            cpg, cun = constriction.stream.stack.AnsCoder(), constriction.stream.stack.AnsCoder()
            for sy, pf in reversed(spg): cpg.encode_reverse(sy, fam, pf)
            for sy, pf in reversed(sun): cun.encode_reverse(sy, fam, pf)
            pgr, unr = cpg.get_compressed().tobytes(), cun.get_compressed().tobytes()
            dpk, ppk = zlib.compress(np.stack([nqm, nqs], 0).tobytes(), 9), zlib.compress(np.concatenate(phs).tobytes() if phs else b"", 9)
            fh, pt_l = 17 + 12 + len(dpk), 8 + len(ppk); pgt, unt = fh + len(pgr) + pt_l, fh + len(unr)
            dc, dnqm, dnqs = prior.decompress_codes(struct.pack("<III", tf, len(dpk), len(pgr)) + dpk + pgr + PG_MAGIC + struct.pack("<I", len(ppk)) + ppk, torch.device("cpu"))
            emis += int((dc[mf] != c18[mf]).sum()); assert np.array_equal(dnqm, nqm) and np.array_equal(dnqs, nqs)
            dpt = constriction.stream.stack.AnsCoder(np.frombuffer(pgr, dtype=np.uint32).copy())
            for lnp, ph, sy in lgs: pmis += int((dpt.decode(fam, prior._logits_to_pg_pmfs(lnp + rng.uniform(-1e-4, 1e-4, size=lnp.shape).astype(np.float32), ph)).astype(np.int32) != sy).sum())
            s_pg += pgt; s_pgr += len(pgr); s_pgt += pt_l; s_hdr += fh; s_un += unt; s_unr += len(unr); kp_pg.append(pgt * 8.0 / dur / 1e3); kp_un.append(unt * 8.0 / dur / 1e3)
        r = {"quality": q, "n_clips": len(clips), "n_active_symbols": nsym, "unguarded_fp64_mean_kbps": round(float(np.mean(kp_un)), 4), "pg01_shipped_mean_kbps": round(float(np.mean(kp_pg)), 4), "delta_kbps": round(float(np.mean(kp_pg) - np.mean(kp_un)), 4), "unguarded_total_bytes": s_un, "pg01_total_bytes": s_pg, "fixed_hdr_and_depth_bytes": s_hdr, "unguarded_rans_bytes": s_unr, "pg01_rans_bytes": s_pgr, "pg01_phase_trailer_bytes": s_pgt, "shannon_lower_bound_rans_bytes": round(sh_b, 1), "unguarded_rans_vs_shannon_pct": round((s_unr / max(1.0, sh_b) - 1.0) * 100.0, 3), "tail_collapsing_rans_only_penalty_pct": round((s_pgr / max(1, s_unr) - 1.0) * 100.0, 3), "tail_collapsing_of_total_pct": round((s_pgr - s_unr) / max(1, s_un) * 100.0, 3), "phase_trailer_of_total_pct": round(s_pgt / max(1, s_un) * 100.0, 3), "total_pg01_overhead_pct": round((s_pg / max(1, s_un) - 1.0) * 100.0, 3), "exact_mismatches": emis, "fp32_logit_noise_1e4_mismatches": pmis, "elapsed_s": round(time.perf_counter() - tq, 1)}
        rows.append(r); print(f"  [PG01 q={q:2d}] unguarded={r['unguarded_fp64_mean_kbps']:.3f} -> PG01={r['pg01_shipped_mean_kbps']:.3f} kbps (tot={r['total_pg01_overhead_pct']:+.2f}% = tail {r['tail_collapsing_of_total_pct']:+.2f}% + tr {r['phase_trailer_of_total_pct']:+.2f}%, rans_tail={r['tail_collapsing_rans_only_penalty_pct']:+.2f}%, mis={emis}/{pmis}) [{r['elapsed_s']}s]", flush=True)
    del v7, prior; gc.collect()
    return {"dataset": "held_out_eval30_set_b_48khz_stereo (N=30)", "pg01_params": {"PG_SCALE": 256, "PG_GROUP": 4, "PG_REL_MARGIN": 1.5e-4, "PG_ABS_MARGIN": 5e-5}, "by_quality": rows,
            "mean_total_pg01_overhead_pct": round(float(np.mean([x["total_pg01_overhead_pct"] for x in rows])), 3), "mean_tail_collapsing_of_total_pct": round(float(np.mean([x["tail_collapsing_of_total_pct"] for x in rows])), 3),
            "mean_phase_trailer_of_total_pct": round(float(np.mean([x["phase_trailer_of_total_pct"] for x in rows])), 3), "mean_tail_collapsing_rans_only_penalty_pct": round(float(np.mean([x["tail_collapsing_rans_only_penalty_pct"] for x in rows])), 3),
            "total_symbols_verified": int(sum(x["n_active_symbols"] for x in rows)), "total_exact_mismatches": int(sum(x["exact_mismatches"] for x in rows)), "total_fp32_noise_1e4_mismatches": int(sum(x["fp32_logit_noise_1e4_mismatches"] for x in rows))}


def main() -> None:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2"))); t0 = time.perf_counter(); OUT_DIR.mkdir(parents=True, exist_ok=True)
    vpg = build_video_pg64_bdrates(); p1 = OUT_DIR / "video_pg64_bdrates.json"; p1.write_text(json.dumps(vpg, separators=(",", ":")), encoding="utf-8"); print(f"\n>>> SAVED {p1} ({p1.stat().st_size} bytes)", flush=True)
    micro = {"benchmark": "pgv5_ovy5_and_pg01_verified_microbench_2026", "platform": f"{platform.system()}-{platform.machine()}", "omp_threads": int(os.environ.get("OMP_NUM_THREADS", "2")), "video_ovy5_pgv5": bench_shipped_ovy5_video(), "audio_pg01": bench_pg01_audio(), "total_elapsed_s": round(time.perf_counter() - t0, 1)}
    p2 = OUT_DIR / "pgv5_pg01_verified_microbench.json"; p2.write_text(json.dumps(micro, separators=(",", ":")), encoding="utf-8"); print(f">>> SAVED {p2} ({p2.stat().st_size} bytes, {micro['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
