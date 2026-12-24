"""Job 4: Exact Shipped OVY5 (gs=512, b34c0a0) End-to-End UVG 7x1080p BD-Rates & CUDA->CPU Verification."""
from __future__ import annotations

import gc, json, math, struct, sys, time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/workspace/omnicodec") if Path("/workspace/omnicodec/omnicodec").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import constriction, numpy as np, torch
import benchmarks.eval_video_uvg_mcl as _uvm
from benchmarks.eval_video_fullrigor_baselines import FullRigorVideoScorer, H as VH, MSPECS as VMS, QPS_5, SKEYS as VSK, W as VW, _gauss_rans, read_yuv_bt709_rgb_u8
from benchmarks.standard_rd_benchmarks import bd_rate_pchip_checked
from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
from omnicodec.neural.video_dcvc_uf import (
    DCVC_MAX_Z_SYM, DCVC_SCALE_MAX, DCVC_SCALE_MIN, DCVC_SCALE_TABLE, HT_CH_Y, HT_FRAME_DELAY,
    OmniVideoDCVCUF, pad_to_multiple_replicate, quantize_dcvc_scales_indices_gpu, rgb_to_ycbcr, ycbcr_to_rgb,
)
from omnicodec.neural.video_rans import (
    PGV5_GROUP_SIZE, PGV5_HDR_FMT, PGV5_HDR_SIZE, PGV5_MARGIN, PGV5_NUM_BINS,
    VideoV5YDecoder, encode_zd_video_y_v4, encode_zd_video_y_v5, pgv5_quantize_encode,
)


def _to_u(s: np.ndarray, L: int) -> np.ndarray:
    lm = math.log(DCVC_SCALE_MIN)
    return ((np.log(np.clip(np.asarray(s, np.float64), DCVC_SCALE_MIN, DCVC_SCALE_MAX)) - lm) / (math.log(DCVC_SCALE_MAX) - lm)) * float(L - 1)


@torch.no_grad()
def run_job4_uvg_ovy5(out_json: Path, wdir: Path, mdir: Path, anchor_json: Path) -> Path:
    if out_json.exists() and out_json.stat().st_size > 1000:
        print(f">>> JOB 4 ALREADY COMPLETE: {out_json}", flush=True)
        return out_json
    print("\n=== JOB 4: EXACT SHIPPED OVY5 (gs=512) UVG 7x1080p BD-RATES ===", flush=True)
    t0, dev, nf = time.perf_counter(), torch.device("cuda"), 96
    _uvm.DATA_ROOT = wdir / "video_data"
    uvg = list(_uvm.ensure_uvg(nf))
    ensure_pulse_importable()
    from codec.checkpoint import load_model

    okf = OmniImageV5PulseROI(load_model(mdir / "omni_image_v5_pulse", device=dev, entropy=True)).to(dev).eval()
    v54_g = OmniVideoDCVCUF.load_checkpoint(mdir / "omni_video_dcvc_uf.pt", device=torch.device("cpu")).eval()
    v54_c = OmniVideoDCVCUF.load_checkpoint(mdir / "omni_video_dcvc_uf.pt", device=torch.device("cpu")).eval()
    st_g = OmniVideoDCVCUF("htl").to(torch.device("cpu")).eval()
    st_g.load_pretrained_microsoft(mdir / "base_weights/cvpr2026_video_htl.pth.tar")
    scorer = FullRigorVideoScorer(dev, paused_n=12, topiq_n=8, dense_n=16)
    cdir = wdir / "uvg_ovy5_cache"
    cdir.mkdir(parents=True, exist_ok=True)

    sc_rows: dict[str, dict[int, list[dict[str, Any]]]] = {
        "omni_video_v54_ovy5_exact": {q: [] for q in QPS_5},
        "stock_dcvc_uf_htl_omni_kf_ovy5_exact": {q: [] for q in QPS_5},
    }
    ra_rows: dict[str, dict[int, list[dict[str, Any]]]] = {k: {q: [] for q in QPS_5} for k in sc_rows}
    cpu_log: list[dict[str, Any]] = []

    for sn, yp in uvg:
        ref = read_yuv_bt709_rgb_u8(yp, VW, VH, nf)
        for tag, mg, mc in (("omni_video_v54_ovy5_exact", v54_g, v54_c), ("stock_dcvc_uf_htl_omni_kf_ovy5_exact", st_g, None)):
            mg.to(dev)
            for q in QPS_5:
                cf = cdir / f"{tag}_{sn}_{q}.json"
                if cf.exists():
                    cd = json.loads(cf.read_text(encoding="utf-8"))
                    sc_rows[tag][q].append(cd["sc"])
                    ra_rows[tag][q].append(cd["ra"])
                    if cd.get("cpu"):
                        cpu_log.append(cd["cpu"])
                    print(f"  [CACHED {tag:36s} {sn:11s} q={q:2d}] OVY5={cd['ra']['v5_ovy5_bpp']:.5f} PSNR={cd['sc']['psnr_db']:.2f}", flush=True)
                    continue
                vc = 12 if (mc is not None and sn == "Beauty" and q == 36) else (1 if mc is not None else 0)
                kfb, _ = okf.compress_rgb_u8(ref[0], qp=max(0, min(7, int(round(q / 63.0 * 6.0)) + 1)), use_roi=False)
                kfr = okf.decompress_rgb_u8(kfb, use_refiner=False)
                kft = torch.from_numpy(kfr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
                mg.set_keyframe_rgb(kft.to(dev))
                if mc is not None and vc > 0:
                    mc.set_keyframe_rgb(kft.cpu())
                dec = [kfr]
                tv4 = tg = tv5 = len(kfb)
                sy5 = strb = sov = ce = cv5m = c64m = c128m = 0
                cmdu = 0.0
                zps, ems = [], []
                nc = (nf - 1 + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY
                for ci in range(nc):
                    f0, f1 = 1 + ci * HT_FRAME_DELAY, min(nf, 1 + (ci + 1) * HT_FRAME_DELAY)
                    ct = [torch.from_numpy(ref[f0 + i].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) for i in range(f1 - f0)]
                    while len(ct) < HT_FRAME_DELAY:
                        ct.append(ct[-1])
                    rst = ((ci + 1) % 10 == 0) and (ci + 1 < nc)
                    x = torch.cat([rgb_to_ycbcr(pad_to_multiple_replicate(f.to(dev).float(), 64)[0]) - 0.5 for f in ct], 1)
                    with mg._deterministic_fp32_ctx(), torch.amp.autocast("cuda", enabled=False):
                        mg._apply_feature_adaptor()
                        y = mg.encoder(x, mg.ctx, mg._idx_qp(mg.q_encoder, q))
                        zh = torch.round(mg.hyper_encoder(y).float()).clamp(-DCVC_MAX_Z_SYM, DCVC_MAX_Z_SYM)
                        yh, rtot, ps, scs = mg._encode_prior_4x_fp32(y, zh, mg._idx_qp(mg.q_feature, q).float(), collect_v5=True)
                        ft = mg.decoder(yh, mg.ctx, mg._idx_qp(mg.q_decoder, q).float())
                        xhs = mg.recon_head(ft)
                        mg._set_ref_feature(ft, rst)
                    zn = zh[0].to(torch.int8).cpu().numpy().astype(np.int32) + DCVC_MAX_Z_SYM
                    cz, cm = constriction.stream.stack.AnsCoder(), mg._get_cat_models(q)
                    for c in range(zn.shape[0] - 1, -1, -1):
                        cz.encode_reverse(zn[c].ravel(), cm[c])
                    zb = len(cz.get_compressed().tobytes())
                    r8 = rtot[0].to(torch.int8).cpu().numpy()
                    sf, scf = np.concatenate(ps[0]), np.concatenate(scs[0])
                    y4b = len(encode_zd_video_y_v4(r8))
                    ygb = len(_gauss_rans(sf, quantize_dcvc_scales_indices_gpu(torch.from_numpy(scf).to(dev)).cpu().numpy(), DCVC_SCALE_TABLE, mg._qg_model))
                    te = time.perf_counter()
                    y5b = encode_zd_video_y_v5(ps[0], scs[0])
                    ems.append((time.perf_counter() - te) * 1e3)
                    h_ = struct.unpack_from(PGV5_HDR_FMT, y5b, 0)
                    trb, ovc = PGV5_HDR_SIZE + h_[6] + h_[8], h_[7]
                    _ph_dec = VideoV5YDecoder(y5b).phases
                    zps.append(float((_ph_dec == 0).mean() * 100.0) if _ph_dec.size else 100.0)
                    if mc is not None and ci < vc:
                        with mc._deterministic_fp32_ctx():
                            mc._apply_feature_adaptor()
                            cpc = mc._res_prior_params(zh.cpu().float(), mc._idx_qp(mc.q_feature, q).float())
                            _, qdc, scc, mnc = mc._separate_prior_video(cpc)
                            cprc = mc.y_spatial_prior_reduction(cpc)
                            yh_, yw_ = r8.shape[1], r8.shape[2]
                            m1 = mc._get_masks_4x(1, HT_CH_Y, yh_, yw_, torch.device("cpu"))
                            v5d = VideoV5YDecoder(y5b)
                            cs_l, cy_l = [], []
                            s0c = scc.float()[m1[0]].numpy(); cs_l.append(s0c)
                            r0d = v5d.decode_step(s0c); cy_l.append(r0d.astype(np.int8))
                            rk = torch.zeros((1, HT_CH_Y, yh_, yw_)); rk[m1[0]] = torch.from_numpy(r0d)
                            ysf = (rk + mnc.float()) * m1[0]
                            for si, ad in enumerate((mc.y_spatial_prior_adaptor_1, mc.y_spatial_prior_adaptor_2, mc.y_spatial_prior_adaptor_3), 1):
                                mk = m1[si]
                                skt, mkt = mc.y_spatial_prior(ad(torch.cat((ysf, cprc), 1))).chunk(2, 1)
                                skn = skt.float()[mk].numpy(); cs_l.append(skn)
                                rkd = v5d.decode_step(skn); cy_l.append(rkd.astype(np.int8))
                                rk = torch.zeros((1, HT_CH_Y, yh_, yw_)); rk[mk] = torch.from_numpy(rkd)
                                ysf = ysf + (rk + mkt.float()) * mk
                            if vc > 1:
                                mc._set_ref_feature(mc.decoder(ysf * qdc.float(), mc.ctx, mc._idx_qp(mc.q_decoder, q).float()), rst)
                        csf = np.concatenate(cs_l)
                        cv5m += int((np.concatenate(cy_l) != sf).sum()); ce += sf.size
                        u64g, u64c = _to_u(scf, 64), _to_u(csf, 64)
                        u128g, u128c = _to_u(scf, 128), _to_u(csf, 128)
                        cmdu = max(cmdu, float(np.abs(u64g - u64c).max()))
                        c64m += int((np.floor(u64g + 0.5) != np.floor(u64c + 0.5)).sum())
                        c128m += int((np.floor(u128g + 0.5) != np.floor(u128c + 0.5)).sum())
                    sy5 += len(y5b); strb += trb; sov += ovc
                    tv4 += 13 + zb + y4b; tg += 13 + zb + ygb; tv5 += 13 + zb + len(y5b)
                    for i in range(f1 - f0):
                        dec.append((ycbcr_to_rgb(xhs[i].float() + 0.5, clamp=True)[0, :, :VH, :VW].cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
                mg.clear_dpb()
                if mc is not None:
                    mc.clear_dpb()
                dec_arr = np.stack(dec[:nf], 0)
                del dec
                torch.cuda.empty_cache()
                sc = scorer.score_video(ref, dec_arr, tv5)
                del dec_arr
                torch.cuda.empty_cache()
                sc_rows[tag][q].append(sc)
                px = float(nf * VH * VW)
                ra_d = {"seq": sn, "qp": q, "v4_bpp": tv4 * 8 / px, "g128_bpp": tg * 8 / px, "v5_ovy5_bpp": tv5 * 8 / px, "y5_bytes": sy5, "trailer_bytes": strb, "tot_v5_bytes": tv5, "overrides": sov, "zp": float(np.mean(zps)), "enc_ms": float(np.median(ems))}
                ra_rows[tag][q].append(ra_d)
                cpu_d = None
                if vc > 0:
                    assert cv5m == 0, f"OVY5 mismatch {sn} q={q}: {cv5m}"
                    cpu_d = {"seq": sn, "qp": q, "chunks": vc, "elems": ce, "ovy5_mis": cv5m, "g64_mis": c64m, "g128_mis": c128m, "max_du64": round(cmdu, 7)}
                    cpu_log.append(cpu_d)
                cf.write_text(json.dumps({"sc": sc, "ra": ra_d, "cpu": cpu_d}, separators=(",", ":")), encoding="utf-8")
                print(f"  [{tag:36s} {sn:11s} q={q:2d}] v4={tv4*8/px:.5f} g128={tg*8/px:.5f} OVY5={tv5*8/px:.5f} (tr={strb}B ov={sov}) PSNR={sc['psnr_db']:.2f} JOD30={sc['cvvdp_video_jod_30fps']:.3f}" + (f" CPU({vc}ch):v5=0 g64={c64m} g128={c128m}" if vc else ""), flush=True)
            mg.to(torch.device("cpu"))
            torch.cuda.empty_cache()
        del ref; gc.collect(); torch.cuda.empty_cache()

    anc = json.loads(anchor_json.read_text(encoding="utf-8"))["datasets"]["uvg_7x1080p"]["curves"]
    curves, audit = {k: list(v) for k, v in anc.items()}, {}
    for tag in sc_rows:
        curves[tag], audit[tag] = [], []
        for q in QPS_5:
            rs, ras = sc_rows[tag][q], ra_rows[tag][q]
            v5b = round(float(np.mean([r["v5_ovy5_bpp"] for r in ras])), 6)
            v4b, g128b = float(np.mean([r["v4_bpp"] for r in ras])), float(np.mean([r["g128_bpp"] for r in ras]))
            curves[tag].append({"qp": q, "n_seqs": len(rs), **{k: round(float(np.mean([r[k] for r in rs])), 4) for k in VSK}, "bpp": v5b, "v5_ovy5_bpp": v5b})
            mtr, my5, mt5 = float(np.mean([r["trailer_bytes"] for r in ras])), float(np.mean([r["y5_bytes"] for r in ras])), float(np.mean([r["tot_v5_bytes"] for r in ras]))
            audit[tag].append({"qp": q, "v4_bpp": round(v4b, 6), "g128_bpp": round(g128b, 6), "v5_ovy5_bpp": v5b, "ovy5_vs_v4_save_pct": round((1 - v5b / v4b) * 100, 2), "ovy5_vs_g128_overhead_pct": round((v5b / g128b - 1) * 100, 3), "mean_trailer_bytes_96f": round(mtr, 1), "trailer_pct_of_y": round(mtr / max(1, my5) * 100, 3), "trailer_pct_of_total": round(mtr / max(1, mt5) * 100, 3), "total_overrides_7seqs": sum(r["overrides"] for r in ras), "zero_phase_pct": round(float(np.mean([r["zp"] for r in ras])), 2), "enc_ms_median": round(float(np.mean([r["enc_ms"] for r in ras])), 2)})

    anames = ["vvc_medium_low_delay", "vvc_medium_random_access", "dcvc_rt_cvpr2025", "stock_dcvc_uf_htl_native_intra", "stock_dcvc_uf_htl_native_intra_v4rans", "stock_dcvc_uf_htl_omni_kf", "stock_dcvc_uf_htl_omni_kf_gauss_rans", "stock_dcvc_uf_htl_omni_kf_ovy5_exact", "svt_av1_ld", "svt_av1_ra", "x265_medium", "omni_video_v54", "omni_video_v54_gauss_rans"]
    bd_fl, bd_dt = {}, {}
    for tk, pre, refs in (("omni_video_v54_ovy5_exact", "omni_v54_ovy5_exact", anames), ("stock_dcvc_uf_htl_omni_kf_ovy5_exact", "stock_omni_kf_ovy5_exact", ["vvc_medium_low_delay", "stock_dcvc_uf_htl_native_intra", "stock_dcvc_uf_htl_omni_kf", "stock_dcvc_uf_htl_omni_kf_gauss_rans"])):
        for rn in refs:
            if rn not in curves: continue
            fl, dt = {}, {}
            for mk, lib in VMS:
                bv, os_, of_ = bd_rate_pchip_checked([float(x["bpp"]) for x in curves[rn]], [float(x[mk]) for x in curves[rn]], [float(x["bpp"]) for x in curves[tk]], [float(x[mk]) for x in curves[tk]], lower_is_better=lib, min_overlap_frac=0.05)
                fl[mk], dt[mk] = bv, {"bd_rate_pct": bv, "overlap_span": os_, "overlap_frac": of_}
            bd_fl[f"{pre}_vs_{rn}"], bd_dt[f"{pre}_vs_{rn}"] = fl, dt

    csum = {"chunks_verified": sum(x["chunks"] for x in cpu_log), "elements_verified": sum(x["elems"] for x in cpu_log), "ovy5_mismatches": sum(x["ovy5_mis"] for x in cpu_log), "unguarded_g64_mismatches": sum(x["g64_mis"] for x in cpu_log), "unguarded_g128_mismatches": sum(x["g128_mis"] for x in cpu_log), "max_du64_cuda_vs_cpu_fp32": max(x["max_du64"] for x in cpu_log), "beauty_qp36_full96f_zero_drift": any(x["seq"] == "Beauty" and x["qp"] == 36 and x["chunks"] == 12 and x["ovy5_mis"] == 0 for x in cpu_log), "per_seq_qp": cpu_log}
    pay = {
        "benchmark": "video_ovy5_shipped_gs512_uvg_exact_2026",
        "shipped_ovy5_params": {"magic": "OVY5", "commit_ref": "b34c0a0", "num_bins": PGV5_NUM_BINS, "group_size": PGV5_GROUP_SIZE, "margin": PGV5_MARGIN, "phase_step": "7/2048", "header_bytes": PGV5_HDR_SIZE},
        "environment": {"device": torch.cuda.get_device_name(0), "topiq_mode": scorer.topiq_mode},
        "psnr_parity_vs_anchor": [{"qp": a["qp"], "new": a["psnr_db"], "anchor": b["psnr_db"], "delta": round(a["psnr_db"] - b["psnr_db"], 4)} for a, b in zip(curves["omni_video_v54_ovy5_exact"], anc["omni_video_v54"])],
        "cuda_to_cpu_fp32_verification": csum,
        "per_qp_rate_audit": audit,
        "mean_ovy5_vs_v4_save_pct": round(float(np.mean([r["ovy5_vs_v4_save_pct"] for r in audit["omni_video_v54_ovy5_exact"]])), 2),
        "mean_ovy5_vs_g128_overhead_pct": round(float(np.mean([r["ovy5_vs_g128_overhead_pct"] for r in audit["omni_video_v54_ovy5_exact"]])), 3),
        "curves_exact": {k: curves[k] for k in sc_rows},
        "bd_rate_pct": bd_fl, "bd_rate_detailed": bd_dt,
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(pay, separators=(",", ":")), encoding="utf-8")
    print(f">>> JOB 4 SAVED {out_json} ({pay['total_elapsed_s']}s) | save={pay['mean_ovy5_vs_v4_save_pct']}% ovh_g128={pay['mean_ovy5_vs_g128_overhead_pct']}% cpu={csum['ovy5_mismatches']}/{csum['elements_verified']}", flush=True)
    for k in ("omni_v54_ovy5_exact_vs_vvc_medium_low_delay", "omni_v54_ovy5_exact_vs_vvc_medium_random_access", "omni_v54_ovy5_exact_vs_dcvc_rt_cvpr2025", "omni_v54_ovy5_exact_vs_stock_dcvc_uf_htl_native_intra", "omni_v54_ovy5_exact_vs_stock_dcvc_uf_htl_omni_kf_ovy5_exact", "omni_v54_ovy5_exact_vs_svt_av1_ld", "omni_v54_ovy5_exact_vs_x265_medium"):
        print(f"  BD-Rate {k:58s}: {bd_fl.get(k)}", flush=True)
    return out_json
