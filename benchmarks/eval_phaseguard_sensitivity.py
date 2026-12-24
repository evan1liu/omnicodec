"""Pure-CPU PhaseGuard (PGV5) (L, group_size, margin delta) Sensitivity Pareto Ablation + PG01 Cross-Check.

Strictly pins PyTorch to CPU (`OMP_NUM_THREADS=2`, ZERO Apple Metal/MPS usage per R373).
"""
from __future__ import annotations

import gc, json, math, os, platform, sys, time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in [str(REPO_ROOT), *(str(s) for s in sorted((REPO_ROOT / ".venv/lib").glob("python*/site-packages")))]:
    if _p not in sys.path:
        sys.path.append(_p)

import numpy as np
import torch

from benchmarks.eval_p0_verification_pack import _ovy5_hdr, _read_mp4_rgb
from benchmarks.standard_rd_benchmarks import OUT_DIR
from omnicodec.neural.video_dcvc_uf import (
    DCVC_MAX_Z_SYM, HT_FRAME_DELAY, OmniVideoDCVCUF, pad_to_multiple_replicate, rgb_to_ycbcr,
)
from omnicodec.neural.video_rans import (
    PGV5_GROUP_SIZE, PGV5_HDR_SIZE, PGV5_MARGIN, PGV5_NUM_BINS, PGV5_SCALE_MAX, PGV5_SCALE_MIN,
    VideoV5YDecoder, decode_zd_video_y_v5, encode_zd_video_y_v5, pgv5_quantize_decode, pgv5_quantize_encode,
)

L_GRID = (16, 32, 64, 128)
GS_GRID = (128, 256, 512, 1024)
MARGIN_GRID = (0.0005, 0.002, 0.005, 0.01)
PERT_DU_LEVELS = (0.0002, 0.0005, 0.0019, 0.004, 0.006, 0.012)
LOG_SPAN = math.log(PGV5_SCALE_MAX) - math.log(PGV5_SCALE_MIN)


@torch.no_grad()
def extract_real_video_chunks(qps: tuple[int, ...] = (24, 36, 48)) -> dict[int, list[tuple[list[np.ndarray], list[np.ndarray]]]]:
    """Extract real 4-step causal (syms_k, scales_k) on pure CPU from OmniVideo-V5.4 on 02_nature_action.mp4."""
    model = OmniVideoDCVCUF.load_checkpoint(REPO_ROOT / "models/omni_video_dcvc_uf.pt", device=torch.device("cpu")).eval()
    fr = _read_mp4_rgb(REPO_ROOT / "demo_stocks/video/02_nature_action.mp4", 320, 192, 17)
    kf = torch.from_numpy(fr[0].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    chunks_rgb = [[torch.from_numpy(fr[1 + ci * HT_FRAME_DELAY + i].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) for i in range(HT_FRAME_DELAY)] for ci in range(2)]
    out: dict[int, list[tuple[list[np.ndarray], list[np.ndarray]]]] = {}
    for qp in qps:
        model.set_keyframe_rgb(kf)
        qe, qd, qf = model._idx_qp(model.q_encoder, qp), model._idx_qp(model.q_decoder, qp).float(), model._idx_qp(model.q_feature, qp).float()
        qp_chs = []
        for ch_f in chunks_rgb:
            x = torch.cat([rgb_to_ycbcr(pad_to_multiple_replicate(f.float(), 64)[0]) - 0.5 for f in ch_f], dim=1)
            with model._deterministic_fp32_ctx():
                model._apply_feature_adaptor()
                y = model.encoder(x, model.ctx, qe)
                z_hat = torch.round(model.hyper_encoder(y).float()).clamp(-DCVC_MAX_Z_SYM, DCVC_MAX_Z_SYM)
                y_hat, _, ps, sc = model._encode_prior_4x_fp32(y, z_hat, qf, collect_v5=True)
                model._set_ref_feature(model.decoder(y_hat, model.ctx, qd), False)
            qp_chs.append(([a.copy() for a in ps[0]], [s.copy() for s in sc[0]]))
        out[qp] = qp_chs
    model.clear_dpb(); del model; gc.collect()
    return out


def sample_1080p_empirical(src_chunks: list[tuple[list[np.ndarray], list[np.ndarray]]], target_total: int = 2_088_960, block_len: int = 64, seed: int = 2026) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Block-bootstrap a 1080p latent chunk (4 x 522,240 = 2,088,960 elems) from empirical (scales_k, r_k) pairs."""
    step_n, rng = target_total // 4, np.random.default_rng(seed)
    n_blk = (step_n + block_len - 1) // block_len
    syms4, scales4 = [], []
    for si in range(4):
        sp = np.concatenate([c[0][si].ravel() for c in src_chunks]).astype(np.int8)
        scp = np.concatenate([c[1][si].ravel() for c in src_chunks]).astype(np.float32)
        idx = (rng.integers(0, len(sp) - block_len + 1, size=n_blk)[:, None] + np.arange(block_len)[None, :]).ravel()[:step_n]
        syms4.append(sp[idx].copy()); scales4.append(scp[idx].copy())
    return syms4, scales4


def _pert_check(y_b: bytes, scales4: list[np.ndarray], gt: np.ndarray, sgn: np.ndarray, nb: int, gs: int, mg: float, full_all: bool) -> dict[str, dict[str, int]]:
    s_cat = np.concatenate([s.ravel() for s in scales4]).astype(np.float64)
    base = np.clip(s_cat, PGV5_SCALE_MIN, PGV5_SCALE_MAX)
    dh = VideoV5YDecoder(y_b)
    b_ref = pgv5_quantize_decode(s_cat, dh.phases, num_bins=nb, group_size=gs, elem_offset=0, ov_idx=dh.ov_idx, ov_bins=dh.ov_bins)
    sl, safe_max = len(gt) // 4, max((d for d in PERT_DU_LEVELS if d < mg), default=-1.0)
    res: dict[str, dict[str, int]] = {}
    for du in PERT_DU_LEVELS:
        sp = np.clip(base * np.exp(sgn * (float(du) * LOG_SPAN / float(max(1, nb - 1)))), PGV5_SCALE_MIN, PGV5_SCALE_MAX)
        bm = int((pgv5_quantize_decode(sp, dh.phases, num_bins=nb, group_size=gs, elem_offset=0, ov_idx=dh.ov_idx, ov_bins=dh.ov_bins) != b_ref).sum())
        if du < mg:
            assert bm == 0, f"PhaseGuard invariant broken: L={nb} gs={gs} mg={mg} du={du} bm={bm}"
        if full_all or bm > 0 or du == safe_max:
            sm = int((decode_zd_video_y_v5(y_b, [sp[i * sl : (i + 1) * sl] for i in range(4)], dtype=np.int32) != gt).sum())
            if du < mg:
                assert sm == 0, f"rANS mismatch for du={du} < mg={mg}: sm={sm}"
        else:
            sm = 0
        res[f"du_{du:g}"] = {"bin_mismatches": bm, "rans_symbol_mismatches": sm}
    return res


def eval_grid(items: list[tuple[int, list[np.ndarray], list[np.ndarray]]], *, repeats: int, full_rans_all: bool, seed: int = 2026) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    prepped = [(qp, sy, sc, (gt := np.concatenate([a.astype(np.int32).ravel() for a in sy])), rng.choice(np.array([-1.0, 1.0]), size=gt.size)) for qp, sy, sc in items]
    n_elems = int(sum(x[3].size for x in prepped))

    def _run_cfg(nb: int, gs: int, mg: float) -> dict[str, Any]:
        tr_r = tr_h = tr_p = tr_oc = tr_oz = tr_t = tr_all = tot_ex = n_gr = n_zp = 0
        et_runs, dt_runs = [0.0] * repeats, [0.0] * repeats
        p_acc = {f"du_{du:g}": {"bin_mismatches": 0, "rans_symbol_mismatches": 0} for du in PERT_DU_LEVELS}
        by_qp: dict[str, int] = {}
        for qp, sy, sc, gt, sgn in prepped:
            y_b = b""
            for ri in range(repeats):
                t0 = time.perf_counter(); y_b = encode_zd_video_y_v5(sy, sc, num_bins=nb, group_size=gs, margin=mg); et_runs[ri] += (time.perf_counter() - t0) * 1e3
                t0 = time.perf_counter(); dec_s = decode_zd_video_y_v5(y_b, sc, dtype=np.int32); dt_runs[ri] += (time.perf_counter() - t0) * 1e3
            ex = int((dec_s != gt).sum()); assert ex == 0; tot_ex += ex
            hi = _ovy5_hdr(y_b)
            tr_r += hi["rans_bytes"]; tr_h += PGV5_HDR_SIZE; tr_p += hi["ph_z_bytes"]; tr_oc += hi["ov_count"]; tr_oz += hi["ov_z_bytes"]; tr_t += hi["trailer_bytes"]; tr_all += hi["total_y_bytes"]
            by_qp[str(qp)] = by_qp.get(str(qp), 0) + (hi["rans_bytes"] if mg == 0.0 else hi["total_y_bytes"])
            if mg > 0.0:
                _, phu, _, _ = pgv5_quantize_encode(np.concatenate([s.ravel() for s in sc]), num_bins=nb, group_size=gs, margin=mg)
                n_gr += int(phu.size); n_zp += int((phu == 0).sum())
            for dk, dv in _pert_check(y_b, sc, gt, sgn, nb, gs, mg, full_rans_all).items():
                p_acc[dk]["bin_mismatches"] += dv["bin_mismatches"]; p_acc[dk]["rans_symbol_mismatches"] += dv["rans_symbol_mismatches"]
        return {
            "num_bins": nb, "group_size": None if mg == 0.0 else gs, "margin": mg,
            "is_shipped_ovy5": bool(nb == PGV5_NUM_BINS and gs == PGV5_GROUP_SIZE and abs(mg - PGV5_MARGIN) < 1e-9),
            "rans_bytes": tr_r, "header_bytes": tr_h, "ph_z_bytes": tr_p, "ov_count": tr_oc, "ov_z_bytes": tr_oz,
            "trailer_bytes": tr_t, "total_bytes": tr_all, "by_qp_bytes": by_qp,
            "n_groups": n_gr, "zero_phase_pct": round(n_zp / max(1, n_gr) * 100.0, 2) if n_gr else 100.0,
            "encode_ms_median": round(float(np.median(et_runs)), 2), "decode_ms_median": round(float(np.median(dt_runs)), 2),
            "exact_mismatches": tot_ex, "perturbation_mismatches": p_acc,
            "zero_mismatch_all_du_lt_margin": all(p_acc[f"du_{du:g}"]["rans_symbol_mismatches"] == 0 for du in PERT_DU_LEVELS if du < mg),
            "first_failing_du": next((du for du in PERT_DU_LEVELS if p_acc[f"du_{du:g}"]["bin_mismatches"] > 0), None),
        }

    unguarded = {f"L_{nb}": _run_cfg(nb, PGV5_GROUP_SIZE, 0.0) for nb in L_GRID}
    ideal_l128 = float(unguarded["L_128"]["rans_bytes"])
    for v in unguarded.values():
        v["ideal_unguarded_rans_bytes"] = v["rans_bytes"]
        v["overhead_vs_ideal_l128_unguarded_pct"] = round((v["rans_bytes"] / ideal_l128 - 1.0) * 100.0, 3)

    grid = []
    for nb in L_GRID:
        for gs in GS_GRID:
            for mg in MARGIN_GRID:
                r = _run_cfg(nb, gs, mg)
                r["rans_overhead_vs_ideal_l128_pct"] = round((r["rans_bytes"] / ideal_l128 - 1.0) * 100.0, 3)
                r["trailer_pct_of_ideal_l128"] = round((r["trailer_bytes"] / ideal_l128) * 100.0, 3)
                r["overhead_vs_ideal_l128_unguarded_pct"] = round((r["total_bytes"] / ideal_l128 - 1.0) * 100.0, 3)
                grid.append(r)
    return {"n_chunks": len(prepped), "n_elements": n_elems, "ideal_l128_unguarded_rans_bytes": int(ideal_l128), "unguarded_by_L": unguarded, "grid_64": grid}


def main() -> None:
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    print("=== Pure-CPU PhaseGuard (PGV5) Sensitivity Pareto Ablation (device=cpu, OMP=2, ZERO MPS) ===", flush=True)
    chs = extract_real_video_chunks((24, 36, 48))
    print(f"  [1/3] Extracted real OmniVideo-V5.4 P-chunks (320x192, QP=24/36/48 x 2 chunks) in {time.perf_counter()-t0:.2f}s", flush=True)

    t1 = time.perf_counter()
    items_320 = [(qp, sy, sc) for qp in (24, 36, 48) for sy, sc in chs[qp]]
    res_320 = eval_grid(items_320, repeats=1, full_rans_all=True, seed=2026)
    print(f"  [2/3] Completed 320x192 68-config sweep in {time.perf_counter()-t1:.2f}s (ideal L=128={res_320['ideal_l128_unguarded_rans_bytes']} B)", flush=True)

    t2 = time.perf_counter()
    s1080, sc1080 = sample_1080p_empirical(chs[36], target_total=2_088_960, block_len=64, seed=2026)
    res_1080 = eval_grid([(36, s1080, sc1080)], repeats=3, full_rans_all=False, seed=2026)
    print(f"  [3/3] Completed 1080p (2,088,960 elems) 68-config sweep in {time.perf_counter()-t2:.2f}s (ideal L=128={res_1080['ideal_l128_unguarded_rans_bytes']} B)", flush=True)

    best_by_mg = {}
    for mg in MARGIN_GRID:
        b = min((r for r in res_1080["grid_64"] if abs(r["margin"] - mg) < 1e-9), key=lambda r: r["total_bytes"])
        best_by_mg[f"delta_{mg:g}"] = {k: b[k] for k in ("num_bins", "group_size", "total_bytes", "rans_bytes", "trailer_bytes", "ov_count", "overhead_vs_ideal_l128_unguarded_pct", "encode_ms_median", "decode_ms_median")}

    micro = json.loads((OUT_DIR / "pgv5_pg01_verified_microbench.json").read_text(encoding="utf-8"))
    pg01 = micro["audio_pg01"]
    for row in pg01["by_quality"]:
        assert abs((row["tail_collapsing_of_total_pct"] + row["phase_trailer_of_total_pct"]) - row["total_pg01_overhead_pct"]) <= 0.005

    payload = {
        "benchmark": "phaseguard_pgv5_sensitivity_pareto_ablation_and_pg01_2026",
        "platform": f"{platform.system()}-{platform.machine()}", "device": "cpu", "omp_threads": 2, "zero_mps_gpu": True,
        "hyperparameter_grid": {"L": list(L_GRID), "group_size": list(GS_GRID), "margin_delta": [0.0, *MARGIN_GRID], "perturbation_du_levels": list(PERT_DU_LEVELS)},
        "shipped_ovy5_summary": {
            "params": {"num_bins": PGV5_NUM_BINS, "group_size": PGV5_GROUP_SIZE, "margin": PGV5_MARGIN},
            "real_320x192_6chunks": next(r for r in res_320["grid_64"] if r["is_shipped_ovy5"]),
            "empirical_1080p_2088960": next(r for r in res_1080["grid_64"] if r["is_shipped_ovy5"]),
            "real_uvg_beauty_1080p_anchor_from_microbench": micro["video_ovy5_pgv5"]["full_hd_1080p_chunk_2088960_elems"],
        },
        "pareto_best_by_margin_1080p": best_by_mg,
        "real_video_320x192_qp24_36_48": {"clip": "demo_stocks/video/02_nature_action.mp4", "resolution": "320x192", "qps": [24, 36, 48], "chunks_per_qp": 2, **res_320},
        "empirical_1080p_latent_2088960": {"source_distribution": "Block-bootstrapped (block_len=64, seed=2026) from real OmniVideo-V5.4 02_nature_action.mp4 QP=36 2 P-chunks", **res_1080},
        "audio_pg01_verified_overhead": {"source_json": "benchmarks/results_standard_2026/pgv5_pg01_verified_microbench.json", "cross_checked_arithmetic_exact": True, **pg01},
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p = OUT_DIR / "phaseguard_sensitivity_ablation.json"
    out_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"\n>>> SAVED {out_p} ({out_p.stat().st_size} bytes, {payload['total_elapsed_s']}s)", flush=True)
    for nb in L_GRID:
        u = res_1080["unguarded_by_L"][f"L_{nb}"]; pm = u["perturbation_mismatches"]
        print(f"  [1080p Unguarded L={nb:3d}] rANS={u['ideal_unguarded_rans_bytes']:6d}B ({u['overhead_vs_ideal_l128_unguarded_pct']:+6.3f}%) | bin_mis(2e-4/5e-4/1.9e-3/4e-3)={pm['du_0.0002']['bin_mismatches']}/{pm['du_0.0005']['bin_mismatches']}/{pm['du_0.0019']['bin_mismatches']}/{pm['du_0.004']['bin_mismatches']}", flush=True)
    print("\n=== 1080p Pareto Best by Margin delta ===", flush=True)
    for k, v in best_by_mg.items():
        print(f"  {k:12s}: L={v['num_bins']:3d} gs={v['group_size']:4d} tot={v['total_bytes']:6d}B (rANS={v['rans_bytes']:6d} tr={v['trailer_bytes']:5d} ov={v['ov_count']:5d}) ovh={v['overhead_vs_ideal_l128_unguarded_pct']:+6.3f}% enc={v['encode_ms_median']}ms dec={v['decode_ms_median']}ms", flush=True)
    print("\n=== 1080p L=64 Full (gs x delta) Slice ===", flush=True)
    for r in res_1080["grid_64"]:
        if r["num_bins"] == 64:
            pm = r["perturbation_mismatches"]; tg = " [SHIPPED]" if r["is_shipped_ovy5"] else ""
            print(f"  L=64 gs={r['group_size']:4d} d={r['margin']:.4f}: tot={r['total_bytes']:6d}B (rANS={r['rans_bytes']:6d} ph={r['ph_z_bytes']:5d} ov={r['ov_count']:5d}/{r['ov_z_bytes']:5d}B) ovh={r['overhead_vs_ideal_l128_unguarded_pct']:+6.3f}% enc={r['encode_ms_median']:6.1f}ms dec={r['decode_ms_median']:5.1f}ms | bin_mis={pm['du_0.0002']['bin_mismatches']}/{pm['du_0.0005']['bin_mismatches']}/{pm['du_0.0019']['bin_mismatches']}/{pm['du_0.004']['bin_mismatches']}/{pm['du_0.006']['bin_mismatches']}/{pm['du_0.012']['bin_mismatches']}{tg}", flush=True)


if __name__ == "__main__":
    main()
