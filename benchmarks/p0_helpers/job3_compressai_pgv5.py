"""Job 3: Zero-Shot PhaseGuard (PGV5) on Pretrained CompressAI mbt2018_mean (Kodak24 N=24)."""
from __future__ import annotations

import gc, json, math, platform, struct, sys, time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import constriction, numpy as np, torch, torch.nn.functional as F, zstandard as zstd
from PIL import Image
from benchmarks.eval_neural_baselines_img_audio import _nbytes
from omnicodec.metrics import compute_psnr
from omnicodec.neural.video_rans import PGV5_HDR_FMT, PGV5_HDR_SIZE, PGV5_RANS_TOTAL, pgv5_phase_lut


def _pg_cats(L: int, smin: float, smax: float, msym: int) -> tuple[Any, ...]:
    lm, ls = math.log(smin), math.log(smax) - math.log(smin)
    tbl = np.exp(lm + np.arange(L, dtype=np.float64) * (ls / max(1, L - 1)))
    fw = PGV5_RANS_TOTAL - (2 * msym + 1)
    jx = (np.arange(32, dtype=np.float64) + 0.5) / 32.0 - 0.5
    sa = np.abs(np.arange(-msym, msym + 1, dtype=np.float64))[:, None]
    x2, out = (sa + jx[None, :]) ** 2, []
    for b in range(L):
        t = x2 * (0.5 / (float(tbl[b]) ** 2))
        r = np.where(t < 700.0, np.exp(-np.minimum(t, 700.0)), 0.0).sum(1)
        wi = np.floor((r / float(r.sum())) * fw + 0.5)
        wi[msym] += float(fw) - float(wi.sum())
        out.append(constriction.stream.model.Categorical(wi, perfect=False))
    return tuple(out)


def _to_ug(s: np.ndarray, L: int, smin: float, smax: float) -> np.ndarray:
    lm = math.log(smin)
    return ((np.log(np.clip(np.asarray(s, np.float64), smin, smax)) - lm) / (math.log(smax) - lm)) * float(L - 1)


def _rans_bins_enc(y: np.ndarray, bins: np.ndarray, cats: tuple[Any, ...], msym: int) -> bytes:
    L, c = len(cats), constriction.stream.stack.AnsCoder()
    ss = np.ascontiguousarray((np.clip(y.ravel(), -msym, msym) + msym)[np.argsort(bins, kind="stable")], np.int32)
    cnt = np.bincount(bins, minlength=L)
    ends = np.cumsum(cnt); st = ends - cnt
    for b in range(L - 1, -1, -1):
        if cnt[b]:
            c.encode_reverse(ss[int(st[b]) : int(ends[b])], cats[b])
    return c.get_compressed().tobytes()


def _rans_bins_dec(raw: bytes, bins: np.ndarray, cats: tuple[Any, ...], msym: int) -> np.ndarray:
    L, c, n = len(cats), constriction.stream.stack.AnsCoder(np.frombuffer(raw, np.uint32).copy()), int(bins.size)
    ord_, cnt, so, cur = np.argsort(bins, kind="stable"), np.bincount(bins, minlength=L), np.empty(n, np.int32), 0
    for b in range(L):
        k = int(cnt[b])
        if k:
            so[cur : cur + k] = c.decode(cats[b], k)
            cur += k
    out = np.empty(n, np.int32)
    out[ord_] = so - msym
    return out


def _pgv5_gen_enc(y: np.ndarray, sc: np.ndarray, cats: tuple[Any, ...], L: int, smin: float, smax: float, msym: int, gs: int = 512, margin: float = 0.002) -> tuple[bytes, np.ndarray, dict[str, Any]]:
    u = _to_ug(sc, L, smin, smax).ravel()
    n = u.size; ng = (n + gs - 1) // gs; pad = ng * gs - n
    u2 = (np.pad(u, (0, pad)) if pad else u).reshape(ng, gs)
    v2 = np.ones((ng, gs), bool)
    if pad:
        v2[-1, gs - pad :] = False
    lut, ph = pgv5_phase_lut(), np.zeros(ng, np.uint8)
    rem = (v2 & (u2 > max(0.0, 0.5 - margin))).any(1)
    for k in range(256):
        if not bool(rem.any()):
            break
        ids = np.flatnonzero(rem); vv = u2[ids] + lut[k]
        ok = ids[~(v2[ids] & (np.abs((vv - np.floor(vv)) - 0.5) < margin)).any(1)]
        if ok.size:
            ph[ok] = k; rem[ok] = False
    va = u + np.repeat(lut[ph], gs)[:n]
    bins = np.clip(np.floor(va + 0.5).astype(np.int32), 0, L - 1).astype(np.uint8)
    oi = np.flatnonzero(np.repeat(rem, gs)[:n] & (np.abs((va - np.floor(va)) - 0.5) < margin)).astype(np.uint32) if bool(rem.any()) else np.empty(0, np.uint32)
    zc = zstd.ZstdCompressor(level=6)
    phz = zc.compress(ph.tobytes())
    ovz = zc.compress(np.concatenate([oi[:1], oi[1:] - oi[:-1]]).astype("<u4").tobytes() + bins[oi].tobytes()) if oi.size else b""
    rb = _rans_bins_enc(y, bins, cats, msym)
    hdr = struct.pack(PGV5_HDR_FMT, b"OVY5", L, 1, gs, int(round(margin * 1e6)), n, len(phz), int(oi.size), len(ovz))
    return hdr + phz + ovz + rb, bins, {"tr": len(hdr) + len(phz) + len(ovz), "ov": int(oi.size), "zp": float((ph == 0).mean() * 100.0)}


def _pgv5_gen_dec(bl: bytes, sc: np.ndarray, cats: tuple[Any, ...], smin: float, smax: float, msym: int) -> tuple[np.ndarray, np.ndarray]:
    _, L, _, gs, _, n, pl, oc, ol = struct.unpack_from(PGV5_HDR_FMT, bl, 0)
    zd = zstd.ZstdDecompressor(); off = PGV5_HDR_SIZE
    ph = np.frombuffer(zd.decompress(bl[off : off + pl]), np.uint8).copy(); off += pl
    bins = np.clip(np.floor(_to_ug(sc, L, smin, smax).ravel() + np.repeat(pgv5_phase_lut()[ph], gs)[:n] + 0.5).astype(np.int32), 0, L - 1).astype(np.uint8)
    if oc > 0:
        ov = zd.decompress(bl[off : off + ol])
        bins[np.cumsum(np.frombuffer(ov[: oc * 4], "<u4"), dtype=np.uint64)] = np.frombuffer(ov[oc * 4 : oc * 5], np.uint8)
    return _rans_bins_dec(bl[off + ol :], bins, cats, msym).reshape(sc.shape), bins


def run_job3_compressai_pgv5(out_json: Path, wdir: Path) -> Path:
    print("\n=== JOB 3: ZERO-SHOT PHASEGUARD (PGV5) ON COMPRESSAI MBT2018_MEAN (KODAK24) ===", flush=True)
    from compressai.zoo import mbt2018_mean
    from huggingface_hub import snapshot_download

    t0, dev, ir = time.perf_counter(), torch.device("cuda"), wdir / "image_sets"
    if len(list((ir / "kodak").glob("*.png")) if (ir / "kodak").exists() else []) < 24:
        snapshot_download("SCU-VIP-Lab/compression-eval-datasets", repo_type="dataset", local_dir=str(ir), allow_patterns=["kodak/*.png"])
    imgs = [(p.name, np.asarray(Image.open(p).convert("RGB"), np.uint8)) for p in sorted((ir / "kodak").glob("*.png"))[:24]]
    pmt, pct = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    msym, smin, smax = 1023, 0.11, 256.0
    c64, c128 = _pg_cats(64, smin, smax, msym), _pg_cats(128, smin, smax, msym)
    by_q: list[dict[str, Any]] = []
    try:
        for q in (1, 2, 3, 4, 5, 6):
            tq = time.perf_counter()
            ng, nc = mbt2018_mean(quality=q, pretrained=True).eval(), mbt2018_mean(quality=q, pretrained=True).eval()
            ng.update(force=True); nc.update(force=True); ng = ng.to(dev)
            du_c, du_16, du_b16, ems, dms, zps = [], [], [], [], [], []
            p_gt, p_pg, p_64, p_128, p_cai = [], [], [], [], []
            g64i = g64s = g64d = g128i = g128s = g128d = caid = pgi = pgs = pgd = 0
            pf16 = pf16w = pbf16w = nsym = zb = cyb = g64b = g128b = pgb = trb = ovb = 0
            mpd_same = mpd_hw = may = 0.0
            with torch.no_grad():
                for _, u in imgs:
                    h, w = u.shape[:2]
                    x = torch.from_numpy(u.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
                    xp = F.pad(x, (0, (64 - w % 64) % 64, 0, (64 - h % 64) % 64), mode="replicate")
                    with torch.amp.autocast("cuda", enabled=False):
                        y = ng.g_a(xp.to(dev)); z = ng.h_a(y)
                        zs = ng.entropy_bottleneck.compress(z)
                        zhg = ng.entropy_bottleneck.decompress(zs, z.size()[-2:])
                        scg, mng = ng.h_s(zhg).chunk(2, 1)
                        ys = torch.round(y - mng).to(torch.int32)
                        xgg = ng.g_s(ys.float() + mng)[:, :, :h, :w].clamp(0, 1).cpu()
                        cc = ng.compress(xp.to(dev))
                    zhc = nc.entropy_bottleneck.decompress(zs, z.size()[-2:])
                    assert torch.equal(zhg.cpu(), zhc), "z_hat mismatch!"
                    scc, mnc = nc.h_s(zhc).chunk(2, 1)
                    xgc = nc.g_s(ys.cpu().float() + mnc)[:, :, :h, :w].clamp(0, 1)
                    try:
                        cd = nc.decompress(cc["strings"], cc["shape"])["x_hat"][:, :, :h, :w].clamp(0, 1)
                        p_cai.append(float(compute_psnr(u, (cd[0] * 255).round().clamp(0, 255).byte().permute(1, 2, 0).numpy())))
                        caid += int(float((cd - xgc).abs().max().item()) > 0.02)
                    except Exception:
                        p_cai.append(0.0); caid += 1
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                        s16 = ng.h_s(zhg).chunk(2, 1)[0].float().cpu().numpy()
                    try:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                            sb16 = ng.h_s(zhg).chunk(2, 1)[0].float().cpu().numpy()
                    except Exception:
                        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True):
                            sb16 = nc.h_s(zhc).chunk(2, 1)[0].float().numpy()
                    sgn, scn, yn = scg.float().cpu().numpy(), scc.float().cpu().numpy(), ys.cpu().numpy()
                    may = max(may, int(np.abs(yn).max()))
                    assert may <= msym, f"max_abs_y={may} > {msym}"
                    u64g = _to_ug(sgn, 64, smin, smax)
                    du_c.append(np.abs(u64g - _to_ug(scn, 64, smin, smax)).ravel())
                    du_16.append(np.abs(u64g - _to_ug(s16, 64, smin, smax)).ravel())
                    du_b16.append(np.abs(u64g - _to_ug(sb16, 64, smin, smax)).ravel())
                    for L, ct, is64 in ((64, c64, True), (128, c128, False)):
                        be = np.clip(np.floor(_to_ug(sgn, L, smin, smax).ravel() + 0.5).astype(np.int32), 0, L - 1).astype(np.uint8)
                        bd = np.clip(np.floor(_to_ug(scn, L, smin, smax).ravel() + 0.5).astype(np.int32), 0, L - 1).astype(np.uint8)
                        rw = _rans_bins_enc(yn, be, ct, msym)
                        yd = _rans_bins_dec(rw, bd, ct, msym).reshape(yn.shape)
                        im, sm = int((be != bd).sum()), int((yd != yn).sum())
                        xu = xgc if sm == 0 else nc.g_s(torch.from_numpy(yd).float() + mnc)[:, :, :h, :w].clamp(0, 1)
                        pv = float(compute_psnr(u, (xu[0] * 255).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()))
                        if is64:
                            g64i += im; g64s += sm; g64d += int(sm > 0); g64b += len(rw); p_64.append(pv)
                        else:
                            g128i += im; g128s += sm; g128d += int(sm > 0); g128b += len(rw); p_128.append(pv)
                    te = time.perf_counter()
                    bl, bpe, inf = _pgv5_gen_enc(yn, sgn, c64, 64, smin, smax, msym, 512, 0.002)
                    ems.append((time.perf_counter() - te) * 1e3)
                    td = time.perf_counter()
                    ydp, bpd = _pgv5_gen_dec(bl, scn, c64, smin, smax, msym)
                    dms.append((time.perf_counter() - td) * 1e3)
                    pmi, pms = int((bpe != bpd).sum()), int((ydp != yn).sum())
                    pgi += pmi; pgs += pms; pgd += int(pms > 0)
                    pf16 += int((bpe != _pgv5_gen_dec(bl, s16, c64, smin, smax, msym)[1]).sum())
                    blw, bpw, _ = _pgv5_gen_enc(yn, sgn, c64, 64, smin, smax, msym, 128, 0.025)
                    pf16w += int((bpw != _pgv5_gen_dec(blw, s16, c64, smin, smax, msym)[1]).sum())
                    pbf16w += int((bpw != _pgv5_gen_dec(blw, sb16, c64, smin, smax, msym)[1]).sum())
                    xpc = nc.g_s(torch.from_numpy(ydp).float() + mnc)[:, :, :h, :w].clamp(0, 1)
                    gtu, pgu, ggu = ((t[0] * 255).round().clamp(0, 255).byte().permute(1, 2, 0).numpy() for t in (xgc, xpc, xgg))
                    mpd_same = max(mpd_same, float(np.abs(pgu.astype(np.float32) - gtu.astype(np.float32)).max()))
                    mpd_hw = max(mpd_hw, float(np.abs(pgu.astype(np.float32) - ggu.astype(np.float32)).max()))
                    p_gt.append(float(compute_psnr(u, gtu))); p_pg.append(float(compute_psnr(u, pgu)))
                    nsym += yn.size; zb += _nbytes(cc["strings"][1]); cyb += _nbytes(cc["strings"][0])
                    pgb += len(bl); trb += inf["tr"]; ovb += inf["ov"]; zps.append(inf["zp"])
            dc, d16, db16 = np.concatenate(du_c), np.concatenate(du_16), np.concatenate(du_b16)
            px = sum(u.shape[0] * u.shape[1] for _, u in imgs)
            ctot, t64, t128, tpg = zb + cyb, zb + g64b, zb + g128b, zb + pgb
            r = {
                "quality": q, "n_images": 24, "n_latent_symbols": nsym, "max_abs_y_sym": int(may),
                "drift_cuda_fp32_vs_cpu_fp32": {"max_du64": round(float(dc.max()), 7), "p999_du64": round(float(np.percentile(dc, 99.9)), 7)},
                "drift_cuda_fp32_vs_fp16_max_du64": round(float(d16.max()), 6),
                "drift_cuda_fp32_vs_bf16_max_du64": round(float(db16.max()), 6),
                "unguarded_g64": {"idx_mis": g64i, "sym_mis": g64s, "desync_bs": g64d, "desync_pct": round(g64d / 24 * 100, 2), "total_bpp": round(t64 * 8 / px, 5), "cpu_psnr_db": round(float(np.mean(p_64)), 3)},
                "unguarded_g128": {"idx_mis": g128i, "sym_mis": g128s, "desync_bs": g128d, "desync_pct": round(g128d / 24 * 100, 2), "total_bpp": round(t128 * 8 / px, 5), "cpu_psnr_db": round(float(np.mean(p_128)), 3)},
                "compressai_native": {"desync_bs": caid, "desync_pct": round(caid / 24 * 100, 2), "total_bpp": round(ctot * 8 / px, 5), "cpu_psnr_db": round(float(np.mean(p_cai)), 3)},
                "phaseguard_pgv5": {
                    "idx_mis": pgi, "sym_mis": pgs, "desync_bs": pgd, "total_bpp": round(tpg * 8 / px, 5),
                    "trailer_bytes": trb, "trailer_pct_of_total": round(trb / max(1, tpg) * 100, 3),
                    "overrides": ovb, "zero_phase_pct": round(float(np.mean(zps)), 2),
                    "overhead_vs_g128_total_pct": round((tpg / max(1, t128) - 1) * 100, 3),
                    "overhead_vs_g64_total_pct": round((tpg / max(1, t64) - 1) * 100, 3),
                    "overhead_vs_compressai_native_pct": round((tpg / max(1, ctot) - 1) * 100, 3),
                    "gt_psnr_db": round(float(np.mean(p_gt)), 3), "cpu_psnr_db": round(float(np.mean(p_pg)), 3),
                    "max_pix_diff_same_dec_u8": mpd_same, "max_pix_diff_cross_hw_u8": mpd_hw,
                    "encode_ms_median": round(float(np.median(ems)), 2), "decode_ms_median": round(float(np.median(dms)), 2),
                    "fp16_mis_m002": pf16, "fp16_mis_m025_gs128": pf16w, "bf16_mis_m025_gs128": pbf16w,
                },
                "elapsed_s": round(time.perf_counter() - tq, 1),
            }
            by_q.append(r)
            print(f"  [mbt q={q}] du64={r['drift_cuda_fp32_vs_cpu_fp32']['max_du64']:.2e} | g64={g64d}/24({g64i}m) g128={g128d}/24({g128i}m) cai={caid}/24 | PGV5={pgd}/24({pgs}m, pix={mpd_same}, vs_g128={r['phaseguard_pgv5']['overhead_vs_g128_total_pct']:+.2f}%, vs_cai={r['phaseguard_pgv5']['overhead_vs_compressai_native_pct']:+.2f}%, {r['phaseguard_pgv5']['encode_ms_median']}/{r['phaseguard_pgv5']['decode_ms_median']}ms)", flush=True)
            del ng, nc; gc.collect(); torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = pmt, pct

    s = {
        "total_bitstreams": 144, "total_latent_symbols": sum(x["n_latent_symbols"] for x in by_q),
        "max_du64_cuda_vs_cpu_fp32": max(x["drift_cuda_fp32_vs_cpu_fp32"]["max_du64"] for x in by_q),
        "max_du64_cuda_vs_fp16": max(x["drift_cuda_fp32_vs_fp16_max_du64"] for x in by_q),
        "max_du64_cuda_vs_bf16": max(x["drift_cuda_fp32_vs_bf16_max_du64"] for x in by_q),
        "unguarded_g64_desync": f"{sum(x['unguarded_g64']['desync_bs'] for x in by_q)}/144",
        "unguarded_g64_idx_mis": sum(x["unguarded_g64"]["idx_mis"] for x in by_q),
        "unguarded_g128_desync": f"{sum(x['unguarded_g128']['desync_bs'] for x in by_q)}/144",
        "unguarded_g128_idx_mis": sum(x["unguarded_g128"]["idx_mis"] for x in by_q),
        "compressai_native_desync": f"{sum(x['compressai_native']['desync_bs'] for x in by_q)}/144",
        "pgv5_desync": f"{sum(x['phaseguard_pgv5']['desync_bs'] for x in by_q)}/144",
        "pgv5_sym_mis": sum(x["phaseguard_pgv5"]["sym_mis"] for x in by_q),
        "mean_overhead_vs_g128_pct": round(float(np.mean([x["phaseguard_pgv5"]["overhead_vs_g128_total_pct"] for x in by_q])), 3),
        "mean_overhead_vs_compressai_pct": round(float(np.mean([x["phaseguard_pgv5"]["overhead_vs_compressai_native_pct"] for x in by_q])), 3),
        "mean_encode_ms": round(float(np.mean([x["phaseguard_pgv5"]["encode_ms_median"] for x in by_q])), 2),
        "mean_decode_ms": round(float(np.mean([x["phaseguard_pgv5"]["decode_ms_median"] for x in by_q])), 2),
        "zero_drift_verified": sum(x["phaseguard_pgv5"]["sym_mis"] for x in by_q) == 0,
    }
    pay = {
        "benchmark": "phaseguard_pgv5_compressai_mbt2018_mean_zeroshot_2026",
        "architecture": "compressai.zoo.mbt2018_mean (stock pretrained, zero retraining)",
        "dataset": "Kodak24 (N=24, q=1..6, 144 bitstreams)",
        "environment": {"encoder": f"{torch.cuda.get_device_name(0)} CUDA FP32 (TF32=False)", "decoder": f"CPU FP32 ({platform.machine()})"},
        "pgv5_params": {"L": 64, "gs": 512, "margin": 0.002, "phase_step": "7/2048", "max_sym": msym},
        "summary": s, "by_quality": by_q, "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(pay, separators=(",", ":")), encoding="utf-8")
    print(f">>> JOB 3 SAVED {out_json} ({pay['total_elapsed_s']}s) | {s}", flush=True)
    return out_json
