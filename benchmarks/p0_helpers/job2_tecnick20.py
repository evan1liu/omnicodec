"""Job 2: Strictly Unseen Tecnick N=20 Native Full-Res (1200x1200) Image Benchmark."""
from __future__ import annotations

import concurrent.futures, gc, json, os, sys, tempfile, time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/workspace/omnicodec") if Path("/workspace/omnicodec/omnicodec").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np, torch
from PIL import Image
from benchmarks.eval_neural_baselines_img_audio import IMG_METRICS, NativeFullResImageEval, _bd_matrix, _bin_search_img_ext, _nbytes
from benchmarks.eval_video_fullrigor_baselines import _cmd_line
from benchmarks.eval_vvc_intra import _decode_vvc, _encode_vvc_only, rgb_to_yuv420_bt709_10bit
from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable


def _vvc_img_qp(args: tuple[Path, int, str, str]) -> tuple[np.ndarray, float]:
    p, qp, ve, vd = args
    u = np.asarray(Image.open(p).convert("RGB"), np.uint8)
    oh, ow = u.shape[:2]
    ry, pw, ph = rgb_to_yuv420_bt709_10bit(u)
    with tempfile.TemporaryDirectory() as tds:
        td = Path(tds)
        iy = td / "i.yuv"
        iy.write_bytes(ry)
        bpp, _, bs = _encode_vvc_only(iy, pw, ph, ow, oh, qp, td, vvenc=ve, threads=1, qpa=1)
        return _decode_vvc(bs, pw, ph, ow, oh, td, vvdec=vd, threads=1), float(bpp)


def _avif_img_q(args: tuple[Path, int]) -> tuple[np.ndarray, float]:
    import io
    p, q = args
    im = Image.open(p).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="AVIF", quality=q, speed=6)
    raw = buf.getvalue()
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8), len(raw) * 8.0 / float(im.width * im.height)


def _jxl_img_d(args: tuple[Path, float]) -> tuple[np.ndarray, float]:
    import subprocess
    p, d = args
    im = Image.open(p).convert("RGB")
    with tempfile.TemporaryDirectory() as tds:
        td = Path(tds)
        oj, op = td / "a.jxl", td / "a.png"
        subprocess.run(["cjxl", str(p), str(oj), "-d", f"{d:.3f}", "-e", "7", "--num_threads=1"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["djxl", str(oj), str(op), "--num_threads=1"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return np.asarray(Image.open(op).convert("RGB"), dtype=np.uint8), oj.stat().st_size * 8.0 / float(im.width * im.height)


def run_job2_tecnick20(out_json: Path, wdir: Path, mdir: Path, ve: str = "vvencapp", vd: str = "vvdecapp") -> Path:
    print("\n=== JOB 2: STRICTLY UNSEEN TECNICK N=20 NATIVE 1200x1200 BENCHMARK ===", flush=True)
    from huggingface_hub import snapshot_download

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ir = wdir / "image_sets"
    if len(list((ir / "tecnick").glob("*.png")) if (ir / "tecnick").exists() else []) < 20:
        snapshot_download("SCU-VIP-Lab/compression-eval-datasets", repo_type="dataset", local_dir=str(ir), allow_patterns=["tecnick/*.png"])
    sel = sorted((ir / "tecnick").glob("*.png"))[::2][:20]
    assert len(sel) == 20, f"Expected 20 Tecnick images, got {len(sel)}"
    items = [(p, np.asarray(Image.open(p).convert("RGB"), np.uint8)) for p in sel]
    st_dir = wdir / "stock_pulse/pulse-l-perceptual"
    if not (st_dir / "model.pt").exists():
        snapshot_download("zhaoyangjia/PULSE", repo_type="model", local_dir=str(wdir / "stock_pulse"), allow_patterns=["pulse-l-perceptual/*"])
    ensure_pulse_importable()
    from codec.checkpoint import load_model

    ev = NativeFullResImageEval(dev)
    cdir = wdir / "tecnick20_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    curves: dict[str, list[dict[str, Any]]] = {}
    nw = max(2, min(10, (os.cpu_count() or 8) - 1))

    def _cget(k: str) -> list[dict[str, Any]] | None:
        p = cdir / f"{k}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _cput(k: str, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        (cdir / f"{k}.json").write_text(json.dumps(v, separators=(",", ":")), encoding="utf-8")
        return v

    def _agg(ex: dict[str, Any], rows: list[dict[str, float]], ext: dict[str, Any] | None = None) -> dict[str, Any]:
        return {**ex, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}, **(ext or {})}

    # 1 & 2. OmniImage-V5.5 (both raw bitstream bpp & .omni container bpp) + Stock PULSE-L
    for cn, bdir, do_c in [("omni_image_v55", mdir / "omni_image_v5_pulse", True), ("stock_pulse_l", st_dir, False)]:
        if (cached := _cget(cn)) is not None and (not do_c or _cget("omni_image_v55_container") is not None):
            curves[cn] = cached
            if do_c:
                curves["omni_image_v55_container"] = _cget("omni_image_v55_container") or []
            print(f"  [Tecnick20 {cn:16s}] loaded from cache ({len(cached)} pts)", flush=True)
            continue
        mod = OmniImageV5PulseROI(load_model(bdir, device=dev, entropy=True)).to(dev).eval()
        crv, crv_c = [], []
        for qp in range(8):
            tq, rows, cbpps, ovs = time.perf_counter(), [], [], []
            for _, u in items:
                pl, mt = mod.compress_rgb_u8(u, qp=qp, use_roi=False)
                dec = mod.decompress_rgb_u8(pl, use_refiner=False)
                rows.append(ev.score(u, dec, float(mt["bpp"])))
                if do_c:
                    c = OmniContainer(header=OmniHeader(
                        route=OmniRoute.IMAGE_PHOTO, quality=32, width=int(u.shape[1]), height=int(u.shape[0]),
                        model_id="omni-image-v5.5-e2e-pulse-rans",
                        extra={"engine": "omni-image-v5", "pure_neural_v5": True, "pulse_qp": qp},
                    ))
                    c.add_chunk(ChunkType.BASE_SCAFFOLD, pl, compress=False)
                    cb = len(c.to_bytes())
                    cbpps.append(cb * 8.0 / float(u.shape[0] * u.shape[1]))
                    ovs.append(cb - len(pl))
            ext_d = (
                {"container_bpp": round(float(np.mean(cbpps)), 4), "container_overhead_bytes": round(float(np.mean(ovs)), 1), "elapsed_s": round(time.perf_counter() - tq, 1)}
                if do_c else {"elapsed_s": round(time.perf_counter() - tq, 1)}
            )
            pt = _agg({"qp": qp}, rows, ext_d)
            crv.append(pt)
            if do_c:
                crv_c.append({**pt, "bpp": pt["container_bpp"], "raw_bitstream_bpp": pt["bpp"]})
            print(f"  [Tecnick20 {cn:16s} qp={qp}] bpp={pt['bpp']:.4f}" + (f" (omni={pt['container_bpp']:.4f})" if do_c else "") + f" PSNR={pt['psnr_db']:.2f} SSIM={pt['ssim']:.4f} LPIPS={pt['lpips']:.4f} DISTS={pt['dists']:.4f} TOPIQ={pt['topiq_fr_pipal']:.4f} JOD={pt['cvvdp_jod_std']:.3f}/{pt['cvvdp_jod_zoom']:.3f}", flush=True)
        curves[cn] = _cput(cn, crv)
        if do_c:
            curves["omni_image_v55_container"] = _cput("omni_image_v55_container", crv_c)
        del mod; gc.collect(); torch.cuda.empty_cache()

    # 3. Meta MS-ILLM (6 QPs) — run in isolated subprocess to avoid pybind11 RansEncoder clash with MLCodec_extensions_cpp
    ms_json = wdir / "tecnick20_msillm.json"
    ms_script = f"""import gc, json, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, {str(REPO_ROOT)!r})
from benchmarks.eval_neural_baselines_img_audio import NativeFullResImageEval, _nbytes
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ev = NativeFullResImageEval(dev)
items = [(Path(p), np.asarray(Image.open(p).convert("RGB"), np.uint8)) for p in {[str(p) for p in sel]!r}]
out = []
for q in range(1, 7):
    tq = time.perf_counter()
    m = torch.hub.load("facebookresearch/NeuralCompression", f"msillm_quality_{{q}}", pretrained=True, trust_repo=True).eval()
    m.update(force=True); m = m.to(dev); m.update_tensor_devices("compress")
    rows = []
    for _, u in items:
        h, w = u.shape[:2]
        x = torch.from_numpy(u.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
        with torch.no_grad():
            cp = m.compress(x, force_cpu=False)
            dc = m.decompress(cp, force_cpu=False)[:, :, :h, :w].clamp(0, 1).cpu()
            nb = _nbytes(cp.latent_strings) + _nbytes(cp.hyper_latent_strings)
        rows.append(ev.score(u, (dc[0] * 255.0).round().clamp(0, 255).byte().permute(1, 2, 0).numpy(), nb * 8.0 / float(h * w)))
    pt = {{"quality": q, **{{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}}, "elapsed_s": round(time.perf_counter() - tq, 1)}}
    out.append(pt)
    print(f"  [Tecnick20 ms_illm          q={{q}} ] bpp={{pt['bpp']:.4f}} PSNR={{pt['psnr_db']:.2f}} SSIM={{pt['ssim']:.4f}} LPIPS={{pt['lpips']:.4f}} DISTS={{pt['dists']:.4f}} TOPIQ={{pt['topiq_fr_pipal']:.4f}} JOD={{pt['cvvdp_jod_std']:.3f}}/{{pt['cvvdp_jod_zoom']:.3f}}", flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
Path({str(ms_json)!r}).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
"""
    if not ms_json.exists():
        import subprocess
        (wdir / "_run_msillm.py").write_text(ms_script, encoding="utf-8")
        subprocess.run([sys.executable, str(wdir / "_run_msillm.py")], check=True)
    curves["ms_illm"] = json.loads(ms_json.read_text(encoding="utf-8"))

    # 4. VVC (H.266) Intra (5 fixed QPs spanning ~0.12-0.85 bpp for full BD-Rate overlap)
    if (cached := _cget("vvc_h266_intra")) is not None:
        curves["vvc_h266_intra"] = cached
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=nw) as pool:
            vvc_c = []
            for qp in (45, 40, 35, 30, 26):
                qkey = f"vvc_qp{qp}"
                if (qc := _cget(qkey)) is not None:
                    pt = qc[0]
                    print(f"  [Tecnick20 {'vvc_h266_intra':16s} qp={qp:2d}] cached bpp={pt['bpp']:.4f}", flush=True)
                else:
                    tq = time.perf_counter()
                    decs = list(pool.map(_vvc_img_qp, [(p, qp, ve, vd) for p, _ in items]))
                    pt = _agg({"qp": qp}, [ev.score(u, d, b) for (_, u), (d, b) in zip(items, decs)], {"elapsed_s": round(time.perf_counter() - tq, 1)})
                    _cput(qkey, [pt])
                    print(f"  [Tecnick20 {'vvc_h266_intra':16s} qp={qp:2d}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f} LPIPS={pt['lpips']:.4f} DISTS={pt['dists']:.4f} TOPIQ={pt['topiq_fr_pipal']:.4f} JOD={pt['cvvdp_jod_std']:.3f}/{pt['cvvdp_jod_zoom']:.3f} [{pt['elapsed_s']}s]", flush=True)
                vvc_c.append(pt)
        curves["vvc_h266_intra"] = _cput("vvc_h266_intra", vvc_c)

    # 5 & 6. AVIF (6 fixed QPs ~0.10-1.00) & JPEG XL (cjxl -e 7, 6 fixed distances ~0.15-1.00)
    with concurrent.futures.ThreadPoolExecutor(max_workers=nw) as pool:
        if (cached := _cget("avif")) is not None:
            curves["avif"] = cached
        else:
            cc_ = []
            for q in (24, 38, 52, 65, 76, 86):
                tq = time.perf_counter()
                decs = list(pool.map(_avif_img_q, [(p, q) for p, _ in items]))
                pt = _agg({"quality": q}, [ev.score(u, d, b) for (_, u), (d, b) in zip(items, decs)], {"elapsed_s": round(time.perf_counter() - tq, 1)})
                cc_.append(pt)
                print(f"  [Tecnick20 {'avif':16s} q={q:2d} ] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f} LPIPS={pt['lpips']:.4f} DISTS={pt['dists']:.4f} TOPIQ={pt['topiq_fr_pipal']:.4f} JOD={pt['cvvdp_jod_std']:.3f}/{pt['cvvdp_jod_zoom']:.3f} [{pt['elapsed_s']}s]", flush=True)
            curves["avif"] = _cput("avif", cc_)

        if (cached := _cget("jxl")) is not None:
            curves["jxl"] = cached
        else:
            cc_ = []
            for d in (5.5, 3.5, 2.2, 1.4, 0.85, 0.45):
                tq = time.perf_counter()
                decs = list(pool.map(_jxl_img_d, [(p, d) for p, _ in items]))
                pt = _agg({"distance": d}, [ev.score(u, d_, b) for (_, u), (d_, b) in zip(items, decs)], {"elapsed_s": round(time.perf_counter() - tq, 1)})
                cc_.append(pt)
                print(f"  [Tecnick20 {'jxl':16s} d={d:.2f}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f} LPIPS={pt['lpips']:.4f} DISTS={pt['dists']:.4f} TOPIQ={pt['topiq_fr_pipal']:.4f} JOD={pt['cvvdp_jod_std']:.3f}/{pt['cvvdp_jod_zoom']:.3f} [{pt['elapsed_s']}s]", flush=True)
            curves["jxl"] = _cput("jxl", cc_)

    refs = ("stock_pulse_l", "ms_illm", "vvc_h266_intra", "avif", "jxl")
    pairs = (
        [(f"omni_v55_vs_{r}", r, "omni_image_v55") for r in refs]
        + [(f"omni_v55_container_vs_{r}", r, "omni_image_v55_container") for r in refs]
        + [("omni_v55_container_vs_raw", "omni_image_v55", "omni_image_v55_container")]
        + [(f"ms_illm_vs_{r}", r, "ms_illm") for r in ("stock_pulse_l", "vvc_h266_intra", "avif", "jxl")]
        + [(f"vvc_h266_intra_vs_{r}", r, "vvc_h266_intra") for r in ("avif", "jxl")]
    )
    bdr, diag = _bd_matrix(curves, pairs, "bpp", IMG_METRICS, 0.05)
    pay = {
        "benchmark": "image_unseen_tecnick20_native_fullres_2026",
        "dataset": {
            "name": "Tecnick TESTIMAGES RGB_OR_1200x1200 (SCU-VIP-Lab/compression-eval-datasets/tecnick)",
            "selection_rule": "sorted(40 official 1200x1200 RGB PNGs)[::2][:20]",
            "n_images": 20, "native_resolution": "1200x1200",
            "zero_overlap_verified": "Strictly disjoint from Kodak24, CLIC2021_valid, and train_image_v55_sweep.py (DIV2K/COCO/Flickr2K/WaveUI/WikiArt/TextVQA/DocVQA).",
            "selected_images": [p.name for p in sel],
        },
        "environment": {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev),
            "vvenc": _cmd_line([ve, "--version"]), "vvdec": _cmd_line([vd, "--version"]), "cjxl": _cmd_line(["cjxl", "--version"]),
        },
        "resolution_policy": "100% native 1200x1200 PSNR/SSIM/LPIPS/DISTS/TOPIQ-FR-PIPAL (test_img_size=None)/ColorVideoVDP (ppd=60 & ppd=24).",
        "bd_rate_policy": {"pareto_monotone": True, "min_overlap_frac_guard": 0.05},
        "curves": curves, "bd_rate_pct": bdr, "bd_rate_diagnostics": diag,
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(pay, separators=(",", ":")), encoding="utf-8")
    del ev; gc.collect(); torch.cuda.empty_cache()
    print(f">>> JOB 2 SAVED {out_json} ({out_json.stat().st_size}B, {pay['total_elapsed_s']}s)", flush=True)
    for k in ("omni_v55_vs_stock_pulse_l", "omni_v55_vs_ms_illm", "omni_v55_vs_vvc_h266_intra", "omni_v55_vs_avif", "omni_v55_vs_jxl", "omni_v55_container_vs_stock_pulse_l"):
        print(f"  BD-Rate {k:38s}: {bdr.get(k)}", flush=True)
    return out_json
