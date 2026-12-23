"""Genuine Fraunhofer VVC (H.266) Intra Anchor via vvencapp/vvdecapp on Kodak24 & CLIC2021_valid."""

from __future__ import annotations

import argparse, concurrent.futures, json, math, platform, subprocess, sys, tempfile, time
from pathlib import Path
from typing import Any
import cv2, numpy as np, pyiqa, torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.human_judges_2026 import ColorVideoVDPJudge, TOPIQPIPALJudge
from benchmarks.standard_rd_benchmarks import CACHE_ROOT, OUT_DIR, bd_rate_pchip
from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim, get_device

TARGETS = (0.15, 0.25, 0.35, 0.50)


def _cmd_out(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    return (r.stdout or r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr).strip() else ""


def rgb_to_yuv420_bt709_10bit(rgb_u8: np.ndarray) -> tuple[bytes, int, int]:
    h, w, _ = rgb_u8.shape
    ph, pw = (h + 1) // 2 * 2, (w + 1) // 2 * 2
    if ph != h or pw != w:
        rgb_u8 = np.pad(rgb_u8, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    r, g, b = (rgb_u8[..., c].astype(np.float64) / 255.0 for c in range(3))
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb2 = ((b - y) / 1.8556).reshape(ph // 2, 2, pw // 2, 2).mean(axis=(1, 3))
    cr2 = ((r - y) / 1.5748).reshape(ph // 2, 2, pw // 2, 2).mean(axis=(1, 3))
    yq = np.clip(np.round(y * 1023.0), 0, 1023).astype(np.uint16)
    cbq = np.clip(np.round(cb2 * 1023.0 + 512.0), 0, 1023).astype(np.uint16)
    crq = np.clip(np.round(cr2 * 1023.0 + 512.0), 0, 1023).astype(np.uint16)
    return yq.tobytes() + cbq.tobytes() + crq.tobytes(), pw, ph


def yuv420_10bit_to_rgb_bt709(raw: bytes, pw: int, ph: int, orig_w: int, orig_h: int) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint16); ny, nc = pw * ph, (pw // 2) * (ph // 2)
    y = arr[:ny].reshape(ph, pw).astype(np.float64) / 1023.0
    cb_u = cv2.resize((arr[ny : ny + nc].reshape(ph // 2, pw // 2).astype(np.float64) - 512.0) / 1023.0, (pw, ph), interpolation=cv2.INTER_CUBIC)
    cr_u = cv2.resize((arr[ny + nc : ny + 2 * nc].reshape(ph // 2, pw // 2).astype(np.float64) - 512.0) / 1023.0, (pw, ph), interpolation=cv2.INTER_CUBIC)
    rgb = np.stack([y + 1.5748 * cr_u, y - 0.187324 * cb_u - 0.468124 * cr_u, y + 1.8556 * cb_u], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)[:orig_h, :orig_w]


def _encode_vvc_only(in_yuv: Path, pw: int, ph: int, orig_w: int, orig_h: int, qp: int, td: Path, vvenc: str = "vvencapp", threads: int = 2, qpa: int = 1) -> tuple[float, int, Path]:
    bs = td / f"q{qp}.266"
    r = subprocess.run([vvenc, "--preset", "medium", "-i", str(in_yuv), "-s", f"{pw}x{ph}", "-c", "yuv420_10", "--internal-bitdepth", "10", "-f", "1", "-q", str(qp), "--qpa", str(qpa), "-t", str(threads), "-v", "1", "-o", str(bs)], capture_output=True, text=True)
    if r.returncode != 0 or not bs.exists(): raise RuntimeError(f"vvencapp failed qp={qp}: {r.stderr}")
    nb = int(bs.stat().st_size)
    return nb * 8.0 / float(orig_w * orig_h), nb, bs


def _decode_vvc(bs: Path, pw: int, ph: int, orig_w: int, orig_h: int, td: Path, vvdec: str = "vvdecapp", threads: int = 2) -> np.ndarray:
    dy = td / f"{bs.stem}.yuv"
    r = subprocess.run([vvdec, "-b", str(bs), "-o", str(dy), "-t", str(threads), "-v", "1"], capture_output=True, text=True)
    if r.returncode != 0 or not dy.exists(): raise RuntimeError(f"vvdecapp failed {bs}: {r.stderr}")
    return yuv420_10bit_to_rgb_bt709(dy.read_bytes(), pw, ph, orig_w, orig_h)


def encode_image_all_targets(args: tuple[Path, Path, int, int, str, str]) -> dict[str, Any]:
    img_p, out_dir, threads, init_qp, vvenc, vvdec = args
    meta_p = out_dir / f"{img_p.stem}_meta.json"
    if meta_p.exists():
        saved = json.loads(meta_p.read_text(encoding="utf-8"))
        if all(Path(saved["targets"][str(tb)]["dec_path"]).exists() for tb in TARGETS): return saved
    rgb = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
    orig_h, orig_w, _ = rgb.shape; raw_yuv, pw, ph = rgb_to_yuv420_bt709_10bit(rgb)
    cache: dict[int, tuple[float, int, Path]] = {}
    with tempfile.TemporaryDirectory() as tds:
        td = Path(tds); in_yuv = td / "in.yuv"; in_yuv.write_bytes(raw_yuv)
        def probe(qp: int) -> float:
            qp = max(8, min(63, int(qp)))
            if qp not in cache: cache[qp] = _encode_vvc_only(in_yuv, pw, ph, orig_w, orig_h, qp, td, vvenc=vvenc, threads=threads, qpa=1)
            return cache[qp][0]
        probe(init_qp); chosen_qps: dict[float, int] = {}
        for tb in sorted(TARGETS, reverse=True):
            q0, (b0, _, _) = min(cache.items(), key=lambda kv: abs(math.log(max(kv[1][0], 1e-6)) - math.log(tb)))
            q_cur = max(8, min(63, int(round(q0 + 6.0 * math.log2(max(b0, 1e-6) / tb))))); b_cur = probe(q_cur)
            for _ in range(14):
                if b_cur > tb and q_cur < 63:
                    step = max(1, int(round(5.0 * math.log2(b_cur / tb)))) if b_cur > 1.30 * tb else 1
                    q_nxt = min(63, q_cur + step); b_nxt = probe(q_nxt)
                    if b_nxt <= tb:
                        lo_q, hi_q = q_cur, q_nxt
                        while hi_q - lo_q > 1:
                            mid = (lo_q + hi_q) // 2
                            if probe(mid) > tb: lo_q = mid
                            else: hi_q = mid
                        break
                    q_cur, b_cur = q_nxt, b_nxt
                elif b_cur < tb and q_cur > 8:
                    step = max(1, int(round(5.0 * math.log2(tb / b_cur)))) if tb > 1.30 * b_cur else 1
                    q_nxt = max(8, q_cur - step); b_nxt = probe(q_nxt)
                    if b_nxt >= tb:
                        lo_q, hi_q = q_nxt, q_cur
                        while hi_q - lo_q > 1:
                            mid = (lo_q + hi_q) // 2
                            if probe(mid) > tb: lo_q = mid
                            else: hi_q = mid
                        break
                    q_cur, b_cur = q_nxt, b_nxt
                else: break
            chosen_qps[tb] = min(cache.keys(), key=lambda q: abs(cache[q][0] - tb))
        dec_by_qp: dict[int, np.ndarray] = {}; targets_out: dict[str, Any] = {}
        for tb in TARGETS:
            q = chosen_qps[tb]; bpp, nb, bs = cache[q]
            if q not in dec_by_qp: dec_by_qp[q] = _decode_vvc(bs, pw, ph, orig_w, orig_h, td, vvdec=vvdec, threads=threads)
            dp = out_dir / f"{img_p.stem}_t{int(round(tb * 100)):02d}.png"; Image.fromarray(dec_by_qp[q]).save(dp)
            targets_out[str(tb)] = {"qp": int(q), "bpp": float(bpp), "bytes": int(nb), "dec_path": str(dp)}
    res = {"name": img_p.name, "path": str(img_p), "width": orig_w, "height": orig_h, "n_probes": len(cache), "targets": targets_out}
    meta_p.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8"); return res


def run_qp1_color_sanity(img_root: Path, vvenc: str, vvdec: str) -> list[dict[str, Any]]:
    rows = []
    with tempfile.TemporaryDirectory() as tds:
        td = Path(tds)
        for fn in ("kodim01.png", "kodim02.png", "kodim03.png", "kodim07.png"):
            im = Image.open(img_root / "kodak" / fn).convert("RGB"); rgb = np.asarray(im, dtype=np.uint8)
            raw, pw, ph = rgb_to_yuv420_bt709_10bit(rgb); iy = td / "i.yuv"; iy.write_bytes(raw)
            bpp, _, bs = _encode_vvc_only(iy, pw, ph, im.width, im.height, 1, td, vvenc=vvenc, threads=4, qpa=0)
            dec = _decode_vvc(bs, pw, ph, im.width, im.height, td, vvdec=vvdec, threads=4)
            y_in = np.frombuffer(raw, np.uint16)[: pw * ph].astype(np.float64)
            y_de = np.frombuffer((td / "q1.yuv").read_bytes(), np.uint16)[: pw * ph].astype(np.float64)
            y_psnr = 10.0 * np.log10((1023.0**2) / max(float(np.mean((y_in - y_de) ** 2)), 1e-12))
            rows.append({"image": fn, "qp": 1, "bpp": round(bpp, 4), "y_psnr_db": round(y_psnr, 2), "rgb_psnr_db": round(float(compute_psnr(rgb, dec)), 2), "mean_rgb_bias": round(float(np.mean(dec.astype(np.float32) - rgb.astype(np.float32))), 4)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Fraunhofer VVC (H.266) Intra on Kodak24 & CLIC2021_valid.")
    ap.add_argument("--img-root", type=Path, default=CACHE_ROOT / "image_sets")
    ap.add_argument("--work-cache", type=Path, default=CACHE_ROOT / "vvc_intra_cache")
    ap.add_argument("--out-json", type=Path, default=OUT_DIR / "image_vvc_h266.json")
    ap.add_argument("--vvenc", type=str, default="vvencapp"); ap.add_argument("--vvdec", type=str, default="vvdecapp")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    t_all, dev = time.perf_counter(), get_device()
    sanity = run_qp1_color_sanity(args.img_root, args.vvenc, args.vvdec)
    topiq, cvvdp, dists_m = TOPIQPIPALJudge(device=dev), ColorVideoVDPJudge(device=dev), pyiqa.create_metric("dists", device=dev, as_loss=False)

    def score_pair(orig: Image.Image, dec: Image.Image, bpp: float, qp: int) -> dict[str, float]:
        r = {"bpp": float(bpp), "qp": float(qp), "psnr_db": float(compute_psnr(orig, dec)), "ssim": float(compute_ssim(orig, dec, max_side=1024)), "lpips": float(compute_lpips(orig, dec, max_side=1024))}
        o_t, d_t = (torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev) for im in (orig, dec))
        with torch.no_grad(): r["dists"] = float(dists_m(d_t, o_t).mean().item())
        if (t := topiq.score_image(orig, dec).get("topiq_pipal")) is not None: r["topiq_fr_pipal"] = float(t)
        c = cvvdp.score_image(orig, dec)
        for k in ("cvvdp_jod_std", "cvvdp_jod_zoom"):
            if c.get(k) is not None: r[k] = float(c[k])
        if dev.type == "mps": torch.mps.empty_cache()
        return r

    imr = json.loads((OUT_DIR / "image_matched_rate.json").read_text(encoding="utf-8"))
    mspec = [("psnr_db", False), ("ssim", False), ("lpips", True), ("dists", True), ("topiq_fr_pipal", False), ("cvvdp_jod_std", False), ("cvvdp_jod_zoom", False)]
    datasets_out: dict[str, Any] = {}
    for dn, subdir, lim, init_qp in [("kodak24", "kodak", 24, 40), ("clic2021_valid", "clic2021_valid", 41, 32)]:
        paths = sorted((args.img_root / subdir).glob("*.png"))[:lim]; dec_dir = args.work_cache / dn; dec_dir.mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            encoded = list(ex.map(encode_image_all_targets, [(p, dec_dir, args.threads, init_qp, args.vvenc, args.vvdec) for p in paths]))
        vvc_curve = []
        for tb in TARGETS:
            rows = [score_pair(Image.open(e["path"]).convert("RGB"), Image.open(e["targets"][str(tb)]["dec_path"]).convert("RGB"), e["targets"][str(tb)]["bpp"], e["targets"][str(tb)]["qp"]) for e in encoded]
            vvc_curve.append({"target_bpp": tb, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}})
        ref_curves = imr["datasets"][dn]["curves"]
        _bdr = lambda rc, tc: {mk: bd_rate_pchip([x["bpp"] for x in rc], [x[mk] for x in rc], [x["bpp"] for x in tc], [x[mk] for x in tc], lower_is_better=lib) for mk, lib in mspec if mk in rc[0] and mk in tc[0]}
        datasets_out[dn] = {"n_images": len(paths), "curve_vvc_h266_intra": vvc_curve, "bd_rate_pct": {"omni_v54_vs_vvc_h266_intra": _bdr(vvc_curve, ref_curves["omni_image_v54"]), "stock_pulse_l_vs_vvc_h266_intra": _bdr(vvc_curve, ref_curves["stock_pulse_l"]), "vvc_h266_intra_vs_avif": _bdr(ref_curves["avif"], vvc_curve), "vvc_h266_intra_vs_jxl": _bdr(ref_curves["jxl"], vvc_curve), "vvc_h266_intra_vs_webp": _bdr(ref_curves["webp"], vvc_curve)}}

    plat = f"macOS-{_cmd_out(['sw_vers', '-productVersion'])}-{platform.machine()}" if platform.system() == "Darwin" else f"{platform.system()}-{platform.machine()}"
    payload = {"benchmark": "standard_image_vvc_h266_intra", "platform": plat, "device_judges": str(dev), "encoder": _cmd_out([args.vvenc, "--version"]), "decoder": _cmd_out([args.vvdec, "--version"]), "config": {"preset": "medium", "frames": 1, "pixel_format": "yuv420_10", "internal_bitdepth": 10, "color_matrix": "bt709_full_range_zero_bias", "qpa": 1, "rate_matching": "exact_integer_qp_log_linear_binary_search"}, "qp1_color_sanity": sanity, "datasets": datasets_out, "total_elapsed_s": round(time.perf_counter() - t_all, 1)}
    args.out_json.parent.mkdir(parents=True, exist_ok=True); args.out_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f">>> SAVED {args.out_json} ({args.out_json.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
