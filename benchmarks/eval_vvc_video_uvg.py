"""Genuine Fraunhofer VVC (H.266) Video (Low-Delay & Random-Access) on Official 96-frame UVG 7x1080p."""

from __future__ import annotations

import argparse, concurrent.futures, json, platform, subprocess, sys, tempfile, time
from pathlib import Path
from typing import Any
import cv2, numpy as np, torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.human_judges_2026 import ColorVideoVDPJudge, TOPIQPIPALJudge
from benchmarks.standard_rd_benchmarks import CACHE_ROOT, OUT_DIR, bd_rate_pchip
from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim, get_device

UVG_NAMES = ["Beauty", "Bosphorus", "HoneyBee", "Jockey", "ReadySetGo", "ShakeNDry", "YachtRide"]
W, H = 1920, 1080
FB8 = W * H * 3 // 2


def _cmd_out(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    return (r.stdout or r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr).strip() else ""


def read_i420_rgb_u8(yuv_p: Path, n: int = 96) -> np.ndarray:
    out = np.empty((n, H, W, 3), dtype=np.uint8)
    with yuv_p.open("rb") as f:
        for i in range(n):
            buf = f.read(FB8)
            if len(buf) < FB8: return out[:i]
            out[i] = cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(H * 3 // 2, W), cv2.COLOR_YUV2RGB_I420)
    return out


def read_vvdec_rgb_u8(yuv_p: Path, n: int = 96) -> np.ndarray:
    sz = yuv_p.stat().st_size
    if sz == n * FB8: return read_i420_rgb_u8(yuv_p, n)
    assert sz == n * FB8 * 2, f"Unexpected vvdec YUV size {sz}"
    out = np.empty((n, H, W, 3), dtype=np.uint8)
    with yuv_p.open("rb") as f:
        for i in range(n):
            u8 = np.clip(np.rint(np.frombuffer(f.read(FB8 * 2), dtype=np.uint16).astype(np.float32) * 0.25), 0, 255).astype(np.uint8)
            out[i] = cv2.cvtColor(u8.reshape(H * 3 // 2, W), cv2.COLOR_YUV2RGB_I420)
    return out


def score_vid_exact(ref: np.ndarray, dec: np.ndarray, nb: int, topiq: TOPIQPIPALJudge, cvvdp: ColorVideoVDPJudge, dev: torch.device) -> dict[str, float]:
    n, h, w, _ = ref.shape
    psnrs = [float(compute_psnr(ref[i], dec[i])) for i in range(n)]
    idxs = np.linspace(0, n - 1, min(n, 12), dtype=int)
    tqs = [float(t) for i in idxs if (t := topiq.score_image(Image.fromarray(ref[i]), Image.fromarray(dec[i])).get("topiq_pipal")) is not None]
    ssims = [float(compute_ssim(ref[i], dec[i], max_side=768)) for i in idxs]
    lps = [float(compute_lpips(Image.fromarray(ref[i]), Image.fromarray(dec[i]), max_side=768)) for i in idxs]
    s0 = min(8, max(0, n - 24))
    cv = cvvdp.score_video([ref[i] for i in range(s0, min(n, s0 + 24))], [dec[i] for i in range(s0, min(n, s0 + 24))], fps=30.0, paused_sample_count=8)
    if dev.type == "mps": torch.mps.empty_cache()
    return {
        "bpp": nb * 8.0 / float(n * h * w), "mbps_30fps": nb * 8.0 / (n / 30.0) / 1e6,
        "psnr_db": float(np.mean(psnrs)), "psnr_worst_db": float(np.min(psnrs)),
        "ssim": float(np.mean(ssims)), "lpips": float(np.mean(lps)),
        "topiq_fr_pipal": float(np.mean(tqs)) if tqs else 0.0,
        "cvvdp_video_jod_30fps": float(cv["cvvdp_video_jod_30fps"] or 0.0),
        "cvvdp_paused_jod_mean": float(cv["cvvdp_paused_jod_mean"] or 0.0),
        "cvvdp_paused_jod_min": float(cv["cvvdp_paused_jod_min"] or 0.0),
    }


def encode_decode_vvenc(yuv_p: Path, qp: int, mode: str, n_frames: int = 96, vvenc: str = "vvencapp", vvdec: str = "vvdecapp") -> tuple[np.ndarray, int, float, float]:
    with tempfile.TemporaryDirectory() as tds:
        td = Path(tds); bs, dy = td / "out.266", td / "dec.yuv"
        cmd = [vvenc, "--preset", "faster", "-i", str(yuv_p), "-s", f"{W}x{H}", "-c", "yuv420", "--internal-bitdepth", "10", "-r", "30", "-f", str(n_frames), "-q", str(qp), "-v", "1", "-o", str(bs)]
        if mode == "vvc_low_delay": cmd += ["-rt", "none", "-ip", str(n_frames), "--additional", "PicReordering=0:LookAhead=0:POC0IDR=1:GOPSize=8"]
        elif mode == "vvc_random_access": cmd += ["-rt", "cra", "-ip", str(n_frames)]
        else: raise ValueError(mode)
        t0 = time.perf_counter(); r1 = subprocess.run(cmd, capture_output=True, text=True); enc_s = time.perf_counter() - t0
        if r1.returncode != 0 or not bs.exists(): raise RuntimeError(f"vvencapp {mode} qp={qp} failed: {r1.stderr}")
        t1 = time.perf_counter(); r2 = subprocess.run([vvdec, "-b", str(bs), "-o", str(dy), "-v", "1"], capture_output=True, text=True); dec_s = time.perf_counter() - t1
        if r2.returncode != 0 or not dy.exists(): raise RuntimeError(f"vvdecapp {mode} qp={qp} failed: {r2.stderr}")
        return read_vvdec_rgb_u8(dy, n_frames), int(bs.stat().st_size), enc_s, dec_s


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Fraunhofer VVC (H.266) Video LD & RA on UVG 7x1080p.")
    ap.add_argument("--uvg-dir", type=Path, default=CACHE_ROOT / "uvg_1080p_96f")
    ap.add_argument("--seq-cache-dir", type=Path, default=CACHE_ROOT / "vvc_uvg_96f_seq_cache")
    ap.add_argument("--out-json", type=Path, default=OUT_DIR / "video_vvc_h266_uvg.json")
    ap.add_argument("--n-frames", type=int, default=96)
    ap.add_argument("--vvenc", type=str, default="vvencapp"); ap.add_argument("--vvdec", type=str, default="vvdecapp")
    args = ap.parse_args()

    t_all, dev, n_f = time.perf_counter(), get_device(), int(args.n_frames)
    need = n_f * FB8; args.seq_cache_dir.mkdir(parents=True, exist_ok=True)
    uvg_paths = [(name, args.uvg_dir / f"{name}_1920x1080_{n_f}f.yuv") for name in UVG_NAMES]
    topiq, cvvdp = TOPIQPIPALJudge(device=dev), ColorVideoVDPJudge(device=dev)
    mode_specs = [("vvc_low_delay", (42, 37, 32, 27)), ("vvc_random_access", (40, 35, 30, 25))]
    all_jobs = [(mode, qp) for mode, qps in mode_specs for qp in qps]
    per_cfg: dict[tuple[str, int], list[dict[str, Any]]] = {k: [] for k in all_jobs}

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        for seq_idx, (name, yp) in enumerate(uvg_paths, 1):
            cache_p = args.seq_cache_dir / f"{name}.json"
            if cache_p.exists():
                saved_seq = json.loads(cache_p.read_text(encoding="utf-8"))
                for mode, qp in all_jobs: per_cfg[(mode, qp)].append(saved_seq[f"{mode}_{qp}"])
                continue
            assert yp.exists() and yp.stat().st_size == need, f"Missing UVG {n_f}f file: {yp}"
            t_seq = time.perf_counter(); ref = read_i420_rgb_u8(yp, n_f)
            fut = pool.submit(encode_decode_vvenc, yp, all_jobs[0][1], all_jobs[0][0], n_f, args.vvenc, args.vvdec)
            seq_rows: dict[str, Any] = {}
            for ji, (mode, qp) in enumerate(all_jobs):
                dec, nb, es, ds = fut.result()
                if ji + 1 < len(all_jobs): nm, nq = all_jobs[ji + 1]; fut = pool.submit(encode_decode_vvenc, yp, nq, nm, n_f, args.vvenc, args.vvdec)
                sc = score_vid_exact(ref, dec, nb, topiq, cvvdp, dev); sc["enc_s"], sc["dec_s"] = es, ds
                per_cfg[(mode, qp)].append(sc); seq_rows[f"{mode}_{qp}"] = sc; del dec
            cache_p.write_text(json.dumps(seq_rows, separators=(",", ":")), encoding="utf-8"); del ref
            print(f"  [UVG {seq_idx}/7 {name:10s}] done in {time.perf_counter()-t_seq:.1f}s", flush=True)

    curves: dict[str, list[dict[str, Any]]] = {}
    mkeys = ["bpp", "mbps_30fps", "psnr_db", "psnr_worst_db", "ssim", "lpips", "topiq_fr_pipal", "cvvdp_video_jod_30fps", "cvvdp_paused_jod_mean", "cvvdp_paused_jod_min"]
    for mode, qps in mode_specs:
        curves[mode] = [{"qp": int(qp), **{k: round(float(np.mean([r[k] for r in per_cfg[(mode, qp)]])), 4) for k in mkeys}, "mean_enc_s_96f": round(float(np.mean([r["enc_s"] for r in per_cfg[(mode, qp)]])), 2), "mean_dec_s_96f": round(float(np.mean([r["dec_s"] for r in per_cfg[(mode, qp)]])), 2), "total_enc_s_7clips": round(float(np.sum([r["enc_s"] for r in per_cfg[(mode, qp)]])), 1)} for qp in qps]

    uvg_ref = json.loads((OUT_DIR / "video_uvg_mcl_ablation.json").read_text(encoding="utf-8"))["datasets"]["uvg_7x1080p"]["curves"]
    mspec = [("psnr_db", False), ("ssim", False), ("lpips", True), ("topiq_fr_pipal", False), ("cvvdp_video_jod_30fps", False), ("cvvdp_paused_jod_mean", False)]
    _bdr = lambda rc, tc: {mk: bd_rate_pchip([x["bpp"] for x in rc], [x[mk] for x in rc], [x["bpp"] for x in tc], [x[mk] for x in tc], lower_is_better=lib) for mk, lib in mspec}
    bd_rate_pct = {
        "omni_video_v53_vs_vvc_low_delay": _bdr(curves["vvc_low_delay"], uvg_ref["omni_video_v53"]),
        "omni_video_v53_refiner_vs_vvc_low_delay": _bdr(curves["vvc_low_delay"], uvg_ref["omni_video_v53_refiner"]),
        "stock_dcvc_uf_htl_vs_vvc_low_delay": _bdr(curves["vvc_low_delay"], uvg_ref["stock_dcvc_uf_htl"]),
        "omni_video_v53_vs_vvc_random_access": _bdr(curves["vvc_random_access"], uvg_ref["omni_video_v53"]),
        "omni_video_v53_refiner_vs_vvc_random_access": _bdr(curves["vvc_random_access"], uvg_ref["omni_video_v53_refiner"]),
        "stock_dcvc_uf_htl_vs_vvc_random_access": _bdr(curves["vvc_random_access"], uvg_ref["stock_dcvc_uf_htl"]),
        "vvc_low_delay_vs_svt_av1": _bdr(uvg_ref["svt_av1"], curves["vvc_low_delay"]),
        "vvc_low_delay_vs_x265": _bdr(uvg_ref["x265"], curves["vvc_low_delay"]),
        "vvc_random_access_vs_svt_av1": _bdr(uvg_ref["svt_av1"], curves["vvc_random_access"]),
        "vvc_random_access_vs_x265": _bdr(uvg_ref["x265"], curves["vvc_random_access"]),
        "vvc_random_access_vs_vvc_low_delay": _bdr(curves["vvc_low_delay"], curves["vvc_random_access"]),
    }

    plat = f"macOS-{_cmd_out(['sw_vers', '-productVersion'])}-{platform.machine()}" if platform.system() == "Darwin" else f"{platform.system()}-{platform.machine()}"
    payload = {"benchmark": "standard_video_vvc_h266_uvg", "platform": plat, "device_judges": str(dev), "encoder": _cmd_out([args.vvenc, "--version"]), "decoder": _cmd_out([args.vvdec, "--version"]), "dataset": "uvg_7x1080p", "n_frames": n_f, "sequences": UVG_NAMES, "configs": {"vvc_low_delay": {"preset": "faster", "internal_bitdepth": 10, "intra_period": n_f, "causal": True, "qps": [42, 37, 32, 27]}, "vvc_random_access": {"preset": "faster", "internal_bitdepth": 10, "intra_period": n_f, "causal": False, "qps": [40, 35, 30, 25]}}, "curves": curves, "bd_rate_pct": bd_rate_pct, "total_elapsed_s": round(time.perf_counter() - t_all, 1)}
    args.out_json.parent.mkdir(parents=True, exist_ok=True); args.out_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f">>> SAVED {args.out_json} ({args.out_json.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
