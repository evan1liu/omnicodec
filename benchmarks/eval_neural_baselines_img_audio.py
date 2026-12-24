"""Track 4: Full-Res Image & Single-Machine Audio External Neural Baselines Benchmark (0 Colab CUs)."""
from __future__ import annotations
import argparse, gc, importlib, importlib.machinery, io, json, math, os, platform, struct, subprocess, sys, tempfile, time, types
from pathlib import Path
from typing import Any
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("MKL_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2"); os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
REPO_ROOT = Path(__file__).resolve().parents[1]; [sys.path.append(_p) for _p in [str(REPO_ROOT), *(str(s) for s in sorted((REPO_ROOT / ".venv/lib").glob("python*/site-packages")))] if _p not in sys.path]
import numpy as np, soundfile as sf, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from scipy.signal import resample_poly
from skimage.metrics import structural_similarity as skimage_ssim
if not hasattr(torch.jit, "script"): setattr(torch.jit, "script", lambda fn, *a, **kw: fn)
try: importlib.import_module("pillow_avif")
except Exception: pass
from benchmarks.eval_vvc_intra import _decode_vvc, _encode_vvc_only, rgb_to_yuv420_bt709_10bit
from benchmarks.eval_xhe_aac_mac import LocalAudiobox, LocalCLAP, _cmd_out, _enc_dec_mac, _summarize, load_eval_stocks_30
from benchmarks.standard_rd_benchmarks import CACHE_ROOT, OUT_DIR, _mel_embed, bd_rate_pchip_checked, encode_decode_opus, encode_decode_raw_dac_stereo
SCRATCH = Path(os.environ.get("OMNI_BENCH_CACHE", str(Path(tempfile.gettempdir()) / "omnicodec_bench_cache"))); IMG_METRICS = [("psnr_db", False), ("ssim", False), ("lpips", True), ("dists", True), ("topiq_fr_pipal", False), ("cvvdp_jod_std", False), ("cvvdp_jod_zoom", False)]; AUDIO_METRICS = [("audiobox_pq", False), ("clap_fad", True), ("mr_stft_log_l1", True), ("si_sdr_lr_db", False), ("ms_side_corr", False)]
_clr = lambda dev: (torch.mps.empty_cache(), time.sleep(0.03)) if dev.type == "mps" else None
_cget = lambda d, k: json.loads((d / f"{k}.json").read_text(encoding="utf-8")) if (d / f"{k}.json").exists() else None
def _cput(d: Path, k: str, v: dict[str, Any]) -> None: d.mkdir(parents=True, exist_ok=True); t = d / f"{k}.json.tmp"; t.write_text(json.dumps(v, separators=(",", ":")), encoding="utf-8"); t.replace(d / f"{k}.json")
def _nbytes(o: Any) -> int: return len(o) if isinstance(o, (bytes, bytearray)) else (sum(_nbytes(z) for z in o) if isinstance(o, (list, tuple)) else 0)
_pad_st = lambda a, n: np.clip((np.pad(a, ((0, 0), (0, n - a.shape[1])), mode="edge") if a.shape[1] < n else a)[:, :n], -1.0, 1.0).astype(np.float32)

def _bd_matrix(curves: dict[str, list[dict[str, Any]]], pairs: list[tuple[str, str, str]], rk: str, mspecs: list[tuple[str, bool]], min_ov: float) -> tuple[dict[str, Any], dict[str, Any]]:
    bdr_all, diag_all = {}, {}
    for pn, ref_k, test_k in pairs:
        bdr, diag = {}, {}
        for mk, lib in mspecs:
            r_pts = [(float(p[rk]), float(p[mk])) for p in curves[ref_k] if p.get(mk) is not None and p.get(rk) is not None]
            t_pts = [(float(p[rk]), float(p[mk])) for p in curves[test_k] if p.get(mk) is not None and p.get(rk) is not None]
            if len(r_pts) < 2 or len(t_pts) < 2: bdr[mk], diag[mk] = None, {"bd_rate": None, "status": "missing"}; continue
            rr, qr = map(list, zip(*r_pts)); rt, qt = map(list, zip(*t_pts)); val, ov_s, ov_f = bd_rate_pchip_checked(rr, qr, rt, qt, lower_is_better=lib, min_overlap_frac=min_ov)
            st = "valid" if (val is not None and ov_f >= 0.10) else ("marginal_5_10pct" if val is not None else ("micro_overlap_rejected" if ov_s > 1e-6 else "no_overlap"))
            bdr[mk], diag[mk] = val, {"bd_rate": val, "overlap_span": ov_s, "overlap_frac": ov_f, "passes_10pct": bool(val is not None and ov_f >= 0.10), "ref_q": [round(min(qr), 4), round(max(qr), 4)], "test_q": [round(min(qt), 4), round(max(qt), 4)], "status": st}
        bdr_all[pn], diag_all[pn] = bdr, diag
    return bdr_all, diag_all

class NativeFullResImageEval:
    def __init__(self, dev: torch.device) -> None:
        import lpips, pycvvdp, pyiqa
        self.dev, orig_load = dev, torch.load; setattr(torch, "load", lambda *a, **kw: orig_load(*a, **{**kw, "weights_only": kw.get("weights_only", False)}))
        try: self.lpips = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
        finally: setattr(torch, "load", orig_load)
        self.dists, self.topiq = pyiqa.create_metric("dists", device=dev, as_loss=False), pyiqa.create_metric("topiq_fr-pipal", device=dev, as_loss=False)
        assert getattr(self.topiq.net, "test_img_size", None) is None
        self.cv_std, self.cv_zoom = pycvvdp.cvvdp(display_name="standard_4k", device=dev), pycvvdp.cvvdp(display_name="standard_4k", display_geometry=pycvvdp.vvdp_display_geometry([3840, 2160], ppd=24.0), device=dev)
    @torch.no_grad()
    def score(self, o: np.ndarray, d: np.ndarray, bpp: float) -> dict[str, float]:
        if d.shape != o.shape: d = np.asarray(Image.fromarray(d).resize((o.shape[1], o.shape[0]), Image.Resampling.LANCZOS), dtype=np.uint8)
        mse, ms = float(np.mean((o.astype(np.float64) - d.astype(np.float64)) ** 2)), min(o.shape[0], o.shape[1])
        ot, dt = (torch.from_numpy(x.astype(np.float32) * (1.0 / 255.0)).permute(2, 0, 1).unsqueeze(0).to(self.dev) for x in (o, d))
        r = {"bpp": float(bpp), "psnr_db": 99.0 if mse < 1e-6 else float(10.0 * math.log10((255.0**2) / mse)), "ssim": float(skimage_ssim(o, d, win_size=min(7, ms if ms % 2 == 1 else ms - 1), channel_axis=2, data_range=255)),
             "lpips": float(self.lpips(ot * 2 - 1, dt * 2 - 1).float().item()), "dists": float(self.dists(dt, ot).float().mean().item()), "topiq_fr_pipal": float(self.topiq(dt, ot).float().mean().item()),
             "cvvdp_jod_std": float(self.cv_std.predict(dt, ot, dim_order="BCHW")[0].item()), "cvvdp_jod_zoom": float(self.cv_zoom.predict(dt, ot, dim_order="BCHW")[0].item())}
        del ot, dt; _clr(self.dev); return r

def _bin_search_img_ext(im: Image.Image, p: Path, cn: str, tb: float, td: Path) -> tuple[np.ndarray, float]:
    pix, b_err, b_dec, b_bpp = float(im.width * im.height), 1e9, np.asarray(im, dtype=np.uint8), tb
    if cn == "jxl":
        lo, hi = 0.05, 25.0
        for _ in range(10):
            mid, oj, op = 0.5 * (lo + hi), td / "a.jxl", td / "a.png"
            subprocess.run(["cjxl", str(p), str(oj), "-d", f"{mid:.4f}", "-e", "7", "--num_threads=2"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); bpp = oj.stat().st_size * 8.0 / pix
            if abs(bpp - tb) < b_err: subprocess.run(["djxl", str(oj), str(op), "--num_threads=2"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); b_err, b_dec, b_bpp = abs(bpp - tb), np.asarray(Image.open(op).convert("RGB"), dtype=np.uint8), bpp
            if abs(bpp - tb) <= 0.01 * max(tb, 0.1): break
            lo, hi = (mid, hi) if bpp > tb else (lo, mid)
        return b_dec, b_bpp
    lo_q, hi_q = 1, 100
    for _ in range(9):
        if lo_q > hi_q: break
        mq, buf = (lo_q + hi_q) // 2, io.BytesIO(); im.save(buf, format="AVIF" if cn == "avif" else "WEBP", quality=mq, **({"speed": 6} if cn == "avif" else {"method": 6}))
        raw = buf.getvalue(); bpp = len(raw) * 8.0 / pix
        if abs(bpp - tb) < b_err: b_err, b_dec, b_bpp = abs(bpp - tb), np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8), bpp
        if abs(bpp - tb) <= 0.012 * max(tb, 0.1): break
        lo_q, hi_q = (lo_q, mq - 1) if bpp > tb else (mq + 1, hi_q)
    return b_dec, b_bpp

def _vvc_target(p: Path, tb: float, vvc_dir: Path) -> tuple[np.ndarray, float]:
    meta_p = vvc_dir / f"{p.stem}_meta.json"
    if tb in (0.15, 0.25, 0.35, 0.5) and meta_p.exists(): ti = json.loads(meta_p.read_text(encoding="utf-8"))["targets"][str(tb)]; return np.asarray(Image.open(ti["dec_path"]).convert("RGB"), dtype=np.uint8), float(ti["bpp"])
    tag = f"t{int(round(tb * 100)):03d}"; dp, mp = vvc_dir / f"{p.stem}_{tag}.png", vvc_dir / f"{p.stem}_{tag}.json"
    if dp.exists() and mp.exists(): return np.asarray(Image.open(dp).convert("RGB"), dtype=np.uint8), float(json.loads(mp.read_text())["bpp"])
    rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8); oh, ow = rgb.shape[:2]; raw_yuv, pw, ph = rgb_to_yuv420_bt709_10bit(rgb); cache: dict[int, tuple[float, int, Path]] = {}
    with tempfile.TemporaryDirectory() as tds:
        td, iy = Path(tds), Path(tds) / "in.yuv"; iy.write_bytes(raw_yuv)
        def pr(q: int) -> float:
            q = max(8, min(63, int(q)))
            if q not in cache: cache[q] = _encode_vvc_only(iy, pw, ph, ow, oh, q, td, threads=2, qpa=1)
            return cache[q][0]
        lo, hi = 12, 54
        while hi - lo > 1: m = (lo + hi) // 2; lo, hi = (m, hi) if pr(m) > tb else (lo, m)
        pr(lo); pr(hi); bq = min(cache, key=lambda q: abs(cache[q][0] - tb)); bpp, nb, bs = cache[bq]; dec = _decode_vvc(bs, pw, ph, ow, oh, td, threads=2)
        vvc_dir.mkdir(parents=True, exist_ok=True); Image.fromarray(dec).save(dp); mp.write_text(json.dumps({"qp": int(bq), "bpp": float(bpp), "bytes": int(nb)})); return dec, float(bpp)

def run_image_bench(cache_dir: Path, out_json: Path, extend_vvc_clic: bool, min_ov: float) -> Path:
    from compressai.zoo import mbt2018_mean
    from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
    ensure_pulse_importable(); from codec.checkpoint import load_model
    t_all, dev, ev, icache, targets, datasets_out = time.perf_counter(), torch.device("mps" if torch.backends.mps.is_available() else "cpu"), None, cache_dir / "images_fullres", [0.10, 0.20, 0.35, 0.50, 0.75, 1.00], {}
    ev = NativeFullResImageEval(dev); img_root, stock_dir, v55_dir = CACHE_ROOT / "image_sets", CACHE_ROOT / "stock_pulse/pulse-l-perceptual", REPO_ROOT / "models/omni_image_v5_pulse"
    for dn, sub, lim in [("kodak24", "kodak", 24), ("clic2021_valid", "clic2021_valid", 41)]:
        items = [(p, im, np.asarray(im, dtype=np.uint8)) for p in sorted((img_root / sub).glob("*.png"))[:lim] for im in [Image.open(p).convert("RGB")]]
        curves: dict[str, list[dict[str, Any]]] = {}; print(f"\n=== IMAGE FULL-RES: {dn} (N={len(items)}, dev={dev}) ===", flush=True)
        def _rec(cn: str, ck: str, ex: dict[str, Any], fn: Any) -> dict[str, Any]:
            if (pt := _cget(icache, ck)) is None: t0 = time.perf_counter(); rows = fn(); pt = {**ex, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}, "elapsed_s": round(time.perf_counter() - t0, 1)}; _cput(icache, ck, pt)
            print(f"  [{dn:14s} {cn:22s}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f} SSIM={pt['ssim']:.4f} LPIPS={pt['lpips']:.4f} DISTS={pt['dists']:.4f} TOPIQ={pt['topiq_fr_pipal']:.4f} JOD={pt['cvvdp_jod_std']:.3f}/{pt['cvvdp_jod_zoom']:.3f}", flush=True); return pt
        with tempfile.TemporaryDirectory() as tds:
            for cn in ("jxl", "webp", "avif"): curves[cn] = [_rec(cn, f"{dn}_{cn}_t{int(round(tb*100)):03d}", {"target_bpp": tb}, lambda c=cn, t=tb: [ev.score(u, *_bin_search_img_ext(im, p, c, t, Path(tds))) for p, im, u in items]) for tb in targets]
        curves["vvc_h266_intra"] = [_rec("vvc_h266_intra", f"{dn}_vvc_t{int(round(tb*100)):03d}", {"target_bpp": tb}, lambda t=tb: [ev.score(u, *_vvc_target(p, t, Path("/tmp/vvc_intra_cache_mac") / dn)) for p, _, u in items]) for tb in ([0.15, 0.25, 0.35, 0.50] + ([0.75, 1.00] if (dn == "kodak24" or extend_vvc_clic) else []))]
        for cn, mdir in [("stock_pulse_l", stock_dir), ("omni_image_v55", v55_dir)]:
            mod = OmniImageV5PulseROI(load_model(mdir, device=dev, entropy=True)).to(dev).eval() if any(_cget(icache, f"{dn}_{cn}_qp{q}") is None for q in range(8)) else None
            curves[cn] = [_rec(cn, f"{dn}_{cn}_qp{q}", {"qp": q}, lambda qv=q, m=mod: [(ev.score(u, m.decompress_rgb_u8(pl, use_refiner=False), float(mt["bpp"])), _clr(dev))[0] for _, _, u in items for pl, mt in [m.compress_rgb_u8(u, qp=qv, use_roi=False)]]) for q in range(8)]; del mod; gc.collect(); _clr(dev)
        def _neural_rows(kind: str, q: int) -> list[dict[str, float]]:
            m = (torch.hub.load("facebookresearch/NeuralCompression", f"msillm_quality_{q}", pretrained=True, trust_repo=True) if kind == "msillm" else mbt2018_mean(quality=q, pretrained=True)).eval(); m.update(force=True); m = m.to(dev)
            if kind == "msillm": m.update_tensor_devices("compress")
            out = []
            for _, im, u in items:
                h, w = u.shape[:2]; x = torch.from_numpy(u.astype(np.float32) * (1.0 / 255.0)).permute(2, 0, 1).unsqueeze(0)
                with torch.no_grad():
                    if kind == "msillm": comp = m.compress(x.to(dev), force_cpu=False); dec = m.decompress(comp, force_cpu=False).clamp(0, 1).cpu(); nb = _nbytes(comp.latent_strings) + _nbytes(comp.hyper_latent_strings)
                    else: c = m.compress(F.pad(x, (0, (64 - w % 64) % 64, 0, (64 - h % 64) % 64), mode="replicate").to(dev)); dec = m.decompress(c["strings"], c["shape"])["x_hat"][:, :, :h, :w].clamp(0, 1).cpu(); nb = _nbytes(c["strings"])
                out.append(ev.score(u, (dec[0] * 255.0).round().clamp(0, 255).byte().permute(1, 2, 0).numpy(), nb * 8.0 / float(h * w))); del x, dec; _clr(dev)
            del m; gc.collect(); _clr(dev); return out
        for cn, kn in [("ms_illm", "msillm"), ("compressai_mbt2018_mean", "mbt")]: curves[cn] = [_rec(cn, f"{dn}_{cn}_q{q}", {"quality": q}, lambda k=kn, qv=q: _neural_rows(k, qv)) for q in range(1, 7)]
        pairs = [(f"omni_v55_vs_{r}", r, "omni_image_v55") for r in ("stock_pulse_l", "ms_illm", "compressai_mbt2018_mean", "vvc_h266_intra", "avif", "jxl", "webp")] + [(f"ms_illm_vs_{r}", r, "ms_illm") for r in ("stock_pulse_l", "vvc_h266_intra", "avif", "jxl", "webp", "compressai_mbt2018_mean")] + [(f"vvc_h266_intra_vs_{r}", r, "vvc_h266_intra") for r in ("avif", "jxl", "webp", "compressai_mbt2018_mean")]
        bdr, diag = _bd_matrix(curves, pairs, "bpp", IMG_METRICS, min_ov); datasets_out[dn] = {"n_images": len(items), "curves": curves, "bd_rate_pct": bdr, "bd_rate_diagnostics": diag}
    payload = {"benchmark": "image_fullres_neural_baselines_2026", "platform": f"macOS-{_cmd_out(['sw_vers', '-productVersion'])}-{platform.machine()}", "device": str(dev), "single_machine_eval": True, "resolution_policy": "100% native full-res PSNR/SSIM/LPIPS/DISTS/TOPIQ-FR-PIPAL (CFANet ResNet50, zero 384x384 warp)/ColorVideoVDP (ppd=60 & ppd=24); zero max_side=1024 downscaling.", "bd_rate_policy": {"pareto_monotone": True, "min_overlap_frac_guard": min_ov, "recommended_overlap_frac": 0.10}, "datasets": datasets_out, "total_elapsed_s": round(time.perf_counter() - t_all, 1)}
    out_json.parent.mkdir(parents=True, exist_ok=True); out_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8"); print(f">>> SAVED {out_json} ({out_json.stat().st_size} bytes, {payload['total_elapsed_s']}s)", flush=True); return out_json

def _setup_flowdec(base: Path, dev: torch.device) -> tuple[Any, Any]:
    if str(base / "repo") not in sys.path: sys.path.insert(0, str(base / "repo"))
    def _st(nm: str, **at: Any) -> None:
        if nm not in sys.modules: m = types.ModuleType(nm); m.__spec__ = importlib.machinery.ModuleSpec(nm, None); [setattr(m, k, v) for k, v in at.items()]; sys.modules[nm] = m
    for nm, kw in [("torch_pesq", dict(PesqLoss=object)), ("schedulefree", {}), ("wandb", dict(Audio=object, Image=object, Table=object)), ("flowdec.eval", dict(__path__=[])), ("flowdec.eval.metrics", dict(Metric=object, get_metrics_row=lambda *a, **k: {}))]: _st(nm, **kw)
    flr = lambda x, b, negative_slope=0.2, scale=2**0.5: F.leaky_relu(x + b.view(1, b.shape[0], *([1] * (x.ndim - b.ndim - 1))), negative_slope=negative_slope) * scale
    class FLR(nn.Module):
        def __init__(self, c: int, negative_slope: float = 0.2, scale: float = 2**0.5) -> None: super().__init__(); self.bias, self.negative_slope, self.scale = nn.Parameter(torch.zeros(c)), negative_slope, scale
        def forward(self, x: torch.Tensor) -> torch.Tensor: return flr(x, self.bias, self.negative_slope, self.scale)
    def upfir(x: torch.Tensor, k: torch.Tensor, up: int = 1, down: int = 1, pad: tuple[int, int] = (0, 0)) -> torch.Tensor:
        b, c, h, w = x.shape; kh, kw = k.shape; px0, px1 = pad; py0, py1 = pad
        if up > 1: x = F.pad(x.view(b, c, h, 1, w, 1), [0, up - 1, 0, 0, 0, up - 1]).view(b, c, h * up, w * up)
        x = F.pad(x, [max(px0, 0), max(px1, 0), max(py0, 0), max(py1, 0)])[:, :, max(-py0, 0):, max(-px0, 0):]
        return F.conv2d(x[:, :, : py1 if py1 < 0 else None, : px1 if px1 < 0 else None], torch.flip(k, [0, 1]).to(dtype=x.dtype, device=x.device).view(1, 1, kh, kw).expand(c, 1, kh, kw), stride=(down, down), groups=c)
    for mod_k, kw in [("flowdec.backbones.ncsnpp_utils.op", dict(__path__=[], FusedLeakyReLU=FLR, fused_leaky_relu=flr, upfirdn2d=upfir)), ("flowdec.backbones.ncsnpp_utils.op.fused_act", dict(FusedLeakyReLU=FLR, fused_leaky_relu=flr)), ("flowdec.backbones.ncsnpp_utils.op.upfirdn2d", dict(upfirdn2d=upfir, upfirdn2d_native=upfir))]: _st(mod_k, **kw)
    from dac import DAC; from hydra import compose, initialize_config_dir; from hydra.core.global_hydra import GlobalHydra; from hydra.utils import instantiate; from omegaconf import OmegaConf
    dac_m = DAC.load(str(base / "checkpoints/ndac/ndac-75/800k/dac/weights.pth")).float().to(dev).eval()
    if GlobalHydra.instance().is_initialized(): GlobalHydra.instance().clear()
    initialize_config_dir(config_dir=str(base / "repo/config"), version_base="1.3"); conf = compose(config_name="flowdec_75m"); OmegaConf.set_struct(conf, False); conf["model"]["eval_metrics"] = []
    ck = torch.load(str(base / "checkpoints/flowdec/flowdec_75m/step=800000.ckpt"), map_location="cpu", weights_only=False); fm = instantiate(conf["model"]); fm.load_state_dict(ck["_pl_ema_state_dict"], strict=True); return dac_m, fm.float().to(dev).eval()

def run_audio_bench(cache_dir: Path, out_json: Path, exhale_bin: str, fd_dir: Path, fd_nqs: list[int], skip_fd: bool, min_ov: float) -> Path:
    from omnicodec.neural.audio_v7_codec import DAC_SR, EDGE_PAD_44K, MAGIC_V7, OUT_SR, OmniAudioV7Codec, _resample_audio, compute_adaptive_ms_depths, find_audio_v7_checkpoints
    from training.train_audio_v7_vbr import OmniAudioV7VBRRouter
    from transformers import AutoFeatureExtractor, AutoProcessor, EncodecModel, MimiModel
    t_all, dev, acache, fd_wc, clips = time.perf_counter(), torch.device("mps" if torch.backends.mps.is_available() else "cpu"), cache_dir / "audio_setb_mac", cache_dir / "flowdec_wavs", load_eval_stocks_30()
    ref_wavs = [c["wav"] for c in clips]; ref_mel = np.stack([_mel_embed(w) for w in ref_wavs], 0); ab, clap = LocalAudiobox(), LocalCLAP(dev); ref_ab, ref_clap = ab.score_batch(ref_wavs), clap.embed(ref_wavs); ref_pq = round(float(np.mean([x["PQ"] for x in ref_ab])), 4); cmap: dict[str, dict[str, Any]] = {}
    print(f"\n=== AUDIO SINGLE-MACHINE MAC BENCHMARK (N=30 Set B, dev={dev}, ref_PQ={ref_pq:.4f}) ===", flush=True)
    if (t1_p := OUT_DIR / "audio_xhe_aac_mac.json").exists() and abs(float((t1 := json.loads(t1_p.read_text(encoding="utf-8")).get("eval30_vbr_matching_audio_v7_vbr_flowdec", {})).get("ref_audiobox_pq", -1)) - ref_pq) <= 0.001:
        t1c = t1.get("codecs", {}); km = {**{k: k for k in ("opus_10k", "opus_12k", "opus_16k", "opus_24k", "heaacv2_20k", "heaacv2_24k", "heaacv2_32k", "xhe_aac_esbr_a", "xhe_aac_esbr_b", "xhe_aac_esbr_c", "xhe_aac_esbr_d")}, **{f"heur_q{q}": f"omni_v7_heur_q{q}" for q in (8, 12, 16, 32, 55)}, **{f"vbr_r{int(r*100):02d}": f"omni_v7_vbr_r{int(r*100):02d}" for r in (0.12, 0.32, 0.52, 0.72, 0.92)}, **{f"cbr_m{m}s{s}": f"omni_v7_cbr_m{m}s{s}" for m, s in ((4, 2), (6, 3), (8, 4), (9, 6), (9, 9))}}
        [_cput(acache, dk, t1c[sk]) for sk, dk in km.items() if sk in t1c and _cget(acache, dk) is None]
        if "heur_q55" in t1c and _cget(acache, "omni_v7_heur_q75") is None: _cput(acache, "omni_v7_heur_q75", {**t1c["heur_q55"], "tag": "heur_q75_identical_tier_to_q55"})
        print(f"  [reused {len(km)} verified single-machine macOS curves from {t1_p.name}]", flush=True)
    def _run(tag: str, fn: Any) -> dict[str, Any]:
        if (c := _cget(acache, tag)) is not None: cmap[tag] = c; print(f"  [CACHED {tag:22s}] {c['measured_kbps']:5.2f}kbps | PQ={c['audiobox_pq']:.4f} | FAD={c['clap_fad']:.4f} | SDR={c['si_sdr_lr_db']:5.2f} | Side={c['ms_side_corr']} | STFT={c['mr_stft_log_l1']:.4f}", flush=True); return c
        t0 = time.perf_counter(); decs, nbs = fn(); s = _summarize(tag, clips, decs, nbs, ref_mel, ref_ab, ref_clap, ab, clap, round(time.perf_counter() - t0, 1)); _cput(acache, tag, s); cmap[tag] = s; return s
    [_run(f"opus_{kb}k", lambda b=kb: tuple(map(list, zip(*[encode_decode_opus(c["wav"], b) for c in clips])))) for kb in (10, 12, 16, 24)]; [_run(f"heaacv2_{kb}k", lambda b=kb: tuple(map(list, zip(*[_enc_dec_mac(c["wav"], "heaacv2", b, exhale_bin) for c in clips])))) for kb in (20, 24, 32)]
    if Path(exhale_bin).exists(): [_run(f"xhe_aac_esbr_{pr}", lambda p=pr: tuple(map(list, zip(*[_enc_dec_mac(c["wav"], "exhale", p, exhale_bin) for c in clips])))) for pr in ("a", "b", "c", "d")]
    heur_qs, vbr_rls, cbr_ps, dac_bs, enc_bws, mimi_nqs = [8, 12, 16, 32, 55, 75], [0.12, 0.32, 0.52, 0.72, 0.92], [(3, 1), (4, 2), (6, 3), (8, 4), (9, 6), (9, 9)], [4, 5, 6, 7, 8, 9], [3.0, 6.0, 12.0, 24.0], [8, 16, 24, 32]
    v7_all = [f"raw_dac_2x{b}" for b in dac_bs] + [f"omni_v7_heur_q{q}" for q in heur_qs] + [f"omni_v7_vbr_r{int(r*100):02d}" for r in vbr_rls] + [f"omni_v7_cbr_m{m}s{s}" for m, s in cbr_ps]
    if any(_cget(acache, t) is None for t in v7_all):
        pp, fp = find_audio_v7_checkpoints(); v7 = OmniAudioV7Codec(device=dev, prior_ckpt=pp, flow_ckpt=fp); rck = torch.load(REPO_ROOT / "models/omni_audio_v7_vbr_router.pt", map_location="cpu", weights_only=False); router = OmniAudioV7VBRRouter(**rck.get("cfg", {})).to(dev).eval(); router.load_state_dict(rck["state_dict"])
        [_run(f"raw_dac_2x{b}", lambda nb=b: tuple(map(list, zip(*[encode_decode_raw_dac_stereo(v7, c["wav"], nb) for c in clips])))) for b in dac_bs]
        prep = [(int(c["wav"].shape[1]), int(x44.shape[1]), mid, side, np.pad(mid[0].numpy(), (EDGE_PAD_44K, EDGE_PAD_44K), mode="edge"), np.pad(side[0].numpy(), (EDGE_PAD_44K, EDGE_PAD_44K), mode="edge"), torch.cat([v7._encode_mono_padded(mid), v7._encode_mono_padded(side)], 0).numpy().astype(np.int64)) for c in clips for x44 in [_resample_audio(torch.from_numpy(c["wav"]), OUT_SR, DAC_SR)] for mid, side in [(0.5 * (x44[0:1] + x44[1:2]), 0.5 * (x44[0:1] - x44[1:2]))]]
        def _v7(kind: str, par: Any) -> tuple[list[np.ndarray], list[int]]:
            decs, nbs = [], []; assert v7.prior is not None
            for i, (n48, n44, mid, side, pm, ps, c18) in enumerate(prep):
                tf = int(c18.shape[1]); nqm, nqs = compute_adaptive_ms_depths(pm, ps, tf, quality=int(par), adaptive=True, psycho_jnd=True) if kind == "heur" else (tuple(x[:tf].astype(np.uint8) for x in router.predict_depths(v7, mid, side, float(par))) if kind == "vbr" else (np.full(tf, int(par[0]), np.uint8), np.full(tf, int(par[1]), np.uint8)))
                body = v7.prior.compress_codes(c18, nqm, nqs, v7.device); pl = struct.pack("<4sBIII", MAGIC_V7, 3, n48, n44, len(body)) + body
                decs.append(v7.decode(pl)[0]); nbs.append(len(pl))
            return decs, nbs
        [_run(f"omni_v7_heur_q{q}", lambda qv=q: _v7("heur", qv)) for q in heur_qs]; [_run(f"omni_v7_vbr_r{int(r*100):02d}", lambda rv=r: _v7("vbr", rv)) for r in vbr_rls]; [_run(f"omni_v7_cbr_m{m}s{s}", lambda ms=(m, s): _v7("cbr", ms)) for m, s in cbr_ps]; del v7, router, prep; gc.collect(); _clr(dev)
    else: [_run(t, lambda: ([], [])) for t in v7_all]
    if any(_cget(acache, f"encodec48k_stereo_{int(b)}k") is None for b in enc_bws):
        em, ep = EncodecModel.from_pretrained("facebook/encodec_48khz").to(dev).eval(), AutoProcessor.from_pretrained("facebook/encodec_48khz"); cl, cs = int(round(em.config.chunk_length_s * 48000)), int(round((1.0 - em.config.overlap) * em.config.chunk_length_s * 48000))
        def _enc(bw: float) -> tuple[list[np.ndarray], list[int]]:
            decs, nbs = [], []
            for c in clips:
                w = c["wav"]; n = int(w.shape[1]); inp = ep(raw_audio=w, sampling_rate=48000, return_tensors="pt")
                with torch.no_grad(): eo = em.encode(inp["input_values"].to(dev), inp["padding_mask"].to(dev), bandwidth=bw); dt = em.decode(eo.audio_codes, eo.audio_scales, inp["padding_mask"].to(dev)).audio_values
                nc = max(1, 1 + max(0, math.ceil((n - cl) / float(cs)))); nf = sum(math.ceil(min(cl, max(0, n - i * cs)) / 320.0) for i in range(nc) if n - i * cs > 0); decs.append(_pad_st(dt[0].float().cpu().numpy(), n)); nbs.append(16 + nc * 4 + math.ceil(nf * int(eo.audio_codes.shape[2]) * 10 / 8.0)); _clr(dev)
            return decs, nbs
        [_run(f"encodec48k_stereo_{int(b)}k", lambda bw=b: _enc(bw)) for b in enc_bws]; del em, ep; gc.collect(); _clr(dev)
    else: [_run(f"encodec48k_stereo_{int(b)}k", lambda: ([], [])) for b in enc_bws]
    mtags = [f"mimi_mono_q{q}" for q in mimi_nqs] + [f"mimi_stereo2x_q{q}" for q in mimi_nqs]
    if any(_cget(acache, t) is None for t in mtags):
        mm, mf = MimiModel.from_pretrained("kyutai/mimi").to(dev).eval(), AutoFeatureExtractor.from_pretrained("kyutai/mimi")
        def _mimi(nq: int, st: bool) -> tuple[list[np.ndarray], list[int]]:
            decs, nbs = [], []
            for c in clips:
                w = c["wav"]; n = int(w.shape[1]); chs = [resample_poly(w[0], 1, 2).astype(np.float32), resample_poly(w[1], 1, 2).astype(np.float32)] if st else [resample_poly(0.5 * (w[0] + w[1]), 1, 2).astype(np.float32)]; outs, nc = [], 0
                for x24 in chs:
                    mi = mf(raw_audio=x24, sampling_rate=24000, return_tensors="pt")
                    with torch.no_grad(): mo = mm.encode(mi["input_values"].to(dev), num_quantizers=nq); md = mm.decode(mo.audio_codes).audio_values
                    nc += int(mo.audio_codes.shape[1] * mo.audio_codes.shape[2]); outs.append(resample_poly(md[0, 0].float().cpu().numpy(), 2, 1).astype(np.float32))
                decs.append(_pad_st(np.stack([outs[0], outs[1]] if st else [outs[0], outs[0]], 0), n)); nbs.append(12 + math.ceil(nc * 11 / 8.0)); _clr(dev)
            return decs, nbs
        for q in mimi_nqs: _run(f"mimi_mono_q{q}", lambda nq=q: _mimi(nq, False)); _run(f"mimi_stereo2x_q{q}", lambda nq=q: _mimi(nq, True))
        del mm, mf; gc.collect(); _clr(dev)
    else: [_run(t, lambda: ([], [])) for t in mtags]
    fd_status: dict[str, Any] = {"repo": "https://github.com/facebookresearch/FlowDec", "evaluated": False, "error": None, "evaluated_nqs": []}
    if not skip_fd:
        try:
            nd_nqs = [4, 6, 8, 10]; ftags = [f"ndac75_{m}_q{q}" for m in ("mono", "stereo2x") for q in nd_nqs] + [f"flowdec75m_{m}_q{q}" for m in ("mono", "stereo2x") for q in fd_nqs]
            dac75, flow75 = _setup_flowdec(fd_dir, dev) if any(_cget(acache, t) is None for t in ftags) else (None, None)
            def _fd(nq: int, st: bool, use_flow: bool) -> tuple[list[np.ndarray], list[int]]:
                decs, nbs = [], []; mtag = f"{'flowdec75m' if use_flow else 'ndac75'}_{'stereo2x' if st else 'mono'}_q{nq}"; (fd_wc / mtag).mkdir(parents=True, exist_ok=True)
                for idx, c in enumerate(clips):
                    w = c["wav"]; n = int(w.shape[1]); wp, mp = fd_wc / mtag / f"{c['id']}.wav", fd_wc / mtag / f"{c['id']}.json"
                    if wp.exists() and mp.exists(): decs.append(_pad_st(sf.read(wp, dtype="float32")[0].T, n)); nbs.append(int(json.loads(mp.read_text())["bytes"])); continue
                    t0 = time.perf_counter(); xin = (torch.from_numpy(w).unsqueeze(1) if st else torch.from_numpy(0.5 * (w[0] + w[1])).unsqueeze(0).unsqueeze(0)).to(dev)
                    with torch.inference_mode():
                        xp = dac75.preprocess(xin, 48000); _, codes, _, _, _ = dac75.encode(xp, n_quantizers=nq); xh = dac75.decode(dac75.quantizer.from_codes(codes)[0])
                        if use_flow:
                            torch.manual_seed(42 + idx); xh = flow75.enhance(xh, N=3, solver="midpoint")
                            if (mx := float(xh.abs().max().item())) > 1.0: xh = xh / mx
                    nb = 12 + math.ceil(int(codes.numel()) * 10 / 8.0); arr = xh[:, 0, :].float().cpu().numpy(); dec = _pad_st(arr if st else np.stack([arr[0], arr[0]], 0), n); sf.write(wp, dec.T, 48000, subtype="FLOAT"); mp.write_text(json.dumps({"bytes": nb})); decs.append(dec); nbs.append(nb); del xin, xp, codes, xh; _clr(dev)
                    if use_flow and ((idx + 1) % 5 == 0 or idx == 0): print(f"    [{mtag}] {idx+1:2d}/30 ({c['id']}) {time.perf_counter()-t0:.1f}s", flush=True)
                return decs, nbs
            for q in nd_nqs: _run(f"ndac75_mono_q{q}", lambda nq=q: _fd(nq, False, False)); _run(f"ndac75_stereo2x_q{q}", lambda nq=q: _fd(nq, True, False))
            for q in fd_nqs: _run(f"flowdec75m_mono_q{q}", lambda nq=q: _fd(nq, False, True)); _run(f"flowdec75m_stereo2x_q{q}", lambda nq=q: _fd(nq, True, True))
            fd_status.update({"evaluated": True, "evaluated_nqs": fd_nqs, "solver": "midpoint N=3 (6 NFE)"}); del dac75, flow75; gc.collect(); _clr(dev)
        except Exception as exc: fd_status["error"] = f"{type(exc).__name__}: {exc}"; print(f"  [FlowDec-75m ERROR] {fd_status['error']}", flush=True)
    curves = {"omni_v7_heuristic": [cmap[f"omni_v7_heur_q{q}"] for q in (8, 12, 16, 32, 55)], "omni_v7_learned_vbr": [cmap[f"omni_v7_vbr_r{int(r*100):02d}"] for r in vbr_rls], "omni_v7_cbr": [cmap[f"omni_v7_cbr_m{m}s{s}"] for m, s in cbr_ps], "encodec_48k_stereo": [cmap[f"encodec48k_stereo_{int(b)}k"] for b in enc_bws], "mimi_mono": [cmap[f"mimi_mono_q{q}"] for q in mimi_nqs], "mimi_dual_mono_stereo": [cmap[f"mimi_stereo2x_q{q}"] for q in mimi_nqs], "raw_dac_44k": [cmap[f"raw_dac_2x{b}"] for b in dac_bs], "opus": [cmap[f"opus_{b}k"] for b in (10, 12, 16, 24)], "heaacv2": [cmap[f"heaacv2_{b}k"] for b in (20, 24, 32)]}
    if all(f"xhe_aac_esbr_{p}" in cmap for p in ("a", "b", "c", "d")): curves["xhe_aac_esbr"] = [cmap[f"xhe_aac_esbr_{p}"] for p in ("a", "b", "c", "d")]
    if fd_status["evaluated"]: curves.update({"ndac_75_mono": [cmap[f"ndac75_mono_q{q}"] for q in (4, 6, 8, 10)], "ndac_75_dual_mono_stereo": [cmap[f"ndac75_stereo2x_q{q}"] for q in (4, 6, 8, 10)], "flowdec_75m_mono": [cmap[f"flowdec75m_mono_q{q}"] for q in fd_nqs], "flowdec_75m_dual_mono_stereo": [cmap[f"flowdec75m_stereo2x_q{q}"] for q in fd_nqs]})
    refs = [k for k in ("encodec_48k_stereo", "mimi_dual_mono_stereo", "mimi_mono", "flowdec_75m_dual_mono_stereo", "flowdec_75m_mono", "ndac_75_dual_mono_stereo", "raw_dac_44k", "opus", "heaacv2", "xhe_aac_esbr") if k in curves]
    pairs = [(f"{tk}_vs_{rk}", rk, tk) for tk in ("omni_v7_learned_vbr", "omni_v7_heuristic", "omni_v7_cbr") for rk in refs] + [("omni_v7_learned_vbr_vs_cbr", "omni_v7_cbr", "omni_v7_learned_vbr"), ("omni_v7_learned_vbr_vs_heuristic", "omni_v7_heuristic", "omni_v7_learned_vbr"), ("omni_v7_heuristic_vs_cbr", "omni_v7_cbr", "omni_v7_heuristic"), ("encodec_48k_stereo_vs_opus", "opus", "encodec_48k_stereo"), ("mimi_dual_mono_stereo_vs_opus", "opus", "mimi_dual_mono_stereo")] + ([("flowdec_75m_dual_mono_stereo_vs_opus", "opus", "flowdec_75m_dual_mono_stereo"), ("flowdec_75m_dual_mono_stereo_vs_ndac_75_dual_mono_stereo", "ndac_75_dual_mono_stereo", "flowdec_75m_dual_mono_stereo")] if fd_status["evaluated"] else [])
    bdr, diag = _bd_matrix(curves, pairs, "measured_kbps", AUDIO_METRICS, min_ov)
    payload = {"benchmark": "audio_neural_baselines_single_machine_2026", "platform": f"macOS-{_cmd_out(['sw_vers', '-productVersion'])}-{platform.machine()}", "device": str(dev), "single_machine_eval": True, "dataset": {"name": "held_out_eval30_set_b_48khz_stereo", "n_clips": 30, "ref_audiobox_pq": ref_pq, "composition": "12 music_genres_eval + 10 librispeech_test_clean + 8 esc50_fold5_sfx"}, "codec_notes": {"omni_v7": "48 kHz true-stereo; q=75 maps identically to q=55 (highest_quality), so BD-Rate uses the 5 distinct tiers q=(8,12,16,32,55).", "encodec_48k_stereo": "facebook/encodec_48khz native 48 kHz stereo (3/6/12/24 kbps); exact unpadded bytes include 1% chunk overlap + per-chunk f32 scale + 16B header.", "mimi": "kyutai/mimi (Apache 2.0, native 24 kHz mono, 12.5 Hz, 11 bits/code, 12 kHz Nyquist); evaluated honestly as mono-downmix (1.1-4.4 kbps) and dual-mono 2x stereo (2.2-8.8 kbps) resampled 24k<->48k.", "flowdec_75m": "Meta ICLR 2025 FlowDec-75m (native 48 kHz full-band mono, NDAC-75 75 Hz*10b + NCSNpp flow midpoint N=3/6 NFE); evaluated honestly as mono (3.0-7.5 kbps) and dual-mono 2x stereo (6.0-15.0 kbps)."}, "bd_rate_policy": {"pareto_monotone": True, "min_overlap_frac_guard": min_ov, "recommended_overlap_frac": 0.10}, "flowdec_status": fd_status, "codecs": cmap, "curves": curves, "bd_rate_pct": bdr, "bd_rate_diagnostics": diag, "total_elapsed_s": round(time.perf_counter() - t_all, 1)}
    out_json.parent.mkdir(parents=True, exist_ok=True); out_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8"); print(f">>> SAVED {out_json} ({out_json.stat().st_size} bytes, {payload['total_elapsed_s']}s)", flush=True); return out_json

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["image", "audio", "all"], required=True); ap.add_argument("--cache-dir", type=Path, default=SCRATCH / "bench_cache_v1"); ap.add_argument("--out-image-json", type=Path, default=OUT_DIR / "image_fullres_neural_baselines.json"); ap.add_argument("--out-audio-json", type=Path, default=OUT_DIR / "audio_neural_baselines.json"); ap.add_argument("--exhale-bin", type=str, default="/tmp/exhale_build/build/src/app/exhale"); ap.add_argument("--flowdec-dir", type=Path, default=SCRATCH / "flowdec"); ap.add_argument("--flowdec-nqs", type=str, default="4,6,8,10"); ap.add_argument("--skip-flowdec", action="store_true"); ap.add_argument("--no-extend-vvc-clic", action="store_true"); ap.add_argument("--min-overlap-frac", type=float, default=0.05)
    a = ap.parse_args(); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2"))); fd_nqs = [int(x) for x in a.flowdec_nqs.split(",") if x.strip()]
    if a.mode in ("image", "all"): run_image_bench(a.cache_dir, a.out_image_json, not a.no_extend_vvc_clic, a.min_overlap_frac)
    if a.mode in ("audio", "all"): run_audio_bench(a.cache_dir, a.out_audio_json, a.exhale_bin, a.flowdec_dir, fd_nqs, a.skip_flowdec, a.min_overlap_frac)
