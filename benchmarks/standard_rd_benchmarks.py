"""Standard Community Matched-Rate Benchmarks (Audio & Images) -> benchmarks/results_standard_2026/."""

from __future__ import annotations
import argparse, importlib, io, json, math, platform, shutil, subprocess, tempfile, time
from pathlib import Path
from typing import Any
import numpy as np, soundfile as sf, torch
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.linalg import sqrtm
from scipy.signal import correlate, resample_poly
try: importlib.import_module("pillow_avif")
except Exception: pass
from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim, get_device

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "benchmarks" / "results_standard_2026"
CACHE_ROOT = Path.home() / ".cache" / "omnicodec" / "standard_benchmarks"


def bd_rate_pchip_checked(
    r_ref: list[float],
    q_ref: list[float],
    r_test: list[float],
    q_test: list[float],
    *,
    lower_is_better: bool = False,
    min_overlap_frac: float = 0.10,
) -> tuple[float | None, float, float]:
    """Pareto-pruned PCHIP BD-Rate with explicit overlap span & reference-span fraction guard."""
    if len(r_ref) < 3 or len(r_test) < 3:
        return None, 0.0, 0.0
    s = -1.0 if lower_is_better else 1.0

    def _pareto(rs: list[float], qs: list[float]) -> tuple[np.ndarray, np.ndarray]:
        pts = sorted(
            (float(r), -s * float(q))
            for r, q in zip(rs, qs)
            if r > 0 and math.isfinite(r) and math.isfinite(q)
        )
        oq: list[float] = []
        olr: list[float] = []
        for rv, neg_qv in pts:
            qv = -neg_qv
            if not oq or qv > oq[-1] + 1e-7:
                oq.append(qv)
                olr.append(math.log(rv))
        return np.asarray(oq, float), np.asarray(olr, float)

    q1, lr1 = _pareto(r_ref, q_ref)
    q2, lr2 = _pareto(r_test, q_test)
    if len(q1) < 2 or len(q2) < 2:
        return None, 0.0, 0.0
    ref_span = float(q1[-1] - q1[0])
    lo, hi = max(float(q1[0]), float(q2[0])), min(float(q1[-1]), float(q2[-1]))
    ov_span = max(0.0, hi - lo)
    ov_frac = (ov_span / ref_span) if ref_span > 1e-12 else 0.0
    if len(q1) < 3 or len(q2) < 3 or ov_span <= 1e-6 or ov_frac < float(min_overlap_frac):
        return None, round(ov_span, 6), round(ov_frac, 4)
    d = (
        float(PchipInterpolator(q2, lr2).integrate(lo, hi))
        - float(PchipInterpolator(q1, lr1).integrate(lo, hi))
    ) / (hi - lo)
    return round(float((math.exp(d) - 1.0) * 100.0), 3), round(ov_span, 6), round(ov_frac, 4)


def bd_rate_pchip(
    r_ref: list[float],
    q_ref: list[float],
    r_test: list[float],
    q_test: list[float],
    *,
    lower_is_better: bool = False,
    min_overlap_frac: float = 0.0,
) -> float | None:
    return bd_rate_pchip_checked(
        r_ref, q_ref, r_test, q_test, lower_is_better=lower_is_better, min_overlap_frac=min_overlap_frac
    )[0]


def to_stereo_48k(wav: np.ndarray, sr: int, max_sec: float = 8.0) -> np.ndarray:
    w = np.asarray(wav, dtype=np.float32)
    w = np.stack([w, w], 1) if w.ndim == 1 else (np.repeat(w, 2, 1) if w.shape[1] == 1 else w[:, :2])
    if sr != 48000:
        g = math.gcd(int(sr), 48000)
        w = np.stack([resample_poly(w[:, c], 48000 // g, int(sr) // g) for c in range(2)], 1).astype(np.float32)
    return np.clip(w[: int(round(max_sec * 48000))].T.copy(), -1.0, 1.0)


def align_stereo(ref: np.ndarray, dec: np.ndarray, max_lag: int = 4096) -> tuple[np.ndarray, np.ndarray, int]:
    n = min(ref.shape[1], dec.shape[1])
    if n < 256: return ref[:, :n], dec[:, :n], 0
    m, lim = min(n, 192000), min(max_lag, min(n, 192000) // 4)
    rm, dm = 0.5 * (ref[0, :m] + ref[1, :m]), 0.5 * (dec[0, :m] + dec[1, :m])
    lag = int(np.argmax(correlate(dm - dm.mean(), rm - rm.mean(), mode="full", method="fft")[m - 1 - lim : m + lim])) - lim
    return (ref[:, : n - lag], dec[:, lag:n], lag) if lag > 0 else ((ref[:, -lag:n], dec[:, : n + lag], lag) if lag < 0 else (ref[:, :n], dec[:, :n], 0))


def compute_audio_pair_metrics(ref: np.ndarray, dec: np.ndarray, enc_bytes: int) -> dict[str, Any]:
    def _sdr(r: np.ndarray, e: np.ndarray) -> float:
        r0, e0 = r.astype(np.float64) - float(np.mean(r)), e.astype(np.float64) - float(np.mean(e))
        p = (float(np.dot(e0, r0)) / (float(np.dot(r0, r0)) + 1e-12)) * r0
        return float(10.0 * math.log10((float(np.dot(p, p)) + 1e-12) / (float(np.dot(e0 - p, e0 - p)) + 1e-12)))
    def _cor(a: np.ndarray, b: np.ndarray) -> float:
        a0, b0 = a.astype(np.float64) - float(np.mean(a)), b.astype(np.float64) - float(np.mean(b))
        return float(np.clip(float(np.dot(a0, b0)) / (math.sqrt(float(np.dot(a0, a0)) * float(np.dot(b0, b0))) + 1e-12), -1.0, 1.0))
    ra, da, lag = align_stereo(ref, dec)
    rm, rs, dm, ds = 0.5 * (ra[0] + ra[1]), 0.5 * (ra[0] - ra[1]), 0.5 * (da[0] + da[1]), 0.5 * (da[0] - da[1])
    errs = []
    for nf in (512, 1024, 2048):
        if len(rm) < nf: continue
        win = np.hanning(nf).astype(np.float32)
        for rx, dx in ((rm, dm), (rs, ds)):
            if float(np.sqrt(np.mean(rx * rx))) < 1e-5: continue
            fr = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(rx, nf)[:: nf // 4] * win, axis=1))
            fd = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(dx, nf)[:: nf // 4] * win, axis=1))
            errs.append(float(np.mean(np.abs(np.log(fr + 1e-5) - np.log(fd + 1e-5)))))
    sr_r, sr_d = float(np.sqrt(np.mean(rs * rs))), float(np.sqrt(np.mean(ds * ds))); st = sr_r > 1e-3
    return {"kbps": (enc_bytes * 8.0) / max(ref.shape[1] / 48000.0, 1e-6) / 1000.0, "enc_bytes": int(enc_bytes), "lag": int(lag),
            "si_sdr_mid_db": _sdr(rm, dm), "si_sdr_lr_db": 0.5 * (_sdr(ra[0], da[0]) + _sdr(ra[1], da[1])), "ms_mid_corr": _cor(rm, dm),
            "ms_side_corr": _cor(rs, ds) if st else None, "stereo_width_ratio": (sr_d / max(sr_r, 1e-6)) if st else None,
            "mr_stft_log_l1": float(np.mean(errs)) if errs else 0.0, "has_stereo": st}


def compute_frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2: return 0.0
    eps = 1e-6 * np.eye(a.shape[1], dtype=np.float64); s1, s2 = np.cov(a, rowvar=False) + eps, np.cov(b, rowvar=False) + eps
    cm = sqrtm(s1 @ s2); cm = cm.real if np.iscomplexobj(cm) else cm; d = np.mean(a, 0) - np.mean(b, 0)
    return max(0.0, float(d @ d + np.trace(s1 + s2 - 2.0 * cm)))


def encode_decode_opus(w: np.ndarray, kbps: int) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory() as td:
        iw, op, dw = Path(td) / "i.wav", Path(td) / "o.opus", Path(td) / "d.wav"; sf.write(iw, w.T, 48000, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(iw), "-c:a", "libopus", "-b:a", f"{kbps}k", "-vbr", "on", "-application", "audio", str(op)], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(op), "-ar", "48000", "-ac", "2", str(dw)], check=True)
        return to_stereo_48k(*sf.read(dw, dtype="float32"), max_sec=w.shape[1] / 48000.0 + 1.0), op.stat().st_size


def encode_decode_heaac_v2(w: np.ndarray, kbps: int) -> tuple[np.ndarray, int] | None:
    if platform.system() != "Darwin" or shutil.which("afconvert") is None: return None
    with tempfile.TemporaryDirectory() as td:
        iw, om, dw = Path(td) / "i.wav", Path(td) / "o.m4a", Path(td) / "d.wav"; sf.write(iw, w.T, 48000, subtype="PCM_16")
        r = subprocess.run(["afconvert", "-f", "m4af", "-d", "aacp@48000", "-s", "0", "-b", str(int(kbps * 1000)), str(iw), str(om)], capture_output=True)
        if r.returncode != 0 or not om.exists():
            if subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(iw), "-c:a", "aac_at", "-profile:a", "28", "-b:a", f"{kbps}k", str(om)], capture_output=True).returncode != 0: return None
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(om), "-ar", "48000", "-ac", "2", str(dw)], check=True)
        return to_stereo_48k(*sf.read(dw, dtype="float32"), max_sec=w.shape[1] / 48000.0 + 1.0), om.stat().st_size


def encode_decode_raw_dac_stereo(codec: Any, w: np.ndarray, n_books: int) -> tuple[np.ndarray, int]:
    from omnicodec.neural.audio_v7_codec import DAC_SR, OUT_SR, _resample_audio
    x44 = _resample_audio(torch.from_numpy(w), OUT_SR, DAC_SR); n44 = x44.shape[1]
    cl, cr = codec._encode_mono_padded(x44[0:1]), codec._encode_mono_padded(x44[1:2]); nq = np.full(int(cl.shape[1]), int(n_books), dtype=np.uint8)
    lr48 = _resample_audio(torch.stack([codec._decode_mono_var_depth(cl, nq, n44), codec._decode_mono_var_depth(cr, nq, n44)], 0), DAC_SR, OUT_SR)
    if lr48.shape[1] < w.shape[1]: lr48 = torch.nn.functional.pad(lr48, (0, w.shape[1] - lr48.shape[1]), mode="replicate")
    return lr48[:, : w.shape[1]].clamp(-1.0, 1.0).numpy().astype(np.float32), 12 + math.ceil(math.ceil(n44 / 512.0) * 2 * int(n_books) * 10 / 8.0)


def _mel_embed(w: np.ndarray) -> np.ndarray:
    mag = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(0.5 * (w[0] + w[1]), 2048)[::512] * np.hanning(2048).astype(np.float32), axis=1))
    f, hz = np.fft.rfftfreq(2048, 1.0 / 48000.0), 700.0 * (10.0 ** (np.linspace(0.0, 2595.0 * math.log10(1.0 + 24000.0 / 700.0), 50) / 2595.0) - 1.0)
    fb = np.stack([np.maximum(0.0, np.minimum((f - hz[m]) / max(hz[m + 1] - hz[m], 1e-6), (hz[m + 2] - f) / max(hz[m + 2] - hz[m + 1], 1e-6))) for m in range(48)], 0)
    mel = np.log(np.maximum(mag @ fb.T, 1e-6)); return np.concatenate([mel.mean(0), mel.std(0)], 0).astype(np.float64)


def run_audio_local() -> Path:
    from omnicodec.neural.audio_v7_codec import OmniAudioV7Codec, find_audio_v7_checkpoints
    ba = REPO_ROOT / "eval_blind_suites" / "audio"
    clips = [{"id": f"music_{i:02d}", "category": "music", "wav": to_stereo_48k(*sf.read(ba / f"music_{i:02d}_orig.wav", dtype="float32"))} for i in range(1, 13)]
    clips += [{"id": f"speech_{i:02d}", "category": "speech", "wav": to_stereo_48k(*sf.read(ba / f"voice_{i:02d}_orig.wav", dtype="float32"))} for i in range(1, 11)]
    clips += [{"id": f"ambient_0{i}", "category": "ambient", "wav": to_stereo_48k(*sf.read(REPO_ROOT / "demo_stocks/viral_media/audio" / fn, dtype="float32"))} for i, fn in enumerate(("nature_forest_stream.wav", "nature_rainstorm.wav"), 1)]
    clips += [{"id": f"ambient_{j:02d}", "category": "ambient", "wav": to_stereo_48k(*sf.read(p, dtype="float32"))} for j, p in enumerate(sorted((CACHE_ROOT / "audio_ambient").rglob("*esc50*.wav"))[:6], 3)]
    dev, (pp, fp) = get_device(), find_audio_v7_checkpoints()
    v7, ref_e = OmniAudioV7Codec(device=dev, prior_ckpt=pp, flow_ckpt=fp), np.stack([_mel_embed(c["wav"]) for c in clips], 0)
    cfgs = [("opus_10k", 10), ("opus_12k", 12), ("opus_16k", 16), ("opus_24k", 24), ("heaacv2_20k", 20), ("heaacv2_24k", 24),
            ("raw_dac_6b", 6), ("raw_dac_7b", 7), ("raw_dac_9b", 9), ("omni_v7_q12", 12), ("omni_v7_q16", 16), ("omni_v7_q32", 32), ("omni_v7_q55", 55)]
    res: dict[str, Any] = {"benchmark": "standard_audio_matched_rate_local", "device": str(dev), "n_clips": len(clips), "codecs": {}}
    for key, par in cfgs:
        t0, rows, embs = time.perf_counter(), [], []
        for c in clips:
            w = c["wav"]
            if key.startswith("opus_"): dec, nb = encode_decode_opus(w, par)
            elif key.startswith("heaacv2_"):
                if (got := encode_decode_heaac_v2(w, par)) is None: rows = []; break
                dec, nb = got
            elif key.startswith("raw_dac_"): dec, nb = encode_decode_raw_dac_stereo(v7, w, par)
            else: blob, _ = v7.encode(w, sr=48000, quality=par); dec, _ = v7.decode(blob); nb = len(blob)
            rows.append({**compute_audio_pair_metrics(w, dec, nb), "category": c["category"]}); embs.append(_mel_embed(dec))
        if not rows: continue
        st = [x for x in rows if x["has_stereo"] and x["ms_side_corr"] is not None]
        s = {"measured_kbps": round(float(np.mean([x["kbps"] for x in rows])), 3), "si_sdr_lr_db": round(float(np.mean([x["si_sdr_lr_db"] for x in rows])), 3),
             "ms_mid_corr": round(float(np.mean([x["ms_mid_corr"] for x in rows])), 4), "ms_side_corr": round(float(np.mean([x["ms_side_corr"] for x in st])), 4) if st else None,
             "mr_stft_log_l1": round(float(np.mean([x["mr_stft_log_l1"] for x in rows])), 4), "mel_frechet_dist": round(compute_frechet_distance(ref_e, np.stack(embs, 0)), 3),
             "by_category": {cat: {"kbps": round(float(np.mean([x["kbps"] for x in rows if x["category"] == cat])), 3), "mr_stft_log_l1": round(float(np.mean([x["mr_stft_log_l1"] for x in rows if x["category"] == cat])), 4)} for cat in ("music", "speech", "ambient")}, "elapsed_s": round(time.perf_counter() - t0, 1)}
        res["codecs"][key] = s; print(f"  [{key:12s}] {s['measured_kbps']:5.2f}kbps | SDR={s['si_sdr_lr_db']:5.2f}dB | M/S=({s['ms_mid_corr']:.3f}/{s['ms_side_corr']}) | STFT={s['mr_stft_log_l1']:.4f} | MelFD={s['mel_frechet_dist']:6.2f}", flush=True)
    ok, opk, dak = ["omni_v7_q12", "omni_v7_q16", "omni_v7_q32", "omni_v7_q55"], ["opus_10k", "opus_12k", "opus_16k", "opus_24k"], ["raw_dac_6b", "raw_dac_7b", "raw_dac_9b"]
    res["bd_rate_omni_v7_pct"] = {"vs_opus_mr_stft": bd_rate_pchip([res["codecs"][k]["measured_kbps"] for k in opk], [res["codecs"][k]["mr_stft_log_l1"] for k in opk], [res["codecs"][k]["measured_kbps"] for k in ok], [res["codecs"][k]["mr_stft_log_l1"] for k in ok], lower_is_better=True),
                                   "vs_raw_dac_mr_stft": bd_rate_pchip([res["codecs"][k]["measured_kbps"] for k in dak], [res["codecs"][k]["mr_stft_log_l1"] for k in dak], [res["codecs"][k]["measured_kbps"] for k in ok], [res["codecs"][k]["mr_stft_log_l1"] for k in ok], lower_is_better=True),
                                   "vs_raw_dac_si_sdr": bd_rate_pchip([res["codecs"][k]["measured_kbps"] for k in dak], [res["codecs"][k]["si_sdr_lr_db"] for k in dak], [res["codecs"][k]["measured_kbps"] for k in ok], [res["codecs"][k]["si_sdr_lr_db"] for k in ok])}
    OUT_DIR.mkdir(parents=True, exist_ok=True); out_p = OUT_DIR / "audio_matched_rate.json"; out_p.write_text(json.dumps(res, indent=2)); print(f">>> SAVED {out_p}", flush=True); return out_p


def ensure_omni_v54_bundle_dir() -> Path:
    d = REPO_ROOT / "models" / "omni_image_v5_pulse"
    if not ((d / "model.pt").exists() and (d / "entropy_control_int.pt").exists()):
        from huggingface_hub import snapshot_download
        snapshot_download("evan1liu/omnicodec-weights", repo_type="model", local_dir=str(REPO_ROOT / "models"), allow_patterns=["omni_image_v5_pulse/*"])
    return d


def _bin_search_img(im: Image.Image, p: Path, cn: str, tbpp: float, td: Path) -> tuple[Image.Image, float]:
    pix = float(im.width * im.height); best_err, best_dec, best_bpp = 1e9, im, tbpp
    if cn == "jxl":
        lo, hi = 0.25, 15.0
        for _ in range(9):
            mid = 0.5 * (lo + hi); oj, op = td / "a.jxl", td / "a.png"
            subprocess.run(["cjxl", str(p), str(oj), "-d", f"{mid:.4f}", "-e", "7"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["djxl", str(oj), str(op)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            bpp, dec = oj.stat().st_size * 8.0 / pix, Image.open(op).convert("RGB")
            if abs(bpp - tbpp) < best_err: best_err, best_dec, best_bpp = abs(bpp - tbpp), dec, bpp
            if abs(bpp - tbpp) <= 0.01 * max(tbpp, 0.1): break
            lo, hi = (mid, hi) if bpp > tbpp else (lo, mid)
        return best_dec, best_bpp
    lo_q, hi_q, u_av = 1, 98, (cn == "avif" and shutil.which("avifenc") is not None)
    for _ in range(8):
        if lo_q > hi_q: break
        mq = (lo_q + hi_q) // 2
        if u_av:
            oa, op = td / "a.avif", td / "a.png"
            subprocess.run(["avifenc", "-s", "6", "-q", str(mq), "--yuv", "420", str(p), str(oa)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); raw = oa.read_bytes()
            if shutil.which("avifdec"): subprocess.run(["avifdec", str(oa), str(op)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); dec = Image.open(op).convert("RGB")
            else: dec = Image.open(io.BytesIO(raw)).convert("RGB")
        else:
            buf = io.BytesIO(); im.save(buf, format="AVIF" if cn == "avif" else "WEBP", quality=mq, **({"speed": 6} if cn == "avif" else {"method": 6})); raw = buf.getvalue(); dec = Image.open(io.BytesIO(raw)).convert("RGB")
        bpp = len(raw) * 8.0 / pix
        if abs(bpp - tbpp) < best_err: best_err, best_dec, best_bpp = abs(bpp - tbpp), dec, bpp
        if abs(bpp - tbpp) <= 0.015 * max(tbpp, 0.1): break
        lo_q, hi_q = (lo_q, mq - 1) if bpp > tbpp else (mq + 1, hi_q)
    return best_dec, best_bpp


def run_image_benchmark(*, use_gpu_judges: bool, max_clic: int = 41) -> Path:
    from huggingface_hub import snapshot_download
    from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
    ensure_pulse_importable(); from codec.checkpoint import load_model
    dev, img_root, stock_dir = get_device(), CACHE_ROOT / "image_sets", CACHE_ROOT / "stock_pulse" / "pulse-l-perceptual"
    if len(list((img_root / "clic2021_valid").glob("*.png")) if (img_root / "clic2021_valid").exists() else []) < 30:
        snapshot_download("SCU-VIP-Lab/compression-eval-datasets", repo_type="dataset", local_dir=str(img_root), allow_patterns=["kodak/*.png", "clic2021_valid/*.png"])
    if not (stock_dir / "model.pt").exists(): snapshot_download("zhaoyangjia/PULSE", repo_type="model", local_dir=str(CACHE_ROOT / "stock_pulse"), allow_patterns=["pulse-l-perceptual/*"])
    topiq = cvvdp = dists_m = None
    if use_gpu_judges:
        from benchmarks.human_judges_2026 import ColorVideoVDPJudge, TOPIQPIPALJudge
        topiq, cvvdp = TOPIQPIPALJudge(device=dev), ColorVideoVDPJudge(device=dev)
        try:
            import pyiqa
            dists_m = pyiqa.create_metric("dists", device=dev, as_loss=False)
        except Exception: pass
    has_jxl = shutil.which("cjxl") is not None and shutil.which("djxl") is not None
    stock_m, v54_m = OmniImageV5PulseROI(load_model(stock_dir, device=dev, entropy=True)).to(dev).eval(), OmniImageV5PulseROI(load_model(ensure_omni_v54_bundle_dir(), device=dev, entropy=True)).to(dev).eval()
    mspec = [("psnr_db", False), ("ssim", False), ("lpips", True)] + ([("dists", True), ("topiq_fr_pipal", False), ("cvvdp_jod_std", False), ("cvvdp_jod_zoom", False)] if use_gpu_judges else [])
    def _sc(orig: Image.Image, dec: Image.Image, bpp: float) -> dict[str, float]:
        r = {"bpp": bpp, "psnr_db": float(compute_psnr(orig, dec)), "ssim": float(compute_ssim(orig, dec, max_side=1024)), "lpips": float(compute_lpips(orig, dec, max_side=1024))}
        if dists_m is not None:
            o_t = torch.from_numpy(np.asarray(orig, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            d_t = torch.from_numpy(np.asarray(dec, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            with torch.no_grad(): r["dists"] = float(dists_m(d_t, o_t).mean().item())
        if topiq is not None and (t := topiq.score_image(orig, dec).get("topiq_pipal")) is not None: r["topiq_fr_pipal"] = float(t)
        if cvvdp is not None:
            c = cvvdp.score_image(orig, dec)
            if c.get("cvvdp_jod_std") is not None: r["cvvdp_jod_std"] = float(c["cvvdp_jod_std"])
            if c.get("cvvdp_jod_zoom") is not None: r["cvvdp_jod_zoom"] = float(c["cvvdp_jod_zoom"])
        return r
    out: dict[str, Any] = {"benchmark": "standard_image_matched_rate", "device": str(dev), "gpu_judges": use_gpu_judges, "jxl_enabled": has_jxl, "datasets": {}}
    for dn, paths in [("kodak24", sorted((img_root / "kodak").glob("*.png"))), ("clic2021_valid", sorted((img_root / "clic2021_valid").glob("*.png"))[:max_clic])]:
        imgs, curves = [(p, Image.open(p).convert("RGB")) for p in paths], {}
        with tempfile.TemporaryDirectory() as tds:
            for cn in (["avif", "webp"] + (["jxl"] if has_jxl else [])):
                curves[cn] = []
                for tb in (0.15, 0.25, 0.35, 0.50):
                    rows = [_sc(im, *_bin_search_img(im, p, cn, tb, Path(tds))) for p, im in imgs]
                    pt = {"target_bpp": tb, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}}
                    curves[cn].append(pt); print(f"  [{dn} {cn:14s} @{tb:.2f}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f} LPIPS={pt['lpips']:.4f} TOPIQ={pt.get('topiq_fr_pipal','-')} JOD={pt.get('cvvdp_jod_std','-')}", flush=True)
        for cn, mod in [("stock_pulse_l", stock_m), ("omni_image_v54", v54_m)]:
            curves[cn] = []
            for qp in range(8):
                rows = [_sc(im, Image.fromarray(mod.decompress_rgb_u8(pl, use_refiner=False)), float(mt["bpp"])) for _, im in imgs for pl, mt in [mod.compress_rgb_u8(np.asarray(im), qp=qp, use_roi=False)]]
                pt = {"qp": qp, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}}
                curves[cn].append(pt); print(f"  [{dn} {cn:14s} qp={qp}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f} LPIPS={pt['lpips']:.4f} TOPIQ={pt.get('topiq_fr_pipal','-')} JOD={pt.get('cvvdp_jod_std','-')}", flush=True)
        bdr = {f"omni_v54_vs_{rn}": {mk: bd_rate_pchip([x["bpp"] for x in curves[rn]], [x[mk] for x in curves[rn]], [x["bpp"] for x in curves["omni_image_v54"]], [x[mk] for x in curves["omni_image_v54"]], lower_is_better=lib) for mk, lib in mspec if mk in curves[rn][0]} for rn in curves if rn != "omni_image_v54"}
        out["datasets"][dn] = {"n_images": len(paths), "curves": curves, "bd_rate_pct": bdr}
    OUT_DIR.mkdir(parents=True, exist_ok=True); out_p = OUT_DIR / "image_matched_rate.json"
    out_p.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8"); print(f">>> SAVED {out_p}", flush=True); return out_p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["audio_local", "image_local", "image_gpu"], required=True); ap.add_argument("--max-clic", type=int, default=41); a = ap.parse_args()
    run_audio_local() if a.mode == "audio_local" else run_image_benchmark(use_gpu_judges=(a.mode == "image_gpu"), max_clic=a.max_clic)
