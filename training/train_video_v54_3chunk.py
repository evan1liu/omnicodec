"""OmniVideo-V5.4: 3-Chunk (25f) Paused-JOD + MSE Polish on DCVC-UF HT-L (120.54M)."""
from __future__ import annotations

import argparse, gc, json, math, random, subprocess, tempfile, time
from pathlib import Path
from typing import Any
import lpips, numpy as np, torch
from torch.utils.data import DataLoader
from benchmarks.eval_video_uvg_mcl import Video25FrameDS, ensure_mcl_jcv, ensure_uvg, eval_dcvc_seq, eval_ffmpeg_seq, read_yuv420_rgb, score_vid
from benchmarks.human_judges_2026 import ColorVideoVDPJudge, TOPIQPIPALJudge
from benchmarks.standard_rd_benchmarks import bd_rate_pchip, ensure_omni_v54_bundle_dir
from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
from omnicodec.neural.video_dcvc_uf import OmniVideoDCVCUF
from training.cu_watchdog import BudgetGuard, _seed_all, _sync_hf_checkpoint
from training.datasets_open_world import VIDEO_CACHE_DIR, _extract_7frame_clips_from_hf_video_tars, _extract_7frame_clips_from_screen_recording_repos
from training.train_pulse_e2e_human import DenseDinoSemanticLoss, _color_and_contrast_lock, _worst32
from training.train_video_dcvc_uf import ensure_pretrained_dcvc_uf
from training.train_video_v53_gen import _save_fp16, _temporal_lock_loss

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks/results_standard_2026/video_v54_targeted.json"
OUT_CKPT = REPO_ROOT / "models/omni_video_v54_3chunk.pt"
METRICS = (("psnr_db", False), ("ssim", False), ("lpips", True), ("topiq_fr_pipal", False), ("cvvdp_video_jod_30fps", False), ("cvvdp_paused_jod_mean", False))


def _ensure_25f_clips(crop: int, clips_dir: Path | None = None) -> list[Path]:
    d = clips_dir or (VIDEO_CACHE_DIR / "v54_25f"); clips = sorted(d.rglob("*.npz")) if d.exists() else []
    if len(clips) >= 800: return clips
    d.mkdir(parents=True, exist_ok=True); cm = max(288, crop)
    _extract_7frame_clips_from_hf_video_tars("lmms-lab/LLaVA-Video-178K", ["0_30_s_youtube_v0_1/0_30_s_youtube_v0_1_videos_1.tar.gz", "0_30_s_youtube_v0_1/0_30_s_youtube_v0_1_videos_2.tar.gz", "0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz"], d / "llava", target_clips=1000, seq_len=25, crop_min=cm)
    _extract_7frame_clips_from_hf_video_tars("zengxianyu/open-sora-pexels-subset", [f"videos/5000_0_shard_{s:04d}.tar" for s in (16, 17, 18, 19, 20)], d / "pexels", target_clips=800, seq_len=25, crop_min=cm)
    _extract_7frame_clips_from_screen_recording_repos(["HumynLabs/flight-booking-screen-recording", "vvijwal/Quick_Commerce_Grocery_App_Screen_Recording_Dataset"], d / "screen", target_clips=300, seq_len=25, crop_min=cm)
    return sorted(d.rglob("*.npz"))


def eval_svtav1_ld(yuv_p: Path, crf: int, n: int = 96) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory() as tds:
        td = Path(tds); ep, dy = td / "o.ivf", td / "d.yuv"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080", "-r", "30", "-i", str(yuv_p), "-frames:v", str(n), "-c:v", "libsvtav1", "-preset", "6", "-crf", str(crf), "-g", str(n), "-svtav1-params", "pred-struct=1:lookahead=0", str(ep)], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(ep), "-f", "rawvideo", "-pix_fmt", "yuv420p", str(dy)], check=True)
        return read_yuv420_rgb(dy, 1920, 1080, n), ep.stat().st_size


@torch.no_grad()
def eval_curve(m: OmniVideoDCVCUF, kf_c: OmniImageV5PulseROI, ylist: list[tuple[str, Path]], n_f: int, tq: TOPIQPIPALJudge, cv: ColorVideoVDPJudge, dev: torch.device, tag: str, qps: tuple[int, ...] = (12, 24, 36, 48, 60)) -> list[dict[str, Any]]:
    m.eval(); curve = []
    for qp in qps:
        rows, c0s, crs = [], [], []
        for _, yp in ylist:
            fr = read_yuv420_rgb(yp, 1920, 1080, n_f); dec, tb, cs = eval_dcvc_seq(m, kf_c, fr, qp, dev)
            rows.append(score_vid(fr, dec, tb, tq, cv)); c0s.append(cs["ch0_bpp"]); crs.append(cs["ch_rest_mean_bpp"]); del fr, dec
        pt = {"qp": qp, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}, "ch0_bpp": round(float(np.mean(c0s)), 5), "ch_rest_mean_bpp": round(float(np.mean(crs)), 5)}
        curve.append(pt); print(f"  [{tag:16s} qp={qp}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f} SSIM={pt['ssim']:.4f} LPIPS={pt['lpips']:.4f} TOPIQ={pt['topiq_fr_pipal']:.4f} JOD30={pt['cvvdp_video_jod_30fps']:.3f} Paused={pt['cvvdp_paused_jod_mean']:.3f}", flush=True)
    m.clear_dpb(); return curve


def _bdr(rc: list[dict], tc: list[dict]) -> dict[str, float | None]:
    return {mk: bd_rate_pchip([x["bpp"] for x in rc], [x[mk] for x in rc], [x["bpp"] for x in tc], [x[mk] for x in tc], lower_is_better=lib) for mk, lib in METRICS}


def train_and_gate(a: argparse.Namespace) -> Path:
    _seed_all(a.seed); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    from huggingface_hub import hf_hub_download
    base_p, v53_p = ensure_pretrained_dcvc_uf("htl"), Path(a.v53_ckpt)
    if not v53_p.exists(): v53_p.parent.mkdir(parents=True, exist_ok=True); hf_hub_download("evan1liu/omnicodec-weights", "omni_video_dcvc_uf.pt", repo_type="model", local_dir=str(v53_p.parent))
    ensure_pulse_importable(); from codec.checkpoint import load_model
    kf_c = OmniImageV5PulseROI(load_model(ensure_omni_v54_bundle_dir(), device=dev, entropy=True)).to(dev).eval()
    tq_ev, cv_ev = TOPIQPIPALJudge(device=dev), ColorVideoVDPJudge(device=dev)  # Strictly EVAL-ONLY!
    uvg_p, mcl_p = ensure_uvg(a.n_frames), ensure_mcl_jcv(6, a.n_frames)
    ab_p = REPO_ROOT / "benchmarks/results_standard_2026/video_uvg_mcl_ablation.json"
    cached = json.loads(ab_p.read_text(encoding="utf-8")).get("datasets", {}) if ab_p.exists() else {}

    eval_qps = tuple(int(x.strip()) for x in str(a.eval_qps).split(",") if x.strip())
    if not a.eval_only:
        st_uvg = cached.get("uvg_7x1080p", {}).get("curves", {}).get("stock_dcvc_uf_htl")
        if st_uvg is None: sm = OmniVideoDCVCUF("htl").to(dev).eval(); sm.load_pretrained_microsoft(base_p); st_uvg = eval_curve(sm, kf_c, uvg_p, a.n_frames, tq_ev, cv_ev, dev, "stock_uvg", qps=(24, 36, 48, 60)); del sm; torch.cuda.empty_cache()
        model = OmniVideoDCVCUF("htl").to(dev); model.load_pretrained_microsoft(base_p)
        if a.init_from == "v53": ck = torch.load(v53_p, map_location="cpu", weights_only=False); model.load_state_dict(ck.get("state_dict", ck), strict=False)
        elif a.init_from != "stock" and Path(a.init_from).exists(): ck = torch.load(a.init_from, map_location="cpu", weights_only=False); model.load_state_dict(ck.get("state_dict", ck), strict=False)
        for p in model.parameters(): p.requires_grad_(True)
        print(f"\n=== OmniVideo-V5.4 3-CHUNK ({a.init_from} init | {sum(p.numel() for p in model.parameters())/1e6:.2f}M | crop={a.crop} bs={a.batch_size}x{a.grad_accum} lr={a.lr} rm={a.rate_mult} mse={a.mse_w} lp={a.lpips_w} steps={a.steps} qps={eval_qps}) ===", flush=True)
        lp_v, lp_a, dino = lpips.LPIPS(net="vgg").to(dev).eval().requires_grad_(False), lpips.LPIPS(net="alex").to(dev).eval().requires_grad_(False), DenseDinoSemanticLoss(dev, img_size=336)
        import pycvvdp
        cv_30 = pycvvdp.cvvdp(display_name="standard_4k", device=dev, quiet=True)
        try: cv_p = pycvvdp.cvvdp(display_name="standard_4k", display_geometry=pycvvdp.vvdp_display_geometry([3840, 2160], ppd=24.0), device=dev, quiet=True)
        except Exception: cv_p = pycvvdp.cvvdp(display_name="standard_4k", device=dev, quiet=True); setattr(getattr(cv_p, "display_geometry", object()), "ppd", 24.0)
        clips = _ensure_25f_clips(a.crop, Path(a.clips_dir) if a.clips_dir else None); print(f"  Loaded {len(clips)} native >=288px 25f open-world clips", flush=True)
        dl = DataLoader(Video25FrameDS(clips, crop=a.crop, n=max(4000, a.steps * a.batch_size * a.grad_accum + 64)), batch_size=a.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        opt, lams = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.98)), torch.exp(torch.linspace(math.log(10.0), math.log(2048.0), 64, device=dev))
        guard, best_sc, best_p, step, micro, t0, acc = BudgetGuard(max_hours=a.max_hours, name="video_v54_3chunk"), 1e9, Path(a.out_ckpt), 0, 0, time.perf_counter(), [0.0] * 7
        opt.zero_grad(set_to_none=True); model.train()
        while step < a.steps and not guard.should_stop()[0]:
            for seq in dl:
                stop_now, rsn = guard.should_stop()
                if step >= a.steps or stop_now:
                    if stop_now: print(f"  [V5.4] stopped cleanly: {rsn}", flush=True)
                    break
                micro += 1; seq = seq.to(dev, non_blocking=True); b, kf = seq.shape[0], seq[:, 0]; chs = [[seq[:, 1 + c * 8 + k] for k in range(8)] for c in range(3)]
                qpi = random.randint(16, 62) if random.random() < 0.80 else random.randint(0, 15); lam = float(lams[qpi].item())
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    model.set_keyframe_rgb(kf); outs = [model.forward_chunk_train(chs[c], qp=qpi, reset_feature_memory=False) for c in range(3)]
                    bpp_c, bpp_f = sum(o["bpp_chunk"].float() for o in outs) / 3.0, sum(o["bpp_per_frame"].float() for o in outs) / 3.0
                    m8, mw = sum(o["mse_8"].float() for o in outs) / 3.0, sum(o["mse_worst_frame"].float() for o in outs) / 3.0
                with torch.amp.autocast("cuda", enabled=False):
                    fm = random.choice((1, 2, 3, 4)); pairs = [(outs[c]["x_hat_rgb"][fi].float(), chs[c][fi].float()) for c in range(3) for fi in (fm, 7)]
                    lpt = dnt = cft = w32 = cht = torch.zeros(b, device=dev)
                    for r0, t0t in pairs:
                        r1, t1t = r0 * 2.0 - 1.0, t0t * 2.0 - 1.0
                        lpt = lpt + (0.70 * lp_v(r1, t1t).flatten(1).mean(1) + 0.30 * lp_a(r1, t1t).flatten(1).mean(1)) / len(pairs)
                        dnt, cft, w32, cht = dnt + dino(r0, t0t) / len(pairs), cft + _color_and_contrast_lock(r0, t0t) / len(pairs), w32 + _worst32(r0, t0t) / len(pairs), cht + torch.sqrt((r0 - t0t).pow(2) + 1e-6).mean(dim=(1, 2, 3)) / len(pairs)
                    cv_pl = cv_p.loss(torch.cat([outs[c]["x_hat_rgb"][fm].float() for c in range(3)], 0).clamp(0, 1), torch.cat([chs[c][fm].float() for c in range(3)], 0).clamp(0, 1), dim_order="BCHW").reshape(-1).mean().expand(b)
                    cv_vl = torch.zeros(b, device=dev)
                    if micro % 2 == 0:
                        ci, k2 = (2 if micro % 4 == 0 else 1), min(2, b)
                        ev = torch.stack([outs[ci - 1]["x_hat_rgb"][-1][:k2].detach().float()] + [x[:k2].float() for x in outs[ci]["x_hat_rgb"]], dim=2).clamp(0, 1)
                        ov = torch.stack([chs[ci - 1][-1][:k2].float()] + [x[:k2].float() for x in chs[ci]], dim=2).clamp(0, 1)
                        cv_vl = cv_30.loss(ev, ov, dim_order="BCFHW", frames_per_second=30.0).reshape(-1).mean().expand(b)
                    ancs = [kf.float(), outs[0]["x_hat_rgb"][-1].detach().float(), outs[1]["x_hat_rgb"][-1].detach().float()]
                    bts = [_temporal_lock_loss([x.float() for x in outs[c]["x_hat_rgb"]], [x.float() for x in chs[c]], ancs[c]) for c in range(3)]
                    boil_m = sum(x[0] for x in bts) / 3.0
                    p_core = a.lpips_w * lpt + 0.55 * cv_pl + 0.35 * cv_vl + 0.05 * dnt + 0.08 * cft + 0.08 * w32 + 0.60 * cht + 1.50 * boil_m + 0.80 * (sum(x[1] for x in bts) / 3.0)
                    p_sc = max(0.04, min(0.65, 0.14 * ((lam / 250.0) ** 0.65)))
                    loss = (a.rate_mult * bpp_c + lam * (a.mse_w * m8 + 0.10 * mw) + p_sc * p_core).mean() / float(a.grad_accum)
                if torch.isfinite(loss): loss.backward()
                model.clear_dpb()
                if micro % a.grad_accum == 0:
                    step += 1; opt.param_groups[0]["lr"] = a.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - 1) / max(1, a.steps)))))
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
                    for i, val in enumerate((loss.item() * a.grad_accum, bpp_f.mean().item(), cv_pl.mean().item(), cv_vl.mean().item(), lpt.mean().item(), boil_m.mean().item())): acc[i] += float(val)
                    acc[6] += 1
                    if step % 50 == 0 or step == a.steps: n = max(1, acc[6]); print(f"  [V5.4 {step:4d}/{a.steps}] loss={acc[0]/n:.4f} bpp={acc[1]/n:.4f} cvP={acc[2]/n:.3f} cv30={acc[3]/n:.3f} lp={acc[4]/n:.4f} boil={acc[5]/n:.4f} qp={qpi:02d} | {time.perf_counter()-t0:.0f}s", flush=True); acc = [0.0] * 7
                    if step % a.eval_every == 0 or step == a.steps:
                        _save_fp16(model, best_p.with_suffix(".latest.pt"), {"version": "v5.4_3chunk", "step": step, "init_from": a.init_from})
                        bs = _bdr(st_uvg, eval_curve(model, kf_c, uvg_p, a.n_frames, tq_ev, cv_ev, dev, f"v54_s{step}_uvg", qps=eval_qps))
                        bv = {k: (x if x is not None else 50.0) for k, x in bs.items()}; sc = 1.6 * bv["cvvdp_paused_jod_mean"] + 1.5 * bv["cvvdp_video_jod_30fps"] + 1.4 * bv["topiq_fr_pipal"] + 1.4 * bv["psnr_db"] + bv["ssim"] + bv["lpips"]
                        print(f"  >>> [UVG Gate s={step}] vs Stock={bs} | score={sc:.2f} (best={best_sc:.2f})", flush=True)
                        if sc < best_sc: best_sc = sc; _save_fp16(model, best_p, {"version": "v5.4_3chunk", "step": step, "init_from": a.init_from, "uvg_bdr_vs_stock": bs}); _sync_hf_checkpoint(best_p)
                        model.train()
        if not best_p.exists(): _save_fp16(model, best_p, {"version": "v5.4_3chunk", "step": step, "init_from": a.init_from})
        del model, opt, lp_v, lp_a, dino, cv_30, cv_p; gc.collect(); torch.cuda.empty_cache()

    print("\n=== FINAL OFFICIAL 96f EVALUATION: UVG (7x1080p) + MCL-JCV (6x1080p) ===", flush=True)
    v54_m = OmniVideoDCVCUF.load_checkpoint(Path(a.out_ckpt), device=dev)
    res: dict[str, Any] = {"benchmark": "omni_video_v54_3chunk_targeted", "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "n_frames": a.n_frames, "ckpt": str(a.out_ckpt), "datasets": {}}
    vvc_p = REPO_ROOT / "benchmarks/results_standard_2026/video_vvc_h266_uvg.json"
    vvc_curves = json.loads(vvc_p.read_text(encoding="utf-8")).get("curves", {}) if vvc_p.exists() else {}
    for dn, yl in [("uvg_7x1080p", uvg_p), ("mcl_jcv_1080p", mcl_p)]:
        if not yl: continue
        curves: dict[str, list[dict]] = {("svt_av1_ra" if k == "svt_av1" else k): cached[dn]["curves"][k] for k in ("stock_dcvc_uf_htl", "omni_video_v53", "x265", "svt_av1", "svt_av1_ld") if k in cached.get(dn, {}).get("curves", {})}
        if dn == "uvg_7x1080p":
            for vk in ("vvc_low_delay", "vvc_random_access"):
                if vk in vvc_curves: curves[vk] = vvc_curves[vk]
        if "stock_dcvc_uf_htl" not in curves: sm = OmniVideoDCVCUF("htl").to(dev).eval(); sm.load_pretrained_microsoft(base_p); curves["stock_dcvc_uf_htl"] = eval_curve(sm, kf_c, yl, a.n_frames, tq_ev, cv_ev, dev, f"stock_{dn}", qps=(24, 36, 48, 60)); del sm
        if "omni_video_v53" not in curves: vm = OmniVideoDCVCUF.load_checkpoint(v53_p, device=dev); curves["omni_video_v53"] = eval_curve(vm, kf_c, yl, a.n_frames, tq_ev, cv_ev, dev, f"v53_{dn}", qps=(24, 36, 48, 60)); del vm
        if "x265" not in curves: curves["x265"] = [{"crf": c, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}} for c in (38, 33, 28, 23) for rows in [[score_vid(fr, *eval_ffmpeg_seq(y, "x265", c, a.n_frames), tq_ev, cv_ev) for _, y in yl for fr in [read_yuv420_rgb(y, 1920, 1080, a.n_frames)]]]]
        if "svt_av1_ld" not in curves:
            curves["svt_av1_ld"] = []
            for c in (60, 52, 44, 36):
                rows = [score_vid(fr, *eval_svtav1_ld(y, c, a.n_frames), tq_ev, cv_ev) for _, y in yl for fr in [read_yuv420_rgb(y, 1920, 1080, a.n_frames)]]
                pt = {"crf": c, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}}; curves["svt_av1_ld"].append(pt)
                print(f"  [{dn} svt_av1_ld crf={c}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f} TOPIQ={pt['topiq_fr_pipal']:.4f} JOD30={pt['cvvdp_video_jod_30fps']:.3f} Paused={pt['cvvdp_paused_jod_mean']:.3f}", flush=True)
        curves["omni_video_v54"] = eval_curve(v54_m, kf_c, yl, a.n_frames, tq_ev, cv_ev, dev, f"v54_{dn}", qps=eval_qps)
        ref_names = ("stock_dcvc_uf_htl", "omni_video_v53", "x265", "svt_av1_ld", "svt_av1_ra", "vvc_low_delay", "vvc_random_access")
        bdr = {f"omni_video_v54_vs_{rn}": _bdr(curves[rn], curves["omni_video_v54"]) for rn in ref_names if rn in curves}
        ds_entry: dict[str, Any] = {"sequences": [n for n, _ in yl], "curves": curves, "bd_rate_pct": bdr}
        c4 = [pt for pt in curves["omni_video_v54"] if int(pt["qp"]) in (24, 36, 48, 60)]
        if len(c4) == 4 and len(curves["omni_video_v54"]) != 4:
            curves["omni_video_v54_4pt_qp24_60"] = c4
            ds_entry["bd_rate_pct_4pt_qp24_60"] = {f"omni_video_v54_vs_{rn}": _bdr(curves[rn], c4) for rn in ref_names if rn in curves}
        res["datasets"][dn] = ds_entry; print(f"\n>>> [{dn}] V5.4 BD-Rate (%):\n{json.dumps(bdr, indent=2)}", flush=True)
    out_j = Path(a.out_json); out_j.parent.mkdir(parents=True, exist_ok=True); out_j.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8"); print(f">>> SAVED {out_j}", flush=True); return out_j


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for fl, df, tp in (("--steps", 1600, int), ("--batch-size", 2, int), ("--grad-accum", 2, int), ("--crop", 256, int), ("--lr", 3.5e-5, float), ("--rate-mult", 1.02, float), ("--mse-w", 0.92, float), ("--lpips-w", 0.08, float), ("--eval-every", 400, int), ("--n-frames", 96, int), ("--max-hours", 4.8, float), ("--seed", 2026, int), ("--init-from", "stock", str), ("--eval-qps", "12,24,36,48,60", str), ("--clips-dir", "", str), ("--v53-ckpt", str(REPO_ROOT / "models/omni_video_dcvc_uf.pt"), str), ("--out-ckpt", str(OUT_CKPT), str), ("--out-json", str(OUT_JSON), str)): ap.add_argument(fl, type=tp, default=df)
    ap.add_argument("--eval-only", action="store_true"); train_and_gate(ap.parse_args())
