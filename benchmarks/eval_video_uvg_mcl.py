"""Bet B: Official UVG (7x 1080p) + MCL-JCV Video Benchmarks & 1/2/3-Chunk Unrolling Ablation."""

from __future__ import annotations

import argparse, gc, json, math, random, shutil, subprocess, tempfile, time, zipfile
from pathlib import Path
from typing import Any

import cv2, lpips, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from benchmarks.human_judges_2026 import ColorVideoVDPJudge, TOPIQPIPALJudge
from benchmarks.standard_rd_benchmarks import bd_rate_pchip, ensure_omni_v54_bundle_dir
from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim
from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, OmniVideoDCVCUF
from training.cu_watchdog import BudgetGuard, _seed_all
from training.datasets_open_world import VIDEO_CACHE_DIR, _extract_7frame_clips_from_hf_video_tars
from training.train_pulse_e2e_human import DenseDinoSemanticLoss, _color_and_contrast_lock, _peak_patch_crops, _worst32
from training.train_video_dcvc_uf import ensure_pretrained_dcvc_uf

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "benchmarks" / "results_standard_2026" / "video_uvg_mcl_ablation.json"
DATA_ROOT = Path("/workspace/data/video_std_bench")
UVG_SEQS = [(s, f"https://ultravideo.fi/video/{s}_1920x1080_120fps_420_8bit_YUV_RAW.7z") for s in ("Beauty", "Bosphorus", "HoneyBee", "Jockey", "ReadySetGo", "ShakeNDry", "YachtRide")]


def read_yuv420_rgb(yuv_p: Path, w: int = 1920, h: int = 1080, n: int = 96) -> np.ndarray:
    fb, out = w * h * 3 // 2, np.empty((n, h, w, 3), dtype=np.uint8)
    with yuv_p.open("rb") as f:
        for i in range(n):
            buf = f.read(fb)
            if len(buf) < fb: return out[:i]
            out[i] = cv2.cvtColor(np.frombuffer(buf, np.uint8).reshape(h * 3 // 2, w), cv2.COLOR_YUV2RGB_I420)
    return out


def ensure_uvg(n: int = 96) -> list[tuple[str, Path]]:
    d, need, out = DATA_ROOT / "uvg_96f", n * (1920 * 1080 * 3 // 2), []; d.mkdir(parents=True, exist_ok=True)
    for name, url in UVG_SEQS:
        dst = d / f"{name}_1920x1080_{n}f.yuv"
        if not (dst.exists() and dst.stat().st_size == need):
            print(f">>> Downloading UVG {name}...", flush=True)
            with tempfile.TemporaryDirectory(dir=str(DATA_ROOT)) as tds:
                td = Path(tds); arc = td / f"{name}.7z"
                subprocess.run(["aria2c", "-x", "8", "-s", "8", "-q", "-d", str(td), "-o", arc.name, url] if shutil.which("aria2c") else ["curl", "-sSL", "-o", str(arc), url], check=True)
                subprocess.run(["7z", "x", "-y", f"-o{td}", str(arc)], check=True, stdout=subprocess.DEVNULL)
                with sorted(td.rglob("*.yuv"))[0].open("rb") as fi, dst.open("wb") as fo:
                    rem = need
                    while rem > 0 and (ck := fi.read(min(rem, 16 << 20))): fo.write(ck); rem -= len(ck)
        out.append((name, dst))
    return out


def ensure_mcl_jcv(n_seqs: int = 6, n: int = 96) -> list[tuple[str, Path]]:
    from huggingface_hub import HfApi, hf_hub_download
    d, need = DATA_ROOT / "mcl_jcv_96f", n * (1920 * 1080 * 3 // 2); d.mkdir(parents=True, exist_ok=True)
    out = [(p.stem, p) for p in sorted(d.glob("*.yuv"))]
    if len(out) >= n_seqs: return out[:n_seqs]
    for zn in sorted(f for f in HfApi().list_repo_files("uscmcl/MCL-JCV_Dataset", repo_type="dataset") if f.endswith(".zip")):
        if len(out) >= n_seqs: break
        try:
            zp = Path(hf_hub_download("uscmcl/MCL-JCV_Dataset", zn, repo_type="dataset"))
            with zipfile.ZipFile(zp) as zf:
                for mem in [m for m in zf.namelist() if m.lower().endswith(".yuv")]:
                    if len(out) >= n_seqs or zf.getinfo(mem).file_size < need: continue
                    dst = d / f"{Path(mem).stem}_{n}f.yuv"
                    if not (dst.exists() and dst.stat().st_size == need):
                        with zf.open(mem) as fi, dst.open("wb") as fo:
                            rem = need
                            while rem > 0 and (ck := fi.read(min(rem, 16 << 20))): fo.write(ck); rem -= len(ck)
                    if dst.stat().st_size == need: out.append((Path(mem).stem, dst))
            zp.unlink(missing_ok=True)
        except Exception as exc: print(f"  [MCL warn] {zn}: {exc}", flush=True)
    return out[:n_seqs]


def score_vid(ref: np.ndarray, dec: np.ndarray, nb: int, topiq: TOPIQPIPALJudge, cvvdp: ColorVideoVDPJudge) -> dict[str, float]:
    n, h, w, _ = ref.shape; psnrs = [float(compute_psnr(ref[i], dec[i])) for i in range(n)]
    idxs = np.linspace(0, n - 1, min(n, 12), dtype=int)
    tqs = [float(t) for i in idxs if (t := topiq.score_image(Image.fromarray(ref[i]), Image.fromarray(dec[i])).get("topiq_pipal")) is not None]
    ssims = [float(compute_ssim(ref[i], dec[i], max_side=768)) for i in idxs]
    lps = [float(compute_lpips(Image.fromarray(ref[i]), Image.fromarray(dec[i]), max_side=768)) for i in idxs]
    s0 = min(8, max(0, n - 24)); cv = cvvdp.score_video([ref[i] for i in range(s0, min(n, s0 + 24))], [dec[i] for i in range(s0, min(n, s0 + 24))], fps=30.0, paused_sample_count=8)
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return {"bpp": nb * 8.0 / float(n * h * w), "mbps_30fps": nb * 8.0 / (n / 30.0) / 1e6, "psnr_db": float(np.mean(psnrs)), "psnr_worst_db": float(np.min(psnrs)),
            "ssim": float(np.mean(ssims)), "lpips": float(np.mean(lps)), "topiq_fr_pipal": float(np.mean(tqs)) if tqs else 0.0,
            "cvvdp_video_jod_30fps": float(cv["cvvdp_video_jod_30fps"] or 0.0), "cvvdp_paused_jod_mean": float(cv["cvvdp_paused_jod_mean"] or 0.0), "cvvdp_paused_jod_min": float(cv["cvvdp_paused_jod_min"] or 0.0)}


@torch.no_grad()
def eval_dcvc_seq(model: OmniVideoDCVCUF, kf_c: OmniImageV5PulseROI, fr: np.ndarray, qp: int, dev: torch.device, refiner: Any = None) -> tuple[np.ndarray, int, dict[str, float]]:
    n, h, w, _ = fr.shape; kfb, _ = kf_c.compress_rgb_u8(fr[0], qp=max(0, min(7, int(round(qp / 63.0 * 6.0)) + 1)), use_roi=False); kfr = kf_c.decompress_rgb_u8(kfb, use_refiner=False)
    dec, tot, c0b, crb = [kfr], len(kfb), 0, []
    kf_t = torch.from_numpy(kfr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
    model.set_keyframe_rgb(kf_t); prev_dec_t, prev_enh_t = kf_t, kf_t
    nc = (n - 1 + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY
    for ci in range(nc):
        f0, f1 = 1 + ci * HT_FRAME_DELAY, min(n, 1 + (ci + 1) * HT_FRAME_DELAY)
        ct = [torch.from_numpy(fr[f0 + i].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) for i in range(f1 - f0)]
        while len(ct) < HT_FRAME_DELAY: ct.append(ct[-1])
        bl, recs = model.compress_chunk(ct, qp=qp, reset_feature_memory=((ci + 1) % 10 == 0 and ci + 1 < nc), return_recon=True)
        tot += len(bl)
        if ci == 0: c0b = len(bl)
        else: crb.append(len(bl))
        for i in range(f1 - f0):
            ft = recs[i].to(dev)
            if refiner is not None:
                enh = refiner.forward_frame(ft, prev_dec_t, prev_enh_t, float(qp) / 63.0)
                prev_dec_t, prev_enh_t, ft = ft, enh, enh
            dec.append((ft[0].cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
    pc = float(HT_FRAME_DELAY * h * w); return np.stack(dec[:n], 0), tot, {"ch0_bpp": c0b * 8.0 / pc, "ch_rest_mean_bpp": (float(np.mean(crb)) * 8.0 / pc) if crb else 0.0}


def eval_ffmpeg_seq(yuv_p: Path, codec: str, crf: int, n: int = 96) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory() as tds:
        td = Path(tds); ep, dy = td / ("o.ivf" if codec == "svtav1" else "o.hevc"), td / "d.yuv"
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1920x1080", "-r", "30", "-i", str(yuv_p), "-frames:v", str(n)]
        cmd += (["-c:v", "libsvtav1", "-preset", "6", "-crf", str(crf), "-g", str(n), str(ep)] if codec == "svtav1"
                else ["-c:v", "libx265", "-preset", "medium", "-crf", str(crf), "-x265-params", f"keyint={n}:min-keyint={n}:scenecut=0:log-level=error", str(ep)])
        subprocess.run(cmd, check=True); subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(ep), "-f", "rawvideo", "-pix_fmt", "yuv420p", str(dy)], check=True)
        return read_yuv420_rgb(dy, 1920, 1080, n), ep.stat().st_size


class Video25FrameDS(Dataset):
    def __init__(self, paths: list[Path], crop: int = 256, n: int = 1200) -> None: self.paths, self.crop, self.n = paths, crop, n
    def __len__(self) -> int: return self.n
    def __getitem__(self, idx: int) -> torch.Tensor:
        for _ in range(10):
            try:
                a = np.load(self.paths[random.randrange(len(self.paths))])["frames"]; t, h, w, _ = a.shape
                if t < 8 or h < self.crop or w < self.crop: continue
                if t >= 25: s0 = random.randint(0, t - 25); seq = a[s0 : s0 + 25]
                else:
                    idxs, cur, d = [0], 0, 1
                    while len(idxs) < 25:
                        nxt = cur + d
                        if nxt >= t: d, nxt = -1, max(0, t - 2)
                        elif nxt < 0: d, nxt = 1, min(t - 1, 1)
                        cur = nxt; idxs.append(cur)
                    seq = a[idxs]
                y0, x0 = random.randint(0, h - self.crop), random.randint(0, w - self.crop); c = seq[:, y0 : y0 + self.crop, x0 : x0 + self.crop, :]
                return torch.from_numpy((c[:, :, ::-1, :].copy() if random.random() < 0.5 else c).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
            except Exception: continue
        return torch.zeros((25, 3, self.crop, self.crop), dtype=torch.float32)


def run_unrolling_ablation(base_ckpt: Path, uvg_paths: list[tuple[str, Path]], n_frames: int, kf_c: OmniImageV5PulseROI, topiq: TOPIQPIPALJudge, cvvdp: ColorVideoVDPJudge, stock_uvg: list[dict], dev: torch.device, steps: int) -> tuple[dict, dict]:
    v25_dir = VIDEO_CACHE_DIR / "ablation_25f"; clips = sorted(v25_dir.rglob("*.npz")) if v25_dir.exists() else []
    if len(clips) < 120:
        v25_dir.mkdir(parents=True, exist_ok=True)
        clips = _extract_7frame_clips_from_hf_video_tars("zengxianyu/open-sora-pexels-subset", ["videos/5000_0_shard_0016.tar", "videos/5000_0_shard_0017.tar"], v25_dir / "pexels", target_clips=240, seq_len=25, crop_min=288)
    vram_gb = (torch.cuda.get_device_properties(dev).total_memory / (1 << 30)) if dev.type == "cuda" else 24.0
    crop_sz, bs_micro, ga = (128, 1, 2) if vram_gb < 20.0 else ((192, 1, 2) if vram_gb < 32.0 else (256, 2, 1))
    amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8) else torch.float16
    amp_ok = (dev.type == "cuda")
    ds = Video25FrameDS(clips, crop=crop_sz, n=max(800, steps * bs_micro * ga * 2))
    fixed_b = [b for i, b in enumerate(DataLoader(ds, batch_size=bs_micro, shuffle=False, num_workers=0)) if i < 8]
    lp_a, lp_v, dino, lams = lpips.LPIPS(net="alex").to(dev).eval().requires_grad_(False), lpips.LPIPS(net="vgg").to(dev).eval().requires_grad_(False), DenseDinoSemanticLoss(dev, img_size=280), torch.exp(torch.linspace(math.log(10.0), math.log(2048.0), 64, device=dev))
    def grp(n: str) -> str:
        t = n.split(".")[0]
        if t in ("feature_adaptor_i", "feature_adaptor_m", "encoder", "decoder", "recon_head", "hyper_encoder", "hyper_decoder", "temporal_prior_encoder", "y_prior_fusion"): return t
        return "y_spatial_prior" if t.startswith("y_spatial_prior") else "other"
    probe, abl = {}, {}
    for nc in (1, 2, 3):
        _seed_all(42); m = OmniVideoDCVCUF("htl").to(dev); m.load_pretrained_microsoft(base_ckpt); m.train()
        for p in m.parameters(): p.requires_grad_(True)
        norms, nzs, cnts = {}, {}, {}; torch.cuda.reset_peak_memory_stats(dev); t0 = time.perf_counter()
        for seq in fixed_b:
            m.zero_grad(set_to_none=True); seq = seq.to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(amp_ok and amp_dt == torch.bfloat16)):
                m.set_keyframe_rgb(seq[:, 0]); bt = mt = lt = seq.new_tensor(0.0)
                for c in range(nc):
                    ch = [seq[:, 1 + c * 8 + k] for k in range(8)]; o = m.forward_chunk_train(ch, qp=18, reset_feature_memory=False)
                    bt, mt, lt = bt + o["bpp_chunk"].float().mean() / nc, mt + (0.25 * o["mse_8"].float().mean() + 0.15 * o["mse_worst_frame"].float().mean()) / nc, lt + lp_a(o["x_hat_rgb"][3].float() * 2 - 1, ch[3].float() * 2 - 1).mean() / nc
                (1.5 * bt + float(lams[18].item()) * mt + 0.25 * lt).backward()
            gs, gn, gt = {}, {}, {}
            for pn, p in m.named_parameters():
                g = grp(pn); gt[g] = gt.get(g, 0) + p.numel()
                if p.grad is not None: gf = p.grad.detach().float(); gs[g] = gs.get(g, 0.0) + float((gf * gf).sum().item()); gn[g] = gn.get(g, 0) + int((gf.abs() > 1e-12).sum().item())
            for g in gt: cnts[g] = gt[g]; norms.setdefault(g, []).append(math.sqrt(gs.get(g, 0.0))); nzs.setdefault(g, []).append(gn.get(g, 0) / max(1, gt[g]))
        probe[f"{nc}_chunk"] = {"n_chunks": nc, "seq_frames": 1 + 8 * nc, "peak_vram_gb": round(torch.cuda.max_memory_allocated(dev) / (1 << 30), 2), "sec_per_step": round((time.perf_counter() - t0) / len(fixed_b), 3),
                                "modules": {g: {"params_m": round(cnts[g] / 1e6, 3), "grad_l2_norm": round(float(np.mean(norms[g])), 6), "nonzero_pct": round(float(np.mean(nzs[g])) * 100.0, 2)} for g in sorted(cnts)}}
        print(f"  [GradProbe {nc}-ch] VRAM={probe[f'{nc}_chunk']['peak_vram_gb']}GB | feature_adaptor_m={probe[f'{nc}_chunk']['modules']['feature_adaptor_m']}", flush=True)
        w0_m = {k: v.detach().cpu().clone() for k, v in m.feature_adaptor_m.state_dict().items()}
        w0_i = {k: v.detach().cpu().clone() for k, v in m.feature_adaptor_i.state_dict().items()}
        opt = torch.optim.AdamW(m.parameters(), lr=5e-5, weight_decay=0.0, betas=(0.9, 0.98))
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_ok and amp_dt == torch.float16))
        dl = DataLoader(ds, batch_size=bs_micro, shuffle=True, num_workers=0, drop_last=True, generator=torch.Generator().manual_seed(42)); torch.cuda.reset_peak_memory_stats(dev); t1, step, micro = time.perf_counter(), 0, 0
        opt.zero_grad(set_to_none=True)
        for seq in dl:
            if step >= steps: break
            micro += 1; seq = seq.to(dev, non_blocking=True); b = seq.shape[0]
            opt.param_groups[0]["lr"] = 5e-5 * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * step / max(1, steps))))
            qpi = random.randint(4, 38) if random.random() < 0.75 else random.randint(0, 56)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_ok):
                m.set_keyframe_rgb(seq[:, 0]); ba = ma = mwa = seq.new_tensor(0.0); pairs = []
                for c in range(nc):
                    ch = [seq[:, 1 + c * 8 + k] for k in range(8)]; o = m.forward_chunk_train(ch, qp=qpi, reset_feature_memory=False)
                    ba, ma, mwa = ba + o["bpp_chunk"].float() / nc, ma + o["mse_8"].float() / nc, mwa + o["mse_worst_frame"].float() / nc; pairs += [(o["x_hat_rgb"][3], ch[3]), (o["x_hat_rgb"][7], ch[7])]
            with torch.amp.autocast("cuda", enabled=False):
                lpt = dnt = cft = w32t = torch.zeros(b, device=dev)
                for rr, tr in pairs:
                    r0, t0t = rr.float(), tr.float(); r1, t1t = r0 * 2 - 1, t0t * 2 - 1; di, si = dino.forward_with_surprise(r0, t0t)
                    rc, tc = _peak_patch_crops(r1, t1t, F.interpolate(si.clamp(0.25, 2.5), size=t0t.shape[-2:], mode="bilinear", align_corners=False), 128)
                    lpt = lpt + (0.35 * lp_v(r1, t1t).flatten(1).mean(1) + 0.175 * lp_a(r1, t1t).flatten(1).mean(1) + 0.30 * lp_v(rc, tc).flatten(1).mean(1)) / len(pairs)
                    dnt, cft, w32t = dnt + di / len(pairs), cft + _color_and_contrast_lock(r0, t0t) / len(pairs), w32t + _worst32(r0, t0t) / len(pairs)
                loss = (1.55 * ba + float(lams[qpi].item()) * (0.25 * ma + 0.15 * mwa) + (0.16 + 0.30 * qpi / 63.0) * (lpt + 0.55 * dnt + 0.45 * cft + 0.35 * w32t)).mean() / float(ga)
            if torch.isfinite(loss): scaler.scale(loss).backward()
            if micro % ga == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
        dw_m = math.sqrt(sum(float((m.feature_adaptor_m.state_dict()[k].detach().cpu().float() - w0_m[k].float()).pow(2).sum().item()) for k in w0_m))
        dw_i = math.sqrt(sum(float((m.feature_adaptor_i.state_dict()[k].detach().cpu().float() - w0_i[k].float()).pow(2).sum().item()) for k in w0_i))
        tr_s, pk_gb = time.perf_counter() - t1, torch.cuda.max_memory_allocated(dev) / (1 << 30); m.eval(); curve = []
        for qp in (24, 36, 48, 60):
            rows, c0s, crs = [], [], []
            for _, yp in uvg_paths:
                fr = read_yuv420_rgb(yp, 1920, 1080, n_frames)
                dec, tb, cs = eval_dcvc_seq(m, kf_c, fr, qp, dev); rows.append(score_vid(fr, dec, tb, topiq, cvvdp)); c0s.append(cs["ch0_bpp"]); crs.append(cs["ch_rest_mean_bpp"]); del fr, dec
            curve.append({"qp": qp, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}, "ch0_bpp": round(float(np.mean(c0s)), 5), "ch_rest_mean_bpp": round(float(np.mean(crs)), 5)})
        st_q = {x["qp"]: x for x in stock_uvg}
        bdr = {mk: bd_rate_pchip([x["bpp"] for x in stock_uvg], [x[mk] for x in stock_uvg], [x["bpp"] for x in curve], [x[mk] for x in curve], lower_is_better=lib) for mk, lib in (("psnr_db", False), ("ssim", False), ("lpips", True), ("topiq_fr_pipal", False), ("cvvdp_video_jod_30fps", False), ("cvvdp_paused_jod_mean", False))}
        abl[f"{nc}_chunk"] = {"steps": steps, "train_sec": round(tr_s, 1), "peak_vram_gb": round(pk_gb, 2), "feature_adaptor_m_dw_l2": round(dw_m, 6), "feature_adaptor_i_dw_l2": round(dw_i, 6),
                              "ch0_rate_delta_vs_stock_pct": round(float(np.mean([(x["ch0_bpp"] / max(st_q[x["qp"]]["ch0_bpp"], 1e-6) - 1) * 100 for x in curve])), 2),
                              "ch_rest_rate_delta_vs_stock_pct": round(float(np.mean([(x["ch_rest_mean_bpp"] / max(st_q[x["qp"]]["ch_rest_mean_bpp"], 1e-6) - 1) * 100 for x in curve])), 2), "uvg_curve": curve, "bd_rate_vs_stock_pct": bdr}
        print(f"  [Abl {nc}-ch] {tr_s:.0f}s Ch0={abl[f'{nc}_chunk']['ch0_rate_delta_vs_stock_pct']:+.1f}% Ch1..11={abl[f'{nc}_chunk']['ch_rest_rate_delta_vs_stock_pct']:+.1f}% BD={bdr}", flush=True)
        del m, opt; gc.collect(); torch.cuda.empty_cache()
    return probe, abl


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--n-frames", type=int, default=96); ap.add_argument("--mcl-seqs", type=int, default=6); ap.add_argument("--ablation-steps", type=int, default=120); ap.add_argument("--ablation-only", action="store_true"); a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    ensure_pulse_importable(); from codec.checkpoint import load_model; from huggingface_hub import hf_hub_download
    kf_c, base_p, v53_p = OmniImageV5PulseROI(load_model(ensure_omni_v54_bundle_dir(), device=dev, entropy=True)).to(dev).eval(), ensure_pretrained_dcvc_uf("htl"), REPO_ROOT / "models" / "omni_video_dcvc_uf.pt"
    if not v53_p.exists(): v53_p.parent.mkdir(parents=True, exist_ok=True); hf_hub_download("evan1liu/omnicodec-weights", "omni_video_dcvc_uf.pt", repo_type="model", local_dir=str(v53_p.parent))
    ref_m, ref_p = None, REPO_ROOT / "models" / "omni_video_v5_refiner.pt"
    if not ref_p.exists():
        try: hf_hub_download("evan1liu/omnicodec-weights", "omni_video_v5_refiner.pt", repo_type="model", local_dir=str(ref_p.parent))
        except Exception: pass
    if ref_p.exists():
        from omnicodec.neural.video_v5_refiner import TemporalStaticLockRefinerV5
        ck = torch.load(ref_p, map_location="cpu", weights_only=False)
        if ck.get("cfg", {}).get("non_recursive"): ref_m = TemporalStaticLockRefinerV5(**ck["cfg"]).to(dev).eval(); ref_m.load_state_dict(ck["state_dict"])
    topiq, cvvdp = TOPIQPIPALJudge(device=dev), ColorVideoVDPJudge(device=dev)
    uvg_p = ensure_uvg(a.n_frames)
    if a.ablation_only and OUT_PATH.exists():
        res = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    else:
        mcl_p = ensure_mcl_jcv(a.mcl_seqs, a.n_frames)
        stock_m, v53_m = OmniVideoDCVCUF("htl").to(dev).eval(), OmniVideoDCVCUF.load_checkpoint(v53_p, device=dev); stock_m.load_pretrained_microsoft(base_p)
        res = {"benchmark": "bet_b_video_uvg_mcl_ablation", "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "n_frames": a.n_frames, "datasets": {}}
        for dn, yp in [("uvg_7x1080p", uvg_p), ("mcl_jcv_1080p", mcl_p)]:
            if not yp: continue
            curves: dict[str, list[dict[str, Any]]] = {}
            for cn, m, rm in [("stock_dcvc_uf_htl", stock_m, None), ("omni_video_v53", v53_m, None)] + ([("omni_video_v53_refiner", v53_m, ref_m)] if ref_m is not None else []):
                curves[cn] = []
                for qp in (24, 36, 48, 60):
                    rows, c0s, crs = [], [], []
                    for _, p in yp:
                        fr = read_yuv420_rgb(p, 1920, 1080, a.n_frames); dec, tb, cs = eval_dcvc_seq(m, kf_c, fr, qp, dev, rm); rows.append(score_vid(fr, dec, tb, topiq, cvvdp)); c0s.append(cs["ch0_bpp"]); crs.append(cs["ch_rest_mean_bpp"]); del fr, dec
                    pt = {"qp": qp, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}, "ch0_bpp": round(float(np.mean(c0s)), 5), "ch_rest_mean_bpp": round(float(np.mean(crs)), 5)}
                    curves[cn].append(pt); print(f"  [{dn} {cn:22s} qp={qp}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f} TOPIQ={pt['topiq_fr_pipal']:.4f} JOD30={pt['cvvdp_video_jod_30fps']:.3f} Paused={pt['cvvdp_paused_jod_mean']:.3f}", flush=True)
            for cn, crfs in [("svt_av1", (60, 52, 44, 36)), ("x265", (38, 33, 28, 23))]:
                curves[cn] = []
                for crf in crfs:
                    rows = []
                    for _, y in yp:
                        fr = read_yuv420_rgb(y, 1920, 1080, a.n_frames); dec, tb = eval_ffmpeg_seq(y, "svtav1" if cn == "svt_av1" else "x265", crf, a.n_frames); rows.append(score_vid(fr, dec, tb, topiq, cvvdp)); del fr, dec
                    pt = {"crf": crf, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}}
                    curves[cn].append(pt); print(f"  [{dn} {cn:22s} crf={crf}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f} TOPIQ={pt['topiq_fr_pipal']:.4f} JOD30={pt['cvvdp_video_jod_30fps']:.3f} Paused={pt['cvvdp_paused_jod_mean']:.3f}", flush=True)
            bdr = {f"{tn}_vs_{rn}": {mk: bd_rate_pchip([x["bpp"] for x in curves[rn]], [x[mk] for x in curves[rn]], [x["bpp"] for x in curves[tn]], [x[mk] for x in curves[tn]], lower_is_better=lib) for mk, lib in (("psnr_db", False), ("ssim", False), ("lpips", True), ("topiq_fr_pipal", False), ("cvvdp_video_jod_30fps", False), ("cvvdp_paused_jod_mean", False))}
                   for tn in [k for k in ("omni_video_v53", "omni_video_v53_refiner") if k in curves] for rn in ("stock_dcvc_uf_htl", "svt_av1", "x265")}
            res["datasets"][dn] = {"sequences": [n for n, _ in yp], "curves": curves, "bd_rate_pct": bdr}
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True); OUT_PATH.write_text(json.dumps(res, separators=(",", ":")))
        del stock_m, v53_m; gc.collect(); torch.cuda.empty_cache()
    if not BudgetGuard(max_hours=2.5, name="bet_b").should_stop()[0]:
        res["gradient_norm_probe"], res["unrolling_ablation"] = run_unrolling_ablation(base_p, uvg_p, a.n_frames, kf_c, topiq, cvvdp, res["datasets"]["uvg_7x1080p"]["curves"]["stock_dcvc_uf_htl"], dev, a.ablation_steps)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True); OUT_PATH.write_text(json.dumps(res, separators=(",", ":"))); print(f">>> SAVED {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
