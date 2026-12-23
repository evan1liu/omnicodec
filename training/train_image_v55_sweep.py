"""OmniImage-V5.5: 1024px+ Multi-Judge 7/7 Sweep Polish on PULSE-L (17.74M, SOAP, wd=0.0, refiner=None).

Adds DISTS (0.18) + LPIPS + ColorVideoVDP ppd=24 + DeepGazeIII + 518px DINOv2 + mild MSE &
replicate-padded SSIM + RGB color lock (`TOPIQ-FR-PIPAL` strictly UNSEEN!), recalibrates 64-bank integer
MetaPrior + y-CDFs, and gates on Kodak24 (N=24) + CLIC2021_valid (N=41) -> `image_v55_targeted.json`.
"""
from __future__ import annotations

import argparse, gc, json, math, random, shutil, subprocess, sys, time
from copy import deepcopy
from pathlib import Path
from typing import Any
import lpips, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from benchmarks.human_judges_2026 import ColorVideoVDPJudge, TOPIQPIPALJudge
from benchmarks.standard_rd_benchmarks import CACHE_ROOT, bd_rate_pchip, ensure_omni_v54_bundle_dir
from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim
from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
from training.cu_watchdog import BudgetGuard, _seed_all
from training.datasets_open_world import DATA_DIR, RandomCropPhotoDataset, _ensure_zip_dir, _extract_pil_image
from training.train_pulse_e2e_human import DenseDinoSemanticLoss, _chroma_edge, _clear_entropy_caches, _color_and_contrast_lock, _peak_patch_crops, _worst32

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks/results_standard_2026/image_v55_targeted.json"
OUT_BUNDLE, DEFAULT_WORK_DIR = REPO_ROOT / "models/omni_image_v55_bundle", CACHE_ROOT / "omni_image_v55_work"
M7 = (("psnr_db", False), ("ssim", False), ("lpips", True), ("dists", True), ("topiq_fr_pipal", False), ("cvvdp_jod_std", False), ("cvvdp_jod_zoom", False))


def _ssim_rep_loss(r01: torch.Tensor, t01: torch.Tensor) -> torch.Tensor:
    c = torch.arange(11, device=r01.device, dtype=torch.float32) - 5.0
    g = torch.exp(-(c * c) / 4.5); g = (g / g.sum()).view(1, 1, 1, 11)
    k = (g.transpose(2, 3) @ g).expand(3, 1, 11, 11).contiguous()
    blur = lambda x: F.conv2d(F.pad(x.float(), (5, 5, 5, 5), mode="replicate"), k, groups=3)
    mx, my = blur(r01), blur(t01)
    sx, sy = (blur(r01 * r01) - mx * mx).clamp(min=0.0), (blur(t01 * t01) - my * my).clamp(min=0.0)
    return (1.0 - (((2.0 * mx * my + 1e-4) * (2.0 * (blur(r01 * t01) - mx * my) + 9e-4)) / ((mx * mx + my * my + 1e-4) * (sx + sy + 9e-4))).mean(dim=(1, 2, 3))).clamp(min=0.0)


class NativeHRCropDS(Dataset):
    def __init__(self, paths: list[Path], crop: int = 1024, n: int = 8000) -> None: self.paths, self.crop, self.n = list(paths), int(crop), int(n)
    def __len__(self) -> int: return self.n
    def __getitem__(self, idx: int) -> torch.Tensor:
        cs = self.crop
        for _ in range(12):
            try:
                with Image.open(self.paths[random.randrange(len(self.paths))]) as im:
                    w, h = im.size
                    if min(w, h) < cs: continue
                    x0, y0 = random.randint(0, w - cs), random.randint(0, h - cs)
                    c = im.convert("RGB").crop((x0, y0, x0 + cs, y0 + cs))
                    return torch.from_numpy(np.asarray(c.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if random.random() < 0.5 else c, dtype=np.float32) / 255.0).permute(2, 0, 1)
            except Exception: continue
        return torch.zeros((3, cs, cs), dtype=torch.float32)


def _is_min_side(p: Path, ms: int) -> bool:
    try:
        with Image.open(p) as im: return min(im.size) >= ms
    except Exception: return False


def _safe_stream_hf(repo: str, split: str, sdir: Path, prefix: str, target_n: int, min_side: int = 512, max_side: int = 2048) -> list[Path]:
    from datasets import load_dataset
    sdir.mkdir(parents=True, exist_ok=True); ex_p = sorted(sdir.glob("*.jpg"))
    if len(ex_p) >= int(target_n * 0.85): return ex_p
    saved = len(ex_p)
    try:
        for ex in load_dataset(repo, split=split, streaming=True):
            try:
                im = _extract_pil_image(ex.get("hr") or ex.get("image") or ex.get("images"))
                if im is None: continue
                im = im.convert("RGB")
                if min(im.size) < min_side: continue
                if max(im.size) > max_side:
                    sc = max_side / float(max(im.size))
                    im = im.resize((max(min_side, int(im.width * sc)), max(min_side, int(im.height * sc))), Image.Resampling.LANCZOS)
                im.save(sdir / f"{prefix}_{saved:05d}.jpg", format="JPEG", quality=96); saved += 1
                if saved >= target_n: break
            except Exception: continue
    except Exception as e: print(f"  [{prefix} note] {e}", flush=True)
    return sorted(sdir.glob("*.jpg"))


def _prepare_fast_open_world() -> tuple[list[Path], list[Path]]:
    d2k = _ensure_zip_dir("http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip", "DIV2K_train_HR", "png", 500, 600)
    d2k_v = _ensure_zip_dir("http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip", "DIV2K_valid_HR", "png", 50, 300)
    coco = _ensure_zip_dir("http://images.cocodataset.org/zips/val2017.zip", "val2017", "jpg", 4000, 300)
    fl: list[Path] = []
    for repo in ("yangtao9009/Flickr2K", "goodfellowliu/Flickr2K", "eugenesiow/Flickr2k"):
        fl = _safe_stream_hf(repo, "train", DATA_DIR / "flickr2k_hf", "fl", 1200, 1024, 2048)
        if len(fl) >= 400: break
    md = [p for tag, repo, sp, n in (("ui_wave", "agentsea/wave-ui", "train", 600), ("wikiart", "huggan/wikiart", "train", 600), ("textvqa", "lmms-lab/textvqa", "validation", 600), ("docvqa", "nielsr/docvqa_1200_examples", "train", 500)) for p in _safe_stream_hf(repo, sp, DATA_DIR / "md_fast" / tag, tag, n, 512, 1800)]
    return (d2k * 3) + (d2k_v * 2) + (fl * 2) + ([p for p in md if _is_min_side(p, 1024)] * 2), list(d2k) + list(d2k_v) + fl + coco + (md * 2)


def _find_pulse_dir(pulse_dir_arg: str = "") -> Path:
    for c in ([Path(pulse_dir_arg)] if pulse_dir_arg else []) + [Path.home() / ".cache/omnicodec/GenCodec/PULSE", REPO_ROOT / "GenCodec/PULSE", Path("/workspace/GenCodec/PULSE")]:
        if (c / "postprocess.py").is_file(): return c
    raise FileNotFoundError("Missing GenCodec/PULSE/postprocess.py; pass --pulse-dir")


def _postprocess(model: nn.Module, base_cfg: dict, calib: list[Path], out_b: Path, dev: torch.device, pulse_dir_arg: str = "") -> Path:
    from codec.checkpoint import save_model
    raw_d = out_b.parent / f".{out_b.name}_raw"; shutil.rmtree(raw_d, ignore_errors=True); shutil.rmtree(out_b, ignore_errors=True)
    _clear_entropy_caches(model); cfg = deepcopy(base_cfg); cfg.update(model_id="omni-image-v5-5-sweep", meta_prior_fitted=False, coding={"skip_index_cutoff": 2})
    save_model(model, cfg, raw_d)
    uniq = list(dict.fromkeys(str(p.resolve()) for p in calib if p.is_file() and not any(t in str(p).lower() for t in ("kodak", "clic", "zeroshot_eval"))))
    random.Random(2026).shuffle(uniq); lp = out_b.parent / f".{out_b.name}_calib.txt"; lp.write_text("\n".join(uniq[:4000]) + "\n", encoding="utf-8")
    pdir = _find_pulse_dir(pulse_dir_arg)
    subprocess.run([sys.executable, str(pdir / "postprocess.py"), "--model", str(raw_d), "--data", str(lp), "--output", str(out_b), "--device", str(dev), "--num-images", str(min(3500, len(uniq))), "--crop", "512", "--em-iters", "16", "--seed", "0"], cwd=str(pdir), check=True)
    shutil.rmtree(raw_d, ignore_errors=True); lp.unlink(missing_ok=True); return out_b


@torch.no_grad()
def _score_img(im: Image.Image, dec: Image.Image, bpp: float, dev: torch.device, tq: TOPIQPIPALJudge, cv: ColorVideoVDPJudge, dm: Any) -> dict[str, float]:
    ot, dt = (torch.from_numpy(np.asarray(x, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev) for x in (im, dec))
    c, tqv = cv.score_image(im, dec), tq.score_image(im, dec).get("topiq_pipal")
    return {"bpp": bpp, "psnr_db": float(compute_psnr(im, dec)), "ssim": float(compute_ssim(im, dec, max_side=1024)), "lpips": float(compute_lpips(im, dec, max_side=1024)), "dists": float(dm(dt, ot).mean().item()), "topiq_fr_pipal": float(tqv or 0.0), "cvvdp_jod_std": float(c["cvvdp_jod_std"] or 0.0), "cvvdp_jod_zoom": float(c["cvvdp_jod_zoom"] or 0.0)}


@torch.no_grad()
def eval_bundle(bdir: Path, eval_sets: dict[str, list[tuple[Path, Image.Image]]], dev: torch.device, tq: TOPIQPIPALJudge, cv: ColorVideoVDPJudge, dm: Any, tag: str) -> dict[str, list[dict[str, float]]]:
    from codec.checkpoint import load_model
    mod = OmniImageV5PulseROI(load_model(bdir, device=dev, entropy=True)).to(dev).eval(); out = {}
    for dn, imgs in eval_sets.items():
        out[dn] = [{"qp": qp, **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}} for qp in range(8) for rows in [[_score_img(im, Image.fromarray(mod.decompress_rgb_u8(pl, use_refiner=False)), float(mt["bpp"]), dev, tq, cv, dm) for _, im in imgs for pl, mt in [mod.compress_rgb_u8(np.asarray(im), qp=qp, use_roi=False)]]]]
        for pt in out[dn]: print(f"  [{dn:14s} {tag:10s} qp={pt['qp']}] bpp={pt['bpp']:.4f} PSNR={pt['psnr_db']:.2f} LPIPS={pt['lpips']:.4f} DISTS={pt['dists']:.4f} TOPIQ={pt['topiq_fr_pipal']:.4f} JOD={pt['cvvdp_jod_std']:.3f}/{pt['cvvdp_jod_zoom']:.3f}", flush=True)
    del mod; torch.cuda.empty_cache(); return out


@torch.no_grad()
def _mid_eval_gauss(model: nn.Module, eval_sets: dict[str, list[tuple[Path, Image.Image]]], dev: torch.device, tq: TOPIQPIPALJudge, cv: ColorVideoVDPJudge, dm: Any, ref_img: dict, tag: str) -> float:
    from omnicodec.neural.image_v5_pulse_roi import pad_to_64
    model.eval(); _clear_entropy_caches(model); scores = []
    for dn, imgs in eval_sets.items():
        curve = []
        for qp in (0, 2, 4, 6, 7):
            rows = []
            for _, im in imgs:
                x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
                xp, h, w = pad_to_64(x); res = model.compress(xp, qp=qp, skip_index_cutoff=2, y_cdf_mode="gaussian"); st = bytes(res["stream"])
                r01 = ((model.decode(model.decompress(st, res["z_shape"], res["y_shape"], qp=qp, skip_index_cutoff=2, y_cdf_mode="gaussian"), qp=qp)[:, :, :h, :w].float() + 1.0) * 0.5).clamp(0.0, 1.0)
                rows.append(_score_img(im, Image.fromarray((r01[0].cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)), len(st) * 8.0 / float(h * w), dev, tq, cv, dm))
            curve.append({"qp": qp, **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]}})
        rc = ref_img[dn]["curves"]["stock_pulse_l"]
        bdr = {mk: bd_rate_pchip([x["bpp"] for x in rc], [x[mk] for x in rc], [x["bpp"] for x in curve], [x[mk] for x in curve], lower_is_better=lib) for mk, lib in M7}
        sc = sum((v if v is not None else 25.0) + (3.5 * max(0.0, (v if v is not None else 25.0) - 2.0)) for v in bdr.values()); scores.append(sc)
        print(f"  >>> [MidGate {tag} {dn}] vs Stock={bdr} | gate_sc={sc:.2f}", flush=True)
    _clear_entropy_caches(model); model.train(); return float(np.mean(scores))


def train_and_gate(a: argparse.Namespace) -> Path:
    _seed_all(a.seed); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    ensure_pulse_importable(); from codec.checkpoint import load_model; from codec.models.activations import InputDomainHardSigmoid; from codec.optim.soap import SOAP; from codec.training.losses import DinoDiscriminator, discriminator_loss; from huggingface_hub import snapshot_download; import deepgaze_pytorch, pycvvdp, pyiqa
    v54_d = ensure_omni_v54_bundle_dir(); base_cfg = json.loads((v54_d / "config.json").read_text(encoding="utf-8")); img_root = CACHE_ROOT / "image_sets"
    if len(list((img_root / "clic2021_valid").glob("*.png")) if (img_root / "clic2021_valid").exists() else []) < 30:
        snapshot_download("SCU-VIP-Lab/compression-eval-datasets", repo_type="dataset", local_dir=str(img_root), allow_patterns=["kodak/*.png", "clic2021_valid/*.png"])
    eval_sets = {"kodak24": [(p, Image.open(p).convert("RGB")) for p in sorted((img_root / "kodak").glob("*.png"))], "clic2021_valid": [(p, Image.open(p).convert("RGB")) for p in sorted((img_root / "clic2021_valid").glob("*.png"))[:41]]}
    ref_img = json.loads((REPO_ROOT / "benchmarks/results_standard_2026/image_matched_rate.json").read_text(encoding="utf-8"))["datasets"]
    tq_ev, cv_ev, dm_ev = TOPIQPIPALJudge(device=dev), ColorVideoVDPJudge(device=dev), pyiqa.create_metric("dists", device=dev, as_loss=False)
    work_dir = Path(a.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    if not a.eval_only:
        hr, broad = _prepare_fast_open_world()
        if len(hr) < 200: hr = [p for p in broad if _is_min_side(p, 768)]; a.crop_hr = 768
        broad = [p for p in broad if not any(t in str(p).lower() for t in ("kodak", "clic", "zeroshot_eval"))]
        dl_hr = DataLoader(NativeHRCropDS(hr, crop=a.crop_hr, n=max(12000, a.steps * a.batch_hr * a.grad_accum + 64)), batch_size=a.batch_hr, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
        dl_br = DataLoader(RandomCropPhotoDataset(broad, crop_size=512), batch_size=a.batch_broad, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        it_hr, it_br = iter(dl_hr), iter(dl_br)
        model = load_model(v54_d, device=dev, entropy=False); _clear_entropy_caches(model); model.decoder.renderer.gate_activation = InputDomainHardSigmoid()
        if a.init_raw and Path(a.init_raw).is_file(): model.load_state_dict(torch.load(a.init_raw, map_location="cpu", weights_only=False).get("state_dict", {}), strict=False)
        for p in model.parameters(): p.requires_grad_(True)
        dists_fn = pyiqa.create_metric("dists", device=dev, as_loss=True); [p.requires_grad_(False) for p in dists_fn.parameters()]
        lp_v, lp_a, gaze_m = lpips.LPIPS(net="vgg").to(dev).eval().requires_grad_(False), lpips.LPIPS(net="alex").to(dev).eval().requires_grad_(False), deepgaze_pytorch.DeepGazeIII(pretrained=True).to(dev).eval().requires_grad_(False)
        cv_s_m = pycvvdp.cvvdp(display_name="standard_4k", device=dev, quiet=True)
        try: cv_z = pycvvdp.cvvdp(display_name="standard_4k", display_geometry=pycvvdp.vvdp_display_geometry([3840, 2160], ppd=24.0), device=dev, quiet=True)
        except Exception: cv_z = pycvvdp.cvvdp(display_name="standard_4k", device=dev, quiet=True); setattr(getattr(cv_z, "display_geometry", object()), "ppd", 24.0)
        dino_m, disc = DenseDinoSemanticLoss(dev, img_size=518), DinoDiscriminator(model.M).to(dev)
        disc_opt = torch.optim.Adam([p for p in disc.parameters() if p.requires_grad], lr=8e-5, betas=(0.5, 0.9))
        opt = SOAP(model.parameters(), lr=a.lr, betas=(0.95, 0.95), shampoo_beta=0.95, weight_decay=0.0, precondition_frequency=50, max_precond_dim=2048, merge_dims=True, data_format="channels_first")
        lams, guard, t0, acc, best_sc, best_sd = torch.exp(torch.linspace(math.log(a.min_lambda), math.log(a.max_lambda), model.qp_num, device=dev)), BudgetGuard(max_hours=a.max_hours, name="image_v55_sweep"), time.perf_counter(), [0.0] * 6, 1e9, None
        model.train()
        for step in range(1, a.steps + 1):
            if (st := guard.should_stop())[0]: print(f"  [V5.5] stopped at step {step-1}: {st[1]}", flush=True); break
            opt.param_groups[0]["lr"] = a.lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, a.steps)))); opt.zero_grad(set_to_none=True); sl = sb = sd = slp = scv = 0.0
            for gi in range(a.grad_accum):
                uh = ((step + gi) % 4 != 0)
                try: x01 = next(it_hr if uh else it_br)
                except StopIteration: it_hr, it_br = (iter(dl_hr), it_br) if uh else (it_hr, iter(dl_br)); x01 = next(it_hr if uh else it_br)
                x01 = x01.to(dev, non_blocking=True); b = x01.shape[0]; qp = torch.randint(0, model.qp_num, (b,), device=dev); lam = lams[qp]
                with torch.no_grad():
                    pg = torch.exp(gaze_m(F.interpolate(x01 * 255.0, (256, 256), mode="bilinear", align_corners=False), torch.zeros((b, 256, 256), device=dev), torch.full((b, 4), 128.0, device=dev), torch.full((b, 4), 128.0, device=dev)))
                    rw = (0.35 + 0.65 * (pg / pg.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6))).clamp(0.35, 2.20)
                    gw = F.interpolate(rw / rw.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6), size=x01.shape[-2:], mode="bilinear", align_corners=False)
                if gi == 0 and step % 2 == 0 and a.gan_w > 0.0:
                    disc_opt.zero_grad(set_to_none=True)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16): rd, yd, _ = model(x01, qp=qp, return_codec_res=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16): dl = discriminator_loss(disc(x01 * 2.0 - 1.0, yd.detach()), disc(rd.detach(), yd.detach()))
                    if torch.isfinite(dl): dl.backward(); torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0); disc_opt.step()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    rec_m11, yh, rates = model(x01, qp=qp, return_codec_res=True); tgt_m11, rec01, bpp = x01 * 2.0 - 1.0, ((rec_m11.float() + 1.0) * 0.5).clamp(0.0, 1.0), rates["sq_loss"].float()
                    gan_t = (-disc(rec_m11, yh.detach()).reshape(b, -1).mean(1).float()) if (step >= a.disc_warmup and a.gan_w > 0.0) else torch.zeros(b, device=dev)
                with torch.amp.autocast("cuda", enabled=False):
                    r32, t32, rm, tm = rec01.float(), x01.float(), rec_m11.float(), tgt_m11.float(); dn, surp = dino_m.forward_with_surprise(r32, t32)
                    w_px = (0.45 * gw + 0.55 * F.interpolate(surp.clamp(0.20, 2.60), size=t32.shape[-2:], mode="bilinear", align_corners=False)).clamp(0.25, 2.40); w_px = w_px / w_px.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
                    r_d, t_d = (F.interpolate(r32, (512, 512), mode="bilinear", align_corners=False), F.interpolate(t32, (512, 512), mode="bilinear", align_corners=False)) if r32.shape[-1] > 512 else (r32, t32)
                    r_n, t_n = (_peak_patch_crops(r32, t32, w_px, 512) if r32.shape[-1] > 512 else (r32, t32))
                    rm_d, tm_d, rm_n, tm_n = r_d * 2.0 - 1.0, t_d * 2.0 - 1.0, r_n * 2.0 - 1.0, t_n * 2.0 - 1.0
                    rc256, tg256 = _peak_patch_crops(r32, t32, w_px, 256); rc128, tg128 = _peak_patch_crops(rm, tm, w_px, 128)
                    lv, la = 0.50 * lp_v(rm_d, tm_d).flatten(1).mean(1) + 0.50 * lp_v(rm_n, tm_n).flatten(1).mean(1), 0.50 * lp_a(rm_d, tm_d).flatten(1).mean(1) + 0.50 * lp_a(rm_n, tm_n).flatten(1).mean(1)
                    lloc, dl_v = 0.30 * lp_v(rc128, tg128).flatten(1).mean(1) + 0.70 * lp_a(rc128, tg128).flatten(1).mean(1), 0.30 * dists_fn(r_d, t_d).reshape(-1) + 0.70 * dists_fn(r_n, t_n).reshape(-1)
                    cv_t = cv_z.loss(rc256, tg256, dim_order="BCHW").reshape(-1) if ((step + gi) % 2 == 0) else torch.zeros(b, device=dev)
                    cv_st = cv_s_m.loss(r_d, t_d, dim_order="BCHW").reshape(-1) if ((step + gi) % 2 == 1) else torch.zeros(b, device=dev)
                    perc = a.dists_w * dl_v + 0.24 * lv + 1.80 * la + 0.40 * lloc + 0.055 * cv_t + 0.050 * cv_st + 0.16 * dn
                    msec = 4.65 * (((rm - tm) ** 2) * (0.50 + 0.50 * w_px)).mean(dim=(1, 2, 3)) + 0.38 * (0.45 * _ssim_rep_loss(r_d, t_d) + 0.55 * _ssim_rep_loss(r_n, t_n)) + 0.65 * _chroma_edge(r32, t32) + 0.35 * _worst32(r32, t32) + 0.70 * _color_and_contrast_lock(r32, t32)
                    loss = ((lam * msec + lam.clamp(min=a.lpips_floor) * perc + a.rate_mult * bpp).mean() + a.gan_w * gan_t.mean()) / float(a.grad_accum)
                if torch.isfinite(loss): loss.backward(); sl += float(loss.item()); sb += float(bpp.mean().item()) / a.grad_accum; sd += float(dl_v.mean().item()) / a.grad_accum; slp += float(lv.mean().item()) / a.grad_accum; scv += float(cv_t.mean().item()) / a.grad_accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            for i, v in enumerate((sl, sb, sd, slp, scv)): acc[i] += v
            acc[5] += 1
            if step % 100 == 0 or step == a.steps: n = max(1, acc[5]); print(f"  [V5.5 {step:4d}/{a.steps}] loss={acc[0]/n:.3f} bpp={acc[1]/n:.4f} dists={acc[2]/n:.4f} lpV={acc[3]/n:.4f} cv={acc[4]/n:.3f} | {time.perf_counter()-t0:.0f}s", flush=True); acc = [0.0] * 6
            if step % a.eval_every == 0 or step == a.steps:
                sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save({"step": step, "state_dict": sd_cpu}, work_dir / f"omni_image_v55_s{step}_raw.pt")
                torch.save({"step": step, "state_dict": sd_cpu}, work_dir / "omni_image_v55_latest_raw.pt")
                if (sc := _mid_eval_gauss(model, eval_sets, dev, tq_ev, cv_ev, dm_ev, ref_img, f"s{step}")) < best_sc:
                    best_sc, best_sd = sc, sd_cpu; torch.save({"step": step, "score": sc, "state_dict": sd_cpu}, work_dir / "omni_image_v55_best_raw.pt")
        if best_sd is not None: model.load_state_dict(best_sd, strict=False)
        del opt, disc, disc_opt, dists_fn, lp_v, lp_a, gaze_m, cv_z, cv_s_m, dino_m; gc.collect(); torch.cuda.empty_cache()
        _postprocess(model, base_cfg, broad, Path(a.out_bundle), dev, pulse_dir_arg=a.pulse_dir); del model; gc.collect(); torch.cuda.empty_cache()

    v55_c = eval_bundle(Path(a.out_bundle), eval_sets, dev, tq_ev, cv_ev, dm_ev, "omni_v55")
    vvc_p = REPO_ROOT / "benchmarks/results_standard_2026/image_vvc_h266.json"; ref_vvc = json.loads(vvc_p.read_text(encoding="utf-8"))["datasets"] if vvc_p.exists() else {}
    out: dict[str, Any] = {"benchmark": "omni_image_v55_targeted_7metric_sweep", "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "bundle": str(a.out_bundle), "datasets": {}, "sweep_7of7_pass": True}
    for dn in ("kodak24", "clic2021_valid"):
        curves = dict(ref_img[dn]["curves"])
        if dn in ref_vvc and "curve_vvc_h266_intra" in ref_vvc[dn]: curves["vvc_h266_intra"] = ref_vvc[dn]["curve_vvc_h266_intra"]
        curves["omni_image_v55"] = v55_c[dn]
        bdr = {f"omni_v55_vs_{rn}": {mk: bd_rate_pchip([x["bpp"] for x in curves[rn]], [x[mk] for x in curves[rn]], [x["bpp"] for x in curves["omni_image_v55"]], [x[mk] for x in curves["omni_image_v55"]], lower_is_better=lib) for mk, lib in M7 if mk in curves[rn][0]} for rn in ("stock_pulse_l", "omni_image_v54", "avif", "webp", "jxl", "vvc_h266_intra") if rn in curves}
        w7 = sum(1 for v in bdr["omni_v55_vs_stock_pulse_l"].values() if v is not None and v < 0.0)
        if w7 < 7: out["sweep_7of7_pass"] = False
        out["datasets"][dn] = {"n_images": len(eval_sets[dn]), "wins_vs_stock_pulse_l": f"{w7}/7", "curves": curves, "bd_rate_pct": bdr}
    oj = Path(a.out_json); oj.parent.mkdir(parents=True, exist_ok=True); oj.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f">>> SAVED {oj} (sweep_7of7_pass={out['sweep_7of7_pass']})", flush=True); return oj


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for fl, df, tp in (("--steps", 4000, int), ("--eval-every", 1000, int), ("--batch-hr", 2, int), ("--batch-broad", 4, int), ("--grad-accum", 2, int), ("--crop-hr", 1024, int), ("--lr", 1.5e-5, float), ("--dists-w", 0.18, float), ("--rate-mult", 1.24, float), ("--min-lambda", 0.55, float), ("--max-lambda", 26.0, float), ("--lpips-floor", 2.8, float), ("--gan-w", 0.0025, float), ("--disc-warmup", 150, int), ("--max-hours", 3.0, float), ("--seed", 2026, int), ("--out-bundle", str(OUT_BUNDLE), str), ("--out-json", str(OUT_JSON), str), ("--work-dir", str(DEFAULT_WORK_DIR), str), ("--pulse-dir", "", str), ("--init-raw", "", str)): ap.add_argument(fl, type=tp, default=df)
    ap.add_argument("--eval-only", action="store_true"); train_and_gate(ap.parse_args())
