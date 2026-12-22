"""End-to-End Unfrozen PULSE-L (18.55M: Encoder + Entropy Model + Decoder) Human + Dense-Semantic Ablation.

Zero face/OCR detectors or bounding boxes (pure Bitter Lesson):
  - Stock Microsoft Research Asia PULSE-L (untouched baseline, MIT license)
  - Arm A (`A_cv_only`)  : Unfrozen PULSE-L end-to-end with standard CV loss ONLY (Rate + MSE + LPIPS)
  - Arm B (`B_human_sem`): Unfrozen PULSE-L end-to-end with Rate + Zoomed 1:1 ColorVideoVDP
                           + Floor-clamped DeepGazeIII + Dense Local DINOv2-S/14 Worst-Patch Semantics
                           + Full-Res Opponent Chroma-Edge + Worst-5% 32x32 Patch Minimax
"""

from __future__ import annotations

import argparse, json, math, random, time
from pathlib import Path
from typing import Any
import lpips, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim
from omnicodec.neural.image_v5_pulse_roi import ensure_pulse_importable, pad_to_64
from training.cu_watchdog import BudgetGuard, _bd_rate, _seed_all, _sync_hf_checkpoint
from training.datasets_open_world import RandomCropPhotoDataset, _edge_grad, ensure_open_world_datasets

BASE_BUNDLE = Path("/workspace/hf_models/pulse_repo/pulse-l-perceptual")
OUT_DIR, REPORT_JSON = Path("/content/omnicodec/models"), Path("/workspace/ablation_pulse_e2e_human.json")
HYVEE_PATH = Path("/workspace/eval_blind_suites_v2/images/scene_03_orig.png")


class DenseDinoSemanticLoss(nn.Module):
    def __init__(self, device: torch.device, img_size: int = 336) -> None:
        super().__init__()
        import timm
        self.img_size = img_size
        self.backbone = timm.create_model("vit_small_patch14_reg4_dinov2", pretrained=True, dynamic_img_size=True).to(device).eval().requires_grad_(False)
        self.n_prefix = getattr(self.backbone, "num_prefix_tokens", 5)
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1))

    def _toks(self, x01: torch.Tensor) -> torch.Tensor:
        x = (F.interpolate(x01.float(), size=(self.img_size, self.img_size), mode="bilinear", align_corners=False) - self.mean) / self.std
        return F.normalize(self.backbone.forward_features(x)[:, self.n_prefix :, :].float(), dim=-1)

    def forward_with_surprise(self, rec01: torch.Tensor, tgt01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            tt = self._toks(tgt01)  # [B, N, D]
            gs = int(round(math.sqrt(tt.shape[1])))
            tg = tt.transpose(1, 2).reshape(tt.shape[0], -1, gs, gs)
            t_nb = F.normalize(F.avg_pool2d(F.pad(tg, (1, 1, 1, 1), mode="replicate"), 3, stride=1), dim=1)
            # Self-supervised local semantic surprise: flat wall/sky/cardboard ~0, text/logos/eyes/edges spike!
            surp = (1.0 - (tg * t_nb).sum(dim=1, keepdim=True)).clamp(min=0.0)
            surp = surp / surp.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        pd = (1.0 - (self._toks(rec01) * tt).sum(dim=-1)).clamp(min=0.0)
        err = 0.45 * pd.mean(dim=1) + 0.55 * pd.topk(k=max(8, pd.shape[1] // 8), dim=1).values.mean(dim=1)
        return err, surp

    def forward(self, rec01: torch.Tensor, tgt01: torch.Tensor) -> torch.Tensor:
        return self.forward_with_surprise(rec01, tgt01)[0]


def _chroma_edge(rec01: torch.Tensor, tgt01: torch.Tensor) -> torch.Tensor:
    opp = lambda x: torch.cat([x[:, 0:1] - x[:, 1:2], x[:, 2:3] - 0.5 * (x[:, 0:1] + x[:, 1:2])], dim=1)
    gxt, gyt = _edge_grad(opp(tgt01)); gxr, gyr = _edge_grad(opp(rec01))
    return (gxt - gxr).abs().mean(dim=(1, 2, 3)) + (gyt - gyr).abs().mean(dim=(1, 2, 3))


def _worst32(rec01: torch.Tensor, tgt01: torch.Tensor) -> torch.Tensor:
    e32 = F.avg_pool2d((rec01 - tgt01).abs().mean(dim=1, keepdim=True), 32, stride=16).flatten(1)
    e16 = F.avg_pool2d((rec01 - tgt01).abs().mean(dim=1, keepdim=True), 16, stride=8).flatten(1)
    return 0.5 * e32.topk(k=max(1, math.ceil(e32.shape[1] * 0.05)), dim=1).values.mean(dim=1) + 0.5 * e16.topk(k=max(1, math.ceil(e16.shape[1] * 0.03)), dim=1).values.mean(dim=1)


def _color_and_contrast_lock(rec01: torch.Tensor, tgt01: torch.Tensor) -> torch.Tensor:
    """Fix Class 2 (color_corr_rg/gb +55-127%, chroma desat) & Class 3 (highlight/shadow crush + Laplacian softening)."""
    # 1. Cross-channel RGB covariance & opponent saturation preservation
    rt, gt, bt = tgt01[:, 0:1], tgt01[:, 1:2], tgt01[:, 2:3]
    rr, gr, br = rec01[:, 0:1], rec01[:, 1:2], rec01[:, 2:3]
    c_rg = ((rr - gr) - (rt - gt)).abs().mean(dim=(1, 2, 3)) + ((gr - br) - (gt - bt)).abs().mean(dim=(1, 2, 3))
    sat_t = (tgt01.amax(dim=1, keepdim=True) - tgt01.amin(dim=1, keepdim=True))
    sat_r = (rec01.amax(dim=1, keepdim=True) - rec01.amin(dim=1, keepdim=True))
    sat_l = (sat_r.mean(dim=(1, 2, 3)) - sat_t.mean(dim=(1, 2, 3))).abs() + 0.5 * (sat_r - sat_t).abs().mean(dim=(1, 2, 3))
    # 2. Highlight (>0.80) & shadow (<0.16) contrast lock (prevents dark shadow lift / bright highlight dulling)
    yt = 0.2126 * rt + 0.7152 * gt + 0.0722 * bt
    yr = 0.2126 * rr + 0.7152 * gr + 0.0722 * br
    hi_m, lo_m = (yt > 0.80).float(), (yt < 0.16).float()
    hi_l = ((yr - yt).abs() * hi_m).sum(dim=(1, 2, 3)) / hi_m.sum(dim=(1, 2, 3)).clamp(min=16.0)
    lo_l = ((yr - yt).abs() * lo_m).sum(dim=(1, 2, 3)) / lo_m.sum(dim=(1, 2, 3)).clamp(min=16.0)
    # 3. High-pass Laplacian + H/V gradient magnitude lock (kills wavy building edges & micro-texture collapse)
    hp_t = tgt01 - F.avg_pool2d(F.pad(tgt01, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    hp_r = rec01 - F.avg_pool2d(F.pad(rec01, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    hp_l = (hp_r - hp_t).abs().mean(dim=(1, 2, 3))
    return c_rg + 0.65 * sat_l + 0.50 * (hi_l + lo_l) + 1.40 * hp_l


def _peak_patch_crops(rec: torch.Tensor, tgt: torch.Tensor, sal: torch.Tensor, side: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample full-res 1:1 local patches centered on self-supervised Gaze+DINOv2 surprise peak (zero category detectors!)."""
    b, _, h, w = tgt.shape
    s = min(side, h, w)
    # Pool saliency to patch scale and pick peak (or stochastic top-3) center per image
    sp = F.avg_pool2d(sal.float(), kernel_size=max(1, s // 2), stride=max(1, s // 4))
    rc_l, tg_l = [], []
    for i in range(b):
        flat = sp[i, 0].flatten()
        k = min(3, flat.numel())
        idx = int(flat.topk(k).indices[random.randrange(k)].item())
        gy, gx = divmod(idx, sp.shape[-1])
        cy, cx = int((gy + 0.5) * h / sp.shape[-2]), int((gx + 0.5) * w / sp.shape[-1])
        y0, x0 = max(0, min(h - s, cy - s // 2)), max(0, min(w - s, cx - s // 2))
        rc_l.append(rec[i : i + 1, :, y0 : y0 + s, x0 : x0 + s])
        tg_l.append(tgt[i : i + 1, :, y0 : y0 + s, x0 : x0 + s])
    return torch.cat(rc_l, dim=0), torch.cat(tg_l, dim=0)


def _clear_entropy_caches(model: nn.Module) -> None:
    em = model.entropy_model; em.meta_prior = None
    for attr in ("_cached_z_cdfs", "_runtime_meta_prior_costs"):
        if hasattr(em, attr): delattr(em, attr)


def _load_pulse(device: torch.device, ckpt: Path | None = None) -> nn.Module:
    ensure_pulse_importable()
    from codec.checkpoint import load_model
    from codec.models.activations import InputDomainHardSigmoid
    m = load_model(BASE_BUNDLE, device=device, entropy=True)
    if ckpt is not None and ckpt.exists():
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"], strict=False)
        _clear_entropy_caches(m)
    m.decoder.renderer.gate_activation = InputDomainHardSigmoid()
    return m.to(device)


@torch.no_grad()
def evaluate_pulse_rd(
    model: nn.Module, val_paths: list[Path], topiq_fn: Any, cv_std: Any, device: torch.device,
    *, tag: str, qps: tuple[int, ...] = (0, 2, 4, 6, 7), max_images: int = 24, fresh_cdfs: bool = True,
) -> list[dict[str, float]]:
    model.eval()
    if fresh_cdfs: _clear_entropy_caches(model)
    y_mode = "gaussian" if fresh_cdfs else "part_specific"
    imgs = [(im := Image.open(p).convert("RGB"), torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)) for p in val_paths[:max_images]]
    curve: list[dict[str, float]] = []
    for qp in qps:
        bpps, kbs, tqs, jods, psnrs, ssims, lps = [], [], [], [], [], [], []
        for im, x in imgs:
            xp, h, w = pad_to_64(x.to(device))
            res = model.compress(xp, qp=qp, skip_index_cutoff=2, y_cdf_mode=y_mode)
            st = bytes(res["stream"])
            yh = model.decompress(st, res["z_shape"], res["y_shape"], qp=qp, skip_index_cutoff=2, y_cdf_mode=y_mode)
            dec = model.decode(yh, qp=qp)
            r01 = ((dec[:, :, :h, :w].float() + 1.0) * 0.5).clamp(0.0, 1.0)
            rim = Image.fromarray((r01[0].cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
            bpps.append(len(st) * 8.0 / float(h * w)); kbs.append(len(st) / 1024.0)
            psnrs.append(float(compute_psnr(im, rim))); ssims.append(float(compute_ssim(im, rim, max_side=768)))
            lps.append(float(compute_lpips(im, rim, max_side=512)))
            tref = x.to(device); tqs.append(float(topiq_fn(r01, tref).mean().item()))
            if cv_std is not None:
                try: j, _ = cv_std.predict(r01, tref, dim_order="BCHW"); jods.append(float(j))
                except Exception: pass
        pt = {"qp": qp, "bpp": round(float(np.mean(bpps)), 5), "kb": round(float(np.mean(kbs)), 2), "topiq_unseen": round(float(np.mean(tqs)), 5), "cvvdp_jod": round(float(np.mean(jods)), 4) if jods else 0.0, "psnr_db": round(float(np.mean(psnrs)), 3), "ssim": round(float(np.mean(ssims)), 4), "lpips": round(float(np.mean(lps)), 4)}
        curve.append(pt)
        print(f"    [{tag} qp={qp}] bpp={pt['bpp']:.4f} ({pt['kb']:5.1f}KB) | UNSEEN TOPIQ={pt['topiq_unseen']:.4f} | JOD={pt['cvvdp_jod']:.3f} | PSNR={pt['psnr_db']:.2f}dB | LPIPS={pt['lpips']:.4f}", flush=True)

    if HYVEE_PATH.exists():
        vd = Path("/workspace/pulse_e2e_vis"); vd.mkdir(parents=True, exist_ok=True)
        im_h = Image.open(HYVEE_PATH).convert("RGB")
        xp, h, w = pad_to_64(torch.from_numpy(np.asarray(im_h, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device))
        for qv in (0, 3):
            res = model.compress(xp, qp=qv, skip_index_cutoff=2, y_cdf_mode=y_mode); st = bytes(res["stream"])
            dec = model.decode(model.decompress(st, res["z_shape"], res["y_shape"], qp=qv, skip_index_cutoff=2, y_cdf_mode=y_mode), qp=qv)
            r01 = ((dec[:, :, :h, :w].float() + 1.0) * 0.5).clamp(0.0, 1.0)
            Image.fromarray((r01[0].cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)).save(vd / f"hyvee_{tag}_qp{qv}_{len(st)}B.png")
    return curve


def _filter_native_hr(paths: list[Path], min_side: int) -> list[Path]:
    """Keep strictly native >=min_side real open-world images (zero blurry upscaling or tiny low-res JPEGs)."""
    hr, div2k = [], []
    for p in paths:
        s = str(p)
        if "DIV2K_train_HR" in s:
            div2k.append(p)
            continue
        if "train2017" in s or "open_world_finevision" in s:
            continue
        try:
            with Image.open(p) as im:
                if min(im.size) >= min_side:
                    hr.append(p)
        except Exception:
            pass
    out = div2k * 4 + hr
    print(f"  [HR native >= {min_side}px] {len(div2k)} DIV2K (x4={len(div2k)*4}) + {len(hr)} real_multidomain = {len(out)} crisp samples", flush=True)
    return out


def train_arm(
    arm: str, use_human_sem: bool, full_train: list[Path], kodak_val: list[Path], topiq_fn: Any, cv_std: Any,
    device: torch.device, *, steps: int, batch_size: int, crop_size: int, lr: float, seed: int, max_hours: float,
    use_gan: bool = False, bg_squeeze: bool = False, rate_mult: float = 1.0,
    min_lambda: float = 3.0, max_lambda: float = 25.0, init_ckpt: Path | None = None,
    use_soap: bool = False, hr_only: bool = False, disc_warmup: int = 200,
    gan_unscaled: float = 0.0, dino_size: int = 336, adv_weight: bool = False,
    lpips_floor: float = 0.0, wd_zero: bool = False,
) -> tuple[Path, list[dict[str, float]]]:
    print(f"\n=== ARM {arm} (human+sem={use_human_sem}, gan={use_gan}, gan_unscaled={gan_unscaled}, lp_floor={lpips_floor}, dino_sz={dino_size}, adv={adv_weight}, wd0={wd_zero}, soap={use_soap}, hr_only={hr_only}, crop={crop_size}, lam=[{min_lambda},{max_lambda}], rate_mult={rate_mult}, steps={steps}) ===", flush=True)
    _seed_all(seed); model = _load_pulse(device, ckpt=init_ckpt); _clear_entropy_caches(model)
    for p in model.parameters(): p.requires_grad_(True)
    print(f"  ALL {sum(p.numel() for p in model.parameters())/1e6:.2f}M PULSE-L params UNFROZEN!", flush=True)
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    gaze_m = cv_zoom = dino_m = disc = disc_opt = None
    if use_human_sem:
        import deepgaze_pytorch, pycvvdp
        gaze_m = deepgaze_pytorch.DeepGazeIII(pretrained=True).to(device).eval().requires_grad_(False)
        cv_zoom = pycvvdp.cvvdp(display_name="standard_4k", device=device, quiet=True)
        try: cv_zoom.display_geometry.ppd = 24.0
        except Exception: pass
        dino_m = DenseDinoSemanticLoss(device, img_size=dino_size)
    if use_gan:
        from codec.training.losses import DinoDiscriminator, discriminator_loss
        disc = DinoDiscriminator(model.M).to(device)
        disc_opt = torch.optim.Adam([p for p in disc.parameters() if p.requires_grad], lr=1e-4, betas=(0.5, 0.9))
        print(f"  ENABLED: PULSE DinoDiscriminator (gan=0.005, disc_step=2, warmup={disc_warmup})!", flush=True)

    lambdas = torch.exp(torch.linspace(math.log(float(min_lambda)), math.log(float(max_lambda)), model.qp_num, device=device))
    train_paths = full_train if (not hr_only or Path("/workspace/hr_native_768_list.txt").exists()) else _filter_native_hr(full_train, crop_size)
    loader = DataLoader(RandomCropPhotoDataset(train_paths, crop_size=crop_size), batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, generator=torch.Generator().manual_seed(seed))
    if use_soap:
        from codec.optim.soap import SOAP
        wd = 0.0 if wd_zero else 0.01
        opt = SOAP(model.parameters(), lr=lr, betas=(0.95, 0.95), shampoo_beta=0.95, weight_decay=wd, precondition_frequency=50, max_precond_dim=2048, merge_dims=True, data_format="channels_first")
        print(f"  ENABLED: PULSE SOAP optimizer (lr={lr}, wd={wd}, precond_freq=50)!", flush=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.98))
    guard = BudgetGuard(max_hours=max_hours, name=f"pulse_e2e_{arm}")
    ckpt = OUT_DIR / f"omni_image_v5_pulse_e2e_{arm.lower()}.pt"
    model.train(); step, t0, acc = 0, time.perf_counter(), [0.0, 0.0, 0.0, 0.0, 0]

    while step < steps and not guard.should_stop()[0]:
        for x01 in loader:
            stop_now, reason = guard.should_stop()
            if step >= steps or stop_now:
                if stop_now: print(f"  [Arm {arm}] stopped cleanly: {reason}", flush=True)
                break
            step += 1
            opt.param_groups[0]["lr"] = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - 1) / max(1.0, steps)))))
            x01 = x01.to(device, non_blocking=True); b = x01.shape[0]
            qp = torch.randint(0, model.qp_num, (b,), device=device); lam = lambdas[qp]

            gaze_w = None
            if gaze_m is not None:
                with torch.no_grad():
                    x255 = F.interpolate(x01 * 255.0, size=(256, 256), mode="bilinear", align_corners=False)
                    pg = torch.exp(gaze_m(x255, torch.zeros((b, 256, 256), device=device), torch.full((b, 4), 128.0, device=device), torch.full((b, 4), 128.0, device=device)))
                    pn = pg / pg.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
                    lo, hi = (0.35, 2.20) if bg_squeeze else (0.75, 1.80)
                    rw = (lo + (1.0 - lo) * pn).clamp(lo, hi)
                    gaze_w = F.interpolate(rw / rw.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6), size=x01.shape[-2:], mode="bilinear", align_corners=False)

            if disc is not None and step % 2 == 0:
                disc_opt.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    rec_d, y_d, _ = model(x01, qp=qp, return_codec_res=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d_loss = discriminator_loss(disc(x01 * 2.0 - 1.0, y_d.detach()), disc(rec_d.detach(), y_d.detach()))
                if torch.isfinite(d_loss):
                    d_loss.backward(); torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0); disc_opt.step()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                rec_m11, y_hat, rates = model(x01, qp=qp, return_codec_res=True)
                tgt_m11, rec01, bpp = x01 * 2.0 - 1.0, ((rec_m11.float() + 1.0) * 0.5).clamp(0.0, 1.0), rates["sq_loss"].float()
                gan_t = (-disc(rec_m11, y_hat.detach()).reshape(b, -1).mean(dim=1).float()) if (disc is not None and step >= disc_warmup) else torch.zeros(b, device=device)
                with torch.amp.autocast("cuda", enabled=False):
                    lp_v = lp_vgg(rec_m11.float(), tgt_m11.float()).flatten(1).mean(dim=1)
                    lp_a = lp_alex(rec_m11.float(), tgt_m11.float()).flatten(1).mean(dim=1)
                    if not use_human_sem:
                        dist = 5.0 * ((rec_m11.float() - tgt_m11.float()) ** 2).mean(dim=(1, 2, 3)) + 0.35 * lp_v + 0.175 * lp_a
                        cv_v = dn_v = 0.0
                    else:
                        dn, surp = dino_m.forward_with_surprise(rec01, x01.float())
                        if bg_squeeze:
                            s_up = F.interpolate(surp.clamp(0.20, 2.60), size=x01.shape[-2:], mode="bilinear", align_corners=False)
                            w_px = (0.45 * gaze_w + 0.55 * s_up).clamp(0.25, 2.40)
                            w_px = w_px / w_px.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
                        else:
                            w_px = gaze_w
                        g_mse = (((rec_m11.float() - tgt_m11.float()) ** 2) * w_px).mean(dim=(1, 2, 3))
                        cv_t = torch.zeros(b, device=device)
                        if step % 2 == 0:
                            rc_cv, tg_cv = _peak_patch_crops(rec01, x01.float(), w_px, 256) if lpips_floor > 0.0 else (
                                rec01[:, :, (c0 := random.randint(0, max(0, x01.shape[-2] - 256))) : c0 + 256, (c1 := random.randint(0, max(0, x01.shape[-1] - 256))) : c1 + 256],
                                x01.float()[:, :, c0 : c0 + 256, c1 : c1 + 256],
                            )
                            cv_t = cv_zoom.loss(rc_cv, tg_cv, dim_order="BCHW").reshape(-1)
                        if use_soap and hr_only and lpips_floor > 0.0:
                            # V5.4 Systemic Root-Cause Fix (ALL 3 110-criterion autopsy failure classes, 0 category hacks!):
                            # 1) Peak-sampled 128x128 local roi_lpips (zero face/OCR detectors!) + unscaled perceptual/GAN floor!
                            rc_p, tg_p = _peak_patch_crops(rec_m11.float(), tgt_m11.float(), w_px, 128)
                            lp_loc = 0.65 * lp_vgg(rc_p, tg_p).flatten(1).mean(dim=1) + 0.35 * lp_alex(rc_p, tg_p).flatten(1).mean(dim=1)
                            cf_l = _color_and_contrast_lock(rec01, x01.float())
                            perc_core = 0.32 * lp_v + 0.16 * lp_a + 0.30 * lp_loc + 0.03 * cv_t + 0.24 * dn
                            mse_core = 4.2 * g_mse + 0.85 * _chroma_edge(rec01, x01.float()) + 0.45 * _worst32(rec01, x01.float()) + 0.85 * cf_l
                            lam_p = lam.clamp(min=float(lpips_floor))
                            rd_vec = lam * mse_core + lam_p * perc_core + float(rate_mult) * bpp
                        elif use_soap and hr_only:
                            dist = 4.2 * g_mse + 0.25 * lp_v + 0.125 * lp_a + 0.025 * cv_t + 0.16 * dn + 0.65 * _chroma_edge(rec01, x01.float()) + 0.35 * _worst32(rec01, x01.float()) + 0.005 * gan_t
                            rd_vec = lam * dist + float(rate_mult) * bpp
                        elif bg_squeeze:
                            dist = 2.6 * g_mse + 0.42 * lp_v + 0.21 * lp_a + 0.05 * cv_t + 0.35 * dn + 1.5 * _chroma_edge(rec01, x01.float()) + 0.8 * _worst32(rec01, x01.float()) + 0.005 * gan_t
                            rd_vec = lam * dist + float(rate_mult) * bpp
                        else:
                            dist = 3.8 * g_mse + 0.25 * lp_v + 0.125 * lp_a + 0.06 * cv_t + 0.38 * dn + 1.8 * _chroma_edge(rec01, x01.float()) + 1.2 * _worst32(rec01, x01.float()) + 0.005 * gan_t
                            rd_vec = lam * dist + float(rate_mult) * bpp
                        cv_v, dn_v = float(cv_t.mean().item()), float(dn.mean().item())
                if not use_human_sem:
                    loss = (lam * dist).mean() + float(rate_mult) * bpp.mean()
                elif adv_weight:
                    # pi-1 inspired structural-advantage crop weighting (upweight high-detail semantic crops, zero category hacks!)
                    c_adv = surp.flatten(1).topk(k=max(4, surp.flatten(1).shape[1] // 8), dim=1).values.mean(dim=1)
                    c_w = (c_adv / c_adv.mean().clamp(min=1e-4)).clamp(0.70, 1.45).detach()
                    loss = (c_w * rd_vec).mean() + float(gan_unscaled) * gan_t.mean()
                else:
                    loss = rd_vec.mean() + float(gan_unscaled) * gan_t.mean()

            if not torch.isfinite(loss): opt.zero_grad(set_to_none=True); continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            acc[0] += float(loss.item()); acc[1] += float(bpp.mean().item()); acc[2] += dn_v; acc[3] += cv_v; acc[4] += 1
            if step % 250 == 0 or step == steps:
                print(f"  [Arm {arm} {step:4d}/{steps}] loss={acc[0]/acc[4]:.3f} bpp={acc[1]/acc[4]:.4f} dino={acc[2]/acc[4]:.4f} cv={acc[3]/acc[4]:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
                acc = [0.0, 0.0, 0.0, 0.0, 0]
            if step == 2000 and step < steps:
                torch.save({"arm": arm, "step": step, "state_dict": model.state_dict()}, ckpt)
                evaluate_pulse_rd(model, kodak_val, topiq_fn, cv_std, device, tag=f"{arm}_s{step}", qps=(0, 2, 4, 6), max_images=24)
                model.train()

    torch.save({"arm": arm, "use_human_sem": use_human_sem, "steps": step, "state_dict": model.state_dict()}, ckpt)
    if not arm.startswith("smoke"):
        _sync_hf_checkpoint(ckpt)
    return ckpt, evaluate_pulse_rd(model, kodak_val, topiq_fn, cv_std, device, tag=arm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--crop-size", type=int, default=512); ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--max-hours-per-arm", type=float, default=2.2)
    ap.add_argument("--run-c-gan-squeeze", action="store_true", help="Run Arm C (GAN + DINOv2 Semantic Surprise Background-Squeeze) and compare against cached Stock/Arm A/Arm B")
    ap.add_argument("--rate-mult", type=float, default=1.35)
    ap.add_argument("--min-lambda", type=float, default=3.0, help="Lowest QP lambda (e.g. 0.45 for extreme ultra-squeeze qp=0 while keeping qp=1..7 tunable up to max-lambda)")
    ap.add_argument("--max-lambda", type=float, default=25.0)
    ap.add_argument("--arm-name", type=str, default="C_gan_human_squeeze")
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--use-soap", action="store_true")
    ap.add_argument("--hr-only", action="store_true")
    ap.add_argument("--disc-warmup", type=int, default=400)
    ap.add_argument("--gan-unscaled", type=float, default=0.0, help="Unscaled PULSE-style GAN weight across all QPs")
    ap.add_argument("--lpips-floor", type=float, default=0.0, help="Minimum effective lambda for perceptual/DINOv2/roi_lpips losses at low QPs")
    ap.add_argument("--dino-size", type=int, default=336)
    ap.add_argument("--adv-weight", action="store_true", help="pi-1 inspired structural-advantage crop weighting")
    ap.add_argument("--wd-zero", action="store_true", help="Use PULSE Stage-3 weight_decay=0.0 in SOAP")
    args = ap.parse_args()
    import pycvvdp, pyiqa
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    if args.hr_only and Path("/workspace/hr_native_768_list.txt").exists():
        full_train = [Path(l) for l in Path("/workspace/hr_native_768_list.txt").read_text().splitlines() if l.strip()]
        kodak_val = sorted(Path("/content/omnicodec/train_cache_photo/kodak24").glob("kodim*.png"))
        print(f"  [Fast HR Cache] {len(full_train)} native >=768px images + {len(kodak_val)} Kodak24 val!", flush=True)
    else:
        full_train, kodak_val, _, _ = ensure_open_world_datasets()
    topiq_fn, cv_std = pyiqa.create_metric("topiq_fr-pipal", device=device), pycvvdp.cvvdp(display_name="standard_4k", device=device, quiet=True)
    if args.run_c_gan_squeeze and REPORT_JSON.exists():
        rep = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        c_stock_mp, c_stock, c_a = rep["curve_stock_mp"], rep["curve_stock_gauss"], rep["curve_arm_a"]
        ckpt_c, c_c = train_arm(
            args.arm_name, True, full_train, kodak_val, topiq_fn, cv_std, device,
            steps=args.steps, batch_size=args.batch_size, crop_size=args.crop_size, lr=args.lr, seed=2026,
            max_hours=args.max_hours_per_arm, use_gan=True, bg_squeeze=True, rate_mult=args.rate_mult,
            min_lambda=args.min_lambda, max_lambda=args.max_lambda, init_ckpt=args.init_ckpt,
            use_soap=args.use_soap, hr_only=args.hr_only, disc_warmup=args.disc_warmup,
            gan_unscaled=args.gan_unscaled, dino_size=args.dino_size, adv_weight=args.adv_weight,
            lpips_floor=args.lpips_floor, wd_zero=args.wd_zero,
        )
        bdr_this = {
            "vs_A_UNSEEN_TOPIQ": round(_bd_rate([x["bpp"] for x in c_a], [x["topiq_unseen"] for x in c_a], [x["bpp"] for x in c_c], [x["topiq_unseen"] for x in c_c]) or 0.0, 2),
            "vs_Stock_Gauss_UNSEEN_TOPIQ": round(_bd_rate([x["bpp"] for x in c_stock], [x["topiq_unseen"] for x in c_stock], [x["bpp"] for x in c_c], [x["topiq_unseen"] for x in c_c]) or 0.0, 2),
            "vs_Stock_MP_UNSEEN_TOPIQ": round(_bd_rate([x["bpp"] for x in c_stock_mp], [x["topiq_unseen"] for x in c_stock_mp], [x["bpp"] for x in c_c], [x["topiq_unseen"] for x in c_c]) or 0.0, 2),
            "vs_Stock_Gauss_JOD": round(_bd_rate([x["bpp"] for x in c_stock], [x["cvvdp_jod"] for x in c_stock], [x["bpp"] for x in c_c], [x["cvvdp_jod"] for x in c_c]) or 0.0, 2),
            "vs_Stock_Gauss_LPIPS": round(_bd_rate([x["bpp"] for x in c_stock], [-x["lpips"] for x in c_stock], [x["bpp"] for x in c_c], [-x["lpips"] for x in c_c]) or 0.0, 2),
            "vs_Stock_Gauss_PSNR": round(_bd_rate([x["bpp"] for x in c_stock], [x["psnr_db"] for x in c_stock], [x["bpp"] for x in c_c], [x["psnr_db"] for x in c_c]) or 0.0, 2),
        }
        rep[f"ckpt_{args.arm_name}"] = str(ckpt_c); rep[f"curve_{args.arm_name}"] = c_c; rep[f"bd_rate_{args.arm_name}_pct"] = bdr_this
        REPORT_JSON.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\n=== FINAL {args.arm_name} BD-RATE (%) ===\n" + json.dumps(bdr_this, indent=2), flush=True)
        return
    print("\n=== BASELINE 0a: Stock Microsoft PULSE-L (full MetaPrior + part_specific CDF) ===", flush=True)
    stock = _load_pulse(device); c_stock_mp = evaluate_pulse_rd(stock, kodak_val, topiq_fn, cv_std, device, tag="stock_ms_mp", fresh_cdfs=False)
    print("\n=== BASELINE 0b: Stock Microsoft PULSE-L (matched Gaussian CDF, apples-to-apples pre-postprocess) ===", flush=True)
    c_stock = evaluate_pulse_rd(stock, kodak_val, topiq_fn, cv_std, device, tag="stock_ms_gauss", fresh_cdfs=True)
    del stock; torch.cuda.empty_cache()
    ckpt_a, c_a = train_arm("A_cv_only", False, full_train, kodak_val, topiq_fn, cv_std, device, steps=args.steps, batch_size=args.batch_size, crop_size=args.crop_size, lr=args.lr, seed=2026, max_hours=args.max_hours_per_arm)
    torch.cuda.empty_cache()
    ckpt_b, c_b = train_arm("B_human_sem", True, full_train, kodak_val, topiq_fn, cv_std, device, steps=args.steps, batch_size=args.batch_size, crop_size=args.crop_size, lr=args.lr, seed=2026, max_hours=args.max_hours_per_arm)
    bdr = {
        "B_human_sem_vs_A_cv_only_UNSEEN_TOPIQ": _bd_rate([x["bpp"] for x in c_a], [x["topiq_unseen"] for x in c_a], [x["bpp"] for x in c_b], [x["topiq_unseen"] for x in c_b]),
        "B_human_sem_vs_Stock_Gauss_UNSEEN_TOPIQ": _bd_rate([x["bpp"] for x in c_stock], [x["topiq_unseen"] for x in c_stock], [x["bpp"] for x in c_b], [x["topiq_unseen"] for x in c_b]),
        "B_human_sem_vs_Stock_MetaPrior_UNSEEN_TOPIQ": _bd_rate([x["bpp"] for x in c_stock_mp], [x["topiq_unseen"] for x in c_stock_mp], [x["bpp"] for x in c_b], [x["topiq_unseen"] for x in c_b]),
        "A_cv_only_vs_Stock_Gauss_UNSEEN_TOPIQ": _bd_rate([x["bpp"] for x in c_stock], [x["topiq_unseen"] for x in c_stock], [x["bpp"] for x in c_a], [x["topiq_unseen"] for x in c_a]),
        "B_human_sem_vs_A_cv_only_LPIPS": _bd_rate([x["bpp"] for x in c_a], [-x["lpips"] for x in c_a], [x["bpp"] for x in c_b], [-x["lpips"] for x in c_b]),
    }
    rep = {"steps": args.steps, "ckpt_a": str(ckpt_a), "ckpt_b": str(ckpt_b), "curve_stock_mp": c_stock_mp, "curve_stock_gauss": c_stock, "curve_arm_a": c_a, "curve_arm_b": c_b, "bd_rate_pct": {k: (None if v is None else round(v, 2)) for k, v in bdr.items()}}
    REPORT_JSON.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n=== FINAL PULSE-L E2E HUMAN+SEMANTIC BD-RATE (%) ===\n" + json.dumps(rep["bd_rate_pct"], indent=2), flush=True)


if __name__ == "__main__":
    main()
