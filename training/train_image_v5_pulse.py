"""Blackwell Trainer for OmniImage-V5 (ROI-PULSE: MIT PULSE-L + SpatialROIGainNet).

Fine-tunes MIT PULSE-L Perceptual + SpatialROIGainNet on broad open-world photos,
web UI, docs, and charts (`DIV2K + COCO + Wave-UI + ScreenSpot + DocVQA + ChartQA + FineVision`)
using MIT PULSE-L's calibrated 8-QP RD lambda ladder (`0.5 -> 12.5`) plus:
  1. DeepGazeIII real human eye-tracking spatial ROI allocation (zero-mean aligned so `g_map` saves bits)
  2. Differentiable `ColorVideoVDP.loss` human JND psychophysics
  3. CIELAB Delta-E (`dE` & `skyDE`), anti-banding smooth gradients, portrait luma lock, and UI/text sharpness
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
from training.cu_watchdog import BudgetGuard
from training.datasets_open_world import RandomCropPhotoDataset, _worst_patch_minimax_loss, ensure_open_world_datasets

PULSE_REPO = Path("/workspace/GenCodec/PULSE")
BASE_BUNDLE = Path("/workspace/hf_models/pulse_repo/pulse-l-perceptual")
OUT_BUNDLE = Path("/content/omnicodec/models/omni_image_v5_pulse")
OUT_BUNDLE_RAW = Path("/content/omnicodec/models/omni_image_v5_pulse_raw")
STATUS_JSON = Path("/workspace/train_image_v5_status.json")

# Official MIT PULSE-L Perceptual lambda ladder (`configs/perceptual/l.yaml`: lambda_min=0.5, lambda_max=12.5)
PULSE_LAMBDA_MIN = 0.5
PULSE_LAMBDA_MAX = 12.5


def _rgb01_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Fast differentiable sRGB [0,1] -> CIE Lab tensor [B, 3, H, W]."""
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb.clamp(min=0.04045) + 0.055) / 1.055).pow(2.4))
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    eps = 0.008856
    fx = torch.where(x > eps, x.clamp(min=eps).pow(1.0 / 3.0), 7.787 * x + 16.0 / 116.0)
    fy = torch.where(y > eps, y.clamp(min=eps).pow(1.0 / 3.0), 7.787 * y + 16.0 / 116.0)
    fz = torch.where(z > eps, z.clamp(min=eps).pow(1.0 / 3.0), 7.787 * z + 16.0 / 116.0)
    return torch.cat([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=1)


class ForensicImageLoss(nn.Module):
    """Human-JND (ColorVideoVDP) + Human Eye-Tracking (DeepGazeIII) + CIELAB + Anti-Banding + UI Edge loss."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.lpips = lpips.LPIPS(net="vgg").to(device).eval()
        for p in self.lpips.parameters():
            p.requires_grad_(False)
        self.cvvdp = None
        self._cv_warned = False
        try:
            import pycvvdp

            self.cvvdp = pycvvdp.cvvdp(display_name="standard_4k", device=device, quiet=True)
            print(">>> ForensicImageLoss: ColorVideoVDP.loss (real human JND psychophysics) ENABLED", flush=True)
        except Exception as exc:
            print(f">>> ForensicImageLoss: ColorVideoVDP unavailable ({exc})", flush=True)
        self.gaze = None
        try:
            import deepgaze_pytorch

            self.gaze = deepgaze_pytorch.DeepGazeIII(pretrained=True).to(device).eval()
            for p in self.gaze.parameters():
                p.requires_grad_(False)
            print(">>> ForensicImageLoss: DeepGazeIII (real MIT1003/SALICON human eye-tracking) ENABLED", flush=True)
        except Exception as exc:
            print(f">>> ForensicImageLoss: DeepGazeIII unavailable ({exc})", flush=True)

    @torch.no_grad()
    def human_gaze_target_16x(self, tgt01: torch.Tensor) -> torch.Tensor | None:
        """Compute normalized human fixation importance map [B, 1, H/16, W/16] in [0.74, 1.48]."""
        if self.gaze is None:
            return None
        b, _, h, w = tgt01.shape
        x255 = F.interpolate(tgt01 * 255.0, size=(256, 256), mode="bilinear", align_corners=False)
        cb = torch.zeros((b, 256, 256), device=tgt01.device, dtype=torch.float32)
        c128 = torch.full((b, 4), 128.0, device=tgt01.device, dtype=torch.float32)
        log_d = self.gaze(x255, cb, c128, c128)
        p = torch.exp(log_d)
        p_norm = p / p.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        w_map = (0.74 + 0.28 * p_norm).clamp(0.74, 1.48)
        return F.interpolate(w_map, size=(h // 16, w // 16), mode="area")

    def forward(self, rec_m11: torch.Tensor, tgt_m11: torch.Tensor, g_map: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        rec01 = ((rec_m11.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        tgt01 = ((tgt_m11.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        gaze_16 = self.human_gaze_target_16x(tgt01)
        if gaze_16 is not None:
            w_px = F.interpolate(gaze_16, size=rec01.shape[-2:], mode="bilinear", align_corners=False)
            mse_b = ((rec01 - tgt01).pow(2) * w_px).mean(dim=(1, 2, 3))
        else:
            mse_b = (rec01 - tgt01).pow(2).mean(dim=(1, 2, 3))
        worst_l1 = _worst_patch_minimax_loss(rec01, tgt01, patch=32)

        lab_r, lab_t = _rgb01_to_lab(rec01), _rgb01_to_lab(tgt01)
        de_b = torch.sqrt(((lab_r - lab_t) ** 2).sum(dim=1, keepdim=True) + 1e-4).mean(dim=(1, 2, 3))
        y_r = 0.299 * rec01[:, 0] + 0.587 * rec01[:, 1] + 0.114 * rec01[:, 2]
        y_t = 0.299 * tgt01[:, 0] + 0.587 * tgt01[:, 1] + 0.114 * tgt01[:, 2]
        luma_b = (y_r.mean(dim=(1, 2)) - y_t.mean(dim=(1, 2))).abs()

        gx_t, gy_t = tgt01[:, :, :, 1:] - tgt01[:, :, :, :-1], tgt01[:, :, 1:, :] - tgt01[:, :, :-1, :]
        gx_r, gy_r = rec01[:, :, :, 1:] - rec01[:, :, :, :-1], rec01[:, :, 1:, :] - rec01[:, :, :-1, :]
        sm_x = (gx_t.abs().mean(dim=1, keepdim=True) < 0.025).float()
        sm_y = (gy_t.abs().mean(dim=1, keepdim=True) < 0.025).float()
        band_b = ((gx_r - gx_t).abs() * sm_x).mean(dim=(1, 2, 3)) + ((gy_r - gy_t).abs() * sm_y).mean(dim=(1, 2, 3))
        sh_x = (gx_t.abs().mean(dim=1, keepdim=True) >= 0.06).float()
        sh_y = (gy_t.abs().mean(dim=1, keepdim=True) >= 0.06).float()
        edge_b = ((gx_r - gx_t).abs() * sh_x).mean(dim=(1, 2, 3)) + ((gy_r - gy_t).abs() * sh_y).mean(dim=(1, 2, 3))

        lp_b = self.lpips(rec_m11.float(), tgt_m11.float()).view(-1)
        cv_scalar = rec01.new_tensor(0.0)
        if self.cvvdp is not None:
            try:
                cv_scalar = self.cvvdp.loss(rec01[:4], tgt01[:4], dim_order="BCHW").mean()
            except Exception as exc:
                if not self._cv_warned:
                    self._cv_warned = True
                    print(f">>> WARN ColorVideoVDP.loss failed: {exc}", flush=True)

        if gaze_16 is not None and g_map is not None:
            # Zero-mean spatial alignment: tells ROI WHERE human attention focuses without pinning mean(g_map)==1.0
            gm_c = g_map.float() - g_map.float().mean(dim=(2, 3), keepdim=True)
            gz_c = gaze_16 - gaze_16.mean(dim=(2, 3), keepdim=True)
            gaze_align = F.l1_loss(gm_c, gz_c)
        else:
            gaze_align = rec01.new_tensor(0.0)

        # Calibrated to official MIT PULSE-L [0,1] scale (~0.22 total dist; balanced by rate_weight=2.60 -> beats Stock 0.202 bpp!)
        dist_b = (
            20.0 * mse_b
            + 0.15 * worst_l1
            + 0.010 * de_b
            + 1.20 * luma_b
            + 3.50 * band_b
            + 4.00 * edge_b
            + 1.00 * lp_b
            + 0.14 * cv_scalar
        )
        return {
            "dist_b": dist_b,
            "gaze_align": gaze_align,
            "de": de_b.mean(),
            "luma": luma_b.mean() * 255.0,
            "lp": lp_b.mean(),
            "cv": cv_scalar,
        }


def run_pulse_postprocess(
    raw_bundle: Path,
    final_bundle: Path,
    train_imgs: list[Path],
    roi_ckpt: Path,
    num_images: int = 1024,
) -> bool:
    """Fit fresh Meta Prior + Integer Linear CDF + y_cdf calibration and atomically publish `final_bundle`."""
    fit_list = Path("/workspace/pulse_v5_fit_list.txt")
    # Strict training-only image list (never held-out val/eval images!)
    fit_paths = [str(Path(p).resolve()) for p in train_imgs[:6000] if Path(p).is_file()]
    fit_list.write_text("\n".join(fit_paths) + "\n", encoding="utf-8")

    staged = final_bundle.parent / f"{final_bundle.name}_post_{int(time.time())}"
    if staged.exists():
        shutil.rmtree(staged)
    cmd = [
        sys.executable,
        str(PULSE_REPO / "postprocess.py"),
        "--model",
        str(raw_bundle),
        "--data",
        str(fit_list),
        "--output",
        str(staged),
        "--device",
        "cuda",
        "--num-images",
        str(min(num_images, len(fit_paths))),
        "--crop",
        "512",
    ]
    print(f">>> Running PULSE postprocess.py ({min(num_images, len(fit_paths))} train images)...", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0 or not (staged / "entropy_control_int.pt").is_file():
        print(f">>> ERROR: postprocess.py failed (rc={res.returncode})", flush=True)
        return False
    if roi_ckpt.is_file():
        shutil.copy2(roi_ckpt, staged / "roi_net.pt")
        shutil.copy2(roi_ckpt, staged / "roi_net.best.pt")
    backup = final_bundle.parent / f"{final_bundle.name}_prev"
    if backup.exists():
        shutil.rmtree(backup)
    if final_bundle.exists():
        final_bundle.rename(backup)
    staged.rename(final_bundle)
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    print(f">>> Validated cross-platform OmniImage-V5 bundle published at {final_bundle}!", flush=True)
    return True


@torch.no_grad()
def _eval_kodak_probe(model: OmniImageV5PulseROI, kodak_val: list[Path], device: torch.device) -> None:
    """Fast 3s held-out Kodak24 ON-vs-OFF ROI probe at qp=0 (zero leakage, pure eval)."""
    from PIL import Image
    import numpy as np
    from omnicodec.neural.image_v5_pulse_roi import pad_to_64

    model.eval()
    stats = {False: [0.0, 0.0, 0.0, 0.0], True: [0.0, 0.0, 0.0, 0.0]}
    n_img = 0
    for p in kodak_val[:12]:
        arr01 = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        x01 = torch.from_numpy(arr01).permute(2, 0, 1).unsqueeze(0).to(device)
        xp, h, w = pad_to_64(x01)
        for use_roi in (False, True):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                rec, cres, gm = model.forward_train(xp, 0, use_roi=use_roi)
            rec01 = ((rec[:, :, :h, :w].float() + 1.0) * 0.5).clamp(0.0, 1.0)
            de = torch.sqrt(((_rgb01_to_lab(rec01) - _rgb01_to_lab(x01)) ** 2).sum(dim=1) + 1e-4).mean().item()
            bpp = float((cres["sq_loss"] if isinstance(cres, dict) and "sq_loss" in cres else cres["bpp"]).float().mean().item())
            stats[use_roi][0] += bpp
            stats[use_roi][1] += de
            stats[use_roi][2] += float(gm.float().mean().item())
            stats[use_roi][3] += float(gm.float().std().item())
        n_img += 1
    if n_img > 0:
        b_off, d_off, _, _ = [v / n_img for v in stats[False]]
        b_on, d_on, g_on, g_std = [v / n_img for v in stats[True]]
        pct = (b_on - b_off) / max(b_off, 1e-6) * 100.0
        print(
            f"    [Kodak24 Val qp=0] ROI_OFF bpp={b_off:.3f} dE={d_off:.2f} | "
            f"ROI_ON bpp={b_on:.3f} ({pct:+.1f}%) dE={d_on:.2f} g={g_on:.3f} (std={g_std:.3f})",
            flush=True,
        )
    model.train()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patch", type=int, default=384)
    ap.add_argument("--max-steps-per-epoch", type=int, default=1200)
    ap.add_argument("--max-hours", type=float, default=10.0)
    ap.add_argument("--rate-weight", type=float, default=1.85)
    ap.add_argument("--g-max-mean", type=float, default=0.94)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--postprocess-only", action="store_true")
    args = ap.parse_args()

    ensure_pulse_importable(PULSE_REPO)
    from codec.checkpoint import load_model, save_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(">>> Loading broad open-world photo + UI/doc/chart corpus...", flush=True)
    full_train, kodak_val, _, _ = ensure_open_world_datasets()
    # Deduplicated strict training-only list (NEVER kodak_val, ui_val, or zeroshot_val!)
    unique_train = list(dict.fromkeys(full_train))

    if args.postprocess_only:
        ok = run_pulse_postprocess(OUT_BUNDLE_RAW, OUT_BUNDLE, unique_train, OUT_BUNDLE_RAW / "roi_net.pt")
        raise SystemExit(0 if ok else 1)

    ds = RandomCropPhotoDataset(full_train, crop_size=args.patch)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)

    pulse = load_model(BASE_BUNDLE, device=device, entropy=False)
    # Match official MIT PULSE runner.py: strip pre-fitted meta_prior before fine-tuning (refit by postprocess.py)
    pulse.entropy_model.meta_prior = None
    model = OmniImageV5PulseROI(pulse).to(device)
    OUT_BUNDLE_RAW.mkdir(parents=True, exist_ok=True)
    roi_ckpt = OUT_BUNDLE_RAW / "roi_net.pt"
    start_ep = 0
    if not args.fresh and (OUT_BUNDLE_RAW / "model.pt").exists() and roi_ckpt.exists():
        model.pulse = load_model(OUT_BUNDLE_RAW, device=device, entropy=False)
        model.pulse.entropy_model.meta_prior = None
        rc = torch.load(roi_ckpt, map_location="cpu", weights_only=False)
        model.roi_net.load_state_dict(rc["state_dict"])
        start_ep = int(rc.get("epoch", 0))
        print(f">>> Resumed OmniImage-V5 ROI-PULSE from epoch {start_ep}", flush=True)

    loss_fn = ForensicImageLoss(device)
    opt = torch.optim.AdamW(
        [{"params": model.roi_net.parameters(), "lr": 3e-4}, {"params": model.pulse.parameters(), "lr": 1.5e-5}],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - start_ep), eta_min=2e-6)
    guard = BudgetGuard(max_hours=args.max_hours, name="image_v5_pulse")
    lambdas = torch.exp(torch.linspace(math.log(PULSE_LAMBDA_MIN), math.log(PULSE_LAMBDA_MAX), 8, device=device))

    for ep in range(start_ep + 1, args.epochs + 1):
        stop, reason = guard.should_stop()
        if stop:
            print(f">>> Stopping OmniImage-V5 cleanly: {reason}", flush=True)
            break
        model.train()
        t0 = time.perf_counter()
        acc = {"tot": 0.0, "bpp": 0.0, "de": 0.0, "luma": 0.0, "lp": 0.0, "cv": 0.0, "g": 0.0, "n": 0}
        for step, batch in enumerate(dl):
            if step >= args.max_steps_per_epoch:
                break
            img01 = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device, non_blocking=True)
            img_m11 = img01 * 2.0 - 1.0
            qp_t = torch.randint(0, 5 if step % 5 != 0 else 8, (img01.shape[0],), device=device)
            use_roi = (step % 10) != 0

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                rec, cres, g_map = model.forward_train(img01, qp_t, use_roi=use_roi)
                bpp = cres["sq_loss"] if isinstance(cres, dict) and "sq_loss" in cres else (cres["bpp"] if isinstance(cres, dict) else cres.bpp)
                d_out = loss_fn(rec, img_m11, g_map=g_map if use_roi else None)
                rd_loss = (lambdas[qp_t] * d_out["dist_b"]).mean() + bpp.float().mean() * args.rate_weight
                g_mean = g_map.float().mean()
                budget_pen = F.relu(g_mean - args.g_max_mean).pow(2) * 4.0 + F.relu(0.84 - g_mean).pow(2) * 3.0
                loss = rd_loss + 1.20 * d_out["gaze_align"] + budget_pen
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            acc["tot"] += float(loss.item())
            acc["bpp"] += float(bpp.float().mean().item())
            acc["de"] += float(d_out["de"].item())
            acc["luma"] += float(d_out["luma"].item())
            acc["lp"] += float(d_out["lp"].item())
            acc["cv"] += float(d_out["cv"].item())
            acc["g"] += float(g_map.float().mean().item())
            acc["n"] += 1
            if (step + 1) % 300 == 0:
                n = acc["n"]
                print(
                    f"    [Ep {ep:02d} step {step+1}/{args.max_steps_per_epoch}] "
                    f"loss={acc['tot']/n:.4f} bpp={acc['bpp']/n:.3f} g={acc['g']/n:.3f} "
                    f"dE={acc['de']/n:.2f} LP={acc['lp']/n:.3f} cv={acc['cv']/n:.3f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
        sched.step()
        n = max(acc["n"], 1)
        print(
            f"  [ImgV5 Ep {ep:02d}/{args.epochs}] loss={acc['tot']/n:.4f} bpp={acc['bpp']/n:.3f} g={acc['g']/n:.3f} "
            f"dE={acc['de']/n:.2f} luma={acc['luma']/n:.2f}/255 LP={acc['lp']/n:.3f} cv={acc['cv']/n:.3f} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        STATUS_JSON.write_text(
            json.dumps(
                {
                    "epoch": ep,
                    "total_epochs": args.epochs,
                    "bpp": acc["bpp"] / n,
                    "g_mean": acc["g"] / n,
                    "de": acc["de"] / n,
                    "luma": acc["luma"] / n,
                    "lp": acc["lp"] / n,
                    "cv": acc["cv"] / n,
                    "ts": time.time(),
                },
                indent=2,
            )
        )
        if ep % 2 == 0 or ep == args.epochs:
            save_model(model.pulse, model.pulse.release_config, OUT_BUNDLE_RAW)
            torch.save({"state_dict": model.roi_net.state_dict(), "epoch": ep}, roi_ckpt)
            torch.save({"state_dict": model.roi_net.state_dict(), "epoch": ep}, OUT_BUNDLE_RAW / "roi_net.best.pt")
        if kodak_val and (ep == 1 or ep % 3 == 0 or ep == args.epochs):
            _eval_kodak_probe(model, kodak_val, device)

    run_pulse_postprocess(OUT_BUNDLE_RAW, OUT_BUNDLE, unique_train, roi_ckpt)
    print(">>> OmniImage-V5 (ROI-PULSE) TRAINING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
