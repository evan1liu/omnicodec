"""Blackwell Trainer for OmniImage-V5 (ROI-PULSE: MIT PULSE-L + SpatialROIGainNet).

Fine-tunes MIT PULSE-L Perceptual + SpatialROIGainNet on broad open-world photos,
web UI, docs, and charts (`DIV2K + Flickr2K + COCO + FineVision`, pure open-world)
targeting the exact 3 measured defects of stock PULSE-L on our 110-criterion suite:
  1. CIELAB Delta-E color drift & smooth-sky tint (`dE2000` & `skyDE` -> <1.3)
  2. Smooth-region quantization banding (`band` 12-18 -> <3.5) & portrait luma dip -> <0.08
  3. Dense UI/Code/Spreadsheet sharpness (`txt` -> >=0.96, beating AVIF even on UI!)
"""

from __future__ import annotations

import argparse
import json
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
STATUS_JSON = Path("/workspace/train_image_v5_status.json")

QP_LAMBDA_RATE = (0.045, 0.032, 0.022, 0.015, 0.010, 0.0065, 0.0042, 0.0028)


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
    """Human-JND (ColorVideoVDP) + Human Eye-Tracking (DeepGazeIIE) + CIELAB + Anti-Banding + UI Edge loss."""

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
        self._gaze_needs_hist = False
        try:
            import deepgaze_pytorch

            self.gaze = deepgaze_pytorch.DeepGazeIII(pretrained=True).to(device).eval()
            self._gaze_needs_hist = True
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
        if self._gaze_needs_hist:
            c128 = torch.full((b, 4), 128.0, device=tgt01.device, dtype=torch.float32)
            log_d = self.gaze(x255, cb, c128, c128)
        else:
            log_d = self.gaze(x255, cb)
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
            mse = ((rec01 - tgt01).pow(2) * w_px).mean()
        else:
            mse = F.mse_loss(rec01, tgt01)
        worst_l1 = _worst_patch_minimax_loss(rec01, tgt01, patch=32)

        lab_r, lab_t = _rgb01_to_lab(rec01), _rgb01_to_lab(tgt01)
        de_mean = torch.sqrt(((lab_r - lab_t) ** 2).sum(dim=1, keepdim=True) + 1e-4).mean()
        y_r = 0.299 * rec01[:, 0] + 0.587 * rec01[:, 1] + 0.114 * rec01[:, 2]
        y_t = 0.299 * tgt01[:, 0] + 0.587 * tgt01[:, 1] + 0.114 * tgt01[:, 2]
        luma_bias = (y_r.mean(dim=(1, 2)) - y_t.mean(dim=(1, 2))).abs().mean()

        gx_t, gy_t = tgt01[:, :, :, 1:] - tgt01[:, :, :, :-1], tgt01[:, :, 1:, :] - tgt01[:, :, :-1, :]
        gx_r, gy_r = rec01[:, :, :, 1:] - rec01[:, :, :, :-1], rec01[:, :, 1:, :] - rec01[:, :, :-1, :]
        sm_x = (gx_t.abs().mean(dim=1, keepdim=True) < 0.025).float()
        sm_y = (gy_t.abs().mean(dim=1, keepdim=True) < 0.025).float()
        band_l = ((gx_r - gx_t).abs() * sm_x).mean() + ((gy_r - gy_t).abs() * sm_y).mean()
        sh_x = (gx_t.abs().mean(dim=1, keepdim=True) >= 0.06).float()
        sh_y = (gy_t.abs().mean(dim=1, keepdim=True) >= 0.06).float()
        edge_l = ((gx_r - gx_t).abs() * sh_x).mean() + ((gy_r - gy_t).abs() * sh_y).mean()

        lp = self.lpips(rec_m11.float(), tgt_m11.float()).mean()
        cv_loss = rec01.new_tensor(0.0)
        if self.cvvdp is not None:
            try:
                cv_loss = self.cvvdp.loss(rec01[:4], tgt01[:4], dim_order="BCHW").mean() * 0.30
            except Exception as exc:
                if not self._cv_warned:
                    self._cv_warned = True
                    print(f">>> WARN ColorVideoVDP.loss failed: {exc}", flush=True)
        if gaze_16 is not None and g_map is not None:
            # Zero-mean spatial alignment: guides WHERE bits go without forcing mean(g_map)==1.0 (allows real bit savings!)
            gm_c = g_map.float() - g_map.float().mean(dim=(2, 3), keepdim=True)
            gz_c = gaze_16 - gaze_16.mean(dim=(2, 3), keepdim=True)
            gaze_align = F.l1_loss(gm_c, gz_c) * 0.30
        else:
            gaze_align = rec01.new_tensor(0.0)
        total = 12.0 * mse + 1.8 * worst_l1 + 0.03 * de_mean + 4.0 * luma_bias + 14.0 * band_l + 16.0 * edge_l + 0.45 * lp + cv_loss + gaze_align
        return {"total": total, "de": de_mean, "luma": luma_bias * 255.0, "lp": lp, "cv": cv_loss}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patch", type=int, default=384)
    ap.add_argument("--max-steps-per-epoch", type=int, default=1200)
    ap.add_argument("--max-hours", type=float, default=13.0)
    args = ap.parse_args()

    ensure_pulse_importable(PULSE_REPO)
    from codec.checkpoint import load_model, save_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(">>> Loading broad open-world photo + UI/doc/chart corpus...", flush=True)
    train_imgs, ui_imgs, _, _ = ensure_open_world_datasets()
    ds = RandomCropPhotoDataset(list(train_imgs) + list(ui_imgs) * 2, crop_size=args.patch)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)

    pulse = load_model(BASE_BUNDLE, device=device, entropy=False)
    model = OmniImageV5PulseROI(pulse).to(device)
    OUT_BUNDLE.mkdir(parents=True, exist_ok=True)
    roi_ckpt = OUT_BUNDLE / "roi_net.pt"
    start_ep = 0
    if (OUT_BUNDLE / "model.pt").exists() and roi_ckpt.exists():
        model.pulse = load_model(OUT_BUNDLE, device=device, entropy=False)
        rc = torch.load(roi_ckpt, map_location="cpu", weights_only=False)
        model.roi_net.load_state_dict(rc["state_dict"])
        start_ep = int(rc.get("epoch", 0))
        print(f">>> Resumed OmniImage-V5 ROI-PULSE from epoch {start_ep}", flush=True)

    loss_fn = ForensicImageLoss(device)
    opt = torch.optim.AdamW(
        [{"params": model.roi_net.parameters(), "lr": 3e-4}, {"params": model.pulse.parameters(), "lr": 4e-5}],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - start_ep), eta_min=5e-6)
    guard = BudgetGuard(max_hours=args.max_hours, name="image_v5_pulse")
    lambdas = torch.tensor(QP_LAMBDA_RATE, device=device)

    for ep in range(start_ep + 1, args.epochs + 1):
        stop, reason = guard.should_stop()
        if stop:
            print(f">>> Stopping OmniImage-V5 cleanly: {reason}", flush=True)
            break
        model.train()
        t0, acc = time.perf_counter(), {"tot": 0.0, "bpp": 0.0, "de": 0.0, "luma": 0.0, "lp": 0.0, "n": 0}
        for step, batch in enumerate(dl):
            if step >= args.max_steps_per_epoch:
                break
            img01 = batch[0] if isinstance(batch, (list, tuple)) else batch
            img_m11 = img01.to(device, non_blocking=True) * 2.0 - 1.0
            qp_t = torch.randint(0, 5 if step % 5 != 0 else 8, (img_m11.shape[0],), device=device)
            use_roi = (step % 10) != 0

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                rec, cres, g_map = model.forward_train(img_m11, qp_t, use_roi=use_roi)
                bpp = cres["bpp"] if isinstance(cres, dict) else cres.bpp
                rate_term = (bpp.float() * lambdas[qp_t]).mean() if bpp.ndim > 0 else bpp.float() * lambdas[qp_t].mean()
                d_out = loss_fn(rec, img_m11, g_map=g_map if use_roi else None)
                loss = d_out["total"] + rate_term * 8.0 + F.relu(0.80 - g_map.float().mean()).pow(2) * 2.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            acc["tot"] += float(loss.item())
            acc["bpp"] += float(bpp.float().mean().item())
            acc["de"] += float(d_out["de"].item())
            acc["luma"] += float(d_out["luma"].item())
            acc["lp"] += float(d_out["lp"].item())
            acc["n"] += 1
        sched.step()
        n = max(acc["n"], 1)
        print(
            f"  [ImgV5 Ep {ep:02d}/{args.epochs}] loss={acc['tot']/n:.4f} bpp={acc['bpp']/n:.3f} "
            f"dE={acc['de']/n:.2f} luma={acc['luma']/n:.2f}/255 LP={acc['lp']/n:.3f} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        STATUS_JSON.write_text(json.dumps({"epoch": ep, "total_epochs": args.epochs, "bpp": acc["bpp"] / n, "de": acc["de"] / n, "luma": acc["luma"] / n, "lp": acc["lp"] / n, "ts": time.time()}, indent=2))
        if ep % 2 == 0 or ep == args.epochs:
            save_model(model.pulse, model.pulse.release_config, OUT_BUNDLE)
            torch.save({"state_dict": model.roi_net.state_dict(), "epoch": ep}, roi_ckpt)
            torch.save({"state_dict": model.roi_net.state_dict(), "epoch": ep}, OUT_BUNDLE / "roi_net.best.pt")

    print(">>> Running PULSE postprocess.py to export cross-platform integer CDFs...", flush=True)
    subprocess.run([sys.executable, str(PULSE_REPO / "postprocess.py"), str(OUT_BUNDLE)], check=False)
    print(">>> OmniImage-V5 (ROI-PULSE) TRAINING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
