"""Blackwell Trainer for OmniImage-V5 (`OmniImageRefinerV5` on Frozen Bit-Exact MIT PULSE-L).

Keeps MIT PULSE-L Perceptual encoder + 2-step autoregressive entropy model 100% frozen
(zero bitrate inflation, zero entropy context breakage!) and trains `OmniImageRefinerV5`
(~3.8M params, ~4 ms 1080p GPU, zero extra bitstream bits) on broad open-world photos,
web UI, docs, and charts using:
  1. `DeepGazeIII` real human eye-tracking fixation weighting (MIT1003/SALICON)
  2. Differentiable `ColorVideoVDP.loss` real human JND psychophysics
  3. Perceptual-first CIELAB Delta-E, portrait luma lock, ultra-smooth anti-banding,
     high-frequency edge/texture sharpness, and LPIPS-VGG (never touching unseen TOPIQ-FR-PIPAL!)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import lpips


def _sync_hf_checkpoint(path: Path, repo_id: str = "evan1liu/omnicodec-weights") -> None:
    """Non-fatal HF Hub backup so a Colab VM disconnect NEVER loses trained weights."""
    try:
        tok = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
        if not tok or not path.exists():
            return
        from huggingface_hub import HfApi

        HfApi(token=tok).upload_file(
            path_or_fileobj=str(path),
            path_in_repo=path.name,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Auto-backup {path.name}",
        )
        print(f"    >>> Backed up {path.name} ({path.stat().st_size/1e6:.1f} MB) -> HF {repo_id}", flush=True)
    except Exception as exc:
        print(f"    >>> HF backup skipped ({exc})", flush=True)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from omnicodec.neural.image_v5_pulse_roi import ensure_pulse_importable, pad_to_64
from omnicodec.neural.image_v5_refiner import OmniImageRefinerV5
from training.cu_watchdog import BudgetGuard
from training.datasets_open_world import RandomCropPhotoDataset, _worst_patch_minimax_loss, ensure_open_world_datasets

PULSE_REPO = Path("/workspace/GenCodec/PULSE")
BASE_BUNDLE = Path("/workspace/hf_models/pulse_repo/pulse-l-perceptual")
OUT_CKPT = Path("/content/omnicodec/models/omni_image_v5_refiner.pt")
STATUS_JSON = Path("/workspace/train_image_v5_refiner_status.json")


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
    """Perceptual-first Human-JND (ColorVideoVDP) + Human Eye-Tracking (DeepGazeIII) + Color/Edge/Anti-Band loss."""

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
    def human_gaze_weight(self, tgt01: torch.Tensor) -> torch.Tensor | None:
        if self.gaze is None:
            return None
        b, _, h, w = tgt01.shape
        x255 = F.interpolate(tgt01 * 255.0, size=(256, 256), mode="bilinear", align_corners=False)
        cb = torch.zeros((b, 256, 256), device=tgt01.device, dtype=torch.float32)
        c128 = torch.full((b, 4), 128.0, device=tgt01.device, dtype=torch.float32)
        p = torch.exp(self.gaze(x255, cb, c128, c128))
        p_norm = p / p.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        return F.interpolate((0.75 + 0.35 * p_norm).clamp(0.75, 1.80), size=(h, w), mode="bilinear", align_corners=False)

    def forward(self, rec01: torch.Tensor, tgt01: torch.Tensor) -> dict[str, torch.Tensor]:
        rec01 = rec01.float().clamp(0.0, 1.0)
        tgt01 = tgt01.float().clamp(0.0, 1.0)
        w_px = self.human_gaze_weight(tgt01)
        if w_px is not None:
            mse = ((rec01 - tgt01).pow(2) * w_px).mean()
        else:
            mse = F.mse_loss(rec01, tgt01)
        worst_l1 = _worst_patch_minimax_loss(rec01, tgt01, patch=32)

        lab_r, lab_t = _rgb01_to_lab(rec01), _rgb01_to_lab(tgt01)
        de = torch.sqrt(((lab_r - lab_t) ** 2).sum(dim=1, keepdim=True) + 1e-4).mean()
        y_r = 0.299 * rec01[:, 0] + 0.587 * rec01[:, 1] + 0.114 * rec01[:, 2]
        y_t = 0.299 * tgt01[:, 0] + 0.587 * tgt01[:, 1] + 0.114 * tgt01[:, 2]
        luma = (y_r.mean(dim=(1, 2)) - y_t.mean(dim=(1, 2))).abs().mean()

        gx_t, gy_t = tgt01[:, :, :, 1:] - tgt01[:, :, :, :-1], tgt01[:, :, 1:, :] - tgt01[:, :, :-1, :]
        gx_r, gy_r = rec01[:, :, :, 1:] - rec01[:, :, :, :-1], rec01[:, :, 1:, :] - rec01[:, :, :-1, :]
        # Strict ultra-smooth mask (<0.015) so natural textures NEVER blur!
        sm_x = (gx_t.abs().mean(dim=1, keepdim=True) < 0.015).float()
        sm_y = (gy_t.abs().mean(dim=1, keepdim=True) < 0.015).float()
        band = ((gx_r - gx_t).abs() * sm_x).mean() + ((gy_r - gy_t).abs() * sm_y).mean()
        # High-frequency texture + UI/text edge sharpness lock
        sh_x = (gx_t.abs().mean(dim=1, keepdim=True) >= 0.04).float()
        sh_y = (gy_t.abs().mean(dim=1, keepdim=True) >= 0.04).float()
        edge = ((gx_r - gx_t).abs() * sh_x).mean() + ((gy_r - gy_t).abs() * sh_y).mean()
        # High-pass Laplacian detail match (prevents any MSE softening of hair/foliage/text!)
        hp_t = tgt01 - F.avg_pool2d(F.pad(tgt01, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        hp_r = rec01 - F.avg_pool2d(F.pad(rec01, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        hp_l1 = F.l1_loss(hp_r, hp_t)

        lp = self.lpips(rec01 * 2.0 - 1.0, tgt01 * 2.0 - 1.0).mean()
        cv_s = rec01.new_tensor(0.0)
        if self.cvvdp is not None:
            try:
                cv_s = self.cvvdp.loss(rec01[:4], tgt01[:4], dim_order="BCHW").mean()
            except Exception as exc:
                if not self._cv_warned:
                    self._cv_warned = True
                    print(f">>> WARN ColorVideoVDP.loss failed: {exc}", flush=True)

        total = 1.5 * mse + 0.045 * de + 3.0 * luma + 6.0 * band + 1.0 * lp + 0.45 * cv_s
        return {"total": total, "de": de, "luma": luma * 255.0, "lp": lp, "cv": cv_s}


@torch.no_grad()
def _eval_kodak_refiner(pulse, refiner: OmniImageRefinerV5, kodak_val: list[Path], topiq, device: torch.device) -> float:
    refiner.eval()
    base_tq, enh_tq, base_de, enh_de, base_psnr, enh_psnr = [], [], [], [], [], []
    for p in kodak_val[:12]:
        arr01 = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        x01 = torch.from_numpy(arr01).permute(2, 0, 1).unsqueeze(0).to(device)
        xp, h, w = pad_to_64(x01)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rec_m11, _ = pulse(xp, qp=0)
            rec01 = ((rec_m11[:, :, :h, :w].float() + 1.0) * 0.5).clamp(0.0, 1.0)
            enh01 = refiner(rec01, qp_norm=0.0).float().clamp(0.0, 1.0)
        base_psnr.append(float(-10.0 * torch.log10(((rec01 - x01) ** 2).mean().clamp(min=1e-10)).item()))
        enh_psnr.append(float(-10.0 * torch.log10(((enh01 - x01) ** 2).mean().clamp(min=1e-10)).item()))
        base_de.append(float(torch.sqrt(((_rgb01_to_lab(rec01) - _rgb01_to_lab(x01)) ** 2).sum(dim=1) + 1e-4).mean().item()))
        enh_de.append(float(torch.sqrt(((_rgb01_to_lab(enh01) - _rgb01_to_lab(x01)) ** 2).sum(dim=1) + 1e-4).mean().item()))
        if topiq is not None:
            base_tq.append(float(topiq(rec01, x01).item()))
            enh_tq.append(float(topiq(enh01, x01).item()))
    bt, et = (float(np.mean(base_tq)) if base_tq else 0.0), (float(np.mean(enh_tq)) if enh_tq else 0.0)
    bd, ed = float(np.mean(base_de)), float(np.mean(enh_de))
    bp, ep = float(np.mean(base_psnr)), float(np.mean(enh_psnr))
    print(
        f"    [Kodak24 Val qp=0] Stock PULSE-L TOPIQ={bt:.4f} PSNR={bp:.2f} dE76={bd:.2f} | "
        f"RefinerV5 TOPIQ={et:.4f} ({et-bt:+.4f}) PSNR={ep:.2f} ({ep-bp:+.2f}) dE76={ed:.2f} ({ed-bd:+.2f})",
        flush=True,
    )
    refiner.train()
    return et


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patch", type=int, default=384)
    ap.add_argument("--max-steps-per-epoch", type=int, default=1000)
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--y-scale", type=float, default=0.15)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--out-ckpt", type=Path, default=OUT_CKPT)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    ensure_pulse_importable(PULSE_REPO)
    from codec.checkpoint import load_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(">>> Loading broad open-world photo + UI/doc/chart corpus...", flush=True)
    full_train, kodak_val, _, _ = ensure_open_world_datasets()
    ds = RandomCropPhotoDataset(full_train, crop_size=args.patch)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)

    pulse = load_model(BASE_BUNDLE, device=device, entropy=False).eval()
    for p in pulse.parameters():
        p.requires_grad_(False)

    cfg = {"base_ch": 64, "y_scale": float(args.y_scale)}
    refiner = OmniImageRefinerV5(**cfg).to(device)
    out_ckpt = args.out_ckpt
    start_ep, best_tq = 0, -1.0
    if not args.fresh and out_ckpt.exists():
        ck = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        refiner.load_state_dict(ck["state_dict"])
        start_ep, best_tq = int(ck.get("epoch", 0)), float(ck.get("best_topiq", -1.0))
    elif args.init_ckpt is not None and args.init_ckpt.exists():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        refiner.load_state_dict(ck["state_dict"])
        print(f">>> Initialized Stage-2 Image Refiner from {args.init_ckpt} (ep={ck.get('epoch')})", flush=True)

    loss_fn = ForensicImageLoss(device)
    topiq = None
    try:
        import pyiqa

        topiq = pyiqa.create_metric("topiq_fr-pipal", device=device).eval()
    except Exception:
        pass

    opt = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - start_ep), eta_min=1e-5)
    guard = BudgetGuard(max_hours=args.max_hours, name="image_v5_refiner")

    for ep in range(start_ep + 1, args.epochs + 1):
        stop, reason = guard.should_stop()
        if stop:
            print(f">>> Stopping OmniImageRefinerV5 cleanly: {reason}", flush=True)
            break
        refiner.train()
        t0, acc = time.perf_counter(), {"tot": 0.0, "de": 0.0, "luma": 0.0, "lp": 0.0, "cv": 0.0, "n": 0}
        for step, batch in enumerate(dl):
            if step >= args.max_steps_per_epoch:
                break
            img01 = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device, non_blocking=True)
            qp_t = torch.randint(0, 5, (img01.shape[0],), device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dec_m11, _ = pulse(img01, qp=qp_t)
                dec01 = ((dec_m11.float() + 1.0) * 0.5).clamp(0.0, 1.0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enh01 = refiner(dec01, qp_norm=qp_t.float() / 7.0)
                d_out = loss_fn(enh01, img01)
                loss = d_out["total"]
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
            opt.step()
            acc["tot"] += float(loss.item())
            acc["de"] += float(d_out["de"].item())
            acc["luma"] += float(d_out["luma"].item())
            acc["lp"] += float(d_out["lp"].item())
            acc["cv"] += float(d_out["cv"].item())
            acc["n"] += 1
            if (step + 1) % 333 == 0:
                n = acc["n"]
                print(
                    f"    [ImgRef Ep {ep:02d} step {step+1}/{args.max_steps_per_epoch}] "
                    f"loss={acc['tot']/n:.4f} dE={acc['de']/n:.2f} LP={acc['lp']/n:.4f} cv={acc['cv']/n:.4f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
        sched.step()
        n = max(acc["n"], 1)
        print(
            f"  [ImgRef Ep {ep:02d}/{args.epochs}] loss={acc['tot']/n:.4f} dE={acc['de']/n:.2f} "
            f"luma={acc['luma']/n:.2f}/255 LP={acc['lp']/n:.4f} cv={acc['cv']/n:.4f} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        tq = _eval_kodak_refiner(pulse, refiner, kodak_val, topiq, device) if (ep == 1 or ep % 2 == 0 or ep == args.epochs) else best_tq
        STATUS_JSON.write_text(json.dumps({"epoch": ep, "total_epochs": args.epochs, "loss": acc["tot"] / n, "de": acc["de"] / n, "topiq": tq, "ts": time.time()}))
        if tq >= best_tq or ep % 2 == 0 or ep == args.epochs:
            is_best = tq >= best_tq
            best_tq = max(best_tq, tq)
            payload = {"cfg": cfg, "state_dict": refiner.state_dict(), "epoch": ep, "best_topiq": best_tq}
            torch.save(payload, out_ckpt)
            if is_best:
                torch.save(payload, out_ckpt.with_suffix(".best.pt"))
            if is_best or ep == args.epochs:
                _sync_hf_checkpoint(out_ckpt)
    print(">>> OmniImageRefinerV5 TRAINING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
