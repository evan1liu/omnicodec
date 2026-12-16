"""Blackwell Trainer for OmniVideo-V5 (`TemporalStaticLockRefinerV5` on DCVC-UF Pass 72).

Trains a fast 2.85M-param (>150 FPS 1080p) temporal perceptual post-enhancer with
explicit motion-gated Static-Region Lock on top of our proven DCVC-UF HT-L Pass 72,
targeting the exact 3 measured defects from our 110-criterion video forensic suite:
  1. `static_bg_boil` (0.45 -> <0.04) & `exposure_flicker` (2.09 -> <0.08)
  2. `mosquito_ringing` around text/edges (27 -> <7.5)
  3. `text_edge_ret` sharpness (0.62 -> >=0.92) at 2.5x-5x smaller than AV1/H.265!
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import lpips
import numpy as np
import torch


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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, OmniVideoDCVCUF
from omnicodec.neural.video_v5_refiner import TemporalStaticLockRefinerV5
from training.cu_watchdog import BudgetGuard
from training.datasets_open_world import VIDEO_CACHE_DIR, prepare_video_corpus
from training.train_video_dcvc_uf import (
    EverydayVideo9FrameDataset,
    _oklab_video_loss,
    _worst_patch_32_loss,
    ensure_pretrained_dcvc_uf,
)

BASE_DCVC = Path("/content/omnicodec/models/omni_video_dcvc_uf.pt")
OUT_CKPT = Path("/content/omnicodec/models/omni_video_v5_refiner.pt")
STATUS_JSON = Path("/workspace/train_video_v5_status.json")


class ForensicVideoLoss(nn.Module):
    """Spatiotemporal ColorVideoVDP Human-JND + Anti-boil + Anti-ringing + Text-edge + Oklab + LPIPS."""

    def __init__(self, device: torch.device, lpips_w: float = 0.60, cvvdp_w: float = 0.45) -> None:
        super().__init__()
        self.lpips_w = float(lpips_w)
        self.cvvdp_w = float(cvvdp_w)
        self.lpips = lpips.LPIPS(net="vgg").to(device).eval()
        for p in self.lpips.parameters():
            p.requires_grad_(False)
        self.cvvdp = None
        self._cv_warned = False
        try:
            import pycvvdp

            self.cvvdp = pycvvdp.cvvdp(display_name="standard_4k", device=device, quiet=True)
            print(">>> ForensicVideoLoss: 30fps Spatiotemporal ColorVideoVDP.loss (human JND) ENABLED", flush=True)
        except Exception as exc:
            print(f">>> ForensicVideoLoss: ColorVideoVDP unavailable ({exc})", flush=True)

    @staticmethod
    def _grad_mag(x: torch.Tensor) -> torch.Tensor:
        y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        gx = F.pad(y[:, :, :, 1:] - y[:, :, :, :-1], (0, 1, 0, 0), mode="replicate")
        gy = F.pad(y[:, :, 1:, :] - y[:, :, :-1, :], (0, 0, 0, 1), mode="replicate")
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, enh_seq: list[torch.Tensor], orig_seq: list[torch.Tensor], kf: torch.Tensor) -> dict[str, torch.Tensor]:
        tot_mse = tot_ok = tot_edge = tot_halo = tot_boil = tot_temp = tot_lp = kf.new_tensor(0.0)
        prev_e, prev_o = kf, kf
        for idx, (e, o) in enumerate(zip(enh_seq, orig_seq)):
            tot_mse = tot_mse + F.mse_loss(e, o) + 0.15 * _worst_patch_32_loss(o, e)
            tot_ok = tot_ok + _oklab_video_loss(e, o)
            ge, go = self._grad_mag(e), self._grad_mag(o)
            sharp = (go >= 0.08).float()
            tot_edge = tot_edge + ((ge - go).abs() * sharp).mean()
            near_edge = F.max_pool2d(F.pad(sharp, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
            tot_halo = tot_halo + ((ge - go).abs() * ((go < 0.025).float() * near_edge)).mean()
            orig_dt, enh_dt = o - prev_o, e - prev_e
            static_m = (orig_dt.abs().amax(dim=1, keepdim=True) < 0.012).float()
            tot_boil = tot_boil + (enh_dt.abs() * static_m).mean()
            tot_temp = tot_temp + (enh_dt - orig_dt).abs().mean()
            if idx in (0, 3, 7):
                tot_lp = tot_lp + self.lpips(e * 2.0 - 1.0, o * 2.0 - 1.0).mean()
            prev_e, prev_o = e, o

        cv_l = kf.new_tensor(0.0)
        if self.cvvdp is not None:
            try:
                # BCFHW 30 fps differentiable spatiotemporal human JND loss (on [:4] sub-batch on 96GB Blackwell)
                k_cv = min(4, kf.shape[0])
                e_vid = torch.stack([kf[:k_cv]] + [x[:k_cv] for x in enh_seq], dim=2).clamp(0.0, 1.0)
                o_vid = torch.stack([kf[:k_cv]] + [x[:k_cv] for x in orig_seq], dim=2).clamp(0.0, 1.0)
                cv_l = self.cvvdp.loss(e_vid, o_vid, dim_order="BCFHW", frames_per_second=30.0).mean() * self.cvvdp_w
            except Exception as exc:
                if not self._cv_warned:
                    self._cv_warned = True
                    print(f">>> WARN Video ColorVideoVDP.loss failed: {exc}", flush=True)
        n = float(len(enh_seq))
        total = (
            12.0 * (tot_mse / n) + 2.5 * (tot_ok / n) + 18.0 * (tot_edge / n)
            + 24.0 * (tot_halo / n) + 24.0 * (tot_boil / n) + 5.0 * (tot_temp / n) + self.lpips_w * (tot_lp / 3.0) + cv_l
        )
        return {"total": total, "boil": tot_boil / n, "halo": tot_halo / n, "edge": tot_edge / n, "lp": tot_lp / 3.0, "cv": cv_l}


def _load_frozen_dcvc(device: torch.device) -> OmniVideoDCVCUF:
    model = OmniVideoDCVCUF(model_structure="htl").to(device)
    if BASE_DCVC.exists():
        ck = torch.load(BASE_DCVC, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("state_dict", ck), strict=False)
        print(f">>> Loaded DCVC-UF Pass 72 from {BASE_DCVC}", flush=True)
    else:
        model.load_pretrained_dcvc_uf(ensure_pretrained_dcvc_uf("htl"))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def _eval_video_val(
    dcvc: OmniVideoDCVCUF,
    refiner: TemporalStaticLockRefinerV5,
    val_seqs: list[torch.Tensor],
    topiq,
    device: torch.device,
) -> dict[str, float]:
    """Held-out unseen TOPIQ-FR-PIPAL + PSNR + static_bg_boil check during training."""
    if not val_seqs:
        return {}
    refiner.eval()
    btq, etq, bpsnr, epsnr, bboil, eboil = [], [], [], [], [], []
    for seq in val_seqs:
        seq = seq.unsqueeze(0).to(device)
        kf, orig_p = seq[:, 0], [seq[:, i] for i in range(1, 1 + HT_FRAME_DELAY)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dcvc.set_keyframe_rgb(kf)
            dec_out = dcvc.forward_chunk_train(orig_p, qp=28, reset_feature_memory=False)
            dec_p = [f.float().clamp(0.0, 1.0) for f in dec_out["x_hat_rgb"]]
            enh_p = refiner.refine_sequence(dec_p, kf, qp_norm=28.0 / 63.0, use_static_lock=True)
        prev_o, prev_d, prev_e = kf, kf, kf
        for idx, (o, d, e) in enumerate(zip(orig_p, dec_p, enh_p)):
            e = e.float().clamp(0.0, 1.0)
            bpsnr.append(float(-10.0 * torch.log10(((d - o) ** 2).mean().clamp(min=1e-10)).item()))
            epsnr.append(float(-10.0 * torch.log10(((e - o) ** 2).mean().clamp(min=1e-10)).item()))
            sm = ((o - prev_o).abs().amax(dim=1, keepdim=True) < 0.012).float()
            if float(sm.mean().item()) > 0.05:
                bboil.append(float(((d - prev_d).abs() * sm).sum().item() / sm.sum().clamp(min=1.0).item()))
                eboil.append(float(((e - prev_e).abs() * sm).sum().item() / sm.sum().clamp(min=1.0).item()))
            if topiq is not None and idx in (1, 4, 7):
                btq.append(float(topiq(d, o).item()))
                etq.append(float(topiq(e, o).item()))
            prev_o, prev_d, prev_e = o, d, e
    res = {
        "base_topiq": float(np.mean(btq)) if btq else 0.0,
        "enh_topiq": float(np.mean(etq)) if etq else 0.0,
        "base_psnr": float(np.mean(bpsnr)),
        "enh_psnr": float(np.mean(epsnr)),
        "base_boil": float(np.mean(bboil)) if bboil else 0.0,
        "enh_boil": float(np.mean(eboil)) if eboil else 0.0,
    }
    print(
        f"    [HeldOut Video Val qp=28] DCVC-UF TOPIQ={res['base_topiq']:.4f} PSNR={res['base_psnr']:.2f} boil={res['base_boil']:.4f} | "
        f"V5Refiner TOPIQ={res['enh_topiq']:.4f} ({res['enh_topiq']-res['base_topiq']:+.4f}) "
        f"PSNR={res['enh_psnr']:.2f} ({res['enh_psnr']-res['base_psnr']:+.2f}) "
        f"boil={res['enh_boil']:.4f} ({res['enh_boil']-res['base_boil']:+.4f})",
        flush=True,
    )
    refiner.train()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--epoch-size", type=int, default=4800)
    ap.add_argument("--max-hours", type=float, default=14.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lpips-weight", type=float, default=0.60)
    ap.add_argument("--cvvdp-weight", type=float, default=0.45)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--out-ckpt", type=Path, default=OUT_CKPT)
    ap.add_argument("--non-recursive", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    clips_7f, clips_3f, _, _ = prepare_video_corpus(scaled_vid=True, crop=args.crop)
    c7, c3 = list(clips_7f), list(clips_3f)
    if not (c7 or c3):
        raise RuntimeError("No cached open-world video clips returned by prepare_video_corpus()")
    # Hold out deterministic 12-clip validation slice (6 real 7-frame everyday/screen clips + 6 Vimeo triplets)
    val_clips = (c7[-6:] if len(c7) > 32 else []) + (c3[-6:] if len(c3) > 32 else [])
    train_clips = (c7[:-6] if len(c7) > 32 else c7) + (c3[:-6] if len(c3) > 32 else c3)
    ds = EverydayVideo9FrameDataset(train_clips, crop_size=args.crop, epoch_size=args.epoch_size)
    val_ds = EverydayVideo9FrameDataset(val_clips, crop_size=args.crop, epoch_size=len(val_clips)) if val_clips else None
    val_seqs = [val_ds[i] for i in range(min(8, len(val_ds)))] if val_ds is not None else []
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    dcvc = _load_frozen_dcvc(device)
    img_kf = None
    kf_ckpt = Path("/content/omnicodec/models/omni_image_v4_dcvc.pt")
    if args.non_recursive and kf_ckpt.exists():
        from omnicodec.neural.image_dcvc_uf import OmniImageV4Codec

        img_kf = OmniImageV4Codec.from_checkpoint(kf_ckpt, device=device, load_encoder_vlm=False).eval()
        for p in img_kf.parameters():
            p.requires_grad_(False)
        print(f">>> Realistic compressed-keyframe training ENABLED via {kf_ckpt.name}", flush=True)
    cfg = {"base_ch": 96, "non_recursive": bool(args.non_recursive)}
    refiner = TemporalStaticLockRefinerV5(**cfg).to(device)
    out_ckpt = args.out_ckpt
    start_ep, best_l = 0, 1e9
    if out_ckpt.exists():
        ck = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        refiner.load_state_dict(ck["state_dict"])
        start_ep, best_l = int(ck.get("epoch", 0)), float(ck.get("best_loss", 1e9))
    elif args.init_ckpt is not None and args.init_ckpt.exists():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        refiner.load_state_dict(ck["state_dict"])
        print(f">>> Initialized Stage-2 Video Refiner weights from {args.init_ckpt} (ep={ck.get('epoch')})", flush=True)

    loss_fn = ForensicVideoLoss(device, lpips_w=args.lpips_weight, cvvdp_w=args.cvvdp_weight)
    topiq = None
    try:
        import pyiqa

        topiq = pyiqa.create_metric("topiq_fr-pipal", device=device).eval()
    except Exception:
        pass
    opt = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - start_ep), eta_min=1e-5)
    guard = BudgetGuard(max_hours=args.max_hours, name="video_v5_refiner")

    for ep in range(start_ep + 1, args.epochs + 1):
        stop, reason = guard.should_stop()
        if stop:
            print(f">>> Stopping OmniVideo-V5 cleanly: {reason}", flush=True)
            break
        refiner.train()
        t0, acc = time.perf_counter(), {"tot": 0.0, "boil": 0.0, "halo": 0.0, "lp": 0.0, "cv": 0.0, "n": 0}
        for step, seq in enumerate(dl):
            seq = seq.to(device, non_blocking=True)
            kf_orig, orig_p = seq[:, 0], [seq[:, i] for i in range(1, 1 + HT_FRAME_DELAY)]
            qp = random.randint(14, 46)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if img_kf is not None:
                    kf_qp = torch.full((kf_orig.shape[0],), random.randint(36, 56), device=device, dtype=torch.long)
                    kf = img_kf.forward_train(kf_orig, qp=kf_qp)["x_hat"].float().clamp(0.0, 1.0)
                else:
                    kf = kf_orig
                dcvc.set_keyframe_rgb(kf)
                dec_out = dcvc.forward_chunk_train(orig_p, qp=qp, reset_feature_memory=False)
            dec_p = [f.float().clamp(0.0, 1.0) for f in dec_out["x_hat_rgb"]]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enh_p = refiner.refine_sequence(dec_p, kf, qp_norm=qp / 63.0, use_static_lock=(step % 8 != 0))
                out = loss_fn([f.float() for f in enh_p], [f.float() for f in orig_p], kf_orig.float())
                loss = out["total"]
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
            opt.step()
            acc["tot"] += float(loss.item())
            acc["boil"] += float(out["boil"].item())
            acc["halo"] += float(out["halo"].item())
            acc["lp"] += float(out["lp"].item())
            acc["cv"] += float(out["cv"].item())
            acc["n"] += 1
            if (step + 1) % 300 == 0:
                n = acc["n"]
                print(
                    f"    [VidV5 Ep {ep:02d} step {step+1}/{len(dl)}] loss={acc['tot']/n:.4f} "
                    f"boil={acc['boil']/n:.5f} halo={acc['halo']/n:.5f} LP={acc['lp']/n:.4f} cv={acc['cv']/n:.4f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
        sched.step()
        n = max(acc["n"], 1)
        al = acc["tot"] / n
        print(f"  [VidV5 Ep {ep:02d}/{args.epochs}] loss={al:.4f} boil={acc['boil']/n:.5f} halo={acc['halo']/n:.5f} LP={acc['lp']/n:.4f} cv={acc['cv']/n:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
        val_m = _eval_video_val(dcvc, refiner, val_seqs, topiq, device) if (ep == 1 or ep % 3 == 0 or ep == args.epochs) else {}
        STATUS_JSON.write_text(json.dumps({"epoch": ep, "total_epochs": args.epochs, "loss": al, "boil": acc["boil"] / n, "halo": acc["halo"] / n, "lp": acc["lp"] / n, "cv": acc["cv"] / n, "val": val_m, "ts": time.time()}))
        if al < best_l or ep % 2 == 0 or ep == args.epochs:
            is_best = al < best_l
            best_l = min(best_l, al)
            payload = {"cfg": cfg, "state_dict": refiner.state_dict(), "epoch": ep, "best_loss": best_l, "val": val_m}
            torch.save(payload, out_ckpt)
            if is_best:
                torch.save(payload, out_ckpt.with_suffix(".best.pt"))
            if is_best or ep % 5 == 0 or ep == args.epochs:
                _sync_hf_checkpoint(out_ckpt)
    print(">>> OmniVideo-V5 REFINER TRAINING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
