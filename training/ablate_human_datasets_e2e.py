"""Controlled End-to-End Human-Dataset Compression Ablation (Bitter-Lesson Compliant).

Tests whether real human datasets (`DeepGazeIII` MIT1003/SALICON eye-tracking + differentiable
`ColorVideoVDP` human JND psychophysics) squeeze SMALLER real `.omni` files at EQUAL unseen
`TOPIQ-FR-PIPAL` quality when encoder, entropy model, quantizer, and decoder all adapt end-to-end.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim
from omnicodec.neural.image_dcvc_uf import OmniImageV4Codec, find_dcvc_intra_base_checkpoint
from training.cu_watchdog import BudgetGuard
from training.datasets_open_world import RandomCropPhotoDataset, _edge_grad, ensure_open_world_datasets
from training.train_image_v4_dcvc import _oklab_color_loss, _qp_lambda_scale
from training.train_image_v5_pulse import _sync_hf_checkpoint

OUT_DIR = Path("/content/omnicodec/models")
REPORT_JSON = Path("/workspace/ablation_human_datasets_e2e.json")


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _bd_rate(r1: list[float], q1: list[float], r2: list[float], q2: list[float]) -> float | None:
    """Exact cubic BD-Rate (% bitrate change of curve 2 vs curve 1 at equal quality; negative = smaller!)."""
    p1, p2 = sorted(zip(q1, r1)), sorted(zip(q2, r2))
    qa, ra = np.array([x[0] for x in p1], float), np.log(np.maximum(1e-6, [x[1] for x in p1]))
    qb, rb = np.array([x[0] for x in p2], float), np.log(np.maximum(1e-6, [x[1] for x in p2]))
    lo, hi = max(float(qa.min()), float(qb.min())), min(float(qa.max()), float(qb.max()))
    if hi <= lo + 1e-6 or len(qa) < 4 or len(qb) < 4:
        return None
    deg = min(3, len(qa) - 1, len(qb) - 1)
    i1, i2 = np.polyint(np.polyfit(qa, ra, deg)), np.polyint(np.polyfit(qb, rb, deg))
    diff = ((np.polyval(i2, hi) - np.polyval(i2, lo)) - (np.polyval(i1, hi) - np.polyval(i1, lo))) / (hi - lo)
    return float((math.exp(diff) - 1.0) * 100.0)


@torch.no_grad()
def evaluate_rd_curve(
    codec: OmniImageV4Codec, val_paths: list[Path], topiq_fn: Any, cv_std: Any, device: torch.device,
    qualities: tuple[int, ...] = (15, 25, 35, 50, 68), max_images: int = 24,
) -> list[dict[str, float]]:
    codec.eval()
    codec.dmci.invalidate_caches()
    imgs = []
    for p in val_paths[:max_images]:
        with Image.open(p) as raw:
            im = raw.convert("RGB")
        if max(im.size) > 1024:
            sc = 1024.0 / float(max(im.size))
            im = im.resize((max(64, int(im.width * sc)), max(64, int(im.height * sc))), Image.Resampling.LANCZOS)
        imgs.append((im, torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)))

    curve: list[dict[str, float]] = []
    for q in qualities:
        bpps, kbs, topiqs, jods, psnrs, ssims, lps = [], [], [], [], [], [], []
        for im, x in imgs:
            bs, meta = codec.compress_tensor(x, quality=q, use_res8=False, fixed_gain_one=True)
            rec_t = codec.decompress_tensor(bs)[0].detach().cpu().clamp(0.0, 1.0)
            rec_im = Image.fromarray((rec_t.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
            bpps.append(float(meta["bpp"]))
            kbs.append(len(bs) / 1024.0)
            psnrs.append(float(compute_psnr(im, rec_im)))
            ssims.append(float(compute_ssim(im, rec_im, max_side=768)))
            lps.append(float(compute_lpips(im, rec_im, max_side=512)))
            t_ref, t_rec = x.to(device), rec_t.unsqueeze(0).to(device)
            try:
                topiqs.append(float(topiq_fn(t_rec, t_ref).mean().item()))
            except Exception:
                pass
            if cv_std is not None:
                try:
                    j, _ = cv_std.predict(t_rec, t_ref, dim_order="BCHW")
                    jods.append(float(j))
                except Exception:
                    pass
        pt = {
            "quality": q, "bpp": round(float(np.mean(bpps)), 5), "kb": round(float(np.mean(kbs)), 2),
            "topiq_unseen": round(float(np.mean(topiqs)), 5) if topiqs else 0.0,
            "cvvdp_jod": round(float(np.mean(jods)), 4) if jods else 0.0,
            "psnr_db": round(float(np.mean(psnrs)), 3), "ssim": round(float(np.mean(ssims)), 4),
            "lpips": round(float(np.mean(lps)), 4),
        }
        curve.append(pt)
        print(f"    [Q={q:2d}] bpp={pt['bpp']:.4f} ({pt['kb']:5.1f}KB) | UNSEEN TOPIQ={pt['topiq_unseen']:.4f} | JOD={pt['cvvdp_jod']:.3f} | PSNR={pt['psnr_db']:.2f}dB | LPIPS={pt['lpips']:.4f}", flush=True)
    return curve


def run_arm(
    arm: str, use_human: bool, full_train: list[Path], kodak_val: list[Path], topiq_fn: Any, cv_std: Any,
    device: torch.device, *, steps: int, batch_size: int, crop_size: int, lr: float, lam: float, seed: int, max_hours: float,
) -> tuple[Path, list[dict[str, float]]]:
    print(f"\n=== ARM {arm} (human_datasets={use_human}, steps={steps}) ===", flush=True)
    _seed_all(seed)
    base_p = find_dcvc_intra_base_checkpoint()
    assert base_p is not None, "Missing models/base_weights/cvpr2026_image.pth.tar"
    codec = OmniImageV4Codec.from_checkpoint(base_p, device=device, load_encoder_vlm=False)
    for p in codec.parameters():
        p.requires_grad_(False)
    dmci_params = list(codec.dmci.parameters())
    for p in dmci_params:
        p.requires_grad_(True)
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    gaze_model = cv_train = None
    if use_human:
        import deepgaze_pytorch, pycvvdp
        gaze_model = deepgaze_pytorch.DeepGazeIII(pretrained=True).to(device).eval()
        for p in gaze_model.parameters():
            p.requires_grad_(False)
        cv_train = pycvvdp.cvvdp(display_name="standard_4k", device=device, quiet=True)
        try:
            cv_train.display_geometry.ppd = 30.0
        except Exception:
            pass

    ds = RandomCropPhotoDataset(full_train, crop_size=crop_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(dmci_params, lr=lr, weight_decay=1e-5)
    guard = BudgetGuard(max_hours=max_hours, name=f"human_ablation_{arm}")
    codec.train()
    step, t0, acc = 0, time.perf_counter(), [0.0, 0.0, 0.0, 0]

    while step < steps and not guard.should_stop()[0]:
        for x in loader:
            stop_now, stop_reason = guard.should_stop()
            if step >= steps or stop_now:
                if stop_now:
                    print(f"  [Arm {arm}] stopped cleanly: {stop_reason}", flush=True)
                break
            step += 1
            opt.param_groups[0]["lr"] = lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - 1) / max(1.0, steps)))))
            x = x.to(device, non_blocking=True)
            b = x.shape[0]
            qp = torch.full((b,), random.randint(16, 52), device=device, dtype=torch.long)
            w_qp = _qp_lambda_scale(qp)[0].clamp(0.20, 2.8)

            gaze_w = None
            if gaze_model is not None:
                with torch.no_grad():
                    x255 = F.interpolate(x * 255.0, size=(256, 256), mode="bilinear", align_corners=False)
                    cb = torch.zeros((b, 256, 256), device=device)
                    c128 = torch.full((b, 4), 128.0, device=device)
                    pg = torch.exp(gaze_model(x255, cb, c128, c128))
                    pn = pg / pg.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
                    rw = (0.55 + 0.45 * pn).clamp(0.55, 2.20)
                    rw = rw / rw.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
                    gaze_w = F.interpolate(rw, size=x.shape[-2:], mode="bilinear", align_corners=False)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = codec.forward_train(x, qp=qp, enable_res8=False, fixed_gain_one=True)
                x_hat, x_f, bpp = out["x_hat"].float(), x.float(), out["bpp_16"].mean()
                pix = torch.sqrt((x_f - x_hat) ** 2 + 1e-6)
                loss_pix = (pix * gaze_w).mean() if gaze_w is not None else pix.mean()
                gxa, gya = _edge_grad(x_f)
                gxb, gyb = _edge_grad(x_hat)
                loss_edge = (gxa - gxb).abs().mean() + (gya - gyb).abs().mean()
                df = x_hat - x_f
                loss_dc = df.mean(dim=(2, 3)).abs().mean() + F.avg_pool2d(df, 32, 16).abs().mean()
                with torch.amp.autocast("cuda", enabled=False):
                    loss_ok = _oklab_color_loss(x_hat, x_f)
                    loss_lp = lpips_fn(x_hat[:4] * 2.0 - 1.0, x_f[:4] * 2.0 - 1.0).mean()
                    loss_cv = x_f.new_tensor(0.0)
                    if cv_train is not None and step % 2 == 0:
                        c0, c1 = random.randint(0, max(0, x_f.shape[-2] - 256)), random.randint(0, max(0, x_f.shape[-1] - 256))
                        loss_cv = cv_train.loss(x_hat[:4, :, c0 : c0 + 256, c1 : c1 + 256], x_f[:4, :, c0 : c0 + 256, c1 : c1 + 256], dim_order="BCHW").mean()
                loss = (16.0 * loss_pix + 6.0 * loss_edge + 12.0 * loss_ok + 18.0 * loss_dc + 1.6 * loss_lp + (2.2 * loss_cv if use_human else 0.0)) * w_qp + lam * bpp
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dmci_params, 1.5)
            opt.step()
            acc[0] += float(loss.item()); acc[1] += float(bpp.item()); acc[2] += float(loss_cv.item()); acc[3] += 1
            if step % 300 == 0 or step == steps:
                print(f"  [Arm {arm} {step:4d}/{steps}] loss={acc[0]/acc[3]:.3f} bpp={acc[1]/acc[3]:.4f} cv={acc[2]/acc[3]:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
                acc = [0.0, 0.0, 0.0, 0]

    ckpt = OUT_DIR / f"omni_image_v4_ablation_{arm.lower()}.pt"
    codec.save_checkpoint(ckpt, extra_meta={"arm": arm, "use_human_datasets": use_human, "steps": step})
    _sync_hf_checkpoint(ckpt)
    curve = evaluate_rd_curve(codec, kodak_val, topiq_fn, cv_std, device)
    return ckpt, curve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--crop-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--lambda-rate", type=float, default=2.60)
    ap.add_argument("--max-hours-per-arm", type=float, default=2.2)
    args = ap.parse_args()

    import pycvvdp, pyiqa
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    full_train, kodak_val, _, _ = ensure_open_world_datasets()
    topiq_fn = pyiqa.create_metric("topiq_fr-pipal", device=device)
    cv_std = pycvvdp.cvvdp(display_name="standard_4k", device=device, quiet=True)

    print("\n=== BASELINE: Stock Microsoft CVPR 2026 DCVC-UF-Intra ===", flush=True)
    base_p = find_dcvc_intra_base_checkpoint()
    assert base_p is not None
    base_codec = OmniImageV4Codec.from_checkpoint(base_p, device=device, load_encoder_vlm=False)
    curve_base = evaluate_rd_curve(base_codec, kodak_val, topiq_fn, cv_std, device)
    del base_codec; torch.cuda.empty_cache()

    ckpt_a, curve_a = run_arm("A_no_human", False, full_train, kodak_val, topiq_fn, cv_std, device, steps=args.steps, batch_size=args.batch_size, crop_size=args.crop_size, lr=args.lr, lam=args.lambda_rate, seed=2026, max_hours=args.max_hours_per_arm)
    torch.cuda.empty_cache()
    ckpt_b, curve_b = run_arm("B_with_human", True, full_train, kodak_val, topiq_fn, cv_std, device, steps=args.steps, batch_size=args.batch_size, crop_size=args.crop_size, lr=args.lr, lam=args.lambda_rate, seed=2026, max_hours=args.max_hours_per_arm)

    bdr = {
        "B_with_human_vs_A_no_human_on_UNSEEN_TOPIQ": _bd_rate([x["bpp"] for x in curve_a], [x["topiq_unseen"] for x in curve_a], [x["bpp"] for x in curve_b], [x["topiq_unseen"] for x in curve_b]),
        "B_with_human_vs_Stock_MSFT_on_UNSEEN_TOPIQ": _bd_rate([x["bpp"] for x in curve_base], [x["topiq_unseen"] for x in curve_base], [x["bpp"] for x in curve_b], [x["topiq_unseen"] for x in curve_b]),
        "A_no_human_vs_Stock_MSFT_on_UNSEEN_TOPIQ": _bd_rate([x["bpp"] for x in curve_base], [x["topiq_unseen"] for x in curve_base], [x["bpp"] for x in curve_a], [x["topiq_unseen"] for x in curve_a]),
        "B_with_human_vs_A_no_human_on_LPIPS": _bd_rate([x["bpp"] for x in curve_a], [-x["lpips"] for x in curve_a], [x["bpp"] for x in curve_b], [-x["lpips"] for x in curve_b]),
    }
    report = {"steps_per_arm": args.steps, "lambda_rate": args.lambda_rate, "ckpt_a": str(ckpt_a), "ckpt_b": str(ckpt_b), "curve_stock_msft": curve_base, "curve_arm_a_no_human": curve_a, "curve_arm_b_with_human": curve_b, "bd_rate_pct": {k: (None if v is None else round(v, 2)) for k, v in bdr.items()}}
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== FINAL HUMAN-DATASET ABLATION BD-RATE (%) ===", flush=True)
    print(json.dumps(report["bd_rate_pct"], indent=2), flush=True)


if __name__ == "__main__":
    main()
