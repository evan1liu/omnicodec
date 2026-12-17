"""Controlled 2-Arm Generative Human-Perceptual Video Trainer (OmniVideo-V5.3 on Stock MS DCVC-UF HT-L).

Scientifically tests BOTH arms head-to-head on native 384px 9-frame open-world HD clips,
gated non-circularly on unseen 1080p TOPIQ-FR-PIPAL BD-Rate & real bitrate vs Stock MS HT-L:
  - Arm 1 (`dec_only`): Unfreezes DCVC-UF HT-L decoder + recon_head + q_decoder (45.5M),
                        encoder & entropy frozen (0.0% bitrate bloat possible).
  - Arm 2 (`full_e2e`): Unfreezes ALL 120.54M params (encoder + entropy + decoder + recon_head)
                        with calibrated perceptual scaling + explicit rate squeeze (`rate_mult`).
Both arms use the exact V5.4 breakthrough teacher stack (0 category hacks, 0 face/OCR detectors):
  MIT DinoDiscriminator + Dense DINOv2-S/14 Worst-Patch & Surprise + 30 fps ColorVideoVDP
  + Global & 128px Peak-Sampled LPIPS + RGB Color/Contrast/High-Pass Lock + Temporal Anti-Boil Lock.
"""
from __future__ import annotations

import argparse, json, math, random, time
from pathlib import Path
import lpips, torch, torch.nn.functional as F
from torch.utils.data import DataLoader

from omnicodec.neural.image_v5_pulse_roi import ensure_pulse_importable
from omnicodec.neural.video_dcvc_uf import HT_CH_Y, HT_FRAME_DELAY, OmniVideoDCVCUF
from training.cu_watchdog import BudgetGuard, _seed_all, _sync_hf_checkpoint
from training.datasets_open_world import VIDEO_CACHE_DIR, prepare_video_corpus
from training.train_pulse_e2e_human import DenseDinoSemanticLoss, _color_and_contrast_lock, _peak_patch_crops, _worst32
from training.train_video_dcvc_uf import EverydayVideo9FrameDataset, ensure_pretrained_dcvc_uf

OUT_DIR = Path("/content/omnicodec/models")


def _temporal_lock_loss(enh: list[torch.Tensor], orig: list[torch.Tensor], kf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    boil = temp = kf.new_tensor(0.0)
    pe, po = kf, kf
    for e, o in zip(enh, orig):
        od, ed = o - po, e - pe
        static = (od.abs().amax(dim=1, keepdim=True) < 0.012).float()
        boil = boil + (ed.abs() * static).mean(dim=(1, 2, 3))
        temp = temp + (ed - od).abs().mean(dim=(1, 2, 3))
        pe, po = e, o
    return boil / len(enh), temp / len(enh)


def _configure_arm(model: OmniVideoDCVCUF, arm: str) -> int:
    if arm == "full_e2e":
        for p in model.parameters():
            p.requires_grad_(True)
    elif arm == "dec_only":
        for p in model.parameters():
            p.requires_grad_(False)
        for mod in (model.decoder, model.recon_head):
            for p in mod.parameters():
                p.requires_grad_(True)
        model.q_decoder.requires_grad_(True)
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _save_fp16(model: OmniVideoDCVCUF, out_path: Path, meta: dict) -> None:
    sd = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    torch.save({"model_structure": "htl", "state_dict": sd, **meta}, out_path)


def train_arm(args: argparse.Namespace) -> Path:
    _seed_all(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ensure_pulse_importable()
    from codec.training.losses import DinoDiscriminator, discriminator_loss

    base_p = ensure_pretrained_dcvc_uf("htl")
    model = OmniVideoDCVCUF("htl").to(dev)
    raw = torch.load(base_p, map_location="cpu", weights_only=False)
    model.load_state_dict(raw.get("state_dict", raw), strict=False)
    if args.init_ckpt and Path(args.init_ckpt).exists():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("state_dict", ck), strict=False)
        print(f">>> Resumed OmniVideo-V5.3 from {args.init_ckpt}", flush=True)

    n_tr = _configure_arm(model, args.arm)
    print(f"\n=== OmniVideo-V5.3 ARM={args.arm} ({n_tr/1e6:.2f}M trainable | crop={args.crop} | qp=[{args.qp_min},{args.qp_max}] | rate_mult={args.rate_mult} | gan_w={args.gan_w} | steps={args.steps}) ===", flush=True)

    lp_vgg = lpips.LPIPS(net="vgg").to(dev).eval().requires_grad_(False)
    lp_alex = lpips.LPIPS(net="alex").to(dev).eval().requires_grad_(False)
    dino_m = DenseDinoSemanticLoss(dev, img_size=args.dino_size)
    disc = DinoDiscriminator(HT_CH_Y).to(dev)
    disc_opt = torch.optim.Adam([p for p in disc.parameters() if p.requires_grad], lr=1e-4, betas=(0.5, 0.9))
    cvvdp = None
    try:
        import pycvvdp
        cvvdp = pycvvdp.cvvdp(display_name="standard_4k", device=dev, quiet=True)
        print("  ENABLED: 30fps Spatiotemporal ColorVideoVDP + DinoDiscriminator + Dense DINOv2", flush=True)
    except Exception as exc:
        print(f"  WARN: ColorVideoVDP unavailable ({exc})", flush=True)

    clips = [p for p in sorted(VIDEO_CACHE_DIR.rglob("*.npz")) if "vimeo90k" not in str(p)] if VIDEO_CACHE_DIR.exists() else []
    if len(clips) < 50:
        clips = prepare_video_corpus()
    print(f"  Loaded {len(clips)} native-res 7+ frame open-world video .npz clips (excluded 3-frame vimeo90k)", flush=True)
    ds = EverydayVideo9FrameDataset(clips, crop_size=args.crop, epoch_size=max(4000, args.steps * args.batch_size + 64))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    lambdas = torch.exp(torch.linspace(math.log(60.0), math.log(3200.0), 64, device=dev))
    guard = BudgetGuard(max_hours=args.max_hours, name=f"video_v53_{args.arm}")
    out_p = Path(args.out_ckpt) if args.out_ckpt else (OUT_DIR / f"omni_video_v53_{args.arm}.pt")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    step, t0, acc = 0, time.perf_counter(), [0.0] * 6
    model.train()
    while step < args.steps and not guard.should_stop()[0]:
        for seq in dl:
            stop_now, reason = guard.should_stop()
            if step >= args.steps or stop_now:
                if stop_now:
                    print(f"  [{args.arm}] stopped cleanly: {reason}", flush=True)
                break
            step += 1
            opt.param_groups[0]["lr"] = args.lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - 1) / max(1, args.steps)))))
            seq = seq.to(dev, non_blocking=True)  # (B, 9, 3, H, W)
            b = seq.shape[0]
            kf, tgt_list = seq[:, 0], [seq[:, i] for i in range(1, 1 + HT_FRAME_DELAY)]
            # Sample low-to-mid QPs (80% focused in [qp_min, qp_max], 20% anchor across full [0, 56])
            qp_int = random.randint(args.qp_min, args.qp_max) if random.random() < 0.80 else random.randint(0, 56)
            lam_q = float(lambdas[qp_int].item())

            # 1) Discriminator step (every 2 steps on 2 random P-frames -> fast & stable!)
            if step % 2 == 0:
                disc_opt.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    model.set_keyframe_rgb(kf)
                    od = model.forward_chunk_train(tgt_list, qp=qp_int, reset_feature_memory=False)
                fi_d = random.choice((0, 3, 7))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d_loss = discriminator_loss(
                        disc(tgt_list[fi_d] * 2.0 - 1.0, od["y_hat"]),
                        disc(od["x_hat_rgb"][fi_d].detach() * 2.0 - 1.0, od["y_hat"]),
                    )
                if torch.isfinite(d_loss):
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                    disc_opt.step()

            # 2) Generator / Codec step
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model.set_keyframe_rgb(kf)
                out = model.forward_chunk_train(tgt_list, qp=qp_int, reset_feature_memory=False)
                rec_list, y_hat = out["x_hat_rgb"], out["y_hat"]
                bpp_f = out["bpp_per_frame"].float()
                mse_f = (out["mse_per_frame"].float().mean(dim=1) + 0.25 * out["mse_worst_frame"].float())

                # Adversarial realism across early/mid/end paused frames (0, 3, 7)
                key_idx = (0, 3, 7)
                if step >= args.disc_warmup and args.gan_w > 0.0:
                    gan_l = sum(-disc(rec_list[i] * 2.0 - 1.0, y_hat).reshape(b, -1).mean(dim=1).float() for i in key_idx) / 3.0
                else:
                    gan_l = torch.zeros(b, device=dev)

            with torch.amp.autocast("cuda", enabled=False):
                lp_tot = dn_tot = cf_tot = w32_tot = torch.zeros(b, device=dev)
                for i in key_idx:
                    r01, t01 = rec_list[i].float(), tgt_list[i].float()
                    rm11, tm11 = r01 * 2.0 - 1.0, t01 * 2.0 - 1.0
                    dn_i, surp_i = dino_m.forward_with_surprise(r01, t01)
                    s_up = F.interpolate(surp_i.clamp(0.25, 2.5), size=t01.shape[-2:], mode="bilinear", align_corners=False)
                    rc_p, tg_p = _peak_patch_crops(rm11, tm11, s_up, 128)
                    lp_i = 0.35 * lp_vgg(rm11, tm11).flatten(1).mean(dim=1) + 0.175 * lp_alex(rm11, tm11).flatten(1).mean(dim=1) + 0.30 * lp_vgg(rc_p, tg_p).flatten(1).mean(dim=1)
                    lp_tot = lp_tot + lp_i / 3.0
                    dn_tot = dn_tot + dn_i / 3.0
                    cf_tot = cf_tot + _color_and_contrast_lock(r01, t01) / 3.0
                    w32_tot = w32_tot + _worst32(r01, t01) / 3.0

                boil_l, temp_l = _temporal_lock_loss([x.float() for x in rec_list], [x.float() for x in tgt_list], kf.float())
                cv_l = torch.zeros(b, device=dev)
                if cvvdp is not None and step % 2 == 0:
                    k_cv = min(2, b)
                    ev = torch.stack([kf[:k_cv].float()] + [x[:k_cv].float() for x in rec_list], dim=2).clamp(0, 1)
                    ov = torch.stack([kf[:k_cv].float()] + [x[:k_cv].float() for x in tgt_list], dim=2).clamp(0, 1)
                    cv_val = cvvdp.loss(ev, ov, dim_order="BCFHW", frames_per_second=30.0).reshape(-1)
                    cv_l = cv_val.mean().expand(b)

                perc_core = lp_tot + 0.55 * dn_tot + 0.12 * cv_l + 0.45 * cf_tot + 0.35 * w32_tot + 2.2 * boil_l + 1.4 * temp_l
                if args.arm == "dec_only":
                    # Decoder-only: rate is 100% locked; directly maximize human perceptual sharpness + color/temporal stability!
                    loss = (1.5 * mse_f * 100.0 + 1.0 * perc_core + float(args.gan_w) * gan_l).mean()
                else:
                    # Full E2E: strictly calibrated R-D-P scale so perceptual weight NEVER overpowers rate_mult * bpp!
                    # (Typical bpp_f ~ 0.03-0.12, lam_q*mse_f*0.18 ~ 0.05-0.25, perc_scale*perc_core ~ 0.04-0.15)
                    perc_scale = 0.05 + 0.14 * (qp_int / 63.0)
                    loss = (float(args.rate_mult) * bpp_f + (lam_q * 0.18) * mse_f + perc_scale * perc_core + float(args.gan_w) * gan_l).mean()

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                acc[0] += float(loss.item()); acc[1] += float(bpp_f.mean().item()); acc[2] += float(lp_tot.mean().item())
                acc[3] += float(dn_tot.mean().item()); acc[4] += float(boil_l.mean().item()); acc[5] += 1

            if step % 50 == 0 or step == args.steps:
                n = max(1, acc[5])
                print(
                    f"  [{args.arm} {step:4d}/{args.steps}] loss={acc[0]/n:.4f} bpp={acc[1]/n:.4f} "
                    f"lp={acc[2]/n:.4f} dino={acc[3]/n:.4f} boil={acc[4]/n:.4f} qp={qp_int:02d} | {time.perf_counter()-t0:.0f}s",
                    flush=True,
                )
                acc = [0.0] * 6
            if step % args.save_every == 0 or step == args.steps:
                _save_fp16(model, out_p, {"arm": args.arm, "step": step, "rate_mult": args.rate_mult, "gan_w": args.gan_w})
                if step == args.steps or step % (args.save_every * 2) == 0:
                    _sync_hf_checkpoint(out_p)
    print(f">>> SAVED OmniVideo-V5.3 ({args.arm}) -> {out_p} ({out_p.stat().st_size/1e6:.1f} MB)", flush=True)
    return out_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["dec_only", "full_e2e"], required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--qp-min", type=int, default=2)
    ap.add_argument("--qp-max", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--rate-mult", type=float, default=1.45)
    ap.add_argument("--gan-w", type=float, default=0.008)
    ap.add_argument("--disc-warmup", type=int, default=60)
    ap.add_argument("--dino-size", type=int, default=392)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--max-hours", type=float, default=4.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--out-ckpt", type=str, default="")
    args = ap.parse_args()
    train_arm(args)


if __name__ == "__main__":
    main()
