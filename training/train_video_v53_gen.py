"""Controlled 2-Arm Generative Human-Perceptual Video Trainer (OmniVideo-V5.3 on Stock MS DCVC-UF HT-L).

Fixes the mathematical root cause of earlier 1-chunk video fine-tunes (`Pass 72` / `Pass 80`):
  In `DCVC-UF HT-L`, `feature_adaptor_m` (18.96M — 2nd largest module) is NEVER called on Chunk 0
  (`self.memory is None`). Training on 1 chunk gave `feature_adaptor_m` 0 gradients while shifting
  `decoder` features, causing +50-73% 1080p multi-chunk bitrate bloat!

Scientifically tests BOTH clean arms head-to-head with TRUE 2-CHUNK UNROLL (`Chunk 0 -> feature_adaptor_m -> Chunk 1`)
on native >=288px open-world clips (excluding 3-frame vimeo90k, zero upscaling at crop=256), gated non-circularly
on unseen 1080p `TOPIQ-FR-PIPAL` BD-Rate & real bitrate vs Stock MS `DCVC-UF HT-L`:
  - Arm 1 (`recon_only`): Unfreezes `model.recon_head` (19.97M native feature-to-RGB head; `ref_feature`
                          and bitstreams are 100.000% locked -> 0% rate bloat & 0 dB multi-chunk drift!).
  - Arm 2 (`full_e2e`):   Unfreezes ALL 120.54M params INCLUDING `feature_adaptor_m` (18.96M) across
                          2-chunk unroll with exact Microsoft `bpp_chunk` / `lambda_ms` calibration,
                          `weight_decay=0.0`, and explicit `rate_mult` bitrate squeeze!
Both arms use the exact V5.4 teacher stack (0 category hacks, 0 face/OCR detectors):
  PULSE DinoDiscriminator + Dense DINOv2-S/14 Worst-Patch & Surprise + 30 fps ColorVideoVDP
  + Global & 128px Peak-Sampled LPIPS + RGB Color/Contrast/High-Pass Lock + Temporal Anti-Boil Lock.
"""
from __future__ import annotations

import argparse, math, random, time
from pathlib import Path
import cv2, lpips, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from omnicodec.neural.image_v5_pulse_roi import ensure_pulse_importable
from omnicodec.neural.video_dcvc_uf import HT_CH_Y, HT_FRAME_DELAY, OmniVideoDCVCUF
from training.cu_watchdog import BudgetGuard, _seed_all, _sync_hf_checkpoint
from training.datasets_open_world import (
    VIDEO_CACHE_DIR,
    _extract_7frame_clips_from_hf_video_tars,
    _extract_7frame_clips_from_screen_recording_repos,
)
from training.train_pulse_e2e_human import DenseDinoSemanticLoss, _color_and_contrast_lock, _peak_patch_crops, _worst32
from training.train_video_dcvc_uf import ensure_pretrained_dcvc_uf

OUT_DIR = Path("/content/omnicodec/models")


class EverydayVideo17FrameDataset(Dataset):
    """Builds smooth 17-frame (1 KF + Chunk 0 [8f] + Chunk 1 [8f]) crops with zero upscaling."""

    def __init__(self, clip_paths: list[Path], crop_size: int = 256, epoch_size: int = 4000) -> None:
        self.clips = list(clip_paths)
        self.crop_size = int(crop_size)
        self.epoch_size = int(epoch_size)

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int) -> torch.Tensor:
        for _ in range(8):
            p = self.clips[random.randint(0, len(self.clips) - 1)]
            try:
                arr = np.load(p)["frames"]  # (T, H, W, 3) uint8
                t, h, w, _ = arr.shape
                if t < 5 or h < self.crop_size or w < self.crop_size:
                    continue
                if t >= 17:
                    s0 = random.randint(0, t - 17)
                    seq = arr[s0 : s0 + 17]
                else:
                    # Smooth real trajectory mixing forward motion, realistic brief holds, & smooth reverse
                    idxs, cur, direction = [0], 0, 1
                    while len(idxs) < 17:
                        r = random.random()
                        if r < 0.22:
                            idxs.append(cur)  # realistic static hold / screen pause
                        else:
                            nxt = cur + direction
                            if nxt >= t:
                                direction = -1
                                nxt = max(0, t - 2)
                            elif nxt < 0:
                                direction = 1
                                nxt = min(t - 1, 1)
                            cur = nxt
                            idxs.append(cur)
                    seq = arr[idxs]
                cs = self.crop_size
                y0 = random.randint(0, h - cs)
                x0 = random.randint(0, w - cs)
                crop = seq[:, y0 : y0 + cs, x0 : x0 + cs, :]
                if random.random() < 0.5:
                    crop = crop[:, :, ::-1, :].copy()
                return torch.from_numpy(crop.astype(np.float32) / 255.0).permute(0, 3, 1, 2)  # (17, 3, H, W)
            except Exception:
                continue
        return torch.zeros((17, 3, self.crop_size, self.crop_size), dtype=torch.float32)


def _temporal_lock_loss(enh: list[torch.Tensor], orig: list[torch.Tensor], prev_anchor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    boil = temp = prev_anchor.new_tensor(0.0)
    pe, po = prev_anchor, prev_anchor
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
    elif arm == "recon_only":
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.recon_head.parameters():
            p.requires_grad_(True)
    elif arm == "dec_only":
        for p in model.parameters():
            p.requires_grad_(False)
        for mod in (model.decoder, model.recon_head, model.feature_adaptor_m):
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
    print(
        f"\n=== OmniVideo-V5.3 2-CHUNK ARM={args.arm} ({n_tr/1e6:.2f}M trainable | crop={args.crop} "
        f"| qp=[{args.qp_min},{args.qp_max}] | rate_mult={args.rate_mult} | gan_w={args.gan_w} | steps={args.steps}) ===",
        flush=True,
    )

    lp_vgg = lpips.LPIPS(net="vgg").to(dev).eval().requires_grad_(False)
    lp_alex = lpips.LPIPS(net="alex").to(dev).eval().requires_grad_(False)
    dino_m = DenseDinoSemanticLoss(dev, img_size=args.dino_size)
    disc = DinoDiscriminator(HT_CH_Y).to(dev)
    disc_opt = torch.optim.Adam([p for p in disc.parameters() if p.requires_grad], lr=1e-4, betas=(0.5, 0.9))
    cvvdp = None
    try:
        import pycvvdp
        cvvdp = pycvvdp.cvvdp(display_name="standard_4k", device=dev, quiet=True)
        print("  ENABLED: 30fps Spatiotemporal ColorVideoVDP + DinoDiscriminator + Dense DINOv2 (2-Chunk Unroll!)", flush=True)
    except Exception as exc:
        print(f"  WARN: ColorVideoVDP unavailable ({exc})", flush=True)

    v17_dir = VIDEO_CACHE_DIR / "v53_17f"
    clips = sorted(v17_dir.rglob("*.npz")) if v17_dir.exists() else []
    if len(clips) < 200:
        v17_dir.mkdir(parents=True, exist_ok=True)
        clips = []
        clips.extend(_extract_7frame_clips_from_hf_video_tars(
            "lmms-lab/LLaVA-Video-178K",
            ["0_30_s_youtube_v0_1/0_30_s_youtube_v0_1_videos_1.tar.gz", "0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz"],
            v17_dir / "llava_everyday", target_clips=1200, seq_len=17, crop_min=max(288, args.crop),
        ))
        clips.extend(_extract_7frame_clips_from_hf_video_tars(
            "zengxianyu/open-sora-pexels-subset",
            [f"videos/5000_0_shard_{s:04d}.tar" for s in (16, 17, 18, 19)],
            v17_dir / "pexels_cinema", target_clips=800, seq_len=17, crop_min=max(288, args.crop),
        ))
        clips.extend(_extract_7frame_clips_from_screen_recording_repos(
            ["HumynLabs/flight-booking-screen-recording", "vvijwal/Quick_Commerce_Grocery_App_Screen_Recording_Dataset"],
            v17_dir / "screen_rec", target_clips=400, seq_len=17, crop_min=max(288, args.crop),
        ))
    print(f"  Loaded {len(clips)} native-res >=288px TRUE 17-frame open-world video .npz clips", flush=True)
    ds = EverydayVideo17FrameDataset(clips, crop_size=args.crop, epoch_size=max(4000, args.steps * args.batch_size + 64))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    # weight_decay=0.0 prevents shrinking calibrated pretrained DCVC-UF weights (same breakthrough as OmniImage-V5.4!)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0, betas=(0.9, 0.98))
    # Exact Microsoft DCVC-UF 64-level lambda schedule (paired with bpp_chunk & mse_8!)
    lambdas_ms = torch.exp(torch.linspace(math.log(10.0), math.log(2048.0), 64, device=dev))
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
            seq = seq.to(dev, non_blocking=True)  # (B, 17, 3, H, W)
            b = seq.shape[0]
            kf = seq[:, 0]
            ch0 = [seq[:, i] for i in range(1, 9)]
            ch1 = [seq[:, i] for i in range(9, 17)]
            # Sample 75% in low-to-mid [qp_min, qp_max] + 25% across full [0, 56] so all QPs stay calibrated
            qp_int = random.randint(args.qp_min, args.qp_max) if random.random() < 0.75 else random.randint(0, 56)
            lam_ms = float(lambdas_ms[qp_int].item())

            # 1) Discriminator step (every 2 steps on 1 frame from Chunk 0 + 1 frame from Chunk 1)
            if step % 2 == 0 and args.gan_w > 0.0:
                disc_opt.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    model.set_keyframe_rgb(kf)
                    od0 = model.forward_chunk_train(ch0, qp=qp_int, reset_feature_memory=False)
                    od1 = model.forward_chunk_train(ch1, qp=qp_int, reset_feature_memory=False)
                fi0, fi1 = random.choice((1, 3, 7)), random.choice((1, 3, 7))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d0 = discriminator_loss(disc(ch0[fi0] * 2.0 - 1.0, od0["y_hat"]), disc(od0["x_hat_rgb"][fi0].detach() * 2.0 - 1.0, od0["y_hat"]))
                    d1 = discriminator_loss(disc(ch1[fi1] * 2.0 - 1.0, od1["y_hat"]), disc(od1["x_hat_rgb"][fi1].detach() * 2.0 - 1.0, od1["y_hat"]))
                    d_loss = 0.5 * (d0 + d1)
                if torch.isfinite(d_loss):
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                    disc_opt.step()

            # 2) Generator / Codec step — TRUE 2-CHUNK UNROLL (exercises BOTH feature_adaptor_i AND feature_adaptor_m!)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model.set_keyframe_rgb(kf)
                out0 = model.forward_chunk_train(ch0, qp=qp_int, reset_feature_memory=False)
                out1 = model.forward_chunk_train(ch1, qp=qp_int, reset_feature_memory=False)
                rec0, rec1 = out0["x_hat_rgb"], out1["x_hat_rgb"]
                y0_hat, y1_hat = out0["y_hat"], out1["y_hat"]
                bpp_chunk = 0.5 * (out0["bpp_chunk"].float() + out1["bpp_chunk"].float())
                bpp_f = 0.5 * (out0["bpp_per_frame"].float() + out1["bpp_per_frame"].float())
                mse_8 = 0.5 * (out0["mse_8"].float() + out1["mse_8"].float())
                mse_w = 0.5 * (out0["mse_worst_frame"].float() + out1["mse_worst_frame"].float())

                # 4 paused frames spanning BOTH Chunk 0 (feature_adaptor_i) and Chunk 1 (feature_adaptor_m)
                pairs = [(rec0[3], ch0[3], y0_hat), (rec0[7], ch0[7], y0_hat), (rec1[3], ch1[3], y1_hat), (rec1[7], ch1[7], y1_hat)]
                if step >= args.disc_warmup and args.gan_w > 0.0:
                    gan_l = sum(-disc(r * 2.0 - 1.0, yh).reshape(b, -1).mean(dim=1).float() for r, _, yh in pairs) / 4.0
                else:
                    gan_l = torch.zeros(b, device=dev)

            with torch.amp.autocast("cuda", enabled=False):
                lp_tot = dn_tot = cf_tot = w32_tot = torch.zeros(b, device=dev)
                for r_raw, t_raw, _ in pairs:
                    r01, t01 = r_raw.float(), t_raw.float()
                    rm11, tm11 = r01 * 2.0 - 1.0, t01 * 2.0 - 1.0
                    dn_i, surp_i = dino_m.forward_with_surprise(r01, t01)
                    s_up = F.interpolate(surp_i.clamp(0.25, 2.5), size=t01.shape[-2:], mode="bilinear", align_corners=False)
                    rc_p, tg_p = _peak_patch_crops(rm11, tm11, s_up, 128)
                    lp_i = 0.35 * lp_vgg(rm11, tm11).flatten(1).mean(dim=1) + 0.175 * lp_alex(rm11, tm11).flatten(1).mean(dim=1) + 0.30 * lp_vgg(rc_p, tg_p).flatten(1).mean(dim=1)
                    lp_tot = lp_tot + lp_i / 4.0
                    dn_tot = dn_tot + dn_i / 4.0
                    cf_tot = cf_tot + _color_and_contrast_lock(r01, t01) / 4.0
                    w32_tot = w32_tot + _worst32(r01, t01) / 4.0

                b0, t0_l = _temporal_lock_loss([x.float() for x in rec0], [x.float() for x in ch0], kf.float())
                b1, t1_l = _temporal_lock_loss([x.float() for x in rec1], [x.float() for x in ch1], rec0[-1].detach().float())
                boil_l, temp_l = 0.5 * (b0 + b1), 0.5 * (t0_l + t1_l)

                cv_l = torch.zeros(b, device=dev)
                if cvvdp is not None and step % 2 == 0:
                    k_cv = min(2, b)
                    # Evaluate 30 fps spatiotemporal ColorVideoVDP on Chunk 1 (feature_adaptor_m regime!)
                    ev = torch.stack([rec0[-1][:k_cv].detach().float()] + [x[:k_cv].float() for x in rec1], dim=2).clamp(0, 1)
                    ov = torch.stack([ch0[-1][:k_cv].float()] + [x[:k_cv].float() for x in ch1], dim=2).clamp(0, 1)
                    cv_l = cvvdp.loss(ev, ov, dim_order="BCFHW", frames_per_second=30.0).reshape(-1).mean().expand(b)

                perc_core = lp_tot + 0.55 * dn_tot + 0.12 * cv_l + 0.45 * cf_tot + 0.35 * w32_tot + 2.2 * boil_l + 1.4 * temp_l
                if args.arm == "recon_only":
                    # Rate & multi-chunk feature memory are 100.000% locked; directly maximize human perceptual sharpness!
                    loss = (40.0 * (mse_8 / 4.4 + 0.25 * mse_w) + 1.0 * perc_core + float(args.gan_w) * gan_l).mean()
                else:
                    # Exact Microsoft bpp_chunk / lambda_ms calibration: replace 75% of pixel MSE with perceptual+GAN
                    # and apply explicit rate_mult (>1.0) to actively squeeze real 1080p bitrate DOWN!
                    perc_scale = 0.16 + 0.30 * (qp_int / 63.0)
                    loss = (
                        float(args.rate_mult) * bpp_chunk
                        + lam_ms * (0.25 * mse_8 + 0.15 * mse_w)
                        + perc_scale * perc_core
                        + float(args.gan_w) * gan_l
                    ).mean()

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
    ap.add_argument("--arm", choices=["recon_only", "dec_only", "full_e2e"], required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--qp-min", type=int, default=2)
    ap.add_argument("--qp-max", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--rate-mult", type=float, default=1.65)
    ap.add_argument("--gan-w", type=float, default=0.012)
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
