"""Distill a ~10 MB Ultra-Fast Student Decoder (`OmniN2FastStudentDecoder`) from a
trained OmniCodec-N2 1-Step Diffusion Teacher!

Maps bit-exact rANS latents y_hat (96ch at H/32) directly to crisp RGB pixels
WITHOUT needing SD-Turbo UNet or SD-Turbo VAE at decode time -> <150 ms local
CPU/MPS/browser decoding with perceptual fidelity distilled from OmniCodec-N2!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import lpips
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from omnicodec.neural.codec_n2 import (
    OmniCodecN2Config,
    OmniCodecN2System,
    OmniN2FastEncoder,
    OmniN2FastStudentDecoder,
)
from training.train_omnicodec_n1 import HighResPhotoSaliencyDataset, PatchGANDiscriminator


def distill_student(
    n2_dir: Path,
    data_dir: Path,
    out_dir: Path,
    steps: int = 2500,
    batch_size: int = 6,
    crop_size: int = 512,
    lr: float = 3e-4,
) -> Path:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    print(f"[Distill-N2] Loading trained OmniCodec-N2 teacher from {n2_dir}...", flush=True)
    teacher = OmniCodecN2System(OmniCodecN2Config(), device=dev)
    teacher.load_all(n2_dir)
    teacher.eval()
    teacher.requires_grad_(False)

    fast_enc = OmniN2FastEncoder(vae_channels=teacher.cfg.vae_channels).to(dev)
    student = OmniN2FastStudentDecoder(latent_channels=teacher.cfg.latent_channels).to(dev)
    e_params = sum(p.numel() for p in fast_enc.parameters())
    s_params = sum(p.numel() for p in student.parameters())
    print(
        f"[Distill-N2] FastEnc={e_params/1e6:.2f}M ({e_params*2/1e6:.1f} MB) | "
        f"FastDec={s_params/1e6:.2f}M ({s_params*2/1e6:.1f} MB fp16)",
        flush=True,
    )

    disc = PatchGANDiscriminator().to(dev)
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(dev)
    lpips_fn.eval()
    lpips_fn.requires_grad_(False)

    dataset = HighResPhotoSaliencyDataset(data_dir, crop_size=crop_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    opt_e = torch.optim.AdamW(fast_enc.parameters(), lr=lr, weight_decay=1e-4)
    opt_s = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))
    sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=steps, eta_min=1e-5)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=steps, eta_min=1e-5)

    t0 = time.time()
    step = 0
    while step < steps:
        for x, sal in loader:
            if step >= steps:
                break
            x = x.to(dev, non_blocking=True)
            sal = sal.to(dev, non_blocking=True)
            bsz = x.shape[0]
            q01 = torch.rand((bsz,), device=dev)

            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_vae = teacher.vae.encode(x).latent_dist.mean * teacher.vae.config.scaling_factor
                sal_8x = F.interpolate(sal, size=z_vae.shape[2:], mode="bilinear", align_corners=False)
                y = teacher.core.g_a(torch.cat([z_vae, sal_8x], dim=1))
                y_scaled = y * teacher.core.enc_gain.get_gain(q01)
                z_h = teacher.core.h_a(y_scaled)
                z_hat, _ = teacher.core.z_prior(z_h)
                mu, sigma = teacher.core.h_s(z_hat)
                y_hat_scaled, _ = teacher.core.y_cond(y_scaled, mu, sigma)
                y_hat = y_hat_scaled / teacher.core.dec_gain.get_gain(q01)

                z_coarse = teacher.core.g_s(y_hat)
                sem_tok = teacher.core.sem_proj(z_hat)
                t = teacher.core.quality_to_timestep(q01)
                z_clean = teacher.one_step_denoise(z_coarse, sem_tok, t)
                x_teacher = teacher.vae.decode(z_clean / teacher.vae.config.scaling_factor).sample.clamp(-1.0, 1.0)

            # Fast Encoder distillation: x -> z_vae
            opt_e.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_pred = fast_enc(x)
                loss_e = F.mse_loss(z_pred.float(), z_vae.float()) + 0.3 * F.l1_loss(z_pred.float(), z_vae.float())
            loss_e.backward()
            torch.nn.utils.clip_grad_norm_(fast_enc.parameters(), 1.0)
            opt_e.step()
            sched_e.step()

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                x_stud = student(y_hat.detach())

            # Discriminator update
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss_d = (F.relu(1.0 - disc(x)).mean() + F.relu(1.0 + disc(x_stud.detach())).mean()) * 0.5
            loss_d.backward()
            opt_d.step()

            # Student decoder update: blend ground-truth x (fidelity) + 1-step diffusion teacher x_teacher (sharp texture)
            opt_s.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss_l1_gt = F.l1_loss(x_stud.float(), x.float())
                loss_l1_t = F.l1_loss(x_stud.float(), x_teacher.float())
                loss_lp_gt = lpips_fn(x_stud.float(), x.float()).mean()
                loss_lp_t = lpips_fn(x_stud.float(), x_teacher.float()).mean()
                loss_gan = -disc(x_stud).mean().float()
                gan_w = 0.03 if step >= 400 else 0.0
                loss_s = 0.7 * loss_l1_gt + 0.5 * loss_l1_t + 0.45 * loss_lp_gt + 0.35 * loss_lp_t + gan_w * loss_gan

            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt_s.step()
            sched_s.step()

            step += 1
            if step % 100 == 0 or step == 1 or step == steps:
                print(
                    f"[Distill] step {step:4d}/{steps} ({time.time() - t0:.0f}s) | "
                    f"enc_mse={loss_e.item():.4f} | l1_gt={loss_l1_gt.item():.4f} | "
                    f"lpips_gt={loss_lp_gt.item():.4f} | lpips_teacher={loss_lp_t.item():.4f}",
                    flush=True,
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    enc_path = out_dir / "n2_fast_encoder.pt"
    dec_path = out_dir / "n2_fast_student.pt"
    torch.save(
        {"vae_channels": teacher.cfg.vae_channels, "state_dict_fp16": {k: v.detach().cpu().half() for k, v in fast_enc.state_dict().items()}},
        enc_path,
    )
    torch.save(
        {"latent_channels": teacher.cfg.latent_channels, "state_dict_fp16": {k: v.detach().cpu().half() for k, v in student.state_dict().items()}},
        dec_path,
    )
    print(
        f"[Distill-N2] Saved fast standalone weights: {enc_path.name} ({enc_path.stat().st_size/1e6:.1f} MB) + "
        f"{dec_path.name} ({dec_path.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n2-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=6)
    args = ap.parse_args()
    distill_student(args.n2_dir, args.data_dir, args.out_dir, steps=args.steps, batch_size=args.batch_size)
