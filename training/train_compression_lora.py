"""Fine-tune a custom Compression-Aware 1-Step Diffusion LoRA on SD-Turbo.

Standard super-resolution models are trained on generic bicubic blur, NOT on
extreme low-bitrate AVIF/JXL scaffold artifacts produced by OmniCodec Layer 1.
Fine-tuning a lightweight (~25 MB) LoRA adapter on (AVIF scaffold -> HR photo)
pairs with L1 + LPIPS perceptual loss directly improves micro-texture accuracy
and allows even smaller Layer 1 scaffolds.

Designed for a single Google Colab L4 (24GB) or A100 (40GB/80GB) GPU.
"""

from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

import lpips
import numpy as np
import pillow_avif  # noqa: F401
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPTextModel, CLIPTokenizer

from omnicodec.router import IMAGE_EXTS

BASE_MODEL = "stabilityai/sd-turbo"
DEFAULT_PROMPT = "sharp natural photograph, fine realistic texture, high detail, crisp focus"


class AvifScaffoldPairDataset(Dataset):
    """Generates on-the-fly (degraded low-bitrate AVIF scaffold, clean HR crop) pairs."""

    def __init__(self, image_dir: Path, crop_size: int = 512) -> None:
        self.paths = [p for p in sorted(image_dir.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
        if not self.paths:
            raise RuntimeError(f"No training images found in {image_dir}")
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.paths)

    def _degrade_to_scaffold(self, hr: Image.Image) -> Image.Image:
        # Match OmniCodec Layer 1 degradation distribution: 3x-6x downscale + low-Q AVIF
        scale_div = random.uniform(3.0, 6.0)
        q = random.randint(20, 52)
        sw = max(64, (int(hr.width / scale_div) // 2) * 2)
        sh = max(64, (int(hr.height / scale_div) // 2) * 2)
        small = hr.resize((sw, sh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        small.save(buf, format="AVIF", quality=q, speed=8)
        decoded = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        return decoded.resize(hr.size, Image.Resampling.LANCZOS)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.paths[idx]).convert("RGB")
        w, h = img.size
        cs = self.crop_size
        if min(w, h) < cs:
            scale = cs / float(min(w, h))
            img = img.resize((int(w * scale) + 1, int(h * scale) + 1), Image.Resampling.LANCZOS)
            w, h = img.size
        x0 = random.randint(0, w - cs)
        y0 = random.randint(0, h - cs)
        hr = img.crop((x0, y0, x0 + cs, y0 + cs))
        lr = self._degrade_to_scaffold(hr)

        hr_t = torch.from_numpy(np.asarray(hr, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        lr_t = torch.from_numpy(np.asarray(lr, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        return lr_t, hr_t


def train_compression_lora(
    image_dir: Path,
    output_dir: Path,
    steps: int = 1500,
    batch_size: int = 2,
    lr: float = 1e-4,
    lora_rank: int = 16,
    crop_size: int = 512,
    timestep: int = 250,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training OmniCodec Compression-Aware LoRA on {device} ...")

    tokenizer = CLIPTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(BASE_MODEL, subfolder="text_encoder").to(device)
    vae = AutoencoderKL.from_pretrained(BASE_MODEL, subfolder="vae").to(device)
    unet = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet").to(device)
    scheduler = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")

    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    unet.requires_grad_(False)

    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_cfg)
    unet.enable_gradient_checkpointing()

    # Precompute fixed prompt embedding
    tok = tokenizer([DEFAULT_PROMPT], padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt")
    with torch.no_grad():
        prompt_embeds_single = text_encoder(tok.input_ids.to(device))[0]

    lpips_loss_fn = lpips.LPIPS(net="alex", verbose=False).to(device)
    lpips_loss_fn.requires_grad_(False)

    dataset = AvifScaffoldPairDataset(image_dir, crop_size=crop_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)

    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)

    alpha_t = scheduler.alphas_cumprod[timestep].to(device)
    sqrt_alpha = torch.sqrt(alpha_t)
    sqrt_one_minus_alpha = torch.sqrt(1.0 - alpha_t)

    step = 0
    unet.train()
    while step < steps:
        for lr_img, hr_img in loader:
            if step >= steps:
                break
            lr_img = lr_img.to(device)
            hr_img = hr_img.to(device)
            bsz = lr_img.shape[0]

            with torch.no_grad():
                z_lr = vae.encode(lr_img).latent_dist.mean * vae.config.scaling_factor

            t = torch.full((bsz,), timestep, device=device, dtype=torch.long)
            cond = prompt_embeds_single.repeat(bsz, 1, 1)

            # One-step direct latent restoration from degraded scaffold latent
            eps_pred = unet(z_lr, t, encoder_hidden_states=cond).sample
            z_pred = (z_lr - sqrt_one_minus_alpha * eps_pred) / sqrt_alpha

            # Decode back to pixel space for direct L1 + LPIPS perceptual optimization
            pred_img = vae.decode(z_pred / vae.config.scaling_factor).sample.clamp(-1.0, 1.0)

            loss_l1 = F.l1_loss(pred_img, hr_img)
            loss_lpips = lpips_loss_fn(pred_img, hr_img).mean()
            loss = loss_l1 + 0.65 * loss_lpips

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

            step += 1
            if step % 25 == 0 or step == 1 or step == steps:
                print(
                    f"Step {step:4d}/{steps} | loss={loss.item():.4f} "
                    f"(l1={loss_l1.item():.4f}, lpips={loss_lpips.item():.4f})"
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    unet.save_attn_procs(str(output_dir))
    print(f"Saved OmniCodec Compression-Aware LoRA weights -> {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, required=True, help="Directory of high-res training photos.")
    parser.add_argument("--output-dir", type=Path, default=Path("models/omnicodec_lora"))
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    args = parser.parse_args()
    train_compression_lora(
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        lora_rank=args.rank,
    )
