"""Level 2 Generative 1-Step Diffusion Decoder (OmniDiffDecoder).

Reads the EXACT SAME rANS neural latent `y_hat` produced by OmniCodec-N1
(`96 x H/16 x W/16`), projects it via a learned LatentToSDAdapter into SD-Turbo's
latent space (`4 x H/8 x W/8`), runs ONE single LoRA-tuned denoising pass, and
decodes via SD-Turbo's VAE to produce DSLR-crisp micro-textures at 0.01-0.06 bpp!
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from omnicodec.neural.codec_n1 import ResConvNeXtBlock

BASE_SD_TURBO = "stabilityai/sd-turbo"
DEFAULT_DIFF_PROMPT = "sharp natural photograph, crisp detail, realistic texture, high resolution"


class LatentToSDAdapter(nn.Module):
    """Maps OmniCodec-N1 neural latent y_hat (C x H/16 x W/16) -> SD VAE latent (4 x H/8 x W/8)."""

    def __init__(self, in_channels: int = 96, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            ResConvNeXtBlock(hidden),
            nn.Conv2d(hidden, hidden * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),  # H/16 -> H/8 (exact SD VAE latent resolution!)
            ResConvNeXtBlock(hidden),
            nn.Conv2d(hidden, 4, kernel_size=3, padding=1),
        )

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        return self.net(y_hat)


class OmniDiffDecoder(nn.Module):
    """1-Step Diffusion Neural Codec Decoder (LatentToSDAdapter + LoRA SD-Turbo UNet + Frozen VAE)."""

    def __init__(
        self,
        latent_channels: int = 96,
        lora_rank: int = 16,
        timestep: int = 250,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from peft import LoraConfig
        from transformers import CLIPTextModel, CLIPTokenizer

        self.device_obj = torch.device(device)
        self.timestep = timestep

        self.adapter = LatentToSDAdapter(in_channels=latent_channels).to(self.device_obj)
        self.vae = AutoencoderKL.from_pretrained(BASE_SD_TURBO, subfolder="vae").to(self.device_obj)
        self.unet = UNet2DConditionModel.from_pretrained(BASE_SD_TURBO, subfolder="unet").to(self.device_obj)
        self.scheduler = DDPMScheduler.from_pretrained(BASE_SD_TURBO, subfolder="scheduler")

        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)

        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank,
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
        self.unet.add_adapter(lora_cfg)

        # Precompute fixed unconditional/photographic prompt embedding once and free text encoder RAM
        tokenizer = CLIPTokenizer.from_pretrained(BASE_SD_TURBO, subfolder="tokenizer")
        text_enc = CLIPTextModel.from_pretrained(BASE_SD_TURBO, subfolder="text_encoder").to(self.device_obj)
        text_enc.eval()
        tok = tokenizer([DEFAULT_DIFF_PROMPT], padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt")
        with torch.no_grad():
            emb = text_enc(tok.input_ids.to(self.device_obj))[0].detach()
        self.register_buffer("prompt_embeds", emb)
        del text_enc, tokenizer

        alpha_t = self.scheduler.alphas_cumprod[timestep].float()
        self.register_buffer("sqrt_alpha", torch.sqrt(alpha_t))
        self.register_buffer("sqrt_one_minus_alpha", torch.sqrt(1.0 - alpha_t))

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        """Single-step generative decode: y_hat (B, 96, H/16, W/16) -> RGB (B, 3, H, W) in [-1, 1]."""
        bsz = y_hat.shape[0]
        z_in = self.adapter(y_hat)  # (B, 4, H/8, W/8)
        t = torch.full((bsz,), self.timestep, device=y_hat.device, dtype=torch.long)
        cond = self.prompt_embeds.repeat(bsz, 1, 1)

        eps = self.unet(z_in, t, encoder_hidden_states=cond).sample
        z_clean = (z_in - self.sqrt_one_minus_alpha * eps) / self.sqrt_alpha
        rgb = self.vae.decode(z_clean / self.vae.config.scaling_factor).sample
        return rgb.clamp(-1.0, 1.0)

    def save_weights(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "adapter": self.adapter.state_dict(),
                "timestep": self.timestep,
            },
            out / "adapter.pt",
        )
        self.unet.save_attn_procs(str(out / "unet_lora"))

    def load_weights(self, weight_dir: str | Path) -> None:
        d = Path(weight_dir)
        ckpt = torch.load(d / "adapter.pt", map_location=self.device_obj, weights_only=True)
        self.adapter.load_state_dict(ckpt["adapter"])
        self.timestep = int(ckpt.get("timestep", self.timestep))
        lora_dir = d / "unet_lora"
        if lora_dir.exists():
            self.unet.load_attn_procs(str(lora_dir))
