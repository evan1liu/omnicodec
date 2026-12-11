"""OmniVideo-N1: DCVC-Style Neural Contextual Video Codec with Optical Flow Warping,
2-Pass Masked Checkerboard Entropy Model, and Bit-Exact Rust rANS (`constriction`).

Architecture (EE / Information Theory Summary):
  - Keyframes (I-frames, every GOP=32 or scene cut): encoded by OmniPhoto-v2 (MS-ILLM + prior).
  - Predictive frames (P-frames, frame x_t given previous decoded x_hat_{t-1} & feature F_{t-1}):
      1. Optical Flow Motion Estimator -> Motion Encoder -> Rust rANS -> Motion Decoder -> flow_hat.
      2. Multi-Scale Contextual Feature Extraction + Differentiable Bilinear Warping (`grid_sample`)
         producing warped temporal context C_bar = (c1, c2, c4) + warped RGB prediction x_warp.
      3. Contextual Encoder (x_t, C_bar) -> latent y_t (96 ch @ H/16 x W/16).
      4. Temporal + Hyperprior + 2-Pass Masked 5x5 Checkerboard Entropy Model -> Bit-Exact Rust rANS!
      5. Contextual Decoder (y_hat_t, C_bar) -> reconstructed x_hat_t + propagated feature F_t.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import constriction
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omnicodec.neural.entropy import quantize_scales_deterministic
from omnicodec.neural.photo_prior_msillm import CheckerboardConv2d

MAX_SYM = 127


def warp_frame_or_feat(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Differentiable bilinear backward warping using optical flow in pixel units (B, 2, H, W)."""
    b, _, h, w = x.shape
    if flow.shape[-2:] != (h, w):
        scale_h = float(h) / float(flow.shape[-2])
        scale_w = float(w) / float(flow.shape[-1])
        flow = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
        flow = torch.stack([flow[:, 0] * scale_w, flow[:, 1] * scale_h], dim=1)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=x.device, dtype=x.dtype),
        torch.arange(w, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    gx = 2.0 * (xx.unsqueeze(0) + flow[:, 0]) / max(1.0, float(w - 1)) - 1.0
    gy = 2.0 * (yy.unsqueeze(0) + flow[:, 1]) / max(1.0, float(h - 1)) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SimpleFlowNet(nn.Module):
    """Fast 3-scale coarse-to-fine neural optical flow estimator (~1.1M params)."""

    def __init__(self, ch: int = 48) -> None:
        super().__init__()
        self.down2 = nn.Sequential(
            nn.Conv2d(6, ch, 5, stride=2, padding=2),
            nn.GELU(),
            ResBlock(ch),
        )
        self.down4 = nn.Sequential(
            nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1),
            nn.GELU(),
            ResBlock(ch * 2),
        )
        self.down8 = nn.Sequential(
            nn.Conv2d(ch * 2, ch * 2, 3, stride=2, padding=1),
            nn.GELU(),
            ResBlock(ch * 2),
            nn.Conv2d(ch * 2, 2, 3, padding=1),
        )
        self.refine4 = nn.Sequential(
            nn.Conv2d(ch * 2 + 2, ch, 3, padding=1),
            nn.GELU(),
            ResBlock(ch),
            nn.Conv2d(ch, 2, 3, padding=1),
        )
        self.refine1 = nn.Sequential(
            nn.Conv2d(8, ch, 3, padding=1),
            nn.GELU(),
            ResBlock(ch),
            nn.Conv2d(ch, 2, 3, padding=1),
        )
        nn.init.zeros_(self.down8[-1].weight)
        nn.init.zeros_(self.down8[-1].bias)
        nn.init.zeros_(self.refine4[-1].weight)
        nn.init.zeros_(self.refine4[-1].bias)
        nn.init.zeros_(self.refine1[-1].weight)
        nn.init.zeros_(self.refine1[-1].bias)

    def forward(self, cur: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([cur, ref], dim=1)
        f2 = self.down2(inp)
        f4 = self.down4(f2)
        flow8 = self.down8(f4)
        flow4_up = F.interpolate(flow8, size=f4.shape[-2:], mode="bilinear", align_corners=False) * 2.0
        flow4 = flow4_up + self.refine4(torch.cat([f4, flow4_up], dim=1))
        flow1_up = F.interpolate(flow4, size=cur.shape[-2:], mode="bilinear", align_corners=False) * 4.0
        warped = warp_frame_or_feat(ref, flow1_up)
        flow1 = flow1_up + self.refine1(torch.cat([cur, warped, flow1_up], dim=1))
        return flow1.clamp(-48.0, 48.0)


class SubPixelUp(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout * 4, 3, padding=1)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ps(self.conv(x))


def _res_stack(ch: int, n: int = 1) -> nn.Module:
    if n <= 1:
        return ResBlock(ch)
    return nn.Sequential(*[ResBlock(ch) for _ in range(n)])


class OmniVideoN1(nn.Module):
    """DCVC-style Neural Contextual Video P-Frame Codec (6M–30M params) with Bit-Exact Rust rANS."""

    def __init__(
        self,
        feat_ch: int = 48,
        mv_ch: int = 48,
        lat_ch: int = 96,
        hyper_ch: int = 64,
        base_ch: int | None = None,
        n_res: int = 1,
    ) -> None:
        super().__init__()
        self.feat_ch = feat_ch
        self.mv_ch = mv_ch
        self.lat_ch = lat_ch
        self.hyper_ch = hyper_ch
        self.base_ch = base_ch
        self.n_res = int(n_res)

        # Legacy defaults keep exact strict=True compatibility with v1 checkpoints!
        if base_ch is None:
            fl_ch, mv_h1, mv_h2, c16_m, c16_o = 48, 48, 64, 64, 96
            e1_c, e2_c, e3_c, ent_h = 64, 96, 128, 192
        else:
            b = int(base_ch)
            fl_ch, mv_h1, mv_h2 = b, b, int(b * 1.5)
            c16_m, c16_o = int(b * 1.5), int(b * 2)
            e1_c, e2_c, e3_c = b, int(b * 1.5), int(b * 2)
            ent_h = int(b * 3)
        fused_ch = c16_o * 2

        # 1. Optical Flow Estimator + Motion Autoencoder (H/16 latent)
        self.flow_est = SimpleFlowNet(ch=fl_ch)
        self.mv_enc = nn.Sequential(
            nn.Conv2d(2, mv_h1, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(mv_h1, mv_h2, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(mv_h2, mv_h2, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(mv_h2, mv_ch, 3, stride=2, padding=1),
        )
        self.mv_dec = nn.Sequential(
            SubPixelUp(mv_ch, mv_h2), nn.GELU(),
            SubPixelUp(mv_h2, mv_h2), nn.GELU(),
            SubPixelUp(mv_h2, mv_h1), nn.GELU(),
            SubPixelUp(mv_h1, 32 if base_ch is None else max(48, mv_h1 // 2)), nn.GELU(),
            nn.Conv2d(32 if base_ch is None else max(48, mv_h1 // 2), 2, 3, padding=1),
        )
        # Learnable per-channel scale for motion latent rANS (zero mean)
        self.mv_log_scale = nn.Parameter(torch.zeros(1, mv_ch, 1, 1))

        # 2. Temporal Context Feature Extractor & Refinement
        self.feat_init = nn.Sequential(
            nn.Conv2d(3, feat_ch, 3, padding=1), nn.GELU(), _res_stack(feat_ch, self.n_res),
        )
        self.ctx_refine = nn.Sequential(
            nn.Conv2d(feat_ch + 3, feat_ch, 3, padding=1), nn.GELU(), _res_stack(feat_ch, self.n_res),
        )
        self.ctx_down2 = nn.Sequential(nn.Conv2d(feat_ch, feat_ch, 3, stride=2, padding=1), nn.GELU())
        self.ctx_down4 = nn.Sequential(nn.Conv2d(feat_ch, feat_ch, 3, stride=2, padding=1), nn.GELU())
        self.ctx_down16 = nn.Sequential(
            nn.Conv2d(feat_ch, c16_m, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(c16_m, c16_o, 3, stride=2, padding=1), nn.GELU(),
        )

        # 3. Contextual Encoder (fuses x_t + multi-scale warped context -> H/16 latent)
        self.enc_s1 = nn.Sequential(
            nn.Conv2d(3 + feat_ch, e1_c, 3, stride=2, padding=1), nn.GELU(), _res_stack(e1_c, self.n_res),
        )
        self.enc_s2 = nn.Sequential(
            nn.Conv2d(e1_c + feat_ch, e2_c, 3, stride=2, padding=1), nn.GELU(), _res_stack(e2_c, self.n_res),
        )
        self.enc_s3 = nn.Sequential(
            nn.Conv2d(e2_c + feat_ch, e3_c, 3, stride=2, padding=1), nn.GELU(), _res_stack(e3_c, self.n_res),
            nn.Conv2d(e3_c, lat_ch, 3, stride=2, padding=1),
        )

        # 4. Hyperprior + Temporal + 2-Pass Masked Checkerboard Entropy Model
        self.h_a = nn.Sequential(
            nn.Conv2d(lat_ch, hyper_ch, 3, stride=1, padding=1), nn.GELU(),
            nn.Conv2d(hyper_ch, hyper_ch, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(hyper_ch, hyper_ch, 3, stride=2, padding=1),
        )
        self.z_log_scale = nn.Parameter(torch.zeros(1, hyper_ch, 1, 1))
        self.h_s = nn.Sequential(
            SubPixelUp(hyper_ch, hyper_ch), nn.GELU(),
            SubPixelUp(hyper_ch, c16_o), nn.GELU(),
        )
        # Fuse temporal context (c16_o) + hyperprior (c16_o) -> anchor params
        self.ent_a = nn.Sequential(
            nn.Conv2d(fused_ch, ent_h, 3, padding=1), nn.GELU(),
            nn.Conv2d(ent_h, lat_ch * 2, 1),
        )
        self.cb_conv = CheckerboardConv2d(lat_ch, lat_ch * 2, kernel_size=5)
        self.ent_b = nn.Sequential(
            nn.Conv2d(fused_ch + lat_ch * 2, ent_h, 1), nn.GELU(),
            nn.Conv2d(ent_h, lat_ch * 2, 1),
        )

        # 5. Contextual Decoder (fuses y_hat + multi-scale warped context -> x_hat_t, F_t)
        self.dec_s3 = nn.Sequential(
            _res_stack(lat_ch, self.n_res),
            SubPixelUp(lat_ch, e3_c), nn.GELU(),
            SubPixelUp(e3_c, e2_c), nn.GELU(),
        )
        self.dec_s2 = nn.Sequential(
            nn.Conv2d(e2_c + feat_ch, e2_c, 3, padding=1), nn.GELU(), _res_stack(e2_c, self.n_res),
            SubPixelUp(e2_c, e1_c), nn.GELU(),
        )
        self.dec_s1 = nn.Sequential(
            nn.Conv2d(e1_c + feat_ch, e1_c, 3, padding=1), nn.GELU(), _res_stack(e1_c, self.n_res),
            SubPixelUp(e1_c, feat_ch), nn.GELU(),
        )
        self.dec_out = nn.Sequential(
            nn.Conv2d(feat_ch * 2, feat_ch, 3, padding=1), nn.GELU(), _res_stack(feat_ch, self.n_res),
        )
        self.to_rgb = nn.Conv2d(feat_ch, 3, 3, padding=1)

    @staticmethod
    def _pad64(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        _, _, h, w = x.shape
        ph = (64 - (h % 64)) % 64
        pw = (64 - (w % 64)) % 64
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        return x, h, w

    @staticmethod
    def _cb_masks(h: int, w: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        yy = torch.arange(h, device=device).view(1, 1, h, 1)
        xx = torch.arange(w, device=device).view(1, 1, 1, w)
        even = (((yy + xx) % 2) == 0).to(dtype)
        return even, 1.0 - even

    @staticmethod
    def _gaussian_bits(sym: torch.Tensor, mu: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        centered = torch.abs(sym.float() - mu.float())
        inv_s = 1.0 / (scale.float().clamp(min=0.11, max=25.0) * math.sqrt(2.0))
        upper = 0.5 * torch.erfc((centered - 0.5) * inv_s)
        lower = 0.5 * torch.erfc((centered + 0.5) * inv_s)
        return -torch.log2(torch.clamp(upper - lower, min=1e-9))

    def _build_context(self, ref_rgb: torch.Tensor, ref_feat: torch.Tensor | None, flow_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if ref_feat is None:
            ref_feat = self.feat_init(ref_rgb)
        w_rgb = warp_frame_or_feat(ref_rgb, flow_hat)
        w_feat = warp_frame_or_feat(ref_feat, flow_hat)
        c1 = self.ctx_refine(torch.cat([w_feat, w_rgb], dim=1))
        c2 = self.ctx_down2(c1)
        c4 = self.ctx_down4(c2)
        c16 = self.ctx_down16(c4)
        return c1, c2, c4, c16, w_rgb

    def forward_p_frame_train(
        self,
        cur_rgb: torch.Tensor,
        ref_rgb: torch.Tensor,
        ref_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Differentiable P-frame forward for multi-frame BPTT training."""
        b, _, h, w = cur_rgb.shape
        pix = float(b * h * w)

        # 1. Motion estimation + coding
        flow = self.flow_est(cur_rgb, ref_rgb)
        mv_y = self.mv_enc(flow)
        mv_noise = mv_y + torch.empty_like(mv_y).uniform_(-0.5, 0.5)
        mv_hat = mv_y + (torch.round(mv_y).clamp(-MAX_SYM, MAX_SYM) - mv_y).detach()
        mv_scale = torch.exp(self.mv_log_scale.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0)
        bits_mv = self._gaussian_bits(mv_noise, torch.zeros_like(mv_noise), mv_scale.expand_as(mv_noise)).sum()
        flow_hat = self.mv_dec(mv_hat)

        # 2. Multi-scale warped temporal context
        c1, c2, c4, c16, w_rgb = self._build_context(ref_rgb, ref_feat, flow_hat)

        # 3. Contextual encoder
        e1 = self.enc_s1(torch.cat([cur_rgb, c1], dim=1))
        e2 = self.enc_s2(torch.cat([e1, c2], dim=1))
        y = self.enc_s3(torch.cat([e2, c4], dim=1))

        # 4. Hyperprior + 2-pass checkerboard conditional entropy model
        z = self.h_a(y)
        z_noise = z + torch.empty_like(z).uniform_(-0.5, 0.5)
        z_hat = z + (torch.round(z).clamp(-MAX_SYM, MAX_SYM) - z).detach()
        z_scale = torch.exp(self.z_log_scale.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0)
        bits_z = self._gaussian_bits(z_noise, torch.zeros_like(z_noise), z_scale.expand_as(z_noise)).sum()

        h_feat = self.h_s(z_hat)
        fused = torch.cat([h_feat, c16], dim=1)
        even, odd = self._cb_masks(y.shape[2], y.shape[3], y.device, y.dtype)

        # Pass A (anchors)
        mu_a, ls_a = self.ent_a(fused).chunk(2, dim=1)
        sc_a = torch.exp(ls_a.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0)
        r_a_ste = (y - mu_a) + (torch.round(y - mu_a).clamp(-MAX_SYM, MAX_SYM) - (y - mu_a)).detach()
        y_a_hat = r_a_ste + mu_a

        # Pass B (non-anchors conditioned strictly on decoded anchors!)
        cb_ctx = self.cb_conv(y_a_hat * even)
        mu_b, ls_b = self.ent_b(torch.cat([fused, cb_ctx], dim=1)).chunk(2, dim=1)
        sc_b = torch.exp(ls_b.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0)

        mu_all = mu_a * even + mu_b * odd
        sc_all = sc_a * even + sc_b * odd
        r_noise = (y - mu_all) + torch.empty_like(y).uniform_(-0.5, 0.5)
        bits_y = self._gaussian_bits(r_noise, torch.zeros_like(r_noise), sc_all).sum()

        y_hat = (y - mu_all) + (torch.round(y - mu_all).clamp(-MAX_SYM, MAX_SYM) - (y - mu_all)).detach() + mu_all

        # 5. Contextual decoder
        d3 = self.dec_s3(y_hat)
        d2 = self.dec_s2(torch.cat([d3, c4], dim=1))
        d1 = self.dec_s1(torch.cat([d2, c2], dim=1))
        f_out = self.dec_out(torch.cat([d1, c1], dim=1))
        x_hat = (w_rgb + self.to_rgb(f_out)).clamp(0.0, 1.0)

        total_bpp = (bits_mv + bits_z + bits_y) / pix
        return x_hat, f_out, total_bpp, {
            "bpp_mv": bits_mv / pix,
            "bpp_z": bits_z / pix,
            "bpp_y": bits_y / pix,
        }

    @staticmethod
    def _q_mean(mu: torch.Tensor) -> torch.Tensor:
        return torch.round(mu.float() * 64.0) / 64.0

    @torch.no_grad()
    def compress_p_frame(
        self,
        cur_rgb: torch.Tensor,
        ref_rgb: torch.Tensor,
        ref_feat: torch.Tensor | None = None,
    ) -> tuple[bytes, torch.Tensor, torch.Tensor]:
        """Bit-exact P-frame encode on deterministic CPU FP32 -> (bitstream, x_hat, f_out)."""
        self.eval()
        dev = next(self.parameters()).device
        cur_p, oh, ow = self._pad64(cur_rgb.to(dev).float())
        ref_p, _, _ = self._pad64(ref_rgb.to(dev).float())
        rf = self._pad64(ref_feat.to(dev).float())[0] if ref_feat is not None else None

        flow = self.flow_est(cur_p, ref_p)
        mv_y = self.mv_enc(flow)
        mv_hat_int = torch.round(mv_y).clamp(-MAX_SYM, MAX_SYM)
        mv_scale = torch.exp(self.mv_log_scale.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0).expand_as(mv_hat_int)

        coder_mv = constriction.stream.stack.AnsCoder()
        qg = constriction.stream.model.QuantizedGaussian(-MAX_SYM, MAX_SYM)
        mv_stds = quantize_scales_deterministic(mv_scale)
        coder_mv.encode_reverse(mv_hat_int[0].cpu().numpy().astype(np.int32).ravel(), qg, np.zeros_like(mv_stds), mv_stds)
        mv_bytes = coder_mv.get_compressed().tobytes()

        flow_hat = self.mv_dec(mv_hat_int)
        c1, c2, c4, c16, w_rgb = self._build_context(ref_p, rf, flow_hat)

        e1 = self.enc_s1(torch.cat([cur_p, c1], dim=1))
        e2 = self.enc_s2(torch.cat([e1, c2], dim=1))
        y = self.enc_s3(torch.cat([e2, c4], dim=1))

        z = self.h_a(y)
        z_hat_int = torch.round(z).clamp(-MAX_SYM, MAX_SYM)
        z_scale = torch.exp(self.z_log_scale.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0).expand_as(z_hat_int)
        coder_z = constriction.stream.stack.AnsCoder()
        z_stds = quantize_scales_deterministic(z_scale)
        coder_z.encode_reverse(z_hat_int[0].cpu().numpy().astype(np.int32).ravel(), qg, np.zeros_like(z_stds), z_stds)
        z_bytes = coder_z.get_compressed().tobytes()

        h_feat = self.h_s(z_hat_int)
        fused = torch.cat([h_feat, c16], dim=1)
        _, _, lh, lw = y.shape
        even, odd = self._cb_masks(lh, lw, dev, y.dtype)
        even_b = even[0, 0].cpu().numpy() > 0.5
        odd_b = ~even_b

        # Pass A (anchors)
        mu_a_raw, ls_a = self.ent_a(fused).chunk(2, dim=1)
        mu_a = self._q_mean(mu_a_raw)
        sc_a = torch.exp(ls_a.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0)
        r_a_int = torch.round(y - mu_a).clamp(-MAX_SYM, MAX_SYM)
        y_a_hat = r_a_int + mu_a

        # Pass B (non-anchors)
        cb_ctx = self.cb_conv(y_a_hat * even)
        mu_b_raw, ls_b = self.ent_b(torch.cat([fused, cb_ctx], dim=1)).chunk(2, dim=1)
        mu_b = self._q_mean(mu_b_raw)
        sc_b = torch.exp(ls_b.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0)
        r_b_int = torch.round(y - mu_b).clamp(-MAX_SYM, MAX_SYM)
        y_hat = y_a_hat * even + (r_b_int + mu_b) * odd

        syms_a = r_a_int[0].cpu().numpy()[:, even_b].astype(np.int32).ravel()
        stds_a = quantize_scales_deterministic(sc_a[:, :, even_b])
        syms_b = r_b_int[0].cpu().numpy()[:, odd_b].astype(np.int32).ravel()
        stds_b = quantize_scales_deterministic(sc_b[:, :, odd_b])

        coder_y = constriction.stream.stack.AnsCoder()
        syms_all = np.concatenate([syms_a, syms_b], axis=0)
        stds_all = np.concatenate([stds_a, stds_b], axis=0)
        coder_y.encode_reverse(syms_all, qg, np.zeros_like(stds_all), stds_all)
        y_bytes = coder_y.get_compressed().tobytes()

        d3 = self.dec_s3(y_hat)
        d2 = self.dec_s2(torch.cat([d3, c4], dim=1))
        d1 = self.dec_s1(torch.cat([d2, c2], dim=1))
        f_out = self.dec_out(torch.cat([d1, c1], dim=1))
        x_hat = (w_rgb + self.to_rgb(f_out)).clamp(0.0, 1.0)

        hdr = struct.pack(">HHIII", oh, ow, len(mv_bytes), len(z_bytes), len(y_bytes))
        return hdr + mv_bytes + z_bytes + y_bytes, x_hat[:, :, :oh, :ow], f_out[:, :, :oh, :ow]

    @torch.no_grad()
    def decompress_p_frame(
        self,
        blob: bytes,
        ref_rgb: torch.Tensor,
        ref_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact P-frame decode -> (x_hat, f_out)."""
        self.eval()
        dev = next(self.parameters()).device
        oh, ow, mv_len, z_len, y_len = struct.unpack(">HHIII", blob[:16])
        off = 16
        mv_bytes = blob[off : off + mv_len]; off += mv_len
        z_bytes = blob[off : off + z_len]; off += z_len
        y_bytes = blob[off : off + y_len]

        ref_p, _, _ = self._pad64(ref_rgb.to(dev).float())
        rf = self._pad64(ref_feat.to(dev).float())[0] if ref_feat is not None else None
        _, _, ph, pw = ref_p.shape
        lh, lw = ph // 16, pw // 16
        zh, zw = ph // 64, pw // 64

        qg = constriction.stream.model.QuantizedGaussian(-MAX_SYM, MAX_SYM)

        mv_scale = torch.exp(self.mv_log_scale.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0).expand(1, self.mv_ch, lh, lw)
        mv_stds = quantize_scales_deterministic(mv_scale)
        dec_mv = constriction.stream.stack.AnsCoder(np.frombuffer(mv_bytes, dtype=np.uint32).copy())
        mv_syms = dec_mv.decode(qg, np.zeros_like(mv_stds), mv_stds).reshape(1, self.mv_ch, lh, lw).astype(np.float32)
        mv_hat_int = torch.from_numpy(mv_syms).to(dev)

        flow_hat = self.mv_dec(mv_hat_int)
        c1, c2, c4, c16, w_rgb = self._build_context(ref_p, rf, flow_hat)

        z_scale = torch.exp(self.z_log_scale.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0).expand(1, self.hyper_ch, zh, zw)
        z_stds = quantize_scales_deterministic(z_scale)
        dec_z = constriction.stream.stack.AnsCoder(np.frombuffer(z_bytes, dtype=np.uint32).copy())
        z_syms = dec_z.decode(qg, np.zeros_like(z_stds), z_stds).reshape(1, self.hyper_ch, zh, zw).astype(np.float32)
        z_hat_int = torch.from_numpy(z_syms).to(dev)

        h_feat = self.h_s(z_hat_int)
        fused = torch.cat([h_feat, c16], dim=1)
        even, odd = self._cb_masks(lh, lw, dev, ref_p.dtype)
        even_b = even[0, 0].cpu().numpy() > 0.5
        odd_b = ~even_b
        n_even = int(even_b.sum())
        n_odd = int(odd_b.sum())

        dec_y = constriction.stream.stack.AnsCoder(np.frombuffer(y_bytes, dtype=np.uint32).copy())

        # Pass A (anchors)
        mu_a_raw, ls_a = self.ent_a(fused).chunk(2, dim=1)
        mu_a = self._q_mean(mu_a_raw)
        sc_a = torch.exp(ls_a.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0)
        stds_a = quantize_scales_deterministic(sc_a[:, :, even_b])
        syms_a = dec_y.decode(qg, np.zeros_like(stds_a), stds_a).reshape(self.lat_ch, n_even).astype(np.float32)
        r_a_np = np.zeros((self.lat_ch, lh, lw), dtype=np.float32)
        r_a_np[:, even_b] = syms_a
        y_a_hat = (torch.from_numpy(r_a_np).unsqueeze(0).to(dev) + mu_a) * even

        # Pass B (non-anchors)
        cb_ctx = self.cb_conv(y_a_hat)
        mu_b_raw, ls_b = self.ent_b(torch.cat([fused, cb_ctx], dim=1)).chunk(2, dim=1)
        mu_b = self._q_mean(mu_b_raw)
        sc_b = torch.exp(ls_b.clamp(-2.5, 3.2)).clamp(min=0.11, max=25.0)
        stds_b = quantize_scales_deterministic(sc_b[:, :, odd_b])
        syms_b = dec_y.decode(qg, np.zeros_like(stds_b), stds_b).reshape(self.lat_ch, n_odd).astype(np.float32)
        r_b_np = np.zeros((self.lat_ch, lh, lw), dtype=np.float32)
        r_b_np[:, odd_b] = syms_b
        y_hat = y_a_hat + (torch.from_numpy(r_b_np).unsqueeze(0).to(dev) + mu_b) * odd

        d3 = self.dec_s3(y_hat)
        d2 = self.dec_s2(torch.cat([d3, c4], dim=1))
        d1 = self.dec_s1(torch.cat([d2, c2], dim=1))
        f_out = self.dec_out(torch.cat([d1, c1], dim=1))
        x_hat = (w_rgb + self.to_rgb(f_out)).clamp(0.0, 1.0)
        return x_hat[:, :, :oh, :ow], f_out[:, :, :oh, :ow]

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cfg: dict[str, Any] = {
            "feat_ch": self.feat_ch,
            "mv_ch": self.mv_ch,
            "lat_ch": self.lat_ch,
            "hyper_ch": self.hyper_ch,
        }
        if self.base_ch is not None:
            cfg["base_ch"] = self.base_ch
        if self.n_res != 1:
            cfg["n_res"] = self.n_res
        tmp_p = p.with_suffix(p.suffix + ".tmp")
        torch.save(
            {
                "config": cfg,
                "state_dict": {k: v.detach().cpu().half() for k, v in self.state_dict().items()},
                "extra": extra or {},
            },
            tmp_p,
        )
        tmp_p.replace(p)

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "OmniVideoN1":
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        m = cls(**ck["config"])
        m.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=True)
        return m.to(device).eval()


def find_video_n1_checkpoint() -> Path | None:
    for cand in [Path("models/omni_video_n1.pt"), Path.home() / ".cache" / "omnicodec" / "omni_video_n1.pt"]:
        if cand.exists() and cand.stat().st_size > 2_000_000:
            return cand
    return None
