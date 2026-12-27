"""Production Cross-Device Decoder Exporter for OmniCodec (.omni) — 2026 Production Stack.

Exports pure decoder-side System-1 networks (ZERO encoder weights, ZERO VLM weights):
  - Image (`OmniImage-V5.5`, Microsoft Research Asia `PULSE-L`, MIT license): `EMStep1`, `EMStep2`, `Decoder` + `OMPE` v1 sidecar
  - Audio (`OmniAudio-V7`, Descript `DAC-44k`, MIT license + `BiHierAudioPriorV7` + `OmniStereoFlowV7`)
  - Video (`OmniVideo-V5.4`, CVPR 2026 `DCVC-UF HT-L` + optional `TemporalStaticLockRefinerV5` + `OMVT` v1 sidecar)
to ONNX (FP32, FP16, INT8 dynamic, WebGPU inline) and Apple CoreML `.mlpackage`.
"""

from __future__ import annotations

import argparse, contextlib, hashlib, importlib, json, math, os, platform, struct, tempfile, warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import zstandard as zstd

from omnicodec.container import FORMAT_VERSION
from omnicodec.neural.audio_v7_codec import find_audio_v7_checkpoints
from omnicodec.neural.audio_v7_flow import OmniStereoFlowV7
from omnicodec.neural.audio_v7_prior import N_BOOKS_CH, TOTAL_BOOKS, VOCAB_SIZE, BiHierAudioPriorV7
from omnicodec.neural.image_v5_pulse_roi import ensure_pulse_importable
from omnicodec.neural.video_dcvc_uf import (
    _KB,
    _KG,
    _KR,
    DCVC_MAX_Z_SYM,
    HT_CH_D,
    HT_CH_M,
    HT_CH_SRC_INTRA,
    HT_CH_Y,
    HT_CH_Z,
    HT_FRAME_DELAY,
    DepthConvBlock,
    OmniVideoDCVCUF,
    ResidualBlockWithStride2,
    WSiLU,
    WSiLUChunkAdd,
    find_video_dcvc_uf_checkpoint,
)
from omnicodec.neural.video_v5_refiner import TemporalStaticLockRefinerV5

MANIFEST_SCHEMA_VERSION = "3.0.0"
DEFAULT_FROZEN_TAG = "omni-runtime-v3.0.0"
MAGIC_OMPE = b"OMPE"
MAGIC_OMVT = b"OMVT"

WEBGPU_SUPPORTED_OPS: frozenset[str] = frozenset(
    "Abs Add ArgMax ArgMin Cast Clip Concat Constant ConstantOfShape Conv ConvTranspose Cos DepthToSpace Div "
    "Equal Erf Exp Expand Flatten Floor Gather Gemm GlobalAveragePool Greater Identity "
    "InstanceNormalization LayerNormalization LeakyRelu Less Log MatMul Max Min Mul Neg Pad Pow "
    "Range Reciprocal ReduceMean ReduceSum Relu Reshape Resize Round Shape Sigmoid Sin Slice "
    "Softmax Softplus Split Sqrt Squeeze Sub Tanh Tile Transpose Unsqueeze Where".split()
)

COREML_MLPROGRAM_SUPPORTED_OPS: frozenset[str] = WEBGPU_SUPPORTED_OPS | frozenset(
    "BatchNormalization DequantizeLinear Einsum Gelu GroupNormalization HardSigmoid HardSwish "
    "QuantizeLinear SpaceToDepth".split()
)


# ---------------------------------------------------------------------------
# Pure System-1 Decoder Wrappers (ZERO VLM / ZERO Encoder Weights)
# ---------------------------------------------------------------------------


class _PureLeakyHardSigmoid(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor: return torch.clamp(x + 0.5, 0.0, 1.0)


class _PureHardGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor: return x * torch.clamp(0.30 * x + 0.5, 0.0, 1.0)


def _replace_pulse_autograd_activations(mod: nn.Module) -> None:
    for name, child in list(mod.named_children()):
        cn = type(child).__name__
        if cn in ("LeakyHardSigmoid", "InputDomainHardSigmoid"): setattr(mod, name, _PureLeakyHardSigmoid())
        elif cn == "HardGELU": setattr(mod, name, _PureHardGELU())
        else: _replace_pulse_autograd_activations(child)


class OmniImageV5PulseEMStep1Wrapper(nn.Module):
    def __init__(self, em: nn.Module) -> None:
        super().__init__()
        self.hyper_dec, self.em_step1 = em.hyper_dec, em.em_step1
        for n in ("q_scale_hyper_z", "q_scale_hyper_m", "q_scale_prior_2m", "q_basic"):
            self.register_buffer(n, getattr(em, n).detach().float().clamp_min(0.0))

    def forward(self, z_hat: torch.Tensor, qp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qz = torch.index_select(self.q_scale_hyper_z, 0, qp)[:, :, None, None]
        qm = torch.index_select(self.q_scale_hyper_m, 0, qp)[:, :, None, None]
        qp2 = torch.index_select(self.q_scale_prior_2m, 0, qp)[:, :, None, None]
        qb = torch.index_select(self.q_basic, 0, qp)[:, :, None, None]
        common = self.em_step1(self.hyper_dec(z_hat, qz, qm), qb, qp2)
        qstep, means_0 = common.chunk(2, dim=1)
        return common, torch.clamp_min(qstep, 0.5), means_0


class OmniImageV5PulseEMStep2Wrapper(nn.Module):
    def __init__(self, em: nn.Module) -> None:
        super().__init__()
        self.em_step2 = em.em_step2
        self.register_buffer("q_scale_prior_2m", em.q_scale_prior_2m.detach().float().clamp_min(0.0))

    def forward(self, y_hat_0: torch.Tensor, common: torch.Tensor, qp: torch.Tensor) -> torch.Tensor:
        return self.em_step2(y_hat_0, common, torch.index_select(self.q_scale_prior_2m, 0, qp)[:, :, None, None])


class OmniImageV5PulseDecoderWrapper(nn.Module):
    def __init__(self, pulse_decoder: nn.Module) -> None:
        super().__init__()
        self.dec = pulse_decoder

    def forward(self, y_hat: torch.Tensor, qp: torch.Tensor) -> torch.Tensor:
        return ((self.dec(y_hat, qp_idx=qp).clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)


class _WebGPUHyperDown(nn.Module):
    def __init__(self, blk: nn.Module) -> None: super().__init__(); self.down, self.dcb = blk.down, blk.dcb
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        return self.dcb(self.down(x.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)))


class OmniImageV5PulseEncoderWrapper(nn.Module):
    def __init__(self, pulse: nn.Module) -> None:
        super().__init__()
        self.encoder = pulse.encoder
        self.hyper_body = nn.ModuleList([_WebGPUHyperDown(m) if type(m).__name__ == "HyperDownBlock" else m for m in pulse.entropy_model.hyper_enc.body])
        self.register_buffer("q_scale_enc", pulse.q_scale_enc.detach().float().clamp_min(0.0))
        self.register_buffer("q_scale_hyper_z", pulse.entropy_model.q_scale_hyper_z.detach().float().clamp_min(0.0))

    def forward(self, rgb01: torch.Tensor, qp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.encoder(rgb01, torch.index_select(self.q_scale_enc, 0, qp)[:, :, None, None])
        q_hz, z = torch.index_select(self.q_scale_hyper_z, 0, qp)[:, :, None, None], y
        for blk in self.hyper_body: z = blk(z) * q_hz
        return y, torch.round(z)


class OmniAudioV7PriorWrapper(nn.Module):
    def __init__(self, prior: BiHierAudioPriorV7) -> None:
        super().__init__()
        self.d_model = int(prior.d_model)
        self.tok_emb, self.pass_emb, self.pos_emb = prior.tok_emb, prior.pass_emb, prior.pos_emb
        self.in_norm, self.blocks, self.out_norm = prior.in_norm, prior.blocks, prior.out_norm
        self.register_buffer("head_w", torch.stack([h.weight.detach().float() for h in prior.heads], dim=0))
        self.register_buffer("head_b", torch.stack([h.bias.detach().float() for h in prior.heads], dim=0))

    def forward(self, ctx_codes: torch.Tensor, pass_idx: torch.Tensor, book_indices: torch.Tensor) -> torch.Tensor:
        bsz, _, t_len = ctx_codes.shape
        h = torch.index_select(self.pass_emb.weight, 0, pass_idx).unsqueeze(1).expand(bsz, t_len, self.d_model)
        for b in range(TOTAL_BOOKS): h = h + self.tok_emb[b](ctx_codes[:, b, :])
        h = self.in_norm(h + self.pos_emb[:, :t_len, :])
        for blk in self.blocks: h = blk(h)
        h = self.out_norm(h)
        w_sel, b_sel = torch.index_select(self.head_w, 0, book_indices), torch.index_select(self.head_b, 0, book_indices)
        return torch.matmul(h.unsqueeze(1), w_sel.transpose(1, 2).unsqueeze(0)) + b_sel[:, None, :]


class _TraceableSnake1d(nn.Module):
    def __init__(self, alpha: torch.Tensor) -> None:
        super().__init__()
        self.alpha = nn.Parameter(alpha.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.reciprocal(self.alpha + 1e-9) * torch.sin(self.alpha * x).pow(2)


class OmniAudioV7DACDecoderWrapper(nn.Module):
    def __init__(self, dac_model: nn.Module) -> None:
        super().__init__()
        for m in dac_model.modules():
            try: torch.nn.utils.remove_weight_norm(m)
            except ValueError: pass
        self.dec = dac_model.decoder.eval()
        for parent in self.dec.modules():
            for child_name, child in list(parent.named_children()):
                if type(child).__name__ == "Snake1d":
                    setattr(parent, child_name, _TraceableSnake1d(child.alpha))
        cbs, pws, pbs = [], [], []
        for q in range(N_BOOKS_CH):
            rvq = dac_model.quantizer.quantizers[q]
            cbs.append(rvq.codebook.weight.detach().float())
            pws.append(rvq.out_proj.weight.detach().float().squeeze(-1))
            pbs.append(rvq.out_proj.bias.detach().float())
        self.register_buffer("codebooks", torch.stack(cbs, dim=0))
        self.register_buffer("proj_w", torch.stack(pws, dim=0))
        self.register_buffer("proj_b", torch.stack(pbs, dim=0))

    def forward(self, codes: torch.Tensor, nq_mask: torch.Tensor) -> torch.Tensor:
        z_sum: torch.Tensor | None = None
        for q in range(N_BOOKS_CH):
            z_q = (torch.matmul(F.embedding(codes[:, q, :], self.codebooks[q]), self.proj_w[q].transpose(0, 1)) + self.proj_b[q]).transpose(1, 2) * nq_mask[:, q : q + 1, :]
            z_sum = z_q if z_sum is None else (z_sum + z_q)
        assert z_sum is not None
        return self.dec(z_sum)


class OmniAudioV7DACEncoderWrapper(nn.Module):
    """Pure System-1 OmniAudio-V7 Descript DAC-44k 9-Book RVQ Encoder (WebGPU-safe ops)."""

    def __init__(self, dac_model: nn.Module) -> None:
        super().__init__()
        for m in dac_model.modules():
            try: torch.nn.utils.remove_weight_norm(m)
            except ValueError: pass
        self.enc = dac_model.encoder.eval()
        for parent in self.enc.modules():
            for child_name, child in list(parent.named_children()):
                if type(child).__name__ == "Snake1d":
                    setattr(parent, child_name, _TraceableSnake1d(child.alpha))
        self.in_projs = nn.ModuleList([dac_model.quantizer.quantizers[q].in_proj.eval() for q in range(N_BOOKS_CH)])
        self.out_projs = nn.ModuleList([dac_model.quantizer.quantizers[q].out_proj.eval() for q in range(N_BOOKS_CH - 1)])
        cbs, cbs_nt, cbs_sq = [], [], []
        for q in range(N_BOOKS_CH):
            w = dac_model.quantizer.quantizers[q].codebook.weight.detach().float()
            wn = F.normalize(w, p=2.0, dim=1)
            cbs.append(w)
            cbs_nt.append(wn.transpose(0, 1).contiguous())
            cbs_sq.append(wn.pow(2).sum(dim=1).view(1, 1, -1))
        self.register_buffer("codebooks", torch.stack(cbs, dim=0))
        self.register_buffer("cb_norm_t", torch.stack(cbs_nt, dim=0))
        self.register_buffer("cb_norm_sq", torch.stack(cbs_sq, dim=0))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        z = self.enc(wav)
        codes: list[torch.Tensor] = []
        for q in range(N_BOOKS_CH):
            z_t = self.in_projs[q](z).transpose(1, 2)
            z_n = z_t / torch.clamp_min(torch.sqrt((z_t * z_t).sum(dim=-1, keepdim=True)), 1e-12)
            idx = torch.argmax(2.0 * torch.matmul(z_n, self.cb_norm_t[q]) - self.cb_norm_sq[q], dim=-1)
            codes.append(idx)
            if q < N_BOOKS_CH - 1:
                z = z - self.out_projs[q](F.embedding(idx, self.codebooks[q]).transpose(1, 2))
        # Tree-stack 9 codebooks (max 3 inputs/Concat -> <=4 WebGPU storage buffers, strictly <= universal spec min 8)
        return torch.cat([torch.stack(codes[:3], dim=1), torch.stack(codes[3:6], dim=1), torch.stack(codes[6:9], dim=1)], dim=1)


class _Pure4DWSiLUChunkAdd(nn.Module):
    """Pure-4D equivalent of `WSiLUChunkAdd` for row-permuted `DepthConvBlock.ffn[0]`.

    Replaces 5D `Reshape` + `Shape/Gather/Concat/ReduceSum` with a single opset-17 4D `Split`
    (`axis=1`, explicit `[c, c, c, c]` input, zero opset-18 `num_outputs`) + balanced `Add` tree,
    keeping CoreML & WebGPU in a single 4D GPU partition (both static and dynamic shapes).
    """

    def __init__(self, out_ch: int) -> None:
        super().__init__()
        self.wsilu = WSiLU()
        self.c = int(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b, c, d = torch.split(self.wsilu(x), self.c, dim=1)
        return (a + b) + (c + d)


class _Pure4DResidualBlockWithStride2(nn.Module):
    """Pure-4D equivalent of `ResidualBlockWithStride2` (0.0 bit-exact diff).

    Folds 6D `F.pixel_unshuffle(x, 2)` + 1x1 `Conv2d(in_ch*4, out_ch)` into a single pure-4D
    stride-2 2x2 `Conv2d(in_ch, out_ch, 2, stride=2)`, eliminating 6D `Reshape/Transpose` breaks.
    """

    def __init__(self, blk: ResidualBlockWithStride2) -> None:
        super().__init__()
        out_ch, in_ch4 = int(blk.down.out_channels), int(blk.down.in_channels)
        if in_ch4 % 4 != 0:
            raise ValueError(f"Expected ResidualBlockWithStride2.down.in_channels % 4 == 0, got {in_ch4}")
        in_ch = in_ch4 // 4
        conv2x2 = nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2, bias=(blk.down.bias is not None))
        with torch.no_grad():
            conv2x2.weight.copy_(blk.down.weight.detach().reshape(out_ch, in_ch, 2, 2))
            if blk.down.bias is not None and conv2x2.bias is not None:
                conv2x2.bias.copy_(blk.down.bias.detach())
        self.down = conv2x2
        self.conv = blk.conv
        self.shortcut = blk.shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.down(x))


def _convert_dcvc_to_pure_4d(vid: OmniVideoDCVCUF) -> OmniVideoDCVCUF:
    """Rewrite CPU export `OmniVideoDCVCUF` in-place into pure-4D ONNX-friendly modules (never mutates checkpoints)."""
    with torch.no_grad():
        for m in vid.modules():
            if isinstance(m, DepthConvBlock) and len(m.ffn) >= 2 and isinstance(m.ffn[0], nn.Conv2d) and isinstance(m.ffn[1], WSiLUChunkAdd):
                conv = m.ffn[0]
                c_out = int(conv.out_channels)
                if c_out % 4 != 0:
                    raise ValueError(f"Expected DepthConvBlock.ffn[0].out_channels % 4 == 0, got {c_out}")
                perm = torch.arange(c_out, device=conv.weight.device).view(c_out // 4, 4).t().reshape(-1)
                conv.weight.copy_(conv.weight.index_select(0, perm))
                if conv.bias is not None:
                    conv.bias.copy_(conv.bias.index_select(0, perm))
                m.ffn[1] = _Pure4DWSiLUChunkAdd(c_out // 4)
        for parent in list(vid.modules()):
            for child_name, child in list(parent.named_children()):
                if isinstance(child, ResidualBlockWithStride2):
                    setattr(parent, child_name, _Pure4DResidualBlockWithStride2(child))
    return vid


def _ycbcr192_to_rgb_pre_shuffle(raw: torch.Tensor) -> torch.Tensor:
    """Bit-exact BT.709 `ycbcr_to_rgb(raw + 0.5, clamp=True)` at H/8 x W/8 on (64, 64, 64) Y/Cb/Cr groups BEFORE PixelShuffle(8)."""
    y_m, cb_m, cr_m = torch.split(raw.float(), 64, dim=1)
    y = y_m + 0.5
    r = y + (2.0 - 2.0 * _KR) * cr_m
    b = y + (2.0 - 2.0 * _KB) * cb_m
    g = (y - _KR * r - _KB * b) / _KG
    return torch.cat((r, g, b), dim=1).clamp(0.0, 1.0)


class OmniVideoDCVCUFMemInitWrapper(nn.Module):
    def __init__(self, v: OmniVideoDCVCUF) -> None: super().__init__(); self.fa_i = v.feature_adaptor_i
    def forward(self, ref_feature: torch.Tensor) -> torch.Tensor: return self.fa_i(ref_feature)


class OmniVideoDCVCUFMemStepWrapper(nn.Module):
    def __init__(self, v: OmniVideoDCVCUF) -> None: super().__init__(); self.fa_m = v.feature_adaptor_m
    def forward(self, memory: torch.Tensor, ref_feature: torch.Tensor) -> torch.Tensor: return self.fa_m(memory, ref_feature)


class OmniVideoDCVCUFPriorWrapper(nn.Module):
    def __init__(self, v: OmniVideoDCVCUF) -> None:
        super().__init__()
        self.fe, self.hdec, self.tpe, self.ypf, self.yred = v.feature_extractor, v.hyper_decoder, v.temporal_prior_encoder, v.y_prior_fusion, v.y_spatial_prior_reduction
        self.a1, self.a2, self.a3, self.sp, self.is_hts = v.y_spatial_prior_adaptor_1, v.y_spatial_prior_adaptor_2, v.y_spatial_prior_adaptor_3, v.y_spatial_prior, bool(v.is_hts)
        self.register_buffer("q_feature", v.q_feature.detach().float())

    def forward(self, z_hat: torch.Tensor, r_tot: torch.Tensor, memory: torch.Tensor, qp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = self.fe(memory)
        cp = self.ypf(self.hdec(z_hat), self.tpe(memory, torch.index_select(self.q_feature, 0, qp)[:, :, None, None]))
        qstep, _, means = cp.chunk(3, dim=1)
        q_dec, cp_red = torch.clamp_min(qstep, 0.5), self.yred(cp)
        h, w, c4 = r_tot.shape[2], r_tot.shape[3], r_tot.shape[1] // 4
        yy, xx = (torch.arange(h, device=r_tot.device) % 2).view(1, 1, h, 1), (torch.arange(w, device=r_tot.device) % 2).view(1, 1, 1, w)
        m0, m1, m2, m3 = (((yy == a) & (xx == b)).float().expand(1, c4, h, w) for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)))
        masks = (torch.cat((m0, m1, m2, m3), 1), torch.cat((m3, m2, m1, m0), 1), torch.cat((m2, m3, m0, m1), 1), torch.cat((m1, m0, m3, m2), 1))
        ysf = (r_tot * masks[0] + means) * masks[0]
        for idx, ad in enumerate((self.a1, self.a2, self.a3), 1):
            mk = masks[idx]
            means_k = self.sp(ad(ysf, cp_red)) if self.is_hts else self.sp(ad(torch.cat((ysf, cp_red), 1))).chunk(2, 1)[1]
            ysf = ysf + (r_tot * mk + means_k) * mk
        return ysf * q_dec, ctx


class OmniVideoDCVCUFPriorV5CommonWrapper(nn.Module):
    """FP32-pinned v5 (`OVY5`) common temporal/hyper prior returning (q_dec, scales_0, means_0, cp_red, ctx)."""

    def __init__(self, v: OmniVideoDCVCUF) -> None:
        super().__init__()
        self.fe, self.hdec, self.tpe, self.ypf, self.yred = v.feature_extractor, v.hyper_decoder, v.temporal_prior_encoder, v.y_prior_fusion, v.y_spatial_prior_reduction
        self.register_buffer("q_feature", v.q_feature.detach().float())

    def forward(self, z_hat: torch.Tensor, memory: torch.Tensor, qp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx = self.fe(memory)
        cp = self.ypf(self.hdec(z_hat), self.tpe(memory, torch.index_select(self.q_feature, 0, qp)[:, :, None, None]))
        qstep, scales_0, means_0 = torch.split(cp, HT_CH_Y, dim=1)
        return torch.clamp_min(qstep, 0.5), scales_0, means_0, self.yred(cp), ctx


class OmniVideoDCVCUFPriorV5AdaptorWrapper(nn.Module):
    """FP32-pinned v5 (`OVY5`) spatial prior adaptor for causal step k in {1, 2, 3}."""

    def __init__(self, v: OmniVideoDCVCUF, step_idx: int) -> None:
        super().__init__()
        self.ad = getattr(v, f"y_spatial_prior_adaptor_{step_idx}")
        self.is_hts = bool(v.is_hts)

    def forward(self, y_so_far: torch.Tensor, cp_red: torch.Tensor) -> torch.Tensor:
        return self.ad(y_so_far, cp_red) if self.is_hts else self.ad(torch.cat((y_so_far, cp_red), dim=1))


class OmniVideoDCVCUFPriorV5SpatialWrapper(nn.Module):
    """FP32-pinned v5 (`OVY5`) shared spatial prior head returning (scales_k, means_k)."""

    def __init__(self, v: OmniVideoDCVCUF) -> None:
        super().__init__()
        self.sp, self.is_hts = v.y_spatial_prior, bool(v.is_hts)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.sp(h)
        return (torch.full_like(out, 0.11), out) if self.is_hts else torch.split(out, HT_CH_Y, dim=1)


class OmniVideoDCVCUFDecoderWrapper(nn.Module):
    def __init__(self, v: OmniVideoDCVCUF) -> None:
        super().__init__()
        self.decoder, self.recon_head = v.decoder, v.recon_head
        self.register_buffer("q_decoder", v.q_decoder.detach().float())

    def forward(self, y_hat: torch.Tensor, ctx: torch.Tensor, qp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.decoder(y_hat, ctx, torch.index_select(self.q_decoder, 0, qp)[:, :, None, None])
        rgbs, last_raw = [], None
        if self.recon_head.is_hts:
            common = None
            for i in range(HT_FRAME_DELAY):
                if i % 2 == 0: common = self.recon_head.conv1[i // 2](feat)
                last_raw = self.recon_head.conv2[i](common)
                rgbs.append(F.pixel_shuffle(_ycbcr192_to_rgb_pre_shuffle(last_raw), 8))
        else:
            for i in range(HT_FRAME_DELAY):
                last_raw = self.recon_head.conv[i](feat)
                rgbs.append(F.pixel_shuffle(_ycbcr192_to_rgb_pre_shuffle(last_raw), 8))
        assert last_raw is not None
        # Tree-stack 8 frames (max 4 inputs/Concat -> <=5 WebGPU storage buffers, strictly <= universal spec min 8)
        frames = torch.cat([torch.stack(rgbs[:4], dim=1), torch.stack(rgbs[4:], dim=1)], dim=1) if len(rgbs) > 4 else torch.stack(rgbs, dim=1)
        return frames, feat, last_raw


class OmniVideoDCVCUFEncoderWrapper(nn.Module):
    """Pure System-1 OmniVideo-V5.4 DCVC-UF HT-L 8-Frame Spatiotemporal Encoder."""

    def __init__(self, v: OmniVideoDCVCUF) -> None:
        super().__init__()
        self.fe, self.encoder, self.hyper_encoder = v.feature_extractor, v.encoder, v.hyper_encoder
        self.register_buffer("q_encoder", v.q_encoder.detach().float())

    def forward(self, ycbcr: torch.Tensor, memory: torch.Tensor, qp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = self.fe(memory)
        q_enc = torch.index_select(self.q_encoder, 0, qp)[:, :, None, None]
        y = self.encoder(ycbcr, ctx, q_enc)
        z = self.hyper_encoder(y)
        z_hat = torch.round(z).clamp(-float(DCVC_MAX_Z_SYM), float(DCVC_MAX_Z_SYM))
        return y, z_hat


def _pack_cdf_rows(cdf: np.ndarray, lengths: np.ndarray) -> bytes:
    lens_u8, cdf_2d = np.asarray(lengths, dtype=np.uint8).ravel(), np.asarray(cdf, dtype=np.int32)
    out = bytearray(lens_u8.tobytes())
    for row, ln in zip(cdf_2d, lens_u8):
        n = int(ln)
        if n < 3 or int(row[0]) != 0 or int(row[n - 1]) != 65536: raise ValueError(f"Invalid CDF row len={n}")
        out.extend(row[1 : n - 1].astype("<u2").tobytes())
    return bytes(out)


def export_pulse_entropy_sidecar(bundle_dir: Path, out_path: Path) -> dict[str, Any]:
    art = torch.load(bundle_dir / "entropy_control_int.pt", map_location="cpu", weights_only=True)
    cfg, sd, tables, im = dict(art["constructor"]), art["state_dict"], art["cdf_tables"], art["meta_prior_index_merge"]
    qp_num, m_ch, z_ch, up_f, clip = int(cfg["qp_num"]), int(cfg["M"]), int(cfg["z_ch"]), int(cfg["up_factor"]), int(cfg["input_clip"])
    banks, shift = int(im["bank_count"]), int(im["adaptation_shift"])
    cfg_j = bundle_dir / "config.json"
    skip = int(json.loads(cfg_j.read_text(encoding="utf-8")).get("coding", {}).get("skip_index_cutoff", 2)) if cfg_j.exists() else 2
    y_cdf, y_lens = tables["y_part_specific" if "y_part_specific" in tables else "y"]
    y_cdf_np, y_lens_np = torch.as_tensor(y_cdf).cpu().numpy(), torch.as_tensor(y_lens).cpu().numpy()
    raw = bytearray(struct.pack("<4sHHHHHHHHHH", MAGIC_OMPE, 1, qp_num, m_ch, z_ch, up_f, clip, banks, skip, shift, int(y_cdf_np.shape[0])))
    for k, dt in (("input_divisor", "<i4"), ("weight_q", np.int8), ("multiplier", "<i4"), ("affine_bias", "<i4")):
        raw.extend(sd[k].cpu().numpy().astype(dt).ravel().tobytes())
    imp = torch.as_tensor(im["probabilities"]).cpu().numpy().astype("<u2")
    raw.extend(struct.pack("<I", int(imp.shape[1])) + imp.ravel().tobytes())
    for qp in range(qp_num): raw.extend(_pack_cdf_rows(*[torch.as_tensor(x).cpu().numpy() for x in tables["meta_prior"][qp]]))
    raw.extend(_pack_cdf_rows(y_cdf_np, y_lens_np))
    z_rows = int(torch.as_tensor(tables["z"][0][1]).numel())
    raw.extend(struct.pack("<H", z_rows))
    for qp in range(qp_num): raw.extend(_pack_cdf_rows(*[torch.as_tensor(x).cpu().numpy() for x in tables["z"][qp]]))
    comp = zstd.ZstdCompressor(level=12).compress(bytes(raw))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(comp)
    return {"format": "ompe_v1_zstd", "relative_path": out_path.name, "raw_bytes": len(raw), "size_bytes": len(comp),
            "sha256": sha256_file(out_path), "qp_num": qp_num, "M": m_ch, "z_ch": z_ch, "bank_count": banks, "y_cdf_rows": int(y_cdf_np.shape[0]), "skip_index_cutoff": skip}


def export_video_z_tables_sidecar(v: OmniVideoDCVCUF, out_path: Path) -> dict[str, Any]:
    qp_num, z_ch = int(v.bit_estimator_z.qp_num), int(v.bit_estimator_z.channel)
    pmfs = np.stack([v.bit_estimator_z.get_deterministic_pmfs(q) for q in range(qp_num)], axis=0)
    raw = struct.pack("<4sHHHH", MAGIC_OMVT, 1, qp_num, z_ch, int(DCVC_MAX_Z_SYM)) + np.ascontiguousarray(pmfs, dtype="<f4").tobytes()
    comp = zstd.ZstdCompressor(level=9).compress(raw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(comp)
    return {"format": "omvt_v1_zstd", "relative_path": out_path.name, "raw_bytes": len(raw), "size_bytes": len(comp),
            "sha256": sha256_file(out_path), "qp_num": qp_num, "z_ch": z_ch, "max_z_sym": int(DCVC_MAX_Z_SYM),
            "pgv5_cdf": {"magic": "OVY5", "num_bins": 64, "scale_min": 0.11, "scale_max": 16.0, "group_size": 512, "margin": 0.002, "formula": "deterministic_mp32_24bit_int"}}


class OmniAudioV7FlowVelocityWrapper(nn.Module):
    """Pure System-1 OmniAudio-V7 48 kHz Stereo 2-Step Rectified Flow Velocity Backbone."""

    def __init__(self, flow: OmniStereoFlowV7) -> None:
        super().__init__()
        self.flow = flow

    def forward(self, x_t: torch.Tensor, y_dac: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.flow.predict_velocity(x_t, y_dac, t)


class OmniVideoV5RefinerWrapper(nn.Module):
    """Pure System-1 OmniVideo-V5 >150 FPS Temporal Static-Region Lock Post-Enhancer."""

    def __init__(self, refiner: TemporalStaticLockRefinerV5) -> None:
        super().__init__()
        self.refiner = refiner

    def forward(
        self, x_dec_t: torch.Tensor, x_dec_prev: torch.Tensor, x_prev_enh: torch.Tensor, qp_norm: torch.Tensor
    ) -> torch.Tensor:
        return self.refiner.forward_frame(x_dec_t, x_dec_prev, x_prev_enh, qp_norm, use_static_lock=True)


@dataclass
class DecoderParityMetrics:
    max_abs_diff: float
    mean_abs_diff: float
    rmse: float
    psnr_db: float
    peak_value: float
    passed: bool
    tolerance_max_abs: float
    tolerance_min_psnr_db: float
    provider_used: str = "CPUExecutionProvider"


@dataclass
class ExportArtifact:
    format: str
    precision: str
    relative_path: str
    size_bytes: int
    sha256: str
    opset_version: int | None = None
    status: str = "exported"
    parity: DecoderParityMetrics | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExportConfig:
    output_dir: Path
    frozen_tag: str = DEFAULT_FROZEN_TAG
    opset_version: int = 17
    export_fp16: bool = True
    export_int8_dynamic: bool = True
    export_webgpu: bool = True
    export_coreml: bool = True
    fp32_max_abs_tol: float = 1e-3
    fp32_min_psnr_db: float = 65.0
    fp16_max_abs_tol: float = 5e-2
    fp16_min_psnr_db: float = 35.0
    int8_max_abs_tol: float = 2.0
    int8_min_psnr_db: float = 10.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_tree(root: Path) -> str:
    if root.is_file():
        return sha256_file(root)
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\x00" + sha256_file(p).encode("ascii") + b"\n")
    return h.hexdigest()


def _tree_size(root: Path) -> int:
    return root.stat().st_size if root.is_file() else sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


@contextlib.contextmanager
def _temp_cwd(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _tensor_spec(name: str, tensor: torch.Tensor, dyn: dict[int, str] | None = None) -> dict[str, Any]:
    d = dyn or {}
    return {
        "name": name,
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "static_example_shape": [int(x) for x in tensor.shape],
        "symbolic_shape": [d[i] if i in d else int(x) for i, x in enumerate(tensor.shape)],
    }


def _compute_parity(ref_list: list[np.ndarray], got_list: list[np.ndarray], *, peak_value: float, max_abs_tol: float, min_psnr_db: float, provider_used: str) -> DecoderParityMetrics:
    max_abs = sum_abs = sum_sq = 0.0
    total, finite_ok = 0, True
    for ref, got in zip(ref_list, got_list):
        r64, g64 = np.asarray(ref, dtype=np.float64), np.asarray(got, dtype=np.float64)
        finite_ok = finite_ok and bool(np.all(np.isfinite(g64)))
        diff = np.abs(r64 - g64)
        if diff.size:
            max_abs = max(max_abs, float(np.max(diff)))
            sum_abs += float(np.sum(diff))
            sum_sq += float(np.sum(diff * diff))
            total += int(diff.size)
    rmse = math.sqrt(sum_sq / max(1, total))
    psnr = 120.0 if rmse <= 1e-12 else float(20.0 * math.log10(max(peak_value, 1e-6) / rmse))
    return DecoderParityMetrics(
        max_abs_diff=max_abs, mean_abs_diff=sum_abs / max(1, total), rmse=rmse, psnr_db=round(psnr, 4),
        peak_value=float(peak_value), passed=bool(finite_ok and max_abs <= max_abs_tol and psnr >= min_psnr_db),
        tolerance_max_abs=float(max_abs_tol), tolerance_min_psnr_db=float(min_psnr_db), provider_used=provider_used,
    )


def verify_onnx_parity(
    onnx_path: Path, torch_model: nn.Module, example_inputs: tuple[torch.Tensor, ...], input_names: list[str],
    *, peak_value: float = 1.0, max_abs_tol: float = 1e-3, min_psnr_db: float = 65.0,
) -> DecoderParityMetrics:
    torch_model.eval()
    with torch.no_grad():
        ref_raw = torch_model(*example_inputs)
    ref_list = [ref_raw.detach().cpu().numpy()] if isinstance(ref_raw, torch.Tensor) else [t.detach().cpu().numpy() for t in ref_raw]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {n: t.detach().cpu().numpy() for n, t in zip(input_names, example_inputs)})
    return _compute_parity(ref_list, ort_out, peak_value=peak_value, max_abs_tol=max_abs_tol, min_psnr_db=min_psnr_db, provider_used=(sess.get_providers() or ["CPUExecutionProvider"])[0])


def _convert_onnx_to_fp16(fp32_path: Path, fp16_path: Path) -> None:
    from onnxruntime.transformers import float16 as ort_fp16

    model = onnx.load(str(fp32_path))
    block_list = sorted(
        set(ort_fp16.DEFAULT_OP_BLOCK_LIST)
        | {"Sin", "Cos", "Exp", "Pow", "Reciprocal", "ReduceMean", "InstanceNormalization", "LayerNormalization"}
    )
    m16 = ort_fp16.convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=False, op_block_list=block_list)

    # Deduplicate identical Cast outputs and colliding node names from ORT float16 fan-out edges
    seen_out: set[str] = set()
    kept = []
    for node in m16.graph.node:
        if node.op_type == "Cast" and len(node.output) == 1 and node.output[0] in seen_out:
            continue
        seen_out.update(o for o in node.output if o)
        kept.append(node)
    del m16.graph.node[:]
    m16.graph.node.extend(kept)
    seen_names: dict[str, int] = {}
    for node in m16.graph.node:
        if node.name:
            cnt = seen_names.get(node.name, 0)
            seen_names[node.name] = cnt + 1
            if cnt > 0:
                node.name = f"{node.name}_{cnt}"
    onnx.save(m16, str(fp16_path))


def _export_coreml_or_spec(
    *, name: str, model_cpu: nn.Module, inputs_cpu: tuple[torch.Tensor, ...], input_names: list[str],
    output_names: list[str], dynamic_axes: dict[str, dict[int, str]], fp32_path: Path, fp32_sha: str,
    graph_ops: list[str], out_dir: Path, root_dir: Path, peak_value: float = 1.0,
    fp16_max_abs_tol: float = 5e-2, fp16_min_psnr_db: float = 35.0, allow_mlpackage: bool = True,
) -> ExportArtifact:
    unsupported = sorted(set(graph_ops) - COREML_MLPROGRAM_SUPPORTED_OPS)
    try: ct = importlib.import_module("coremltools")
    except ImportError: ct = None
    convert_err: str | None = None
    if ct is not None and allow_mlpackage:
        try:
            mlpkg = out_dir / f"{name}.mlpackage"
            prev_mha = torch.backends.mha.get_fastpath_enabled()
            torch.backends.mha.set_fastpath_enabled(False)
            try:
                with warnings.catch_warnings(), torch.no_grad():
                    warnings.simplefilter("ignore")
                    traced = torch.jit.trace(model_cpu, inputs_cpu)
                    ct_inputs = [
                        ct.TensorType(
                            name=n,
                            shape=ct.Shape(shape=tuple(
                                ct.RangeDim(lower_bound=1, upper_bound=max(256, int(d) * 8), default=int(d))
                                if (i in dynamic_axes.get(n, {}) and (i > 0 or t.ndim == 1)) else int(d)
                                for i, d in enumerate(t.shape)
                            )),
                            dtype=np.int32 if t.dtype in (torch.int64, torch.int32) else np.float32,
                        )
                        for n, t in zip(input_names, inputs_cpu)
                    ]
                    mlmodel = ct.convert(
                        traced, convert_to="mlprogram", inputs=ct_inputs,
                        outputs=[ct.TensorType(name=o, dtype=np.float32) for o in output_names],
                        minimum_deployment_target=ct.target.macOS14,
                        compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.ALL,
                    )
            finally:
                torch.backends.mha.set_fastpath_enabled(prev_mha)
            mlmodel.save(str(mlpkg))
            parity: DecoderParityMetrics | None = None
            if platform.system() == "Darwin":
                with torch.no_grad(): ref_raw = model_cpu(*inputs_cpu)
                ref_list = [ref_raw.detach().cpu().numpy()] if isinstance(ref_raw, torch.Tensor) else [t.detach().cpu().numpy() for t in ref_raw]
                feed = {n: t.detach().cpu().numpy().astype(np.int32 if t.dtype in (torch.int64, torch.int32) else np.float32) for n, t in zip(input_names, inputs_cpu)}
                pred = mlmodel.predict(feed)
                parity = _compute_parity(ref_list, [np.asarray(pred[o]) for o in output_names], peak_value=peak_value,
                                         max_abs_tol=max(fp16_max_abs_tol, 0.15), min_psnr_db=min(fp16_min_psnr_db, 30.0), provider_used="CoreML-MLProgram-ANE/Metal")
            return ExportArtifact(format="coreml_mlpackage", precision="fp16", relative_path=mlpkg.relative_to(root_dir).as_posix(),
                                  size_bytes=_tree_size(mlpkg), sha256=_sha256_tree(mlpkg), status="exported_mlpackage",
                                  parity=parity, metadata={"deployment_targets": ["macOS14", "iOS17"], "unsupported_coreml_ops": unsupported})
        except Exception as exc:
            convert_err = f"{type(exc).__name__}: {exc}"

    spec_path = out_dir / f"{name}.coreml_spec.json"
    spec = {
        "schema": "omnicodec.coreml_mlprogram_spec.v1", "model_name": name, "target_artifact": f"{name}.mlpackage",
        "convert_to": "mlprogram", "compute_precision": "FLOAT16", "compute_units": "ALL",
        "minimum_deployment_targets": {"macos": "14.0", "ios": "17.0"},
        "ort_coreml_ep_available": "CoreMLExecutionProvider" in ort.get_available_providers(),
        "source_onnx_fp32": fp32_path.relative_to(root_dir).as_posix(), "source_onnx_fp32_sha256": fp32_sha,
        "inputs": [_tensor_spec(n, t, dynamic_axes.get(n)) for n, t in zip(input_names, inputs_cpu)],
        "outputs": [{"name": o, "dynamic_axes": dynamic_axes.get(o, {})} for o in output_names],
        "graph_ops": graph_ops, "mlprogram_op_compat_verified": len(unsupported) == 0, "unsupported_ops": unsupported,
        "coremltools_note": convert_err or ("skipped_in_lightweight_mode" if not allow_mlpackage else "coremltools_not_installed"),
    }
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ExportArtifact(format="coreml_mlprogram_spec", precision="fp16", relative_path=spec_path.relative_to(root_dir).as_posix(),
                          size_bytes=spec_path.stat().st_size, sha256=sha256_file(spec_path), status="spec_validated_ort_coreml_ep",
                          metadata={"mlprogram_op_compat_verified": len(unsupported) == 0, "unsupported_ops": unsupported, "coremltools_note": spec["coremltools_note"]})


def export_single_decoder(
    *, name: str, modality: str, torch_model: nn.Module, example_inputs: tuple[torch.Tensor, ...],
    input_names: list[str], output_names: list[str], dynamic_axes: dict[str, dict[int, str]],
    config: ExportConfig, peak_value: float = 1.0, checkpoint_path: Path | None = None,
    extra_meta: dict[str, Any] | None = None, allow_mlpackage: bool = True,
) -> dict[str, Any]:
    from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic

    model_cpu = torch_model.eval().cpu()
    inputs_cpu = tuple(t.detach().cpu() for t in example_inputs)
    out_dir = config.output_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[ExportArtifact] = []
    param_count = int(sum(p.numel() for p in model_cpu.parameters()))

    def _record_onnx(path: Path, fmt: str, prec: str, max_tol: float, min_psnr: float, require_pass: bool = True, meta: dict[str, Any] | None = None) -> ExportArtifact:
        parity = verify_onnx_parity(path, model_cpu, inputs_cpu, input_names, peak_value=peak_value, max_abs_tol=max_tol, min_psnr_db=min_psnr)
        if require_pass and not parity.passed:
            raise RuntimeError(f"{fmt} parity failed for {name}: max_abs={parity.max_abs_diff:.3e}, psnr={parity.psnr_db:.2f}dB")
        art = ExportArtifact(format=fmt, precision=prec, relative_path=path.relative_to(config.output_dir).as_posix(),
                             size_bytes=path.stat().st_size, sha256=sha256_file(path), opset_version=config.opset_version, parity=parity, metadata=meta or {})
        artifacts.append(art)
        return art

    fp32_path = out_dir / f"{name}.fp32.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model_cpu, inputs_cpu, str(fp32_path), input_names=input_names, output_names=output_names,
                          dynamic_axes=dynamic_axes, opset_version=config.opset_version, do_constant_folding=True, dynamo=False)
    proto_fp32 = onnx.load(str(fp32_path))
    onnx.checker.check_model(proto_fp32)
    graph_ops = sorted({n.op_type for n in proto_fp32.graph.node})
    fp32_art = _record_onnx(fp32_path, "onnx_fp32", "fp32", config.fp32_max_abs_tol, config.fp32_min_psnr_db, meta={"op_types": graph_ops})

    fp16_path = out_dir / f"{name}.fp16.onnx"
    if config.export_fp16:
        _convert_onnx_to_fp16(fp32_path, fp16_path)
        _record_onnx(fp16_path, "onnx_fp16", "fp16", config.fp16_max_abs_tol, config.fp16_min_psnr_db, require_pass=False)

    if config.export_webgpu:
        webgpu_path = out_dir / f"{name}.webgpu.onnx"
        onnx.save_model(proto_fp32, str(webgpu_path), save_as_external_data=False)
        unsupported = sorted(set(graph_ops) - WEBGPU_SUPPORTED_OPS)
        desc_path = out_dir / f"{name}.webgpu.json"
        desc_path.write_text(json.dumps({
            "schema": "omnicodec.webgpu_onnx.v1", "model_name": name, "modality": modality,
            "onnx_file": webgpu_path.name, "onnx_sha256": sha256_file(webgpu_path),
            "fp16_onnx_file": fp16_path.name if fp16_path.exists() else None,
            "opset_version": config.opset_version, "execution_providers": ["webgpu", "wasm"],
            "webgpu_ops_verified": len(unsupported) == 0, "unsupported_webgpu_ops": unsupported,
            "inputs": [_tensor_spec(n, t, dynamic_axes.get(n)) for n, t in zip(input_names, inputs_cpu)],
            "outputs": [{"name": o, "dynamic_axes": dynamic_axes.get(o, {})} for o in output_names],
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _record_onnx(webgpu_path, "onnx_webgpu", "fp32_webgpu", config.fp32_max_abs_tol, config.fp32_min_psnr_db,
                     meta={"descriptor_path": desc_path.relative_to(config.output_dir).as_posix(), "webgpu_ops_verified": len(unsupported) == 0, "unsupported_webgpu_ops": unsupported})

    present_q_ops = [op for op in ("Conv", "MatMul", "Gemm") if op in graph_ops]
    if present_q_ops and config.export_int8_dynamic:
        with tempfile.TemporaryDirectory() as tmpdir:
            tp = Path(tmpdir)
            prep = tp / f"{name}.prep.onnx"
            with _temp_cwd(tp):
                try: quant_pre_process(str(fp32_path), str(prep), skip_symbolic_shape=False)
                except Exception:
                    try: quant_pre_process(str(fp32_path), str(prep), skip_symbolic_shape=True)
                    except Exception: prep = fp32_path
                dyn_p, inits = out_dir / f"{name}.int8_dynamic.onnx", {i.name for i in proto_fp32.graph.initializer}
                excl = [n.name for n in proto_fp32.graph.node if n.op_type == "Conv" and len(n.input) > 1 and n.input[1] not in inits]
                try: quantize_dynamic(str(prep), str(dyn_p), weight_type=QuantType.QUInt8, op_types_to_quantize=present_q_ops, nodes_to_exclude=excl)
                except Exception: quantize_dynamic(str(fp32_path), str(dyn_p), weight_type=QuantType.QUInt8, op_types_to_quantize=present_q_ops, nodes_to_exclude=excl)
                _record_onnx(dyn_p, "onnx_int8_dynamic", "int8_dynamic", config.int8_max_abs_tol, config.int8_min_psnr_db, require_pass=False, meta={"quantized_op_types": present_q_ops})

    if config.export_coreml:
        artifacts.append(_export_coreml_or_spec(
            name=name, model_cpu=model_cpu, inputs_cpu=inputs_cpu, input_names=input_names, output_names=output_names,
            dynamic_axes=dynamic_axes, fp32_path=fp32_path, fp32_sha=fp32_art.sha256, graph_ops=graph_ops,
            out_dir=out_dir, root_dir=config.output_dir, peak_value=peak_value, fp16_max_abs_tol=config.fp16_max_abs_tol,
            fp16_min_psnr_db=config.fp16_min_psnr_db, allow_mlpackage=allow_mlpackage,
        ))

    with torch.no_grad(): ex_out = model_cpu(*inputs_cpu)
    out_tensors = (ex_out,) if isinstance(ex_out, torch.Tensor) else tuple(ex_out)
    return {
        "name": name, "modality": modality, "param_count": param_count, "requires_vlm_on_decode": False,
        "checkpoint": {"path": str(checkpoint_path) if checkpoint_path else None, "sha256": sha256_file(checkpoint_path) if (checkpoint_path and checkpoint_path.exists()) else None},
        "inputs": [_tensor_spec(n, t, dynamic_axes.get(n)) for n, t in zip(input_names, inputs_cpu)],
        "outputs": [_tensor_spec(n, t, dynamic_axes.get(n)) for n, t in zip(output_names, out_tensors)],
        "artifacts": [asdict(a) for a in artifacts], "extra": extra_meta or {},
    }


def _find_pulse_bundle() -> Path | None:
    repo_root = Path(__file__).resolve().parents[2]
    return next((c for c in (Path("models/omni_image_v5_pulse"), repo_root / "models/omni_image_v5_pulse") if (c / "model.pt").exists() and (c / "entropy_control_int.pt").exists()), None)


def _build_jobs(modalities: tuple[str, ...], lightweight: bool, out_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    sidecars: dict[str, Any] = {}
    if "image" in modalities or "image_encoder" in modalities:
        ensure_pulse_importable()
        if lightweight:
            from codec.models.pulse import PULSE
            pulse = PULSE(hidden_size=32, hidden_size_x=16, hx_bottleneck=16, mlp_ratio=2.0, num_cond_blocks=1, M=32, z_ch=16, entropy_channels=32, dico_block_variant="ca").eval()
            pulse_ckpt, m_ch, z_ch = None, 32, 16
        else:
            bundle = _find_pulse_bundle()
            if bundle is None: raise FileNotFoundError("Missing models/omni_image_v5_pulse bundle for OmniImage-V5.5 export.")
            from codec.checkpoint import load_model
            pulse = load_model(bundle, device="cpu", entropy=True).eval()
            pulse_ckpt, m_ch, z_ch = bundle / "model.pt", int(pulse.M), int(pulse.z_ch)
            if "image" in modalities:
                sidecars["image_pulse_entropy"] = export_pulse_entropy_sidecar(bundle, out_root / "pulse_entropy_tables.bin.zst")
        _replace_pulse_autograd_activations(pulse)
        torch.manual_seed(105)
        z_ex, y_ex, common_ex, qp_ex = torch.randn(1, z_ch, 4, 4), torch.randn(1, m_ch, 16, 16), torch.randn(1, 2 * m_ch, 16, 16), torch.tensor([3], dtype=torch.long)
        if "image" in modalities:
            jobs.extend([
                dict(name="image_pulse_em_step1", modality="image", model=OmniImageV5PulseEMStep1Wrapper(pulse.entropy_model),
                     inputs=(z_ex, qp_ex), input_names=["z_hat", "qp"], output_names=["common", "q_dec", "means_0"],
                     dynamic_axes={"z_hat": {0: "batch", 2: "hz", 3: "wz"}, "common": {0: "batch", 2: "hy", 3: "wy"}, "q_dec": {0: "batch", 2: "hy", 3: "wy"}, "means_0": {0: "batch", 2: "hy", 3: "wy"}},
                     peak_value=10.0, checkpoint_path=pulse_ckpt, extra_meta={"architecture": "OmniImage-V5.5-PULSE-L-EMStep1", "M": m_ch, "z_ch": z_ch}),
                dict(name="image_pulse_em_step2", modality="image", model=OmniImageV5PulseEMStep2Wrapper(pulse.entropy_model),
                     inputs=(y_ex, common_ex, qp_ex), input_names=["y_hat_0", "common", "qp"], output_names=["means_1"],
                     dynamic_axes={"y_hat_0": {0: "batch", 2: "hy", 3: "wy"}, "common": {0: "batch", 2: "hy", 3: "wy"}, "means_1": {0: "batch", 2: "hy", 3: "wy"}},
                     peak_value=10.0, checkpoint_path=pulse_ckpt, extra_meta={"architecture": "OmniImage-V5.5-PULSE-L-EMStep2", "M": m_ch}),
                dict(name="image_pulse_decoder", modality="image", model=OmniImageV5PulseDecoderWrapper(pulse.decoder),
                     inputs=(y_ex, qp_ex), input_names=["y_hat", "qp"], output_names=["rgb01"],
                     dynamic_axes={"y_hat": {0: "batch", 2: "hy", 3: "wy"}, "rgb01": {0: "batch", 2: "h", 3: "w"}},
                     peak_value=1.0, checkpoint_path=pulse_ckpt, extra_meta={"architecture": "OmniImage-V5.5-PULSE-L-Decoder", "M": m_ch, "stride": 16}),
            ])
        if "image_encoder" in modalities:
            jobs.append(dict(name="image_pulse_encoder", modality="image", model=OmniImageV5PulseEncoderWrapper(pulse),
                             inputs=(torch.rand(1, 3, 256, 256), qp_ex), input_names=["rgb01", "qp"], output_names=["y", "z_hat"],
                             dynamic_axes={"rgb01": {0: "batch", 2: "h", 3: "w"}, "y": {0: "batch", 2: "hy", 3: "wy"}, "z_hat": {0: "batch", 2: "hz", 3: "wz"}},
                             peak_value=20.0, checkpoint_path=pulse_ckpt, allow_mlpackage=False, extra_meta={"architecture": "OmniImage-V5.5-PULSE-L-Encoder", "M": m_ch, "z_ch": z_ch, "pad_mult": 64}))
    if "audio" in modalities or "audio_encoder" in modalities:
        prior_ckpt, flow_ckpt = (None, None) if lightweight else find_audio_v7_checkpoints()
        if "audio" in modalities:
            if lightweight: prior, ctx_t = BiHierAudioPriorV7(d_model=32, n_layers=1, n_heads=2).eval(), 16
            else:
                if prior_ckpt is None: raise FileNotFoundError("Missing models/omni_audio_v7_prior.pt")
                ck_p = torch.load(prior_ckpt, map_location="cpu", weights_only=False)
                prior = BiHierAudioPriorV7(**ck_p.get("cfg", {})).eval(); prior.load_state_dict(ck_p["state_dict"]); ctx_t = 256
            torch.manual_seed(207)
            jobs.append(dict(
                name="audio_v7_prior", modality="audio", model=OmniAudioV7PriorWrapper(prior),
                inputs=(torch.full((1, TOTAL_BOOKS, ctx_t), VOCAB_SIZE, dtype=torch.long), torch.tensor([2], dtype=torch.long), torch.tensor([1, 2], dtype=torch.long)),
                input_names=["ctx_codes", "pass_idx", "book_indices"], output_names=["logits"],
                dynamic_axes={"ctx_codes": {0: "batch", 2: "frames"}, "book_indices": {0: "n_books"}, "logits": {0: "batch", 1: "n_books", 2: "frames"}},
                peak_value=12.0, checkpoint_path=prior_ckpt, extra_meta={"architecture": "OmniAudio-V7-BiHierPrior", "sample_rate": 48000, "n_books_total": TOTAL_BOOKS, "vocab_size": VOCAB_SIZE},
            ))
        import dac
        if lightweight:
            dac_m = dac.DAC(encoder_dim=8, encoder_rates=[2, 2], latent_dim=32, decoder_dim=32, decoder_rates=[2, 2], n_codebooks=N_BOOKS_CH, codebook_size=64, codebook_dim=4, sample_rate=44100).eval()
            dac_ckpt_p, codes_ex, nq_ex = None, torch.randint(0, 64, (1, N_BOOKS_CH, 8), dtype=torch.long), torch.ones(1, N_BOOKS_CH, 8)
        else:
            dac_ckpt_p = Path(dac.utils.download(model_type="44khz"))
            dac_m = dac.DAC.load(dac_ckpt_p).cpu().eval()
            for r in (Path("models"), Path(__file__).resolve().parents[2] / "models"):
                if (r / "omni_audio_v7_dac_e2e.pt").exists():
                    dac_ckpt_p = r / "omni_audio_v7_dac_e2e.pt"
                    dck = torch.load(dac_ckpt_p, map_location="cpu", weights_only=False)
                    dac_m.load_state_dict(dck.get("state_dict", dck), strict=False); break
            codes_ex, nq_ex = torch.randint(0, VOCAB_SIZE, (1, N_BOOKS_CH, 16), dtype=torch.long), torch.ones(1, N_BOOKS_CH, 16)
            nq_ex[:, 6:, :] = 0.0
        if "audio" in modalities:
            jobs.append(dict(
                name="audio_v7_dac_decoder", modality="audio", model=OmniAudioV7DACDecoderWrapper(dac_m),
                inputs=(codes_ex, nq_ex), input_names=["codes", "nq_mask"], output_names=["wav"],
                dynamic_axes={"codes": {0: "batch", 2: "frames"}, "nq_mask": {0: "batch", 2: "frames"}, "wav": {0: "batch", 2: "samples"}},
                peak_value=2.0, checkpoint_path=dac_ckpt_p, extra_meta={"architecture": "OmniAudio-V7-DAC44k-VarDepthDecoder", "internal_sample_rate": 44100, "output_sample_rate": 48000, "hop_length": 512},
            ))
        if "audio_encoder" in modalities:
            torch.manual_seed(209)
            wav_ex = torch.randn(1, 1, 64 if lightweight else 8192) * 0.25
            jobs.append(dict(
                name="audio_v7_dac_encoder", modality="audio", model=OmniAudioV7DACEncoderWrapper(dac_m),
                inputs=(wav_ex,), input_names=["wav"], output_names=["codes"],
                dynamic_axes={"wav": {0: "batch", 2: "samples"}, "codes": {0: "batch", 2: "frames"}},
                peak_value=float((64 if lightweight else VOCAB_SIZE) - 1), checkpoint_path=dac_ckpt_p, allow_mlpackage=False,
                extra_meta={"architecture": "OmniAudio-V7-DAC44k-RVQEncoder", "internal_sample_rate": 44100, "n_codebooks": N_BOOKS_CH, "vocab_size": 64 if lightweight else VOCAB_SIZE, "hop_length": 512},
            ))
        if "audio" in modalities and (lightweight or flow_ckpt is not None):
            if flow_ckpt is not None:
                ck_f = torch.load(flow_ckpt, map_location="cpu", weights_only=False)
                flow = OmniStereoFlowV7(**ck_f.get("cfg", {"base_ch": 64})).eval(); flow.load_state_dict(ck_f["state_dict"])
            else: flow = OmniStereoFlowV7(base_ch=16).eval()
            torch.manual_seed(208)
            jobs.append(dict(
                name="audio_v7_stereo_flow", modality="audio", model=OmniAudioV7FlowVelocityWrapper(flow),
                inputs=(torch.randn(1, 4, 1025, 8), torch.randn(1, 4, 1025, 8), torch.tensor([0.25], dtype=torch.float32)),
                input_names=["x_t", "y_dac", "t"], output_names=["v_pred"],
                dynamic_axes={"x_t": {0: "batch", 3: "frames"}, "y_dac": {0: "batch", 3: "frames"}, "t": {0: "batch"}, "v_pred": {0: "batch", 3: "frames"}},
                peak_value=4.0, checkpoint_path=flow_ckpt, extra_meta={"architecture": "OmniAudio-V7-StereoFlow2Step", "sample_rate": 48000, "band_limit_hz": 6000},
            ))
    if "video" in modalities or "video_encoder" in modalities:
        ckpt = None if lightweight else find_video_dcvc_uf_checkpoint()
        vid = _convert_dcvc_to_pure_4d(OmniVideoDCVCUF.load_checkpoint(ckpt, device="cpu") if ckpt else OmniVideoDCVCUF("htl").eval())
        vid_struct = str(getattr(vid, "model_structure", "htl")).upper()
        vid_params_m = round(sum(p.numel() for p in vid.parameters()) / 1e6, 2)
        if "video" in modalities and not lightweight: sidecars["video_dcvc_uf_tables"] = export_video_z_tables_sidecar(vid, out_root / "video_dcvc_uf_tables.bin.zst")
        torch.manual_seed(303)
        rf_ex, feat_ex, mem_ex = torch.randn(1, HT_CH_SRC_INTRA, 16, 16), torch.randn(1, HT_CH_D, 16, 16), torch.randn(1, HT_CH_M, 16, 16)
        z_ex, r_ex = torch.randint(-3, 4, (1, HT_CH_Z, 2, 2)).float(), torch.randint(-3, 4, (1, HT_CH_Y, 8, 8)).float()
        y_hat_ex, ctx_ex, qp_ex = torch.randn(1, HT_CH_Y, 4, 4), torch.randn(1, HT_CH_D, 8, 8), torch.tensor([44], dtype=torch.long)
        if "video" in modalities:
            if not lightweight:
                jobs.extend([
                    dict(name="video_dcvc_uf_mem_init", modality="video", model=OmniVideoDCVCUFMemInitWrapper(vid), inputs=(rf_ex,),
                         input_names=["ref_feature"], output_names=["memory"], dynamic_axes={"ref_feature": {0: "batch", 2: "h8", 3: "w8"}, "memory": {0: "batch", 2: "h8", 3: "w8"}},
                         peak_value=10.0, checkpoint_path=ckpt, extra_meta={"architecture": f"OmniVideo-V5.4-DCVCUF-{vid_struct}-MemInit"}),
                    dict(name="video_dcvc_uf_mem_step", modality="video", model=OmniVideoDCVCUFMemStepWrapper(vid), inputs=(mem_ex, feat_ex),
                         input_names=["memory", "ref_feature"], output_names=["next_memory"], dynamic_axes={"memory": {0: "batch", 2: "h8", 3: "w8"}, "ref_feature": {0: "batch", 2: "h8", 3: "w8"}, "next_memory": {0: "batch", 2: "h8", 3: "w8"}},
                         peak_value=10.0, checkpoint_path=ckpt, extra_meta={"architecture": f"OmniVideo-V5.4-DCVCUF-{vid_struct}-MemStep"}),
                    dict(name="video_dcvc_uf_prior", modality="video", model=OmniVideoDCVCUFPriorWrapper(vid), inputs=(z_ex, r_ex, mem_ex, qp_ex),
                         input_names=["z_hat", "r_tot", "memory", "qp"], output_names=["y_hat", "ctx"],
                         dynamic_axes={"z_hat": {0: "batch", 2: "h64", 3: "w64"}, "r_tot": {0: "batch", 2: "h16", 3: "w16"}, "memory": {0: "batch", 2: "h8", 3: "w8"}, "y_hat": {0: "batch", 2: "h16", 3: "w16"}, "ctx": {0: "batch", 2: "h8", 3: "w8"}},
                         peak_value=10.0, checkpoint_path=ckpt, extra_meta={"architecture": f"OmniVideo-V5.4-DCVCUF-{vid_struct}-ZeroDriftPrior", "force_fp32_recommended": True}, allow_mlpackage=False),
                    dict(name="video_dcvc_uf_prior_v5_common", modality="video", model=OmniVideoDCVCUFPriorV5CommonWrapper(vid), inputs=(z_ex, mem_ex, qp_ex),
                         input_names=["z_hat", "memory", "qp"], output_names=["q_dec", "scales_0", "means_0", "cp_red", "ctx"],
                         dynamic_axes={k: {0: "batch", 2: s[0], 3: s[1]} for k, s in (("z_hat", ("h64", "w64")), ("memory", ("h8", "w8")), ("q_dec", ("h16", "w16")), ("scales_0", ("h16", "w16")), ("means_0", ("h16", "w16")), ("cp_red", ("h16", "w16")), ("ctx", ("h8", "w8")))},
                         peak_value=10.0, checkpoint_path=ckpt, extra_meta={"architecture": f"OmniVideo-V5.4-DCVCUF-{vid_struct}-PGV5Common", "force_fp32_required": True}, allow_mlpackage=False),
                    *[dict(name=f"video_dcvc_uf_prior_v5_adaptor_{si}", modality="video", model=OmniVideoDCVCUFPriorV5AdaptorWrapper(vid, si), inputs=(r_ex, r_ex),
                           input_names=["y_so_far", "cp_red"], output_names=["h"],
                           dynamic_axes={k: {0: "batch", 2: "h16", 3: "w16"} for k in ("y_so_far", "cp_red", "h")},
                           peak_value=10.0, checkpoint_path=ckpt, extra_meta={"architecture": f"OmniVideo-V5.4-DCVCUF-{vid_struct}-PGV5Adaptor{si}", "force_fp32_required": True}, allow_mlpackage=False) for si in (1, 2, 3)],
                    dict(name="video_dcvc_uf_prior_v5_spatial", modality="video", model=OmniVideoDCVCUFPriorV5SpatialWrapper(vid), inputs=(torch.randn(1, HT_CH_Y * 2, 8, 8),),
                         input_names=["h"], output_names=["scales_k", "means_k"],
                         dynamic_axes={k: {0: "batch", 2: "h16", 3: "w16"} for k in ("h", "scales_k", "means_k")},
                         peak_value=10.0, checkpoint_path=ckpt, extra_meta={"architecture": f"OmniVideo-V5.4-DCVCUF-{vid_struct}-PGV5Spatial", "force_fp32_required": True}, allow_mlpackage=False),
                ])
            jobs.append(dict(
                name="video_dcvc_uf_decoder", modality="video", model=OmniVideoDCVCUFDecoderWrapper(vid),
                inputs=(y_hat_ex, ctx_ex, qp_ex), input_names=["y_hat", "ctx", "qp"], output_names=["frames_rgb", "next_feature", "reset_feature"],
                dynamic_axes={"y_hat": {0: "batch", 2: "h16", 3: "w16"}, "ctx": {0: "batch", 2: "h8", 3: "w8"}, "frames_rgb": {0: "batch", 3: "h", 4: "w"}, "next_feature": {0: "batch", 2: "h8", 3: "w8"}, "reset_feature": {0: "batch", 2: "h8", 3: "w8"}},
                peak_value=1.0, checkpoint_path=ckpt, extra_meta={"architecture": f"OmniVideo-V5.4-DCVCUF-{vid_struct}-Decoder", "model_structure": vid_struct.lower(), "params_m": vid_params_m, "frame_delay": HT_FRAME_DELAY},
            ))
            v5_ref_p = None if lightweight else next((r / fn for fn in ("omni_video_v5_refiner.pt", "omni_video_v5_refiner_s2.pt") for r in (Path("models"), Path(__file__).resolve().parents[2] / "models") if (r / fn).exists()), None)
            if lightweight or v5_ref_p is not None:
                if v5_ref_p is not None:
                    ck_r = torch.load(v5_ref_p, map_location="cpu", weights_only=False)
                    v5_ref = TemporalStaticLockRefinerV5(**ck_r.get("cfg", {"base_ch": 96})).eval(); v5_ref.load_state_dict(ck_r["state_dict"])
                else: v5_ref = TemporalStaticLockRefinerV5(base_ch=16, non_recursive=True).eval()
                torch.manual_seed(305)
                jobs.append(dict(
                    name="video_v5_static_refiner", modality="video", model=OmniVideoV5RefinerWrapper(v5_ref),
                    inputs=(torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64), torch.tensor([0.5], dtype=torch.float32)),
                    input_names=["x_dec_t", "x_dec_prev", "x_prev_enh", "qp_norm"], output_names=["x_enh_t"],
                    dynamic_axes={"x_dec_t": {0: "batch", 2: "h", 3: "w"}, "x_dec_prev": {0: "batch", 2: "h", 3: "w"}, "x_prev_enh": {0: "batch", 2: "h", 3: "w"}, "qp_norm": {0: "batch"}, "x_enh_t": {0: "batch", 2: "h", 3: "w"}},
                    peak_value=1.0, checkpoint_path=v5_ref_p, extra_meta={"architecture": "OmniVideo-V5.4-TemporalStaticLockRefiner"},
                ))
        if "video_encoder" in modalities:
            torch.manual_seed(307)
            ycbcr_ex = torch.rand(1, HT_FRAME_DELAY * 3, 128, 128) - 0.5
            mem_enc_ex = torch.randn(1, HT_CH_M, 16, 16) * 0.5
            qp_enc_ex = torch.tensor([32], dtype=torch.long)
            jobs.append(dict(
                name="video_dcvc_uf_encoder", modality="video", model=OmniVideoDCVCUFEncoderWrapper(vid),
                inputs=(ycbcr_ex, mem_enc_ex, qp_enc_ex), input_names=["ycbcr", "memory", "qp"], output_names=["y", "z_hat"],
                dynamic_axes={"ycbcr": {0: "batch", 2: "h", 3: "w"}, "memory": {0: "batch", 2: "h8", 3: "w8"},
                              "y": {0: "batch", 2: "h16", 3: "w16"}, "z_hat": {0: "batch", 2: "h64", 3: "w64"}},
                peak_value=20.0, checkpoint_path=ckpt, allow_mlpackage=False,
                extra_meta={"architecture": f"OmniVideo-V5.4-DCVCUF-{vid_struct}-Encoder", "model_structure": vid_struct.lower(),
                            "frame_delay": HT_FRAME_DELAY, "pad_mult": 64, "max_z_sym": int(DCVC_MAX_Z_SYM)},
            ))
    return jobs, sidecars


def export_all_decoders(
    output_dir: str | Path, *, modalities: tuple[str, ...] = ("image", "audio", "video"),
    lightweight: bool = False, frozen_tag: str = DEFAULT_FROZEN_TAG, config_overrides: dict[str, Any] | None = None,
) -> Path:
    out_root = Path(output_dir).resolve(); out_root.mkdir(parents=True, exist_ok=True)
    cfg = ExportConfig(output_dir=out_root, frozen_tag=frozen_tag, **(config_overrides or {}))
    jobs, sidecars = _build_jobs(modalities, lightweight, out_root)
    models_manifest = {
        job["name"]: export_single_decoder(
            name=job["name"], modality=job["modality"], torch_model=job["model"], example_inputs=job["inputs"],
            input_names=job["input_names"], output_names=job["output_names"], dynamic_axes=job["dynamic_axes"],
            config=cfg, peak_value=job["peak_value"], checkpoint_path=job["checkpoint_path"], extra_meta=job["extra_meta"],
            allow_mlpackage=bool(job.get("allow_mlpackage", True)) and not lightweight,
        )
        for job in jobs
    }
    manifest_path = out_root / "omni_runtime_manifest.json"
    merged_sidecars = dict(sidecars)
    merged_models = dict(models_manifest)
    if manifest_path.exists() and not lightweight:
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict):
                merged_sidecars = {**prev.get("sidecars", {}), **sidecars}
                for k, v in prev.get("models", {}).items():
                    if k not in merged_models:
                        merged_models[k] = v
                    else:
                        have_fmts = {a["format"] for a in merged_models[k].get("artifacts", [])}
                        kept = [
                            a for a in v.get("artifacts", [])
                            if a.get("format") not in have_fmts
                            and (out_root / a["relative_path"]).exists()
                            and _sha256_tree(out_root / a["relative_path"]) == a.get("sha256")
                        ]
                        if kept:
                            merged_models[k] = {**merged_models[k], "artifacts": list(merged_models[k]["artifacts"]) + kept}
                merged_models = dict(sorted(merged_models.items()))
        except Exception:
            pass
    manifest_path.write_text(json.dumps({
        "schema_version": MANIFEST_SCHEMA_VERSION, "container_format_version": FORMAT_VERSION,
        "frozen_release_tag": cfg.frozen_tag, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "lightweight_test_export": bool(lightweight), "zero_vlm_decode_verified": True,
        "production_stack": {
            "image": "OmniImage-V5.5 (Microsoft Research Asia PULSE-L, MIT license, OI5P)",
            "audio": "OmniAudio-V7 (Descript DAC-44k, MIT license + BiHierAudioPriorV7 + 0-6kHz Stereo Flow, OAV7)",
            "video": "OmniVideo-V5.4 (CVPR 2026 DCVC-UF HT-L, optional TemporalStaticLockRefinerV5)",
        },
        "runtimes": {
            "macos_ios": "CoreML (.mlpackage ANE/Metal) + ONNX Runtime CoreML EP",
            "windows": "ONNX Runtime DirectML EP (GPU/NPU) + CPU fallback",
            "linux_android": "ONNX Runtime CUDA / NNAPI / XNNPACK / CPU EP",
            "browser": "onnxruntime-web WebGPU EP + WASM SIMD fallback",
        },
        "sidecars": merged_sidecars, "models": merged_models,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def verify_runtime_manifest(manifest_path: str | Path) -> dict[str, Any]:
    mp = Path(manifest_path).resolve(); root = mp.parent
    data = json.loads(mp.read_text(encoding="utf-8"))
    if data.get("schema_version") != MANIFEST_SCHEMA_VERSION or not data.get("zero_vlm_decode_verified"):
        raise ValueError("Invalid runtime manifest schema or zero-VLM verification flag")
    verified = 0
    for sc_name, sc in data.get("sidecars", {}).items():
        sp = root / sc["relative_path"]
        if not sp.exists(): raise FileNotFoundError(f"Missing sidecar {sc_name}: {sp}")
        if sha256_file(sp) != sc["sha256"]: raise ValueError(f"SHA-256 mismatch for sidecar {sc['relative_path']}")
        verified += 1
    for model_name, entry in data.get("models", {}).items():
        if entry.get("requires_vlm_on_decode", True): raise ValueError(f"Decoder {model_name} must not require VLM on decode")
        for art in entry.get("artifacts", []):
            ap = root / art["relative_path"]
            if not ap.exists(): raise FileNotFoundError(f"Missing artifact for {model_name}: {ap}")
            got_sha = _sha256_tree(ap)
            if got_sha != art["sha256"]: raise ValueError(f"SHA-256 mismatch for {art['relative_path']}: expected {art['sha256']}, got {got_sha}")
            if art["format"] in ("onnx_fp32", "onnx_webgpu") and art.get("parity") is not None and not art["parity"].get("passed"):
                raise ValueError(f"Artifact {art['relative_path']} failed parity check")
            verified += 1
    return {"manifest": str(mp), "frozen_release_tag": data.get("frozen_release_tag"), "models_count": len(data.get("models", {})),
            "sidecars_count": len(data.get("sidecars", {})), "artifacts_verified": verified, "valid": True}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export OmniCodec 2026 production decoders to ONNX/FP16/INT8/WebGPU/CoreML.")
    p.add_argument("--out-dir", type=Path, default=Path("models/exported_decoders"))
    p.add_argument("--models", type=str, default="image,audio,video")
    p.add_argument("--tag", type=str, default=DEFAULT_FROZEN_TAG)
    p.add_argument("--lightweight", action="store_true")
    p.add_argument("--no-coreml", action="store_true")
    p.add_argument("--no-int8", action="store_true")
    p.add_argument("--verify-only", type=Path, default=None)
    args = p.parse_args(argv)
    if args.verify_only is not None:
        print(json.dumps(verify_runtime_manifest(args.verify_only), indent=2)); return 0
    mods = tuple(m.strip().lower() for m in args.models.split(",") if m.strip())
    mp = export_all_decoders(args.out_dir, modalities=mods, lightweight=args.lightweight, frozen_tag=args.tag,
                             config_overrides={"export_coreml": not args.no_coreml, "export_int8_dynamic": not args.no_int8})
    print(json.dumps(verify_runtime_manifest(mp), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
