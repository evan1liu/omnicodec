"""Fast GPU YUV (NV12 / P010LE 10-bit HDR) <-> DCVC-UF YCbCr conversions."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


@torch.no_grad()
def nv12_batch_to_dcvc_ycbcr(nv12_u8: torch.Tensor, oh: int, ow: int, full_range: bool = False, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert raw `(N, oh + ceil(oh/2), ow)` uint8 BT.709 NV12 on GPU -> padded `(N, 3, pH, pW)` YCbCr [-0.5, 0.5]."""
    if ow % 2 != 0:
        raise ValueError(f"nv12_batch_to_dcvc_ycbcr requires even width, got {ow}")
    n, ch = int(nv12_u8.shape[0]), (oh + 1) // 2
    y_u8 = nv12_u8[:, :oh, :].float()
    uv_up = F.interpolate(nv12_u8[:, oh : oh + ch, :].reshape(n, ch, ow // 2, 2).permute(0, 3, 1, 2).float(), size=(oh, ow), mode="bilinear", align_corners=False)
    y = ((y_u8 / 255.0 - 0.5) if full_range else ((y_u8 - 16.0) * (1.0 / 219.0) - 0.5)).unsqueeze(1)
    uv = (uv_up / 255.0 - 0.5) if full_range else ((uv_up - 128.0) * (1.0 / 224.0))
    ycbcr = torch.cat((y, uv), dim=1).clamp(-0.5, 0.5)
    pad_r, pad_b = (64 - (ow % 64)) % 64, (64 - (oh % 64)) % 64
    return (F.pad(ycbcr, (0, pad_r, 0, pad_b), mode="replicate") if (pad_r or pad_b) else ycbcr).to(dtype=dtype)


@torch.no_grad()
def p010le_batch_to_dcvc_ycbcr(p010_u16: torch.Tensor, oh: int, ow: int, *, full_range: bool = False, matrix: str = "bt2020", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert raw `(N, oh + ceil(oh/2), ow)` uint16/int16 P010LE 10-bit HDR directly on GPU -> BT.709 DCVC YCbCr [-0.5, 0.5]."""
    if ow % 2 != 0:
        raise ValueError(f"p010le_batch_to_dcvc_ycbcr requires even width, got {ow}")
    n, ch = int(p010_u16.shape[0]), (oh + 1) // 2
    raw10 = (p010_u16.to(torch.int32) & 0xFFFF) >> 6
    y10 = raw10[:, :oh, :].float()
    uv10 = F.interpolate(raw10[:, oh : oh + ch, :].reshape(n, ch, ow // 2, 2).permute(0, 3, 1, 2).float(), size=(oh, ow), mode="bilinear", align_corners=False)
    y = (y10 / 1023.0) if full_range else ((y10 - 64.0) * (1.0 / 876.0))
    cb = (uv10[:, 0] - 512.0) / (1023.0 if full_range else 896.0)
    cr = (uv10[:, 1] - 512.0) / (1023.0 if full_range else 896.0)
    kr, kg, kb = (0.2627, 0.6780, 0.0593) if matrix == "bt2020" else ((0.2990, 0.5870, 0.1140) if matrix == "bt601" else (0.2126, 0.7152, 0.0722))
    r_u, b_u = y + (2.0 - 2.0 * kr) * cr, y + (2.0 - 2.0 * kb) * cb
    g_u = (y - kr * r_u - kb * b_u) / kg
    r, g, b = r_u.clamp(0.0, 1.0), g_u.clamp(0.0, 1.0), b_u.clamp(0.0, 1.0)
    y7 = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb7 = 0.5 * (b - y7) / (1.0 - 0.0722)
    cr7 = 0.5 * (r - y7) / (1.0 - 0.2126)
    ycbcr = torch.stack((y7 - 0.5, cb7, cr7), dim=1).clamp(-0.5, 0.5)
    pad_r, pad_b = (64 - (ow % 64)) % 64, (64 - (oh % 64)) % 64
    return (F.pad(ycbcr, (0, pad_r, 0, pad_b), mode="replicate") if (pad_r or pad_b) else ycbcr).to(dtype=dtype)


@torch.no_grad()
def dcvc_ycbcr_to_nv12_bytes(ycbcr_nchw: torch.Tensor, oh: int, ow: int, full_range: bool = False) -> bytes:
    """Convert DCVC-UF `(N, 3, pH, pW)` BT.709 YCbCr [-0.5, 0.5] directly to packed NV12 uint8 bytes on GPU."""
    if ow % 2 != 0:
        raise ValueError(f"dcvc_ycbcr_to_nv12_bytes requires even width, got {ow}")
    x = ycbcr_nchw[:, :, :oh, :ow].float()
    y = (x[:, 0] + 0.5).clamp(0.0, 1.0)
    cb = F.avg_pool2d(x[:, 1:2].clamp(-0.5, 0.5), 2, 2, ceil_mode=True)[:, 0]
    cr = F.avg_pool2d(x[:, 2:3].clamp(-0.5, 0.5), 2, 2, ceil_mode=True)[:, 0]
    y8 = ((y * 255.0) if full_range else (16.0 + 219.0 * y)).round().clamp(0.0, 255.0).to(torch.uint8)
    s = 255.0 if full_range else 224.0
    cb8 = (128.0 + s * cb).round().clamp(0.0, 255.0).to(torch.uint8)
    cr8 = (128.0 + s * cr).round().clamp(0.0, 255.0).to(torch.uint8)
    return torch.cat((y8, torch.stack((cb8, cr8), dim=-1).reshape(int(x.shape[0]), (oh + 1) // 2, ow)), dim=1).contiguous().cpu().numpy().tobytes()


def warmup_compiled_fp16(model: Any) -> None:
    """No-op hook retained for callers; DCVC-UF V5 uses channels_last + cuDNN benchmark auto-tuning."""
    _ = model
