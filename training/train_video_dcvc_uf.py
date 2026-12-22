"""Shared open-world video helpers (`ensure_pretrained_dcvc_uf`, Oklab/worst-patch losses, 9-frame dataset)."""

from __future__ import annotations

import math
import random
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

OUT_CKPT = Path("models/omni_video_dcvc_uf.pt")
HF_DCVC_UF_HTL_URL = (
    "https://huggingface.co/LittleYang0531/DCVC-family/resolve/main/"
    "DCVC-UF/checkpoints/cvpr2026_video_htl.pth.tar"
)
HF_WEIGHTS_REPO = "evan1liu/omnicodec-weights"


def ensure_pretrained_dcvc_uf(model_structure: str = "htl") -> Path:
    """Locate or download official Microsoft Research Asia CVPR 2026 DCVC-UF HT-L (120.54M, MIT license) weights."""
    if model_structure != "htl":
        raise ValueError(f"OmniVideo-V4 supports strictly 'htl' (120.54M flagship); got {model_structure!r}")
    fn = "cvpr2026_video_htl.pth.tar"
    min_sz = 400_000_000
    candidates = [
        Path(f"models/base_weights/{fn}"),
        Path(f"models/{fn}"),
        Path(f"/tmp/dcvc_eval/DCVC-UF/checkpoints/{fn}"),
        Path(f"/workspace/dcvc_probe/{fn}"),
        Path.home() / ".cache" / "omnicodec" / fn,
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > min_sz:
            return p
    try:
        from huggingface_hub import hf_hub_download

        print(f">>> Downloading official Microsoft Research Asia DCVC-UF HT-L (120.54M, 482 MB) from {HF_WEIGHTS_REPO}...", flush=True)
        src = hf_hub_download(HF_WEIGHTS_REPO, f"base_weights/{fn}")
        return Path(src)
    except Exception:
        dst = Path.home() / ".cache" / "omnicodec" / fn
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f">>> Downloading official Microsoft Research Asia DCVC-UF HT-L (120.54M, MIT license) from DCVC-family mirror -> {dst}...", flush=True)
        tmp = dst.with_suffix(".tmp")
        urllib.request.urlretrieve(HF_DCVC_UF_HTL_URL, tmp)
        tmp.replace(dst)
        print(f">>> Downloaded {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dst


def _oklab_video_loss(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact differentiable Oklab perceptual color loss across video frames (locks hue & chroma!)."""
    def _to_oklab(rgb: torch.Tensor) -> torch.Tensor:
        lin = rgb.clamp(0.0, 1.0).pow(2.2)
        r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
        l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp(min=1e-7).pow(1.0 / 3.0)
        m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp(min=1e-7).pow(1.0 / 3.0)
        s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp(min=1e-7).pow(1.0 / 3.0)
        L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
        a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
        bv = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
        return torch.cat([L, a * 2.2, bv * 2.2], dim=1)
    return F.l1_loss(_to_oklab(x_hat), _to_oklab(x))


def _worst_patch_32_loss(x: torch.Tensor, x_hat: torch.Tensor, top_frac: float = 0.05) -> torch.Tensor:
    """Top-5% worst 32x32 patch Charbonnier + edge-gradient minimax loss."""
    diff = torch.sqrt((x - x_hat) ** 2 + 1e-6).mean(dim=1, keepdim=True)
    gx_o, gy_o = x[:, :, :, 1:] - x[:, :, :, :-1], x[:, :, 1:, :] - x[:, :, :-1, :]
    gx_r, gy_r = x_hat[:, :, :, 1:] - x_hat[:, :, :, :-1], x_hat[:, :, 1:, :] - x_hat[:, :, :-1, :]
    egx = F.pad(torch.abs(gx_o - gx_r).mean(dim=1, keepdim=True), (0, 1, 0, 0))
    egy = F.pad(torch.abs(gy_o - gy_r).mean(dim=1, keepdim=True), (0, 0, 0, 1))
    err_map = diff + 0.5 * (egx + egy)
    pooled = F.avg_pool2d(err_map, kernel_size=32, stride=16).flatten(1)
    k = max(1, int(math.ceil(pooled.shape[1] * top_frac)))
    topk_vals, _ = torch.topk(pooled, k=k, dim=1)
    return topk_vals.mean()


class EverydayVideo9FrameDataset(Dataset):
    """Samples 9-frame sequences (1 Keyframe + 8 P-frame chunk) from our Rule R195 everyday video corpus."""

    def __init__(self, clip_paths: list[Path], crop_size: int = 256, epoch_size: int = 7200) -> None:
        self.clip_paths = clip_paths
        self.crop_size = crop_size
        self.epoch_size = epoch_size

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int) -> torch.Tensor:
        for _ in range(8):
            p = self.clip_paths[random.randint(0, len(self.clip_paths) - 1)]
            try:
                arr = np.load(p)["frames"]  # (T, H, W, 3) uint8
                t, h, w, _ = arr.shape
                if t < 2:
                    continue
                # Build crisp 9-frame sequence (1 keyframe + 8 chunk frames):
                # - If T >= 9: contiguous 9 frames
                # - If T == 7 (or 3): smooth real motion + realistic pause/ping-pong tail
                if t >= 9:
                    s0 = random.randint(0, t - 9)
                    seq = arr[s0 : s0 + 9]
                else:
                    idxs = list(range(t))
                    while len(idxs) < 9:
                        # Mix realistic static holds (screen recordings/pauses) and smooth reverse motion
                        if random.random() < 0.5:
                            idxs.append(idxs[-1])
                        else:
                            idxs.append(max(0, idxs[-1] - 1))
                    seq = arr[idxs]

                cs = self.crop_size
                if h < cs or w < cs:
                    sc = float(cs) / float(max(1, min(h, w)))
                    nh, nw = max(cs, int(math.ceil(h * sc))), max(cs, int(math.ceil(w * sc)))
                    seq = np.stack([cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA) for fr in seq], axis=0)
                    h, w = nh, nw
                y0 = random.randint(0, h - cs)
                x0 = random.randint(0, w - cs)
                crop = seq[:, y0 : y0 + cs, x0 : x0 + cs, :]
                if random.random() < 0.5:
                    crop = crop[:, :, ::-1, :].copy()
                ten = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(0, 3, 1, 2)  # (9, 3, H, W)
                return ten
            except Exception:
                continue
        return torch.zeros((9, 3, self.crop_size, self.crop_size), dtype=torch.float32)


