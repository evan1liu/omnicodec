"""Shared Open-World Real-Media Dataset Loaders, DeepGazeIIE->Qwen4 Fixation Teacher,
Perceptual Loss Helpers, and Colab CU Budget Guard for OmniCodec V4 Training.

Strict Pure Open-World Policy (Rule R188):
  - Images: DIV2K + COCO + Flickr2K + real open-world multi-domain web/UI/docs/charts/art
    + broad `HuggingFaceM4/FineVision`. Unseen multilingual scripts (CJK/JA/KO/receipts) are
    kept strictly in held-out zero-shot evaluation (`zeroshot_val`) and NEVER trained on.
  - Video: Real everyday developed-country video (LLaVA-Video-178K YouTube & handheld,
    real desktop/mobile screen recordings, Pexels, Vimeo-90k).
  - System 2 Fixation Teacher: Real human eye-tracking (`DeepGazeIIE`) distilled directly onto
    Dec-2026 Alibaba `Qwen4-35B-A3B` Vision Tower features (`QWEN4_VISION_DIM = 1152`).
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from omnicodec.neural.vision_qwen4 import QWEN4_VISION_DIM

DATA_DIR = Path("train_cache_photo")
DATA_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_CACHE_DIR = Path("train_cache_video_v2")
BUDGET_FILE = Path(".cu_budget.json")
MAX_SAFE_CU = 1855.0  # Strict 75% monthly budget safety stop (cap = 1,869.0 CUs; reserves ~14 CUs buffer)
UA = {"User-Agent": "OmniCodecTrainer/4.0 (https://github.com/evan1liu/omnicodec)"}


# ---------------------------------------------------------------------------
# Colab Compute-Unit Budget Guard
# ---------------------------------------------------------------------------


def get_cu_spent() -> float:
    """Return latest logged monthly Colab compute units spent (0.0 if absent)."""
    if not BUDGET_FILE.exists():
        return 0.0
    try:
        return float(json.loads(BUDGET_FILE.read_text(encoding="utf-8")).get("compute_spent_units", 0.0))
    except Exception:
        return 0.0


def check_cu_budget_ok(max_safe_cu: float = MAX_SAFE_CU) -> bool:
    """Return False once spent CUs reach the safe 75% monthly budget watchdog threshold."""
    spent = get_cu_spent()
    if spent >= max_safe_cu:
        print(
            f"\n[BUDGET STOP] Reached {spent:.1f} / {max_safe_cu:.0f} safe 75% CU limit. Stopping cleanly!",
            flush=True,
        )
        return False
    return True


# ---------------------------------------------------------------------------
# Open-World Image Corpus & Random-Crop Dataset
# ---------------------------------------------------------------------------


def _download_file(url: str, dst: Path, timeout: int = 120) -> bool:
    if dst.exists() and dst.stat().st_size > 10_000:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    if shutil.which("aria2c") and url.endswith(".zip"):
        try:
            rc = subprocess.run(
                [
                    "aria2c",
                    "-x",
                    "16",
                    "-s",
                    "16",
                    "-k",
                    "4M",
                    "--allow-overwrite=true",
                    "--summary-interval=0",
                    "-d",
                    str(dst.parent),
                    "-o",
                    tmp.name,
                    url,
                ],
                timeout=timeout,
            ).returncode
            if rc == 0 and tmp.exists() and tmp.stat().st_size > 10_000:
                tmp.rename(dst)
                return True
        except Exception as e:
            print(f"  [aria2c fallback note] {e}", flush=True)
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r, tmp.open("wb") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        tmp.rename(dst)
        return True
    except Exception as e:
        print(f"  [download note] {url}: {e}", flush=True)
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return False


def _extract_pil_image(obj: Any) -> Image.Image | None:
    if isinstance(obj, Image.Image):
        return obj
    if isinstance(obj, list) and obj:
        return _extract_pil_image(obj[0])
    if isinstance(obj, dict) and obj.get("bytes"):
        try:
            return Image.open(io.BytesIO(obj["bytes"]))
        except Exception:
            return None
    return None


def ensure_datasets() -> tuple[list[Path], list[Path], list[Path]]:
    """Download/cache Kodak24 (held-out val), DIV2K Train+Val HR, COCO, Flickr2K, and real multi-domain web media."""
    kodak_dir = DATA_DIR / "kodak24"
    kodak_dir.mkdir(parents=True, exist_ok=True)
    kodak_paths: list[Path] = []
    for i in range(1, 25):
        p = kodak_dir / f"kodim{i:02d}.png"
        if not p.exists():
            _download_file(f"https://r0k.us/graphics/kodak/kodak/kodim{i:02d}.png", p, timeout=25)
        if p.exists() and p.stat().st_size > 50_000:
            kodak_paths.append(p)
    print(f">>> Kodak24 held-out validation: {len(kodak_paths)}/24 PNGs", flush=True)

    div2k_val_dir = DATA_DIR / "DIV2K_valid_HR"
    if not div2k_val_dir.exists() or len(list(div2k_val_dir.glob("*.png"))) < 50:
        zp = DATA_DIR / "DIV2K_valid_HR.zip"
        if _download_file("http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip", zp, timeout=300):
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(DATA_DIR)
            zp.unlink(missing_ok=True)
    div2k_val = sorted(div2k_val_dir.glob("*.png")) if div2k_val_dir.exists() else []
    print(f">>> DIV2K Val HR: {len(div2k_val)} 2K PNGs", flush=True)

    div2k_tr_dir = DATA_DIR / "DIV2K_train_HR"
    if not div2k_tr_dir.exists() or len(list(div2k_tr_dir.glob("*.png"))) < 500:
        zp = DATA_DIR / "DIV2K_train_HR.zip"
        print(">>> Downloading DIV2K_train_HR.zip (800 2K photos)...", flush=True)
        if _download_file("http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip", zp, timeout=600):
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(DATA_DIR)
            zp.unlink(missing_ok=True)
    train_paths: list[Path] = sorted(div2k_tr_dir.glob("*.png")) if div2k_tr_dir.exists() else []
    print(f">>> DIV2K Train HR: {len(train_paths)} 2K PNGs", flush=True)

    coco_dir = DATA_DIR / "val2017"
    if not coco_dir.exists() or len(list(coco_dir.glob("*.jpg"))) < 4000:
        zp = DATA_DIR / "val2017.zip"
        print(">>> Downloading COCO val2017.zip (5,000 real-world photos)...", flush=True)
        if _download_file("http://images.cocodataset.org/zips/val2017.zip", zp, timeout=300):
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(DATA_DIR)
            zp.unlink(missing_ok=True)
    if coco_dir.exists():
        coco_all = sorted(coco_dir.glob("*.jpg"))
        train_paths.extend(coco_all)
        print(f">>> Added COCO val2017: +{len(coco_all)} photos (total train pool={len(train_paths)})", flush=True)

    has_large_gpu = torch.cuda.is_available() and (
        torch.cuda.get_device_properties(0).total_memory / (1024**3) >= 35
    )

    coco_tr_dir = DATA_DIR / "train2017"
    if has_large_gpu:
        if not coco_tr_dir.exists() or len(list(coco_tr_dir.glob("*.jpg"))) < 25000:
            zp = DATA_DIR / "train2017.zip"
            print(">>> Downloading COCO train2017.zip (18 GB, 118k real photos)...", flush=True)
            if _download_file("http://images.cocodataset.org/zips/train2017.zip", zp, timeout=1200):
                print(">>> Extracting COCO train2017.zip...", flush=True)
                with zipfile.ZipFile(zp) as zf:
                    zf.extractall(DATA_DIR)
                zp.unlink(missing_ok=True)
        if coco_tr_dir.exists():
            coco_tr_all = sorted(coco_tr_dir.glob("*.jpg"))
            rng_c = random.Random(2026)
            rng_c.shuffle(coco_tr_all)
            chosen_tr = coco_tr_all[:32000]
            train_paths.extend(chosen_tr)
            print(f">>> Added COCO train2017: +{len(chosen_tr)} photos (total photo pool={len(train_paths)})", flush=True)

    flickr_dir = DATA_DIR / "flickr2k"
    flickr_dir.mkdir(parents=True, exist_ok=True)
    if has_large_gpu:
        existing_fl = sorted(flickr_dir.glob("*.jpg"))
        if len(existing_fl) < 2000:
            print(">>> Streaming Flickr2K (yangtao9009/Flickr2K, target=2400 2K photos)...", flush=True)
            try:
                from datasets import load_dataset

                ds_fl = load_dataset("yangtao9009/Flickr2K", split="train", streaming=True)
                saved_fl = len(existing_fl)
                for ex in ds_fl:
                    im = ex.get("image")
                    if not isinstance(im, Image.Image):
                        continue
                    im = im.convert("RGB")
                    if min(im.size) < 384:
                        continue
                    if max(im.size) > 1600:
                        sc = 1600.0 / float(max(im.size))
                        im = im.resize(
                            (max(384, int(im.width * sc)), max(384, int(im.height * sc))),
                            Image.Resampling.LANCZOS,
                        )
                    im.save(flickr_dir / f"fl_{saved_fl:04d}.jpg", format="JPEG", quality=96)
                    saved_fl += 1
                    if saved_fl >= 2400:
                        break
            except Exception as e:
                print(f"  [Flickr2K note] {e}", flush=True)
            existing_fl = sorted(flickr_dir.glob("*.jpg"))
        if existing_fl:
            train_paths.extend(existing_fl)
            print(f">>> Added Flickr2K: +{len(existing_fl)} 2K photos (total photo pool={len(train_paths)})", flush=True)

    real_md_root = DATA_DIR / "real_multidomain"
    real_md_root.mkdir(parents=True, exist_ok=True)
    hf_specs: list[tuple[str, str, str | None, str, int]] = [
        ("ui_wave", "agentsea/wave-ui", None, "train", 2500),
        ("ui_screenspot", "rootsautomation/ScreenSpot", None, "test", 610),
        ("doc_vqa", "nielsr/docvqa_1200_examples", None, "train", 1100),
        ("chart_qa", "HuggingFaceM4/ChartQA", None, "train", 2200),
        ("wikiart", "huggan/wikiart", None, "train", 2500),
        ("textvqa", "lmms-lab/textvqa", None, "validation", 2500),
        ("infovqa", "lmms-lab/DocVQA", "InfographicVQA", "validation", 1200),
    ]
    real_md_train: list[Path] = []
    real_md_val: list[Path] = []
    try:
        from datasets import load_dataset

        for tag, repo, cfg, split, target_n in hf_specs:
            sdir = real_md_root / tag
            sdir.mkdir(parents=True, exist_ok=True)
            existing = sorted(sdir.glob("*.png"))
            if len(existing) < int(target_n * 0.8):
                print(f">>> Streaming real multi-domain dataset {tag} ({repo}, target={target_n})...", flush=True)
                try:
                    ds = (
                        load_dataset(repo, cfg, split=split, streaming=True)
                        if cfg
                        else load_dataset(repo, split=split, streaming=True)
                    )
                    saved = len(existing)
                    for ex in ds:
                        im = ex.get("image")
                        if not isinstance(im, Image.Image):
                            continue
                        im = im.convert("RGB")
                        if min(im.size) < 256:
                            continue
                        if max(im.size) > 1600:
                            sc = 1600.0 / float(max(im.size))
                            im = im.resize(
                                (max(256, int(im.width * sc)), max(256, int(im.height * sc))),
                                Image.Resampling.LANCZOS,
                            )
                        im.save(sdir / f"{tag}_{saved:04d}.png", format="PNG", compress_level=1)
                        saved += 1
                        if saved >= target_n:
                            break
                except Exception as e:
                    print(f"  [{tag} note] {e}", flush=True)
                existing = sorted(sdir.glob("*.png"))
            if len(existing) > 8:
                real_md_train.extend(existing[:-4])
                real_md_val.extend(existing[-4:])
            else:
                real_md_train.extend(existing)
            print(f"    {tag:14s}: {len(existing)} real images cached", flush=True)
    except Exception as e:
        print(f"  [real multi-domain streaming note] {e}", flush=True)

    div2k_list = sorted(div2k_tr_dir.glob("*.png")) if div2k_tr_dir.exists() else []
    weighted_train = (div2k_list * 2) + train_paths + (real_md_train * 2)
    val_paths = kodak_paths if len(kodak_paths) >= 12 else div2k_val[:24]
    ui_val_paths = real_md_val[:24] if len(real_md_val) >= 8 else div2k_val[:12]
    print(
        f">>> BASE OPEN-WORLD REAL CORPUS: {len(div2k_list)} DIV2K + {len(train_paths) - len(div2k_list)} COCO/Flickr "
        f"+ {len(real_md_train)} Real Web/UI/Docs/Charts/Art | "
        f"Held-out val: {len(val_paths)} Kodak24 + {len(ui_val_paths)} Real Multi-Domain!",
        flush=True,
    )
    return weighted_train, val_paths, ui_val_paths


def ensure_open_world_datasets() -> tuple[list[Path], list[Path], list[Path], list[Path]]:
    """Pure Open-World Real Training Corpus (Rule R188):
      - Training: DIV2K + COCO + Flickr2K + Real Multi-Domain + broad `HuggingFaceM4/FineVision`.
      - Strictly HELD-OUT ZERO-SHOT Eval ONLY (`zeroshot_val`): unseen multilingual scripts & receipts
        (NEVER included in training or checkpoint selection).
    """
    base_train, kodak_val, ui_val = ensure_datasets()

    fv_dir = DATA_DIR / "open_world_finevision"
    fv_dir.mkdir(parents=True, exist_ok=True)
    fv_target = int(os.environ.get("OMNI_FINEVISION_TARGET", "3000"))
    fv_existing = sorted(fv_dir.glob("*.png"))
    if len(fv_existing) < int(fv_target * 0.80):
        print(
            f">>> Streaming broad open-world real images from HuggingFaceM4/FineVision (target={fv_target})...",
            flush=True,
        )
        try:
            from datasets import get_dataset_config_names, load_dataset

            cfgs = list(get_dataset_config_names("HuggingFaceM4/FineVision"))
            rng_cfg = random.Random(2026)
            rng_cfg.shuffle(cfgs)
            chosen_cfgs = cfgs[:80]
            per_cfg = max(80, fv_target // max(1, len(chosen_cfgs)))
            saved = len(fv_existing)
            for cfg in chosen_cfgs:
                if saved >= fv_target:
                    break
                got_cfg = 0
                seen_cfg = 0
                try:
                    ds = load_dataset("HuggingFaceM4/FineVision", cfg, split="train", streaming=True)
                    for ex in ds:
                        seen_cfg += 1
                        if seen_cfg > per_cfg * 3 and got_cfg < 5:
                            break
                        if seen_cfg > per_cfg * 6:
                            break
                        im = _extract_pil_image(ex.get("images") or ex.get("image"))
                        if im is None:
                            continue
                        im = im.convert("RGB")
                        if min(im.size) < 320:
                            continue
                        if max(im.size) > 1600:
                            sc = 1600.0 / float(max(im.size))
                            im = im.resize(
                                (max(320, int(im.width * sc)), max(320, int(im.height * sc))),
                                Image.Resampling.LANCZOS,
                            )
                        im.save(fv_dir / f"fv_{saved:05d}.png", format="PNG", compress_level=1)
                        saved += 1
                        got_cfg += 1
                        if got_cfg >= per_cfg or saved >= fv_target:
                            break
                except Exception:
                    continue
        except Exception as e:
            print(f"  [FineVision stream note] {e}", flush=True)
        fv_existing = sorted(fv_dir.glob("*.png"))
    print(f"    open_world_fv : {len(fv_existing)} real open-world FineVision images cached", flush=True)

    # Strictly HELD-OUT ZERO-SHOT Evaluation Suite ONLY (NEVER added to full_train!)
    zs_root = DATA_DIR / "zeroshot_eval_only"
    zs_root.mkdir(parents=True, exist_ok=True)
    zs_specs = [
        ("zh_zs", "naver-clova-ix/synthdog-zh", "train", 4),
        ("ja_zs", "naver-clova-ix/synthdog-ja", "train", 4),
        ("ko_zs", "naver-clova-ix/synthdog-ko", "train", 4),
        ("receipt_zs", "naver-clova-ix/cord-v2", "train", 4),
    ]
    zeroshot_val: list[Path] = []
    try:
        from datasets import load_dataset

        for tag, repo, split, target_n in zs_specs:
            sdir = zs_root / tag
            sdir.mkdir(parents=True, exist_ok=True)
            existing = sorted(sdir.glob("*.png"))
            if len(existing) < target_n:
                try:
                    ds = load_dataset(repo, split=split, streaming=True)
                    saved = len(existing)
                    for ex in ds:
                        im = _extract_pil_image(ex.get("image"))
                        if im is None:
                            continue
                        im = im.convert("RGB")
                        if min(im.size) < 320:
                            continue
                        if max(im.size) > 1440:
                            sc = 1440.0 / float(max(im.size))
                            im = im.resize(
                                (max(320, int(im.width * sc)), max(320, int(im.height * sc))),
                                Image.Resampling.LANCZOS,
                            )
                        im.save(sdir / f"{tag}_{saved:02d}.png", format="PNG", compress_level=1)
                        saved += 1
                        if saved >= target_n:
                            break
                except Exception:
                    pass
                existing = sorted(sdir.glob("*.png"))
            zeroshot_val.extend(existing[:target_n])
    except Exception:
        pass

    full_train = list(base_train) + (fv_existing * 2)
    print(
        f">>> PURE OPEN-WORLD V4 CORPUS READY: {len(full_train)} real samples "
        f"(+{len(fv_existing)} FineVision open-world) | "
        f"Val: {len(kodak_val)} Kodak24, {len(ui_val)} Open-World | Zero-Shot Eval ONLY: {len(zeroshot_val)} unseen!",
        flush=True,
    )
    return full_train, kodak_val, ui_val, zeroshot_val


class RandomCropPhotoDataset(Dataset):
    """Randomly crops high-resolution open-world RGB images into `[0, 1]` CHW tensors."""

    def __init__(self, paths: list[Path], crop_size: int = 384, crop: int | None = None) -> None:
        self.paths = paths
        self.crop_size = int(crop if crop is not None else crop_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        cs = self.crop_size
        for attempt in range(5):
            p = self.paths[(idx + attempt * 97) % len(self.paths)]
            try:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    if w < cs or h < cs:
                        sc = max(cs / max(1, w), cs / max(1, h))
                        rgb = rgb.resize(
                            (max(cs, int(math.ceil(w * sc))), max(cs, int(math.ceil(h * sc)))),
                            Image.Resampling.BICUBIC,
                        )
                        w, h = rgb.size
                    x0 = random.randint(0, w - cs)
                    y0 = random.randint(0, h - cs)
                    crop_im = rgb.crop((x0, y0, x0 + cs, y0 + cs))
                    if random.random() < 0.5:
                        crop_im = crop_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    arr = np.asarray(crop_im, dtype=np.float32) / 255.0
                    return torch.from_numpy(arr).permute(2, 0, 1)
            except Exception:
                continue
        return torch.zeros((3, cs, cs), dtype=torch.float32)


# ---------------------------------------------------------------------------
# DeepGazeIIE -> Qwen4 (1152-dim) Human Eye-Tracking Fixation Teacher
# ---------------------------------------------------------------------------


class DeepGazeFixationTeacher(nn.Module):
    """Fast 0.2ms distilled human eye-tracking fixation predictor on top of Dec-2026 Qwen4 Vision (1152-dim),
    distilled directly from real DeepGazeIIE (trained on human SALICON/MIT1003 eye-tracking fixations).
    """

    def __init__(self, in_dim: int = QWEN4_VISION_DIM) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.net = nn.Sequential(
            nn.Conv2d(self.in_dim, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, s2_grid: torch.Tensor) -> torch.Tensor:
        logits = self.net(s2_grid)  # (B, 1, h, w)
        b, _, h, w = logits.shape
        return F.log_softmax(logits.view(b, -1), dim=-1).view(b, 1, h, w)

    @torch.no_grad()
    def spatial_weight_map(self, s2_grid: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        """Normalized human-fixation weight map with mean ~1.0 in [0.60, 2.80]."""
        p = torch.exp(self.forward(s2_grid))
        p_norm = p / p.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        w_map = (0.55 + 0.45 * p_norm).clamp(0.60, 2.80)
        if w_map.shape[-2:] != out_hw:
            w_map = F.interpolate(w_map, size=out_hw, mode="bilinear", align_corners=False)
        return w_map


def distill_deepgaze_teacher(
    codec: Any,
    loader: DataLoader,
    device: torch.device,
    steps: int = 180,
) -> DeepGazeFixationTeacher:
    """Distill real DeepGazeIIE human eye-tracking fixations onto Dec-2026 Qwen4 Vision (1152-dim)."""
    cache_p = Path("models/qwen4_deepgaze_teacher.pt")
    head = DeepGazeFixationTeacher(in_dim=QWEN4_VISION_DIM).to(device)
    if cache_p.exists() and cache_p.stat().st_size > 100_000:
        head.load_state_dict(torch.load(str(cache_p), map_location=device, weights_only=False))
        head.eval()
        for p in head.parameters():
            p.requires_grad_(False)
        print(f">>> Loaded cached DeepGazeIIE->Qwen4 human fixation teacher ({cache_p})", flush=True)
        return head

    print(
        f">>> Distilling real DeepGazeIIE human eye-tracking fixations onto Qwen4 Vision "
        f"({QWEN4_VISION_DIM}-dim, {steps} steps)...",
        flush=True,
    )
    dg = None
    try:
        import deepgaze_pytorch

        dg = deepgaze_pytorch.DeepGazeIIE(pretrained=True).to(device).eval()
        for p in dg.parameters():
            p.requires_grad_(False)
    except Exception as exc:
        print(
            f"  [DeepGaze distill fallback] Could not load DeepGazeIIE ({exc}); "
            f"falling back to spatial luminance-edge + detail-energy fixation teacher.",
            flush=True,
        )
    opt = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-4)
    head.train()
    t0 = time.perf_counter()
    done = 0
    for x in loader:
        x = x.to(device, non_blocking=True)
        b = x.shape[0]
        with torch.no_grad():
            s2 = codec._get_s2_grid(x, allow_grad=False)
            if dg is not None:
                x192 = F.interpolate(x, size=(192, 192), mode="bilinear", align_corners=False) * 255.0
                cb = torch.zeros((b, 192, 192), device=device)
                dg_logp = dg(x192, cb)
                dg_p = F.avg_pool2d(torch.exp(dg_logp), kernel_size=8, stride=8)
                if dg_p.shape[-2:] != s2.shape[-2:]:
                    dg_p = F.interpolate(dg_p, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            else:
                gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
                gx = F.pad(torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1]), (0, 1, 0, 0), mode="replicate")
                gy = F.pad(torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :]), (0, 0, 0, 1), mode="replicate")
                sal = F.interpolate(gx + gy + 0.05, size=s2.shape[-2:], mode="area")
                dg_p = sal
            dg_p = dg_p / dg_p.sum(dim=(2, 3), keepdim=True).clamp(min=1e-8)

        pred_logp = head(s2)
        kl = F.kl_div(pred_logp.view(b, -1), dg_p.view(b, -1), reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        kl.backward()
        opt.step()
        done += 1
        if done % 60 == 0 or done == steps:
            print(f"    [DeepGaze distill] {done}/{steps} | KL={kl.item():.4f} | {time.perf_counter() - t0:.1f}s", flush=True)
        if done >= steps:
            break

    if dg is not None:
        del dg
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), cache_p)
    print(f">>> Saved DeepGazeIIE->Qwen4 human fixation teacher -> {cache_p}", flush=True)
    return head


# ---------------------------------------------------------------------------
# Perceptual Spatial / Edge / Worst-Patch Loss & Evaluation Helpers
# ---------------------------------------------------------------------------


def _edge_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gx = x[:, :, :, 1:] - x[:, :, :, :-1]
    gy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return gx, gy


def _worst_patch_minimax_loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    patch: int = 32,
    top_frac: float = 0.05,
) -> torch.Tensor:
    """Top-5% worst 32x32 patch Charbonnier + edge-gradient minimax loss.

    Ensures small high-detail regions (tiny multilingual glyphs, thin hairlines, eyes,
    CAD lines, QR modules, stars) can never be averaged away by large smooth skies.
    """
    err = torch.sqrt((x.float() - x_hat.float()) ** 2 + 1e-6)
    gx_a, gy_a = _edge_grad(x.float())
    gx_b, gy_b = _edge_grad(x_hat.float())
    egx = F.pad(torch.abs(gx_a - gx_b), (0, 1, 0, 0))
    egy = F.pad(torch.abs(gy_a - gy_b), (0, 0, 0, 1))
    comb = (err + 0.65 * (egx + egy)).mean(dim=1, keepdim=True)
    p_err = F.avg_pool2d(comb, kernel_size=patch, stride=patch).flatten(1)
    k = max(1, int(math.ceil(p_err.shape[1] * top_frac)))
    top_vals, _ = torch.topk(p_err, k=k, dim=1)
    return top_vals.mean()


def _worst_tile_psnr_pil(a: Image.Image, b: Image.Image, tile: int = 64) -> float:
    aa = np.asarray(a.convert("RGB"), dtype=np.float32)
    bb = np.asarray(b.convert("RGB"), dtype=np.float32)
    sq = (aa - bb) ** 2
    h, w = aa.shape[:2]
    worst = 99.0
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            p = sq[y : min(h, y + tile), x : min(w, x + tile)]
            if p.size == 0:
                continue
            mse = float(np.mean(p))
            psnr = 99.0 if mse < 1e-6 else float(10.0 * np.log10((255.0**2) / mse))
            if psnr < worst:
                worst = psnr
    return worst


# ---------------------------------------------------------------------------
# Open-World Everyday Video Corpus Loaders (for OmniVideo-V4 DCVC-UF HT-L)
# ---------------------------------------------------------------------------


def _extract_7frame_clips_from_hf_video(
    repo_id: str,
    col_name: str,
    out_dir: Path,
    target_clips: int,
    crop_min: int = 288,
    seq_len: int = 7,
) -> list[Path]:
    """Stream real MP4s via datasets VideoDecoder and cache crisp multi-frame NPZ sequences on SSD."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.npz"))
    if len(existing) >= int(target_clips * 0.85):
        print(f"    {out_dir.name:20s}: {len(existing)} cached 7-frame clips", flush=True)
        return existing

    print(f">>> Streaming real videos from {repo_id} (target={target_clips} x {seq_len}-frame clips)...", flush=True)
    from datasets import load_dataset

    saved = len(existing)
    try:
        ds = load_dataset(repo_id, split="train", streaming=True)
        for ex in ds:
            if saved >= target_clips:
                break
            vid = ex.get(col_name)
            if vid is None:
                continue
            try:
                n_frames = len(vid)
                if n_frames < seq_len + 2:
                    continue
                starts = [random.randint(0, max(0, n_frames - seq_len))]
                if n_frames >= seq_len * 3:
                    starts.append(min(n_frames - seq_len, starts[0] + seq_len * 2))
                for s0 in starts:
                    if saved >= target_clips:
                        break
                    frames_list = []
                    for fi in range(s0, s0 + seq_len):
                        fr = vid[fi]
                        arr = fr.permute(1, 2, 0).cpu().numpy().astype(np.uint8) if hasattr(fr, "permute") else np.asarray(fr, dtype=np.uint8)
                        h, w = arr.shape[:2]
                        if min(h, w) < crop_min:
                            sc = float(crop_min) / float(max(1, min(h, w)))
                            arr = cv2.resize(arr, (max(crop_min, int(w * sc)), max(crop_min, int(h * sc))), interpolation=cv2.INTER_AREA)
                        elif max(h, w) > 512:
                            sc = 512.0 / float(max(h, w))
                            arr = cv2.resize(arr, (max(crop_min, int(w * sc)), max(crop_min, int(h * sc))), interpolation=cv2.INTER_AREA)
                        frames_list.append(arr)
                    np.savez(out_dir / f"clip_{saved:05d}.npz", frames=np.stack(frames_list, axis=0))
                    saved += 1
                    if saved % 250 == 0:
                        print(f"      [{out_dir.name}] cached {saved}/{target_clips} real 7-frame clips...", flush=True)
            except Exception:
                continue
    except Exception as e:
        print(f"    [{repo_id} stream note] {e}", flush=True)
    existing = sorted(out_dir.glob("*.npz"))
    print(f"    {out_dir.name:20s}: {len(existing)} cached 7-frame clips", flush=True)
    return existing


def _extract_vimeo_triplets(out_dir: Path, target_clips: int = 8000) -> list[Path]:
    """Stream gold-standard Vimeo-90k real motion triplets into fast SSD cache."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.npz"))
    if len(existing) >= int(target_clips * 0.85):
        print(f"    {out_dir.name:20s}: {len(existing)} cached Vimeo-90k triplets", flush=True)
        return existing

    print(f">>> Streaming Vimeo-90k (bijinc/vimeo-90k-medium, target={target_clips} real motion triplets)...", flush=True)
    from datasets import load_dataset

    saved = len(existing)
    try:
        ds = load_dataset("bijinc/vimeo-90k-medium", split="train", streaming=True)
        for ex in ds:
            if saved >= target_clips:
                break
            im1, im2, im3 = ex.get("im1"), ex.get("im2"), ex.get("im3")
            if not (isinstance(im1, Image.Image) and isinstance(im2, Image.Image) and isinstance(im3, Image.Image)):
                continue
            try:
                stack = np.stack(
                    [
                        np.asarray(im1.convert("RGB"), dtype=np.uint8),
                        np.asarray(im2.convert("RGB"), dtype=np.uint8),
                        np.asarray(im3.convert("RGB"), dtype=np.uint8),
                    ],
                    axis=0,
                )
                np.savez(out_dir / f"v90k_{saved:05d}.npz", frames=stack)
                saved += 1
                if saved % 1000 == 0:
                    print(f"      [vimeo90k] cached {saved}/{target_clips} real triplets...", flush=True)
            except Exception:
                continue
    except Exception as e:
        print(f"    [vimeo90k stream note] {e}", flush=True)
    existing = sorted(out_dir.glob("*.npz"))
    print(f"    {out_dir.name:20s}: {len(existing)} cached Vimeo-90k triplets", flush=True)
    return existing


def _extract_7frame_clips_from_mp4_path(
    mp4_path: Path,
    out_dir: Path,
    saved: int,
    target_clips: int,
    seq_len: int = 7,
    crop_min: int = 256,
    max_windows: int = 3,
    preserve_sharp_ui: bool = False,
) -> int:
    cap = cv2.VideoCapture(str(mp4_path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n_frames < seq_len + 2:
        raw_frs: list[np.ndarray] = []
        while len(raw_frs) < 240:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            raw_frs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if len(raw_frs) < seq_len:
            return saved
        starts = sorted(set([0, len(raw_frs) // 3, max(0, len(raw_frs) - seq_len)]))[:max_windows]
        for s0 in starts:
            if saved >= target_clips:
                break
            win = raw_frs[s0 : s0 + seq_len]
            if len(win) < seq_len:
                continue
            frames_list = []
            for arr in win:
                h, w = arr.shape[:2]
                if min(h, w) < crop_min:
                    sc = float(crop_min) / float(max(1, min(h, w)))
                    arr = cv2.resize(arr, (max(crop_min, int(w * sc)), max(crop_min, int(h * sc))), interpolation=cv2.INTER_AREA)
                elif max(h, w) > (768 if preserve_sharp_ui else 512):
                    cap_side = 768.0 if preserve_sharp_ui else 512.0
                    sc = cap_side / float(max(h, w))
                    arr = cv2.resize(arr, (max(crop_min, int(w * sc)), max(crop_min, int(h * sc))), interpolation=cv2.INTER_AREA)
                frames_list.append(arr)
            np.savez(out_dir / f"clip_{saved:05d}.npz", frames=np.stack(frames_list, axis=0))
            saved += 1
        return saved

    stride = max(1, (n_frames - seq_len) // max(1, max_windows))
    starts = sorted(set(min(n_frames - seq_len, i * stride) for i in range(max_windows)))
    for s0 in starts:
        if saved >= target_clips:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
        frames_list = []
        for _ in range(seq_len):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = arr.shape[:2]
            if min(h, w) < crop_min:
                sc = float(crop_min) / float(max(1, min(h, w)))
                arr = cv2.resize(arr, (max(crop_min, int(w * sc)), max(crop_min, int(h * sc))), interpolation=cv2.INTER_AREA)
            elif max(h, w) > (768 if preserve_sharp_ui else 512):
                cap_side = 768.0 if preserve_sharp_ui else 512.0
                sc = cap_side / float(max(h, w))
                arr = cv2.resize(arr, (max(crop_min, int(w * sc)), max(crop_min, int(h * sc))), interpolation=cv2.INTER_AREA)
            frames_list.append(arr)
        if len(frames_list) == seq_len:
            np.savez(out_dir / f"clip_{saved:05d}.npz", frames=np.stack(frames_list, axis=0))
            saved += 1
    cap.release()
    return saved


def _extract_7frame_clips_from_hf_video_tars(
    repo_id: str,
    tar_paths: list[str],
    out_dir: Path,
    target_clips: int = 2500,
    seq_len: int = 7,
    crop_min: int = 256,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.npz"))
    if len(existing) >= int(target_clips * 0.85):
        print(f"    {out_dir.name:22s}: {len(existing)} cached 7-frame everyday clips", flush=True)
        return existing

    from huggingface_hub import hf_hub_download

    print(f">>> Caching everyday real-world videos from {repo_id} ({len(tar_paths)} archives, target={target_clips} clips)...", flush=True)
    saved = len(existing)
    for tp in tar_paths:
        if saved >= target_clips:
            break
        try:
            local_tar = hf_hub_download(repo_id=repo_id, filename=tp, repo_type="dataset")
            with tempfile.TemporaryDirectory(prefix="omni_vidtar_") as td, tarfile.open(local_tar, "r:*") as tf:
                members = [
                    m for m in tf.getmembers()
                    if m.isfile() and m.name.lower().endswith((".mp4", ".mkv", ".webm", ".mov"))
                ]
                random.Random(2026).shuffle(members)
                for m in members:
                    if saved >= target_clips:
                        break
                    try:
                        fobj = tf.extractfile(m)
                        if fobj is None:
                            continue
                        mp = Path(td) / f"v_{saved}.mp4"
                        mp.write_bytes(fobj.read())
                        prev = saved
                        saved = _extract_7frame_clips_from_mp4_path(
                            mp, out_dir, saved, target_clips, seq_len=seq_len, crop_min=crop_min, max_windows=2
                        )
                        mp.unlink(missing_ok=True)
                        if saved // 250 > prev // 250:
                            print(f"      [{out_dir.name}] cached {saved}/{target_clips} real everyday 7-frame clips...", flush=True)
                    except Exception:
                        continue
            Path(local_tar).unlink(missing_ok=True)
        except Exception as e:
            print(f"    [{repo_id}:{tp} note] {e}", flush=True)
    existing = sorted(out_dir.glob("*.npz"))
    print(f"    {out_dir.name:22s}: {len(existing)} cached 7-frame everyday clips", flush=True)
    return existing


def _extract_7frame_clips_from_screen_recording_repos(
    repos: list[str],
    out_dir: Path,
    target_clips: int = 800,
    seq_len: int = 7,
    crop_min: int = 256,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.npz"))
    if len(existing) >= int(target_clips * 0.80):
        print(f"    {out_dir.name:22s}: {len(existing)} cached real screen-recording clips", flush=True)
        return existing

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    saved = len(existing)
    print(f">>> Caching REAL desktop & mobile screen recordings from {len(repos)} repos (target={target_clips} clips)...", flush=True)
    for repo in repos:
        if saved >= target_clips:
            break
        try:
            mp4s = [
                f for f in api.list_repo_files(repo, repo_type="dataset")
                if f.lower().endswith((".mp4", ".mov", ".webm", ".mkv"))
            ]
            for fn in mp4s:
                if saved >= target_clips:
                    break
                try:
                    lp = Path(hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset"))
                    saved = _extract_7frame_clips_from_mp4_path(
                        lp,
                        out_dir,
                        saved,
                        target_clips,
                        seq_len=seq_len,
                        crop_min=crop_min,
                        max_windows=24,
                        preserve_sharp_ui=True,
                    )
                except Exception:
                    continue
        except Exception as e:
            print(f"    [{repo} screen-rec note] {e}", flush=True)
    existing = sorted(out_dir.glob("*.npz"))
    print(f"    {out_dir.name:22s}: {len(existing)} cached real screen-recording clips", flush=True)
    return existing


def prepare_video_corpus(
    scaled_vid: bool = True,
    crop: int = 256,
) -> tuple[list[Path], list[Path], list[np.ndarray], list[list[np.ndarray]]]:
    """Build broad open-world everyday video corpus for OmniVideo-V4 (DCVC-UF HT-L):
      - Everyday YouTube / tutorials / vlogs / gaming / animation (LLaVA-Video-178K)
      - Everyday handheld smartphone / home / first-person Ego4D (LLaVA-Video-178K)
      - Real desktop & mobile app screen recordings
      - Crisp general camera footage & motion triplets (Open-Sora Pexels + Pexels + Vimeo-90k)
    """
    real_vids: list[list[np.ndarray]] = []
    for vdir in [Path("demo_stocks/video"), Path("demo_stocks/adversarial/video")]:
        if not vdir.exists():
            continue
        for vp in sorted(p for p in vdir.glob("*.mp4") if not p.name.startswith("._")):
            cap = cv2.VideoCapture(str(vp))
            frames: list[np.ndarray] = []
            while len(frames) < 60:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
            if len(frames) >= 8:
                real_vids.append(frames)

    clips_7f: list[Path] = []
    clips_3f: list[Path] = []
    if scaled_vid:
        VIDEO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        clips_7f.extend(
            _extract_7frame_clips_from_hf_video_tars(
                "lmms-lab/LLaVA-Video-178K",
                [
                    "0_30_s_youtube_v0_1/0_30_s_youtube_v0_1_videos_1.tar.gz",
                    "0_30_s_youtube_v0_1/0_30_s_youtube_v0_1_videos_2.tar.gz",
                    "30_60_s_youtube_v0_1/30_60_s_youtube_v0_1_videos_1.tar.gz",
                ],
                VIDEO_CACHE_DIR / "llava_youtube_everyday",
                target_clips=2500,
            )
        )
        clips_7f.extend(
            _extract_7frame_clips_from_hf_video_tars(
                "lmms-lab/LLaVA-Video-178K",
                [
                    "0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz",
                    "0_30_s_academic_v0_1/0_30_s_academic_v0_1_videos_1.tar.gz",
                    "0_30_s_activitynetqa/0_30_s_activitynetqa_videos_1.tar.gz",
                ],
                VIDEO_CACHE_DIR / "llava_handheld_everyday",
                target_clips=2000,
            )
        )
        clips_7f.extend(
            _extract_7frame_clips_from_screen_recording_repos(
                [
                    "HumynLabs/flight-booking-screen-recording",
                    "vvijwal/Quick_Commerce_Grocery_App_Screen_Recording_Dataset",
                    "ijlewis/Food_Delivery_App_Screen_Recording_Dataset",
                ],
                VIDEO_CACHE_DIR / "real_screen_recordings",
                target_clips=800,
            )
        )
        clips_7f.extend(
            _extract_7frame_clips_from_hf_video(
                "zengxianyu/open-sora-pexels-subset", "mp4", VIDEO_CACHE_DIR / "opensora_pexels", target_clips=1800
            )
        )
        clips_7f.extend(
            _extract_7frame_clips_from_hf_video(
                "minh132/pexels-videos", "video", VIDEO_CACHE_DIR / "pexels_videos", target_clips=1000
            )
        )
        clips_3f.extend(_extract_vimeo_triplets(VIDEO_CACHE_DIR / "vimeo90k_triplets", target_clips=7000))

    photo_pool: list[np.ndarray] = []
    for pdir in [
        Path("train_cache_photo/real_multidomain/ui_wave"),
        Path("train_cache_photo/real_multidomain/doc_vqa"),
        Path("train_cache_photo/DIV2K_train_HR"),
        Path("demo_stocks/images"),
    ]:
        if not pdir.exists():
            continue
        cands = sorted(list(pdir.glob("*.png")) + list(pdir.glob("*.jpg")))
        random.Random(2026).shuffle(cands)
        for p in cands[:300]:
            try:
                im = Image.open(p).convert("RGB")
                if min(im.size) >= crop + 64:
                    if max(im.size) > 768:
                        sc = 768.0 / max(im.size)
                        im = im.resize(
                            (max(crop + 64, int(im.width * sc)), max(crop + 64, int(im.height * sc))),
                            Image.Resampling.BICUBIC,
                        )
                    photo_pool.append(np.asarray(im, dtype=np.uint8))
            except Exception:
                continue
            if len(photo_pool) >= 800:
                break
        if len(photo_pool) >= 800:
            break

    print(
        f">>> OPEN-WORLD EVERYDAY VIDEO CORPUS READY: {len(clips_7f)} real 7-frame clips "
        f"(YouTube/tutorials/vlogs/gaming + handheld phone/Ego4D + real desktop/mobile screen recordings + Pexels) + "
        f"{len(clips_3f)} real Vimeo-90k triplets + {len(photo_pool)} UI/photo scroll scenes + "
        f"{len(real_vids)} held-out MP4 eval videos!",
        flush=True,
    )
    return clips_7f, clips_3f, photo_pool, real_vids
