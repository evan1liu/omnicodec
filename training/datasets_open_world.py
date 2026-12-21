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


def _ensure_zip_dir(url: str, sub: str, ext: str, min_n: int, timeout: int = 300) -> list[Path]:
    d = DATA_DIR / sub
    if not d.exists() or len(list(d.glob(f"*.{ext}"))) < min_n:
        zp = DATA_DIR / f"{sub}.zip"
        if _download_file(url, zp, timeout=timeout):
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(DATA_DIR)
            zp.unlink(missing_ok=True)
    return sorted(d.glob(f"*.{ext}")) if d.exists() else []


def _stream_hf_images(repo: str, cfg: str | None, split: str, sdir: Path, prefix: str, target_n: int, min_side: int = 256, max_side: int = 1600, fmt: str = "PNG") -> list[Path]:
    sdir.mkdir(parents=True, exist_ok=True)
    ext = "jpg" if fmt == "JPEG" else "png"
    existing = sorted(sdir.glob(f"*.{ext}"))
    if len(existing) >= int(target_n * 0.8):
        return existing
    try:
        from datasets import load_dataset
        ds = load_dataset(repo, cfg, split=split, streaming=True) if cfg else load_dataset(repo, split=split, streaming=True)
        saved = len(existing)
        for ex in ds:
            im = _extract_pil_image(ex.get("images") or ex.get("image"))
            if im is None: continue
            im = im.convert("RGB")
            if min(im.size) < min_side: continue
            if max(im.size) > max_side:
                sc = max_side / float(max(im.size))
                im = im.resize((max(min_side, int(im.width * sc)), max(min_side, int(im.height * sc))), Image.Resampling.LANCZOS)
            kw = {"format": "JPEG", "quality": 96} if fmt == "JPEG" else {"format": "PNG", "compress_level": 1}
            im.save(sdir / f"{prefix}_{saved:05d}.{ext}", **kw)
            saved += 1
            if saved >= target_n: break
    except Exception as e:
        print(f"  [{prefix} note] {e}", flush=True)
    return sorted(sdir.glob(f"*.{ext}"))


def ensure_datasets() -> tuple[list[Path], list[Path], list[Path]]:
    """Download/cache Kodak24 (held-out val), DIV2K Train+Val HR, COCO, Flickr2K, and real multi-domain web media."""
    kodak_dir = DATA_DIR / "kodak24"
    kodak_dir.mkdir(parents=True, exist_ok=True)
    kodak_paths = []
    for i in range(1, 25):
        p = kodak_dir / f"kodim{i:02d}.png"
        if not p.exists(): _download_file(f"https://r0k.us/graphics/kodak/kodak/kodim{i:02d}.png", p, timeout=25)
        if p.exists() and p.stat().st_size > 50_000: kodak_paths.append(p)
    div2k_val = _ensure_zip_dir("http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip", "DIV2K_valid_HR", "png", 50)
    div2k_list = _ensure_zip_dir("http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip", "DIV2K_train_HR", "png", 500, 600)
    train_paths = list(div2k_list) + _ensure_zip_dir("http://images.cocodataset.org/zips/val2017.zip", "val2017", "jpg", 4000)
    if torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024**3) >= 35):
        c_tr = _ensure_zip_dir("http://images.cocodataset.org/zips/train2017.zip", "train2017", "jpg", 25000, 1200)
        random.Random(2026).shuffle(c_tr)
        train_paths.extend(c_tr[:32000])
        train_paths.extend(_stream_hf_images("yangtao9009/Flickr2K", None, "train", DATA_DIR / "flickr2k", "fl", 2400, 384, 1600, "JPEG"))
    hf_specs = [
        ("ui_wave", "agentsea/wave-ui", None, "train", 2500), ("ui_screenspot", "rootsautomation/ScreenSpot", None, "test", 610),
        ("doc_vqa", "nielsr/docvqa_1200_examples", None, "train", 1100), ("chart_qa", "HuggingFaceM4/ChartQA", None, "train", 2200),
        ("wikiart", "huggan/wikiart", None, "train", 2500), ("textvqa", "lmms-lab/textvqa", None, "validation", 2500),
        ("infovqa", "lmms-lab/DocVQA", "InfographicVQA", "validation", 1200),
    ]
    real_md_train, real_md_val = [], []
    for tag, repo, cfg, split, target_n in hf_specs:
        ex = _stream_hf_images(repo, cfg, split, DATA_DIR / "real_multidomain" / tag, tag, target_n)
        (real_md_train.extend(ex[:-4]), real_md_val.extend(ex[-4:])) if len(ex) > 8 else real_md_train.extend(ex)
    return (div2k_list * 2) + train_paths + (real_md_train * 2), (kodak_paths if len(kodak_paths) >= 12 else div2k_val[:24]), (real_md_val[:24] if len(real_md_val) >= 8 else div2k_val[:12])


def ensure_open_world_datasets() -> tuple[list[Path], list[Path], list[Path], list[Path]]:
    """Pure Open-World Real Training Corpus (Rule R188) + strictly held-out zero-shot eval."""
    base_train, kodak_val, ui_val = ensure_datasets()
    fv_dir = DATA_DIR / "open_world_finevision"
    fv_target = int(os.environ.get("OMNI_FINEVISION_TARGET", "3000"))
    fv_existing = sorted(fv_dir.glob("*.png")) if fv_dir.exists() else []
    if len(fv_existing) < int(fv_target * 0.80):
        try:
            from datasets import get_dataset_config_names
            cfgs = list(get_dataset_config_names("HuggingFaceM4/FineVision"))
            random.Random(2026).shuffle(cfgs)
            per_cfg = max(80, fv_target // max(1, min(80, len(cfgs))))
            for cfg in cfgs[:80]:
                if len(list(fv_dir.glob("*.png"))) >= fv_target: break
                _stream_hf_images("HuggingFaceM4/FineVision", cfg, "train", fv_dir, f"fv_{cfg[:8]}", len(list(fv_dir.glob("*.png"))) + per_cfg, 320, 1600)
        except Exception as e:
            print(f"  [FineVision stream note] {e}", flush=True)
        fv_existing = sorted(fv_dir.glob("*.png")) if fv_dir.exists() else []
    zeroshot_val = []
    for tag, repo, split, n in [("zh_zs", "naver-clova-ix/synthdog-zh", "train", 4), ("ja_zs", "naver-clova-ix/synthdog-ja", "train", 4), ("ko_zs", "naver-clova-ix/synthdog-ko", "train", 4), ("receipt_zs", "naver-clova-ix/cord-v2", "train", 4)]:
        zeroshot_val.extend(_stream_hf_images(repo, None, split, DATA_DIR / "zeroshot_eval_only" / tag, tag, n, 320, 1440)[:n])
    return list(base_train) + (fv_existing * 2), kodak_val, ui_val, zeroshot_val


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
# Perceptual Spatial / Edge Loss Helpers
# ---------------------------------------------------------------------------


def _edge_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gx = x[:, :, :, 1:] - x[:, :, :, :-1]
    gy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return gx, gy


# ---------------------------------------------------------------------------
# Open-World Everyday Video Corpus Loaders (for OmniVideo-V4 DCVC-UF HT-L)
# ---------------------------------------------------------------------------


def _resize_frame(arr: np.ndarray, crop_min: int, max_side: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if min(h, w) < crop_min:
        sc = float(crop_min) / float(max(1, min(h, w)))
        return cv2.resize(arr, (max(crop_min, int(w * sc)), max(crop_min, int(h * sc))), interpolation=cv2.INTER_AREA)
    if max(h, w) > max_side:
        sc = float(max_side) / float(max(h, w))
        return cv2.resize(arr, (max(crop_min, int(w * sc)), max(crop_min, int(h * sc))), interpolation=cv2.INTER_AREA)
    return arr


def _extract_7frame_clips_from_mp4_path(
    mp4_path: Path, out_dir: Path, saved: int, target_clips: int, seq_len: int = 7, crop_min: int = 256, max_windows: int = 3, preserve_sharp_ui: bool = False
) -> int:
    cap, max_side = cv2.VideoCapture(str(mp4_path)), (768 if preserve_sharp_ui else 512)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n_frames < seq_len + 2:
        raw_frs: list[np.ndarray] = []
        while len(raw_frs) < 240:
            ok, bgr = cap.read()
            if not ok or bgr is None: break
            raw_frs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        for s0 in sorted(set([0, len(raw_frs) // 3, max(0, len(raw_frs) - seq_len)]))[:max_windows]:
            if saved >= target_clips or len(raw_frs) < s0 + seq_len: break
            np.savez(out_dir / f"clip_{saved:05d}.npz", frames=np.stack([_resize_frame(a, crop_min, max_side) for a in raw_frs[s0 : s0 + seq_len]], axis=0))
            saved += 1
        return saved
    stride = max(1, (n_frames - seq_len) // max(1, max_windows))
    for s0 in sorted(set(min(n_frames - seq_len, i * stride) for i in range(max_windows))):
        if saved >= target_clips: break
        cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
        frs = []
        for _ in range(seq_len):
            ok, bgr = cap.read()
            if not ok or bgr is None: break
            frs.append(_resize_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), crop_min, max_side))
        if len(frs) == seq_len:
            np.savez(out_dir / f"clip_{saved:05d}.npz", frames=np.stack(frs, axis=0))
            saved += 1
    cap.release()
    return saved


def _extract_7frame_clips_from_hf_video(repo_id: str, col_name: str, out_dir: Path, target_clips: int, crop_min: int = 288, seq_len: int = 7) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.npz"))
    if len(existing) >= int(target_clips * 0.85):
        return existing
    from datasets import load_dataset
    saved = len(existing)
    try:
        for ex in load_dataset(repo_id, split="train", streaming=True):
            if saved >= target_clips: break
            vid = ex.get(col_name)
            if vid is None or len(vid) < seq_len + 2: continue
            s0 = random.randint(0, len(vid) - seq_len)
            frs = [_resize_frame(vid[fi].permute(1, 2, 0).cpu().numpy().astype(np.uint8) if hasattr(vid[fi], "permute") else np.asarray(vid[fi], dtype=np.uint8), crop_min, 512) for fi in range(s0, s0 + seq_len)]
            np.savez(out_dir / f"clip_{saved:05d}.npz", frames=np.stack(frs, axis=0))
            saved += 1
    except Exception:
        pass
    return sorted(out_dir.glob("*.npz"))


def _extract_7frame_clips_from_hf_video_tars(repo_id: str, tar_paths: list[str], out_dir: Path, target_clips: int = 2500, seq_len: int = 7, crop_min: int = 256) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.npz"))
    if len(existing) >= int(target_clips * 0.85):
        return existing
    from huggingface_hub import hf_hub_download
    saved = len(existing)
    for tp in tar_paths:
        if saved >= target_clips: break
        try:
            local_tar = hf_hub_download(repo_id=repo_id, filename=tp, repo_type="dataset")
            with tempfile.TemporaryDirectory(prefix="omni_vidtar_") as td, tarfile.open(local_tar, "r:*") as tf:
                members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".mp4", ".mkv", ".webm", ".mov"))]
                random.Random(2026).shuffle(members)
                for m in members:
                    if saved >= target_clips: break
                    fobj = tf.extractfile(m)
                    if fobj is None: continue
                    mp = Path(td) / f"v_{saved}.mp4"
                    mp.write_bytes(fobj.read())
                    saved = _extract_7frame_clips_from_mp4_path(mp, out_dir, saved, target_clips, seq_len=seq_len, crop_min=crop_min, max_windows=2)
                    mp.unlink(missing_ok=True)
            Path(local_tar).unlink(missing_ok=True)
        except Exception:
            continue
    return sorted(out_dir.glob("*.npz"))


def _extract_7frame_clips_from_screen_recording_repos(repos: list[str], out_dir: Path, target_clips: int = 800, seq_len: int = 7, crop_min: int = 256) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.npz"))
    if len(existing) >= int(target_clips * 0.80):
        return existing
    from huggingface_hub import HfApi, hf_hub_download
    api, saved = HfApi(), len(existing)
    for repo in repos:
        if saved >= target_clips: break
        try:
            for fn in [f for f in api.list_repo_files(repo, repo_type="dataset") if f.lower().endswith((".mp4", ".mov", ".webm", ".mkv"))]:
                if saved >= target_clips: break
                lp = Path(hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset"))
                saved = _extract_7frame_clips_from_mp4_path(lp, out_dir, saved, target_clips, seq_len=seq_len, crop_min=crop_min, max_windows=24, preserve_sharp_ui=True)
        except Exception:
            continue
    return sorted(out_dir.glob("*.npz"))


def prepare_video_corpus(scaled_vid: bool = True, crop: int = 256) -> tuple[list[Path], list[Path], list[np.ndarray], list[list[np.ndarray]]]:
    real_vids: list[list[np.ndarray]] = []
    for vdir in (Path("demo_stocks/video"), Path("demo_stocks/adversarial/video")):
        if not vdir.exists(): continue
        for vp in sorted(p for p in vdir.glob("*.mp4") if not p.name.startswith("._")):
            cap, frs = cv2.VideoCapture(str(vp)), []
            while len(frs) < 60:
                ok, bgr = cap.read()
                if not ok: break
                frs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
            if len(frs) >= 8: real_vids.append(frs)
    clips_7f, clips_3f = [], []
    if scaled_vid:
        VIDEO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        clips_7f += _extract_7frame_clips_from_hf_video_tars("lmms-lab/LLaVA-Video-178K", ["0_30_s_youtube_v0_1/0_30_s_youtube_v0_1_videos_1.tar.gz", "0_30_s_youtube_v0_1/0_30_s_youtube_v0_1_videos_2.tar.gz", "30_60_s_youtube_v0_1/30_60_s_youtube_v0_1_videos_1.tar.gz"], VIDEO_CACHE_DIR / "llava_youtube_everyday", 2500)
        clips_7f += _extract_7frame_clips_from_hf_video_tars("lmms-lab/LLaVA-Video-178K", ["0_30_s_nextqa/0_30_s_nextqa_videos_1.tar.gz", "0_30_s_academic_v0_1/0_30_s_academic_v0_1_videos_1.tar.gz", "0_30_s_activitynetqa/0_30_s_activitynetqa_videos_1.tar.gz"], VIDEO_CACHE_DIR / "llava_handheld_everyday", 2000)
        clips_7f += _extract_7frame_clips_from_screen_recording_repos(["HumynLabs/flight-booking-screen-recording", "vvijwal/Quick_Commerce_Grocery_App_Screen_Recording_Dataset", "ijlewis/Food_Delivery_App_Screen_Recording_Dataset"], VIDEO_CACHE_DIR / "real_screen_recordings", 800)
        clips_7f += _extract_7frame_clips_from_hf_video("zengxianyu/open-sora-pexels-subset", "mp4", VIDEO_CACHE_DIR / "opensora_pexels", 1800)
        clips_7f += _extract_7frame_clips_from_hf_video("minh132/pexels-videos", "video", VIDEO_CACHE_DIR / "pexels_videos", 1000)
        clips_3f = sorted((VIDEO_CACHE_DIR / "vimeo90k_triplets").glob("*.npz"))
    photo_pool: list[np.ndarray] = []
    for pdir in (Path("train_cache_photo/real_multidomain/ui_wave"), Path("train_cache_photo/real_multidomain/doc_vqa"), Path("train_cache_photo/DIV2K_train_HR"), Path("demo_stocks/images")):
        if not pdir.exists(): continue
        cands = sorted(list(pdir.glob("*.png")) + list(pdir.glob("*.jpg")))
        random.Random(2026).shuffle(cands)
        for p in cands[:300]:
            try:
                im = Image.open(p).convert("RGB")
                if min(im.size) >= crop + 64:
                    if max(im.size) > 768:
                        sc = 768.0 / max(im.size)
                        im = im.resize((max(crop + 64, int(im.width * sc)), max(crop + 64, int(im.height * sc))), Image.Resampling.BICUBIC)
                    photo_pool.append(np.asarray(im, dtype=np.uint8))
            except Exception:
                continue
            if len(photo_pool) >= 800: break
        if len(photo_pool) >= 800: break
    return clips_7f, clips_3f, photo_pool, real_vids
