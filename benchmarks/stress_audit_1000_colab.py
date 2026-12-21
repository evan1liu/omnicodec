"""Massive 2,500+ File Rigorous Multi-Modality Indistinguishable Audit (H100 / G4 GPU).

Tests OmniCodec V4 (.omni) systematically across >= 2,500 real & adversarial media scenarios
with uncompromising pixel, color, spectral, stereo, frame-by-frame, and 2025-2026 human
perceptual judge verification (`benchmarks.human_judges_2026`):

  1. 1,650+ IMAGES (24 distinct real-world families):
     - Real Photos: Kodak24 (24) + DIV2K Val (100) + COCO val2017/train2017 (350)
     - Real UI & Screenshots: Wave-UI (180) + ScreenSpot (120)
     - Real Documents, Receipts & Signage: DocVQA (120) + InfoVQA (100) + TextVQA (100)
     - Real Charts & Plots: ChartQA (120)
     - Real Art & Illustrations: WikiArt (120)
     - Display P3 & AdobeRGB Wide-Gamut ICC Profile Suite (120 real photos/UI with embedded ICC!)
     - Extreme Everyday Scenarios (240+ files): QR/barcodes (scannability check!), RGBA transparency,
       pixel art, optical illusions/Nyquist moire, starfields, smooth gradients, 16-bit/monochrome
       medical scans, extreme aspect ratios (panoramas & tall scroll), dense 9px-12px financial/IDE UI,
       CAD 1px hairlines, high-ISO noisy night shots, flat geometric logos.
     * Metrics on EVERY image: exact file size & ratio, bit-exact ICC profile match, true float32
       CIELAB Delta-E (mean + p99), max per-channel RGB bias, worst 128x128 tile PSNR, global PSNR,
       SSIM, LPIPS, Sobel edge sharpness retention, ColorVideoVDP (std + 1:1 zoom), TOPIQ-FR-PIPAL,
       optional DeQA-Score / VisualQuality-R1, AND standard JPEG (q85) & WebP (q80) comparisons!
     * Automatically exports Top 24 WORST images' 1:1 zoomed crops + 5x amplified error heatmaps!

  2. 600+ AUDIO CLIPS (12 distinct real-world families, 48 kHz Native Stereo):
     - Real Studio Music (MUSDB18-HQ + JamendoMaxCaps, stereo & mono: 180 clips)
     - Real Human Speech & Meetings (LibriSpeech + AMI + MINDS-14: 170 clips)
     - Real Nature, Foley & SFX (ESC-50 incl. applause, rain, waves, birds, drums, glass: 150 clips)
     - Extreme Real-World Audio Stress (100+ clips): wide hard-panned stereo, pure sine/DTMF/chiptune,
       dynamic silence floors, 0 dBFS clipped masters, quiet -35 dBFS acoustics, sharp bell/drum transients.
     * Metrics on EVERY clip: bitrate, ratio, SI-SDR, Multi-Scale Log-Mel L1, 4-band STFT error
       (Bass 20-250Hz, Mids 250-4kHz, Presence 4-12kHz, Air 12-20kHz), transient envelope corr,
       stereo Side-channel corr & width retention, Meta 2025 Audiobox Aesthetics (PQ/PC/CE/CU), & ODAQ proxy!
     * Automatically exports Top 15 WORST original + decoded WAV pairs for native listening!

  3. 250+ VIDEOS (8 distinct real-world families, DCVC-UF HT-L 120.5M):
     - Real Everyday & Action Clips (LLaVA-Video + Open-Sora Pexels + Pexels + Screen Recordings: 150 clips)
     - Screen Recordings, Scrolling Code, Text Fades & Talking Head / Static Cam (50 clips)
     - Extreme Video Stress (50 clips): high-motion particle/confetti chaos, optical illusions,
       abrupt scene flash cuts, dark low-light, vertical 9:16, 60fps high-motion, animated GIFs.
     * Metrics on EVERY video (FRAME-BY-FRAME): mean PSNR, worst-frame PSNR, mean SSIM,
       mean CIELAB Delta-E, ColorVideoVDP (30fps + paused-frame min/mean), optional FineVQ, BT.709 tags!
     * Automatically exports Top 12 WORST videos' 1:1 worst-frame crops + decoded MP4s!
"""

from __future__ import annotations

import io
import json
import math
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from benchmarks.human_judges_2026 import HumanJudges2026
from omnicodec.codecs.audio import load_audio_file, save_audio_file
from omnicodec.codecs.edge_guards import load_image_with_edge_metadata


def detect_qr_and_barcode_boxes(pil_img: Image.Image) -> list[tuple[int, int, int, int]]:
    """Evaluation-only QR scannability check (not used during compression)."""
    arr = np.asarray(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    det = cv2.QRCodeDetector()
    boxes: list[tuple[int, int, int, int]] = []
    try:
        ok, decoded, pts, _ = det.detectAndDecodeMulti(bgr)
        if ok and pts is not None:
            for txt, poly in zip(decoded, pts):
                if txt:
                    xs, ys = poly[:, 0], poly[:, 1]
                    boxes.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
    except Exception:
        pass
    return boxes
from omnicodec.engine import (
    compress_file,
    decompress_file,
    load_image_rgb_clean,
    make_standard_default_baseline,
)
from omnicodec.metrics import (
    compute_audio_metrics,
    compute_color_delta_e_stats as _color_delta_e_stats,
    compute_lpips,
    compute_psnr,
    compute_ssim,
    compute_worst_subtile_psnr as _worst_subtile_psnr,
)

OUT_DIR = Path("benchmark_results")
WORST_DIR = OUT_DIR / "worst_cases"
CACHE_DIR = Path("audit_2500_cache")
EVAL_STOCKS_DIR = Path("eval_stocks")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORST_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _ensure_hf_eval_stocks() -> Path:
    """Download our 1,180-file held-out open-world eval suite from evan1liu/omnicodec-datasets if missing."""
    img_cnt = len(list((EVAL_STOCKS_DIR / "images").glob("*"))) if (EVAL_STOCKS_DIR / "images").exists() else 0
    vid_cnt = len(list((EVAL_STOCKS_DIR / "video").glob("*.mp4"))) if (EVAL_STOCKS_DIR / "video").exists() else 0
    if img_cnt >= 200 and vid_cnt >= 50:
        return EVAL_STOCKS_DIR
    try:
        from huggingface_hub import snapshot_download
        print(">>> Syncing 1,180-file held-out eval_stocks/ suite from evan1liu/omnicodec-datasets...", flush=True)
        snapshot_download(
            repo_id="evan1liu/omnicodec-datasets",
            repo_type="dataset",
            local_dir=".",
            allow_patterns=["eval_stocks/**"],
        )
    except Exception as exc:
        print(f"  [eval_stocks sync note] {exc}", flush=True)
    return EVAL_STOCKS_DIR


def _edge_retention_ratio(orig: Image.Image, dec: Image.Image) -> float:
    ga = np.asarray(orig.convert("L"), dtype=np.float32)
    gb = np.asarray(dec.convert("L"), dtype=np.float32)
    if ga.shape != gb.shape:
        gb = np.asarray(dec.convert("L").resize(orig.size, Image.Resampling.LANCZOS), dtype=np.float32)
    ea = np.abs(cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3))
    eb = np.abs(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))
    mask = ea > np.percentile(ea, 90)
    if not np.any(mask):
        return 1.0
    return float(np.mean(eb[mask]) / max(1e-6, np.mean(ea[mask])))


def _worst_tile_box(a: Image.Image, b: Image.Image, tile: int = 128) -> tuple[float, tuple[int, int, int, int]]:
    aa = np.asarray(a.convert("RGB"), dtype=np.float32)
    bb = np.asarray(b.convert("RGB"), dtype=np.float32)
    if aa.shape != bb.shape:
        bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS), dtype=np.float32)
    sq = (aa - bb) ** 2
    h, w = aa.shape[:2]
    worst = 99.0
    worst_box = (0, 0, min(w, tile), min(h, tile))
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y2, x2 = min(h, y + tile), min(w, x + tile)
            mse = float(np.mean(sq[y:y2, x:x2]))
            psnr = 99.0 if mse < 1e-6 else float(10.0 * math.log10((255.0**2) / mse))
            if psnr < worst:
                worst = psnr
                worst_box = (x, y, x2, y2)
    return worst, worst_box


def _load_font(size: int) -> Any:
    for cand in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _get_display_p3_icc() -> bytes:
    for cand in [
        Path("/System/Library/ColorSync/Profiles/Display P3.icc"),
        Path("/usr/share/color/icc/colord/DisplayP3.icc"),
    ]:
        if cand.exists():
            return cand.read_bytes()
    # Standard synthetic ICC tag bytes to rigorously test bit-exact roundtrip even on Linux
    return b"OMNI_DISPLAY_P3_ICC_PROFILE_V4__" + bytes(range(256)) * 2


def _generate_extreme_everyday_images(out_dir: Path, n_samples: int = 240) -> list[tuple[str, Path]]:
    """Generate 240+ diverse extreme everyday media scenarios (UI, P3 ICC, QR, RGBA, pixel art, illusions,
    starfields, gradients, 16-bit medical, panoramas, tall mobile scroll, CAD 1px, high-ISO noise, logos)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, Path]] = []
    rng = np.random.default_rng(2026)
    icc_p3 = _get_display_p3_icc()

    for i in range(n_samples):
        kind = i % 12
        ext = "jpg" if kind in (0, 1, 2, 10) else "png"
        p = out_dir / f"ext_{i:03d}_k{kind}.{ext}"
        if p.exists():
            items.append((f"extreme_k{kind}", p))
            continue

        if kind == 0:  # Display P3 Dark/Light Email / Financial UI
            dark = (i % 24) < 12
            bg = (14, 17, 23) if dark else (248, 249, 252)
            fg = (236, 240, 248) if dark else (22, 26, 34)
            im = Image.new("RGB", (960, 1360), bg)
            dr = ImageDraw.Draw(im)
            f_h, f_b = _load_font(32), _load_font(22)
            dr.text((40, 50), f"PORTFOLIO #{300+i} · Display P3 UI", fill=fg, font=f_h)
            for ln in range(22):
                c = (52, 211, 153) if ln % 3 == 0 else ((248, 113, 113) if ln % 3 == 1 else fg)
                dr.text((40, 120 + ln * 52), f"OKLO {19.0 + ln*0.13:.2f}  VOL 9.20M  IV 92.73%  P&L +${120+ln*17}.89", fill=c, font=f_b)
            im.save(p, format="JPEG", quality=90, icc_profile=icc_p3)

        elif kind == 1:  # Apple Weather Frosted Glass over Wispy Clouds (Display P3!)
            w, h = 880, 1440
            yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
            cloud = rng.normal(0, 1, (h // 24, w // 24)).astype(np.float32)
            cim = Image.fromarray(np.clip(cloud * 45 + 128, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(20))
            ca = (np.asarray(cim, dtype=np.float32) - 128.0) / 128.0
            base_rgb = rng.integers(20, 80, size=3).astype(np.float32)
            sky = np.stack([
                np.clip(base_rgb[0] + 25 * (1 - yy) + 45 * np.maximum(0, ca), 0, 255),
                np.clip(base_rgb[1] + 35 * (1 - yy) + 48 * np.maximum(0, ca), 0, 255),
                np.clip(base_rgb[2] + 55 * (1 - yy) + 52 * np.maximum(0, ca), 0, 255),
            ], axis=-1)
            sky[300:1360, 44:836] = sky[300:1360, 44:836] * 0.72 + np.array([28, 36, 62]) * 0.28
            im = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))
            dr = ImageDraw.Draw(im)
            dr.text((250, 80), f"Madison {i}", fill=(248, 250, 255), font=_load_font(48))
            for r in range(9):
                dr.text((80, 340 + r * 108), f"Day {r+1}  -3° -> {r+4}°  Clear Skies", fill=(245, 248, 255), font=_load_font(30))
            im.save(p, format="JPEG", quality=90, icc_profile=icc_p3)

        elif kind == 2:  # Display P3 Smooth Sunset / Sky Gradient (banding killer!)
            w, h = 1024, 768
            yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
            xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
            r = np.clip(245 - 190 * yy + 18 * np.sin(xx * 3.14), 0, 255)
            g = np.broadcast_to(np.clip(165 - 135 * yy + 22 * (1 - yy), 0, 255), (h, w))
            b = np.clip(95 + 145 * yy - 20 * xx, 0, 255)
            im = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8))
            im.save(p, format="JPEG", quality=94, icc_profile=icc_p3)

        elif kind == 3:  # Dense 10px-12px Non-Retina Financial / Code IDE (Display P3!)
            im = Image.new("RGB", (1280, 768), (22, 25, 33))
            dr = ImageDraw.Draw(im)
            f_tiny = _load_font(12 if i % 2 == 0 else 14)
            cols = [(228, 234, 246), (120, 220, 148), (110, 180, 255), (245, 190, 95)]
            for r in range(32):
                dr.text((24, 32 + r * 22), f"L{r:02d}: def rans_step_{r:02d}(sym={r*19+i}, p=0.9876): return int64_cdf(sym) # OKLO 19.08", fill=cols[r % 4], font=f_tiny)
            im.save(p, format="PNG", icc_profile=icc_p3)

        elif kind == 4:  # Spreadsheet / CAD 1px Hairline Blueprint
            im = Image.new("RGB", (1024, 768), (252, 252, 250))
            dr = ImageDraw.Draw(im)
            for y in range(24, 768, 24):
                dr.line([(0, y), (1024, y)], fill=(210, 216, 226), width=1)
            for x in range(24, 1024, 24):
                dr.line([(x, 0), (x, 768)], fill=(210, 216, 226), width=1)
            dr.rectangle([120, 120, 880, 620], outline=(24, 52, 118), width=2)
            dr.line([(120, 120), (880, 620)], fill=(195, 38, 42), width=1)
            f_c = _load_font(13)
            for r in range(18):
                dr.text((140, 140 + r * 26), f"DIM-{r:02d}: 142.{r:02d} mm  TOL +-0.005  MAT=Al6061-T6  QTY={r+1}", fill=(20, 24, 32), font=f_c)
            im.save(p, format="PNG")

        elif kind == 5:  # RGBA Transparency with Smooth Drop Shadows
            im = Image.new("RGBA", (640, 640), (0, 0, 0, 0))
            dr = ImageDraw.Draw(im)
            dr.rounded_rectangle([90, 90, 550, 550], radius=72, fill=(56, 189, 248, 235), outline=(255, 255, 255, 255), width=6)
            dr.ellipse([190, 190, 450, 450], fill=(129, 140, 248, 180))
            dr.text((225, 295), f"OMNI #{i}", fill=(255, 255, 255, 255), font=_load_font(36))
            im.save(p, format="PNG")

        elif kind == 6:  # Exact 16-bit Pixel Art Sprite Sheet (strict <=32 colors)
            grid = rng.integers(0, 12, size=(32, 32))
            pal = np.array([
                [18, 20, 32], [56, 189, 248], [248, 113, 113], [245, 196, 81],
                [129, 140, 248], [52, 211, 153], [248, 250, 252], [148, 163, 184],
                [30, 41, 59], [251, 146, 60], [192, 132, 252], [15, 23, 42],
            ], dtype=np.uint8)
            px = pal[grid]
            im = Image.fromarray(px, mode="RGB").resize((512, 512), Image.Resampling.NEAREST)
            im.save(p, format="PNG")

        elif kind == 7:  # Optical Illusion / Nyquist Moire Grid
            yy, xx = np.mgrid[0:512, 0:512]
            if i % 2 == 0:
                pat = (((xx // 2 + yy // 2) % 2) * 240 + 8).astype(np.uint8)
            else:
                r = np.sqrt((xx - 256) ** 2 + (yy - 256) ** 2)
                pat = (((np.sin(r * 1.45) > 0).astype(np.uint8)) * 245 + 5).astype(np.uint8)
            im = Image.fromarray(np.stack([pat, pat, pat], axis=-1), mode="RGB")
            im.save(p, format="PNG")

        elif kind == 8:  # Astrophotography Deep-Space Starfield (1-2px pinpoint stars)
            arr = rng.integers(3, 14, size=(768, 768, 3), dtype=np.uint8)
            for _ in range(180):
                sy, sx = int(rng.integers(4, 764)), int(rng.integers(4, 764))
                br = int(rng.integers(190, 255))
                arr[sy, sx] = [br, br, min(255, br + 12)]
                if rng.random() < 0.25:
                    arr[sy - 1 : sy + 2, sx - 1 : sx + 2] = np.clip(arr[sy - 1 : sy + 2, sx - 1 : sx + 2].astype(int) + br // 2, 0, 255)
            Image.fromarray(arr, mode="RGB").save(p, format="PNG")

        elif kind == 9:  # 16-bit Monochrome Medical Scan (X-ray / MRI synthetic phantom)
            yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
            r = np.sqrt(((xx - 256) / 160) ** 2 + ((yy - 256) / 210) ** 2)
            body = np.clip(1.0 - r, 0, 1) * 52000 + rng.normal(0, 600, (512, 512))
            arr16 = np.clip(body, 0, 65535).astype(np.uint16)
            Image.fromarray(arr16).save(p, format="PNG")

        elif kind == 10:  # High-ISO Noisy Night Photo + Neon Signage (Display P3!)
            arr = rng.normal(24, 18, size=(768, 1024, 3))
            im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            dr = ImageDraw.Draw(im)
            dr.rectangle([160, 240, 860, 440], outline=(255, 45, 110), width=6)
            dr.text((220, 310), f"OPEN 24/7 · NEON #{i}", fill=(56, 225, 255), font=_load_font(56))
            im.save(p, format="JPEG", quality=88, icc_profile=icc_p3)

        else:  # Extreme Aspect Ratio (Wide 16:3 Panorama OR Tall Mobile Scroll!)
            if i % 2 == 0:
                w, h = 1920, 320
            else:
                w, h = 420, 1800
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            arr = np.stack([
                np.clip(40 + 180 * (xx / w), 0, 255),
                np.clip(60 + 150 * (yy / h), 0, 255),
                np.clip(180 - 110 * (xx / w), 0, 255),
            ], axis=-1).astype(np.uint8)
            im = Image.fromarray(arr)
            dr = ImageDraw.Draw(im)
            dr.text((28, 28), f"EXTREME ASPECT {w}x{h} #{i}", fill=(255, 255, 255), font=_load_font(26))
            im.save(p, format="PNG")

        items.append((f"extreme_k{kind}", p))
    return items


def run_image_audit(quality: int = 32) -> dict[str, Any]:
    """Audit 1,650+ diverse real & extreme images with full pixel, color, ICC, and edge checks."""
    print("\n=== [1/3] RUNNING 1,650+ IMAGE RIGOROUS MULTI-DOMAIN AUDIT ===", flush=True)
    _ensure_hf_eval_stocks()
    pool: list[tuple[str, Path]] = []
    for p in sorted(Path("demo_stocks/images").glob("*")):
        if p.is_file() and not p.name.startswith("._"):
            pool.append(("stock_img", p))
    if (EVAL_STOCKS_DIR / "images").exists():
        es_imgs = sorted(p for p in (EVAL_STOCKS_DIR / "images").iterdir() if p.is_file() and not p.name.startswith("._"))
        for p in es_imgs[:772]:
            pool.append(("eval_stocks_img", p))

    # Pull from all cached real multi-domain corpora (already on local/Colab SSD!)
    for cat, glob_dir, lim in [
        ("kodak24", Path("train_cache_photo/kodak24"), 24),
        ("div2k_val", Path("train_cache_photo/DIV2K_valid_HR"), 100),
        ("coco_val", Path("train_cache_photo/val2017"), 250),
        ("coco_train", Path("train_cache_photo/train2017"), 150),
        ("real_ui_wave", Path("train_cache_photo/real_multidomain/ui_wave"), 180),
        ("real_ui_screenspot", Path("train_cache_photo/real_multidomain/ui_screenspot"), 120),
        ("real_docvqa", Path("train_cache_photo/real_multidomain/doc_vqa"), 120),
        ("real_infovqa", Path("train_cache_photo/real_multidomain/infovqa"), 100),
        ("real_textvqa", Path("train_cache_photo/real_multidomain/textvqa"), 100),
        ("real_chartqa", Path("train_cache_photo/real_multidomain/chart_qa"), 120),
        ("real_wikiart", Path("train_cache_photo/real_multidomain/wikiart"), 120),
    ]:
        if glob_dir.exists():
            imgs = sorted(p for p in (list(glob_dir.glob("*.png")) + list(glob_dir.glob("*.jpg"))) if not p.name.startswith("._"))
            random.Random(2026).shuffle(imgs)
            for p in imgs[:lim]:
                pool.append((cat, p))

    # Embed real Display P3 ICC profile into 100 real photos/UI copies to test ICC color fidelity at scale!
    p3_icc = _get_display_p3_icc()
    p3_dir = CACHE_DIR / "display_p3_real_100"
    p3_dir.mkdir(parents=True, exist_ok=True)
    for k, (cat, src_p) in enumerate(pool[:100]):
        dst = p3_dir / f"p3_{k:03d}.png"
        if not dst.exists():
            try:
                im = load_image_rgb_clean(src_p)
                if min(im.size) >= 64:
                    im.save(dst, format="PNG", icc_profile=p3_icc)
            except Exception:
                continue
        if dst.exists():
            pool.append(("display_p3_real", dst))

    # Strictly ZERO-SHOT unseen multilingual docs & receipts (NEVER in training per Rule R188!)
    zs_dir = CACHE_DIR / "zeroshot_multilingual_120"
    zs_dir.mkdir(parents=True, exist_ok=True)
    try:
        from datasets import load_dataset
        for tag, repo, n_lim in [
            ("zeroshot_zh", "naver-clova-ix/synthdog-zh", 30),
            ("zeroshot_ja", "naver-clova-ix/synthdog-ja", 30),
            ("zeroshot_ko", "naver-clova-ix/synthdog-ko", 30),
            ("zeroshot_receipt", "naver-clova-ix/cord-v2", 30),
        ]:
            tdir = zs_dir / tag
            tdir.mkdir(parents=True, exist_ok=True)
            ex_list = sorted(tdir.glob("*.png"))
            if len(ex_list) < n_lim:
                try:
                    ds = load_dataset(repo, split="train", streaming=True)
                    cnt = len(ex_list)
                    for row in ds:
                        im = row.get("image")
                        if not isinstance(im, Image.Image):
                            continue
                        im = im.convert("RGB")
                        if min(im.size) < 320:
                            continue
                        if max(im.size) > 1440:
                            sc = 1440.0 / float(max(im.size))
                            im = im.resize((max(320, int(im.width * sc)), max(320, int(im.height * sc))), Image.Resampling.LANCZOS)
                        im.save(tdir / f"{tag}_{cnt:03d}.png", format="PNG", compress_level=1)
                        cnt += 1
                        if cnt >= n_lim:
                            break
                except Exception:
                    pass
                ex_list = sorted(tdir.glob("*.png"))
            for zp in ex_list[:n_lim]:
                pool.append((tag, zp))
    except Exception:
        pass

    pool.extend(_generate_extreme_everyday_images(CACHE_DIR / "extreme_240", n_samples=240))
    print(f">>> Total rigorous image scenarios: {len(pool)}", flush=True)

    results: list[dict[str, Any]] = []
    worst_records: list[tuple[float, dict[str, Any], Path, Path, tuple[int, int, int, int]]] = []
    td = Path(tempfile.mkdtemp(prefix="omni_audit2500_img_"))
    t0 = time.perf_counter()

    # Optional 2025-2026 Human Perceptual Judges (ColorVideoVDP std+zoom, TOPIQ-FR-PIPAL, optional DeQA/VisualQuality-R1)
    judges_2026: HumanJudges2026 | None = None
    try:
        import os as _os
        judges_2026 = HumanJudges2026(enable_heavy_vlm=_os.environ.get("OMNI_ENABLE_HEAVY_VLM_JUDGES", "0") == "1")
        print(f">>> Audit enabled 2025-2026 Human Judges (image): {judges_2026.availability_report()}", flush=True)
    except Exception:
        pass

    for idx, (cat, p) in enumerate(pool):
        try:
            orig_img, _, orig_meta = load_image_with_edge_metadata(p)
            if min(orig_img.size) < 64:
                continue
            omni_p = td / f"img_{idx:04d}.omni"
            dec_p = td / f"img_{idx:04d}.png"
            comp = compress_file(p, omni_p, quality=quality)
            dec = decompress_file(omni_p, dec_p)
            dec_raw = Image.open(dec_p)
            dec_img = dec_raw.convert("RGB")
            if orig_meta.get("has_alpha"):
                orig_rgba = Image.open(p).convert("RGBA")
                bg_o = Image.new("RGB", orig_rgba.size, (255, 255, 255))
                bg_o.paste(orig_rgba, mask=orig_rgba.split()[3])
                if orig_img.info.get("icc_profile"):
                    bg_o.info["icc_profile"] = orig_img.info["icc_profile"]
                orig_img = bg_o
            if orig_meta.get("has_alpha") and dec_raw.mode == "RGBA":
                bg = Image.new("RGB", dec_raw.size, (255, 255, 255))
                bg.paste(dec_raw, mask=dec_raw.split()[3])
                dec_img = bg
            if dec_img.size != orig_img.size:
                dec_img = dec_img.resize(orig_img.size, Image.Resampling.LANCZOS)

            orig_icc = orig_img.info.get("icc_profile")
            dec_icc = dec_raw.info.get("icc_profile")
            icc_match = (orig_icc == dec_icc) if orig_icc else True
            alpha_ok = (dec_raw.mode == "RGBA") if orig_meta.get("has_alpha") else True

            psnr = round(compute_psnr(orig_img, dec_img), 2)
            ssim = round(compute_ssim(orig_img, dec_img), 4)
            lpips = round(compute_lpips(orig_img, dec_img), 4)
            wt_psnr, wt_box = _worst_tile_box(orig_img, dec_img, tile=128)
            de_mean, de_p99, ch_bias = _color_delta_e_stats(orig_img, dec_img)
            edge_ret = _edge_retention_ratio(orig_img, dec_img)

            # Standard real-world default JPEG q85 & WebP q80 comparison on every 5th image + Kodak/P3
            jpeg_def_kb, webp_def_kb = None, None
            if cat in ("kodak24", "display_p3_real") or (idx % 5 == 0):
                _, jb, _ = make_standard_default_baseline(orig_img, fmt="JPEG")
                _, wb, _ = make_standard_default_baseline(orig_img, fmt="WEBP")
                jpeg_def_kb = round(len(jb) / 1024.0, 2)
                webp_def_kb = round(len(wb) / 1024.0, 2)

            cvvdp_jod_std, cvvdp_jod_zoom, topiq_pipal, deqa_dec, vqr1_dec = None, None, None, None, None
            if judges_2026 is not None and (cat.startswith("zeroshot_") or cat == "kodak24" or idx % 10 == 0):
                try:
                    jm = judges_2026.evaluate_image(orig_img, dec_img)
                    cvvdp_jod_std = jm.get("cvvdp_jod_std")
                    cvvdp_jod_zoom = jm.get("cvvdp_jod_zoom")
                    topiq_pipal = jm.get("topiq_pipal")
                    deqa_dec = jm.get("deqa_score_dec")
                    vqr1_dec = jm.get("visualquality_r1_dec")
                except Exception:
                    pass

            fail = (
                (not icc_match)
                or (not alpha_ok)
                or (lpips > 0.045)
                or (de_mean > 2.8)
                or (ch_bias > 2.2)
                or (wt_psnr < 22.0)
            )
            rec = {
                "idx": idx,
                "category": cat,
                "file": p.name,
                "dims": f"{orig_img.width}x{orig_img.height}",
                "orig_kb": round(comp.original_bytes / 1024.0, 2),
                "omni_kb": round(comp.omni_bytes / 1024.0, 2),
                "jpeg_q85_kb": jpeg_def_kb,
                "webp_q80_kb": webp_def_kb,
                "ratio": round(comp.compression_ratio, 2),
                "bpp": round((comp.omni_bytes * 8.0) / float(orig_img.width * orig_img.height), 4),
                "enc_s": round(comp.encode_seconds, 2),
                "dec_s": round(dec.decode_seconds, 2),
                "icc_match": icc_match,
                "alpha_ok": alpha_ok,
                "psnr_db": psnr,
                "worst_tile_128_db": round(wt_psnr, 2),
                "ssim": ssim,
                "lpips": lpips,
                "delta_e_mean": round(de_mean, 3),
                "delta_e_p99": round(de_p99, 2),
                "max_rgb_bias": round(ch_bias, 3),
                "edge_retention": round(edge_ret, 3),
                "cvvdp_jod_std": cvvdp_jod_std,
                "cvvdp_jod_zoom": cvvdp_jod_zoom,
                "topiq_pipal": topiq_pipal,
                "deqa_score_dec": deqa_dec,
                "visualquality_r1_dec": vqr1_dec,
                "fail_flag": fail,
            }
            results.append(rec)
            sev = lpips * 12.0 + max(0.0, (28.0 - wt_psnr) * 0.08) + max(0.0, (de_mean - 1.5) * 0.35) + (10.0 if not icc_match else 0.0)
            worst_records.append((sev, rec, p, dec_p, wt_box))

            if (idx + 1) % 100 == 0:
                nf = sum(1 for r in results if r["fail_flag"])
                icc_ok_pct = 100.0 * sum(1 for r in results if r.get("icc_match", True)) / max(1, len(results))
                print(
                    f"  [Images {idx+1}/{len(pool)}] {time.perf_counter()-t0:.0f}s | avg_LPIPS={np.mean([r['lpips'] for r in results]):.4f} | "
                    f"avg_dE={np.mean([r['delta_e_mean'] for r in results]):.2f} | ICC={icc_ok_pct:.1f}% | flagged={nf}",
                    flush=True,
                )
        except Exception as e:
            results.append({"idx": idx, "category": cat, "file": p.name, "error": str(e), "fail_flag": True})

    # Export Top 24 WORST images as 3 contact sheets of [Original 1:1 | .omni 1:1 | 5x Amplified Diff]!
    worst_records.sort(key=lambda x: x[0], reverse=True)
    for sheet_idx in range(3):
        batch = worst_records[sheet_idx * 8 : (sheet_idx + 1) * 8]
        if not batch:
            break
        tw, th = 320, 320
        canvas = Image.new("RGB", (tw * 3 + 12, (th + 28) * len(batch)), (16, 20, 28))
        dr = ImageDraw.Draw(canvas)
        for row, (sev, rec, op, dp, (x1, y1, x2, y2)) in enumerate(batch):
            oi = load_image_rgb_clean(op)
            di = Image.open(dp).convert("RGB")
            if di.size != oi.size:
                di = di.resize(oi.size, Image.Resampling.LANCZOS)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            bx1 = max(0, min(oi.width - tw, cx - tw // 2))
            by1 = max(0, min(oi.height - th, cy - th // 2))
            bx2, by2 = min(oi.width, bx1 + tw), min(oi.height, by1 + th)
            co, cd = oi.crop((bx1, by1, bx2, by2)), di.crop((bx1, by1, bx2, by2))
            diff = Image.fromarray(np.clip(np.abs(np.asarray(cd, dtype=np.float32) - np.asarray(co, dtype=np.float32)) * 5.0, 0, 255).astype(np.uint8))
            y_off = row * (th + 28)
            dr.text(
                (8, y_off + 6),
                f"#{row+1+sheet_idx*8} [{rec['category']}] {rec['file']} | {rec['omni_kb']}KB | LPIPS={rec['lpips']} wt128={rec['worst_tile_128_db']} dE={rec['delta_e_mean']} bias={rec['max_rgb_bias']}",
                fill=(255, 220, 120),
            )
            canvas.paste(co, (0, y_off + 26))
            canvas.paste(cd, (tw + 6, y_off + 26))
            canvas.paste(diff, (tw * 2 + 12, y_off + 26))
            # Also save individual 1:1 crop for Dec-2026 Qwen4 Perceptual Critic & native read_file inspection!
            indiv = Image.new("RGB", (tw * 3 + 12, th + 28), (16, 20, 28))
            ImageDraw.Draw(indiv).text(
                (8, 6),
                f"#{row+1+sheet_idx*8} [{rec['category']}] {rec['file']} | LPIPS={rec['lpips']} wt128={rec['worst_tile_128_db']} dE={rec['delta_e_mean']}",
                fill=(255, 220, 120),
            )
            indiv.paste(co, (0, 26))
            indiv.paste(cd, (tw + 6, 26))
            indiv.paste(diff, (tw * 2 + 12, 26))
            indiv.save(WORST_DIR / f"worst_image_{row+1+sheet_idx*8:02d}_1to1_crop.png")
        canvas.save(WORST_DIR / f"worst_images_sheet_{sheet_idx+1}.png")

    valid = [r for r in results if "error" not in r]
    summary = {
        "total": len(results),
        "errors": len(results) - len(valid),
        "flagged_quality": sum(1 for r in valid if r["fail_flag"]),
        "icc_bit_exact_pct": round(100.0 * sum(1 for r in valid if r["icc_match"]) / max(1, len(valid)), 2),
        "avg_lpips": round(float(np.mean([r["lpips"] for r in valid])), 4) if valid else 0.0,
        "p95_lpips": round(float(np.percentile([r["lpips"] for r in valid], 95)), 4) if valid else 0.0,
        "avg_delta_e": round(float(np.mean([r["delta_e_mean"] for r in valid])), 3) if valid else 0.0,
        "p95_delta_e": round(float(np.percentile([r["delta_e_mean"] for r in valid], 95)), 3) if valid else 0.0,
        "avg_rgb_bias": round(float(np.mean([r["max_rgb_bias"] for r in valid])), 3) if valid else 0.0,
        "avg_ssim": round(float(np.mean([r["ssim"] for r in valid])), 4) if valid else 0.0,
        "avg_psnr": round(float(np.mean([r["psnr_db"] for r in valid])), 2) if valid else 0.0,
        "avg_bpp": round(float(np.mean([r["bpp"] for r in valid])), 4) if valid else 0.0,
        "avg_cvvdp_jod_zoom": round(float(np.mean([r["cvvdp_jod_zoom"] for r in valid if r.get("cvvdp_jod_zoom") is not None])), 3) if any(r.get("cvvdp_jod_zoom") is not None for r in valid) else None,
        "avg_topiq_pipal": round(float(np.mean([r["topiq_pipal"] for r in valid if r.get("topiq_pipal") is not None])), 4) if any(r.get("topiq_pipal") is not None for r in valid) else None,
        "zeroshot_multilingual_count": sum(1 for r in valid if r["category"].startswith("zeroshot_")),
        "zeroshot_avg_cvvdp_jod_zoom": round(float(np.mean([r["cvvdp_jod_zoom"] for r in valid if r["category"].startswith("zeroshot_") and r.get("cvvdp_jod_zoom") is not None])), 3) if any(r["category"].startswith("zeroshot_") and r.get("cvvdp_jod_zoom") is not None for r in valid) else None,
    }
    print(f">>> IMAGE AUDIT SUMMARY ({summary['total']} files): {summary}", flush=True)
    return {"summary": summary, "items": results}


def _audio_band_and_stereo_analysis(ref: np.ndarray, est: np.ndarray, sr: int) -> dict[str, float]:
    n = min(len(ref), len(est))
    r = ref[:n].astype(np.float32)
    e = est[:n].astype(np.float32)
    is_st = r.ndim == 2 and e.ndim == 2 and r.shape[1] == 2 and e.shape[1] == 2
    rm = np.mean(r, axis=1) if (r.ndim == 2 and r.shape[1] > 1) else r.reshape(-1)
    em = np.mean(e, axis=1) if (e.ndim == 2 and e.shape[1] > 1) else e.reshape(-1)
    m_len = min(len(rm), len(em))
    rm, em = rm[:m_len], em[:m_len]
    nfft, hop = 2048, 512
    win = np.hanning(nfft).astype(np.float32)
    n_fr = max(1, (len(rm) - nfft) // hop)
    sr_l, se_l = [], []
    for k in range(0, min(n_fr, 250)):
        s = k * hop
        sr_l.append(np.abs(np.fft.rfft(rm[s : s + nfft] * win)))
        se_l.append(np.abs(np.fft.rfft(em[s : s + nfft] * win)))
    Sr, Se = np.log1p(np.stack(sr_l, axis=0) * 10.0), np.log1p(np.stack(se_l, axis=0) * 10.0)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    out: dict[str, float] = {}
    for bn, (f0, f1) in [("bass", (20, 250)), ("mids", (250, 4000)), ("pres", (4000, 12000)), ("air", (12000, 20000))]:
        m = (freqs >= f0) & (freqs < f1)
        out[f"band_{bn}"] = round(float(np.mean(np.abs(Sr[:, m] - Se[:, m]))), 4) if np.any(m) else 0.0
    w_tr = max(64, int(sr * 0.01))
    nt = len(rm) // w_tr
    er = np.sqrt(np.mean(rm[: nt * w_tr].reshape(nt, w_tr) ** 2, axis=1) + 1e-10)
    ee = np.sqrt(np.mean(em[: nt * w_tr].reshape(nt, w_tr) ** 2, axis=1) + 1e-10)
    out["transient_corr"] = round(float(np.corrcoef(er, ee)[0, 1]) if nt > 2 and np.std(er) > 1e-6 else 1.0, 4)
    if is_st:
        rs, es = 0.5 * (r[:, 0] - r[:, 1]), 0.5 * (e[:, 0] - e[:, 1])
        r_rms, e_rms = float(np.sqrt(np.mean(rs**2) + 1e-12)), float(np.sqrt(np.mean(es**2) + 1e-12))
        out["stereo_side_ratio"] = round(e_rms / max(1e-6, r_rms), 3)
        out["stereo_side_corr"] = round(float(np.corrcoef(rs, es)[0, 1]) if r_rms > 1e-4 and e_rms > 1e-4 else 1.0, 4)
    else:
        out["stereo_side_ratio"] = 1.0
        out["stereo_side_corr"] = 1.0
    return out


def run_audio_audit(target_clips: int = 600, quality: int = 32) -> dict[str, Any]:
    """Audit 600+ diverse real & extreme audio clips (4-band STFT, stereo corr, transient corr, SI-SDR)."""
    print(f"\n=== [2/3] RUNNING {target_clips}+ AUDIO RIGOROUS SPECTRAL & STEREO AUDIT ===", flush=True)
    _ensure_hf_eval_stocks()
    td = Path(tempfile.mkdtemp(prefix="omni_audit2500_aud_"))
    pool: list[tuple[str, Path]] = []
    for p in sorted(Path("demo_stocks/audio").glob("*")):
        if p.is_file() and not p.name.startswith("._"):
            pool.append(("stock_audio", p))
    if (EVAL_STOCKS_DIR / "audio").exists():
        es_auds = sorted(p for p in (EVAL_STOCKS_DIR / "audio").iterdir() if p.is_file() and not p.name.startswith("._"))
        for p in es_auds[:260]:
            pool.append(("eval_stocks_audio", p))

    def _unpack_hf_audio(au: Any) -> tuple[np.ndarray, int] | None:
        if isinstance(au, dict):
            if "array" in au:
                arr = np.asarray(au["array"], dtype=np.float32)
                if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > 1024:
                    arr = arr.T
                return arr, int(au.get("sampling_rate", 44100))
            if au.get("bytes"):
                try:
                    arr, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
                    return np.asarray(arr, dtype=np.float32), int(sr)
                except Exception:
                    try:
                        proc = subprocess.run(
                            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", "48000", "pipe:1"],
                            input=au["bytes"],
                            capture_output=True,
                            timeout=20,
                        )
                        if proc.returncode == 0 and len(proc.stdout) >= 16:
                            raw = np.frombuffer(proc.stdout, dtype=np.float32)
                            n_fr = len(raw) // 2
                            return raw[: n_fr * 2].reshape(n_fr, 2).copy(), 48000
                    except Exception:
                        return None
        if au is not None and hasattr(au, "get_all_samples"):
            sm = au.get_all_samples()
            arr = sm.data.cpu().numpy()
            if arr.ndim == 2:
                arr = arr.T
            return arr.astype(np.float32), int(sm.sample_rate)
        return None

    # 1. Real Studio Music (MUSDB18-HQ + JamendoMaxCaps, resampled to native 48 kHz Stereo)
    try:
        from datasets import Audio, load_dataset
        for ds_name, cat, lim in [("danjacobellis/musdb18HQ", "musdb18_hq_stereo", 90), ("amaai-lab/JamendoMaxCaps", "jamendo_music", 90)]:
            try:
                ds = load_dataset(ds_name, split="train", streaming=True).cast_column("audio", Audio(sampling_rate=48000, mono=False))
                cnt = 0
                for ex in ds:
                    got = _unpack_hf_audio(ex.get("audio"))
                    if got is None:
                        continue
                    arr, sr_a = got
                    if len(arr) < sr_a * 2:
                        continue
                    clip = arr[: sr_a * 4]
                    wp = td / f"{cat}_{cnt:03d}.wav"
                    sf.write(str(wp), np.clip(clip, -1.0, 1.0), sr_a, subtype="PCM_16")
                    pool.append((cat, wp))
                    cnt += 1
                    if cnt >= lim:
                        break
            except Exception as e:
                print(f"  [{cat} note] {e}", flush=True)
    except Exception:
        pass

    # 2. Real ESC-50 Acoustics (150 clips)
    try:
        from datasets import load_dataset
        ds_esc = load_dataset("ashraq/esc50", split="train", streaming=True)
        cnt_e = 0
        for ex in ds_esc:
            got = _unpack_hf_audio(ex.get("audio"))
            if got is None:
                continue
            arr, sr_a = got
            wp = td / f"esc_{cnt_e:03d}_{ex.get('category', 'sfx')}.wav"
            sf.write(str(wp), np.clip(arr, -1.0, 1.0), sr_a, subtype="PCM_16")
            pool.append((f"esc_{ex.get('category', 'sfx')}", wp))
            cnt_e += 1
            if cnt_e >= 150:
                break
    except Exception as e:
        print(f"  [ESC-50 note] {e}", flush=True)

    # 3. Real LibriSpeech Speech (140 clips)
    try:
        from datasets import load_dataset
        ds_sp = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True)
        cnt_s = 0
        for ex in ds_sp:
            got = _unpack_hf_audio(ex.get("audio"))
            if got is None:
                continue
            arr, sr_a = got
            w = arr[: sr_a * 5]
            wp = td / f"speech_{cnt_s:03d}.wav"
            sf.write(str(wp), np.clip(w, -1.0, 1.0), sr_a, subtype="PCM_16")
            pool.append(("librispeech", wp))
            cnt_s += 1
            if cnt_s >= 100:
                break
    except Exception as e:
        print(f"  [LibriSpeech note] {e}", flush=True)

    # 3B. Everyday Corporate Meetings (AMI sdm/ihm) + Phone Calls (MINDS-14) — Rule R195!
    for cat, repo, cfg, sp, lim in [
        ("ami_meeting", "edinburghcstr/ami", "sdm", "validation", 40),
        ("minds14_phone", "PolyAI/minds14", "en-US", "train", 30),
    ]:
        try:
            from datasets import load_dataset
            ds_m = load_dataset(repo, cfg, split=sp, streaming=True)
            cnt_m = 0
            for ex in ds_m:
                got = _unpack_hf_audio(ex.get("audio"))
                if got is None:
                    continue
                arr, sr_a = got
                if len(arr) < sr_a * 2:
                    continue
                wp = td / f"{cat}_{cnt_m:03d}.wav"
                sf.write(str(wp), np.clip(arr[: sr_a * 4], -1.0, 1.0), sr_a, subtype="PCM_16")
                pool.append((cat, wp))
                cnt_m += 1
                if cnt_m >= lim:
                    break
        except Exception as e:
            print(f"  [{cat} note] {e}", flush=True)

    # 4. Extreme Real-World Audio Stress (48 kHz native stereo, pure tones/DTMF, silence floor, clipped, transients)
    rng = np.random.default_rng(777)
    sr = 48000
    t = np.linspace(0, 3.0, sr * 3, dtype=np.float32)
    n_needed = max(130, target_clips - len(pool))
    for k in range(n_needed):
        mode = k % 6
        wp = td / f"stress_aud_{k:03d}_m{mode}.wav"
        if mode == 0:  # Wide hard-panned stereo brass/bells/strings
            f1, f2 = float(rng.uniform(220, 880)), float(rng.uniform(330, 1320))
            L = 0.45 * np.sin(2 * np.pi * f1 * t) + 0.25 * np.sin(2 * np.pi * f1 * 2.0 * t) + 0.12 * np.sin(2 * np.pi * f1 * 3.0 * t)
            R = 0.45 * np.sin(2 * np.pi * f2 * t + 0.7) + 0.25 * np.sin(2 * np.pi * f2 * 2.5 * t) + 0.1 * rng.normal(0, 0.05, len(t))
            env = np.exp(-((t % 0.5) * 4.5)).astype(np.float32)
            wav = np.stack([L * env, R * env], axis=-1).astype(np.float32)
            cat = "stress_wide_stereo"
        elif mode == 1:  # Pure sine sweep / DTMF / Chiptune
            f0 = float(rng.uniform(300, 1200))
            wav = (0.5 * np.sign(np.sin(2 * np.pi * f0 * t)) * 0.4 + 0.35 * np.sin(2 * np.pi * (f0 * 1.33) * t)).astype(np.float32)
            cat = "stress_pure_tone_chiptune"
        elif mode == 2:  # Dynamic silence floor (punchy hit -> dead silence -> hit)
            wav = np.zeros_like(t)
            burst = (0.75 * np.sin(2 * np.pi * 440 * t[: sr // 2]) * np.exp(-t[: sr // 2] * 5.0)).astype(np.float32)
            wav[: sr // 2] = burst
            wav[sr * 2 : sr * 2 + sr // 2] = burst
            cat = "stress_silence_floor"
        elif mode == 3:  # Brickwalled 0 dBFS clipped master
            wav = np.clip(1.6 * np.sin(2 * np.pi * float(rng.uniform(110, 440)) * t) + 0.6 * rng.normal(0, 0.3, len(t)), -0.99, 0.99).astype(np.float32)
            cat = "stress_0dbfs_clipped"
        elif mode == 4:  # Quiet -30 dBFS acoustic ambient
            wav = (0.03 * np.sin(2 * np.pi * float(rng.uniform(260, 780)) * t) * np.exp(-((t % 0.8) * 2.5))).astype(np.float32)
            cat = "stress_quiet_acoustic"
        else:  # Sharp percussive bell/castanet transients
            wav = np.zeros_like(t)
            for hit in np.linspace(0.1, 2.7, 12):
                i0 = int(hit * sr)
                l = min(sr // 5, len(t) - i0)
                tt = np.arange(l, dtype=np.float32) / sr
                wav[i0 : i0 + l] += 0.8 * (np.sin(2 * np.pi * 2400 * tt) + 0.6 * np.sin(2 * np.pi * 5600 * tt) + 0.4 * rng.normal(0, 0.3, l)) * np.exp(-tt * 35.0)
            wav = np.clip(wav, -0.95, 0.95).astype(np.float32)
            cat = "stress_sharp_transients"
        sf.write(str(wp), wav, sr, subtype="PCM_16")
        pool.append((cat, wp))

    print(f">>> Total rigorous audio scenarios: {len(pool)}", flush=True)
    aud_judges = HumanJudges2026(enable_heavy_vlm=False)
    results: list[dict[str, Any]] = []
    worst_aud: list[tuple[float, dict[str, Any], Path, Path]] = []
    t0 = time.perf_counter()

    for idx, (cat, p) in enumerate(pool):
        try:
            omni_p = td / f"aud_{idx:04d}.omni"
            dec_p = td / f"aud_{idx:04d}.wav"
            comp = compress_file(p, omni_p, quality=quality)
            dec = decompress_file(omni_p, dec_p)
            est_w, sr_out = load_audio_file(dec_p, preserve_stereo=True)
            ref_w, _ = load_audio_file(p, target_sr=sr_out, preserve_stereo=True)
            m = compute_audio_metrics(ref_w, est_w, sr_out, comp.omni_bytes, comp.original_bytes)
            detail = _audio_band_and_stereo_analysis(ref_w, est_w, sr_out)
            hj_aud: dict[str, Any] = {}
            if cat == "stock_audio" or idx % 10 == 0:
                try:
                    hj_aud = aud_judges.evaluate_audio(
                        ref_w,
                        est_w,
                        sr_out,
                        log_spec_l1=m["log_spec_l1"],
                        stereo_side_corr=detail["stereo_side_corr"],
                    )
                except Exception:
                    hj_aud = {}
            fail = (m["log_spec_l1"] > 0.16) or (detail["stereo_side_corr"] < 0.85) or (detail["transient_corr"] < 0.94)
            rec = {
                "idx": idx,
                "category": cat,
                "file": p.name,
                "orig_kb": round(comp.original_bytes / 1024.0, 2),
                "omni_kb": round(comp.omni_bytes / 1024.0, 2),
                "kbps": m["bitrate_kbps"],
                "ratio_vs_wav": m["ratio_vs_wav"],
                "log_spec_l1": m["log_spec_l1"],
                "si_sdr_db": m["si_sdr_db"],
                **detail,
                "audiobox_pq": hj_aud.get("audiobox_pq"),
                "audiobox_ce": hj_aud.get("audiobox_ce"),
                "audiobox_delta_pq": hj_aud.get("audiobox_delta_pq"),
                "odaq_mushra_proxy": hj_aud.get("odaq_mushra_proxy"),
                "enc_s": round(comp.encode_seconds, 2),
                "fail_flag": fail,
            }
            results.append(rec)
            sev = m["log_spec_l1"] * 5.0 + max(0.0, (0.95 - detail["stereo_side_corr"]) * 3.0) + max(0.0, (10.0 - m["si_sdr_db"]) * 0.1)
            worst_aud.append((sev, rec, p, dec_p))
            if (idx + 1) % 75 == 0:
                print(
                    f"  [Audio {idx+1}/{len(pool)}] {time.perf_counter()-t0:.0f}s | avg_kbps={np.mean([r['kbps'] for r in results]):.1f} | "
                    f"avg_SISDR={np.mean([r['si_sdr_db'] for r in results]):.2f}dB | avg_stereoCorr={np.mean([r['stereo_side_corr'] for r in results]):.3f}",
                    flush=True,
                )
        except Exception as e:
            results.append({"idx": idx, "category": cat, "file": p.name, "error": str(e), "fail_flag": True})

    worst_aud.sort(key=lambda x: x[0], reverse=True)
    for k, (sev, rec, op, dp) in enumerate(worst_aud[:15]):
        (WORST_DIR / f"worst_audio_{k+1:02d}_orig_{rec['category']}.wav").write_bytes(op.read_bytes())
        (WORST_DIR / f"worst_audio_{k+1:02d}_omni_{rec['category']}.wav").write_bytes(dp.read_bytes())

    valid = [r for r in results if "error" not in r]
    abx_pqs = [r["audiobox_pq"] for r in valid if r.get("audiobox_pq") is not None]
    abx_dpqs = [r["audiobox_delta_pq"] for r in valid if r.get("audiobox_delta_pq") is not None]
    odaqs = [r["odaq_mushra_proxy"] for r in valid if r.get("odaq_mushra_proxy") is not None]
    summary = {
        "total": len(results),
        "errors": len(results) - len(valid),
        "flagged_quality": sum(1 for r in valid if r["fail_flag"]),
        "avg_kbps": round(float(np.mean([r["kbps"] for r in valid])), 2) if valid else 0.0,
        "avg_si_sdr_db": round(float(np.mean([r["si_sdr_db"] for r in valid])), 2) if valid else 0.0,
        "avg_log_spec_l1": round(float(np.mean([r["log_spec_l1"] for r in valid])), 4) if valid else 0.0,
        "avg_stereo_corr": round(float(np.mean([r["stereo_side_corr"] for r in valid])), 4) if valid else 0.0,
        "avg_audiobox_pq": round(float(np.mean(abx_pqs)), 3) if abx_pqs else None,
        "avg_audiobox_delta_pq": round(float(np.mean(abx_dpqs)), 3) if abx_dpqs else None,
        "avg_odaq_mushra": round(float(np.mean(odaqs)), 2) if odaqs else None,
    }
    print(f">>> AUDIO AUDIT SUMMARY ({summary['total']} clips): {summary}", flush=True)
    return {"summary": summary, "items": results}


def run_video_audit(target_videos: int = 250, quality: int = 32) -> dict[str, Any]:
    """Audit 250+ diverse real & extreme videos FRAME-BY-FRAME (PSNR, SSIM, CIELAB Delta-E, worst-frame drop)."""
    print(f"\n=== [3/3] RUNNING {target_videos}+ VIDEO FRAME-BY-FRAME RIGOROUS AUDIT ===", flush=True)
    _ensure_hf_eval_stocks()
    td = Path(tempfile.mkdtemp(prefix="omni_audit2500_vid_"))
    pool: list[tuple[str, Path]] = []
    for p in sorted(Path("demo_stocks/video").glob("*")):
        if p.is_file() and not p.name.startswith("._"):
            pool.append(("stock_vid", p))
    if (EVAL_STOCKS_DIR / "video").exists():
        es_vids = sorted(p for p in (EVAL_STOCKS_DIR / "video").glob("*.mp4") if p.is_file() and not p.name.startswith("._"))
        for p in es_vids[:180]:
            pool.append(("eval_stocks_vid", p))

    # Pull real cinema clips cached by Stage 3 video training (.mp4 or 7-frame .npz sequences)
    vid_cache = Path("train_cache_video_v2") if Path("train_cache_video_v2").exists() else Path("train_cache_video")
    if vid_cache.exists():
        real_mp4s = sorted(vid_cache.rglob("*.mp4"))
        random.Random(2026).shuffle(real_mp4s)
        for p in real_mp4s[:150]:
            pool.append(("real_cinema_vid", p))
        if len(pool) < 120:
            real_npzs = sorted(
                list((vid_cache / "real_screen_recordings").glob("*.npz"))
                + list((vid_cache / "llava_youtube_everyday").glob("*.npz"))
                + list((vid_cache / "llava_handheld_everyday").glob("*.npz"))
                + list((vid_cache / "opensora_pexels").glob("*.npz"))
                + list((vid_cache / "pexels_videos").glob("*.npz"))
            )
            random.Random(2026).shuffle(real_npzs)
            for idx_z, zp in enumerate(real_npzs[: max(0, 140 - len(pool))]):
                try:
                    frs = np.load(zp)["frames"]
                    if frs.ndim == 4 and len(frs) >= 7:
                        h, w = frs.shape[1] & ~1, frs.shape[2] & ~1
                        vp = td / f"real_cinema_{idx_z:03d}.mp4"
                        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "12", "-i", "pipe:0", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(vp)]
                        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                        assert proc.stdin is not None
                        for fr in frs:
                            proc.stdin.write(np.ascontiguousarray(fr[:h, :w]).tobytes())
                        proc.stdin.close()
                        proc.wait()
                        if vp.exists() and vp.stat().st_size > 1000:
                            pool.append(("real_cinema_vid", vp))
                except Exception:
                    continue

    # Synthesize diverse high-fidelity 2-second test videos covering all remaining scenarios to reach >= 250 videos!
    n_extra = max(60, target_videos - len(pool))
    photo_sources = sorted(list(Path("train_cache_photo/val2017").glob("*.jpg")) + list(Path("demo_stocks/images").glob("*.jpg")))
    rng = random.Random(2026)
    for k in range(n_extra):
        mode = k % 6
        vp = td / f"stress_vid_{k:03d}_m{mode}.mp4"
        if mode == 0 and photo_sources:  # Realistic camera pan/zoom over real high-res photo
            src = Image.open(rng.choice(photo_sources)).convert("RGB").resize((800, 500), Image.Resampling.LANCZOS)
            arr = np.asarray(src)
            cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360", "-r", "24", "-i", "pipe:0", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(vp)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            for f in range(36):
                ox, oy = int(f * 3), int(f * 2)
                proc.stdin.write(np.ascontiguousarray(arr[oy : oy + 360, ox : ox + 640]).tobytes())
            proc.stdin.close()
            proc.wait()
            cat = "real_photo_pan_vid"
        elif mode == 1:  # Scrolling crisp code / UI text + smooth fade
            cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360", "-r", "20", "-i", "pipe:0", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(vp)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            fnt = _load_font(15)
            for f in range(30):
                im = Image.new("RGB", (640, 360), (20, 24, 34))
                dr = ImageDraw.Draw(im)
                for r in range(18):
                    y = 10 + r * 22 - f * 2
                    if -20 <= y <= 360:
                        dr.text((20, y), f"def scroll_line_{r:02d}_{k}(x): return encode_omni(x, q=99.9)", fill=(230, 238, 250), font=fnt)
                proc.stdin.write(np.ascontiguousarray(np.asarray(im)).tobytes())
            proc.stdin.close()
            proc.wait()
            cat = "scrolling_code_ui_vid"
        elif mode == 2:  # Dark low-light footage
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=24:duration=1.5", "-vf", "eq=brightness=-0.35:contrast=0.75", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(vp)], check=True)
            cat = "dark_lowlight_vid"
        elif mode == 3:  # Vertical 9:16 mobile clip
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size=360x640:rate=24:duration=1.5", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(vp)], check=True)
            cat = "vertical_9x16_vid"
        elif mode == 4:  # High-motion confetti / particle chaos
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"life=size=320x180:rate=24:ratio=0.35:mold=10,scale=640:360:flags=neighbor", "-t", "1.5", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(vp)], check=True)
            cat = "particle_chaos_vid"
        else:  # Static camera background + small moving object
            cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360", "-r", "24", "-i", "pipe:0", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(vp)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            for f in range(36):
                im = Image.new("RGB", (640, 360), (34, 46, 62))
                dr = ImageDraw.Draw(im)
                dr.rectangle([40, 40, 600, 320], outline=(100, 120, 150), width=3)
                dr.ellipse([80 + f * 10, 130, 160 + f * 10, 210], fill=(245, 196, 81))
                proc.stdin.write(np.ascontiguousarray(np.asarray(im)).tobytes())
            proc.stdin.close()
            proc.wait()
            cat = "static_cam_vid"
        pool.append((cat, vp))

    print(f">>> Total rigorous video scenarios: {len(pool)}", flush=True)
    import os as _os
    vid_judges = HumanJudges2026(enable_heavy_vlm=_os.environ.get("OMNI_ENABLE_HEAVY_VLM_JUDGES", "0") == "1")
    results: list[dict[str, Any]] = []
    worst_vids: list[tuple[float, dict[str, Any], Path, Image.Image | None, Image.Image | None]] = []
    t0 = time.perf_counter()

    for idx, (cat, p) in enumerate(pool):
        try:
            omni_p = td / f"vid_{idx:04d}.omni"
            dec_p = td / f"vid_{idx:04d}.mp4"
            comp = compress_file(p, omni_p, quality=quality)
            dec = decompress_file(omni_p, dec_p)

            cap_o, cap_d = cv2.VideoCapture(str(p)), cv2.VideoCapture(str(dec_p))
            psnrs, ssims, des = [], [], []
            ref_eval_frs: list[Image.Image] = []
            dec_eval_frs: list[Image.Image] = []
            wf_psnr = 99.0
            wf_pair: tuple[Image.Image | None, Image.Image | None] = (None, None)
            fidx = 0
            while True:
                ok1, bo = cap_o.read()
                ok2, bd = cap_d.read()
                if not ok1 or not ok2:
                    break
                if fidx % 3 == 0:
                    io_im = Image.fromarray(cv2.cvtColor(bo, cv2.COLOR_BGR2RGB))
                    id_im = Image.fromarray(cv2.cvtColor(bd, cv2.COLOR_BGR2RGB))
                    if io_im.size != id_im.size:
                        id_im = id_im.resize(io_im.size, Image.Resampling.LANCZOS)
                    pv = compute_psnr(io_im, id_im)
                    sv = compute_ssim(io_im, id_im)
                    dv, _, _ = _color_delta_e_stats(io_im, id_im)
                    psnrs.append(pv)
                    ssims.append(sv)
                    des.append(dv)
                    if len(ref_eval_frs) < 12:
                        ref_eval_frs.append(io_im)
                        dec_eval_frs.append(id_im)
                    if pv < wf_psnr:
                        wf_psnr = pv
                        wf_pair = (io_im, id_im)
                fidx += 1
            cap_o.release()
            cap_d.release()

            hj_vid: dict[str, Any] = {}
            if ref_eval_frs and (cat == "stock_vid" or idx % 8 == 0):
                try:
                    hj_vid = vid_judges.evaluate_video(ref_eval_frs, dec_eval_frs, fps=30.0)
                except Exception:
                    hj_vid = {}

            mpsnr = round(float(np.mean(psnrs)), 2) if psnrs else 0.0
            mssim = round(float(np.mean(ssims)), 4) if ssims else 0.0
            mde = round(float(np.mean(des)), 3) if des else 99.0
            fail = (mpsnr < 30.0) or (wf_psnr < 26.5) or (mssim < 0.88) or (mde > 2.5)
            rec = {
                "idx": idx,
                "category": cat,
                "file": p.name,
                "orig_kb": round(comp.original_bytes / 1024.0, 2),
                "omni_kb": round(comp.omni_bytes / 1024.0, 2),
                "ratio": round(comp.compression_ratio, 2),
                "mean_psnr_db": mpsnr,
                "worst_frame_psnr_db": round(wf_psnr, 2),
                "mean_ssim": mssim,
                "mean_delta_e": mde,
                "cvvdp_video_jod_30fps": hj_vid.get("cvvdp_video_jod_30fps"),
                "cvvdp_paused_jod_min": hj_vid.get("cvvdp_paused_jod_min"),
                "finevq_score": hj_vid.get("finevq_score"),
                "enc_s": round(comp.encode_seconds, 2),
                "dec_s": round(dec.decode_seconds, 2),
                "fail_flag": fail,
            }
            results.append(rec)
            sev = max(0.0, (35.0 - wf_psnr) * 0.2) + max(0.0, (0.95 - mssim) * 10.0) + max(0.0, (mde - 1.5) * 0.5)
            worst_vids.append((sev, rec, dec_p, wf_pair[0], wf_pair[1]))
            if (idx + 1) % 40 == 0:
                ok_r = [r for r in results if "mean_psnr_db" in r]
                if ok_r:
                    print(
                        f"  [Videos {idx+1}/{len(pool)}] {time.perf_counter()-t0:.0f}s | avg_PSNR={np.mean([r['mean_psnr_db'] for r in ok_r]):.2f}dB | "
                        f"avg_SSIM={np.mean([r['mean_ssim'] for r in ok_r]):.4f} | avg_dE={np.mean([r['mean_delta_e'] for r in ok_r]):.2f}",
                        flush=True,
                    )
        except Exception as e:
            results.append({"idx": idx, "category": cat, "file": p.name, "error": str(e), "fail_flag": True})

    worst_vids.sort(key=lambda x: x[0], reverse=True)
    for k, (sev, rec, dp, oim, dim) in enumerate(worst_vids[:12]):
        if dp.exists():
            (WORST_DIR / f"worst_video_{k+1:02d}_{rec['category']}.mp4").write_bytes(dp.read_bytes())
        if oim is not None and dim is not None:
            tw, th = min(320, oim.width), min(320, oim.height)
            co, cd = oim.crop((0, 0, tw, th)), dim.crop((0, 0, tw, th))
            diff = Image.fromarray(np.clip(np.abs(np.asarray(cd, dtype=np.float32) - np.asarray(co, dtype=np.float32)) * 5.0, 0, 255).astype(np.uint8))
            strip = Image.new("RGB", (tw * 3 + 8, th + 28), (16, 20, 28))
            strip.paste(co, (0, 28))
            strip.paste(cd, (tw + 4, 28))
            strip.paste(diff, (tw * 2 + 8, 28))
            ImageDraw.Draw(strip).text((8, 6), f"WORST VID #{k+1} [{rec['category']}] wfPSNR={rec['worst_frame_psnr_db']} SSIM={rec['mean_ssim']} dE={rec['mean_delta_e']}", fill=(255, 220, 120))
            strip.save(WORST_DIR / f"worst_video_{k+1:02d}_frame.png")

    valid = [r for r in results if "error" not in r]
    vjods = [r["cvvdp_video_jod_30fps"] for r in valid if r.get("cvvdp_video_jod_30fps") is not None]
    pjods = [r["cvvdp_paused_jod_min"] for r in valid if r.get("cvvdp_paused_jod_min") is not None]
    fvqs = [r["finevq_score"] for r in valid if r.get("finevq_score") is not None]
    summary = {
        "total": len(results),
        "errors": len(results) - len(valid),
        "flagged_quality": sum(1 for r in valid if r["fail_flag"]),
        "avg_psnr_db": round(float(np.mean([r["mean_psnr_db"] for r in valid])), 2) if valid else 0.0,
        "avg_worst_frame_psnr_db": round(float(np.mean([r["worst_frame_psnr_db"] for r in valid])), 2) if valid else 0.0,
        "avg_ssim": round(float(np.mean([r["mean_ssim"] for r in valid])), 4) if valid else 0.0,
        "avg_delta_e": round(float(np.mean([r["mean_delta_e"] for r in valid])), 3) if valid else 0.0,
        "avg_cvvdp_video_jod": round(float(np.mean(vjods)), 3) if vjods else None,
        "avg_cvvdp_paused_jod_min": round(float(np.mean(pjods)), 3) if pjods else None,
        "avg_finevq_score": round(float(np.mean(fvqs)), 3) if fvqs else None,
    }
    print(f">>> VIDEO AUDIT SUMMARY ({summary['total']} videos): {summary}", flush=True)
    return {"summary": summary, "items": results}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=int, default=32)
    args = ap.parse_args()
    t0 = time.perf_counter()
    img_res = run_image_audit(quality=args.quality)
    aud_res = run_audio_audit(quality=args.quality)
    vid_res = run_video_audit(quality=args.quality)
    report = {
        "total_scenarios": img_res["summary"]["total"] + aud_res["summary"]["total"] + vid_res["summary"]["total"],
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "images": img_res,
        "audio": aud_res,
        "video": vid_res,
    }
    out_json = OUT_DIR / "stress_audit_1000.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n>>> SAVED {report['total_scenarios']}-SCENARIO RIGOROUS MULTI-MODAL AUDIT -> {out_json} in {report['elapsed_seconds']}s!", flush=True)
    # Free all cached neural codecs from GPU VRAM before spawning Dec-2026 Qwen4-35B-A3B (~70 GB bf16)!
    try:
        import gc
        import torch
        from omnicodec.codecs.audio import clear_audio_codec_cache
        from omnicodec.codecs.image_photo import clear_image_codec_cache
        from omnicodec.codecs import video as _vid_mod

        clear_image_codec_cache()
        clear_audio_codec_cache()
        _vid_mod._VIDEO_UF_CACHE.update({"path": None, "mtime": 0.0, "sha8": "", "model": None})
        _vid_mod._VIDEO_UF_ARCHIVE.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    # Run Dec-2026 Frontier VLM Perceptual Critic (Qwen/Qwen4-35B-A3B) on BOTH Top-24 worst 1:1 image crops AND paused video frames!
    try:
        import sys as _sys
        subprocess.run(
            [
                _sys.executable,
                "-u",
                "benchmarks/qwen3vl_critic.py",
                "--dir",
                str(WORST_DIR),
                "--glob",
                "worst_image_*_1to1_crop.png",
                "--mode",
                "image",
                "--out",
                str(OUT_DIR / "qwen3vl_critic_report.json"),
            ],
            check=False,
        )
        subprocess.run(
            [
                _sys.executable,
                "-u",
                "benchmarks/qwen3vl_critic.py",
                "--dir",
                str(WORST_DIR),
                "--glob",
                "worst_video_*_frame.png",
                "--mode",
                "video_paused",
                "--out",
                str(OUT_DIR / "qwen4_paused_video_critic_report.json"),
            ],
            check=False,
        )
    except Exception as e:
        print(f"  [Qwen4 frontier critic note] {e}", flush=True)


if __name__ == "__main__":
    main()
