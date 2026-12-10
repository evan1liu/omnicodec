"""Remote Colab GPU Runner for OmniCodec-N2 (OneDC + DiffO + Foveated 1-Step Diffusion).

Designed to run via:
  colab --auth=adc exec -s omni-gpu -f training/colab_train_n2.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/evan1liu/omnicodec.git"
WORK_DIR = Path("/content/omnicodec")
DATA_TRAIN = Path("/content/omni_data/train")
DATA_VAL = Path("/content/omni_data/val")
OUT_DIR = Path("/content/omnicodec_n2_release")

PHASE_A_STEPS = int(os.environ.get("OMNI_PHASE_A_STEPS", "1200"))
PHASE_B_STEPS = int(os.environ.get("OMNI_PHASE_B_STEPS", "1400"))


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    merged_env = os.environ.copy()
    merged_env["PYTHONPATH"] = str(WORK_DIR)
    merged_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if env:
        merged_env.update(env)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")


def main() -> None:
    run(["nvidia-smi"])
    if WORK_DIR.exists():
        run(["git", "pull", "--rebase"], cwd=WORK_DIR)
    else:
        run(["git", "clone", REPO_URL, str(WORK_DIR)])

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "constriction",
            "pillow-avif-plugin",
            "zstandard",
            "msgpack",
            "lpips",
            "diffusers",
            "transformers",
            "peft",
            "accelerate",
            "datasets",
            "vtracer",
            "resvg-py",
            "rapidocr-onnxruntime",
            "scikit-image",
            "soundfile",
            "matplotlib",
        ]
    )
    # All packages already installed above; PYTHONPATH=/content/omnicodec exposes omnicodec directly!

    DATA_TRAIN.mkdir(parents=True, exist_ok=True)
    DATA_VAL.mkdir(parents=True, exist_ok=True)

    if len(list(DATA_TRAIN.glob("*.png"))) < 100:
        print("\n>>> Downloading official DIV2K high-resolution photo dataset (ETH Zurich)...", flush=True)
        import zipfile

        div_tr_zip = Path("/content/DIV2K_train_HR.zip")
        div_va_zip = Path("/content/DIV2K_valid_HR.zip")
        if not div_tr_zip.exists():
            run(["curl", "-L", "--fail", "--progress-bar", "-o", str(div_tr_zip), "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"])
        if not div_va_zip.exists():
            run(["curl", "-L", "--fail", "--progress-bar", "-o", str(div_va_zip), "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"])

        with zipfile.ZipFile(div_tr_zip) as zf:
            for member in zf.namelist():
                if member.lower().endswith(".png"):
                    out_f = DATA_TRAIN / Path(member).name
                    if not out_f.exists():
                        out_f.write_bytes(zf.read(member))
        with zipfile.ZipFile(div_va_zip) as zf:
            val_names = sorted(m for m in zf.namelist() if m.lower().endswith(".png"))[:20]
            for member in val_names:
                out_f = DATA_VAL / Path(member).name
                if not out_f.exists():
                    out_f.write_bytes(zf.read(member))

        # Also pull Parquet-native high-res portraits so human faces stay ultra-sharp!
        from datasets import load_dataset

        for face_ds in ["mattymchen/celeba-hq", "bitmind/ffhq-256", "korexyz/celeba-hq-256x256"]:
            try:
                ds_f = load_dataset(face_ds, split="train", streaming=True)
                n = 0
                for row in ds_f:
                    img = row.get("image") or row.get("img")
                    if img is not None:
                        img.convert("RGB").save(DATA_TRAIN / f"face_{n:04d}.png")
                        n += 1
                    if n >= 400:
                        break
                if n > 0:
                    print(f"Added {n} high-res portraits from {face_ds}!", flush=True)
                    break
            except Exception as exc:
                print(f"[info] skipping {face_ds}: {exc}", flush=True)

    print(f"Dataset ready: {len(list(DATA_TRAIN.glob('*.png')))} train, {len(list(DATA_VAL.glob('*.png')))} val", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    import torch

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 16.0
    bs = "8" if vram_gb >= 40 else "4"
    print(f"GPU VRAM: {vram_gb:.1f} GB -> batch_size={bs}", flush=True)

    run(
        [
            sys.executable,
            "training/train_omnicodec_n2.py",
            "--data-dir",
            str(DATA_TRAIN),
            "--out-dir",
            str(OUT_DIR),
            "--phase-a-steps",
            str(PHASE_A_STEPS),
            "--phase-b-steps",
            str(PHASE_B_STEPS),
            "--batch-size",
            bs,
            "--crop-size",
            "512",
        ],
        cwd=WORK_DIR,
    )

    # Evaluate REAL rANS bitstream bytes on validation photos vs JPEG & AVIF!
    print("\n>>> Evaluating REAL OmniCodec-N2 rANS Bitstream vs JPEG & AVIF on DIV2K Val...", flush=True)
    eval_code = """
import json
from pathlib import Path
from PIL import Image
from omnicodec.neural.codec_n2 import OmniCodecN2System
from omnicodec.engine import make_matched_size_baseline
from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim

out_dir = Path('/content/omnicodec_n2_release')
sys_m = OmniCodecN2System(device='cuda')
sys_m.load_all(out_dir / 'omnicodec_n2')

val_imgs = sorted(Path('/content/omni_data/val').glob('*.png'))[:8]
report = []
for q in [10, 35, 65, 90]:
    bpps, l_n2, l_jpg, l_avif, p_n2, s_n2, ratios = [], [], [], [], [], [], []
    for vp in val_imgs:
        im = Image.open(vp).convert('RGB')
        im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        import io
        j90 = io.BytesIO(); im.save(j90, format='JPEG', quality=90, optimize=True)
        orig_jpg_sz = len(j90.getvalue())
        bs, meta = sys_m.compress_pil(im, quality=q)
        rec = sys_m.decompress_pil(bs, use_diffusion=True)
        jm, _, _ = make_matched_size_baseline(im, len(bs), fmt='JPEG')
        am, _, _ = make_matched_size_baseline(im, len(bs), fmt='AVIF')
        bpps.append(meta['bpp'])
        ratios.append(orig_jpg_sz / max(1, len(bs)))
        l_n2.append(compute_lpips(im, rec))
        l_jpg.append(compute_lpips(im, jm))
        l_avif.append(compute_lpips(im, am))
        p_n2.append(compute_psnr(im, rec))
        s_n2.append(compute_ssim(im, rec))
    row = {
        'q': q,
        'bpp': round(sum(bpps)/len(bpps), 4),
        'ratio_vs_jpg90': round(sum(ratios)/len(ratios), 1),
        'lpips_n2': round(sum(l_n2)/len(l_n2), 4),
        'lpips_jpeg_matched': round(sum(l_jpg)/len(l_jpg), 4),
        'lpips_avif_matched': round(sum(l_avif)/len(l_avif), 4),
        'psnr_n2': round(sum(p_n2)/len(p_n2), 2),
        'ssim_n2': round(sum(s_n2)/len(s_n2), 4),
    }
    report.append(row)
    print(f"q={q:2d} | bpp={row['bpp']:.4f} ({row['ratio_vs_jpg90']:.1f}x vs JPG90) | LPIPS N2={row['lpips_n2']:.4f} vs AVIF={row['lpips_avif_matched']:.4f} vs JPEG={row['lpips_jpeg_matched']:.4f} | PSNR={row['psnr_n2']:.2f}dB", flush=True)
(out_dir / 'eval_n2.json').write_text(json.dumps(report, indent=2))
"""
    run([sys.executable, "-c", eval_code], cwd=WORK_DIR)

    # Distill standalone ~14 MB Fast Encoder + Fast Student Decoder right on this L4!
    print("\n>>> Distilling Standalone Fast Student Encoder+Decoder (~14 MB, <150ms local decode)...", flush=True)
    run(
        [
            sys.executable,
            "training/distill_n2_student.py",
            "--n2-dir",
            str(OUT_DIR / "omnicodec_n2"),
            "--data-dir",
            str(DATA_TRAIN),
            "--out-dir",
            str(OUT_DIR / "omnicodec_n2"),
            "--steps",
            os.environ.get("OMNI_DISTILL_STEPS", "1200"),
            "--batch-size",
            "6" if vram_gb >= 36 else "4",
        ],
        cwd=WORK_DIR,
    )

    n2_dir = OUT_DIR / "omnicodec_n2"
    if n2_dir.exists():
        shutil.make_archive(str(OUT_DIR / "omnicodec_n2"), "gztar", str(OUT_DIR), "omnicodec_n2")
    print("\n=== OmniCodec-N2 Archive Ready: /content/omnicodec_n2_release/omnicodec_n2.tar.gz ===", flush=True)


if __name__ == "__main__":
    main()
