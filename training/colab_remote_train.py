"""Self-contained Colab A100/H100 training script for `colab exec` / `colab run`.

Runs cleanly on a remote Google Colab GPU VM provisioned via `google-colab-cli`:
  1. Clones or updates https://github.com/evan1liu/omnicodec.git
  2. Installs required packages (constriction, diffusers, peft, lpips, datasets, etc.)
  3. Downloads high-res photo training data (DIV2K train + val via HuggingFace)
  4. Trains OmniCodec-N1:
       - Stage 1: Pure Neural Base Codec (Encoder + Hyperprior + Fast Student)
       - Stage 2: Level 2 1-Step Generative Diffusion Decoder (OmniDiffDecoder + PatchGAN)
       - Stage 3: Level 3 Distilled ~10MB Student Decoder + ONNX export
  5. Evaluates REAL rANS bitstream bytes vs JPEG & AVIF and saves rd_curve.png
  6. Packages trained weights in /content/omnicodec_release/ for `colab download`
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = os.environ.get("OMNI_REPO_URL", "https://github.com/evan1liu/omnicodec.git")
WORK_DIR = Path("/content/omnicodec")
DATA_TRAIN = Path("/content/omni_data/train")
DATA_VAL = Path("/content/omni_data/val")
OUT_DIR = Path("/content/omnicodec_release")

STAGE1_STEPS = int(os.environ.get("OMNI_STAGE1_STEPS", "12000"))
STAGE2_STEPS = int(os.environ.get("OMNI_STAGE2_STEPS", "5000"))
STAGE3_STEPS = int(os.environ.get("OMNI_STAGE3_STEPS", "4000"))


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main() -> None:
    run(["nvidia-smi"])

    if WORK_DIR.exists():
        run(["git", "pull", "--rebase"], cwd=WORK_DIR)
    else:
        run(["git", "clone", REPO_URL, str(WORK_DIR)])

    # Install dependencies fast on Colab VM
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
            "onnx",
            "matplotlib",
            "scikit-image",
            "soundfile",
        ]
    )
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=WORK_DIR)

    # Download high-res DIV2K dataset (800 crisp 2K natural photos) + optional portrait photos
    DATA_TRAIN.mkdir(parents=True, exist_ok=True)
    DATA_VAL.mkdir(parents=True, exist_ok=True)
    if len(list(DATA_TRAIN.glob("*.png"))) < 100:
        print("\n>>> Downloading DIV2K high-resolution photo dataset...", flush=True)
        from datasets import load_dataset

        ds_tr = load_dataset("eugenesiow/Div2k", "bicubic_x4", split="train", trust_remote_code=True)
        for i, row in enumerate(ds_tr):
            row["hr"].save(DATA_TRAIN / f"div2k_tr_{i:04d}.png")
        ds_va = load_dataset("eugenesiow/Div2k", "bicubic_x4", split="validation", trust_remote_code=True)
        for i, row in enumerate(ds_va):
            if i >= 20:
                break
            row["hr"].save(DATA_VAL / f"div2k_va_{i:04d}.png")

        # Also add high-res portrait faces so human selfies & faces look ultra-sharp!
        for hf_face_ds in ["korexyz/celeba-hq-256x256", "mattymchen/celeba-hq"]:
            try:
                print(f">>> Trying portrait dataset {hf_face_ds}...", flush=True)
                ds_face = load_dataset(hf_face_ds, split="train", streaming=True)
                saved = 0
                for row in ds_face:
                    img = row.get("image") or row.get("img")
                    if img is not None:
                        img.convert("RGB").save(DATA_TRAIN / f"face_{saved:04d}.png")
                        saved += 1
                    if saved >= 400:
                        break
                if saved > 0:
                    print(f"Added {saved} high-res portrait photos!", flush=True)
                    break
            except Exception as exc:
                print(f"[info] Skipping {hf_face_ds}: {exc}", flush=True)
    print(f"Dataset ready: {len(list(DATA_TRAIN.glob('*.png')))} train, {len(list(DATA_VAL.glob('*.png')))} val", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Detect VRAM to tune H100/A100 batch size cleanly
    import torch

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 16.0
    bs_base = "16" if vram_gb >= 40 else "8"
    bs_diff = "8" if vram_gb >= 70 else ("4" if vram_gb >= 35 else "2")
    print(f"GPU VRAM: {vram_gb:.1f} GB -> batch_size base={bs_base}, diffusion={bs_diff}", flush=True)

    # Stage 1: Pure Neural Base Codec
    run(
        [
            sys.executable,
            "training/train_omnicodec_n1.py",
            "--stage",
            "base",
            "--data-dir",
            str(DATA_TRAIN),
            "--out-dir",
            str(OUT_DIR),
            "--steps",
            str(STAGE1_STEPS),
            "--batch-size",
            bs_base,
            "--crop-size",
            "256",
            "--lr",
            "2e-4",
        ],
        cwd=WORK_DIR,
    )

    # Stage 2: Level 2 1-Step Generative Diffusion Decoder
    run(
        [
            sys.executable,
            "training/train_omnicodec_n1.py",
            "--stage",
            "diffusion",
            "--data-dir",
            str(DATA_TRAIN),
            "--out-dir",
            str(OUT_DIR),
            "--steps",
            str(STAGE2_STEPS),
            "--batch-size",
            bs_diff,
            "--crop-size",
            "512",
        ],
        cwd=WORK_DIR,
    )

    # Stage 3: Level 3 Distilled ~10 MB Student Decoder + ONNX Export
    run(
        [
            sys.executable,
            "training/train_omnicodec_n1.py",
            "--stage",
            "distill",
            "--data-dir",
            str(DATA_TRAIN),
            "--out-dir",
            str(OUT_DIR),
            "--steps",
            str(STAGE3_STEPS),
            "--batch-size",
            bs_base,
            "--crop-size",
            "256",
        ],
        cwd=WORK_DIR,
    )

    # Tarball the diffusion adapter folder for single-file download via `colab download`
    diff_dir = OUT_DIR / "omnicodec_n1_diff"
    if diff_dir.exists():
        shutil.make_archive(str(OUT_DIR / "omnicodec_n1_diff"), "gztar", str(OUT_DIR), "omnicodec_n1_diff")

    # Auto-publish directly to Hugging Face Hub from the Colab VM if HF_TOKEN is set!
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    hf_repo = os.environ.get("HF_REPO_ID", "evan1liu/omnicodec-n1")
    if hf_token:
        run(
            [
                sys.executable,
                "training/publish_hf.py",
                "--repo-id",
                hf_repo,
                "--weights-dir",
                str(OUT_DIR),
            ],
            cwd=WORK_DIR,
        )

    print("\n=== ALL 3 STAGES COMPLETE! Artifacts in /content/omnicodec_release ===", flush=True)
    for f in sorted(OUT_DIR.iterdir()):
        if f.is_file():
            print(f"  {f.name}: {f.stat().st_size / (1024 * 1024):.2f} MB", flush=True)


if __name__ == "__main__":
    main()
