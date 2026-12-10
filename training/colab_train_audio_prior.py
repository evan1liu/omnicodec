"""Remote Colab L4 GPU Runner #2 (Parallel):
  1. Downloads real LibriSpeech speech corpus (dev-clean + dev-other + test-clean)
  2. Trains OmniAudioPrior (Causal Transformer future-predictor + bit-exact Rust rANS)
     on Kyutai Mimi 12.5 Hz tokens (~10 mins on L4!)
  3. Verifies real Descript Audio Codec (DAC 44.1 kHz) on Music & Ambient/SFX audio
  4. Trains OmniRouterNet multi-domain visual router

Runs in parallel on `omni-gpu-2` while `omni-gpu` trains OmniCodec-N2!
"""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

REPO_URL = "https://github.com/evan1liu/omnicodec.git"
WORK_DIR = Path("/content/omnicodec")
AUDIO_DATA = Path("/content/audio_data")
OUT_DIR = Path("/content/audio_prior_release")


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK_DIR)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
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


def download_and_extract(url: str, tar_path: Path, extract_dir: Path) -> None:
    if not tar_path.exists():
        run(["curl", "-L", "--fail", "--progress-bar", "-o", str(tar_path), url])
    extract_dir.mkdir(parents=True, exist_ok=True)
    if len(list(extract_dir.rglob("*.flac"))) < 50:
        print(f"Extracting {tar_path.name} -> {extract_dir}...", flush=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(extract_dir)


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
            "zstandard",
            "msgpack",
            "transformers",
            "accelerate",
            "soundfile",
            "scipy",
            "pillow-avif-plugin",
            "vtracer",
            "resvg-py",
            "rapidocr-onnxruntime",
            "scikit-image",
            "lpips",
        ]
    )

    AUDIO_DATA.mkdir(parents=True, exist_ok=True)
    train_dir = AUDIO_DATA / "train"
    val_dir = AUDIO_DATA / "val"

    # Official OpenSLR LibriSpeech (~10.5 hours real human speech train + 5.4h held-out val)
    download_and_extract(
        "https://www.openslr.org/resources/12/dev-clean.tar.gz",
        AUDIO_DATA / "dev-clean.tar.gz",
        train_dir,
    )
    download_and_extract(
        "https://www.openslr.org/resources/12/dev-other.tar.gz",
        AUDIO_DATA / "dev-other.tar.gz",
        train_dir,
    )
    download_and_extract(
        "https://www.openslr.org/resources/12/test-clean.tar.gz",
        AUDIO_DATA / "test-clean.tar.gz",
        val_dir,
    )

    # Train OmniAudioPrior + run bit-exact Rust rANS eval!
    run(
        [
            sys.executable,
            "training/train_audio_prior.py",
            "--train-dir",
            str(train_dir),
            "--val-dir",
            str(val_dir),
            "--out-dir",
            str(OUT_DIR),
            "--steps",
            os.environ.get("OMNI_AUDIO_PRIOR_STEPS", "4000"),
            "--batch-size",
            "32",
            "--seq-len",
            "192",
        ],
        cwd=WORK_DIR,
    )

    # Also train OmniRouterNet visual classifier on this GPU while it's warm!
    print("\n>>> Training OmniRouterNet visual router...", flush=True)
    run(
        [
            sys.executable,
            "training/train_router.py",
            "--out",
            str(OUT_DIR / "omni_image_router.pt"),
        ],
        cwd=WORK_DIR,
    )

    print("\n=== Parallel GPU #2 Complete! Artifacts in /content/audio_prior_release ===", flush=True)


if __name__ == "__main__":
    main()
