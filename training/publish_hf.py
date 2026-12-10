"""Publish trained OmniCodec-N1 weights (PyTorch + Diffusion Adapter + ONNX Student) to Hugging Face Hub.

Usage:
  HF_TOKEN=hf_... uv run python training/publish_hf.py --repo-id evan1liu/omnicodec-n1 --weights-dir models
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


MODEL_CARD = """---
license: mit
tags:
  - image-compression
  - neural-compression
  - diffusion
  - rans
  - omnicodec
---

# OmniCodec-N1 (`.omni`)

Pure end-to-end variable-rate foveated neural image codec with bit-exact Rust rANS entropy coding (`constriction`), 1-step generative diffusion decoding (`OmniDiffDecoder`), and a distilled ~10 MB student decoder (`OmniFastStudentDecoder` / ONNX) sharing the exact same `.omni` bitstream.

- **Codebase & Studio:** https://github.com/evan1liu/omnicodec
- **Zero JPEG / AVIF** inside the neural photo path.
"""


def publish_weights(repo_id: str, weights_dir: Path, token: str | None = None) -> str:
    tok = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    card_path = weights_dir / "README.md"
    if not card_path.exists():
        card_path.write_text(MODEL_CARD, encoding="utf-8")

    api.upload_folder(
        folder_path=str(weights_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload trained OmniCodec-N1 weights",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"Published OmniCodec-N1 weights -> {url}")
    return url


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, default="evan1liu/omnicodec-n1")
    parser.add_argument("--weights-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    publish_weights(args.repo_id, args.weights_dir)
