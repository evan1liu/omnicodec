"""One-command serverless GPU deployment on Modal (https://modal.com).

Deploy the public OmniCodec Studio & API on a GPU that scales to zero when idle:
  pip install modal && modal setup
  modal deploy deploy/modal_app.py
"""

from __future__ import annotations

import modal

app = modal.App("omnicodec-studio")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "numpy>=1.26.0,<2.3.0",
        "pillow>=10.4.0",
        "pillow-avif-plugin>=1.4.5",
        "pillow-heif>=1.9.0",
        "opencv-python-headless>=4.10.0",
        "scipy>=1.13.0",
        "zstandard>=0.23.0",
        "msgpack>=1.0.8",
        "typer>=0.12.0",
        "rich>=13.7.0",
        "fastapi>=0.115.0",
        "uvicorn[standard]>=0.30.0",
        "python-multipart>=0.0.9",
        "torch>=2.3.0",
        "torchvision>=0.18.0",
        "transformers>=4.50.0",
        "descript-audio-codec",
        "huggingface-hub>=0.25.0",
        "lpips>=0.1.4",
        "soundfile>=0.12.1",
        "scikit-image>=0.24.0",
        "constriction>=0.5.0",
    )
    .env({"OMNI_PUBLIC_UI": "1"})
    .add_local_dir("omnicodec", remote_path="/root/omnicodec")
)

hf_cache = modal.Volume.from_name("omnicodec-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="L4",
    timeout=300,
    scaledown_window=120,
    volumes={"/root/.cache/huggingface": hf_cache},
)
@modal.asgi_app()
def web():
    import sys

    sys.path.insert(0, "/root")
    from omnicodec.server.app import app as fastapi_app

    return fastapi_app
