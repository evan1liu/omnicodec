"""Hugging Face Spaces ZeroGPU ($0 Free GPU) Host for .omni Studio.

Serves the exact same pixel-for-pixel .omni Studio web interface (`index.html`)
at `/` while executing neural compression, restoration, and A/B inspection inside
official `@spaces.GPU` ZeroGPU workers.
"""

from __future__ import annotations

import os
from pathlib import Path

# Disable Gradio SSR before importing gradio/spaces so FastAPI owns `/` cleanly
os.environ.setdefault("GRADIO_SSR_MODE", "false")
os.environ.setdefault("OMNI_DISABLE_PREWARM", "1")

try:
    import spaces  # MUST be imported before torch / transformers / omnicodec
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(duration: int = 60):
            def _dec(fn):
                return fn
            return _dec
    spaces = _DummySpaces()  # type: ignore[assignment]

import gradio as gr
import uvicorn

HF_WEIGHTS_REPO = os.environ.get("OMNI_HF_WEIGHTS_REPO", "evan1liu/omnicodec-weights")


def _ensure_weights() -> None:
    models_dir = Path("models")
    if (
        (models_dir / "omni_image_v3_dual.pt").exists()
        and (models_dir / "omni_audio_prior_dac44k.pt").exists()
        and (models_dir / "omni_video_dcvc_uf.pt").exists()
    ):
        return
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=HF_WEIGHTS_REPO,
            local_dir=str(models_dir),
            ignore_patterns=["base_models/*"],
        )
    except Exception:
        pass


_ensure_weights()

import omnicodec.server.app as studio_srv  # noqa: E402


@spaces.GPU(duration=60)
def _gpu_compress(*args, **kwargs):
    return studio_srv.compress_file(*args, **kwargs)


@spaces.GPU(duration=60)
def _gpu_decompress(*args, **kwargs):
    return studio_srv.decompress_file(*args, **kwargs)


@spaces.GPU(duration=60)
def _gpu_inspect_image(job_id, job_dir, in_path, omni_path, payload):
    return studio_srv._inspect_image_sync(job_id, job_dir, in_path, omni_path, payload)


@spaces.GPU(duration=60)
def _gpu_inspect_audio(job_id, job_dir, in_path, omni_path, payload):
    return studio_srv._inspect_audio_sync(job_id, job_dir, in_path, omni_path, payload)


@spaces.GPU(duration=15)
def _gpu_ping() -> str:
    return "ready"


studio_srv._run_gpu_compress = _gpu_compress
studio_srv._run_gpu_decompress = _gpu_decompress
studio_srv._run_gpu_inspect_image = _gpu_inspect_image
studio_srv._run_gpu_inspect_audio = _gpu_inspect_audio

# Mount minimal Gradio ZeroGPU bridge at /gradio so HF ZeroGPU SDK registers cleanly,
# while FastAPI serves the exact .omni Studio UI & APIs at `/` and `/api/*`.
with gr.Blocks(title=".omni Studio ZeroGPU Engine") as _zero_bridge:
    gr.Markdown("`.omni Studio` ZeroGPU backend active.")
    _ping_btn = gr.Button("Check GPU")
    _ping_out = gr.Textbox(label="Status")
    _ping_btn.click(_gpu_ping, outputs=_ping_out)

app = gr.mount_gradio_app(studio_srv.app, _zero_bridge, path="/gradio")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
