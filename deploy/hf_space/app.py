"""Hugging Face Spaces ZeroGPU ($0 Free Blackwell/H200) App for OmniCodec (.omni).

Runs natively on Hugging Face Spaces ZeroGPU via `@spaces.GPU` AND exposes clean
API endpoints so visitors on X can test images, audio, and video live for $0!
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image, ImageOps

try:
    import spaces  # Hugging Face ZeroGPU decorator (no-op locally)
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(duration: int = 60):
            def _dec(fn):
                return fn
            return _dec
    spaces = _DummySpaces()  # type: ignore[assignment]

from omnicodec.engine import compress_file, decompress_file, make_matched_size_baseline
from omnicodec.metrics import evaluate_image_pair

# Auto-download trained OmniCodec weights from Hugging Face Hub on Space startup if configured
HF_WEIGHTS_REPO = os.environ.get("OMNI_HF_WEIGHTS_REPO", "evan1liu/omnicodec-weights")


def _ensure_weights() -> None:
    models_dir = Path("models")
    if (models_dir / "omnicodec_n2" / "n2_core.pt").exists():
        return
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=HF_WEIGHTS_REPO, local_dir=str(models_dir))
    except Exception:
        pass


_ensure_weights()


@spaces.GPU(duration=60)
def compress_media_gpu(
    file_path: str | None,
    quality: int,
    route: str,
    engine: str,
) -> tuple[Any, Any, str, str | None]:
    if not file_path:
        return None, None, "Upload an image, audio clip, or video to compress.", None

    in_p = Path(file_path)
    out_dir = Path(tempfile.mkdtemp(prefix="omni_hf_"))
    omni_p = out_dir / f"{in_p.stem}.omni"

    res = compress_file(
        input_path=in_p,
        output_path=omni_p,
        quality=int(quality),
        route_override=None if route == "auto" else route,
        photo_engine=engine,
    )

    if res.media_type == "image":
        dec_p = out_dir / "decoded.png"
        dec = decompress_file(omni_p, dec_p)
        orig = ImageOps.exif_transpose(Image.open(in_p)).convert("RGB")
        recon = Image.open(dec_p).convert("RGB")
        jpeg_img, jpeg_b, jpeg_q = make_matched_size_baseline(orig, res.omni_bytes, fmt="JPEG")
        m_o = evaluate_image_pair(orig, recon, res.omni_bytes, res.original_bytes)
        m_j = evaluate_image_pair(orig, jpeg_img, len(jpeg_b), res.original_bytes)

        md = (
            f"### `{res.route.name}` · **{res.compression_ratio:.1f}× smaller** "
            f"(`{res.original_bytes/1024:.1f} KB` → **`{res.omni_bytes/1024:.1f} KB`**)\n"
            f"- **Encode / Decode:** `{res.encode_seconds:.2f}s` / `{dec.decode_seconds:.2f}s`\n"
            f"- **OmniCodec (`.omni`):** `LPIPS {m_o['lpips']}` · `SSIM {m_o['ssim']}` · `PSNR {m_o['psnr']} dB` · `{m_o['bpp']} bpp`\n"
            f"- **Matched JPEG (`q={jpeg_q}`, `{len(jpeg_b)/1024:.1f} KB`):** `LPIPS {m_j['lpips']}` · `SSIM {m_j['ssim']}` · `PSNR {m_j['psnr']} dB`\n"
            f"- **Router:** {res.router_reason}"
        )
        return (orig, recon), (jpeg_img, recon), md, str(omni_p)

    elif res.media_type == "audio":
        dec_p = out_dir / "decoded.wav"
        dec = decompress_file(omni_p, dec_p)
        md = (
            f"### `{res.route.name}` · **{res.compression_ratio:.1f}× smaller** "
            f"(`{res.original_bytes/1024:.1f} KB` → **`{res.omni_bytes/1024:.1f} KB`**)\n"
            f"- **Encode / Decode:** `{res.encode_seconds:.2f}s` / `{dec.decode_seconds:.2f}s`\n"
            f"- **Router:** {res.router_reason}"
        )
        return None, None, md, str(omni_p)

    else:
        dec_p = out_dir / "decoded.mp4"
        dec = decompress_file(omni_p, dec_p)
        md = (
            f"### `{res.route.name}` · **{res.compression_ratio:.1f}× smaller** "
            f"(`{res.original_bytes/1024:.1f} KB` → **`{res.omni_bytes/1024:.1f} KB`**)\n"
            f"- **Encode / Decode:** `{res.encode_seconds:.2f}s` / `{dec.decode_seconds:.2f}s`\n"
            f"- **Router:** {res.router_reason}"
        )
        return None, None, md, str(omni_p)


with gr.Blocks(title="OmniCodec (.omni) Studio", theme=gr.themes.Monochrome()) as demo:
    gr.Markdown("# ⚡ OmniCodec (`.omni`) — Auto-Routing Neural Media Codec\nDrop any **Image, Audio, or Video** to compress and compare side-by-side against matched-KB JPEG.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.File(label="Upload Image / Audio / Video")
            q_sl = gr.Slider(5, 95, value=50, step=1, label="Quality")
            r_dd = gr.Dropdown(
                ["auto", "photo", "ui", "vector", "illustration", "speech", "music", "ambient", "talking_head", "screen", "static_cam", "general"],
                value="auto",
                label="Route",
            )
            e_dd = gr.Dropdown(["auto", "neural-n2", "neural-n2-fast", "swin2sr"], value="auto", label="Photo Engine")
            btn = gr.Button("Compress to .omni", variant="primary")
            dl = gr.File(label="Download .omni")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            cmp_orig = gr.ImageSlider(label="Original (Left) vs .omni (Right)")
            cmp_jpeg = gr.ImageSlider(label="Matched-KB JPEG (Left) vs .omni (Right)")

    btn.click(compress_media_gpu, inputs=[inp, q_sl, r_dd, e_dd], outputs=[cmp_orig, cmp_jpeg, summary, dl])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
