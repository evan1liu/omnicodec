"""Hugging Face Spaces ZeroGPU ($0 Free GPU) App for OmniCodec (.omni).

Zero-config, zero-tab, zero-slider instant auto-compress / auto-decompress studio:
drop any Image, Audio, or Video to compress immediately at 99% human-indistinguishable
perceptual quality, or drop a `.omni` file to decode it back immediately.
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

from omnicodec.engine import compress_file, decompress_file, inspect_file, load_image_rgb_clean, make_matched_size_baseline
from omnicodec.metrics import evaluate_image_pair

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
def process_any_file_gpu(
    file_path: str | None,
) -> tuple[Any, Any, Any, Any, str, str | None]:
    if not file_path:
        return None, None, None, None, "Drop any image, audio, video, or `.omni` file.", None

    in_p = Path(file_path)
    out_dir = Path(tempfile.mkdtemp(prefix="omni_hf_"))

    # Auto-decompress when a .omni file is dropped!
    if in_p.suffix.lower() == ".omni":
        info = inspect_file(in_p)
        mtype = info.get("media_type", "image")
        ext = {"image": ".png", "audio": ".wav", "video": ".mp4"}.get(mtype, ".bin")
        out_p = out_dir / f"{in_p.stem}{ext}"
        dec = decompress_file(in_p, out_p)
        md = (
            f"### Decoded `.omni` (`{info.get('route', '')}`) in `{dec.decode_seconds:.2f}s`\n"
            f"- **Input `.omni`:** `{in_p.stat().st_size/1024:.1f} KB` → **Restored:** `{out_p.stat().st_size/1024:.1f} KB`"
        )
        if mtype == "image":
            im = Image.open(out_p)
            return (im, im), None, None, None, md, str(out_p)
        if mtype == "audio":
            return None, None, str(out_p), None, md, str(out_p)
        return None, None, None, str(out_p), md, str(out_p)

    # Practical lower-limit guard: skip tiny <64x64 thumbnails
    try:
        with Image.open(in_p) as _pim:
            if not getattr(_pim, "is_animated", False) and min(_pim.size) < 64:
                return None, None, None, None, f"Image is too small (`{_pim.width}×{_pim.height}` px). Minimum size for `.omni` compression is `64×64` px.", None
    except Exception:
        pass

    # Otherwise auto-compress immediately at our calibrated 99%-indistinguishable default!
    omni_p = out_dir / f"{in_p.stem}.omni"
    res = compress_file(input_path=in_p, output_path=omni_p, quality=50, photo_engine="auto")

    if res.media_type == "image":
        dec_p = out_dir / "decoded.png"
        dec = decompress_file(omni_p, dec_p)
        orig = load_image_rgb_clean(in_p)
        recon = Image.open(dec_p).convert("RGB")
        jpeg_img, jpeg_b, jpeg_q = make_matched_size_baseline(orig, res.omni_bytes, fmt="JPEG")
        m_o = evaluate_image_pair(orig, recon, res.omni_bytes, res.original_bytes)
        m_j = evaluate_image_pair(orig, jpeg_img, len(jpeg_b), res.original_bytes)

        md = (
            f"### `{res.route.name}` · **{res.compression_ratio:.1f}× smaller** "
            f"(`{res.original_bytes/1024:.1f} KB` → **`{res.omni_bytes/1024:.1f} KB`**)\n"
            f"- **Encode / Decode:** `{res.encode_seconds:.2f}s` / `{dec.decode_seconds:.2f}s`\n"
            f"- **OmniCodec (`.omni`):** `LPIPS {m_o['lpips']}` · `SSIM {m_o['ssim']}` · `PSNR {m_o['psnr_db']} dB` · `{m_o['bpp']} bpp`\n"
            f"- **Matched JPEG (`q={jpeg_q}`, `{len(jpeg_b)/1024:.1f} KB`):** `LPIPS {m_j['lpips']}` · `SSIM {m_j['ssim']}` · `PSNR {m_j['psnr_db']} dB`\n"
            f"- **Router:** {res.router_reason}"
        )
        return (orig, recon), (jpeg_img, recon), None, None, md, str(omni_p)

    if res.media_type == "audio":
        dec_p = out_dir / "decoded.wav"
        dec = decompress_file(omni_p, dec_p)
        md = (
            f"### `{res.route.name}` · **{res.compression_ratio:.1f}× smaller** "
            f"(`{res.original_bytes/1024:.1f} KB` → **`{res.omni_bytes/1024:.1f} KB`**)\n"
            f"- **Encode / Decode:** `{res.encode_seconds:.2f}s` / `{dec.decode_seconds:.2f}s`\n"
            f"- **Router:** {res.router_reason}"
        )
        return None, None, str(dec_p), None, md, str(omni_p)

    dec_p = out_dir / "decoded.mp4"
    dec = decompress_file(omni_p, dec_p)
    md = (
        f"### `{res.route.name}` · **{res.compression_ratio:.1f}× smaller** "
        f"(`{res.original_bytes/1024:.1f} KB` → **`{res.omni_bytes/1024:.1f} KB`**)\n"
        f"- **Encode / Decode:** `{res.encode_seconds:.2f}s` / `{dec.decode_seconds:.2f}s`\n"
        f"- **Router:** {res.router_reason}"
    )
    return None, None, None, str(dec_p), md, str(omni_p)


with gr.Blocks(title="OmniCodec (.omni) Studio", theme=gr.themes.Monochrome()) as demo:
    gr.Markdown(
        "# ⚡ `.omni` Studio — Auto-Routing Neural Media Codec\n"
        "Drop **any** image, audio, or video to auto-compress immediately at 99% human-indistinguishable quality — or drop a `.omni` file to restore it instantly. Zero settings."
    )
    inp = gr.File(label="Drop any media file or .omni archive")
    summary = gr.Markdown()
    dl = gr.File(label="Download Output")
    cmp_orig = gr.ImageSlider(label="Original (Left) vs .omni (Right)")
    cmp_jpeg = gr.ImageSlider(label="Matched-KB JPEG (Left) vs .omni (Right)")
    aud_out = gr.Audio(label=".omni Decoded Audio")
    vid_out = gr.Video(label=".omni Decoded Video")

    inp.change(
        process_any_file_gpu,
        inputs=[inp],
        outputs=[cmp_orig, cmp_jpeg, aud_out, vid_out, summary, dl],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
