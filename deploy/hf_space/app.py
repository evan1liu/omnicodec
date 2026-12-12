"""Hugging Face Spaces ZeroGPU ($0 Free GPU) App for OmniCodec (.omni).

Unified end-to-end neural compression for images, audio, and video at 99%
human-indistinguishable quality, or instant decoding when a .omni file is dropped.
"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image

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

from omnicodec.engine import compress_file, decompress_file, inspect_file, load_image_rgb_clean
from omnicodec.metrics import evaluate_image_pair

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


def _standard_jpeg(img: Image.Image, quality: int = 85) -> tuple[Image.Image, bytes]:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    raw = buf.getvalue()
    return Image.open(io.BytesIO(raw)).convert("RGB"), raw


@spaces.GPU(duration=60)
def process_any_file_gpu(file_path: str | None, quality_preset: str = "Maximum Compression") -> tuple[Any, Any, Any, Any, str, str | None]:
    if not file_path:
        return None, None, None, None, "Drop any image, audio, video, or `.omni` file.", None

    ql = str(quality_preset).lower()
    q_val = 16 if ("max" in ql or "small" in ql or "16" in ql) else (55 if ("high" in ql or "55" in ql) else 32)
    in_p = Path(file_path)
    out_dir = Path(tempfile.mkdtemp(prefix="omni_hf_"))

    if in_p.suffix.lower() == ".omni":
        info = inspect_file(in_p)
        mtype = info.get("media_type", "image")
        ext = {"image": ".png", "audio": ".wav", "video": ".mp4"}.get(mtype, ".bin")
        out_p = out_dir / f"{in_p.stem}{ext}"
        dec = decompress_file(in_p, out_p)
        md = (
            f"### Restored `.omni` ({mtype}) in `{dec.decode_seconds:.2f}s`\n"
            f"- **Input `.omni`:** `{in_p.stat().st_size/1024:.1f} KB` → **Restored:** `{out_p.stat().st_size/1024:.1f} KB`"
        )
        if mtype == "image":
            im = Image.open(out_p)
            return (im, im), None, None, None, md, str(out_p)
        if mtype == "audio":
            return None, None, str(out_p), None, md, str(out_p)
        return None, None, None, str(out_p), md, str(out_p)

    try:
        with Image.open(in_p) as _pim:
            if not getattr(_pim, "is_animated", False) and min(_pim.size) < 64:
                return None, None, None, None, f"Image is too small (`{_pim.width}×{_pim.height}` px). Minimum size is `64×64` px.", None
    except Exception:
        pass

    omni_p = out_dir / f"{in_p.stem}.omni"
    res = compress_file(input_path=in_p, output_path=omni_p, quality=q_val)

    if res.media_type == "image":
        dec_p = out_dir / "decoded.png"
        dec = decompress_file(omni_p, dec_p)
        orig = load_image_rgb_clean(in_p)
        recon = Image.open(dec_p).convert("RGB")
        jpeg_img, jpeg_b = _standard_jpeg(orig, quality=85)
        m_o = evaluate_image_pair(orig, recon, res.omni_bytes, res.original_bytes)
        m_j = evaluate_image_pair(orig, jpeg_img, len(jpeg_b), res.original_bytes)

        md = (
            f"### **{res.compression_ratio:.1f}× smaller** "
            f"(`{res.original_bytes/1024:.1f} KB` → **`{res.omni_bytes/1024:.1f} KB`**)\n"
            f"- **Compress / Restore:** `{res.encode_seconds:.2f}s` / `{dec.decode_seconds:.2f}s`\n"
            f"- **OmniCodec (`.omni`):** Visual difference `{m_o['lpips']}` · Structure match `{m_o['ssim']}` · Pixel accuracy `{m_o['psnr_db']} dB`\n"
            f"- **Standard JPEG (Quality 85, `{len(jpeg_b)/1024:.1f} KB`):** Visual difference `{m_j['lpips']}` · Structure match `{m_j['ssim']}` · Pixel accuracy `{m_j['psnr_db']} dB`"
        )
        return (orig, recon), (jpeg_img, recon), None, None, md, str(omni_p)

    if res.media_type == "audio":
        dec_p = out_dir / "decoded.wav"
        dec = decompress_file(omni_p, dec_p)
        md = (
            f"### **{res.compression_ratio:.1f}× smaller** "
            f"(`{res.original_bytes/1024:.1f} KB` → **`{res.omni_bytes/1024:.1f} KB`**)\n"
            f"- **Compress / Restore:** `{res.encode_seconds:.2f}s` / `{dec.decode_seconds:.2f}s`"
        )
        return None, None, str(dec_p), None, md, str(omni_p)

    dec_p = out_dir / "decoded.mp4"
    dec = decompress_file(omni_p, dec_p)
    md = (
        f"### **{res.compression_ratio:.1f}× smaller** "
        f"(`{res.original_bytes/1024:.1f} KB` → **`{res.omni_bytes/1024:.1f} KB`**)\n"
        f"- **Compress / Restore:** `{res.encode_seconds:.2f}s` / `{dec.decode_seconds:.2f}s`"
    )
    return None, None, None, str(dec_p), md, str(omni_p)


with gr.Blocks(title=".omni — Unified Neural Media Codec", theme=gr.themes.Monochrome()) as demo:
    gr.Markdown(
        "# `.omni` Studio — Unified Neural Media Codec\n"
        "Drop any image, audio, or video to compress at 99% human-indistinguishable quality — or drop a `.omni` file to restore it instantly."
    )
    inp = gr.File(label="Drop any media file or .omni archive")
    q_sel = gr.Radio(
        choices=["Maximum Compression", "Balanced", "Highest Quality"],
        value="Maximum Compression",
        label="Mode",
    )
    summary = gr.Markdown()
    dl = gr.File(label="Download Output")
    cmp_orig = gr.ImageSlider(label="Original (Left) vs .omni (Right)")
    cmp_jpeg = gr.ImageSlider(label="Standard JPEG Quality 85 (Left) vs .omni (Right)")
    aud_out = gr.Audio(label=".omni Restored Audio")
    vid_out = gr.Video(label=".omni Restored Video")

    inp.change(
        process_any_file_gpu,
        inputs=[inp, q_sel],
        outputs=[cmp_orig, cmp_jpeg, aud_out, vid_out, summary, dl],
    )
    q_sel.change(
        process_any_file_gpu,
        inputs=[inp, q_sel],
        outputs=[cmp_orig, cmp_jpeg, aud_out, vid_out, summary, dl],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
