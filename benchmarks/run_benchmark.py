"""Automated benchmark harness comparing OmniCodec (.omni) against JPEG, AVIF, MP3/WAV, and MP4.

Usage:
  uv run python benchmarks/run_benchmark.py --input-dir ./samples --out-dir ./benchmark_results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from rich.console import Console
from rich.table import Table

from omnicodec.codecs.audio import load_audio_file
from omnicodec.engine import compress_file, decompress_file, make_matched_size_baseline
from omnicodec.metrics import compute_audio_metrics, evaluate_image_pair
from omnicodec.router import AUDIO_EXTS, IMAGE_EXTS, VIDEO_EXTS, detect_media_type

console = Console()


def _fmt_kb(b: int) -> str:
    return f"{b / 1024:.1f} KB" if b < 1024 * 1024 else f"{b / (1024 * 1024):.2f} MB"


def run_benchmark(
    input_dir: Path,
    out_dir: Path,
    quality: int = 50,
    photo_engine: str = "auto",
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    supported = IMAGE_EXTS | AUDIO_EXTS | VIDEO_EXTS
    files = [p for p in sorted(input_dir.rglob("*")) if p.is_file() and p.suffix.lower() in supported]
    if not files:
        raise RuntimeError(f"No media files found in {input_dir}")

    results: list[dict[str, Any]] = []
    table = Table(title=f"OmniCodec Benchmark (q={quality}, engine={photo_engine})", header_style="bold cyan")
    table.add_column("File")
    table.add_column("Route", style="yellow")
    table.add_column("Original")
    table.add_column(".omni", style="bold green")
    table.add_column("Reduction", style="bold green")
    table.add_column("Key Fidelity Metric")

    for path in files:
        media_type = detect_media_type(path)
        omni_out = out_dir / f"{path.stem}.omni"
        comp = compress_file(path, omni_out, quality=quality, photo_engine=photo_engine)

        row: dict[str, Any] = {
            "file": path.name,
            "media_type": media_type,
            "route": comp.route.name,
            "router_reason": comp.router_reason,
            "original_bytes": comp.original_bytes,
            "omni_bytes": comp.omni_bytes,
            "compression_ratio": comp.compression_ratio,
            "encode_seconds": comp.encode_seconds,
            "layer_breakdown": comp.layer_breakdown,
        }

        fidelity_str = ""
        if media_type == "image":
            dec_path = out_dir / f"{path.stem}_omni.png"
            dec = decompress_file(omni_out, dec_path)
            orig_img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            dec_img = Image.open(dec_path).convert("RGB")
            jpeg_img, jpeg_bytes, _ = make_matched_size_baseline(orig_img, comp.omni_bytes, fmt="JPEG")
            avif_img, avif_bytes, _ = make_matched_size_baseline(orig_img, comp.omni_bytes, fmt="AVIF")

            m_omni = evaluate_image_pair(orig_img, dec_img, comp.omni_bytes, comp.original_bytes)
            m_jpeg = evaluate_image_pair(orig_img, jpeg_img, len(jpeg_bytes), comp.original_bytes)
            m_avif = evaluate_image_pair(orig_img, avif_img, len(avif_bytes), comp.original_bytes)

            row["decode_seconds"] = dec.decode_seconds
            row["metrics"] = {"omni": m_omni, "matched_jpeg": m_jpeg, "matched_avif": m_avif}
            fidelity_str = (
                f"LPIPS {m_omni['lpips']:.3f} (vs JPEG {m_jpeg['lpips']:.3f}) | "
                f"SSIM {m_omni['ssim']:.3f}"
            )
            # Save matched JPEG too for easy side-by-side inspection
            (out_dir / f"{path.stem}_matched_jpeg.jpg").write_bytes(jpeg_bytes)

        elif media_type == "audio":
            dec_path = out_dir / f"{path.stem}_omni.wav"
            dec = decompress_file(omni_out, dec_path)
            sr = int(dec.extra.get("sample_rate", 24000))
            ref, _ = load_audio_file(path, target_sr=sr)
            est, _ = load_audio_file(dec_path, target_sr=sr)
            am = compute_audio_metrics(ref, est, sr, comp.omni_bytes, comp.original_bytes)
            row["decode_seconds"] = dec.decode_seconds
            row["metrics"] = {"omni": am}
            fidelity_str = f"{am['bitrate_kbps']:.2f} kbps | {am['ratio_vs_wav']:.0f}x vs WAV | SI-SDR {am['si_sdr_db']:.1f} dB"

        elif media_type == "video":
            dec_path = out_dir / f"{path.stem}_omni.mp4"
            dec = decompress_file(omni_out, dec_path)
            row["decode_seconds"] = dec.decode_seconds
            fidelity_str = f"Decoded in {dec.decode_seconds:.2f}s ({comp.route.name})"

        results.append(row)
        table.add_row(
            path.name,
            comp.route.name,
            _fmt_kb(comp.original_bytes),
            _fmt_kb(comp.omni_bytes),
            f"{comp.compression_ratio:.1f}x",
            fidelity_str,
        )

    console.print(table)
    (out_dir / "benchmark_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    console.print(f"[bold green]Saved full report -> {out_dir / 'benchmark_summary.json'}[/bold green]")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--quality", type=int, default=50)
    parser.add_argument("--engine", type=str, default="auto")
    args = parser.parse_args()
    run_benchmark(args.input_dir, args.out_dir, quality=args.quality, photo_engine=args.engine)
