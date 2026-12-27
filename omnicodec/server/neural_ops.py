"""Pure-neural op runner for HF ZeroGPU & isolated CPU fallback (ZERO ffmpeg inside GPU).

Invoked directly inside `@spaces.GPU` or via `python -m omnicodec.server.neural_ops <spec> <out>`
in an unpatched CPU subprocess (`SPACES_ZERO_GPU=0 OMNI_FORCE_CPU=1`) on small-job GPU rejection.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch


def _flush_cuda() -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass


def _dev_name() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def run_neural_op(spec: dict[str, Any]) -> dict[str, Any]:
    """Execute one neural op and flush CUDA immediately before returning."""
    op, t0 = str(spec["op"]), time.perf_counter()
    try:
        if op == "image_encode":
            from omnicodec.engine import compress_file, decompress_file

            comp = compress_file(
                input_path=Path(spec["in_path"]), output_path=Path(spec["omni_path"]),
                quality=int(spec.get("quality", 32)), target_kb=spec.get("target_kb"),
                route_override=spec.get("route_override"), photo_engine=spec.get("engine", "auto"),
                prompt=spec.get("prompt", ""),
            )
            dec = decompress_file(Path(spec["omni_path"]), Path(spec["decoded_path"]))
            return {
                "media_type": comp.media_type, "route": comp.route.name, "router_reason": comp.router_reason,
                "original_bytes": int(spec.get("original_bytes", comp.original_bytes)),
                "omni_bytes": int(comp.omni_bytes), "encode_seconds": float(comp.encode_seconds),
                "decode_seconds": float(dec.decode_seconds), "layer_breakdown": comp.layer_breakdown,
                "extra": comp.extra, "gpu_ms": round((time.perf_counter() - t0) * 1000.0, 1), "neural_device": _dev_name(),
            }

        if op == "audio_encode":
            from omnicodec.codecs.audio import decode_audio_container, encode_audio_array, load_audio_file, save_audio_file

            wav, sr = load_audio_file(Path(spec["wav_48k_path"]), target_sr=48000, preserve_stereo=True)
            cont, dec_route = encode_audio_array(
                wav, sr, quality=int(spec.get("quality", 32)), route_override=spec.get("route_override"),
                original_size_bytes=int(spec["original_bytes"]), original_format=str(spec.get("original_format", "")),
            )
            omni_bytes = cont.save(Path(spec["omni_path"]))
            td = time.perf_counter()
            full_dur_s = float(cont.header.duration_ms or 0) / 1000.0
            est_wav, out_sr = decode_audio_container(cont, max_seconds=3600.0 if full_dur_s > 3600.0 else None)
            save_audio_file(Path(spec["decoded_path"]), est_wav, out_sr)
            return {
                "media_type": "audio", "route": cont.header.route.name, "router_reason": dec_route.reason,
                "original_bytes": int(spec["original_bytes"]), "omni_bytes": int(omni_bytes),
                "encode_seconds": round(time.perf_counter() - t0, 3), "decode_seconds": round(time.perf_counter() - td, 3),
                "layer_breakdown": dict(cont.stored_chunk_sizes), "extra": dict(cont.header.extra),
                "gpu_ms": round((time.perf_counter() - t0) * 1000.0, 1), "neural_device": _dev_name(),
            }

        if op in {"image_decode", "audio_decode"}:
            from omnicodec.engine import decompress_file

            dec = decompress_file(Path(spec["omni_path"]), Path(spec["out_path"]), scale=float(spec.get("scale", 1.0)))
            return {"decode_seconds": float(dec.decode_seconds), "gpu_ms": round((time.perf_counter() - t0) * 1000.0, 1), "neural_device": _dev_name()}

        if op == "video_encode":
            from omnicodec.codecs.video_staging import encode_video_neural_from_staging

            pr = tuple(spec.get("progress_range") or (4.0, 92.0))
            return encode_video_neural_from_staging(
                spec["stage_meta"], int(spec.get("quality", 32)), Path(spec["staging_dir"]),
                preview_dir=spec.get("preview_dir"), progress_path=spec.get("progress_path"),
                progress_range=(float(pr[0]), float(pr[1])), frame_offset=int(spec.get("frame_offset") or 0),
                total_frames_all=spec.get("total_frames_all"), segment_label=str(spec.get("segment_label") or ""),
            )

        if op == "video_decode":
            if spec.get("staged", True):
                from omnicodec.codecs.video_staging import decode_video_neural_to_staging

                pr = tuple(spec.get("progress_range") or (5.0, 88.0))
                return decode_video_neural_to_staging(
                    Path(spec["omni_path"]), Path(spec["staging_dir"]),
                    gop_start=int(spec.get("gop_start") or 0), gop_end=spec.get("gop_end"),
                    decode_audio=bool(spec.get("decode_audio", True)), progress_path=spec.get("progress_path"),
                    progress_range=(float(pr[0]), float(pr[1])), frame_offset=int(spec.get("frame_offset") or 0),
                    total_frames_all=spec.get("total_frames_all"), segment_label=str(spec.get("segment_label") or ""),
                )
            from omnicodec.codecs.video import decode_video_container
            from omnicodec.container import OmniContainer

            decode_video_container(OmniContainer.load(Path(spec["omni_path"])), Path(spec["out_path"]))
            return {"streamed_direct": True, "gpu_ms": round((time.perf_counter() - t0) * 1000.0, 1), "neural_device": _dev_name()}

        raise ValueError(f"Unknown neural op: {op}")
    finally:
        _flush_cuda()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        sys.stderr.write("Usage: python -m omnicodec.server.neural_ops <spec.json> <out.json>\n")
        return 2
    Path(args[1]).write_text(json.dumps(run_neural_op(json.loads(Path(args[0]).read_text(encoding="utf-8")))), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
