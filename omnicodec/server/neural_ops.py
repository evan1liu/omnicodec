"""Pure-neural op runner for HF ZeroGPU & isolated CPU fallback (ZERO ffmpeg/container I/O).

Invoked directly inside `@spaces.GPU` or as `python -m omnicodec.server.neural_ops <spec> <out>`
in an isolated CPU subprocess (`SPACES_ZERO_GPU=0 OMNI_FORCE_CPU=1`) when ZeroGPU rejects a small job.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _flush_cuda() -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass


def run_neural_op(spec: dict[str, Any]) -> dict[str, Any]:
    """Execute one pure-neural op and flush CUDA immediately before returning."""
    op, t0 = str(spec["op"]), time.perf_counter()
    try:
        if op == "image_encode":
            from omnicodec.codecs.image_photo import _V5_IMG_CACHE, _load_v5_image_codec, _quality_to_pulse_qp

            v5, v5_sha8 = _load_v5_image_codec()
            if v5 is None:
                raise RuntimeError("Missing models/omni_image_v5_pulse bundle required for OmniImage-V5.5 encoding (zero silent fallback).")
            rgb = np.load(spec["in_rgb_npy"])
            pqp = _quality_to_pulse_qp(max(1, min(100, int(spec.get("quality", 32)))), int(rgb.shape[1]), int(rgb.shape[0]))
            bs, v5_meta = v5.compress_rgb_u8(rgb, qp=pqp, use_roi=False)
            Path(spec["out_bs_path"]).write_bytes(bs)
            dec_s: float | None = None
            if spec.get("out_dec_rgb_npy"):
                td = time.perf_counter()
                np.save(spec["out_dec_rgb_npy"], v5.decompress_rgb_u8(bs))
                dec_s = round(time.perf_counter() - td, 3)
            return {
                "model_sha8": v5_sha8, "pulse_qp": pqp, "is_e2e": bool(_V5_IMG_CACHE.get("is_e2e")),
                "e2e_tag": str(_V5_IMG_CACHE.get("e2e_tag", "v5.5")), "v5_meta": v5_meta,
                "decode_seconds": dec_s, "gpu_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "neural_device": str(next(v5.parameters()).device),
            }

        if op == "image_decode":
            from omnicodec.codecs.image_photo import _load_v5_image_codec
            from omnicodec.neural.image_v5_pulse_roi import MAGIC_IMG5

            bs = Path(spec["in_bs_path"]).read_bytes()
            if bs[:4] != MAGIC_IMG5:
                raise ValueError("Unsupported legacy image stream; re-compress with OmniImage-V5.5 (OI5P).")
            v5, _ = _load_v5_image_codec()
            if v5 is None:
                raise RuntimeError("Missing models/omni_image_v5_pulse bundle required to decode OI5P image.")
            np.save(spec["out_dec_rgb_npy"], v5.decompress_rgb_u8(bs))
            return {"gpu_ms": round((time.perf_counter() - t0) * 1000.0, 1), "neural_device": str(next(v5.parameters()).device)}

        if op == "audio_encode":
            from omnicodec.codecs.audio import AUDIO_V4_SAMPLE_RATE, _get_audio_v7_codec
            from omnicodec.neural.audio_v7_codec import find_audio_v7_checkpoints

            v7 = _get_audio_v7_codec()
            if v7 is None:
                raise RuntimeError("Missing models/omni_audio_v7_prior.pt required for OmniAudio-V7 encoding.")
            blob, meta = v7.encode(np.load(spec["in_stereo_npy"]).astype(np.float32, copy=False), sr=AUDIO_V4_SAMPLE_RATE, quality=int(spec.get("quality", 32)))
            Path(spec["out_blob_path"]).write_bytes(blob)
            prior_p, _ = find_audio_v7_checkpoints()
            dec_s = None
            if spec.get("out_dec_stereo_npy"):
                td = time.perf_counter()
                w2, sr_o = v7.decode(blob)
                if spec.get("max_preview_seconds") and float(spec["max_preview_seconds"]) > 0:
                    w2 = w2[:, : int(round(float(spec["max_preview_seconds"]) * sr_o))]
                np.save(spec["out_dec_stereo_npy"], w2.astype(np.float32, copy=False))
                dec_s = round(time.perf_counter() - td, 3)
            return {
                "model_sha8": hashlib.sha256(prior_p.read_bytes()).hexdigest()[:8] if prior_p else "v7",
                "audio_meta": meta, "decode_seconds": dec_s,
                "gpu_ms": round((time.perf_counter() - t0) * 1000.0, 1), "neural_device": str(v7.device),
            }

        if op == "audio_decode":
            from omnicodec.codecs.audio import _get_audio_v7_codec
            from omnicodec.neural.audio_v7_codec import MAGIC_V7

            blob = Path(spec["in_blob_path"]).read_bytes()
            if blob[:4] != MAGIC_V7:
                raise ValueError("Unsupported legacy audio stream; re-compress with OmniAudio-V7.")
            v7 = _get_audio_v7_codec()
            if v7 is None:
                raise RuntimeError("Missing models/omni_audio_v7_prior.pt required to decode OAV7 audio stream.")
            w2, sr_o = v7.decode(blob)
            if spec.get("max_seconds") and float(spec["max_seconds"]) > 0:
                w2 = w2[:, : int(round(float(spec["max_seconds"]) * sr_o))]
            np.save(spec["out_dec_stereo_npy"], w2.astype(np.float32, copy=False))
            return {"sample_rate": int(sr_o), "gpu_ms": round((time.perf_counter() - t0) * 1000.0, 1), "neural_device": str(v7.device)}

        if op == "video_encode":
            from omnicodec.codecs.video_staging import encode_video_neural_from_staging

            return encode_video_neural_from_staging(spec["stage_meta"], int(spec.get("quality", 32)), Path(spec["staging_dir"]))

        if op == "video_decode":
            if spec.get("staged", True):
                from omnicodec.codecs.video_staging import decode_video_neural_to_staging

                return decode_video_neural_to_staging(Path(spec["omni_path"]), Path(spec["staging_dir"]))
            from omnicodec.codecs.video import decode_video_container
            from omnicodec.container import OmniContainer

            decode_video_container(OmniContainer.load(Path(spec["omni_path"])), Path(spec["out_path"]))
            return {"streamed_direct": True, "gpu_ms": round((time.perf_counter() - t0) * 1000.0, 1), "neural_device": "cuda" if torch.cuda.is_available() else "cpu"}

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
