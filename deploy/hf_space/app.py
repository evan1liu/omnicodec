"""Hugging Face Spaces ZeroGPU ($0 Free GPU) Host for .omni Studio.

Instant ZeroGPU Release + Tight Reservations + Isolated Real-Neural CPU Fallback:
  1. Direct `@spaces.GPU` invocation under `ZeroGPUMiddleware` (eliminating the localhost
     Gradio HTTP/SSE proxy that masked real ZeroGPU errors into `raw='null'`).
  2. Strict CPU / GPU separation: container probing, ffmpeg audio extraction, raw frame
     decoding, H.264/HEVC encoding, AAC muxing, HDR NAL injection, MP4 HDR boxes, and `.omni`
     packing all run on free CPU; ZeroGPU is held ONLY during pure neural inference and
     flushed/released immediately (`torch.cuda.synchronize(); torch.cuda.empty_cache()`).
  3. Physics-based tight `duration` computed from actual pixels/frames/duration (e.g. ~10s
     for a short `.omni` clip instead of unconditionally reserving 60s/90s).
  4. Seamless isolated CPU fallback (`SPACES_ZERO_GPU=0 OMNI_FORCE_CPU=1`) for small jobs
     when ZeroGPU rejects a reservation, running the exact same real neural models.
"""

from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("GRADIO_SSR_MODE", "false")
os.environ.setdefault("OMNI_DISABLE_PREWARM", "1")
os.environ.setdefault("OMNI_DISABLE_COMPILE", "1")
os.environ.setdefault("OMNI_CPU_METRICS", "1")

spaces: Any
_spaces_ctx: Any = None
try:
    import spaces as _spaces_mod  # MUST be imported before torch / transformers / omnicodec
    from spaces.zero import context as _spaces_ctx_mod
    from spaces.zero.errors import (
        ZeroGPUClientError, ZeroGPUIllegalDuration, ZeroGPUPendingCreditsExceeded,
        ZeroGPUQueueTimeout, ZeroGPUQuotaExceeded,
    )
    spaces, _spaces_ctx = _spaces_mod, _spaces_ctx_mod
    _ZERO_RESERVATION_EXCS: tuple[type[BaseException], ...] = (
        ZeroGPUQuotaExceeded, ZeroGPUIllegalDuration, ZeroGPUPendingCreditsExceeded,
        ZeroGPUQueueTimeout, ZeroGPUClientError,
    )
    _HAS_SPACES = True
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(duration: Any = 30):
            return lambda fn: fn
    spaces, _ZERO_RESERVATION_EXCS, _HAS_SPACES = _DummySpaces(), (), False

import gradio as gr
import uvicorn
from PIL import Image

HF_WEIGHTS_REPO = os.environ.get("OMNI_HF_WEIGHTS_REPO", "evan1liu/omnicodec-weights")
_RESERVATION_EXC_NAMES = frozenset({
    "ZeroGPUQuotaExceeded", "ZeroGPUIllegalDuration", "ZeroGPUPendingCreditsExceeded",
    "ZeroGPUQueueTimeout", "ZeroGPUClientError",
})


def _ensure_weights() -> None:
    models_dir = Path("models")
    if not all((models_dir / p).exists() for p in (
        "omni_image_v5_pulse/model.pt", "omni_image_v5_pulse/entropy_control_int.pt",
        "omni_audio_v7_prior.pt", "omni_audio_v7_flow.pt", "omni_video_dcvc_uf.pt",
    )):
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=HF_WEIGHTS_REPO,
                local_dir=str(models_dir),
                allow_patterns=[
                    "omni_image_v5_pulse/*", "omni_audio_v7_prior.pt", "omni_audio_v7_flow.pt",
                    "omni_audio_v7_vbr_router.pt", "omni_video_dcvc_uf.pt", "omni_video_v5_refiner.pt",
                ],
            )
        except Exception:
            pass
    try:
        import dac
        dac.utils.download(model_type="44khz")
    except Exception:
        pass


_ensure_weights()


def _preload_models_cpu() -> None:
    """Preload all 3 neural codecs into parent CPU RAM BEFORE ZeroGPU fork() (cuts 5.3s cold reload -> ~0.12s PCIe DMA)."""
    if os.environ.get("OMNI_DISABLE_CPU_PRELOAD", "0") == "1":
        return
    t0 = time.perf_counter()
    try:
        from omnicodec.codecs.image_photo import _load_v5_image_codec
        from omnicodec.codecs.audio import _get_audio_v7_codec
        from omnicodec.codecs.video import _get_video_dcvc_uf_model
        from omnicodec.neural._pg_fast import get_pg_fast_lib
        import torch

        get_pg_fast_lib()
        cpu = torch.device("cpu")
        _load_v5_image_codec(target_device=cpu)
        ac = _get_audio_v7_codec(target_device=cpu)
        if ac is not None:
            ac._ensure_flow()
        _get_video_dcvc_uf_model(target_device=cpu)
        print(f"[hf_zero] cpu_preload_done ms={round((time.perf_counter() - t0) * 1000.0, 1)}", flush=True)
    except Exception as exc:
        print(f"[hf_zero] cpu_preload_warn: {exc}", flush=True)


_preload_models_cpu()

import omnicodec.server.app as studio_srv
from omnicodec.codecs.audio import AUDIO_V4_SAMPLE_RATE, load_audio_file, save_audio_file
from omnicodec.codecs.edge_guards import sniff_media_type
from omnicodec.codecs.video_staging import (
    MAX_STAGE_DECODE_BYTES, _free_bytes, inspect_video_decode_plan, mux_staged_video_to_file,
    pack_video_omni_from_staging, prepare_video_encode_staging, video_stage_pix_fmt,
)
from omnicodec.container import OmniContainer, OmniRoute
from omnicodec.engine import CompressResult, decompress_file
from omnicodec.server.neural_ops import run_neural_op


def _estimate_gpu_duration(spec_json: str) -> int:
    """Compute tight minimal GPU reservation seconds from pre-probed media metadata."""
    try:
        spec = json.loads(spec_json)
        op = str(spec.get("op", ""))
        if op in {"image_decode", "image_encode"}:
            mp = max(0.1, float(spec.get("pixels", 2_000_000)) / 1_000_000.0)
            return max(8, min(20, int(math.ceil(6.0 + 0.5 * mp)))) if op == "image_decode" else max(10, min(25, int(math.ceil(7.0 + 0.8 * mp))))
        if op in {"audio_decode", "audio_encode"}:
            dur_s = max(0.0, float(spec.get("duration_s", 10.0)))
            return max(8, min(45, int(math.ceil(6.0 + 0.08 * dur_s)))) if op == "audio_decode" else max(10, min(55, int(math.ceil(7.0 + 0.16 * dur_s))))
        if op in {"video_decode", "video_encode"}:
            nf, ng = max(1, int(spec.get("num_frames", 60))), max(1, int(spec.get("num_gops", 1)))
            mp = max(0.25, float(spec.get("pixels", 1_000_000)) / 1_000_000.0)
            dur_s, has_a = max(0.0, float(spec.get("duration_s", 0.0))), bool(spec.get("has_audio"))
            if op == "video_decode":
                return max(20, min(60, int(math.ceil(10.0 + nf * 0.015 * max(0.5, mp / 2.0) + ng * 0.25 + (0.06 * dur_s if has_a else 0.0)))))
            return max(20, min(60, int(math.ceil(10.0 + nf * 0.02 * max(0.5, mp / 2.0) + ng * 0.35 + (0.12 * dur_s if has_a else 0.0)))))
    except Exception:
        pass
    return 18


def _is_cpu_fallback_eligible(spec: dict[str, Any]) -> bool:
    """Return True only when a genuinely tiny job fits comfortably in <15s on Space CPU."""
    op = str(spec.get("op", ""))
    if op in {"image_decode", "image_encode"}:
        return int(spec.get("pixels", 0)) <= 4_000_000
    if op in {"audio_decode", "audio_encode"}:
        return float(spec.get("duration_s", 0.0)) <= 30.0
    if op in {"video_decode", "video_encode"}:
        nf, px = int(spec.get("num_frames", 0)), int(spec.get("pixels", 0))
        return 0 < nf <= 64 and px <= 640 * 360
    return False


def _is_zero_reservation_error(exc: BaseException) -> bool:
    if type(exc).__name__ == "ZeroGPUTaskAborted":
        return False
    return bool((_ZERO_RESERVATION_EXCS and isinstance(exc, _ZERO_RESERVATION_EXCS)) or type(exc).__name__ in _RESERVATION_EXC_NAMES)


def _safe_token_diag(headers: dict[str, str]) -> str:
    """Privacy-safe diagnostic summary of ZeroGPU headers (never logs raw tokens or IPs)."""
    tok = {k.lower(): v for k, v in headers.items() if v}.get("x-ip-token")
    if not tok:
        return "x_ip_token=absent"
    parts = ["x_ip_token=present"]
    try:
        segs = tok.split(".")
        if len(segs) >= 2:
            pl = json.loads(base64.urlsafe_b64decode(segs[1] + "==").decode("utf-8", "replace"))
            if isinstance(pl, dict):
                if pl.get("error"): parts.append(f"tok_err={pl['error']}")
                if isinstance(pl.get("exp"), (int, float)): parts.append(f"exp_in={round(float(pl['exp']) - time.time(), 1)}s")
                parts.append(f"authed={bool(pl.get('sub') or pl.get('user') or pl.get('pro'))}")
    except Exception:
        pass
    return " ".join(parts)


@spaces.GPU(duration=_estimate_gpu_duration)
def _zero_neural_run(spec_json: str) -> str:
    import traceback

    try:
        return json.dumps(run_neural_op(json.loads(spec_json)))
    except Exception as exc:
        traceback.print_exc()
        return json.dumps({"__error__": f"{type(exc).__name__}: {exc}"})


def _run_cpu_fallback_subprocess(spec: dict[str, Any]) -> dict[str, Any]:
    """Run the exact same real neural op inside an isolated unpatched CPU subprocess."""
    with tempfile.TemporaryDirectory(prefix="omni_cpu_fb_") as td:
        sp, op = Path(td) / "spec.json", Path(td) / "out.json"
        sp.write_text(json.dumps(spec), encoding="utf-8")
        n_thr = str(min(6, max(2, (os.cpu_count() or 4) // 2)))
        env = {**os.environ, "SPACES_ZERO_GPU": "0", "CUDA_VISIBLE_DEVICES": "", "OMNI_FORCE_CPU": "1", "OMP_NUM_THREADS": n_thr, "MKL_NUM_THREADS": n_thr, "OPENBLAS_NUM_THREADS": "2"}
        proc = subprocess.run([sys.executable, "-m", "omnicodec.server.neural_ops", str(sp), str(op)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=150)
        if proc.returncode != 0 or not op.exists():
            raise RuntimeError(f"CPU neural fallback failed (exit {proc.returncode}): {(proc.stderr or proc.stdout or '').strip()[-600:]}")
        return json.loads(op.read_text(encoding="utf-8"))


def _dispatch_neural(spec: dict[str, Any], req_headers: dict[str, str], *, pre_cpu_ms: float = 0.0) -> tuple[dict[str, Any], str]:
    """Run neural op via tight-duration ZeroGPU (direct context, instant release), with small-job CPU fallback."""
    spec_json, op = json.dumps(spec), str(spec["op"])
    req_dur = _estimate_gpu_duration(spec_json)
    norm_hdrs = {k.lower(): v for k, v in (req_headers or {}).items() if v}
    ctx_cm: Any = contextlib.nullcontext()
    diag_hdrs = norm_hdrs
    if _HAS_SPACES and _spaces_ctx is not None:
        cur_ctx = _spaces_ctx.get()
        if cur_ctx.headers: diag_hdrs = cur_ctx.headers
        elif norm_hdrs: ctx_cm = _spaces_ctx.set_context_var(_spaces_ctx.ZeroGPUContext(headers=norm_hdrs, server_ports=cur_ctx.get_server_ports(), connection_state=cur_ctx.connection_state))
    print(f"[hf_zero] request op={op} req_dur={req_dur}s pre_cpu_ms={pre_cpu_ms} {_safe_token_diag(diag_hdrs)}", flush=True)

    t_gpu0 = time.perf_counter()
    try:
        with ctx_cm:
            out = json.loads(_zero_neural_run(spec_json))
        wall_gpu_ms = round((time.perf_counter() - t_gpu0) * 1000.0, 1)
        if isinstance(out, dict) and out.get("__error__"):
            raise RuntimeError(str(out["__error__"]))
        print(f"[hf_zero] gpu_released op={op} req_dur={req_dur}s gpu_ms={out.get('gpu_ms')} wall_gpu_ms={wall_gpu_ms} device={out.get('neural_device', 'cuda')}", flush=True)
        return out, "zerogpu"
    except Exception as exc:
        if not _is_zero_reservation_error(exc):
            raise
        real_msg = str(exc).strip() or type(exc).__name__
        if _is_cpu_fallback_eligible(spec):
            print(f"[hf_zero] gpu_rejected op={op} req_dur={req_dur}s exc={type(exc).__name__} msg={real_msg!r} -> cpu_fallback", flush=True)
            t_fb = time.perf_counter()
            out = _run_cpu_fallback_subprocess(spec)
            print(f"[hf_zero] cpu_fallback_done op={op} cpu_neural_ms={out.get('gpu_ms')} wall_cpu_ms={round((time.perf_counter() - t_fb) * 1000.0, 1)}", flush=True)
            return out, "cpu-fallback"
        print(f"[hf_zero] gpu_rejected op={op} req_dur={req_dur}s exc={type(exc).__name__} msg={real_msg!r} (too large for CPU fallback)", flush=True)
        raise RuntimeError(
            f"{real_msg}. For large 4K or long media without cloud ZeroGPU limits, "
            "use the 100% local offline player at https://omnicodec.org/player or Desktop OmniPlayer."
        ) from exc


def _hf_compress_request(
    req_headers: dict[str, str], job_dir: Path, in_path: Path, omni_path: Path,
    quality: int, target_kb: float | None, route_override: str | None, engine: str, prompt: str,
) -> tuple[CompressResult, float | None]:
    t_all, media_type = time.perf_counter(), sniff_media_type(in_path)
    if media_type == "omni":
        raise ValueError("Input file is already a .omni archive; use decompress instead.")
    orig_bytes, orig_fmt = int(in_path.stat().st_size), in_path.suffix.lstrip(".").lower()

    with tempfile.TemporaryDirectory(prefix="omni_hf_enc_") as td:
        st_dir = Path(td)
        if media_type == "image":
            t_pre, pixels = time.perf_counter(), 2_000_000
            try:
                with Image.open(in_path) as im: pixels = max(1, im.width * im.height)
            except Exception:
                pass
            res, compute = _dispatch_neural(
                {"op": "image_encode", "in_path": str(in_path), "omni_path": str(omni_path), "decoded_path": str(job_dir / "decoded.png"), "quality": int(quality), "target_kb": target_kb, "route_override": route_override, "engine": engine, "prompt": prompt, "pixels": pixels, "original_bytes": orig_bytes},
                req_headers, pre_cpu_ms=round((time.perf_counter() - t_pre) * 1000.0, 1),
            )
            extra = dict(res.get("extra") or {}); extra["compute_device"] = compute
            return CompressResult(in_path, omni_path, "image", OmniRoute[res["route"]], res["router_reason"], orig_bytes, int(res["omni_bytes"]), round(orig_bytes / max(1, int(res["omni_bytes"])), 2), round(time.perf_counter() - t_all, 3), res.get("layer_breakdown") or {}, extra), (float(res["decode_seconds"]) if res.get("decode_seconds") is not None else None)

        if media_type == "audio":
            t_pre = time.perf_counter()
            wav, sr = load_audio_file(in_path, target_sr=AUDIO_V4_SAMPLE_RATE, preserve_stereo=True)
            dur_s = round(len(wav) / float(sr or AUDIO_V4_SAMPLE_RATE), 3)
            wav_48k = st_dir / "in_48k.wav"; save_audio_file(wav_48k, wav, sr)
            res, compute = _dispatch_neural(
                {"op": "audio_encode", "wav_48k_path": str(wav_48k), "omni_path": str(omni_path), "decoded_path": str(job_dir / "decoded.wav"), "quality": int(quality), "route_override": route_override, "duration_s": dur_s, "original_bytes": orig_bytes, "original_format": orig_fmt},
                req_headers, pre_cpu_ms=round((time.perf_counter() - t_pre) * 1000.0, 1),
            )
            extra = dict(res.get("extra") or {}); extra["compute_device"] = compute
            return CompressResult(in_path, omni_path, "audio", OmniRoute[res["route"]], res["router_reason"], orig_bytes, int(res["omni_bytes"]), round(orig_bytes / max(1, int(res["omni_bytes"])), 2), round(time.perf_counter() - t_all, 3), res.get("layer_breakdown") or {}, extra), (float(res["decode_seconds"]) if res.get("decode_seconds") is not None else None)

        if media_type == "video":
            stage_meta = prepare_video_encode_staging(in_path, st_dir)
            _, prev_bpf = video_stage_pix_fmt(int(stage_meta["ew"]), int(stage_meta["eh"]), stage_meta.get("color_meta") or {})
            can_stage_prev = int(stage_meta["num_frames"]) * prev_bpf <= min(MAX_STAGE_DECODE_BYTES, max(256 * 1024 * 1024, _free_bytes(job_dir, MAX_STAGE_DECODE_BYTES * 4) // 3))
            prev_dir = (job_dir / "_preview_stage") if can_stage_prev else None
            enc_meta, compute = _dispatch_neural(
                {"op": "video_encode", "stage_meta": stage_meta, "quality": int(quality), "staging_dir": str(st_dir), "preview_dir": str(prev_dir) if prev_dir is not None else None, "num_frames": stage_meta["num_frames"], "num_gops": stage_meta["num_gops"], "pixels": stage_meta["pixels"], "duration_s": stage_meta["duration_s"], "has_audio": stage_meta["has_audio"]},
                req_headers, pre_cpu_ms=float(stage_meta.get("pre_cpu_ms", 0.0)),
            )
            t_post = time.perf_counter()
            cont, dec, omni_bytes = pack_video_omni_from_staging(stage_meta, enc_meta, omni_path, int(quality))
            cont.header.extra["compute_device"] = compute
            if prev_dir is not None and enc_meta.get("preview_stage"):
                (prev_dir / "preview_stage.json").write_text(json.dumps(enc_meta["preview_stage"]), encoding="utf-8")
            print(f"[hf_zero] post_cpu_done op=video_encode post_cpu_ms={round((time.perf_counter() - t_post) * 1000.0, 1)} total_ms={round((time.perf_counter() - t_all) * 1000.0, 1)} compute={compute}", flush=True)
            return CompressResult(in_path, omni_path, "video", cont.header.route, dec.reason, orig_bytes, omni_bytes, round(orig_bytes / max(1, omni_bytes), 2), round(time.perf_counter() - t_all, 3), dict(cont.stored_chunk_sizes), dict(cont.header.extra)), None

    raise ValueError(f"Unsupported media type: {media_type}")


def _hf_decompress_request(req_headers: dict[str, str], omni_path: Path, out_path: Path, scale: float) -> dict[str, Any]:
    t_all = time.perf_counter()
    cont = OmniContainer.load(omni_path)
    route, media_type = cont.header.route, cont.header.route.media_type
    if route == OmniRoute.IMAGE_DOCUMENT_UI and cont.header.extra.get("lossless_discrete"):
        dec = decompress_file(omni_path, out_path, scale=scale)
        return {"decode_seconds": float(dec.decode_seconds), "compute_device": "cpu"}

    if media_type == "image":
        pixels = max(1, int(cont.header.width or 1024) * int(cont.header.height or 1024))
        _, compute = _dispatch_neural({"op": "image_decode", "omni_path": str(omni_path), "out_path": str(out_path), "scale": float(scale), "pixels": pixels}, req_headers)
        return {"decode_seconds": round(time.perf_counter() - t_all, 3), "compute_device": compute}

    if media_type == "audio":
        dur_s = round(float(cont.header.duration_ms or 0) / 1000.0, 3)
        _, compute = _dispatch_neural({"op": "audio_decode", "omni_path": str(omni_path), "out_path": str(out_path), "scale": float(scale), "duration_s": dur_s}, req_headers)
        return {"decode_seconds": round(time.perf_counter() - t_all, 3), "compute_device": compute}

    if media_type == "video":
        with tempfile.TemporaryDirectory(prefix="omni_hf_dec_") as td:
            st_dir, t_pre = Path(td), time.perf_counter()
            plan = inspect_video_decode_plan(cont, staging_root=st_dir)
            plan["omni_bytes"] = int(omni_path.stat().st_size)
            stage_res, compute = _dispatch_neural(
                {"op": "video_decode", "omni_path": str(omni_path), "staging_dir": str(st_dir), "out_path": str(out_path), "staged": bool(plan["can_stage"]), "num_frames": plan["num_frames"], "num_gops": plan["num_gops"], "pixels": plan["pixels"], "duration_s": plan["duration_s"], "has_audio": plan["has_audio"], "omni_bytes": plan["omni_bytes"]},
                req_headers, pre_cpu_ms=round((time.perf_counter() - t_pre) * 1000.0, 1),
            )
            ffmpeg_cpu_ms = 0.0 if stage_res.get("streamed_direct") else mux_staged_video_to_file(stage_res, out_path)
            print(f"[hf_zero] post_cpu_done op=video_decode frames={plan['num_frames']} size={plan['ew']}x{plan['eh']} staged={plan['can_stage']} ffmpeg_cpu_ms={ffmpeg_cpu_ms} total_ms={round((time.perf_counter() - t_all) * 1000.0, 1)} compute={compute}", flush=True)
            return {"decode_seconds": round(time.perf_counter() - t_all, 3), "compute_device": compute}

    raise ValueError(f"Unsupported route in container: {route}")


studio_srv._run_gpu_compress_request = _hf_compress_request
studio_srv._run_gpu_decompress_request = _hf_decompress_request

with gr.Blocks(title=".omni Studio ZeroGPU Engine") as _zero_bridge:
    gr.Markdown(".omni Studio ZeroGPU Engine")

app = gr.mount_gradio_app(studio_srv.app, _zero_bridge, path="/gradio")

if _HAS_SPACES:
    try:
        from spaces.zero import config as _zcfg, gradio as _zgr, lifecycle as _zlife

        _zgr.setup_middleware(app)
        print(f"[hf_zero] startup gpu_config={_zcfg.get_config()} zerogpu_enabled={_zlife.zerogpu_mode_enabled()}", flush=True)
    except Exception as _exc:
        print(f"[hf_zero] startup info warning: {_exc}", flush=True)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
