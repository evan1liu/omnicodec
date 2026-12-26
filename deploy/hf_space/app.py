"""Hugging Face Spaces ZeroGPU ($0 Free GPU) Host for .omni Studio.

Serves the exact pixel-for-pixel .omni Studio interface (`index.html`) at `/`,
while routing GPU inference through mounted Gradio `/gradio` endpoints with
visitor `x-ip-token` forwarding so:
  1. Authenticated Hugging Face visitors receive their real ZeroGPU quota
     (not the shared anonymous fallback limit).
  2. Each upload runs BOTH compress + preview decode inside ONE single
     short-duration `@spaces.GPU` call and immediately detaches the GPU,
     leaving `/api/inspect` 100% on free CPU (zero extra GPU seconds!).
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

# Disable Gradio SSR before importing gradio/spaces so FastAPI owns `/` cleanly
os.environ.setdefault("GRADIO_SSR_MODE", "false")
os.environ.setdefault("OMNI_DISABLE_PREWARM", "1")
os.environ.setdefault("OMNI_DISABLE_COMPILE", "1")
# Keep Stage-2 /api/inspect LPIPS on free CPU so inspect consumes ZERO ZeroGPU quota!
os.environ.setdefault("OMNI_CPU_METRICS", "1")

try:
    import spaces  # MUST be imported before torch / transformers / omnicodec
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(duration: Any = 30):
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
        (models_dir / "omni_image_v5_pulse/model.pt").exists()
        and (models_dir / "omni_image_v5_pulse/entropy_control_int.pt").exists()
        and (models_dir / "omni_audio_v7_prior.pt").exists()
        and (models_dir / "omni_audio_v7_flow.pt").exists()
        and (models_dir / "omni_video_dcvc_uf.pt").exists()
    ):
        return
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=HF_WEIGHTS_REPO,
            local_dir=str(models_dir),
            allow_patterns=[
                "omni_image_v5_pulse/*",
                "omni_audio_v7_prior.pt",
                "omni_audio_v7_flow.pt",
                "omni_audio_v7_vbr_router.pt",
                "omni_video_dcvc_uf.pt",
                "omni_video_v5_refiner.pt",
            ],
        )
    except Exception:
        pass


_ensure_weights()

import omnicodec.server.app as studio_srv  # noqa: E402
from omnicodec.container import OmniContainer, OmniRoute  # noqa: E402
from omnicodec.engine import CompressResult  # noqa: E402
from omnicodec.router import AUDIO_EXTS, VIDEO_EXTS  # noqa: E402


def _compress_duration(spec_json: str) -> int:
    try:
        spec = json.loads(spec_json)
        ext = Path(spec["in_path"]).suffix.lower()
        if ext in VIDEO_EXTS:
            return 60
        if ext in AUDIO_EXTS:
            return 20
    except Exception:
        pass
    return 15


@spaces.GPU(duration=_compress_duration)
def _zero_compress_and_decode_json(spec_json: str) -> str:
    import traceback

    try:
        spec = json.loads(spec_json)
        in_path = Path(spec["in_path"])
        omni_path = Path(spec["omni_path"])
        job_dir = Path(spec["job_dir"])

        comp = studio_srv.compress_file(
            input_path=in_path,
            output_path=omni_path,
            quality=int(spec.get("quality", 32)),
            target_kb=spec.get("target_kb"),
            route_override=spec.get("route_override"),
            photo_engine=spec.get("engine", "auto"),
            prompt=spec.get("prompt", ""),
        )

        # Pre-decode images & audio inside this SAME single GPU allocation (0 extra GPU calls on /api/inspect!).
        # For video, skip pre-decode here so large clips never blow past ZeroGPU's 60s reservation limit.
        dec_s: float | None = None
        if comp.media_type == "image":
            dec = studio_srv.decompress_file(omni_path, job_dir / "decoded.png")
            dec_s = float(dec.decode_seconds)
        elif comp.media_type == "audio":
            t0 = time.perf_counter()
            cont = OmniContainer.load(omni_path)
            full_dur_s = float(cont.header.duration_ms or 0) / 1000.0
            est_wav, sr = studio_srv.decode_audio_container(cont, max_seconds=3600.0 if full_dur_s > 3600.0 else None)
            studio_srv.save_audio_file(job_dir / "decoded.wav", est_wav, sr)
            dec_s = round(time.perf_counter() - t0, 3)

        return json.dumps({
            "media_type": comp.media_type,
            "route": comp.route.name,
            "router_reason": comp.router_reason,
            "original_bytes": int(comp.original_bytes),
            "omni_bytes": int(comp.omni_bytes),
            "compression_ratio": float(comp.compression_ratio),
            "encode_seconds": float(comp.encode_seconds),
            "decode_seconds": dec_s,
            "layer_breakdown": comp.layer_breakdown,
            "extra": comp.extra,
        })
    except Exception as exc:
        traceback.print_exc()
        return json.dumps({"__error__": f"{type(exc).__name__}: {exc}"})


def _decompress_duration(spec_json: str) -> int:
    try:
        spec = json.loads(spec_json)
        ext = Path(spec["out_path"]).suffix.lower()
        if ext in VIDEO_EXTS:
            return 60
        if ext in AUDIO_EXTS:
            return 20
    except Exception:
        pass
    return 30


@spaces.GPU(duration=_decompress_duration)
def _zero_decompress_json(spec_json: str) -> str:
    import traceback

    try:
        spec = json.loads(spec_json)
        dec = studio_srv.decompress_file(
            Path(spec["omni_path"]),
            Path(spec["out_path"]),
            scale=float(spec.get("scale", 1.0)),
        )
        return json.dumps({"decode_seconds": float(dec.decode_seconds)})
    except Exception as exc:
        traceback.print_exc()
        return json.dumps({"__error__": f"{type(exc).__name__}: {exc}"})


def _call_local_gradio_zero(api_name: str, spec: dict[str, Any], req_headers: dict[str, str]) -> dict[str, Any]:
    """Forward the visitor's real HF x-ip-token header into Gradio's ZeroGPU route."""
    fwd_headers = {"Content-Type": "application/json"}
    for hk in ("x-ip-token", "x-forwarded-for", "authorization", "cookie"):
        for k, v in req_headers.items():
            if k.lower() == hk and v:
                fwd_headers[hk] = v
                break

    base = "http://127.0.0.1:7860/gradio/gradio_api/call"
    req = urllib.request.Request(
        f"{base}/{api_name}",
        data=json.dumps({"data": [json.dumps(spec)]}).encode("utf-8"),
        headers=fwd_headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        ev = json.loads(r.read().decode("utf-8"))
    event_id = ev["event_id"]

    req2 = urllib.request.Request(f"{base}/{api_name}/{event_id}", headers=fwd_headers)
    cur_event = ""
    err_msg = ""
    with urllib.request.urlopen(req2, timeout=180) as r2:
        for raw in r2:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("event:"):
                cur_event = line[6:].strip()
            elif line.startswith("data:"):
                data_str = line[5:].strip()
                if cur_event == "complete":
                    arr = json.loads(data_str)
                    out_obj = json.loads(arr[0])
                    if isinstance(out_obj, dict) and out_obj.get("__error__"):
                        raise RuntimeError(str(out_obj["__error__"]))
                    return out_obj
                if cur_event == "error":
                    print(f"[hf_zero] SSE error for {api_name}: raw={data_str!r} fwd_keys={sorted(fwd_headers.keys())}", flush=True)
                    try:
                        parsed = json.loads(data_str)
                        if isinstance(parsed, dict):
                            err_msg = str(parsed.get("message") or parsed.get("error") or "")
                        elif parsed is not None:
                            err_msg = str(parsed)
                        else:
                            err_msg = ""
                    except Exception:
                        err_msg = data_str or ""
                    if not err_msg or err_msg.lower() in {"none", "null"}:
                        err_msg = (
                            "Hugging Face ZeroGPU rejected or timed out this GPU reservation "
                            "(free accounts share a 5-min/day ZeroGPU pool; for large 4K videos, use your local Studio on 127.0.0.1:8000)."
                        )
                    raise RuntimeError(err_msg)
    raise RuntimeError(err_msg or "ZeroGPU worker closed without returning a result")


def _hf_compress_request(
    req_headers: dict[str, str],
    job_dir: Path,
    in_path: Path,
    omni_path: Path,
    quality: int,
    target_kb: float | None,
    route_override: str | None,
    engine: str,
    prompt: str,
) -> tuple[CompressResult, float]:
    res = _call_local_gradio_zero(
        "compress_job",
        {
            "job_dir": str(job_dir),
            "in_path": str(in_path),
            "omni_path": str(omni_path),
            "quality": int(quality),
            "target_kb": target_kb,
            "route_override": route_override,
            "engine": engine,
            "prompt": prompt,
        },
        req_headers,
    )
    comp = CompressResult(
        input_path=in_path,
        output_path=omni_path,
        media_type=res["media_type"],
        route=OmniRoute[res["route"]],
        router_reason=res["router_reason"],
        original_bytes=res["original_bytes"],
        omni_bytes=res["omni_bytes"],
        compression_ratio=res["compression_ratio"],
        encode_seconds=res["encode_seconds"],
        layer_breakdown=res.get("layer_breakdown") or {},
        extra=res.get("extra") or {},
    )
    dec_val = res.get("decode_seconds")
    return comp, (float(dec_val) if dec_val is not None else None)


def _hf_decompress_request(
    req_headers: dict[str, str],
    omni_path: Path,
    out_path: Path,
    scale: float,
) -> float:
    res = _call_local_gradio_zero(
        "decompress_job",
        {"omni_path": str(omni_path), "out_path": str(out_path), "scale": float(scale)},
        req_headers,
    )
    return float(res.get("decode_seconds", 0.0))


studio_srv._run_gpu_compress_request = _hf_compress_request
studio_srv._run_gpu_decompress_request = _hf_decompress_request

# Mounted Gradio ZeroGPU bridge at /gradio (receives forwarded x-ip-token headers cleanly)
with gr.Blocks(title=".omni Studio ZeroGPU Engine") as _zero_bridge:
    _c_in = gr.Textbox()
    _c_out = gr.Textbox()
    _c_btn = gr.Button("compress")
    _c_btn.click(_zero_compress_and_decode_json, inputs=_c_in, outputs=_c_out, api_name="compress_job")

    _d_in = gr.Textbox()
    _d_out = gr.Textbox()
    _d_btn = gr.Button("decompress")
    _d_btn.click(_zero_decompress_json, inputs=_d_in, outputs=_d_out, api_name="decompress_job")

app = gr.mount_gradio_app(studio_srv.app, _zero_bridge, path="/gradio")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
