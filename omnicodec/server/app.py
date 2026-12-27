"""FastAPI server powering the OmniCodec Interactive Web Studio & Cloud API.

Endpoints:
  GET  /                  -> Interactive Web Studio UI
  GET  /api/health        -> Device & server status
  POST /api/compress      -> Compress Image / Audio / Video -> returns decoded preview,
                             matched-KB JPEG/AVIF baselines, X-Ray ROI overlay data,
                             perceptual metrics, and download token for the .omni file.
  GET  /api/download/{id} -> Download the compressed .omni file (or exported .svg)
  POST /api/decompress    -> Upload any .omni file and decode back to PNG / WAV / MP4
"""

from __future__ import annotations

import hmac
import json
import os
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from omnicodec import __version__
from omnicodec.codecs.audio import decode_audio_container, load_audio_file, save_audio_file
from omnicodec.container import ChunkType, OmniContainer
from omnicodec.engine import (
    compress_file,
    decompress_file,
    inspect_file,
    load_image_rgb_clean,
    make_standard_default_baseline,
)
from omnicodec.metrics import compute_audio_metrics, evaluate_image_pair, get_device
from omnicodec.presets import DEFAULT_PRESETS, load_quality_presets, resolve_preset_quality, save_quality_presets
from omnicodec.codecs.edge_guards import sniff_media_type

STATIC_DIR = Path(__file__).parent / "static"
SESSION_DIR = Path(tempfile.gettempdir()) / "omnicodec_studio"
SESSION_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="OmniCodec Studio API", version=__version__)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# Optional GPU dispatch hooks (wrapped on Hugging Face ZeroGPU Spaces with x-ip-token attribution)
_run_gpu_compress = compress_file
_run_gpu_decompress = decompress_file
_run_gpu_compress_request: Any = None
_run_gpu_decompress_request: Any = None
_run_gpu_inspect_image: Any = None
_run_gpu_inspect_audio: Any = None


@app.on_event("startup")
def _prewarm_gpu_models() -> None:
    """Warm up 2026 Frontier OmniImage-V5.5, OmniAudio-V7, and OmniVideo-V5.4 HT-L models on GPU so first drop is <1s!"""
    if os.environ.get("SPACE_ID") or os.environ.get("OMNI_DISABLE_PREWARM") == "1":
        return
    import threading

    def _load() -> None:
        try:
            from omnicodec.codecs.image_photo import _load_v5_image_codec

            _load_v5_image_codec()
        except Exception:
            pass
        try:
            from omnicodec.codecs.audio import _get_audio_v7_codec

            _get_audio_v7_codec()
        except Exception:
            pass
        try:
            from omnicodec.codecs.video import _get_video_dcvc_uf_model
            from omnicodec.neural.video_fast_gpu import warmup_compiled_fp16

            vm, _ = _get_video_dcvc_uf_model()
            if vm is not None:
                warmup_compiled_fp16(vm)
        except Exception:
            pass

    threading.Thread(target=_load, daemon=True).start()

    # Keep Studio automatically synced with newest 2026 OmniImage-V5.5, OmniAudio-V7 & OmniVideo-V5.4 checkpoints on HF Hub!
    if os.environ.get("OMNI_DISABLE_HF_SYNC") != "1":
        def _hf_sync_loop() -> None:
            try:
                import torch
                if not torch.cuda.is_available():
                    return
            except Exception:
                return
            import shutil as _shutil
            from huggingface_hub import HfApi, hf_hub_download

            repo_id = os.environ.get("OMNI_HF_WEIGHTS_REPO", "evan1liu/omnicodec-weights")
            mdir = Path(__file__).resolve().parents[2] / "models"
            mdir.mkdir(parents=True, exist_ok=True)
            watch_files = [
                "omni_audio_v7_prior.pt",
                "omni_audio_v7_flow.pt",
                "omni_video_dcvc_uf.metrics.json",
                "omni_video_dcvc_uf.pt",
                "omni_video_v5_refiner.pt",
            ]
            last_blobs: dict[str, str] = {}
            api = HfApi()
            time.sleep(20)
            while True:
                try:
                    infos = api.get_paths_info(repo_id=repo_id, paths=watch_files, repo_type="model")
                    info_by_path = {getattr(x, "path", ""): x for x in infos}
                    # Sync paired metrics + checkpoint cleanly (archive previous audio v2 before swap!)
                    for fname in watch_files:
                        info = info_by_path.get(fname)
                        if info is None:
                            continue
                        blob_id = str(getattr(info, "blob_id", "") or "")
                        rsize = int(getattr(info, "size", 0) or 0)
                        dst = mdir / fname
                        if blob_id and last_blobs.get(fname) == blob_id and dst.exists():
                            continue
                        if not blob_id and dst.exists() and rsize > 0 and dst.stat().st_size == rsize:
                            continue
                        # Skip initial redundant re-download if local file already matches size & is recent
                        if fname not in last_blobs and dst.exists() and rsize > 0 and dst.stat().st_size == rsize:
                            last_blobs[fname] = blob_id
                            continue
                        # Sync paired metrics + checkpoint cleanly
                        dl = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="model")
                        tmp = mdir / f".sync_tmp_{fname}"
                        _shutil.copy2(dl, tmp)
                        tmp.replace(dst)
                        last_blobs[fname] = blob_id
                except Exception:
                    pass
                time.sleep(300)

        threading.Thread(target=_hf_sync_loop, daemon=True).start()


import atexit
import contextlib
import signal
import subprocess as _subproc
import threading as _threading

_TRAIN_PAUSE_LOCK = _threading.Lock()
_GPU_INFER_LOCK = _threading.Lock()
_TRAIN_PAUSE_COUNT = 0
_PAUSED_TRAIN_PIDS: set[int] = set()
_TRAIN_PATTERNS = ("train_pulse_e2e_human", "train_audio_v7", "train_video_v53_gen", "train_video_v5_refiner", "train_video_dcvc_uf")


def _find_training_pids() -> list[int]:
    if not hasattr(signal, "SIGSTOP") or os.environ.get("SPACE_ID"):
        return []
    me = os.getpid()
    pids: list[int] = []
    try:
        out = _subproc.check_output(["ps", "-eo", "pid=,args="], text=True, timeout=2)
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2 or not parts[0].isdigit():
                continue
            pid = int(parts[0])
            cmd = parts[1]
            if pid == me:
                continue
            if any(pat in cmd for pat in _TRAIN_PATTERNS):
                pids.append(pid)
    except Exception:
        pass
    return pids


def _resume_all_paused_training() -> None:
    global _PAUSED_TRAIN_PIDS
    if not hasattr(signal, "SIGCONT"):
        return
    for pid in list(_PAUSED_TRAIN_PIDS):
        try:
            os.kill(pid, signal.SIGCONT)
        except Exception:
            pass
    _PAUSED_TRAIN_PIDS.clear()


atexit.register(_resume_all_paused_training)


@contextlib.contextmanager
def _pause_background_training():
    """Instant 1ms SIGSTOP/SIGCONT: gives Studio 100% exclusive GPU+CPU during encode/decode, then resumes training seamlessly!"""
    global _TRAIN_PAUSE_COUNT
    if not hasattr(signal, "SIGSTOP") or os.environ.get("SPACE_ID"):
        yield
        return
    with _TRAIN_PAUSE_LOCK:
        if _TRAIN_PAUSE_COUNT == 0:
            pids = _find_training_pids()
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGSTOP)
                    _PAUSED_TRAIN_PIDS.add(pid)
                except Exception:
                    pass
        _TRAIN_PAUSE_COUNT += 1
    try:
        yield
    finally:
        with _TRAIN_PAUSE_LOCK:
            _TRAIN_PAUSE_COUNT = max(0, _TRAIN_PAUSE_COUNT - 1)
            if _TRAIN_PAUSE_COUNT == 0:
                _resume_all_paused_training()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"), headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"})

@app.get("/static/{name}")
def static_asset(name: str) -> Response:
    p = STATIC_DIR / Path(name).name
    if not p.is_file() or p.suffix not in {".js", ".css"}: raise HTTPException(status_code=404, detail="Not found")
    return Response(p.read_text(encoding="utf-8"), media_type="application/javascript" if p.suffix == ".js" else "text/css", headers={"Cache-Control": "no-store"})


EVAL_SUITES_DIR = Path(os.environ.get("OMNI_EVAL_SUITES_DIR", str(Path(__file__).resolve().parents[2] / "eval_blind_suites")))
EVAL_PUBLIC_BASE_URL = os.environ.get("OMNI_EVAL_PUBLIC_BASE_URL", "https://huggingface.co/datasets/evan1liu/omnicodec-eval-public/resolve/main").rstrip("/")
_EVAL_MANIFEST_CACHE: tuple[float, dict[str, Any]] | None = None


@app.get("/eval", response_class=HTMLResponse)
def public_blind_eval_page() -> HTMLResponse:
    p = STATIC_DIR / "blind_eval.html"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Blind evaluation page missing")
    return HTMLResponse(p.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/mushra", response_class=HTMLResponse)
def public_mushra_page() -> HTMLResponse:
    p = STATIC_DIR / "mushra.html"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="MUSHRA page missing")
    return HTMLResponse(p.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/api/eval/suites")
def public_blind_eval_suites() -> JSONResponse:
    global _EVAL_MANIFEST_CACHE
    mp = EVAL_SUITES_DIR / "manifest.json"
    if mp.is_file():
        try:
            return JSONResponse(json.loads(mp.read_text(encoding="utf-8")))
        except Exception:
            pass
    now = time.time()
    if _EVAL_MANIFEST_CACHE is not None and (now - _EVAL_MANIFEST_CACHE[0]) < 300.0:
        return JSONResponse(_EVAL_MANIFEST_CACHE[1])
    if EVAL_PUBLIC_BASE_URL:
        try:
            req = urllib.request.Request(f"{EVAL_PUBLIC_BASE_URL}/manifest.json", headers={"User-Agent": "OmniCodecStudio/1.0"})
            with urllib.request.urlopen(req, timeout=8) as r:
                data = json.loads(r.read().decode("utf-8"))
            _EVAL_MANIFEST_CACHE = (now, data)
            return JSONResponse(data)
        except Exception:
            pass
    return JSONResponse({"suites": []})


@app.api_route("/api/eval/media/{rel_path:path}", methods=["GET", "HEAD"])
def public_blind_eval_media(rel_path: str) -> Response:
    clean = Path(rel_path.lstrip("/"))
    if ".." in clean.parts:
        return JSONResponse({"error": "Invalid path"}, status_code=400)
    target = (EVAL_SUITES_DIR / clean).resolve()
    root = EVAL_SUITES_DIR.resolve()
    if target.is_relative_to(root) and target.is_file():
        return FileResponse(target)
    if EVAL_PUBLIC_BASE_URL:
        return RedirectResponse(f"{EVAL_PUBLIC_BASE_URL}/{clean.as_posix()}", status_code=307)
    return JSONResponse({"error": "Not found"}, status_code=404)


@app.post("/api/eval/submit")
async def public_blind_eval_submit(request: Request) -> JSONResponse:
    raw_body = await request.body()
    if len(raw_body) > 64 * 1024:
        return JSONResponse({"ok": False, "error": "Payload too large"}, status_code=413)
    try:
        payload = json.loads(raw_body.decode("utf-8"))
        if not isinstance(payload, dict):
            return JSONResponse({"ok": False, "error": "Invalid payload"}, status_code=400)
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON payload"}, status_code=400)
    try:
        EVAL_SUITES_DIR.mkdir(parents=True, exist_ok=True)
        rp = EVAL_SUITES_DIR / "results.json"
        hist = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else []
        clean_payload = dict(payload)
        if isinstance(clean_payload.get("trials"), list):
            clean_payload["trials"] = clean_payload["trials"][:100]
        hist.append({"ts": time.time(), **clean_payload})
        rp.write_text(json.dumps(hist, indent=2), encoding="utf-8")
        return JSONResponse({"ok": True, "saved": len(hist)})
    except Exception:
        return JSONResponse({"ok": True, "saved": 0})


@app.get("/api/eval/results")
def public_blind_eval_results() -> JSONResponse:
    rp = EVAL_SUITES_DIR / "results.json"
    hist = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else []
    m_all: dict[str, list[float]] = {}
    m_val: dict[str, list[float]] = {}
    abx: dict[str, dict[str, Any]] = {}
    m_tot = m_ok = 0
    for r in hist:
        if not isinstance(r, dict):
            continue
        if r.get("mode") == "mushra":
            m_tot += 1
            ok = r.get("mushra_screened_pass") is not False
            m_ok += int(ok)
            for tr in r.get("trials") or []:
                for sys_id, sc in (tr.get("scores") or {}).items():
                    m_all.setdefault(sys_id, []).append(float(sc))
                    if ok:
                        m_val.setdefault(sys_id, []).append(float(sc))
            continue
        mod = r.get("modality") or "unknown"
        mode = r.get("mode") or "abx"
        k = f"{mod}_{mode}"
        bucket = abx.setdefault(k, {
            "sessions": 0, "trials": 0, "correct": 0,
            "omni_wins": 0, "orig_wins": 0, "fooled": 0, "omni_shown": 0,
            "session_scores": [],
        })
        bucket["sessions"] += 1
        s_dec = s_num = 0
        for tr in r.get("trials") or []:
            if not isinstance(tr, dict):
                continue
            bucket["trials"] += 1
            t_mode = tr.get("mode") or mode
            ch = tr.get("choice")
            if t_mode == "turing" and ch:
                s_dec += 1
                if ch == tr.get("truth"):
                    bucket["correct"] += 1
                    s_num += 1
                if tr.get("truth") == "omni":
                    bucket["omni_shown"] += 1
                    if ch == "orig":
                        bucket["fooled"] += 1
            elif t_mode == "pref" and ch and tr.get("omniKey"):
                s_dec += 1
                if ch == tr.get("omniKey"):
                    bucket["omni_wins"] += 1
                else:
                    bucket["orig_wins"] += 1
                    s_num += 1
        if s_dec > 0:
            bucket["session_scores"].append(round(s_num / s_dec, 4))

    def _agg(d: dict[str, list[float]]) -> dict[str, dict[str, float | int]]:
        out = {}
        for k, arr in d.items():
            n = len(arr)
            mean = sum(arr) / n
            sd = (sum((x - mean) ** 2 for x in arr) / (n - 1)) ** 0.5 if n > 1 else 0.0
            out[k] = {"n": n, "mean": round(mean, 2), "sd": round(sd, 2), "ci95": round(1.96 * sd / (n ** 0.5), 2)}
        return out
    return JSONResponse({
        "ok": True,
        "total_submissions": len(hist),
        "mushra": {"listeners": m_tot, "screened": m_ok, "systems_screened": _agg(m_val), "systems_all": _agg(m_all)},
        "abx": abx,
    })

@app.get("/api/health")
async def health() -> dict[str, Any]:
    if os.environ.get("SPACE_ID"):
        return {"status": "ok", "version": __version__, "device": "zerogpu", "gpu_name": "Hugging Face ZeroGPU", "gpu_state": "online", "gpu_control_available": False, "supports_async": True}
    dev = get_device()
    gpu_name = ""
    if str(dev).startswith("cuda"):
        try:
            import torch

            gpu_name = torch.cuda.get_device_name(0).replace("-SXM4-80GB", "").replace(" 80GB HBM3", "").replace(" PCIe", "").strip()
        except Exception:
            gpu_name = "NVIDIA Graphics Card"
    return {
        "status": "ok",
        "version": __version__,
        "device": str(dev),
        "gpu_name": gpu_name,
        "gpu_state": "online",
        "supports_async": True,
    }


@app.get("/api/models_status")
def api_models_status() -> dict[str, Any]:
    """Return active loaded models, current vs eventual sizes/targets (dev-only rail), and live training telemetry."""
    from omnicodec.server.models_status import build_models_status

    return build_models_status()


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})
_MAX_CHECKPOINT_UPLOAD_BYTES, _MAX_TRAINING_STATUS_BYTES = 2 * 1024 * 1024 * 1024, 1024 * 1024


def _is_public_deployment() -> bool:
    return bool(os.environ.get("SPACE_ID") or os.environ.get("OMNI_PUBLIC_UI", "").strip() == "1")


def _is_loopback_request(request: Request) -> bool:
    """Return True only if client IP (and any proxy hop) is strictly loopback."""
    for hdr in ("cf-connecting-ip", "x-forwarded-for"):
        val = (request.headers.get(hdr) or "").split(",")[0].strip().lower()
        if val and val not in {"127.0.0.1", "::1", "localhost"}:
            return False
    return ((request.client.host if request.client else "") or "").lower() in _LOOPBACK_HOSTS


def _require_internal_access(request: Request) -> None:
    """Strictly gate `/api/internal/*` routes (403 on public deployments, missing token, or non-loopback)."""
    expected = os.environ.get("OMNI_INTERNAL_TOKEN", "").strip()
    if _is_public_deployment() or not expected or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Internal endpoints are disabled or restricted to loopback.")
    auth = (request.headers.get("authorization") or "").strip()
    supplied = auth[7:].strip() if auth.lower().startswith("bearer ") else (request.headers.get("x-omni-internal-token") or "").strip()
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=403, detail="Invalid or missing internal authentication token.")


@app.post("/api/internal/training_status")
async def api_update_training_status(request: Request) -> dict[str, str]:
    """Update live training telemetry atomically (loopback + OMNI_INTERNAL_TOKEN required)."""
    _require_internal_access(request)
    raw = await request.body()
    if len(raw) > _MAX_TRAINING_STATUS_BYTES:
        raise HTTPException(status_code=413, detail="Training status payload too large.")
    try:
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("expected JSON object")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
    mdir = Path("models"); mdir.mkdir(parents=True, exist_ok=True)
    tmp = mdir / "training_status.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(mdir / "training_status.json")
    return {"status": "ok"}


@app.post("/api/internal/sync_checkpoint")
async def api_sync_checkpoint(request: Request, file: UploadFile = File(...), filename: str = Form(...)) -> dict[str, Any]:
    """Atomically hot-sync a trained OmniCodec checkpoint into models/ (loopback + OMNI_INTERNAL_TOKEN required)."""
    _require_internal_access(request)
    name = Path(filename).name
    if not (name.startswith("omni_") and (name.endswith(".pt") or name.endswith(".metrics.json"))):
        raise HTTPException(status_code=400, detail=f"Disallowed checkpoint filename: {name}")
    mdir = Path("models"); mdir.mkdir(parents=True, exist_ok=True)
    tmp, dst, total = mdir / f"{name}.tmp", mdir / name, 0
    try:
        with tmp.open("wb") as f:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > _MAX_CHECKPOINT_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Checkpoint upload exceeds limit.")
                f.write(chunk)
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    for mod_path, fn_name in (("omnicodec.codecs.image_photo", "clear_image_codec_cache"), ("omnicodec.codecs.audio", "clear_audio_codec_cache")):
        try:
            getattr(__import__(mod_path, fromlist=[fn_name]), fn_name)()
        except Exception:
            pass
    return {"status": "ok", "filename": name, "bytes": total}


@app.get("/api/presets")
def api_get_presets() -> JSONResponse:
    return JSONResponse({"presets": load_quality_presets(), "defaults": DEFAULT_PRESETS}, headers={"Cache-Control": "no-store"})


@app.post("/api/presets")
async def api_save_presets(request: Request) -> JSONResponse:
    if _is_public_deployment() or not _is_loopback_request(request):
        raise HTTPException(status_code=403, detail="Preset mutation is disabled on public deployments.")
    body = await request.json()
    presets = save_quality_presets(body.get("presets", body), reset=bool(body.get("reset", False)))
    return JSONResponse({"ok": True, "presets": presets}, headers={"Cache-Control": "no-store"})


@app.post("/api/compress")
async def api_compress(
    request: Request,
    file: UploadFile = File(...),
    quality: int = Form(32),
    preset_tier: str = Form(""),
    target_kb: float | None = Form(None),
    route: str = Form("auto"),
    engine: str = Form("auto"),
    prompt: str = Form(""),
    include_preview: bool = Form(True),
) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    job_id = uuid.uuid4().hex[:12]
    job_dir = SESSION_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename).suffix.lower() or ".bin"
    in_path = job_dir / f"input{ext}"
    omni_path = job_dir / f"{Path(file.filename).stem}.omni"

    # Stream upload in 1 MB chunks instead of buffering 100+ MB twice in RAM
    total_written = 0
    with in_path.open("wb") as out_f:
        while chunk := await file.read(1024 * 1024):
            out_f.write(chunk)
            total_written += len(chunk)

    if total_written == 0:
        raise HTTPException(status_code=400, detail="File is empty (0 bytes).")

    # Practical lower-limit guard: reject tiny thumbnails/icons (<64x64) that don't benefit from neural compression
    try:
        with Image.open(in_path) as _probe_im:
            if not getattr(_probe_im, "is_animated", False):
                pw, ph = _probe_im.size
                if min(pw, ph) < 64:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Image is too small ({pw}×{ph} px). Minimum size for .omni Studio compression is 64×64 px.",
                    )
    except HTTPException:
        raise
    except Exception:
        pass

    route_override = None if route.lower() in {"", "auto"} else route
    eff_quality = resolve_preset_quality(sniff_media_type(in_path), preset_tier, quality)

    try:
        if _run_gpu_compress_request is not None:
            comp, pre_dec_s = await run_in_threadpool(
                _run_gpu_compress_request,
                dict(request.headers),
                job_dir,
                in_path,
                omni_path,
                eff_quality,
                target_kb if (target_kb and target_kb > 0) else None,
                route_override,
                engine,
                prompt,
            )
        else:
            pre_dec_s = None
            comp = await run_in_threadpool(
                _run_gpu_compress,
                input_path=in_path,
                output_path=omni_path,
                quality=eff_quality,
                target_kb=target_kb if (target_kb and target_kb > 0) else None,
                route_override=route_override,
                photo_engine=engine,
                prompt=prompt,
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Compression failed: {exc}") from exc

    payload: dict[str, Any] = {
        "job_id": job_id,
        "filename": file.filename,
        "omni_filename": omni_path.name,
        "download_url": f"/api/files/{job_id}/{urllib.parse.quote(omni_path.name, safe='')}",
        "media_type": comp.media_type,
        "route": comp.route.name,
        "router_reason": comp.router_reason,
        "original_bytes": comp.original_bytes,
        "omni_bytes": comp.omni_bytes,
        "compression_ratio": comp.compression_ratio,
        "encode_seconds": comp.encode_seconds,
        "quality": int(eff_quality),
        "preset_tier": preset_tier or "",
        "layer_breakdown": comp.layer_breakdown,
        "extra": comp.extra,
        "preview_ready": False,
    }
    if pre_dec_s is not None:
        payload["decode_seconds"] = pre_dec_s
    (job_dir / "meta.json").write_text(
        json.dumps({"in_name": in_path.name, "omni_name": omni_path.name, "payload": payload}),
        encoding="utf-8",
    )

    if not include_preview:
        return JSONResponse(payload)

    full_payload = await _build_inspection_payload(job_id, job_dir, in_path, omni_path, payload, req_headers=dict(request.headers))
    return JSONResponse(full_payload)


_ASYNC_JOBS: dict[str, dict[str, Any]] = {}


def _estimate_compress_seconds(in_path: Path, total_bytes: int, img_wh: tuple[int, int] | None = None) -> float:
    """Honest rough compression ETA in seconds based on media type & dimensions/duration."""
    from omnicodec.router import AUDIO_EXTS, VIDEO_EXTS, probe_video

    ext = in_path.suffix.lower()
    if ext in VIDEO_EXTS:
        # Studio pauses background training via SIGSTOP/SIGCONT -> dedicated full-speed GPU (~0.32s per video sec)!
        sec_per_vid_sec = 0.34
        try:
            info = probe_video(in_path)
            dur = float(info.get("duration", 0.0) or 0.0)
            if dur > 0:
                return round(max(3.5, 2.5 + sec_per_vid_sec * dur), 1)
        except Exception:
            pass
        return round(max(3.5, 2.5 + (total_bytes / 5_500_000.0)), 1)
    if ext in AUDIO_EXTS:
        try:
            import soundfile as sf

            dur = float(sf.info(str(in_path)).duration)
            if dur > 0:
                return round(max(2.0, 1.5 + 0.08 * dur), 1)
        except Exception:
            pass
        return round(max(2.0, 1.5 + (total_bytes / 500_000.0)), 1)
    if img_wh is not None:
        mp = (float(img_wh[0]) * float(img_wh[1])) / 1_000_000.0
        return round(max(2.0, 1.5 + 0.85 * mp), 1)
    return round(max(2.0, 1.8 + (total_bytes / 600_000.0)), 1)


def _call_gpu_hook(fn: Any, *args: Any, **opt_kwargs: Any) -> Any:
    """Invoke ZeroGPU hooks cleanly while staying backwards-compatible with positional-only test stubs."""
    import inspect as _insp
    sig = _insp.signature(fn)
    kw = opt_kwargs if any(p.kind == _insp.Parameter.VAR_KEYWORD for p in sig.parameters.values()) else {k: v for k, v in opt_kwargs.items() if k in sig.parameters}
    return fn(*args, **kw)


def _init_async_job(job_id: str, est_s: float, msg: str, req_headers: dict[str, str] | None, prog_path: Path):
    init_h = dict(req_headers or {})
    _ASYNC_JOBS[job_id] = {"status": "running", "pct": 0.0, "has_exact_pct": False, "estimated_seconds": est_s, "message": msg, "started_at": time.time(), "result": None, "error": None, "_req_headers": init_h, "_progress_path": str(prog_path), "_msg_ts": 0.0}
    def _cb(pct: float | None, m: str) -> None:
        j = _ASYNC_JOBS.get(job_id)
        if j is not None:
            if pct is not None: j["pct"], j["has_exact_pct"] = max(0.0, min(99.0, float(pct))), True
            j["message"], j["_msg_ts"] = str(m), time.time()
    def _hdrs() -> dict[str, str]:
        return dict((_ASYNC_JOBS.get(job_id) or {}).get("_req_headers") or init_h)
    return _cb, _hdrs


def _launch_async_compress_job(
    job_id: str, job_dir: Path, in_path: Path, omni_path: Path, filename_saved: str, total_written: int,
    quality: int, target_kb: float | None, route: str, engine: str, prompt: str, preset_tier: str = "",
    req_headers: dict[str, str] | None = None,
) -> JSONResponse:
    import threading
    from omnicodec.codecs.audio import set_audio_progress_callback
    from omnicodec.codecs.video import set_video_progress_callback

    if total_written == 0:
        raise HTTPException(status_code=400, detail="File is empty (0 bytes).")
    img_wh: tuple[int, int] | None = None
    try:
        with Image.open(in_path) as _probe_im:
            if not getattr(_probe_im, "is_animated", False):
                pw, ph = _probe_im.size; img_wh = (pw, ph)
                if min(pw, ph) < 64:
                    raise HTTPException(status_code=400, detail=f"Image is too small ({pw}×{ph} pixels). Minimum size for .omni compression is 64×64 pixels.")
    except HTTPException: raise
    except Exception: pass

    est_seconds = _estimate_compress_seconds(in_path, total_written, img_wh=img_wh)
    route_override = None if route.lower() in {"", "auto"} else route
    eff_quality = resolve_preset_quality(sniff_media_type(in_path), preset_tier, quality)
    prog_path = job_dir / "progress.json"
    _cb, _hdrs = _init_async_job(job_id, est_seconds, "Preparing media…", req_headers, prog_path)

    def _worker() -> None:
        set_audio_progress_callback(_cb); set_video_progress_callback(_cb)
        try:
            pre_dec_s = None
            if _run_gpu_compress_request is not None:
                comp, pre_dec_s = _call_gpu_hook(_run_gpu_compress_request, _hdrs(), job_dir, in_path, omni_path, eff_quality, target_kb if (target_kb and target_kb > 0) else None, route_override, engine, prompt, headers_provider=_hdrs, progress_cb=_cb, progress_path=prog_path)
            else:
                if _GPU_INFER_LOCK.locked(): _ASYNC_JOBS[job_id]["message"] = "Waiting in GPU queue…"
                with _GPU_INFER_LOCK, _pause_background_training():
                    comp = compress_file(input_path=in_path, output_path=omni_path, quality=eff_quality, target_kb=target_kb if (target_kb and target_kb > 0) else None, route_override=route_override, photo_engine=engine, prompt=prompt)
            payload: dict[str, Any] = {
                "job_id": job_id, "filename": filename_saved, "omni_filename": omni_path.name,
                "download_url": f"/api/files/{job_id}/{urllib.parse.quote(omni_path.name, safe='')}",
                "media_type": comp.media_type, "route": comp.route.name, "router_reason": comp.router_reason,
                "original_bytes": comp.original_bytes, "omni_bytes": comp.omni_bytes,
                "compression_ratio": comp.compression_ratio, "encode_seconds": comp.encode_seconds,
                "quality": int(eff_quality), "preset_tier": preset_tier or "",
                "layer_breakdown": comp.layer_breakdown, "extra": comp.extra, "preview_ready": False,
            }
            if pre_dec_s is not None: payload["decode_seconds"] = pre_dec_s
            (job_dir / "meta.json").write_text(json.dumps({"in_name": in_path.name, "omni_name": omni_path.name, "payload": payload}), encoding="utf-8")
            _ASYNC_JOBS[job_id].update({"status": "done", "pct": 100.0, "has_exact_pct": True, "message": "Done", "result": payload})
        except Exception as exc:
            _ASYNC_JOBS[job_id].update({"status": "error", "error": str(exc)})
        finally:
            set_audio_progress_callback(None); set_video_progress_callback(None)

    threading.Thread(target=_worker, daemon=True).start()
    return JSONResponse({"job_id": job_id, "status": "running", "estimated_seconds": est_seconds})


@app.post("/api/internal/chunk_upload/{upload_id}")
async def api_internal_chunk_upload(upload_id: str, request: Request, offset: int = 0) -> JSONResponse:
    """Receive one parallel raw-byte upload chunk at exact byte offset (loopback + OMNI_INTERNAL_TOKEN required)."""
    _require_internal_access(request)
    safe_id = "".join(ch for ch in upload_id if ch.isalnum() or ch in {"-", "_"})[:40]
    if not safe_id:
        raise HTTPException(status_code=400, detail="Invalid upload_id")
    up_dir = SESSION_DIR / "_uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    target = up_dir / f"{safe_id}.bin"
    body = await request.body()
    fd = os.open(str(target), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.pwrite(fd, body, max(0, int(offset)))
    finally:
        os.close(fd)
    return JSONResponse({"ok": True, "written": len(body), "offset": offset})


@app.post("/api/internal/compress_uploaded")
async def api_internal_compress_uploaded(request: Request, payload: dict[str, Any]) -> JSONResponse:
    """Start async compression immediately on a file assembled via parallel /api/internal/chunk_upload."""
    _require_internal_access(request)
    safe_id = "".join(ch for ch in str(payload.get("upload_id", "")) if ch.isalnum() or ch in {"-", "_"})[:40]
    filename = str(payload.get("filename") or "upload.bin")
    src = SESSION_DIR / "_uploads" / f"{safe_id}.bin"
    if not safe_id or not src.exists():
        raise HTTPException(status_code=404, detail="Uploaded staging file not found")
    job_id = uuid.uuid4().hex[:12]
    job_dir = SESSION_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(filename).suffix.lower() or ".bin"
    in_path = job_dir / f"input{ext}"
    omni_path = job_dir / f"{Path(filename).stem}.omni"
    os.replace(src, in_path)
    total_written = in_path.stat().st_size
    return _launch_async_compress_job(
        job_id=job_id,
        job_dir=job_dir,
        in_path=in_path,
        omni_path=omni_path,
        filename_saved=filename,
        total_written=total_written,
        quality=int(payload.get("quality", 32)),
        target_kb=float(payload["target_kb"]) if payload.get("target_kb") not in (None, "") else None,
        route=str(payload.get("route", "auto")),
        engine=str(payload.get("engine", "auto")),
        prompt=str(payload.get("prompt", "")),
        preset_tier=str(payload.get("preset_tier", "")),
    )


@app.post("/api/compress_async")
async def api_compress_async(
    request: Request, file: UploadFile = File(...), quality: int = Form(32), preset_tier: str = Form(""),
    target_kb: float | None = Form(None), route: str = Form("auto"), engine: str = Form("auto"), prompt: str = Form(""),
) -> JSONResponse:
    """Non-blocking Stage 1 compression: returns job_id immediately after upload (local GPU & HF ZeroGPU)."""
    if not file.filename: raise HTTPException(status_code=400, detail="Missing filename")
    job_id = uuid.uuid4().hex[:12]; job_dir = SESSION_DIR / job_id; job_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(file.filename).suffix.lower() or ".bin"
    in_path, omni_path, total_written = job_dir / f"input{ext}", job_dir / f"{Path(file.filename).stem}.omni", 0
    with in_path.open("wb") as out_f:
        while chunk := await file.read(1024 * 1024): out_f.write(chunk); total_written += len(chunk)
    return _launch_async_compress_job(job_id=job_id, job_dir=job_dir, in_path=in_path, omni_path=omni_path, filename_saved=file.filename, total_written=total_written, quality=quality, target_kb=target_kb, route=route, engine=engine, prompt=prompt, preset_tier=preset_tier, req_headers=dict(request.headers))


@app.get("/api/active_jobs")
def api_active_jobs() -> JSONResponse:
    return JSONResponse({"active": sum(1 for v in _ASYNC_JOBS.values() if v.get("status") == "running")})


@app.get("/api/job/{job_id}")
def api_job_status(job_id: str, request: Request) -> JSONResponse:
    safe_job = Path(job_id).name
    st = _ASYNC_JOBS.get(safe_job)
    if st is None:
        if safe_job.startswith("insp_") and len(safe_job.split("_")) >= 3:
            ir = SESSION_DIR / safe_job.split("_")[1] / "inspect_result.json"
            if ir.exists(): return JSONResponse({"job_id": safe_job, "status": "done", "pct": 100.0, "has_exact_pct": True, "estimated_seconds": 1.0, "stage": "Done", "message": "Done", "elapsed_seconds": 0.0, "result": json.loads(ir.read_text(encoding="utf-8")), "error": None})
        mp = SESSION_DIR / safe_job / "meta.json"
        if mp.exists(): return JSONResponse({"job_id": safe_job, "status": "done", "pct": 100.0, "has_exact_pct": True, "estimated_seconds": 1.0, "stage": "Done", "message": "Done", "elapsed_seconds": 0.0, "result": json.loads(mp.read_text(encoding="utf-8")).get("payload"), "error": None})
        raise HTTPException(status_code=404, detail="Compression job not found or server restarted")
    if st.get("status") == "running" and request.headers.get("x-ip-token"):
        st["_req_headers"] = dict(request.headers)
    pct, has_exact, msg, pp = float(st.get("pct", 0.0)), bool(st.get("has_exact_pct", False)), str(st.get("message", "")), st.get("_progress_path")
    if st.get("status") == "running" and pp and Path(pp).exists():
        try:
            fp = json.loads(Path(pp).read_text(encoding="utf-8"))
            if float(fp.get("ts", 0.0)) >= float(st.get("_msg_ts", 0.0)) or float(fp.get("pct", 0.0)) > pct:
                if fp.get("has_exact_pct"): pct, has_exact = max(pct, float(fp.get("pct", 0.0))), True
                if fp.get("stage") or fp.get("message"): msg = str(fp.get("stage") or fp.get("message"))
        except Exception: pass
    elapsed = round(max(0.0, time.time() - float(st.get("started_at", time.time()))), 1)
    return JSONResponse({"job_id": safe_job, "status": st["status"], "pct": pct, "has_exact_pct": has_exact, "estimated_seconds": float(st.get("estimated_seconds", 4.0)), "stage": msg, "message": msg, "elapsed_seconds": elapsed, "result": st["result"], "error": st["error"]})


@app.post("/api/inspect/{job_id}")
async def api_inspect_job(job_id: str, request: Request) -> JSONResponse:
    """Stage 2 (Optional): Decode an already-compressed .omni job and build A/B comparison & baselines."""
    safe_job = Path(job_id).name
    job_dir = SESSION_DIR / safe_job
    meta_path = job_dir / "meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Compression session not found or expired")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    in_path = job_dir / meta["in_name"]
    omni_path = job_dir / meta["omni_name"]
    payload = dict(meta["payload"])
    try:
        full_payload = await _build_inspection_payload(safe_job, job_dir, in_path, omni_path, payload, req_headers=dict(request.headers))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Preview build failed: {exc}") from exc
    return JSONResponse(full_payload)


@app.post("/api/inspect_async/{job_id}")
async def api_inspect_async(job_id: str, request: Request) -> JSONResponse:
    """Non-blocking Stage 2 preview/decode so long 4K videos never hit proxy HTTP timeouts!"""
    safe_job = Path(job_id).name; job_dir = SESSION_DIR / safe_job; meta_path = job_dir / "meta.json"
    if not meta_path.exists(): raise HTTPException(status_code=404, detail="Compression session not found or expired")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    in_path, omni_path, payload, req_headers = job_dir / meta["in_name"], job_dir / meta["omni_name"], dict(meta["payload"]), dict(request.headers)
    insp_id, est_s, cached_ir = f"insp_{safe_job}_{uuid.uuid4().hex[:6]}", max(2.0, float(payload.get("encode_seconds", 4.0)) * 0.75), job_dir / "inspect_result.json"
    if cached_ir.exists():
        _ASYNC_JOBS[insp_id] = {"status": "done", "pct": 100.0, "has_exact_pct": True, "estimated_seconds": 0.5, "message": "Done", "started_at": time.time(), "result": json.loads(cached_ir.read_text(encoding="utf-8")), "error": None}
        return JSONResponse({"job_id": insp_id, "status": "done", "estimated_seconds": 0.5})
    prog_path = job_dir / f"{insp_id}_progress.json"
    _dec_cb, _hdrs = _init_async_job(insp_id, est_s, "Restoring preview…", req_headers, prog_path)

    async def _run() -> None:
        try:
            def _sync_wrapper() -> dict[str, Any]:
                import asyncio as _a
                if _run_gpu_decompress_request is not None:
                    return _a.run(_build_inspection_payload(safe_job, job_dir, in_path, omni_path, payload, req_headers=_hdrs(), progress_cb=_dec_cb, headers_provider=_hdrs, progress_path=prog_path))
                if _GPU_INFER_LOCK.locked(): _ASYNC_JOBS[insp_id]["message"] = "Waiting in GPU queue…"
                with _GPU_INFER_LOCK, _pause_background_training():
                    return _a.run(_build_inspection_payload(safe_job, job_dir, in_path, omni_path, payload, req_headers=req_headers, progress_cb=_dec_cb))
            full_payload = await run_in_threadpool(_sync_wrapper)
            try: cached_ir.write_text(json.dumps(full_payload), encoding="utf-8")
            except Exception: pass
            _ASYNC_JOBS[insp_id].update({"status": "done", "pct": 100.0, "has_exact_pct": True, "message": "Done", "result": full_payload})
        except Exception as exc:
            _ASYNC_JOBS[insp_id].update({"status": "error", "error": str(exc)})

    import asyncio as _asyncio; _asyncio.create_task(_run())
    return JSONResponse({"job_id": insp_id, "status": "running", "estimated_seconds": est_s})


def _inspect_image_sync(
    job_id: str,
    job_dir: Path,
    in_path: Path,
    omni_path: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    omni_bytes = int(payload["omni_bytes"])
    original_bytes = int(payload["original_bytes"])
    decoded_path = job_dir / "decoded.png"
    if decoded_path.exists() and decoded_path.stat().st_size > 0 and payload.get("decode_seconds") is not None:
        dec_seconds = float(payload["decode_seconds"])
    else:
        dec = decompress_file(omni_path, decoded_path)
        dec_seconds = dec.decode_seconds
    from omnicodec.codecs.edge_guards import open_image_any

    orig_raw = ImageOps.exif_transpose(open_image_any(in_path))
    dec_raw = Image.open(decoded_path)
    has_alpha = bool(payload.get("extra", {}).get("has_alpha", False))
    orig_img = load_image_rgb_clean(in_path)
    dec_img = dec_raw.convert("RGB")
    if has_alpha and orig_raw.mode in {"RGBA", "LA", "P"}:
        bg_o = Image.new("RGB", orig_raw.size, (255, 255, 255))
        o_rgba = orig_raw.convert("RGBA")
        bg_o.paste(o_rgba, mask=o_rgba.split()[3])
        if orig_img.info.get("icc_profile"):
            bg_o.info["icc_profile"] = orig_img.info["icc_profile"]
        orig_img = bg_o
    if has_alpha and dec_raw.mode == "RGBA":
        bg = Image.new("RGB", dec_raw.size, (255, 255, 255))
        bg.paste(dec_raw, mask=dec_raw.split()[3])
        if dec_raw.info.get("icc_profile"):
            bg.info["icc_profile"] = dec_raw.info["icc_profile"]
        dec_img = bg

    # Always keep Original & .omni previews in identical color/HDR space (both upright HDR gainmap JPEG or both lossless PNG!)
    use_alpha_png = bool(has_alpha and orig_raw.mode in {"RGBA", "LA", "P"} and dec_raw.mode == "RGBA")
    gm_blob = OmniContainer.load(omni_path).get_chunk(ChunkType.EXTRA_BLOB) if payload.get("extra", {}).get("has_hdr_gainmap") else None
    use_hdr_pair = bool(gm_blob and not use_alpha_png)
    orig_preview_path = job_dir / ("original_view.jpg" if use_hdr_pair else "original_view.png")
    dec_preview_path = job_dir / ("decoded_view.jpg" if use_hdr_pair else "decoded_view.png")
    orig_icc, dec_icc = orig_img.info.get("icc_profile") or orig_raw.info.get("icc_profile"), dec_raw.info.get("icc_profile")

    def _save_previews() -> None:
        o_kw: dict[str, Any] = {"compress_level": 1, **({"icc_profile": orig_icc} if orig_icc else {})}
        d_kw: dict[str, Any] = {"compress_level": 1, **({"icc_profile": dec_icc} if dec_icc else {})}
        if orig_icc:
            orig_img.info["icc_profile"] = orig_icc
        if dec_icc:
            dec_img.info["icc_profile"] = dec_icc
        if use_alpha_png:
            orig_raw.convert("RGBA").save(orig_preview_path, format="PNG", **o_kw)
            dec_raw.save(dec_preview_path, format="PNG", **d_kw)
        elif use_hdr_pair and gm_blob:
            from omnicodec.codecs.hdr_metadata import save_jpeg_with_hdr_gainmap
            ok_o = save_jpeg_with_hdr_gainmap(orig_img, gm_blob, orig_preview_path, quality=98)
            ok_d = save_jpeg_with_hdr_gainmap(dec_img, gm_blob, dec_preview_path, quality=98)
            if not (ok_o and ok_d):
                orig_img.save(orig_preview_path, format="PNG", **o_kw)
                dec_img.save(dec_preview_path, format="PNG", **d_kw)
        else:
            orig_img.save(orig_preview_path, format="PNG", **o_kw)
            dec_img.save(dec_preview_path, format="PNG", **d_kw)

    def _make_jpeg():
        img_j, b_j, q_j = make_standard_default_baseline(orig_img, fmt="JPEG")
        p_j = job_dir / "matched_jpeg.jpg"
        p_j.write_bytes(b_j)
        if use_hdr_pair and gm_blob:
            from omnicodec.codecs.hdr_metadata import save_jpeg_with_hdr_gainmap
            p_jv = job_dir / "matched_jpeg_view.jpg"
            if save_jpeg_with_hdr_gainmap(img_j, gm_blob, p_jv, quality=98):
                return img_j, b_j, q_j, p_jv.name
        return img_j, b_j, q_j, p_j.name

    def _make_alt():
        fmt_a = "AVIF" if orig_img.width * orig_img.height <= 2_500_000 else "WEBP"
        img_a, b_a, q_a = make_standard_default_baseline(orig_img, fmt=fmt_a)
        ext_a = "avif" if fmt_a == "AVIF" else "webp"
        p_a = job_dir / f"matched_alt.{ext_a}"
        p_a.write_bytes(b_a)
        if use_hdr_pair and gm_blob:
            from omnicodec.codecs.hdr_metadata import save_jpeg_with_hdr_gainmap
            p_av = job_dir / "matched_alt_view.jpg"
            if save_jpeg_with_hdr_gainmap(img_a, gm_blob, p_av, quality=98):
                return fmt_a, img_a, b_a, q_a, p_av.name
        return fmt_a, img_a, b_a, q_a, p_a.name

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_prev = pool.submit(_save_previews)
        f_jpeg = pool.submit(_make_jpeg)
        f_alt = pool.submit(_make_alt)
        f_prev.result()
        jpeg_img, jpeg_bytes, jpeg_q, jpeg_name = f_jpeg.result()
        alt_fmt, avif_img, avif_bytes, avif_q, alt_name = f_alt.result()

    metrics_omni = evaluate_image_pair(orig_img, dec_img, omni_bytes, original_bytes)
    metrics_jpeg = evaluate_image_pair(orig_img, jpeg_img, len(jpeg_bytes), original_bytes)
    metrics_avif = evaluate_image_pair(orig_img, avif_img, len(avif_bytes), original_bytes)

    return {
        "preview_ready": True,
        "decode_seconds": dec_seconds,
        "width": orig_img.width,
        "height": orig_img.height,
        "svg_download_url": None,
        "original_url": f"/api/files/{job_id}/{orig_preview_path.name}",
        "decoded_url": f"/api/files/{job_id}/{dec_preview_path.name}",
        "matched_jpeg_url": f"/api/files/{job_id}/{jpeg_name}",
        "matched_avif_url": f"/api/files/{job_id}/{alt_name}",
        "matched_alt_format": alt_fmt,
        "matched_jpeg_bytes": len(jpeg_bytes),
        "matched_jpeg_q": jpeg_q,
        "matched_avif_bytes": len(avif_bytes),
        "matched_avif_q": avif_q,
        "metrics": {
            "omni": metrics_omni,
            "matched_jpeg": metrics_jpeg,
            "matched_avif": metrics_avif,
        },
    }


def _compute_waveform_peaks(wav: Any, n: int = 160) -> list[float]:
    import numpy as np
    ch = np.mean(wav, axis=1) if wav.ndim > 1 else wav
    if len(ch) < n:
        return [0.25] * n
    step = len(ch) // n
    blk = np.abs(ch[: step * n].reshape(n, step))
    pks = np.max(blk, axis=1).astype(np.float64)
    mx = float(np.max(pks)) if len(pks) else 1.0
    mx = max(mx, 1e-4)
    return [round(max(0.06, float(v) / mx), 3) for v in pks]


def _inspect_audio_sync(
    job_id: str,
    job_dir: Path,
    in_path: Path,
    omni_path: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    omni_bytes = int(payload["omni_bytes"])
    original_bytes = int(payload["original_bytes"])
    t_d0 = time.perf_counter()
    cont = OmniContainer.load(omni_path)
    full_dur_s = float(cont.header.duration_ms or 0) / 1000.0
    preview_only = full_dur_s > 3600.0
    decoded_path = job_dir / "decoded.wav"
    if decoded_path.exists() and decoded_path.stat().st_size > 0 and payload.get("decode_seconds") is not None:
        est_wav, sr = load_audio_file(decoded_path, target_sr=None, preserve_stereo=True)
        dec_s = float(payload["decode_seconds"])
    else:
        est_wav, sr = decode_audio_container(cont, max_seconds=3600.0 if preview_only else None)
        save_audio_file(decoded_path, est_wav, sr)
        dec_s = round(time.perf_counter() - t_d0, 3)
    ref_wav, _ = load_audio_file(
        in_path, target_sr=sr, preserve_stereo=True, max_seconds=3600.0 if preview_only else None
    )
    orig_preview_path = job_dir / "original_preview.wav"
    save_audio_file(orig_preview_path, ref_wav, sr)
    peaks = _compute_waveform_peaks(ref_wav, n=160)
    a_metrics = compute_audio_metrics(ref_wav, est_wav, sr, omni_bytes, original_bytes)
    if full_dur_s > 0.1:
        ch = int(cont.header.channels or 1)
        raw_wav_full = int(round(full_dur_s * sr)) * 2 * ch
        a_metrics["duration_s"] = round(full_dur_s, 2)
        a_metrics["bitrate_kbps"] = round((omni_bytes * 8.0) / (full_dur_s * 1000.0), 2)
        a_metrics["ratio_vs_wav"] = round(raw_wav_full / max(1, omni_bytes), 2)
        a_metrics["preview_capped_60s"] = preview_only
    from omnicodec.server.baselines import build_audio_baselines

    aud_cmp = build_audio_baselines(
        job_id=job_id, job_dir=job_dir, orig_wav_path=orig_preview_path, ref_wav=ref_wav,
        sr=sr, full_dur_s=full_dur_s, original_bytes=original_bytes, preview_only=preview_only,
    )
    return {
        "preview_ready": True, "decode_seconds": dec_s,
        "original_media_url": f"/api/files/{job_id}/{orig_preview_path.name}",
        "decoded_media_url": f"/api/files/{job_id}/{decoded_path.name}",
        "waveform_peaks": peaks,
        "baselines": aud_cmp["baselines"], "metrics": {"omni": a_metrics, **aud_cmp["metrics"]},
        "preview_capped_60s": preview_only,
    }


async def _build_inspection_payload(
    job_id: str, job_dir: Path, in_path: Path, omni_path: Path, payload: dict[str, Any],
    req_headers: dict[str, str] | None = None, progress_cb: Any | None = None,
    headers_provider: Any | None = None, progress_path: Path | None = None,
) -> dict[str, Any]:
    media_type = payload["media_type"]

    if media_type == "image":
        fn = _run_gpu_inspect_image or _inspect_image_sync
        payload.update(await run_in_threadpool(fn, job_id, job_dir, in_path, omni_path, payload))

    elif media_type == "audio":
        fn = _run_gpu_inspect_audio or _inspect_audio_sync
        payload.update(await run_in_threadpool(fn, job_id, job_dir, in_path, omni_path, payload))

    elif media_type == "video":
        decoded_path = job_dir / ("decoded.mov" if payload.get("extra", {}).get("has_qt_hdr_meta") else "decoded.mp4")
        prev_stage_p = job_dir / "_preview_stage" / "preview_stage.json"
        if decoded_path.exists() and decoded_path.stat().st_size > 0 and not prev_stage_p.exists():
            vid_dec_s = float(payload.get("decode_seconds") or 0.0)
        elif prev_stage_p.exists():
            import shutil as _shutil
            from omnicodec.codecs.video_staging import mux_staged_video_to_file
            if progress_cb is not None: progress_cb(75.0, "Muxing playable preview…")
            t0 = time.perf_counter()
            await run_in_threadpool(mux_staged_video_to_file, json.loads(prev_stage_p.read_text(encoding="utf-8")), decoded_path)
            vid_dec_s = round(time.perf_counter() - t0, 3); _shutil.rmtree(prev_stage_p.parent, ignore_errors=True)
        elif _run_gpu_decompress_request is not None:
            t0 = time.perf_counter()
            ret = await run_in_threadpool(_call_gpu_hook, _run_gpu_decompress_request, req_headers or {}, omni_path, decoded_path, 1.0, headers_provider=headers_provider, progress_cb=progress_cb, progress_path=progress_path)
            vid_dec_s = float(ret.get("decode_seconds", round(time.perf_counter() - t0, 3))) if isinstance(ret, dict) else (float(ret) if isinstance(ret, (int, float)) else round(time.perf_counter() - t0, 3))
        else:
            def _dec_with_cb():
                from omnicodec.codecs.video import set_video_progress_callback
                set_video_progress_callback(progress_cb)
                try:
                    return _run_gpu_decompress(omni_path, decoded_path)
                finally:
                    set_video_progress_callback(None)
            dec = await run_in_threadpool(_dec_with_cb)
            vid_dec_s = dec.decode_seconds
        orig_media_name = in_path.name
        if in_path.suffix.lower() == ".gif":
            import subprocess
            orig_mp4 = job_dir / "original_preview.mp4"
            try:
                cmd_gif = [
                    "ffmpeg", "-y", "-v", "error", "-i", str(in_path), "-movflags", "faststart", "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2:in_range=full:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
                    "-c:v", "libx264", "-crf", "14", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(orig_mp4),
                ]
                await run_in_threadpool(subprocess.run, cmd_gif, check=True)
                if orig_mp4.exists() and orig_mp4.stat().st_size > 0:
                    orig_media_name = orig_mp4.name
            except Exception:
                pass
        from omnicodec.server.baselines import build_video_baselines

        eval_src = (job_dir / orig_media_name) if orig_media_name != in_path.name else in_path
        vid_cmp = await run_in_threadpool(
            build_video_baselines, job_id=job_id, job_dir=job_dir, in_path=eval_src, decoded_path=decoded_path,
            omni_bytes=int(payload["omni_bytes"]), original_bytes=int(payload["original_bytes"]),
            use_cuda=(get_device().type == "cuda"),
        )
        payload.update({
            "preview_ready": True, "decode_seconds": vid_dec_s,
            "original_media_url": f"/api/files/{job_id}/{urllib.parse.quote(orig_media_name, safe='')}",
            "decoded_media_url": f"/api/files/{job_id}/{decoded_path.name}", **vid_cmp,
        })

    return payload


@app.post("/api/decompress_async")
async def api_decompress_async(request: Request, file: UploadFile = File(...), scale: float = Form(1.0)) -> JSONResponse:
    """Non-blocking .omni restore so large 4K .omni videos never hit proxy HTTP timeouts!"""
    import threading
    from omnicodec.codecs.video import set_video_progress_callback

    job_id = f"dec_{uuid.uuid4().hex[:10]}"; job_dir = SESSION_DIR / job_id; job_dir.mkdir(parents=True, exist_ok=True)
    omni_path = job_dir / "upload.omni"
    with omni_path.open("wb") as out_f:
        while chunk := await file.read(1024 * 1024): out_f.write(chunk)
    safe_scale, stem = max(0.25, min(8.0, float(scale))), Path(file.filename or "decoded").stem or "decoded"
    try: info = await run_in_threadpool(inspect_file, omni_path)
    except Exception as exc: raise HTTPException(status_code=400, detail=f"Invalid .omni file: {exc}") from exc

    media_type = str(info.get("media_type", "image"))
    ext = {"image": ".png", "audio": ".wav", "video": ".mp4"}.get(media_type, ".bin")
    dur_s = float(info.get("duration_ms", 0) or 0) / 1000.0
    est_s = round(max(3.5, 2.5 + (dur_s * 0.34 if dur_s > 0 else 20.0)), 1) if media_type == "video" else (round(max(2.0, 1.5 + (dur_s * 0.06 if dur_s > 0 else 2.5)), 1) if media_type == "audio" else 2.5)
    prog_path = job_dir / "progress.json"
    _cb, _hdrs = _init_async_job(job_id, est_s, "Starting restore…", dict(request.headers), prog_path)

    def _worker() -> None:
        set_video_progress_callback(_cb)
        try:
            t0, out_name = time.perf_counter(), f"decoded{ext}"
            out_path = job_dir / out_name
            if _run_gpu_decompress_request is not None:
                _call_gpu_hook(_run_gpu_decompress_request, _hdrs(), omni_path, out_path, safe_scale, headers_provider=_hdrs, progress_cb=_cb, progress_path=prog_path)
            else:
                with _GPU_INFER_LOCK, _pause_background_training(): _run_gpu_decompress(omni_path, out_path, scale=safe_scale)
            _ASYNC_JOBS[job_id].update({"status": "done", "pct": 100.0, "has_exact_pct": True, "message": "Done", "result": {"job_id": job_id, "media_type": media_type, "route": str(info.get("route", "")), "ext": ext.lstrip("."), "filename": f"{stem}{ext}", "restored_bytes": out_path.stat().st_size, "restore_seconds": round(time.perf_counter() - t0, 3), "media_url": f"/api/files/{job_id}/{out_name}", "download_url": f"/api/files/{job_id}/{out_name}?download=true"}})
        except Exception as exc:
            _ASYNC_JOBS[job_id].update({"status": "error", "error": str(exc)})
        finally:
            set_video_progress_callback(None)

    threading.Thread(target=_worker, daemon=True).start()
    stream_info_url = f"/api/stream/info/{job_id}" if media_type in {"audio", "video"} else None
    stream_url = (
        f"/api/stream/audio/{job_id}" if media_type == "audio"
        else (f"/api/stream/video/{job_id}/playlist.m3u8" if media_type == "video" else None)
    )
    return JSONResponse({
        "job_id": job_id,
        "status": "running",
        "media_type": media_type,
        "route": str(info.get("route", "")),
        "ext": ext.lstrip("."),
        "filename": f"{stem}{ext}",
        "estimated_seconds": est_s,
        "stream_info_url": stream_info_url,
        "stream_url": stream_url,
    })


@app.post("/api/decompress")
async def api_decompress(request: Request, file: UploadFile = File(...), scale: float = Form(1.0)) -> FileResponse:
    job_id = uuid.uuid4().hex[:12]
    job_dir = SESSION_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    omni_path = job_dir / "upload.omni"
    with omni_path.open("wb") as out_f:
        while chunk := await file.read(1024 * 1024):
            out_f.write(chunk)
    safe_scale = max(0.25, min(8.0, float(scale)))
    stem = Path(file.filename or "decoded").stem or "decoded"
    try:
        info = await run_in_threadpool(inspect_file, omni_path)
        ext = {"image": ".png", "audio": ".wav", "video": ".mp4"}.get(info["media_type"], ".bin")
        mime = {"image": "image/png", "audio": "audio/wav", "video": "video/mp4"}.get(info["media_type"], "application/octet-stream")
        out_path = job_dir / f"decoded{ext}"
        compute_dev = ""
        if _run_gpu_decompress_request is not None:
            ret = await run_in_threadpool(_run_gpu_decompress_request, dict(request.headers), omni_path, out_path, safe_scale)
            if isinstance(ret, dict):
                compute_dev = str(ret.get("compute_device") or "")
        else:
            await run_in_threadpool(_run_gpu_decompress, omni_path, out_path, scale=safe_scale)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Decompression failed: {exc}") from exc
    resp_headers = {
        "X-Omni-Route": str(info.get("route", "")),
        "Access-Control-Expose-Headers": "X-Omni-Route, X-Omni-Compute",
    }
    if compute_dev:
        resp_headers["X-Omni-Compute"] = compute_dev
    return FileResponse(
        out_path,
        filename=f"{stem}{ext}",
        media_type=mime,
        headers=resp_headers,
    )


@app.api_route("/api/files/{job_id}/{filename}", methods=["GET", "HEAD"])
def get_session_file(job_id: str, filename: str, download: bool = False) -> FileResponse:
    # Prevent path traversal strictly
    safe_job = Path(job_id).name
    safe_name = Path(filename).name
    target = SESSION_DIR / safe_job / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    # Never send Content-Disposition: attachment on inline audio/video/image previews (breaks Safari <audio>!)
    if target.suffix.lower() == ".omni":
        return FileResponse(target, filename=safe_name, media_type="application/vnd.omnicodec.omni")
    if download or target.suffix.lower() == ".svg":
        return FileResponse(target, filename=safe_name)
    return FileResponse(target)


# ---------------------------------------------------------------------------
# Streaming Chunked Audio (<0.2s start) & GOP HLS Video (~2s start + seek)
# ---------------------------------------------------------------------------


def _resolve_job_omni(job_id: str) -> tuple[Path, Path]:
    safe_job = Path(job_id).name
    job_dir = SESSION_DIR / safe_job
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Streaming session not found or expired")
    meta_path = job_dir / "meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            p = job_dir / meta["omni_name"]
            if p.exists():
                return job_dir, p
        except Exception:
            pass
    up = job_dir / "upload.omni"
    if up.exists():
        return job_dir, up
    cands = sorted(job_dir.glob("*.omni"))
    if cands:
        return job_dir, cands[0]
    raise HTTPException(status_code=404, detail="No .omni file found in session")


@app.get("/api/stream/info/{job_id}")
def api_stream_info(job_id: str) -> JSONResponse:
    """Instant (<5ms) streaming chunk/GOP index for any audio or video .omni job."""
    _, omni_path = _resolve_job_omni(job_id)
    container = OmniContainer.load(omni_path)
    route_name = container.header.route.name
    if route_name.startswith("AUDIO_"):
        from omnicodec.codecs.audio import get_audio_stream_info

        info = get_audio_stream_info(container)
        info["stream_url"] = f"/api/stream/audio/{Path(job_id).name}"
        return JSONResponse(info)
    if route_name.startswith("VIDEO_"):
        from omnicodec.codecs.video import get_video_gop_index

        info = get_video_gop_index(container)
        safe = Path(job_id).name
        info["hls_playlist_url"] = f"/api/stream/video/{safe}/playlist.m3u8"
        info["gop_url_template"] = f"/api/stream/video/{safe}/gop/{{gop_idx}}.ts"
        return JSONResponse(info)
    return JSONResponse({"kind": "image", "streamable": False})


@app.get("/api/stream/audio/{job_id}")
def api_stream_audio(job_id: str, start: float = 0.0, chunk_sec: float = 4.0) -> StreamingResponse:
    """Decode an audio `.omni` container and stream chunked PCM16 WAV slices sequentially."""
    from omnicodec.codecs.audio import get_audio_stream_info, iter_decode_audio_chunks, make_streaming_wav_header

    _, omni_path = _resolve_job_omni(job_id)
    container = OmniContainer.load(omni_path)
    info = get_audio_stream_info(container)
    sr = int(info["sample_rate"])
    ch = int(info["channels"])
    start_s = max(0.0, float(start))
    rem_samples = max(0, int(info["total_samples"]) - int(round(start_s * sr))) if info["total_samples"] > 0 else None

    def _wav_stream():
        yield make_streaming_wav_header(sr, ch, total_samples=rem_samples)
        with _pause_background_training():
            for pcm16_bytes in iter_decode_audio_chunks(container, start_sec=start_s, chunk_sec=max(1.0, min(15.0, float(chunk_sec)))):
                yield pcm16_bytes

    return StreamingResponse(
        _wav_stream(),
        media_type="audio/wav",
        headers={"Cache-Control": "no-store", "X-Omni-Streaming": "audio-chunked"},
    )


@app.get("/api/stream/video/{job_id}/playlist.m3u8")
def api_stream_video_hls_playlist(job_id: str) -> PlainTextResponse:
    """RFC 8216 HLS VOD playlist mapped 1-to-1 to independent ~2-second .omni GOPs."""
    from omnicodec.codecs.video import build_video_hls_playlist, get_video_gop_index

    _, omni_path = _resolve_job_omni(job_id)
    container = OmniContainer.load(omni_path)
    idx = get_video_gop_index(container)
    safe = Path(job_id).name
    m3u8 = build_video_hls_playlist(idx, segment_url_template=f"/api/stream/video/{safe}/gop/{{gop_idx}}.ts")
    return PlainTextResponse(
        m3u8,
        media_type="application/vnd.apple.mpegurl",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/stream/video/{job_id}/gop/{gop_idx}.{ext}")
async def api_stream_video_gop(job_id: str, gop_idx: int, ext: str = "ts") -> FileResponse:
    """Decode & cache ONLY the requested ~2-second GOP segment on demand for instant playback & seeking!"""
    from omnicodec.codecs.video import decode_video_gop_segment

    fmt = ext.lower().strip()
    if fmt not in {"ts", "mp4"}:
        raise HTTPException(status_code=400, detail="Unsupported segment format; use .ts or .mp4")
    job_dir, omni_path = _resolve_job_omni(job_id)
    seg_dir = job_dir / "stream_gops"
    seg_dir.mkdir(parents=True, exist_ok=True)
    seg_path = seg_dir / f"gop_{int(gop_idx):05d}.{fmt}"
    if not seg_path.exists() or seg_path.stat().st_size == 0:
        def _decode_one() -> Path:
            container = OmniContainer.load(omni_path)
            with _GPU_INFER_LOCK, _pause_background_training():
                return decode_video_gop_segment(container, int(gop_idx), seg_path, fmt=fmt, include_audio=True)

        try:
            await run_in_threadpool(_decode_one)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"GOP stream decode failed: {exc}") from exc

    mime = "video/mp2t" if fmt == "ts" else "video/mp4"
    return FileResponse(seg_path, media_type=mime, headers={"Cache-Control": "public, max-age=3600"})
