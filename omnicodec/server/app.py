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

import base64
import io
import json
import os
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from omnicodec import __version__
from omnicodec.codecs.audio import decode_audio_container, load_audio_file, save_audio_file
from omnicodec.container import OmniContainer
from omnicodec.engine import (
    compress_file,
    decompress_file,
    inspect_file,
    load_image_rgb_clean,
    make_matched_size_baseline,
    make_standard_default_baseline,
)
from omnicodec.metrics import compute_audio_metrics, evaluate_image_pair, get_device

STATIC_DIR = Path(__file__).parent / "static"
SESSION_DIR = Path(tempfile.gettempdir()) / "omnicodec_studio"
SESSION_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="OmniCodec Studio API", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Optional GPU dispatch hooks (wrapped on Hugging Face ZeroGPU Spaces with x-ip-token attribution)
_run_gpu_compress = compress_file
_run_gpu_decompress = decompress_file
_run_gpu_compress_request: Any = None
_run_gpu_decompress_request: Any = None
_run_gpu_inspect_image: Any = None
_run_gpu_inspect_audio: Any = None


@app.on_event("startup")
def _prewarm_gpu_models() -> None:
    """Warm up Image V3, Audio V3, and Video DCVC-UF models on GPU so first drop is <1s!"""
    if os.environ.get("SPACE_ID") or os.environ.get("OMNI_DISABLE_PREWARM") == "1":
        return
    import threading

    def _load() -> None:
        try:
            from omnicodec.codecs.image_photo import _load_v3_codec

            _load_v3_codec(for_encode=True)
        except Exception:
            pass
        try:
            from omnicodec.codecs.audio import _get_dac44k_prior, _load_dac_44khz

            _load_dac_44khz()
            _get_dac44k_prior()
        except Exception:
            pass
        try:
            from omnicodec.codecs.video import _get_video_dcvc_uf_model

            _get_video_dcvc_uf_model()
        except Exception:
            pass

    threading.Thread(target=_load, daemon=True).start()

    # Keep GPU-1 Studio automatically synced with GPU-2's newest Audio & Video checkpoints on HF Hub!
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
                "omni_audio_v2_dac44k.metrics.json",
                "omni_audio_v2_dac44k.pt",
                "omni_audio_prior_dac44k.pt",
                "omni_video_dcvc_uf.metrics.json",
                "omni_video_dcvc_uf.pt",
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
                        if fname == "omni_audio_v2_dac44k.pt" and dst.exists():
                            try:
                                from omnicodec.codecs.audio import _archive_audio_ckpt
                                _archive_audio_ckpt(dst)
                            except Exception:
                                pass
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
_TRAIN_PAUSE_COUNT = 0
_PAUSED_TRAIN_PIDS: set[int] = set()
_TRAIN_PATTERNS = ("train_image_v3_dual.py", "train_audio_v2_e2e.py", "train_video_dcvc_uf.py")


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


def _img_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(
        (STATIC_DIR / "index.html").read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/health")
async def health() -> dict[str, Any]:
    if os.environ.get("SPACE_ID"):
        return {
            "status": "ok",
            "version": __version__,
            "device": "zerogpu",
            "gpu_name": "Hugging Face ZeroGPU",
            "gpu_state": "online",
            "gpu_control_available": False,
            "supports_async": False,
        }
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


def _read_metrics_json(path: Path) -> dict[str, Any]:
    mp = path.with_suffix(".metrics.json")
    if mp.exists():
        try:
            return json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


@app.get("/api/models_status")
def api_models_status() -> dict[str, Any]:
    """Return active loaded models, current vs eventual sizes/targets (dev-only rail), and live training telemetry."""
    mdir = Path("models")
    if not mdir.exists():
        mdir = Path(__file__).resolve().parents[2] / "models"
    now = time.time()
    dev_panel = os.environ.get("OMNI_PUBLIC_UI", "0").strip() != "1"

    def _ckpt_meta(p: Path) -> dict[str, Any] | None:
        if p.exists() and p.stat().st_size > 100_000:
            st = p.stat()
            return {
                "file": p.name,
                "size_mb": round(st.st_size / (1024 * 1024), 1),
                "updated_sec_ago": max(0, int(now - st.st_mtime)),
                "mtime": int(st.st_mtime),
                "metrics": _read_metrics_json(p),
            }
        return None

    # Load training status FIRST so model badges honestly reflect active scaling-up stages!
    training: dict[str, Any] = {
        "state": "idle",
        "overall_pct": 0,
        "current_stage": "Connecting to cloud trainer…",
        "current_detail": "",
        "gpu": "",
        "stages": [],
        "updated_sec_ago": None,
    }
    ts_path = mdir / "training_status.json"
    if ts_path.exists():
        try:
            raw = json.loads(ts_path.read_text(encoding="utf-8"))
            training.update(raw)
            if "timestamp" in raw:
                training["updated_sec_ago"] = max(0, int(now - float(raw["timestamp"])))
        except Exception:
            pass

    stage_by_id = {str(s.get("id", "")): s for s in (training.get("stages") or [])}

    def _stage_for(ids: tuple[str, ...]) -> dict[str, Any]:
        for sid in ids:
            if sid in stage_by_id:
                return stage_by_id[sid]
        return {}

    def _stage_done(*ids: str) -> bool:
        return _stage_for(ids).get("status") == "done"

    def _stage_prog(*ids: str) -> str:
        return str(_stage_for(ids).get("progress") or "")

    def _total_passes(ids: tuple[str, ...], default_total: int) -> int:
        import re as _re
        # Ignore stale Round-1 stage totals (>30 min old) so Round-2 pass counts never show /24 instead of /36
        stale = (training.get("updated_sec_ago") or 0) > 1800
        if not stale:
            prog = _stage_prog(*ids)
            m_tot = _re.search(r"Pass\s+\d+\s*(?:of|/)\s*(\d+)", prog, _re.I)
            if m_tot:
                return int(m_tot.group(1))
            lbl = str(_stage_for(ids).get("label") or "")
            m_lbl = _re.search(r"(\d+)\s+passes", lbl, _re.I)
            if m_lbl:
                return int(m_lbl.group(1))
        return default_total

    image_data = "81,000+ photos, web pages, diagrams, charts and artworks"
    image_target = "Zoom quality ≥ 9/10 · 0.10–0.22 bits per pixel"
    audio_data = "40,000 clips of music, meetings, calls and sound effects"
    audio_target = "Clarity ≥ 13.3 decibels · 9–12 kilobits/sec mono · 18–24 kilobits/sec stereo"
    video_data = "15,000+ clips from phones, screen recordings and online videos"
    video_target = "Video quality ≥ 9.2/10 · 30–50% smaller than H.265 or AV1"

    # 1. IMAGE modality (Dual-System V4 Microsoft 2026 DCVC-UF-Intra + Qwen4 -> V3 -> Base fallback)
    img_v4 = _ckpt_meta(mdir / "omni_image_v4_dcvc.pt")
    img_v3 = _ckpt_meta(mdir / "omni_image_v3_dual.pt")
    img_v2_14 = _ckpt_meta(mdir / "omni_photo_v2_0.14bpp.pt")
    img_v2_30 = _ckpt_meta(mdir / "omni_photo_v2_0.3bpp.pt")
    img_p14 = _ckpt_meta(mdir / "omni_photo_prior_msillm_0.14bpp.pt")
    img_p30 = _ckpt_meta(mdir / "omni_photo_prior_msillm_0.3bpp.pt")
    img_v3_done = _stage_done("R2-IMG", "2C")
    img_v3_running = _stage_for(("R2-IMG", "2C")).get("status") == "running"
    if img_v4:
        m = img_v4["metrics"]
        k24 = m.get("kodak24") or {}
        u24 = m.get("ui_docs") or {}
        score_parts = []
        if "rans_bpp" in k24:
            score_parts.append(f"Photos {k24['rans_bpp']:.3f} bits per pixel")
        if "cvvdp_jod_zoom" in k24:
            score_parts.append(f"Zoom quality {k24['cvvdp_jod_zoom']:.2f}/10")
        if "rans_bpp" in u24:
            score_parts.append(f"Screens {u24['rans_bpp']:.3f} bits per pixel")
        ep_num = m.get("epoch")
        img_tot = _total_passes(("R2-IMG", "2C"), 30)
        ep_label = f"Pass {ep_num}/{img_tot}" if ep_num is not None else "Pass 0 (2026 Base)"
        img_active = {
            "name": "Dual-System Image v4 (Microsoft 2026 + Qwen4 Vision)",
            "serving_now": f"Dual-System Image v4 (2026 + Qwen4) · {ep_label} (omni_image_v4_dcvc.pt)",
            "status_badge": "FINAL DUAL-SYSTEM" if img_v3_done else f"TRAINING V4 · {_stage_prog('R2-IMG', '2C') or 'READY'}",
            "active_summary": "Microsoft's 2026 ultra-fast image engine guided by Dec-2026 Qwen4 Vision; viewers only need ~25 MB.",
            "current_size": f"{img_v4['size_mb']} MB",
            "final_size": "~88 MB (~25 MB viewer)",
            "training_data": image_data,
            "current_score": " · ".join(score_parts) if score_parts else "Awaiting score",
            "eventual_target": image_target,
            "updated_sec_ago": img_v4["updated_sec_ago"],
            "is_custom": True,
        }
    elif img_v3:
        m = img_v3["metrics"]
        k24 = m.get("kodak24") or {}
        u24 = m.get("ui_docs") or {}
        score_parts = []
        if "rans_bpp" in k24:
            score_parts.append(f"Photos {k24['rans_bpp']:.3f} bits per pixel")
        if "cvvdp_jod_zoom" in k24:
            score_parts.append(f"Zoom quality {k24['cvvdp_jod_zoom']:.2f}/10")
        if "rans_bpp" in u24:
            score_parts.append(f"Screens {u24['rans_bpp']:.3f} bits per pixel")
        ep_num = m.get("epoch")
        img_tot = _total_passes(("R2-IMG", "2C"), 38)
        ep_label = f"Pass {ep_num}/{img_tot}" if ep_num is not None else "Latest checkpoint"
        s2_tag = "Qwen4 Vision" if str(m.get("s2_backend", "")).lower() == "qwen4" else "Vision Guide"
        img_active = {
            "name": f"Dual-System Neural Image Model ({s2_tag})",
            "serving_now": f"Dual-System Image v3 ({s2_tag}) · {ep_label} (omni_image_v3_dual.pt)",
            "status_badge": "FINAL DUAL-SYSTEM" if img_v3_done else f"TRAINING V3 · {_stage_prog('R2-IMG', '2C') or 'RUNNING'}",
            "active_summary": "A Dec-2026 Qwen4 vision guide spots fine text, faces, and edges during compression; viewers never load it.",
            "current_size": f"{img_v3['size_mb']} MB",
            "final_size": "~410 MB",
            "training_data": image_data,
            "current_score": " · ".join(score_parts) if score_parts else "Awaiting score",
            "eventual_target": image_target,
            "updated_sec_ago": img_v3["updated_sec_ago"],
            "is_custom": True,
        }
    elif img_v2_14 or img_v2_30:
        cur = img_v2_14 or img_v2_30
        assert cur is not None
        m = cur["metrics"]
        score_parts = []
        if "prior_rans_bpp" in m:
            score_parts.append(f"{m['prior_rans_bpp']:.3f} bits per pixel")
        if "lpips" in m:
            score_parts.append(f"Visual difference {m['lpips']:.3f}")
        img_active = {
            "name": "Unified Neural Image Model (Version 3 Dual-System Training)",
            "serving_now": f"Neural Image v2 ({cur['file']})",
            "status_badge": f"TRAINING V3 · {_stage_prog('2C') or 'STARTING'}" if img_v3_running else "V2 BASE · V3 QUEUED",
            "active_summary": "Image v2 serves files while v3 is in development.",
            "current_size": f"{cur['size_mb']} MB",
            "final_size": "~410 MB",
            "training_data": image_data,
            "current_score": " · ".join(score_parts) if score_parts else "Awaiting score",
            "eventual_target": image_target,
            "updated_sec_ago": cur["updated_sec_ago"],
            "is_custom": True,
        }
    elif img_p14 or img_p30:
        cur = img_p14 or img_p30
        assert cur is not None
        m = cur["metrics"]
        score_parts = []
        if "savings_pct" in m:
            score_parts.append(f"{m['savings_pct']}% smaller without quality loss")
        if "prior_rans_bpp" in m:
            score_parts.append(f"{m['prior_rans_bpp']:.3f} bits per pixel")
        img_active = {
            "name": "Neural Image Base + Trained Probability Model",
            "serving_now": f"Image Base + Probability Model ({cur['file']})",
            "status_badge": f"TRAINING V3 · {_stage_prog('2C') or 'RUNNING'}" if img_v3_running else "BASE · V3 QUEUED",
            "active_summary": "The base image model uses a second model to reduce file size without quality loss.",
            "current_size": f"{363 + cur['size_mb']:.1f} MB",
            "final_size": "~410 MB",
            "training_data": image_data,
            "current_score": " · ".join(score_parts) if score_parts else "Awaiting score",
            "eventual_target": image_target,
            "updated_sec_ago": cur["updated_sec_ago"],
            "is_custom": True,
        }
    else:
        img_active = {
            "name": "Unified Neural Image Base (Compact + High Detail)",
            "serving_now": "Neural Image Base",
            "status_badge": "BASE MODEL · SCALING QUEUED",
            "active_summary": "The base image model preserves wide color and transparency.",
            "current_size": "363 MB per model",
            "final_size": "~387 MB per model",
            "training_data": "50,000+ photos, screenshots, documents, charts and artworks",
            "current_score": "Baseline ~0.14–0.30 bits per pixel · Visual difference ~0.017",
            "eventual_target": "0.10–0.21 bits per pixel · Visual difference ≤ 0.018",
            "updated_sec_ago": None,
            "is_custom": False,
        }

    # 2. AUDIO modality (Strict 99%-indistinguishable clarity guard + Stage 1C 40k scaling status)
    from omnicodec.codecs.audio import _find_audio_v2_checkpoint

    aud_v2_live = _find_audio_v2_checkpoint()
    aud_v2 = _ckpt_meta(aud_v2_live) if aud_v2_live is not None else None
    aud_pr = _ckpt_meta(mdir / "omni_audio_prior_dac44k.pt")
    aud_1c_done = _stage_done("R2-AUD", "1C")
    if aud_v2:
        m = aud_v2["metrics"]
        score_parts = []
        if "real_rans_kbps" in m:
            score_parts.append(f"{m['real_rans_kbps']:.1f} kilobits/sec mono")
        if "log_spec_l1" in m:
            score_parts.append(f"Sound error {m['log_spec_l1']:.3f}")
        if "si_sdr_db" in m:
            score_parts.append(f"Clarity {m['si_sdr_db']:.1f} decibels")
        aud_ep = m.get("epoch")
        aud_tot = _total_passes(("R2-AUD", "1C"), 24)
        aud_ep_label = f"Pass {aud_ep}/{aud_tot}" if aud_ep is not None else "Latest checkpoint"
        aud_active = {
            "name": "End-to-End Studio Neural Audio (44.1 kHz Stereo)",
            "serving_now": f"Studio Neural Audio v3 · {aud_ep_label} ({aud_v2['file']})",
            "status_badge": "FINAL END-TO-END" if aud_1c_done else f"TRAINING · {_stage_prog('R2-AUD', '1C') or 'RUNNING'}",
            "active_summary": "The audio model compresses stereo sound at 44.1 kHz.",
            "current_size": f"{aud_v2['size_mb']} MB",
            "final_size": "~186 MB",
            "training_data": audio_data,
            "current_score": " · ".join(score_parts) if score_parts else "Awaiting score",
            "eventual_target": audio_target,
            "updated_sec_ago": aud_v2["updated_sec_ago"],
            "is_custom": True,
        }
    elif aud_pr:
        aud_active = {
            "name": "Studio Neural Audio + Lossless Probability Model",
            "serving_now": "Studio Audio + Lossless Coder (omni_audio_prior_dac44k.pt)",
            "status_badge": f"TRAINING · {_stage_prog('1C') or 'RUNNING'}" if not aud_1c_done else "FINAL END-TO-END",
            "active_summary": "Studio audio uses an extra lossless compression step.",
            "current_size": f"{153 + aud_pr['size_mb']:.1f} MB",
            "final_size": "~186 MB",
            "training_data": audio_data,
            "current_score": "Clarity 13.9 decibels · 31.5% smaller",
            "eventual_target": audio_target,
            "updated_sec_ago": aud_pr["updated_sec_ago"],
            "is_custom": True,
        }
    else:
        aud_active = {
            "name": "Studio Neural Audio Base (44.1 kHz Stereo)",
            "serving_now": "Studio Audio Base · 44.1 kHz",
            "status_badge": f"TRAINING · {_stage_prog('1C') or 'QUEUED'}",
            "active_summary": "The base audio model preserves separate stereo channels.",
            "current_size": "153 MB",
            "final_size": "~186 MB",
            "training_data": audio_data,
            "current_score": "Baseline clarity 13.9 decibels · ~16 kilobits/sec mono · ~28 stereo",
            "eventual_target": audio_target,
            "updated_sec_ago": None,
            "is_custom": False,
        }

    # 3. VIDEO modality (Microsoft CVPR 2026 DCVC-UF HT-L 120.5M 8-Frame Neural Video + Shared Image Keyframes & Audio!)
    vid_uf = _ckpt_meta(mdir / "omni_video_dcvc_uf.pt")
    vid_3_done = _stage_done("R2-VID", "3")
    if vid_uf:
        m = vid_uf["metrics"]
        vid_ep = m.get("epoch")
        is_htl = str(m.get("model_structure", "")).lower() == "htl" or float(vid_uf["size_mb"]) > 200.0
        vid_tot = _total_passes(("R2-VID", "3"), 32 if is_htl else 48)
        vid_ep_label = f"Pass {vid_ep}/{vid_tot}" if vid_ep is not None else "Pass 0"
        vid_arch = "HT-L (120.5M)" if is_htl else "HT-S (81M)"
        score_parts = []
        if "val_bpp" in m:
            score_parts.append(f"Motion frames {m['val_bpp']:.4f} bits per pixel")
        if "val_psnr_db" in m:
            score_parts.append(f"Pixel accuracy {m['val_psnr_db']:.1f} decibels")
        if "val_min_frame_psnr_db" in m:
            score_parts.append(f"Paused-frame floor {m['val_min_frame_psnr_db']:.1f} decibels")
        if "val_cvvdp_jod" in m:
            score_parts.append(f"Video quality {m['val_cvvdp_jod']:.2f}/10")
        vid_badge = "FINAL END-TO-END" if vid_3_done else (
            f"FINE-TUNING · {_stage_prog('R2-VID', '3') or 'READY · FINE-TUNE QUEUED'}"
        )
        vid_active = {
            "name": f"8-Frame Neural Video {vid_arch} + Shared Image & Audio",
            "serving_now": f"8-Frame Neural Video {vid_arch} · {vid_ep_label} (omni_video_dcvc_uf.pt)",
            "status_badge": vid_badge,
            "active_summary": "Microsoft's top 8-frame neural video model with equal paused-frame sharpness and zero-drift cross-device decoding.",
            "current_size": f"{vid_uf['size_mb']} MB",
            "final_size": "~241 MB" if is_htl else "~162 MB",
            "training_data": video_data,
            "current_score": " · ".join(score_parts) if score_parts else "Awaiting score",
            "eventual_target": video_target,
            "updated_sec_ago": vid_uf["updated_sec_ago"],
            "is_custom": True,
        }
    else:
        vid_active = {
            "name": "Unified Video + Shared Neural Audio (Pretrained 81M Neural Video Queued)",
            "serving_now": "System AV1 + Neural Audio",
            "status_badge": f"FINE-TUNE QUEUED · {_stage_prog('3') or 'NEXT ON GPU #2'}",
            "active_summary": "The system video encoder uses the studio audio model.",
            "current_size": "System encoder",
            "final_size": "~162 MB",
            "training_data": video_data,
            "current_score": "Awaiting score",
            "eventual_target": video_target,
            "updated_sec_ago": None,
            "is_custom": False,
        }

    return {
        "dev_panel": dev_panel,
        "device": str(get_device()),
        "models": {
            "image": img_active,
            "audio": aud_active,
            "video": vid_active,
        },
        "training": training,
    }


@app.post("/api/internal/training_status")
async def api_update_training_status(payload: dict[str, Any]) -> dict[str, str]:
    """Update live Colab training status telemetry atomically (used by local sync daemon over SSH tunnel)."""
    mdir = Path("models")
    mdir.mkdir(parents=True, exist_ok=True)
    tmp = mdir / "training_status.json.tmp"
    dst = mdir / "training_status.json"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(dst)
    return {"status": "ok"}


@app.post("/api/internal/sync_checkpoint")
async def api_sync_checkpoint(file: UploadFile = File(...), filename: str = Form(...)) -> dict[str, Any]:
    """Atomically hot-sync a trained OmniCodec checkpoint into models/ over the SSH tunnel."""
    name = Path(filename).name
    allowed = name.startswith("omni_") and (name.endswith(".pt") or name.endswith(".metrics.json"))
    if not allowed:
        raise HTTPException(status_code=400, detail=f"Disallowed checkpoint filename: {name}")
    mdir = Path("models")
    mdir.mkdir(parents=True, exist_ok=True)
    tmp = mdir / f"{name}.tmp"
    dst = mdir / name
    total = 0
    with tmp.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    tmp.replace(dst)
    # Clear image/audio model caches cleanly so freshly synced v2 weights take effect on next drop!
    try:
        from omnicodec.codecs.image_photo import _load_msillm
        _load_msillm.cache_clear()
    except Exception:
        pass
    try:
        from omnicodec.codecs.audio import _load_dac_44khz
        _load_dac_44khz.cache_clear()
    except Exception:
        pass
    return {"status": "ok", "filename": name, "bytes": total}


@app.post("/api/compress")
async def api_compress(
    request: Request,
    file: UploadFile = File(...),
    quality: int = Form(50),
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

    try:
        if _run_gpu_compress_request is not None:
            comp, pre_dec_s = await run_in_threadpool(
                _run_gpu_compress_request,
                dict(request.headers),
                job_dir,
                in_path,
                omni_path,
                quality,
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
                quality=quality,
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


def _launch_async_compress_job(
    job_id: str,
    job_dir: Path,
    in_path: Path,
    omni_path: Path,
    filename_saved: str,
    total_written: int,
    quality: int,
    target_kb: float | None,
    route: str,
    engine: str,
    prompt: str,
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
                pw, ph = _probe_im.size
                img_wh = (pw, ph)
                if min(pw, ph) < 64:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Image is too small ({pw}×{ph} pixels). Minimum size for .omni compression is 64×64 pixels.",
                    )
    except HTTPException:
        raise
    except Exception:
        pass

    est_seconds = _estimate_compress_seconds(in_path, total_written, img_wh=img_wh)
    route_override = None if route.lower() in {"", "auto"} else route
    _ASYNC_JOBS[job_id] = {
        "status": "running",
        "pct": 0.0,
        "has_exact_pct": False,
        "estimated_seconds": est_seconds,
        "message": "Compressing on cloud GPU…",
        "started_at": time.time(),
        "result": None,
        "error": None,
    }

    def _worker() -> None:
        def _cb(pct: float, msg: str) -> None:
            j = _ASYNC_JOBS.get(job_id)
            if j is not None:
                j["pct"] = max(0.0, min(99.0, float(pct)))
                j["has_exact_pct"] = True
                j["message"] = msg

        set_audio_progress_callback(_cb)
        set_video_progress_callback(_cb)
        try:
            with _pause_background_training():
                comp = compress_file(
                    input_path=in_path,
                    output_path=omni_path,
                    quality=quality,
                    target_kb=target_kb if (target_kb and target_kb > 0) else None,
                    route_override=route_override,
                    photo_engine=engine,
                    prompt=prompt,
                )
            payload: dict[str, Any] = {
                "job_id": job_id,
                "filename": filename_saved,
                "omni_filename": omni_path.name,
                "download_url": f"/api/files/{job_id}/{urllib.parse.quote(omni_path.name, safe='')}",
                "media_type": comp.media_type,
                "route": comp.route.name,
                "router_reason": comp.router_reason,
                "original_bytes": comp.original_bytes,
                "omni_bytes": comp.omni_bytes,
                "compression_ratio": comp.compression_ratio,
                "encode_seconds": comp.encode_seconds,
                "layer_breakdown": comp.layer_breakdown,
                "extra": comp.extra,
                "preview_ready": False,
            }
            (job_dir / "meta.json").write_text(
                json.dumps({"in_name": in_path.name, "omni_name": omni_path.name, "payload": payload}),
                encoding="utf-8",
            )
            _ASYNC_JOBS[job_id].update({"status": "done", "pct": 100.0, "message": "Done", "result": payload})
        except Exception as exc:
            _ASYNC_JOBS[job_id].update({"status": "error", "error": str(exc)})
        finally:
            set_audio_progress_callback(None)
            set_video_progress_callback(None)

    threading.Thread(target=_worker, daemon=True).start()
    return JSONResponse({"job_id": job_id, "status": "running", "estimated_seconds": est_seconds})


@app.post("/api/internal/chunk_upload/{upload_id}")
async def api_internal_chunk_upload(upload_id: str, request: Request, offset: int = 0) -> JSONResponse:
    """Receive one parallel raw-byte upload chunk at exact byte offset (enables full-line multi-stream uploads)."""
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
async def api_internal_compress_uploaded(payload: dict[str, Any]) -> JSONResponse:
    """Start async compression immediately on a file assembled via parallel /api/internal/chunk_upload."""
    if os.environ.get("SPACE_ID"):
        raise HTTPException(status_code=404, detail="Not available on ZeroGPU")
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
        quality=int(payload.get("quality", 16)),
        target_kb=float(payload["target_kb"]) if payload.get("target_kb") not in (None, "") else None,
        route=str(payload.get("route", "auto")),
        engine=str(payload.get("engine", "auto")),
        prompt=str(payload.get("prompt", "")),
    )


@app.post("/api/compress_async")
async def api_compress_async(
    file: UploadFile = File(...),
    quality: int = Form(50),
    target_kb: float | None = Form(None),
    route: str = Form("auto"),
    engine: str = Form("auto"),
    prompt: str = Form(""),
) -> JSONResponse:
    """Non-blocking Stage 1 compression: returns job_id immediately after upload so multi-hour files never hit HTTP timeouts!"""
    if os.environ.get("SPACE_ID"):
        raise HTTPException(status_code=404, detail="Use /api/compress on ZeroGPU")

    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    job_id = uuid.uuid4().hex[:12]
    job_dir = SESSION_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename).suffix.lower() or ".bin"
    in_path = job_dir / f"input{ext}"
    omni_path = job_dir / f"{Path(file.filename).stem}.omni"

    total_written = 0
    with in_path.open("wb") as out_f:
        while chunk := await file.read(1024 * 1024):
            out_f.write(chunk)
            total_written += len(chunk)

    return _launch_async_compress_job(
        job_id=job_id,
        job_dir=job_dir,
        in_path=in_path,
        omni_path=omni_path,
        filename_saved=file.filename,
        total_written=total_written,
        quality=quality,
        target_kb=target_kb,
        route=route,
        engine=engine,
        prompt=prompt,
    )


@app.get("/api/job/{job_id}")
def api_job_status(job_id: str) -> JSONResponse:
    safe_job = Path(job_id).name
    st = _ASYNC_JOBS.get(safe_job)
    if st is None:
        raise HTTPException(status_code=404, detail="Compression job not found or server restarted")
    elapsed = round(max(0.0, time.time() - float(st.get("started_at", time.time()))), 1)
    return JSONResponse({
        "job_id": safe_job,
        "status": st["status"],
        "pct": st["pct"],
        "has_exact_pct": bool(st.get("has_exact_pct", False)),
        "estimated_seconds": float(st.get("estimated_seconds", 4.0)),
        "message": st["message"],
        "elapsed_seconds": elapsed,
        "result": st["result"],
        "error": st["error"],
    })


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
    full_payload = await _build_inspection_payload(safe_job, job_dir, in_path, omni_path, payload, req_headers=dict(request.headers))
    return JSONResponse(full_payload)


@app.post("/api/inspect_async/{job_id}")
async def api_inspect_async(job_id: str, request: Request) -> JSONResponse:
    """Non-blocking Stage 2 preview/decode so long 4K videos never hit Cloudflare's 100s HTTP 524 timeout!"""
    if os.environ.get("SPACE_ID"):
        raise HTTPException(status_code=404, detail="Use /api/inspect on ZeroGPU")
    safe_job = Path(job_id).name
    job_dir = SESSION_DIR / safe_job
    meta_path = job_dir / "meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Compression session not found or expired")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    in_path = job_dir / meta["in_name"]
    omni_path = job_dir / meta["omni_name"]
    payload = dict(meta["payload"])
    req_headers = dict(request.headers)

    insp_id = f"insp_{safe_job}_{uuid.uuid4().hex[:6]}"
    est_s = max(2.0, float(payload.get("encode_seconds", 4.0)) * 0.75)
    _ASYNC_JOBS[insp_id] = {
        "status": "running",
        "pct": 0.0,
        "has_exact_pct": False,
        "estimated_seconds": est_s,
        "message": "Restoring preview…",
        "started_at": time.time(),
        "result": None,
        "error": None,
    }

    async def _run() -> None:
        from omnicodec.codecs.video import set_video_progress_callback

        def _dec_cb(pct: float, msg: str) -> None:
            j = _ASYNC_JOBS.get(insp_id)
            if j is not None:
                j["pct"] = max(0.0, min(99.0, float(pct)))
                j["has_exact_pct"] = True
                j["message"] = msg

        try:
            def _sync_wrapper() -> dict[str, Any]:
                set_video_progress_callback(_dec_cb)
                try:
                    import asyncio as _a
                    with _pause_background_training():
                        return _a.run(_build_inspection_payload(safe_job, job_dir, in_path, omni_path, payload, req_headers=req_headers))
                finally:
                    set_video_progress_callback(None)

            full_payload = await run_in_threadpool(_sync_wrapper)
            _ASYNC_JOBS[insp_id].update({"status": "done", "pct": 100.0, "message": "Done", "result": full_payload})
        except Exception as exc:
            _ASYNC_JOBS[insp_id].update({"status": "error", "error": str(exc)})

    import asyncio as _asyncio

    _asyncio.create_task(_run())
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
    orig_raw = ImageOps.exif_transpose(Image.open(in_path))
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
        dec_img = bg

    # Always serve 100% BIT-EXACT LOSSLESS PNG previews (never pass Original or .omni through a lossy codec!).
    use_alpha_png = bool(has_alpha and orig_raw.mode in {"RGBA", "LA", "P"} and dec_raw.mode == "RGBA")
    orig_preview_path = job_dir / "original_view.png"
    dec_preview_path = job_dir / "decoded_view.png"
    orig_icc = orig_img.info.get("icc_profile") or orig_raw.info.get("icc_profile")
    dec_icc = dec_raw.info.get("icc_profile")

    def _save_previews() -> None:
        o_kw: dict[str, Any] = {"compress_level": 1}
        d_kw: dict[str, Any] = {"compress_level": 1}
        if orig_icc:
            o_kw["icc_profile"] = orig_icc
        if dec_icc:
            d_kw["icc_profile"] = dec_icc
        if use_alpha_png:
            orig_raw.convert("RGBA").save(orig_preview_path, format="PNG", **o_kw)
            dec_raw.save(dec_preview_path, format="PNG", **d_kw)
        else:
            orig_img.save(orig_preview_path, format="PNG", **o_kw)
            dec_img.save(dec_preview_path, format="PNG", **d_kw)

    def _make_jpeg():
        img_j, b_j, q_j = make_standard_default_baseline(orig_img, fmt="JPEG")
        p_j = job_dir / "matched_jpeg.jpg"
        p_j.write_bytes(b_j)
        return img_j, b_j, q_j, p_j.name

    def _make_alt():
        fmt_a = "AVIF" if orig_img.width * orig_img.height <= 2_500_000 else "WEBP"
        img_a, b_a, q_a = make_standard_default_baseline(orig_img, fmt=fmt_a)
        ext_a = "avif" if fmt_a == "AVIF" else "webp"
        p_a = job_dir / f"matched_alt.{ext_a}"
        p_a.write_bytes(b_a)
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
    preview_only = full_dur_s > 65.0
    decoded_path = job_dir / "decoded.wav"
    if decoded_path.exists() and decoded_path.stat().st_size > 0 and payload.get("decode_seconds") is not None:
        est_wav, sr = load_audio_file(decoded_path, target_sr=None, preserve_stereo=True)
        dec_s = float(payload["decode_seconds"])
    else:
        est_wav, sr = decode_audio_container(cont, max_seconds=60.0 if preview_only else None)
        save_audio_file(decoded_path, est_wav, sr)
        dec_s = round(time.perf_counter() - t_d0, 3)
    ref_wav, _ = load_audio_file(
        in_path, target_sr=sr, preserve_stereo=True, max_seconds=60.0 if preview_only else None
    )
    orig_preview_path = job_dir / "original_preview.wav"
    save_audio_file(orig_preview_path, ref_wav, sr)
    a_metrics = compute_audio_metrics(ref_wav, est_wav, sr, omni_bytes, original_bytes)
    if full_dur_s > 0.1:
        ch = int(cont.header.channels or 1)
        raw_wav_full = int(round(full_dur_s * sr)) * 2 * ch
        a_metrics["duration_s"] = round(full_dur_s, 2)
        a_metrics["bitrate_kbps"] = round((omni_bytes * 8.0) / (full_dur_s * 1000.0), 2)
        a_metrics["ratio_vs_wav"] = round(raw_wav_full / max(1, omni_bytes), 2)
        a_metrics["preview_capped_60s"] = preview_only
    return {
        "preview_ready": True,
        "decode_seconds": dec_s,
        "original_media_url": f"/api/files/{job_id}/original_preview.wav",
        "decoded_media_url": f"/api/files/{job_id}/decoded.wav",
        "metrics": {"omni": a_metrics},
        "preview_capped_60s": preview_only,
    }


async def _build_inspection_payload(
    job_id: str,
    job_dir: Path,
    in_path: Path,
    omni_path: Path,
    payload: dict[str, Any],
    req_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    media_type = payload["media_type"]

    if media_type == "image":
        fn = _run_gpu_inspect_image or _inspect_image_sync
        payload.update(await run_in_threadpool(fn, job_id, job_dir, in_path, omni_path, payload))

    elif media_type == "audio":
        fn = _run_gpu_inspect_audio or _inspect_audio_sync
        payload.update(await run_in_threadpool(fn, job_id, job_dir, in_path, omni_path, payload))

    elif media_type == "video":
        decoded_path = job_dir / "decoded.mp4"
        if decoded_path.exists() and decoded_path.stat().st_size > 0 and payload.get("decode_seconds") is not None:
            vid_dec_s = float(payload["decode_seconds"])
        elif _run_gpu_decompress_request is not None:
            t0 = time.perf_counter()
            ret = await run_in_threadpool(_run_gpu_decompress_request, req_headers or {}, omni_path, decoded_path, 1.0)
            vid_dec_s = float(ret) if isinstance(ret, (int, float)) else round(time.perf_counter() - t0, 3)
        else:
            dec = await run_in_threadpool(_run_gpu_decompress, omni_path, decoded_path)
            vid_dec_s = dec.decode_seconds
        orig_media_name = in_path.name
        if in_path.suffix.lower() == ".gif":
            # Browser <video> elements cannot play .gif — transcode original GIF losslessly to H.264 preview
            import subprocess

            orig_mp4 = job_dir / "original_preview.mp4"
            try:
                await run_in_threadpool(
                    subprocess.run,
                    [
                        "ffmpeg", "-y", "-v", "error", "-i", str(in_path),
                        "-movflags", "faststart", "-pix_fmt", "yuv420p",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:v", "libx264", "-crf", "14", str(orig_mp4),
                    ],
                    check=True,
                )
                if orig_mp4.exists() and orig_mp4.stat().st_size > 0:
                    orig_media_name = orig_mp4.name
            except Exception:
                pass
        payload.update(
            {
                "preview_ready": True,
                "decode_seconds": vid_dec_s,
                "original_media_url": f"/api/files/{job_id}/{urllib.parse.quote(orig_media_name, safe='')}",
                "decoded_media_url": f"/api/files/{job_id}/{decoded_path.name}",
            }
        )

    return payload


@app.post("/api/decompress_async")
async def api_decompress_async(file: UploadFile = File(...), scale: float = Form(1.0)) -> JSONResponse:
    """Non-blocking .omni restore so large 4K .omni videos never hit Cloudflare's 100s HTTP 524 timeout!"""
    if os.environ.get("SPACE_ID"):
        raise HTTPException(status_code=404, detail="Use /api/decompress on ZeroGPU")
    import threading
    from omnicodec.codecs.video import set_video_progress_callback

    job_id = f"dec_{uuid.uuid4().hex[:10]}"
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
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid .omni file: {exc}") from exc

    media_type = str(info.get("media_type", "image"))
    ext = {"image": ".png", "audio": ".wav", "video": ".mp4"}.get(media_type, ".bin")
    dur_s = float(info.get("duration_ms", 0) or 0) / 1000.0
    if media_type == "video":
        est_s = round(max(3.5, 2.5 + (dur_s * 0.34 if dur_s > 0 else 20.0)), 1)
    elif media_type == "audio":
        est_s = round(max(2.0, 1.5 + (dur_s * 0.06 if dur_s > 0 else 2.5)), 1)
    else:
        est_s = 2.5
    _ASYNC_JOBS[job_id] = {
        "status": "running",
        "pct": 2.0,
        "has_exact_pct": False,
        "estimated_seconds": est_s,
        "message": "Restoring…",
        "started_at": time.time(),
        "result": None,
        "error": None,
    }

    def _worker() -> None:
        def _cb(pct: float, msg: str) -> None:
            j = _ASYNC_JOBS.get(job_id)
            if j is not None:
                j["pct"] = max(0.0, min(99.0, float(pct)))
                j["has_exact_pct"] = True
                j["message"] = msg

        set_video_progress_callback(_cb)
        try:
            t0 = time.perf_counter()
            out_name = f"decoded{ext}"
            out_path = job_dir / out_name
            with _pause_background_training():
                _run_gpu_decompress(omni_path, out_path, scale=safe_scale)
            dt = round(time.perf_counter() - t0, 3)
            _ASYNC_JOBS[job_id].update({
                "status": "done",
                "pct": 100.0,
                "message": "Done",
                "result": {
                    "job_id": job_id,
                    "media_type": media_type,
                    "route": str(info.get("route", "")),
                    "ext": ext.lstrip("."),
                    "filename": f"{stem}{ext}",
                    "restored_bytes": out_path.stat().st_size,
                    "restore_seconds": dt,
                    "media_url": f"/api/files/{job_id}/{out_name}",
                    "download_url": f"/api/files/{job_id}/{out_name}?download=true",
                },
            })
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
        if _run_gpu_decompress_request is not None:
            await run_in_threadpool(_run_gpu_decompress_request, dict(request.headers), omni_path, out_path, safe_scale)
        else:
            await run_in_threadpool(_run_gpu_decompress, omni_path, out_path, scale=safe_scale)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Decompression failed: {exc}") from exc
    return FileResponse(
        out_path,
        filename=f"{stem}{ext}",
        media_type=mime,
        headers={"X-Omni-Route": str(info.get("route", "")), "Access-Control-Expose-Headers": "X-Omni-Route"},
    )


@app.get("/api/files/{job_id}/{filename}")
def get_session_file(job_id: str, filename: str, download: bool = False) -> FileResponse:
    # Prevent path traversal strictly
    safe_job = Path(job_id).name
    safe_name = Path(filename).name
    target = SESSION_DIR / safe_job / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    # Never send Content-Disposition: attachment on inline audio/video/image previews (breaks Safari <audio>!)
    if download or target.suffix.lower() in {".omni", ".svg"}:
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
    """Live chunked audio streaming (<0.2s start) — decodes and streams PCM16 WAV chunks sequentially."""
    import numpy as np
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
            for pcm, _ in iter_decode_audio_chunks(container, start_sec=start_s, chunk_sec=max(1.0, min(15.0, float(chunk_sec)))):
                arr = np.clip(pcm, -1.0, 1.0)
                if ch == 2 and arr.ndim == 1:
                    arr = np.stack([arr, arr], axis=1)
                elif ch == 1 and arr.ndim == 2:
                    arr = arr.mean(axis=1)
                pcm16 = (arr * 32767.0).round().astype("<i2")
                yield pcm16.tobytes()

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
            with _pause_background_training():
                return decode_video_gop_segment(container, int(gop_idx), seg_path, fmt=fmt, include_audio=True)

        try:
            await run_in_threadpool(_decode_one)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"GOP stream decode failed: {exc}") from exc

    mime = "video/mp2t" if fmt == "ts" else "video/mp4"
    return FileResponse(seg_path, media_type=mime, headers={"Cache-Control": "public, max-age=3600"})
