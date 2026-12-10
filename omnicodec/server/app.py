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
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image, ImageOps

from omnicodec import __version__
from omnicodec.codecs.audio import load_audio_file
from omnicodec.engine import compress_file, decompress_file, inspect_file, make_matched_size_baseline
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


def _img_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "device": str(get_device()),
    }


@app.post("/api/compress")
async def api_compress(
    file: UploadFile = File(...),
    quality: int = Form(50),
    target_kb: float | None = Form(None),
    route: str = Form("auto"),
    engine: str = Form("auto"),
    prompt: str = Form(""),
) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    job_id = uuid.uuid4().hex[:12]
    job_dir = SESSION_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename).suffix.lower() or ".bin"
    in_path = job_dir / f"input{ext}"
    omni_path = job_dir / f"{Path(file.filename).stem}.omni"

    raw_bytes = await file.read()
    in_path.write_bytes(raw_bytes)

    route_override = None if route.lower() in {"", "auto"} else route

    try:
        comp = compress_file(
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
        "download_url": f"/api/files/{job_id}/{omni_path.name}",
        "media_type": comp.media_type,
        "route": comp.route.name,
        "router_reason": comp.router_reason,
        "original_bytes": comp.original_bytes,
        "omni_bytes": comp.omni_bytes,
        "compression_ratio": comp.compression_ratio,
        "encode_seconds": comp.encode_seconds,
        "layer_breakdown": comp.layer_breakdown,
        "extra": comp.extra,
    }

    if comp.media_type == "image":
        from concurrent.futures import ThreadPoolExecutor

        decoded_path = job_dir / "decoded.png"
        dec = decompress_file(omni_path, decoded_path)
        orig_img = ImageOps.exif_transpose(Image.open(in_path)).convert("RGB")
        dec_img = Image.open(decoded_path).convert("RGB")

        # Fast preview URLs (serve original directly if browser-native & upright; fast PNG/WebP for decoded)
        orig_preview_path = job_dir / "original_view.png"
        dec_preview_path = job_dir / "decoded_view.png"

        def _save_previews() -> None:
            orig_img.save(orig_preview_path, format="PNG", compress_level=1)
            dec_img.save(dec_preview_path, format="PNG", compress_level=1)

        def _make_jpeg():
            img_j, b_j, q_j = make_matched_size_baseline(orig_img, comp.omni_bytes, fmt="JPEG")
            p_j = job_dir / "matched_jpeg.jpg"
            p_j.write_bytes(b_j)
            return img_j, b_j, q_j, p_j.name

        def _make_alt():
            fmt_a = "AVIF" if orig_img.width * orig_img.height <= 2_500_000 else "WEBP"
            img_a, b_a, q_a = make_matched_size_baseline(orig_img, comp.omni_bytes, fmt=fmt_a)
            p_a = job_dir / "matched_alt.webp"
            img_a.save(p_a, format="WEBP", quality=92, method=0)
            return fmt_a, img_a, b_a, q_a, p_a.name

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_prev = pool.submit(_save_previews)
            f_jpeg = pool.submit(_make_jpeg)
            f_alt = pool.submit(_make_alt)
            f_prev.result()
            jpeg_img, jpeg_bytes, jpeg_q, jpeg_name = f_jpeg.result()
            alt_fmt, avif_img, avif_bytes, avif_q, alt_name = f_alt.result()

        svg_url = None
        if comp.route.name == "IMAGE_VECTOR":
            svg_path = job_dir / f"{Path(file.filename).stem}.svg"
            decompress_file(omni_path, svg_path)
            svg_url = f"/api/files/{job_id}/{svg_path.name}"

        metrics_omni = evaluate_image_pair(orig_img, dec_img, comp.omni_bytes, comp.original_bytes)
        metrics_jpeg = evaluate_image_pair(orig_img, jpeg_img, len(jpeg_bytes), comp.original_bytes)
        metrics_avif = evaluate_image_pair(orig_img, avif_img, len(avif_bytes), comp.original_bytes)

        payload.update(
            {
                "decode_seconds": dec.decode_seconds,
                "width": orig_img.width,
                "height": orig_img.height,
                "svg_download_url": svg_url,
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
        )

    elif comp.media_type == "audio":
        decoded_path = job_dir / "decoded.wav"
        dec = decompress_file(omni_path, decoded_path)
        ref_wav, sr = load_audio_file(in_path, target_sr=int(dec.extra.get("sample_rate", 24000)))
        est_wav, _ = load_audio_file(decoded_path, target_sr=sr)
        a_metrics = compute_audio_metrics(ref_wav, est_wav, sr, comp.omni_bytes, comp.original_bytes)
        payload.update(
            {
                "decode_seconds": dec.decode_seconds,
                "original_media_url": f"/api/files/{job_id}/{in_path.name}",
                "decoded_media_url": f"/api/files/{job_id}/{decoded_path.name}",
                "metrics": {"omni": a_metrics},
            }
        )

    elif comp.media_type == "video":
        decoded_path = job_dir / "decoded.mp4"
        dec = decompress_file(omni_path, decoded_path)
        payload.update(
            {
                "decode_seconds": dec.decode_seconds,
                "original_media_url": f"/api/files/{job_id}/{in_path.name}",
                "decoded_media_url": f"/api/files/{job_id}/{decoded_path.name}",
            }
        )

    return JSONResponse(payload)


@app.post("/api/decompress")
async def api_decompress(file: UploadFile = File(...), scale: float = Form(1.0)) -> FileResponse:
    job_id = uuid.uuid4().hex[:12]
    job_dir = SESSION_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    omni_path = job_dir / "upload.omni"
    omni_path.write_bytes(await file.read())
    try:
        info = inspect_file(omni_path)
        ext = {"image": ".png", "audio": ".wav", "video": ".mp4"}.get(info["media_type"], ".bin")
        mime = {"image": "image/png", "audio": "audio/wav", "video": "video/mp4"}.get(info["media_type"], "application/octet-stream")
        out_path = job_dir / f"decoded{ext}"
        decompress_file(omni_path, out_path, scale=scale)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Decompression failed: {exc}") from exc
    return FileResponse(
        out_path,
        filename=out_path.name,
        media_type=mime,
        headers={"X-Omni-Route": str(info.get("route", "")), "Access-Control-Expose-Headers": "X-Omni-Route"},
    )


@app.get("/api/files/{job_id}/{filename}")
def get_session_file(job_id: str, filename: str) -> FileResponse:
    # Prevent path traversal strictly
    safe_job = Path(job_id).name
    safe_name = Path(filename).name
    target = SESSION_DIR / safe_job / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(target, filename=safe_name)
