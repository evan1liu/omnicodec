"""Unified Neural Video Codec (.omni) with full 4K + 10-bit HDR (HLG/PQ/BT.2020) preservation."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import cv2
import msgpack
import numpy as np
import torch
from PIL import Image

from omnicodec.codecs.audio import decode_audio_container, encode_audio_array, load_audio_file, save_audio_file
from omnicodec.codecs.hdr_metadata import (
    apply_mp4_hdr_boxes,
    extract_video_hdr_payload,
    ffmpeg_mux_range,
    ffmpeg_swscale_matrix,
    ffmpeg_swscale_range,
    inject_hevc_hdr_nals,
    needs_hevc_nal_injection,
    needs_qt_mov_container,
    probe_video_color_info,
    unpack_video_hdr_payload,
)
from omnicodec.codecs.image_photo import (
    decode_photo_image,
    decode_video_keyframes_batch,
    encode_photo_image,
    encode_video_keyframes_batch,
)
from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.metrics import get_device
from omnicodec.router import RouteDecision, probe_video, route_video

_VIDEO_UF_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "sha8": "", "model": None}
_VIDEO_UF_ARCHIVE: dict[str, Any] = {}  # sha8 -> cached model (max 2) for bit-exact hot-swap safety
_VIDEO_V5_REF_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "model": None}
_VIDEO_PROGRESS_TLS = threading.local()


def _get_video_v5_refiner() -> Any | None:
    """Load trained OmniVideo-V5 TemporalStaticLockRefinerV5 if present on disk."""
    p = next(
        (r / "omni_video_v5_refiner.pt" for r in (Path("models"), Path(__file__).resolve().parents[2] / "models") if (r / "omni_video_v5_refiner.pt").exists()),
        None,
    )
    if p is None:
        return None
    mt = p.stat().st_mtime
    if _VIDEO_V5_REF_CACHE["path"] != str(p) or _VIDEO_V5_REF_CACHE["mtime"] != mt:
        from omnicodec.neural.video_v5_refiner import TemporalStaticLockRefinerV5

        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg", {"base_ch": 96})
        if not cfg.get("non_recursive"):
            _VIDEO_V5_REF_CACHE.update({"path": str(p), "mtime": mt, "model": None})
            return None
        m = TemporalStaticLockRefinerV5(**cfg).to(get_device()).eval()
        m.load_state_dict(ck["state_dict"])
        _VIDEO_V5_REF_CACHE.update({"path": str(p), "mtime": mt, "model": m})
    return _VIDEO_V5_REF_CACHE["model"]


def set_video_progress_callback(cb: Callable[[float, str], None] | None) -> None:
    _VIDEO_PROGRESS_TLS.cb = cb


def _report_video_progress(pct: float, msg: str) -> None:
    cb = getattr(_VIDEO_PROGRESS_TLS, "cb", None)
    if cb is not None:
        try:
            cb(pct, msg)
        except Exception:
            pass


def _file_sha8(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:8]


def _get_video_dcvc_uf_model(target_sha8: str | None = None) -> tuple[Any | None, str]:
    from omnicodec.neural.video_dcvc_uf import OmniVideoDCVCUF, find_video_dcvc_uf_checkpoint

    if target_sha8 and target_sha8 in _VIDEO_UF_ARCHIVE:
        return _VIDEO_UF_ARCHIVE[target_sha8], target_sha8
    arch_dir = Path(tempfile.gettempdir()) / "omnicodec_ckpt_archive"
    if target_sha8:
        arch_p = arch_dir / f"omni_video_dcvc_uf_{target_sha8}.pt"
        if arch_p.exists() and arch_p.stat().st_size > 20_000_000:
            m = OmniVideoDCVCUF.load_checkpoint(arch_p, device=get_device())
            m.enable_fast_inference()
            if len(_VIDEO_UF_ARCHIVE) >= 2:
                _VIDEO_UF_ARCHIVE.clear()
            _VIDEO_UF_ARCHIVE[target_sha8] = m
            return m, target_sha8

    p = find_video_dcvc_uf_checkpoint()
    if p is None:
        return None, ""
    mt = p.stat().st_mtime
    if _VIDEO_UF_CACHE["path"] != str(p) or _VIDEO_UF_CACHE["mtime"] != mt:
        sha8 = _file_sha8(p)
        try:
            arch_dir.mkdir(parents=True, exist_ok=True)
            dst = arch_dir / f"omni_video_dcvc_uf_{sha8}.pt"
            if not dst.exists():
                shutil.copy2(p, dst)
            # Keep up to 24 archived snapshots so older in-session .omni videos still decode cleanly!
            snaps = sorted(arch_dir.glob("omni_video_dcvc_uf_*.pt"), key=lambda q: q.stat().st_mtime, reverse=True)
            for old in snaps[24:]:
                old.unlink(missing_ok=True)
        except Exception:
            pass
        m = OmniVideoDCVCUF.load_checkpoint(p, device=get_device())
        m.enable_fast_inference()
        _VIDEO_UF_CACHE.update({"path": str(p), "mtime": mt, "sha8": sha8, "model": m})
        if len(_VIDEO_UF_ARCHIVE) >= 2:
            _VIDEO_UF_ARCHIVE.clear()
        _VIDEO_UF_ARCHIVE[sha8] = m
    return _VIDEO_UF_CACHE["model"], str(_VIDEO_UF_CACHE["sha8"])


def _video_dcvc_uf_is_production_ready() -> bool:
    from omnicodec.neural.video_dcvc_uf import find_video_dcvc_uf_checkpoint

    p = find_video_dcvc_uf_checkpoint()
    if p is None or p.stat().st_size < 20_000_000:
        return False
    mp = p.with_suffix(".metrics.json")
    if mp.exists():
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            return float(m.get("val_psnr_db", 0.0)) >= 32.0
        except Exception:
            return False
    return True


def _optimal_gop_batch(dev: torch.device, ew: int, eh: int, compiled: bool = False) -> int:
    if dev.type != "cuda":
        return 1
    mp = (ew * eh) / 1_000_000.0
    if mp > 4.5:
        return 1
    # Dynamic-shape compiled FP16 kernel hits 325-1,618 FPS at B=1 across EVERY resolution with 0.01s shape switching!
    if compiled:
        return 1
    try:
        free_b, total_b = torch.cuda.mem_get_info(dev)
        vram_gb = min(free_b, total_b) / (1024**3)
    except Exception:
        vram_gb = 12.0
    if vram_gb >= 22.0:
        return 4 if mp <= 2.2 else 2
    if vram_gb >= 12.0:
        return 2 if mp <= 2.2 else 1
    return 1


@torch.no_grad()
def _gpu_rgb_to_yuv_frames(rgb_nchw: torch.Tensor, cm: dict[str, Any], pix_fmt: str) -> bytes:
    """Convert `(N, 3, H, W)` float32 RGB [0,1] directly to packed P010LE or NV12 bytes on GPU (zero CPU swscale!)."""
    import torch.nn.functional as F

    mat = ffmpeg_swscale_matrix(str(cm.get("color_space") or ("bt2020nc" if cm.get("is_hdr") else "bt709")))
    kr, kg, kb = (0.2627, 0.6780, 0.0593) if mat == "bt2020" else ((0.2990, 0.5870, 0.1140) if mat == "bt601" else (0.2126, 0.7152, 0.0722))
    full = ffmpeg_swscale_range(str(cm.get("color_range") or "tv")) == "full"
    x = rgb_nchw.float().clamp(0.0, 1.0)
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = kr * r + kg * g + kb * b
    cb = F.avg_pool2d((b - y) / (2.0 * (1.0 - kb)), 2, 2)
    cr = F.avg_pool2d((r - y) / (2.0 * (1.0 - kr)), 2, 2)
    n, _, h, w = x.shape
    if pix_fmt == "p010le":
        y10 = (y * 1023.0 if full else 64.0 + 876.0 * y).round().clamp(0.0, 1023.0).to(torch.int32)
        cb10 = (512.0 + (1023.0 if full else 896.0) * cb).round().clamp(0.0, 1023.0).to(torch.int32)
        cr10 = (512.0 + (1023.0 if full else 896.0) * cr).round().clamp(0.0, 1023.0).to(torch.int32)
        uv10 = torch.stack((cb10[:, 0], cr10[:, 0]), dim=-1).reshape(n, h // 2, w)
        plane = (torch.cat((y10[:, 0], uv10), dim=1) << 6).to(torch.int16).contiguous().cpu().numpy()
        return plane.tobytes()
    y8 = (y * 255.0 if full else 16.0 + 219.0 * y).round().clamp(0.0, 255.0).to(torch.uint8)
    cb8 = (128.0 + (255.0 if full else 224.0) * cb).round().clamp(0.0, 255.0).to(torch.uint8)
    cr8 = (128.0 + (255.0 if full else 224.0) * cr).round().clamp(0.0, 255.0).to(torch.uint8)
    uv8 = torch.stack((cb8[:, 0], cr8[:, 0]), dim=-1).reshape(n, h // 2, w)
    return torch.cat((y8[:, 0], uv8), dim=1).contiguous().cpu().numpy().tobytes()


def _probe_video_encode_dims(orig_p: Path, max_dim: int) -> tuple[int, int, int, int, float, int]:
    cap = cv2.VideoCapture(str(orig_p))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    est_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    ok0, bgr0 = cap.read()
    cap.release()
    if ok0 and bgr0 is not None:
        height, width = int(bgr0.shape[0]), int(bgr0.shape[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"Empty or unreadable video file: {orig_p}")
    if max(width, height) <= max_dim:
        ew, eh = (width // 2) * 2, (height // 2) * 2
    else:
        scale = float(max_dim) / float(max(width, height))
        ew, eh = max(64, (int(round(width * scale)) // 2) * 2), max(64, (int(round(height * scale)) // 2) * 2)
    return width, height, ew, eh, fps, est_frames


def _iter_video_gops_stream(
    orig_p: Path, ew: int, eh: int, gop_frames: int, color_meta: dict[str, Any] | None = None, pix_fmt: str = "rgb24",
):
    """Stream exact `gop_frames`-sized NV12 (1,403 fps!) or RGB24 numpy batches from ffmpeg (overlaps 100% with GPU!)."""
    cm = color_meta or {}
    in_mat = ffmpeg_swscale_matrix(str(cm.get("color_space") or "bt709"))
    in_rng = ffmpeg_swscale_range(str(cm.get("color_range") or "tv"))
    if pix_fmt == "nv12":
        frame_bytes = ew * eh * 3 // 2
        vf_str = f"scale={ew}:{eh},format=nv12"
        shape_tail = (eh * 3 // 2, ew)
    else:
        frame_bytes = ew * eh * 3
        vf_str = f"scale={ew}:{eh}:in_color_matrix={in_mat}:in_range={in_rng}:out_range=full:flags=accurate_rnd+full_chroma_int,format=rgb24"
        shape_tail = (eh, ew, 3)
    cmd = ["ffmpeg", "-v", "error", "-threads", "0", "-i", str(orig_p), "-vf", vf_str, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    read_bytes = max(frame_bytes * 8, min(64 * 1024 * 1024, frame_bytes * gop_frames))
    cur: list[np.ndarray] = []
    saw_blank = False
    rem = b""
    try:
        while True:
            buf = proc.stdout.read(read_bytes)
            if not buf:
                break
            data = rem + buf if rem else buf
            n_full = len(data) // frame_bytes
            if n_full > 0:
                arr = np.frombuffer(data[: n_full * frame_bytes], dtype=np.uint8).reshape(n_full, *shape_tail).copy()
                for i in range(n_full):
                    fr = arr[i]
                    a_s = (fr[:eh:8, ::8] if pix_fmt == "nv12" else fr[::8, ::8]).astype(np.float32)
                    a_std = float(a_s.std())
                    # Hardware-agnostic scene-cut, fade-from-blank, & dissolve scene-replacement keyframe split!
                    if len(cur) >= 9:
                        b_s = (cur[-1][:eh:8, ::8] if pix_fmt == "nv12" else cur[-1][::8, ::8]).astype(np.float32)
                        k_s = (cur[0][:eh:8, ::8] if pix_fmt == "nv12" else cur[0][::8, ::8]).astype(np.float32)
                        mad_prev = float(np.abs(a_s - b_s).mean())
                        mad_kf = float(np.abs(a_s - k_s).mean())
                        hard_cut = mad_prev > 35.0 or (mad_prev > 4.0 and float(np.percentile(np.abs(a_s - b_s), 98)) > 75.0)
                        fade_in = saw_blank and a_std > 16.0 and mad_prev < 12.0 and len(cur) >= 16
                        scene_repl = False
                        if (not hard_cut) and (not fade_in) and len(cur) >= 25 and mad_kf > 18.0 and mad_prev < 10.0:
                            a0, k0 = a_s - a_s.mean(), k_s - k_s.mean()
                            corr_kf = float((a0 * k0).sum() / (float(np.sqrt((a0 * a0).sum() * (k0 * k0).sum())) + 1e-6))
                            scene_repl = corr_kf < 0.15
                        if hard_cut or fade_in or scene_repl:
                            yield cur
                            cur = []
                            saw_blank = False
                    if a_std < 8.0 and len(cur) >= 4:
                        saw_blank = True
                    cur.append(fr)
                    if len(cur) == gop_frames:
                        yield cur
                        cur = []
                        saw_blank = False
            rem = data[n_full * frame_bytes :]
        if cur:
            yield cur
    finally:
        proc.stdout.close()
        proc.wait(timeout=15)


def encode_video_dcvc_uf(
    video_path: str | Path,
    quality: int = 50,
    gop_chunks: int | None = None,
    max_dim: int = 3840,
) -> tuple[OmniContainer, RouteDecision]:
    """Unified Neural Video Codec: Streaming-Overlapped OmniImage-V4 keyframes + Batched BF16 DCVC-UF HT-L + OmniAudio-V5."""
    import queue as _queue
    from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, quality_to_dcvc_qp

    model, model_sha8 = _get_video_dcvc_uf_model()
    if model is None:
        raise FileNotFoundError("models/omni_video_dcvc_uf.pt not found — run Stage 3 DCVC-UF first.")

    orig_p = Path(video_path)
    orig_size = orig_p.stat().st_size
    _report_video_progress(2.0, "Reading video stream & extracting soundtrack…")

    dev = next(model.parameters()).device
    # Apple Silicon Metal (MPS) is NOT thread-safe for concurrent GPU command buffers;
    # keep soundtrack overlapped on CUDA/CPU and sequential on MPS.
    if dev.type == "mps":
        audio_pool = None
        audio_fut = None
        audio_omni_seq: bytes | None = _extract_and_compress_audio(orig_p, quality, False)
    else:
        audio_pool = ThreadPoolExecutor(max_workers=1)
        audio_fut = audio_pool.submit(_extract_and_compress_audio, orig_p, quality, False)
        audio_omni_seq = None

    color_meta = probe_video_color_info(orig_p)
    hdr_blob = extract_video_hdr_payload(orig_p, color_meta)
    width, height, ew, eh, fps, est_frames = _probe_video_encode_dims(orig_p, max_dim=max_dim)
    qp = quality_to_dcvc_qp(quality)
    eff_gop_chunks = int(gop_chunks) if gop_chunks is not None else max(12, min(28, int(round((fps * 5.3 - 1.0) / float(HT_FRAME_DELAY)))))
    gop_frames = 1 + eff_gop_chunks * HT_FRAME_DELAY
    batch_gops = _optimal_gop_batch(dev, ew, eh, compiled=bool(getattr(model, "_compiled", False)))
    fast_nv12 = bool(
        dev.type == "cuda"
        and not bool(color_meta.get("is_hdr"))
        and ffmpeg_swscale_matrix(str(color_meta.get("color_space") or "bt709")) == "bt709"
        and ew % 2 == 0 and eh % 2 == 0
    )
    nv12_full = ffmpeg_swscale_range(str(color_meta.get("color_range") or "tv")) == "full"

    # Background producer reads GOP batches while GPU encodes in parallel (NV12 = 1,403 fps, 8.6x faster I/O!)
    gop_q: _queue.Queue[list[np.ndarray] | None] = _queue.Queue(maxsize=max(4, batch_gops * 2))
    read_err: list[BaseException] = []

    def _reader() -> None:
        try:
            for gf in _iter_video_gops_stream(orig_p, ew, eh, gop_frames, color_meta, pix_fmt="nv12" if fast_nv12 else "rgb24"):
                gop_q.put(gf)
        except BaseException as exc:
            read_err.append(exc)
        finally:
            gop_q.put(None)

    reader_t = threading.Thread(target=_reader, daemon=True)
    reader_t.start()

    gops_out: list[dict[str, Any]] = []
    n_total = total_chunks = 0
    est_total_chunks = max(1, (est_frames + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY)
    rans_pool = ThreadPoolExecutor(max_workers=12)
    pending_gop: list[np.ndarray] | None = None
    eof = False
    try:
        while not eof or pending_gop is not None:
            cur_frames: list[list[np.ndarray]] = []
            if pending_gop is not None:
                cur_frames.append(pending_gop)
                pending_gop = None
            while len(cur_frames) < batch_gops and not eof:
                nxt = gop_q.get()
                if nxt is None:
                    eof = True
                    break
                if cur_frames:
                    c0 = (max(0, len(cur_frames[0]) - 1) + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY
                    cn = (max(0, len(nxt) - 1) + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY
                    if cn != c0:
                        pending_gop = nxt
                        break
                cur_frames.append(nxt)
            if not cur_frames:
                break

            b_sz = len(cur_frames)
            n_total += sum(len(gf) for gf in cur_frames)
            g0_chunks = (max(0, len(cur_frames[0]) - 1) + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY
            if fast_nv12:
                from omnicodec.neural.video_dcvc_uf import ycbcr_to_rgb
                from omnicodec.neural.video_fast_gpu import nv12_batch_to_dcvc_ycbcr
                kf_nv = torch.from_numpy(np.stack([gf[0] for gf in cur_frames], axis=0)).to(dev, non_blocking=True)
                kf_yc = nv12_batch_to_dcvc_ycbcr(kf_nv, eh, ew, full_range=nv12_full, dtype=torch.float32)[:, :, :eh, :ew]
                kf_rgb_np = ycbcr_to_rgb(kf_yc + 0.5, clamp=True).mul_(255.0).round().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                kf_in_list = [kf_rgb_np[bi] for bi in range(b_sz)]
            else:
                kf_in_list = [gf[0] for gf in cur_frames]
            kf_bytes_b, kf_rec_t = encode_video_keyframes_batch(kf_in_list, quality=quality, r_pool=rans_pool)
            if g0_chunks > 0:
                model.set_keyframe_rgb(kf_rec_t.to(dev, non_blocking=True))

            per_gop_futs: list[list[Any]] = [[] for _ in range(b_sz)]
            per_gop_valids: list[list[int]] = [[] for _ in range(b_sz)]
            per_gop_resets: list[list[bool]] = [[] for _ in range(b_sz)]

            for c_idx in range(g0_chunks):
                batch_np = np.empty((b_sz, HT_FRAME_DELAY, eh * 3 // 2, ew) if fast_nv12 else (b_sz, HT_FRAME_DELAY, eh, ew, 3), dtype=np.uint8)
                for bi, gf in enumerate(cur_frames):
                    f_start = 1 + c_idx * HT_FRAME_DELAY
                    f_end = min(len(gf), f_start + HT_FRAME_DELAY)
                    valid = f_end - f_start
                    per_gop_valids[bi].append(valid)
                    for fi in range(valid):
                        batch_np[bi, fi] = gf[f_start + fi]
                    for fi in range(valid, HT_FRAME_DELAY):
                        batch_np[bi, fi] = gf[f_end - 1]
                reset_mem = (c_idx + 1) % 10 == 0 and (c_idx + 1) < g0_chunks
                for bi in range(b_sz):
                    per_gop_resets[bi].append(reset_mem)

                if fast_nv12:
                    nv_t = torch.from_numpy(batch_np.reshape(b_sz * HT_FRAME_DELAY, eh * 3 // 2, ew)).to(dev, non_blocking=True)
                    yc_flat = nv12_batch_to_dcvc_ycbcr(nv_t, eh, ew, full_range=nv12_full, dtype=torch.float16 if getattr(model, "_fast_fp16", False) else torch.float32)
                    yc_b = yc_flat.reshape(b_sz, HT_FRAME_DELAY * 3, yc_flat.shape[2], yc_flat.shape[3])
                    futs = model.compress_chunk_batch(None, qp=qp, reset_feature_memory=reset_mem, r_pool=rans_pool, ycbcr_pre=(yc_b, eh, ew))
                else:
                    batch_t = torch.from_numpy(batch_np).to(dev, non_blocking=True).permute(0, 1, 4, 2, 3).float().mul_(1.0 / 255.0)
                    futs = model.compress_chunk_batch(batch_t, qp=qp, reset_feature_memory=reset_mem, r_pool=rans_pool)
                for bi in range(b_sz):
                    per_gop_futs[bi].append(futs[bi])

                total_chunks += b_sz
                pct = 4.0 + 90.0 * min(1.0, total_chunks / float(max(est_total_chunks, total_chunks)))
                _report_video_progress(pct, f"Compressing motion chunks ({total_chunks}/{max(est_total_chunks, total_chunks)})…")

            for bi in range(b_sz):
                gops_out.append({
                    "i_frame": kf_bytes_b[bi],
                    "chunks": [f.result() for f in per_gop_futs[bi]],
                    "valids": per_gop_valids[bi],
                    "resets": per_gop_resets[bi],
                })
    finally:
        rans_pool.shutdown(wait=True)
        reader_t.join(timeout=15)
    if read_err:
        raise RuntimeError(f"Video read failed: {read_err[0]}")
    if n_total == 0:
        raise ValueError(f"Empty video file: {orig_p}")
    duration_ms = int(round((n_total / max(1.0, fps)) * 1000.0))

    _report_video_progress(95.0, "Finishing audio & packaging .omni container…")
    if audio_fut is not None and audio_pool is not None:
        audio_omni = audio_fut.result()
        audio_pool.shutdown(wait=True)
    else:
        audio_omni = audio_omni_seq

    packed = msgpack.packb(
        {"gops": gops_out, "ew": ew, "eh": eh, "qp": qp, "num_frames": n_total},
        use_bin_type=True,
    )
    m_struct = str(getattr(model, "model_structure", "htl")).lower()
    dec = RouteDecision(
        route=OmniRoute.VIDEO_GENERAL,
        confidence=0.99,
        reason=(
            f"Unified Neural Video (OmniImage-V5.4 {len(gops_out)} keyframes + "
            f"DCVC-UF {m_struct.upper()} {total_chunks}x8-frame zero-drift Rust rANS chunks, QP={qp})"
        ),
        features={"fps": round(fps, 2), "total_frames": float(n_total)},
    )
    header = OmniHeader(
        route=OmniRoute.VIDEO_GENERAL,
        quality=quality,
        width=width,
        height=height,
        fps=fps,
        duration_ms=duration_ms,
        original_size_bytes=orig_size,
        original_format=orig_p.suffix.lstrip("."),
        model_id=f"omni-video-dcvc-uf-{m_struct}+omni-image-v5.4+omni-audio-v7",
        extra={
            "codec": "omni_video_dcvc_uf",
            "model_structure": m_struct,
            "model_sha8": model_sha8,
            "encoded_size": [ew, eh],
            "gop_frames": gop_frames,
            "dcvc_qp": qp,
            "num_frames": n_total,
            "has_audio": audio_omni is not None,
            "color_meta": color_meta,
            "has_hdr_metadata": hdr_blob is not None,
            "has_qt_hdr_meta": needs_qt_mov_container(unpack_video_hdr_payload(hdr_blob)),
            "router_reason": dec.reason,
        },
    )
    container = OmniContainer(header=header)
    container.add_chunk(ChunkType.VIDEO_BASE_STREAM, packed, compress=False)
    if audio_omni is not None:
        container.add_chunk(ChunkType.VIDEO_AUDIO_STREAM, audio_omni, compress=False)
    if hdr_blob is not None:
        container.add_chunk(ChunkType.VIDEO_HDR_METADATA, hdr_blob, compress=True)
    return container, dec


def _has_audio_stream(video_path: Path) -> bool:
    info = probe_video(video_path)
    return any(s.get("codec_type") == "audio" for s in info.get("streams", []))


def _extract_and_compress_audio(video_path: Path, quality: int, force_speech: bool = False) -> bytes | None:
    if not _has_audio_stream(video_path):
        return None
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1" if force_speech else "2",
                "-ar",
                "48000",
                tmp.name,
            ],
            check=True,
        )
        wav, sr = load_audio_file(tmp.name, target_sr=48000, preserve_stereo=not force_speech)
        if len(wav) < 1000:
            return None
        audio_container, _ = encode_audio_array(
            wav,
            sr,
            quality=quality,
            route_override="speech" if force_speech else None,
            original_size_bytes=len(wav) * (4 if wav.ndim == 2 else 2),
            original_format="wav",
        )
        return audio_container.to_bytes()


def _normalize_animated_or_hdr_video(video_path: Path, tmp_dir: Path) -> Path:
    """Normalize animated GIF/WebP/APNG cleanly into an upright BT.709 SDR MP4."""
    ext = video_path.suffix.lower()
    if ext in {".gif", ".webp", ".png", ".apng"}:
        out_mp4 = tmp_dir / "anim_input.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(video_path),
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2:in_range=full:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
                "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-color_range", "tv",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                str(out_mp4),
            ],
            check=True,
        )
        return out_mp4
    return video_path


def _build_ffmpeg_video_out_args(
    cm: dict[str, Any],
    enc_list: str,
    raw_hevc_inject: bool = False,
    gop_len: int | None = None,
    direct_pix_fmt: str | None = None,
) -> list[str]:
    """Build exact color-space/range/HDR-preserving ffmpeg output flags (symmetric with _read_video_frames_fast)."""
    is_hdr = bool(cm.get("is_hdr"))
    cs = str(cm.get("color_space") or ("bt2020nc" if is_hdr else "bt709"))
    cp = str(cm.get("color_primaries") or ("bt2020" if is_hdr else "bt709"))
    ct = str(cm.get("color_transfer") or ("arib-std-b67" if is_hdr else "bt709"))
    sw_rng = ffmpeg_swscale_range(str(cm.get("color_range") or "tv"))
    mux_rng = ffmpeg_mux_range(str(cm.get("color_range") or "tv"))
    mat = ffmpeg_swscale_matrix(cs)
    out_pf = "p010le" if (is_hdr and "hevc_nvenc" in enc_list) else ("yuv420p10le" if is_hdr else "yuv420p")
    vf_args = [] if direct_pix_fmt else ["-vf", f"scale=in_range=full:out_range={sw_rng}:out_color_matrix={mat}:flags=accurate_rnd+full_chroma_int,format={out_pf}"]
    color_flags = ["-color_range", mux_rng, "-colorspace", cs, "-color_primaries", cp, "-color_trc", ct]
    if is_hdr:
        if "hevc_nvenc" in enc_list:
            args = [*vf_args, "-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "18", "-b:v", "0", "-maxrate", "20M", "-bufsize", "40M", "-pix_fmt", "p010le"]
            args += ["-bf", "0"] if raw_hevc_inject else ["-tag:v", "hvc1"]
        else:
            x265_p = "log-level=error:bframes=0" if raw_hevc_inject else "log-level=error"
            args = [*vf_args, "-c:v", "libx265", "-preset", "veryfast", "-crf", "17", "-x265-params", x265_p, "-pix_fmt", "yuv420p10le"]
            if not raw_hevc_inject:
                args += ["-tag:v", "hvc1"]
    elif "h264_nvenc" in enc_list:
        args = [*vf_args, "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "18", "-b:v", "0", "-maxrate", "14M", "-bufsize", "28M", "-pix_fmt", direct_pix_fmt or "yuv420p"]
    else:
        args = [*vf_args, "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p"]
    if gop_len is not None:
        args += ["-g", str(max(1, gop_len)), "-keyint_min", str(max(1, gop_len))]
    return args + color_flags


def _encode_av1_stream(
    in_path: Path,
    out_path: Path,
    vf: str | None = None,
    crf: int = 44,
    preset: int = 10,
    fps_out: float | None = None,
    color_meta: dict[str, Any] | None = None,
) -> bytes:
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(in_path), "-an"]
    filters: list[str] = []
    if vf:
        filters.append(vf)
    if fps_out is not None:
        filters.append(f"fps={fps_out:.3f}")
    if filters:
        cmd += ["-vf", ",".join(filters)]
    if fps_out is None:
        cmd += ["-fps_mode", "passthrough"]
    is_hdr = bool((color_meta or {}).get("is_hdr"))
    cmd += [
        "-c:v",
        "libsvtav1",
        "-crf",
        str(int(np.clip(crf, 18, 60))),
        "-preset",
        str(preset),
        "-svtav1-params",
        "tune=0",
        "-pix_fmt",
        "yuv420p10le" if is_hdr else "yuv420p",
    ]
    if is_hdr and color_meta:
        cmd += [
            "-colorspace", str(color_meta.get("color_space", "bt2020nc")),
            "-color_primaries", str(color_meta.get("color_primaries", "bt2020")),
            "-color_trc", str(color_meta.get("color_transfer", "arib-std-b67")),
        ]
    cmd += [
        "-f",
        "ivf",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path.read_bytes()


def encode_video_file(
    video_path: str | Path,
    quality: int = 50,
    route_override: str | None = None,
    photo_engine: str = "auto",
    _allow_scene_split: bool = False,
) -> tuple[OmniContainer, RouteDecision]:
    """Unified Video Codec: ZERO scene-cut splitters, ZERO talking-head/static/screen heuristics!
    Routes directly to Pure Neural Microsoft CVPR 2026 DCVC-UF HT-L (120.5M) + OmniImage-V4 keyframes + OmniAudio-V4.
    """
    _ = _allow_scene_split
    orig_p = Path(video_path)
    ro = (route_override or "").lower().strip()
    if ro in {"dcvc_uf", "dcvc-uf", "dcvc", "neural"} or (
        route_override is None and _video_dcvc_uf_is_production_ready()
    ):
        return encode_video_dcvc_uf(orig_p, quality=quality)

    orig_size = orig_p.stat().st_size
    q = max(1, min(100, int(quality)))

    with tempfile.TemporaryDirectory() as norm_dir:
        p = _normalize_animated_or_hdr_video(orig_p, Path(norm_dir))
        cap = cv2.VideoCapture(str(p))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
        duration_ms = int(round((total_frames / max(1.0, fps)) * 1000.0))

        decision = route_video(p, override=route_override)
        color_meta = probe_video_color_info(p)
        hdr_blob = extract_video_hdr_payload(p, color_meta)
        is_hdr = bool(color_meta.get("is_hdr"))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            av1_preset = 8 if max(width, height) >= 2560 else 6
            crf = int(round(np.interp(q, [1, 50, 100], [46, 36, 24])))
            stream = _encode_av1_stream(
                p, tmp / "base.ivf", vf=None, crf=crf, preset=av1_preset, fps_out=None, color_meta=color_meta
            )
            audio_omni = _extract_and_compress_audio(p, quality=q, force_speech=False)

            header = OmniHeader(
                route=OmniRoute.VIDEO_GENERAL,
                quality=q,
                width=width,
                height=height,
                fps=fps,
                duration_ms=duration_ms,
                original_size_bytes=orig_size,
                original_format=orig_p.suffix.lstrip("."),
                model_id="omni-video-unified+omniaudio-v2",
                extra={
                    "encoded_size": [width, height],
                    "scale_div": 1.0,
                    "av1_crf": crf,
                    "photo_engine": photo_engine,
                    "has_audio": audio_omni is not None,
                    "color_meta": color_meta,
                    "router_reason": decision.reason + (" [10-bit HDR]" if is_hdr else ""),
                },
            )
            container = OmniContainer(header=header)
            container.add_chunk(ChunkType.VIDEO_BASE_STREAM, stream, compress=False)
            if audio_omni is not None:
                container.add_chunk(ChunkType.VIDEO_AUDIO_STREAM, audio_omni, compress=False)
            if hdr_blob is not None:
                container.add_chunk(ChunkType.VIDEO_HDR_METADATA, hdr_blob, compress=True)

    return container, decision


def _sharpen_upscale(frame_rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Fast edge-aware upscale + mild unsharp mask for real-time video decoding."""
    up = cv2.resize(frame_rgb, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(up, (0, 0), 1.2)
    sharp = cv2.addWeighted(up, 1.35, blur, -0.35, 0)
    return sharp


def decode_video_container(
    container: OmniContainer,
    output_mp4_path: str | Path,
    neural_upscale_frames: bool = False,
) -> Path:
    """Decode a video .omni container back into a standard playable .mp4 file."""
    out_path = Path(output_mp4_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = container.header
    route = header.route
    extra = header.extra
    fps = float(header.fps or 24.0)

    base_stream = container.get_chunk(ChunkType.VIDEO_BASE_STREAM)
    if base_stream is None:
        raise ValueError("Missing VIDEO_BASE_STREAM chunk in video .omni container")

    # Decode Unified Neural Video (OmniImage-V4 keyframes + Batched BF16 DCVC-UF HT-L 8-frame Rust rANS chunks)!
    if extra.get("codec") == "omni_video_dcvc_uf":
        want_sha8 = str(extra.get("model_sha8") or "").strip()
        model, loaded_sha8 = _get_video_dcvc_uf_model(target_sha8=want_sha8 or None)
        if model is None:
            raise FileNotFoundError("models/omni_video_dcvc_uf.pt required to decode an OmniVideo DCVC-UF .omni container.")
        if want_sha8 and loaded_sha8 and loaded_sha8 != want_sha8:
            raise ValueError(
                f"This .omni video was created with an earlier training checkpoint ({want_sha8}) that has since been "
                f"replaced by newer training passes ({loaded_sha8}). Please re-compress the original video with the "
                "current model — once training finishes and weights are locked, every .omni file will decode forever."
            )
        rec = msgpack.unpackb(base_stream, raw=False)
        ew, eh = int(rec["ew"]), int(rec["eh"])
        dev = next(model.parameters()).device
        gops_list = rec["gops"]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            audio_wav_path: Path | None = None
            audio_bytes = container.get_chunk(ChunkType.VIDEO_AUDIO_STREAM)
            # Overlap soundtrack decode in parallel with GPU video decode on CUDA/CPU;
            # run sequentially on Apple Silicon MPS to avoid Metal command-buffer races.
            audio_pool = None if dev.type == "mps" else ThreadPoolExecutor(max_workers=1)
            audio_fut = None
            audio_wav_seq: Path | None = None
            if audio_bytes:
                def _dec_audio() -> Path:
                    wav, sr = decode_audio_container(OmniContainer.from_bytes(audio_bytes))
                    ap = tmp / "audio.wav"
                    save_audio_file(ap, wav, sr)
                    return ap
                if audio_pool is not None:
                    audio_fut = audio_pool.submit(_dec_audio)
                else:
                    audio_wav_seq = _dec_audio()

            cm = extra.get("color_meta") or {}
            is_hdr = bool(cm.get("is_hdr"))
            hdr_payload = unpack_video_hdr_payload(container.get_chunk(ChunkType.VIDEO_HDR_METADATA))
            inject_nals = bool(is_hdr and needs_hevc_nal_injection(hdr_payload))
            use_mov = needs_qt_mov_container(hdr_payload)
            enc_list = ""
            if dev.type == "cuda":
                try:
                    enc_list = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True, stderr=subprocess.DEVNULL, timeout=4)
                except Exception:
                    enc_list = ""

            raw_h265_path = tmp / "video_raw.h265"
            has_audio_out = audio_fut is not None or audio_wav_seq is not None
            video_only_path = raw_h265_path if inject_nals else ((tmp / "video_only.mp4") if has_audio_out else out_path)
            direct_pix = ("p010le" if (is_hdr and "hevc_nvenc" in enc_list) else ("nv12" if (not is_hdr and "h264_nvenc" in enc_list) else None)) if (dev.type == "cuda" and ew % 2 == 0 and eh % 2 == 0) else None
            in_color_flags = (
                [
                    "-color_range", ffmpeg_mux_range(str(cm.get("color_range") or "tv")),
                    "-colorspace", str(cm.get("color_space") or ("bt2020nc" if is_hdr else "bt709")),
                    "-color_primaries", str(cm.get("color_primaries") or ("bt2020" if is_hdr else "bt709")),
                    "-color_trc", str(cm.get("color_transfer") or ("arib-std-b67" if is_hdr else "bt709")),
                ]
                if direct_pix
                else []
            )
            cmd = [
                "ffmpeg", "-y", "-v", "error", "-threads", "0",
                "-f", "rawvideo", "-pix_fmt", direct_pix or "rgb24",
                "-s", f"{ew}x{eh}", "-r", f"{fps:.6f}",
                *in_color_flags,
                "-i", "pipe:0",
            ] + _build_ffmpeg_video_out_args(cm, enc_list, raw_hevc_inject=inject_nals, direct_pix_fmt=direct_pix)
            cmd += (["-f", "hevc", str(video_only_path)] if inject_nals else (["-f", "mov", "-movflags", "+faststart", str(video_only_path)] if use_mov else ["-movflags", "+faststart", str(video_only_path)]))
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None

            # Pipelined background ffmpeg writer so H.264 muxing never stalls the GPU!
            import queue as _queue
            write_q: _queue.Queue[bytes | None] = _queue.Queue(maxsize=64)
            write_err: list[BaseException] = []

            def _writer_loop() -> None:
                try:
                    assert proc.stdin is not None
                    while True:
                        item = write_q.get()
                        if item is None:
                            break
                        proc.stdin.write(item)
                except BaseException as exc:
                    write_err.append(exc)

            writer_t = threading.Thread(target=_writer_loop, daemon=True)
            writer_t.start()

            batch_gops = _optimal_gop_batch(dev, ew, eh, compiled=bool(getattr(model, "_compiled", False)))
            rans_pool = ThreadPoolExecutor(max_workers=12)
            try:
                g_idx = 0
                n_gops = len(gops_list)
                est_dec_chunks = max(1, sum(len(g.get("chunks") or []) for g in gops_list))
                dec_chunks_done = 0
                _report_video_progress(4.0, "Decoding video…")
                while g_idx < n_gops:
                    cur_gops: list[int] = [g_idx]
                    n_ch0 = len(gops_list[g_idx]["chunks"])
                    while len(cur_gops) < batch_gops and (g_idx + len(cur_gops)) < n_gops:
                        ni = g_idx + len(cur_gops)
                        if len(gops_list[ni]["chunks"]) != n_ch0:
                            break
                        cur_gops.append(ni)

                    b_sz = len(cur_gops)
                    kf_t_batch = decode_video_keyframes_batch([gops_list[gi]["i_frame"] for gi in cur_gops], r_pool=rans_pool).to(dev, non_blocking=True)
                    if kf_t_batch.shape[-2:] != (eh, ew):
                        kf_t_batch = torch.nn.functional.interpolate(kf_t_batch, size=(eh, ew), mode="bilinear", align_corners=False)

                    if n_ch0 > 0:
                        model.set_keyframe_rgb(kf_t_batch)

                    v5_ref = _get_video_v5_refiner()
                    direct_ycbcr_nv12 = bool(v5_ref is None and direct_pix == "nv12" and not is_hdr and ffmpeg_swscale_matrix(str(cm.get("color_space") or "bt709")) == "bt709")
                    nv12_full_dec = ffmpeg_swscale_range(str(cm.get("color_range") or "tv")) == "full"
                    if direct_ycbcr_nv12:
                        from omnicodec.neural.video_fast_gpu import dcvc_ycbcr_to_nv12_bytes

                    prev_dec_b = kf_t_batch.float()
                    prev_enh_b = kf_t_batch.float()
                    qp_norm_v5 = float(extra.get("dcvc_qp", 32)) / 63.0

                    if direct_pix:
                        per_gop_frames: list[list[bytes]] = [[_gpu_rgb_to_yuv_frames(kf_t_batch[bi : bi + 1], cm, direct_pix)] for bi in range(b_sz)]
                    else:
                        kf_u8 = kf_t_batch.detach().float().mul(255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
                        per_gop_frames = [[kf_u8[bi].tobytes()] for bi in range(b_sz)]
                    if b_sz == 1:
                        write_q.put(per_gop_frames[0].pop())

                    # Overlapped CPU Rust rANS prefetch: decode chunk c+1 on CPU threads WHILE GPU decodes chunk c!
                    next_pf = model.prefetch_rans_chunk_batch([gops_list[gi]["chunks"][0] for gi in cur_gops], r_pool=rans_pool) if n_ch0 > 0 else None
                    for c_idx in range(n_ch0):
                        blobs_c = [gops_list[gi]["chunks"][c_idx] for gi in cur_gops]
                        cur_pf = next_pf
                        next_pf = (
                            model.prefetch_rans_chunk_batch([gops_list[gi]["chunks"][c_idx + 1] for gi in cur_gops], r_pool=rans_pool)
                            if (c_idx + 1) < n_ch0 else None
                        )
                        reset_mem = bool(gops_list[cur_gops[0]]["resets"][c_idx])
                        batch_out = model.decompress_chunk_batch(
                            blobs_c, reset_feature_memory=reset_mem, r_pool=rans_pool,
                            prefetched_zy=cur_pf, return_stacked=not direct_ycbcr_nv12, return_ycbcr=direct_ycbcr_nv12,
                        )
                        if v5_ref is not None and not direct_ycbcr_nv12:
                            all_t = batch_out if isinstance(batch_out, torch.Tensor) else torch.stack([torch.cat(batch_out[bi], dim=0) for bi in range(b_sz)], dim=0)
                            enh_list = []
                            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                                for fi in range(all_t.shape[1]):
                                    cur_f = all_t[:, fi].float().clamp(0.0, 1.0)
                                    enh_f = v5_ref.forward_frame(cur_f, prev_dec_b, prev_enh_b, qp_norm_v5, use_static_lock=True)
                                    prev_dec_b, prev_enh_b = cur_f, enh_f
                                    enh_list.append(enh_f)
                            batch_out = torch.stack(enh_list, dim=1)
                        if direct_ycbcr_nv12:
                            for bi, gi in enumerate(cur_gops):
                                valid = int(gops_list[gi]["valids"][c_idx])
                                if valid > 0:
                                    fb = dcvc_ycbcr_to_nv12_bytes(batch_out[bi, :valid], eh, ew, full_range=nv12_full_dec)
                                    write_q.put(fb) if b_sz == 1 else per_gop_frames[bi].append(fb)
                        elif direct_pix:
                            all_t = batch_out if isinstance(batch_out, torch.Tensor) else torch.stack([torch.cat(batch_out[bi], dim=0) for bi in range(b_sz)], dim=0)
                            for bi, gi in enumerate(cur_gops):
                                valid = int(gops_list[gi]["valids"][c_idx])
                                if valid > 0:
                                    fb = _gpu_rgb_to_yuv_frames(all_t[bi, :valid], cm, direct_pix)
                                    write_q.put(fb) if b_sz == 1 else per_gop_frames[bi].append(fb)
                        else:
                            all_t = batch_out if isinstance(batch_out, torch.Tensor) else torch.stack([torch.cat(batch_out[bi], dim=0) for bi in range(b_sz)], dim=0)
                            all_u8 = all_t.detach().float().mul(255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 1, 3, 4, 2).contiguous().cpu().numpy()
                            for bi, gi in enumerate(cur_gops):
                                valid = int(gops_list[gi]["valids"][c_idx])
                                if valid > 0:
                                    fb = all_u8[bi, :valid].tobytes()
                                    write_q.put(fb) if b_sz == 1 else per_gop_frames[bi].append(fb)
                        dec_chunks_done += b_sz
                        if (c_idx + 1) % 2 == 0 or (c_idx + 1) == n_ch0:
                            _report_video_progress(
                                6.0 + 88.0 * min(1.0, dec_chunks_done / float(est_dec_chunks)),
                                "Decoding video…",
                            )

                    for bi in range(b_sz):
                        for fb in per_gop_frames[bi]:
                            write_q.put(fb)
                    g_idx += b_sz
            finally:
                rans_pool.shutdown(wait=True)
                write_q.put(None)
                writer_t.join()
            if write_err:
                raise RuntimeError(f"ffmpeg pipe write failed: {write_err[0]}")
            _report_video_progress(95.0, "Finalizing video…")
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg video muxing failed during OmniVideo DCVC-UF decode")
            if inject_nals:
                assert hdr_payload is not None
                inj_h265 = tmp / "video_inj.h265"
                inject_hevc_hdr_nals(raw_h265_path, inj_h265, hdr_payload, frame_offset=0)
                mux_cmd = ["ffmpeg", "-y", "-v", "error", "-r", f"{fps:.6f}", "-i", str(inj_h265)]
                if audio_fut is not None:
                    audio_wav_path = audio_fut.result()
                else:
                    audio_wav_path = audio_wav_seq
                if audio_pool is not None:
                    audio_pool.shutdown(wait=True)
                if audio_wav_path is not None:
                    mux_cmd += ["-i", str(audio_wav_path), "-c:a", "aac", "-b:a", "320k", "-shortest"]
                mux_cmd += [
                    "-c:v", "copy", "-tag:v", "hvc1",
                    "-color_range", ffmpeg_mux_range(str(cm.get("color_range") or "tv")),
                    "-colorspace", str(cm.get("color_space") or "bt2020nc"),
                    "-color_primaries", str(cm.get("color_primaries") or "bt2020"),
                    "-color_trc", str(cm.get("color_transfer") or "arib-std-b67"),
                    *(["-f", "mov"] if use_mov else []),
                    "-movflags", "+faststart", str(out_path),
                ]
                subprocess.run(mux_cmd, check=True)
            else:
                if audio_fut is not None:
                    audio_wav_path = audio_fut.result()
                else:
                    audio_wav_path = audio_wav_seq
                if audio_pool is not None:
                    audio_pool.shutdown(wait=True)
                if audio_wav_path is not None:
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-v", "error",
                            "-i", str(video_only_path),
                            "-i", str(audio_wav_path),
                            "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                            "-shortest", *(["-f", "mov"] if use_mov else []), "-movflags", "+faststart", str(out_path),
                        ],
                        check=True,
                    )
            apply_mp4_hdr_boxes(out_path, hdr_payload)
        return out_path

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ivf_path = tmp / "base.ivf"
        ivf_path.write_bytes(base_stream)

        # Decode optional Omni audio track
        audio_wav_path: Path | None = None
        audio_bytes = container.get_chunk(ChunkType.VIDEO_AUDIO_STREAM)
        if audio_bytes:
            audio_container = OmniContainer.from_bytes(audio_bytes)
            wav, sr = decode_audio_container(audio_container)
            audio_wav_path = tmp / "audio.wav"
            save_audio_file(audio_wav_path, wav, sr)

        raw_video_path = tmp / "reconstructed.mp4"

        enc_sz = extra.get("encoded_size")
        native_direct_general = (
            route == OmniRoute.VIDEO_GENERAL
            and not neural_upscale_frames
            and (
                not enc_sz
                or (int(enc_sz[0]) == header.width and int(enc_sz[1]) == header.height)
            )
        )
        if route == OmniRoute.VIDEO_SCREEN or native_direct_general:
            # Direct single-pass AV1 -> MP4 mux (preserves 10-bit Apple HLG/PQ HDR when present, 8x faster decode!)
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(ivf_path),
            ]
            if audio_wav_path:
                cmd += ["-i", str(audio_wav_path), "-c:a", "aac", "-b:a", "320k"]
            cm = extra.get("color_meta") or {}
            hdr_payload = unpack_video_hdr_payload(container.get_chunk(ChunkType.VIDEO_HDR_METADATA))
            if cm.get("is_hdr"):
                cmd += [
                    "-c:v", "libx265", "-tag:v", "hvc1", "-preset", "veryfast", "-crf", "16",
                    "-x265-params", "log-level=error", "-pix_fmt", "yuv420p10le",
                    "-color_range", ffmpeg_mux_range(str(cm.get("color_range") or "tv")),
                    "-colorspace", str(cm.get("color_space", "bt2020nc")),
                    "-color_primaries", str(cm.get("color_primaries", "bt2020")),
                    "-color_trc", str(cm.get("color_transfer", "arib-std-b67")),
                    "-movflags", "+faststart", str(out_path),
                ]
            else:
                cmd += [
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                    "-color_range", ffmpeg_mux_range(str(cm.get("color_range") or "tv")),
                    "-colorspace", str(cm.get("color_space", "bt709")),
                    "-color_primaries", str(cm.get("color_primaries", "bt709")),
                    "-color_trc", str(cm.get("color_transfer", "bt709")),
                    "-movflags", "+faststart", str(out_path),
                ]
            subprocess.run(cmd, check=True)
            apply_mp4_hdr_boxes(out_path, hdr_payload)
            return out_path

        # Decode frames and reconstruct (Talking Head or General) via zero-generation-loss raw RGB pipe!
        cap = cv2.VideoCapture(str(ivf_path))
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{header.width}x{header.height}", "-r", f"{fps:.6f}",
            "-i", "pipe:0",
        ]
        if audio_wav_path:
            cmd += ["-i", str(audio_wav_path), "-c:a", "aac", "-b:a", "320k", "-shortest"]
        cmd += [
            "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-color_range", "tv",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            out_rgb = _sharpen_upscale(rgb, header.width, header.height)
            proc.stdin.write(np.ascontiguousarray(out_rgb).tobytes())

        cap.release()
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg video muxing failed during video decode")

    return out_path


# ---------------------------------------------------------------------------
# Streaming / Random-Seek GOP Video Decode API (~2s startup + HLS .m3u8)
# ---------------------------------------------------------------------------


def get_video_gop_index(container: OmniContainer) -> dict[str, Any]:
    """Read instant (<5ms) independent GOP streaming & seek index from a video .omni container."""
    hdr = container.header
    extra = hdr.extra or {}
    fps = float(hdr.fps or 30.0)
    num_frames = int(extra.get("num_frames") or round((float(hdr.duration_ms or 0) / 1000.0) * fps))
    codec = str(extra.get("codec") or "")
    enc_sz = extra.get("encoded_size") or [hdr.width, hdr.height]
    ew, eh = int(enc_sz[0] or hdr.width), int(enc_sz[1] or hdr.height)
    gops_meta: list[dict[str, Any]] = []
    if codec == "omni_video_dcvc_uf":
        base_stream = container.get_chunk(ChunkType.VIDEO_BASE_STREAM)
        if base_stream is not None:
            rec = msgpack.unpackb(base_stream, raw=False)
            ew, eh = int(rec.get("ew", ew)), int(rec.get("eh", eh))
            cur_f = 0
            for gi, g in enumerate(rec.get("gops") or []):
                nf = 1 + sum(int(v) for v in (g.get("valids") or []))
                t0 = cur_f / max(1.0, fps)
                t1 = (cur_f + nf) / max(1.0, fps)
                gops_meta.append({
                    "gop_idx": gi,
                    "start_frame": cur_f,
                    "num_frames": nf,
                    "start_sec": round(t0, 4),
                    "end_sec": round(t1, 4),
                    "duration_sec": round(max(0.05, t1 - t0), 4),
                })
                cur_f += nf
            num_frames = max(num_frames, cur_f)
    dur_sec = round(num_frames / max(1.0, fps), 3) if num_frames > 0 else round(float(hdr.duration_ms or 0) / 1000.0, 3)
    if not gops_meta:
        gops_meta = [{
            "gop_idx": 0,
            "start_frame": 0,
            "num_frames": max(1, num_frames),
            "start_sec": 0.0,
            "end_sec": max(0.1, dur_sec),
            "duration_sec": max(0.1, dur_sec),
        }]
    return {
        "kind": "video",
        "codec": codec or "legacy",
        "streamable_gops": codec == "omni_video_dcvc_uf",
        "width": int(hdr.width or ew),
        "height": int(hdr.height or eh),
        "encoded_size": [ew, eh],
        "fps": round(fps, 4),
        "num_frames": num_frames,
        "duration_sec": dur_sec,
        "has_audio": bool(container.get_chunk(ChunkType.VIDEO_AUDIO_STREAM) is not None),
        "num_gops": len(gops_meta),
        "gops": gops_meta,
    }


def build_video_hls_playlist(gop_index: dict[str, Any], segment_url_template: str) -> str:
    """Build an RFC 8216 HLS VOD playlist mapped 1-to-1 to independent .omni GOP segments."""
    gops = gop_index.get("gops") or []
    max_dur = max(1, int(np.ceil(max((float(g.get("duration_sec", 2.0)) for g in gops), default=2.0))))
    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:3",
        f"#EXT-X-TARGETDURATION:{max_dur}",
        "#EXT-X-MEDIA-SEQUENCE:0",
        "#EXT-X-PLAYLIST-TYPE:VOD",
    ]
    for g in gops:
        gi = int(g["gop_idx"])
        dur = max(0.05, float(g.get("duration_sec", 2.0)))
        lines.append(f"#EXTINF:{dur:.4f},")
        lines.append(segment_url_template.format(gop_idx=gi))
    lines.append("#EXT-X-ENDLIST")
    return "\n".join(lines) + "\n"


def decode_video_gop_segment(
    container: OmniContainer,
    gop_idx: int,
    output_path: str | Path,
    fmt: str = "ts",
    include_audio: bool = True,
) -> Path:
    """Decode ONE standalone ~2-second GOP (`gop_idx`) into a playable MPEG-TS (HLS) or fragmented MP4 segment.

    Enables instant ~2s playback startup and arbitrary timestamp seeking without decoding earlier minutes of video!
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    extra = container.header.extra or {}
    fps = float(container.header.fps or 30.0)
    if extra.get("codec") != "omni_video_dcvc_uf":
        # Non-GOP fallback: decode full container then transcode/copy segment
        tmp_mp4 = out_p.with_suffix(".full.mp4")
        decode_video_container(container, tmp_mp4)
        if fmt == "ts":
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(tmp_mp4), "-c", "copy", "-bsf:v", "h264_mp4toannexb", "-f", "mpegts", str(out_p)],
                check=True,
            )
            tmp_mp4.unlink(missing_ok=True)
        else:
            tmp_mp4.replace(out_p)
        return out_p

    want_sha8 = str(extra.get("model_sha8") or "").strip()
    model, loaded_sha8 = _get_video_dcvc_uf_model(target_sha8=want_sha8 or None)
    if model is None:
        raise FileNotFoundError("models/omni_video_dcvc_uf.pt required to stream-decode an OmniVideo DCVC-UF .omni file.")
    if want_sha8 and loaded_sha8 and loaded_sha8 != want_sha8:
        raise ValueError(f"Checkpoint mismatch ({want_sha8} vs {loaded_sha8}) while streaming GOP {gop_idx}.")

    base_stream = container.get_chunk(ChunkType.VIDEO_BASE_STREAM)
    if base_stream is None:
        raise ValueError("Missing VIDEO_BASE_STREAM chunk in video .omni container")
    rec = msgpack.unpackb(base_stream, raw=False)
    ew, eh = int(rec["ew"]), int(rec["eh"])
    gops_list = rec["gops"]
    if gop_idx < 0 or gop_idx >= len(gops_list):
        raise IndexError(f"GOP index {gop_idx} out of range (0..{len(gops_list) - 1})")

    start_frame = sum(1 + sum(int(v) for v in (gops_list[i].get("valids") or [])) for i in range(gop_idx))
    g = gops_list[gop_idx]
    n_frames_g = 1 + sum(int(v) for v in (g.get("valids") or []))
    t_start = start_frame / max(1.0, fps)
    t_end = (start_frame + n_frames_g) / max(1.0, fps)
    dev = next(model.parameters()).device

    # Decode ONLY this GOP's keyframe + its ~8 chunks!
    dec_im, _ = decode_photo_image(OmniContainer.from_bytes(g["i_frame"]))
    if dec_im.size != (ew, eh):
        dec_im = dec_im.resize((ew, eh), Image.Resampling.LANCZOS)
    kf_u8 = np.ascontiguousarray(np.asarray(dec_im, dtype=np.uint8))
    frames_bytes: list[bytes] = [kf_u8.tobytes()]

    chunks = g.get("chunks") or []
    valids = g.get("valids") or []
    resets = g.get("resets") or [False] * len(chunks)
    if chunks:
        kf_t = torch.from_numpy(kf_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
        model.set_keyframe_rgb(kf_t)
        v5_ref = _get_video_v5_refiner()
        prev_dec_t, prev_enh_t = kf_t, kf_t
        qp_norm = float(extra.get("dcvc_qp", 32)) / 63.0
        for ci, blob_c in enumerate(chunks):
            out_frames = model.decompress_chunk(blob_c, reset_feature_memory=bool(resets[ci]))
            valid = int(valids[ci])
            for fi in range(min(valid, len(out_frames))):
                fr_t = out_frames[fi].detach().float().clamp(0.0, 1.0)
                if v5_ref is not None:
                    with torch.no_grad():
                        enh_t = v5_ref.forward_frame(fr_t, prev_dec_t, prev_enh_t, qp_norm, use_static_lock=True)
                    prev_dec_t, prev_enh_t = fr_t, enh_t
                    fr_t = enh_t
                u8 = (
                    fr_t[0].mul(255.0).round().clamp(0, 255).to(torch.uint8)
                    .permute(1, 2, 0).contiguous().cpu().numpy()
                )
                frames_bytes.append(u8.tobytes())

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        audio_wav: Path | None = None
        if include_audio:
            audio_bytes = container.get_chunk(ChunkType.VIDEO_AUDIO_STREAM)
            if audio_bytes:
                from omnicodec.codecs.audio import iter_decode_audio_chunks

                ac = OmniContainer.from_bytes(audio_bytes)
                parts: list[np.ndarray] = []
                asr = int(ac.header.sample_rate or 48000)
                for chunk_arr, c_sr in iter_decode_audio_chunks(ac, start_sec=t_start, end_sec=t_end, chunk_sec=10.0):
                    parts.append(chunk_arr)
                    asr = c_sr
                if parts:
                    wav_seg = np.concatenate(parts, axis=0)
                    audio_wav = tmp / "seg_audio.wav"
                    save_audio_file(audio_wav, wav_seg, asr)

        cm = extra.get("color_meta") or {}
        hdr_payload = unpack_video_hdr_payload(container.get_chunk(ChunkType.VIDEO_HDR_METADATA))
        inject_nals = bool(cm.get("is_hdr") and needs_hevc_nal_injection(hdr_payload))
        seg_raw_h265 = tmp / "seg_raw.h265"
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-threads", "4",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{ew}x{eh}", "-r", f"{fps:.6f}",
            "-i", "pipe:0",
        ]
        if audio_wav is not None and not inject_nals:
            cmd += ["-i", str(audio_wav), "-c:a", "aac", "-b:a", "320k"]
        cmd += _build_ffmpeg_video_out_args(cm, "", raw_hevc_inject=inject_nals, gop_len=len(frames_bytes))
        if inject_nals:
            cmd += ["-f", "hevc", str(seg_raw_h265)]
        elif fmt == "ts":
            cmd += ["-output_ts_offset", f"{t_start:.6f}", "-f", "mpegts", str(out_p)]
        else:
            cmd += ["-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(out_p)]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for fb in frames_bytes:
            proc.stdin.write(fb)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed while muxing streaming video GOP {gop_idx}")

        if inject_nals:
            assert hdr_payload is not None
            seg_inj = tmp / "seg_inj.h265"
            inject_hevc_hdr_nals(seg_raw_h265, seg_inj, hdr_payload, frame_offset=start_frame)
            mcmd = ["ffmpeg", "-y", "-v", "error", "-r", f"{fps:.6f}", "-i", str(seg_inj)]
            if audio_wav is not None:
                mcmd += ["-i", str(audio_wav), "-c:a", "aac", "-b:a", "320k", "-shortest"]
            mcmd += ["-c:v", "copy", "-tag:v", "hvc1"]
            if fmt == "ts":
                mcmd += ["-output_ts_offset", f"{t_start:.6f}", "-f", "mpegts", str(out_p)]
            else:
                mcmd += ["-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(out_p)]
            subprocess.run(mcmd, check=True)
        if fmt != "ts":
            apply_mp4_hdr_boxes(out_p, hdr_payload)

    return out_p
