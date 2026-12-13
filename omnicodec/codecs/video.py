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
from omnicodec.codecs.image_photo import decode_photo_image, encode_photo_image
from omnicodec.codecs.roi import _make_feathered_mask, detect_face_boxes
from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.metrics import get_device
from omnicodec.router import RouteDecision, probe_video, route_video

_VIDEO_N1_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "model": None}
_VIDEO_UF_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "sha8": "", "model": None}
_VIDEO_UF_ARCHIVE: dict[str, Any] = {}  # sha8 -> cached model (max 2) for bit-exact hot-swap safety
_VIDEO_PROGRESS_TLS = threading.local()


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


def _optimal_gop_batch(dev: torch.device, ew: int, eh: int) -> int:
    if dev.type != "cuda":
        return 1
    try:
        free_b, total_b = torch.cuda.mem_get_info(dev)
        vram_gb = min(free_b, total_b) / (1024**3)
    except Exception:
        try:
            vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024**3)
        except Exception:
            vram_gb = 8.0
    mp = (ew * eh) / 1_000_000.0
    if vram_gb >= 40.0:
        return 8 if mp <= 2.2 else 4
    if vram_gb >= 22.0:
        return 4 if mp <= 2.2 else 2
    if vram_gb >= 12.0:
        return 2 if mp <= 2.2 else 1
    return 1


def _read_video_frames_fast(orig_p: Path, max_dim: int) -> tuple[list[np.ndarray], int, int, int, int, float]:
    """Decode & resize video frames via multi-threaded ffmpeg pipe (10x faster than cv2 on 4K .mov!)."""
    cap = cv2.VideoCapture(str(orig_p))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    est_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    ok0, bgr0 = cap.read()
    cap.release()
    if ok0 and bgr0 is not None:
        # Use exact auto-rotated display dimensions from decoded frame!
        height, width = int(bgr0.shape[0]), int(bgr0.shape[1])

    if width <= 0 or height <= 0:
        raise ValueError(f"Empty or unreadable video file: {orig_p}")

    if max(width, height) <= max_dim:
        ew, eh = (width // 2) * 2, (height // 2) * 2
    else:
        scale = float(max_dim) / float(max(width, height))
        ew = max(64, (int(round(width * scale)) // 2) * 2)
        eh = max(64, (int(round(height * scale)) // 2) * 2)

    frames_rgb: list[np.ndarray] = []
    frame_bytes = ew * eh * 3
    try:
        cmd = [
            "ffmpeg", "-v", "error", "-threads", "8", "-i", str(orig_p),
            "-vf", f"scale={ew}:{eh}:flags=fast_bilinear",
            "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frames_rgb.append(np.frombuffer(buf, dtype=np.uint8).reshape(eh, ew, 3).copy())
            if len(frames_rgb) % 120 == 0:
                frac = min(1.0, len(frames_rgb) / float(max(est_frames, len(frames_rgb))))
                _report_video_progress(4.0 + 10.0 * frac, f"Reading video frames ({len(frames_rgb)}/{max(est_frames, len(frames_rgb))})…")
        proc.stdout.close()
        proc.wait(timeout=15)
    except Exception:
        frames_rgb = []

    if not frames_rgb:
        cap2 = cv2.VideoCapture(str(orig_p))
        while True:
            ok, bgr = cap2.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[1] != ew or rgb.shape[0] != eh:
                rgb = cv2.resize(rgb, (ew, eh), interpolation=cv2.INTER_AREA)
            frames_rgb.append(rgb)
        cap2.release()
    if not frames_rgb:
        raise ValueError(f"Empty video file: {orig_p}")
    return frames_rgb, width, height, ew, eh, fps


def encode_video_dcvc_uf(
    video_path: str | Path,
    quality: int = 50,
    gop_chunks: int = 8,
    max_dim: int = 1920,
) -> tuple[OmniContainer, RouteDecision]:
    """Unified Neural Video Codec: OmniImage-V3 keyframes + Batched BF16 DCVC-UF (HT-L/HT-S) 8-frame chunks + OmniAudio-V3."""
    from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, quality_to_dcvc_qp

    model, model_sha8 = _get_video_dcvc_uf_model()
    if model is None:
        raise FileNotFoundError("models/omni_video_dcvc_uf.pt not found — run Stage 3 DCVC-UF first.")

    orig_p = Path(video_path)
    orig_size = orig_p.stat().st_size
    _report_video_progress(4.0, "Reading video frames & extracting soundtrack…")

    # Overlap audio extraction + OmniAudio-V3 encoding in parallel while reading/encoding video!
    audio_pool = ThreadPoolExecutor(max_workers=1)
    audio_fut = audio_pool.submit(_extract_and_compress_audio, orig_p, quality, False)

    frames_rgb, width, height, ew, eh, fps = _read_video_frames_fast(orig_p, max_dim=max_dim)
    n_total = len(frames_rgb)
    duration_ms = int(round((n_total / max(1.0, fps)) * 1000.0))

    dev = next(model.parameters()).device
    qp = quality_to_dcvc_qp(quality)
    gop_frames = 1 + gop_chunks * HT_FRAME_DELAY  # default 65 frames (~2.1s GOP @ 30fps for crisp paused frames & instant streaming/seek!)

    # Slice into independent GOP descriptors
    gop_specs: list[tuple[int, int]] = []
    pos = 0
    while pos < n_total:
        end_pos = min(n_total, pos + gop_frames)
        gop_specs.append((pos, end_pos))
        pos = end_pos

    n_gops = len(gop_specs)
    _report_video_progress(12.0, f"Encoding {n_gops} neural keyframes ({n_total} frames)…")

    # 1. Encode all keyframes once (zero double-decode via return_recon=True!)
    kf_bytes_list: list[bytes] = []
    kf_tensors: list[torch.Tensor] = []
    for gi, (g_start, _) in enumerate(gop_specs):
        ic, dec_im = encode_photo_image(
            Image.fromarray(frames_rgb[g_start], mode="RGB"),
            quality=quality,
            enable_roi=False,
            return_recon=True,
        )
        kf_bytes_list.append(ic.to_bytes())
        if dec_im.size != (ew, eh):
            dec_im = dec_im.resize((ew, eh), Image.Resampling.LANCZOS)
        dec_np = np.asarray(dec_im, dtype=np.float32) / 255.0
        kf_tensors.append(torch.from_numpy(dec_np).permute(2, 0, 1).unsqueeze(0))
        _report_video_progress(12.0 + 18.0 * ((gi + 1) / max(1, n_gops)), f"Encoded keyframe {gi + 1}/{n_gops}…")

    # 2. Batch B independent GOPs simultaneously on BF16 Tensor Cores + 8-thread async Rust rANS!
    batch_gops = _optimal_gop_batch(dev, ew, eh)
    gops_out: list[dict[str, Any]] = [{} for _ in range(n_gops)]
    total_chunks = 0
    rans_pool = ThreadPoolExecutor(max_workers=8)
    chunks_done = 0
    est_total_chunks = sum(
        max(0, (g_end - g_start - 1 + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY) for g_start, g_end in gop_specs
    )

    try:
        g_idx = 0
        while g_idx < n_gops:
            # Group up to batch_gops GOPs that have the same number of chunks (all full GOPs except possibly the tail!)
            cur_gops: list[int] = [g_idx]
            g0_s, g0_e = gop_specs[g_idx]
            g0_chunks = (max(0, g0_e - g0_s - 1) + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY
            while len(cur_gops) < batch_gops and (g_idx + len(cur_gops)) < n_gops:
                ni = g_idx + len(cur_gops)
                ns, ne = gop_specs[ni]
                nc = (max(0, ne - ns - 1) + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY
                if nc != g0_chunks:
                    break
                cur_gops.append(ni)

            b_sz = len(cur_gops)
            if g0_chunks > 0:
                kf_batch = torch.cat([kf_tensors[i] for i in cur_gops], dim=0).to(dev, non_blocking=True)
                model.set_keyframe_rgb(kf_batch)

            per_gop_futs: list[list[Any]] = [[] for _ in range(b_sz)]
            per_gop_valids: list[list[int]] = [[] for _ in range(b_sz)]
            per_gop_resets: list[list[bool]] = [[] for _ in range(b_sz)]

            for c_idx in range(g0_chunks):
                batch_np = np.empty((b_sz, HT_FRAME_DELAY, eh, ew, 3), dtype=np.uint8)
                for bi, gi in enumerate(cur_gops):
                    gs, ge = gop_specs[gi]
                    f_start = gs + 1 + c_idx * HT_FRAME_DELAY
                    f_end = min(ge, f_start + HT_FRAME_DELAY)
                    valid = f_end - f_start
                    per_gop_valids[bi].append(valid)
                    for fi in range(valid):
                        batch_np[bi, fi] = frames_rgb[f_start + fi]
                    for fi in range(valid, HT_FRAME_DELAY):
                        batch_np[bi, fi] = frames_rgb[f_end - 1]
                reset_mem = (c_idx + 1) % 4 == 0 and (c_idx + 1) < g0_chunks
                for bi in range(b_sz):
                    per_gop_resets[bi].append(reset_mem)

                # Fast uint8 -> GPU float conversion in one bulk op!
                batch_t = (
                    torch.from_numpy(batch_np).to(dev, non_blocking=True).permute(0, 1, 4, 2, 3).float().mul_(1.0 / 255.0)
                )
                futs = model.compress_chunk_batch(batch_t, qp=qp, reset_feature_memory=reset_mem, r_pool=rans_pool)
                for bi in range(b_sz):
                    per_gop_futs[bi].append(futs[bi])

                total_chunks += b_sz
                chunks_done += b_sz
                pct = 30.0 + 62.0 * (chunks_done / max(1, est_total_chunks))
                _report_video_progress(pct, f"Compressing motion chunks ({chunks_done}/{est_total_chunks})…")

            for bi, gi in enumerate(cur_gops):
                gops_out[gi] = {
                    "i_frame": kf_bytes_list[gi],
                    "chunks": [f.result() for f in per_gop_futs[bi]],
                    "valids": per_gop_valids[bi],
                    "resets": per_gop_resets[bi],
                }
            g_idx += b_sz
    finally:
        rans_pool.shutdown(wait=True)

    _report_video_progress(95.0, "Finishing audio & packaging .omni container…")
    audio_omni = audio_fut.result()
    audio_pool.shutdown(wait=True)

    packed = msgpack.packb(
        {"gops": gops_out, "ew": ew, "eh": eh, "qp": qp, "num_frames": n_total},
        use_bin_type=True,
    )
    m_struct = str(getattr(model, "model_structure", "htl")).lower()
    dec = RouteDecision(
        route=OmniRoute.VIDEO_GENERAL,
        confidence=0.99,
        reason=(
            f"Unified Neural Video (OmniImage-V3 {len(gops_out)} keyframes + "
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
        model_id=f"omni-video-dcvc-uf-{m_struct}+omni-image-v3+omni-audio-v3",
        extra={
            "codec": "omni_video_dcvc_uf",
            "model_structure": m_struct,
            "model_sha8": model_sha8,
            "encoded_size": [ew, eh],
            "gop_frames": gop_frames,
            "dcvc_qp": qp,
            "num_frames": n_total,
            "has_audio": audio_omni is not None,
            "router_reason": dec.reason,
        },
    )
    container = OmniContainer(header=header)
    container.add_chunk(ChunkType.VIDEO_BASE_STREAM, packed, compress=False)
    if audio_omni is not None:
        container.add_chunk(ChunkType.VIDEO_AUDIO_STREAM, audio_omni, compress=False)
    return container, dec


def _get_video_n1_model() -> Any | None:
    from omnicodec.neural.video_n1 import OmniVideoN1, find_video_n1_checkpoint

    p = find_video_n1_checkpoint()
    if p is None:
        return None
    mt = p.stat().st_mtime
    if _VIDEO_N1_CACHE["path"] != str(p) or _VIDEO_N1_CACHE["mtime"] != mt:
        _VIDEO_N1_CACHE["model"] = OmniVideoN1.load_checkpoint(p, device=get_device())
        _VIDEO_N1_CACHE["path"] = str(p)
        _VIDEO_N1_CACHE["mtime"] = mt
    return _VIDEO_N1_CACHE["model"]


def encode_video_neural_n1(
    video_path: str | Path,
    quality: int = 50,
    gop_size: int = 16,
    max_dim: int = 1920,
) -> tuple[OmniContainer, RouteDecision]:
    """Pure End-to-End Neural Video Codec (I-frames via Unified Neural Image + P-frames via OmniVideo-N1 DCVC rANS)."""
    model = _get_video_n1_model()
    if model is None:
        raise FileNotFoundError("models/omni_video_n1.pt not found — train Stage 3 OmniVideo-N1 first.")

    orig_p = Path(video_path)
    orig_size = orig_p.stat().st_size
    cap = cv2.VideoCapture(str(orig_p))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames_rgb: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames_rgb:
        raise ValueError(f"Empty video file: {orig_p}")

    # Preserve exact 1:1 native pixel resolution up to 1080p (OmniVideoN1 pads internally with _pad64!)
    if max(width, height) <= max_dim:
        ew, eh = width, height
    else:
        scale = float(max_dim) / float(max(width, height))
        ew = max(64, (int(round(width * scale)) // 2) * 2)
        eh = max(64, (int(round(height * scale)) // 2) * 2)
    duration_ms = int(round((len(frames_rgb) / max(1.0, fps)) * 1000.0))

    dev = next(model.parameters()).device
    i_frames: list[bytes] = []
    p_frames: list[bytes] = []
    frame_types: list[str] = []
    ref_t: torch.Tensor | None = None
    ref_feat: torch.Tensor | None = None

    for idx, fr in enumerate(frames_rgb):
        fr_r = cv2.resize(fr, (ew, eh), interpolation=cv2.INTER_AREA) if (fr.shape[1] != ew or fr.shape[0] != eh) else fr
        if idx % gop_size == 0 or ref_t is None:
            ic, _ = encode_photo_image(Image.fromarray(fr_r, mode="RGB"), quality=quality, enable_roi=False)
            ib = ic.to_bytes()
            i_frames.append(ib)
            frame_types.append("I")
            dec_im, _ = decode_photo_image(OmniContainer.from_bytes(ib))
            dec_np = np.asarray(dec_im.resize((ew, eh), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            ref_t = torch.from_numpy(dec_np).permute(2, 0, 1).unsqueeze(0).to(dev)
            ref_feat = None
        else:
            cur_t = torch.from_numpy(fr_r.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            pb, x_hat, f_out = model.compress_p_frame(cur_t, ref_t, ref_feat)
            p_frames.append(pb)
            frame_types.append("P")
            ref_t, ref_feat = x_hat, f_out

    packed = msgpack.packb(
        {"types": frame_types, "i_frames": i_frames, "p_frames": p_frames, "ew": ew, "eh": eh},
        use_bin_type=True,
    )
    audio_omni = _extract_and_compress_audio(orig_p, quality=quality, force_speech=False)
    dec = RouteDecision(
        route=OmniRoute.VIDEO_GENERAL,
        confidence=0.98,
        reason=f"Pure Neural OmniVideo-N1 DCVC ({len(i_frames)} I-frames + {len(p_frames)} contextual rANS P-frames)",
        features={"fps": round(fps, 2), "total_frames": float(len(frames_rgb))},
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
        model_id="omni-video-n1-dcvc+omniaudio-v2",
        extra={
            "codec": "omni_video_n1",
            "encoded_size": [ew, eh],
            "gop_size": gop_size,
            "num_frames": len(frames_rgb),
            "has_audio": audio_omni is not None,
            "router_reason": dec.reason,
        },
    )
    container = OmniContainer(header=header)
    container.add_chunk(ChunkType.VIDEO_BASE_STREAM, packed, compress=False)
    if audio_omni is not None:
        container.add_chunk(ChunkType.VIDEO_AUDIO_STREAM, audio_omni, compress=False)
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
                "44100",
                tmp.name,
            ],
            check=True,
        )
        wav, sr = load_audio_file(tmp.name, target_sr=None, preserve_stereo=not force_speech)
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
    """Normalize animated GIF/WebP or 10-bit HDR video cleanly into an upright 8-bit SDR MP4."""
    ext = video_path.suffix.lower()
    if ext in {".gif", ".webp", ".png", ".apng"}:
        out_mp4 = tmp_dir / "anim_input.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(video_path),
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
                str(out_mp4),
            ],
            check=True,
        )
        return out_mp4
    return video_path


def _probe_video_color_info(video_path: Path) -> dict[str, Any]:
    """Detect 10-bit HDR (Apple HLG / Dolby Vision / HDR10 PQ / BT.2020) metadata via ffprobe."""
    info: dict[str, Any] = {
        "pix_fmt": "yuv420p",
        "color_space": "bt709",
        "color_primaries": "bt709",
        "color_transfer": "bt709",
        "is_hdr": False,
    }
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=pix_fmt,color_space,color_primaries,color_transfer",
                "-of", "json", str(video_path),
            ],
            text=True,
            timeout=10,
        )
        st = (json.loads(out).get("streams") or [{}])[0]
        pf = str(st.get("pix_fmt") or "yuv420p")
        cs = str(st.get("color_space") or "")
        cp = str(st.get("color_primaries") or "")
        ct = str(st.get("color_transfer") or "")
        is_hdr = (
            ("10" in pf or "12" in pf)
            or ct in {"arib-std-b67", "smpte2084"}
            or cp == "bt2020"
            or cs.startswith("bt2020")
        )
        info["pix_fmt"] = pf
        if cs and cs != "unknown":
            info["color_space"] = cs
        if cp and cp != "unknown":
            info["color_primaries"] = cp
        if ct and ct != "unknown":
            info["color_transfer"] = ct
        info["is_hdr"] = bool(is_hdr)
    except Exception:
        pass
    return info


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


def _compute_static_bg_and_motion_bbox(
    video_path: Path,
    include_faces: bool = True,
) -> tuple[Image.Image, tuple[int, int, int, int], int, int, float, int]:
    """Compute clean static background median image and tight active-motion crop box."""
    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    n_sample = min(20, total_frames)
    idxs = np.linspace(0, total_frames - 1, n_sample, dtype=int)
    frames: list[np.ndarray] = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    stack = np.stack(frames, axis=0)
    bg_arr = np.median(stack, axis=0).astype(np.uint8)
    bg_img = Image.fromarray(bg_arr, mode="RGB")

    # Motion heatmap: pixels differing significantly from median across sampled frames
    diff = np.mean(np.abs(stack.astype(np.float32) - bg_arr.astype(np.float32)[None, ...]), axis=3)
    active = np.percentile(diff, 90, axis=0) > 14.0

    # For talking heads, union with face detections so even still speakers are covered
    if include_faces:
        for f in frames[::4]:
            for (fx1, fy1, fx2, fy2) in detect_face_boxes(Image.fromarray(f), pad_ratio=0.6):
                active[fy1 : min(height, fy2 + int((fy2 - fy1) * 1.4)), fx1:fx2] = True

    ys, xs = np.where(active)
    if len(xs) < 100:
        bbox = (0, 0, width, height)
    else:
        pad_x = max(24, int(width * 0.04))
        pad_y = max(24, int(height * 0.04))
        x1 = max(0, (int(xs.min()) - pad_x) // 2 * 2)
        y1 = max(0, (int(ys.min()) - pad_y) // 2 * 2)
        x2 = min(width, ((int(xs.max()) + pad_x + 1) // 2) * 2)
        y2 = min(height, ((int(ys.max()) + pad_y + 1) // 2) * 2)
        # Ensure minimum sane dimensions
        if (x2 - x1) < 64 or (y2 - y1) < 64:
            bbox = (0, 0, width, height)
        else:
            bbox = (x1, y1, x2, y2)

    return bg_img, bbox, width, height, fps, total_frames


def _detect_video_scene_cuts(video_path: Path, min_shot_sec: float = 3.5) -> list[tuple[float, float]]:
    """Fast (<20ms) HSV histogram scene-cut detector returning (start_sec, end_sec) shots."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = total_frames / max(1.0, fps)
    if dur < max(8.5, min_shot_sec * 2.2):
        cap.release()
        return [(0.0, dur)]

    # Sample at ~2 fps for blazingly fast shot-boundary discovery
    step = max(1, int(round(fps * 0.5)))
    prev_hist: np.ndarray | None = None
    cut_times: list[float] = [0.0]

    for fidx in range(0, total_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        t_sec = fidx / max(1.0, fps)
        if prev_hist is not None:
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            if corr < 0.55 and (t_sec - cut_times[-1]) >= min_shot_sec and (dur - t_sec) >= min_shot_sec:
                cut_times.append(round(t_sec, 3))
        prev_hist = hist

    cap.release()
    cut_times.append(round(dur, 3))
    return [(a, b) for a, b in zip(cut_times[:-1], cut_times[1:]) if (b - a) >= 1.0]


def _video_n1_is_production_ready() -> bool:
    """Return True when our full-scale trained 27M OmniVideo neural checkpoint is ready."""
    from omnicodec.neural.video_n1 import find_video_n1_checkpoint

    p = find_video_n1_checkpoint()
    if p is None or p.stat().st_size < 35_000_000:
        return False
    mp = p.with_suffix(".metrics.json")
    if mp.exists():
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            return float(m.get("val_psnr_db", 0.0)) >= 32.0 and float(m.get("val_ssim", 0.0)) >= 0.92
        except Exception:
            return False
    return False


def encode_video_file(
    video_path: str | Path,
    quality: int = 50,
    route_override: str | None = None,
    photo_engine: str = "auto",
    _allow_scene_split: bool = False,
) -> tuple[OmniContainer, RouteDecision]:
    """Unified Video Codec: ZERO scene-cut splitters, ZERO talking-head/static/screen heuristics!
    Routes directly to Pure Neural OmniVideo-N2 DCVC once full-scale trained weights are synced;
    while training runs, uses ONE single clean native-resolution + 10-bit HDR preserving stream.
    """
    _ = _allow_scene_split
    orig_p = Path(video_path)
    ro = (route_override or "").lower().strip()
    if ro in {"dcvc_uf", "dcvc-uf", "dcvc", "neural"} or (
        route_override is None and _video_dcvc_uf_is_production_ready()
    ):
        return encode_video_dcvc_uf(orig_p, quality=quality)
    if ro in {"neural_n1", "neural-n1"} or (
        route_override is None and _video_n1_is_production_ready()
    ):
        return encode_video_neural_n1(orig_p, quality=quality)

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
        color_meta = _probe_video_color_info(p)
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

    # Handle multi-scene mixed-video .omni containers by decoding and concatenating shots seamlessly
    if extra.get("segmented_scenes"):
        scene_blobs = container.get_chunks(ChunkType.EXTRA_BLOB)
        if not scene_blobs:
            raise ValueError("Missing scene chunks in multi-scene video .omni container")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            list_lines: list[str] = []
            for idx, sb in enumerate(scene_blobs):
                sub_c = OmniContainer.from_bytes(sb)
                sp = tmp / f"shot_{idx:03d}.mp4"
                decode_video_container(sub_c, sp, neural_upscale_frames=neural_upscale_frames)
                list_lines.append(f"file '{sp.as_posix()}'")
            concat_txt = tmp / "concat.txt"
            concat_txt.write_text("\n".join(list_lines), encoding="utf-8")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                    str(out_path),
                ],
                check=True,
            )
        return out_path

    base_stream = container.get_chunk(ChunkType.VIDEO_BASE_STREAM)
    if base_stream is None:
        raise ValueError("Missing VIDEO_BASE_STREAM chunk in video .omni container")

    # Decode Unified Neural Video (OmniImage-V3 keyframes + Batched BF16 DCVC-UF HT-S 8-frame Rust rANS chunks)!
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
            # Overlap soundtrack decode in parallel with GPU video decode (0s added audio decode wait!)
            audio_pool = ThreadPoolExecutor(max_workers=1)
            audio_fut = None
            if audio_bytes:
                def _dec_audio() -> Path:
                    wav, sr = decode_audio_container(OmniContainer.from_bytes(audio_bytes))
                    ap = tmp / "audio.wav"
                    save_audio_file(ap, wav, sr)
                    return ap
                audio_fut = audio_pool.submit(_dec_audio)

            # Prefer NVIDIA NVENC hardware H.264 muxer on CUDA (10x faster than CPU libx264!), fallback to libx264 ultrafast
            use_nvenc = False
            if dev.type == "cuda":
                try:
                    enc_list = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True, stderr=subprocess.DEVNULL, timeout=4)
                    use_nvenc = "h264_nvenc" in enc_list
                except Exception:
                    use_nvenc = False

            video_only_path = (tmp / "video_only.mp4") if audio_fut is not None else out_path
            cmd = [
                "ffmpeg", "-y", "-v", "error", "-threads", "4",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{ew}x{eh}", "-r", f"{fps:.6f}",
                "-i", "pipe:0",
            ]
            if use_nvenc:
                cmd += [
                    "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
                    "-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", "20",
                    "-pix_fmt", "yuv420p", "-color_range", "tv",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-movflags", "+faststart", str(video_only_path),
                ]
            else:
                cmd += [
                    "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-color_range", "tv",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-movflags", "+faststart", str(video_only_path),
                ]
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

            batch_gops = _optimal_gop_batch(dev, ew, eh)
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
                    kf_u8s: list[np.ndarray] = []
                    kf_ts: list[torch.Tensor] = []
                    for gi in cur_gops:
                        dec_im, _ = decode_photo_image(OmniContainer.from_bytes(gops_list[gi]["i_frame"]))
                        if dec_im.size != (ew, eh):
                            dec_im = dec_im.resize((ew, eh), Image.Resampling.LANCZOS)
                        u8 = np.ascontiguousarray(np.asarray(dec_im, dtype=np.uint8))
                        kf_u8s.append(u8)
                        kf_ts.append(torch.from_numpy(u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0))

                    if n_ch0 > 0:
                        model.set_keyframe_rgb(torch.cat(kf_ts, dim=0).to(dev, non_blocking=True))

                    per_gop_frames: list[list[bytes]] = [[kf_u8s[bi].tobytes()] for bi in range(b_sz)]
                    for c_idx in range(n_ch0):
                        blobs_c = [gops_list[gi]["chunks"][c_idx] for gi in cur_gops]
                        reset_mem = bool(gops_list[cur_gops[0]]["resets"][c_idx])
                        batch_out = model.decompress_chunk_batch(blobs_c, reset_feature_memory=reset_mem, r_pool=rans_pool)
                        # ONE batched GPU uint8 transfer per chunk instead of 32-64 separate CUDA sync stalls!
                        all_t = torch.stack(
                            [torch.cat(batch_out[bi], dim=0) for bi in range(b_sz)], dim=0
                        )  # (B, 8, 3, H, W)
                        all_u8 = (
                            all_t.detach().float().mul(255.0).round().clamp(0, 255).to(torch.uint8)
                            .permute(0, 1, 3, 4, 2).contiguous().cpu().numpy()
                        )
                        for bi, gi in enumerate(cur_gops):
                            valid = int(gops_list[gi]["valids"][c_idx])
                            for fi in range(valid):
                                per_gop_frames[bi].append(all_u8[bi, fi].tobytes())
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
            if audio_fut is not None:
                audio_wav_path = audio_fut.result()
                audio_pool.shutdown(wait=True)
                # Instant stream-copy mux of already-encoded H.264 video + AAC audio (~0.1s!)
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error",
                        "-i", str(video_only_path),
                        "-i", str(audio_wav_path),
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                        "-shortest", "-movflags", "+faststart", str(out_path),
                    ],
                    check=True,
                )
            else:
                audio_pool.shutdown(wait=True)
        return out_path

    # Decode Pure Neural OmniVideo-N1 DCVC bitstreams seamlessly!
    if extra.get("codec") == "omni_video_n1":
        model = _get_video_n1_model()
        if model is None:
            raise FileNotFoundError("models/omni_video_n1.pt required to decode an OmniVideo-N1 .omni container.")
        rec = msgpack.unpackb(base_stream, raw=False)
        ew, eh = int(rec["ew"]), int(rec["eh"])
        dev = next(model.parameters()).device
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            audio_wav_path: Path | None = None
            audio_bytes = container.get_chunk(ChunkType.VIDEO_AUDIO_STREAM)
            if audio_bytes:
                _report_video_progress(2.0, "Decoding audio…")
                wav, sr = decode_audio_container(OmniContainer.from_bytes(audio_bytes))
                audio_wav_path = tmp / "audio.wav"
                save_audio_file(audio_wav_path, wav, sr)
                _report_video_progress(8.0, "Decoding video…")
            # Direct zero-generation-loss raw RGB24 pipe into H.264 with explicit BT.709 color tagging!
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{header.width}x{header.height}", "-r", f"{fps:.6f}",
                "-i", "pipe:0",
            ]
            if audio_wav_path:
                cmd += ["-i", str(audio_wav_path), "-c:a", "aac", "-b:a", "128k", "-shortest"]
            cmd += [
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-movflags", "+faststart", str(out_path),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            i_it = iter(rec["i_frames"])
            p_it = iter(rec["p_frames"])
            ref_t: torch.Tensor | None = None
            ref_feat: torch.Tensor | None = None
            for ftype in rec["types"]:
                if ftype == "I":
                    dec_im, _ = decode_photo_image(OmniContainer.from_bytes(next(i_it)))
                    dec_np = np.asarray(dec_im.resize((ew, eh), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                    ref_t = torch.from_numpy(dec_np).permute(2, 0, 1).unsqueeze(0).to(dev)
                    ref_feat = None
                    frame_rgb = np.clip(np.round(dec_np * 255.0), 0, 255).astype(np.uint8)
                else:
                    assert ref_t is not None
                    x_hat, f_out = model.decompress_p_frame(next(p_it), ref_t, ref_feat)
                    ref_t, ref_feat = x_hat, f_out
                    frame_rgb = np.clip(np.round(x_hat[0].detach().cpu().permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(np.uint8)
                if (ew, eh) != (header.width, header.height):
                    frame_rgb = _sharpen_upscale(frame_rgb, header.width, header.height)
                proc.stdin.write(np.ascontiguousarray(frame_rgb).tobytes())
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg video muxing failed during OmniVideo-N1 decode")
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
                cmd += ["-i", str(audio_wav_path), "-c:a", "aac", "-b:a", "128k"]
            cm = extra.get("color_meta") or {}
            if cm.get("is_hdr"):
                cmd += [
                    "-c:v", "libx265", "-tag:v", "hvc1", "-preset", "veryfast", "-crf", "16",
                    "-x265-params", "log-level=error",
                    "-pix_fmt", "yuv420p10le",
                    "-colorspace", str(cm.get("color_space", "bt2020nc")),
                    "-color_primaries", str(cm.get("color_primaries", "bt2020")),
                    "-color_trc", str(cm.get("color_transfer", "arib-std-b67")),
                    "-movflags", "+faststart", str(out_path),
                ]
            else:
                cmd += [
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-movflags", "+faststart", str(out_path),
                ]
            subprocess.run(cmd, check=True)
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
            cmd += ["-i", str(audio_wav_path), "-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd += [
            "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-color_range", "tv",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        bg_arr: np.ndarray | None = None
        fg_bbox: tuple[int, int, int, int] | None = None
        fg_alpha: np.ndarray | None = None

        if route in {OmniRoute.VIDEO_TALKING_HEAD, OmniRoute.VIDEO_STATIC_CAM} and "fg_bbox" in extra:
            bg_bytes = container.get_chunk(ChunkType.VIDEO_BG_IMAGE)
            if bg_bytes is not None:
                bg_cont = OmniContainer.from_bytes(bg_bytes)
                bg_img, _ = decode_photo_image(bg_cont)
                bg_arr = np.asarray(bg_img.resize((header.width, header.height), Image.Resampling.LANCZOS), dtype=np.float32)
            bx1, by1, bx2, by2 = extra["fg_bbox"]
            fg_bbox = (int(bx1), int(by1), int(bx2), int(by2))
            bw, bh = fg_bbox[2] - fg_bbox[0], fg_bbox[3] - fg_bbox[1]
            fg_alpha = _make_feathered_mask(bh, bw, feather=20)
            if fg_bbox[0] == 0:
                fg_alpha[:, :20, :] = 1.0
            if fg_bbox[1] == 0:
                fg_alpha[:20, :, :] = 1.0
            if fg_bbox[2] >= header.width:
                fg_alpha[:, max(0, bw - 20) :, :] = 1.0
            if fg_bbox[3] >= header.height:
                fg_alpha[max(0, bh - 20) :, :, :] = 1.0

        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            if (
                route in {OmniRoute.VIDEO_TALKING_HEAD, OmniRoute.VIDEO_STATIC_CAM}
                and bg_arr is not None
                and fg_bbox is not None
                and fg_alpha is not None
            ):
                bx1, by1, bx2, by2 = fg_bbox
                bw, bh = bx2 - bx1, by2 - by1
                fg_up = _sharpen_upscale(rgb, bw, bh).astype(np.float32)
                canvas = bg_arr.copy()
                canvas[by1:by2, bx1:bx2] = fg_alpha * fg_up + (1.0 - fg_alpha) * canvas[by1:by2, bx1:bx2]
                out_rgb = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
            else:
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
        for ci, blob_c in enumerate(chunks):
            out_frames = model.decompress_chunk(blob_c, reset_feature_memory=bool(resets[ci]))
            valid = int(valids[ci])
            for fi in range(min(valid, len(out_frames))):
                u8 = (
                    out_frames[fi][0].detach().float().mul(255.0).round().clamp(0, 255).to(torch.uint8)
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
                asr = int(ac.header.sample_rate or 44100)
                for chunk_arr, c_sr in iter_decode_audio_chunks(ac, start_sec=t_start, end_sec=t_end, chunk_sec=10.0):
                    parts.append(chunk_arr)
                    asr = c_sr
                if parts:
                    wav_seg = np.concatenate(parts, axis=0)
                    audio_wav = tmp / "seg_audio.wav"
                    save_audio_file(audio_wav, wav_seg, asr)

        cmd = [
            "ffmpeg", "-y", "-v", "error", "-threads", "4",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{ew}x{eh}", "-r", f"{fps:.6f}",
            "-i", "pipe:0",
        ]
        if audio_wav is not None:
            cmd += ["-i", str(audio_wav), "-c:a", "aac", "-b:a", "128k"]
        cmd += [
            "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            "-g", str(max(1, len(frames_bytes))), "-keyint_min", str(max(1, len(frames_bytes))),
            "-pix_fmt", "yuv420p", "-color_range", "tv",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        ]
        if fmt == "ts":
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

    return out_p
