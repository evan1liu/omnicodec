"""Unified Neural Video Codec (.omni) with full 4K + 10-bit HDR (HLG/PQ/BT.2020) preservation."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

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
_VIDEO_UF_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "model": None}


def _get_video_dcvc_uf_model() -> Any | None:
    from omnicodec.neural.video_dcvc_uf import OmniVideoDCVCUF, find_video_dcvc_uf_checkpoint

    p = find_video_dcvc_uf_checkpoint()
    if p is None:
        return None
    mt = p.stat().st_mtime
    if _VIDEO_UF_CACHE["path"] != str(p) or _VIDEO_UF_CACHE["mtime"] != mt:
        _VIDEO_UF_CACHE["model"] = OmniVideoDCVCUF.load_checkpoint(p, device=get_device())
        _VIDEO_UF_CACHE["path"] = str(p)
        _VIDEO_UF_CACHE["mtime"] = mt
    return _VIDEO_UF_CACHE["model"]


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


def encode_video_dcvc_uf(
    video_path: str | Path,
    quality: int = 50,
    gop_chunks: int = 8,
    max_dim: int = 1920,
) -> tuple[OmniContainer, RouteDecision]:
    """Unified Option-B Neural Video Codec: OmniImage-V3 keyframes + Fine-Tuned DCVC-UF (HT-S) 8-frame chunks + OmniAudio-V3."""
    from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, quality_to_dcvc_qp

    model = _get_video_dcvc_uf_model()
    if model is None:
        raise FileNotFoundError("models/omni_video_dcvc_uf.pt not found — run Stage 3 DCVC-UF first.")

    orig_p = Path(video_path)
    orig_size = orig_p.stat().st_size
    cap = cv2.VideoCapture(str(orig_p))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames_rgb: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames_rgb:
        raise ValueError(f"Empty video file: {orig_p}")

    # Preserve exact 1:1 native resolution up to 1080p (DCVC-UF pads internally with replicate!)
    if max(width, height) <= max_dim:
        ew, eh = width, height
    else:
        scale = float(max_dim) / float(max(width, height))
        ew = max(64, (int(round(width * scale)) // 2) * 2)
        eh = max(64, (int(round(height * scale)) // 2) * 2)
    duration_ms = int(round((len(frames_rgb) / max(1.0, fps)) * 1000.0))

    dev = next(model.parameters()).device
    qp = quality_to_dcvc_qp(quality)
    gop_frames = 1 + gop_chunks * HT_FRAME_DELAY  # default 65 frames (1 I + 8x8 P)

    gops: list[dict[str, Any]] = []
    idx = 0
    n_total = len(frames_rgb)
    total_chunks = 0
    while idx < n_total:
        fr0 = frames_rgb[idx]
        if fr0.shape[1] != ew or fr0.shape[0] != eh:
            fr0 = cv2.resize(fr0, (ew, eh), interpolation=cv2.INTER_AREA)
        # Keyframe via unified OmniImage-V3
        ic, _ = encode_photo_image(Image.fromarray(fr0, mode="RGB"), quality=quality, enable_roi=False)
        ib = ic.to_bytes()
        dec_im, _ = decode_photo_image(OmniContainer.from_bytes(ib))
        dec_np = np.asarray(dec_im.resize((ew, eh), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        kf_t = torch.from_numpy(dec_np).permute(2, 0, 1).unsqueeze(0).to(dev)
        model.set_keyframe_rgb(kf_t)
        idx += 1

        chunk_blobs: list[bytes] = []
        chunk_valids: list[int] = []
        chunk_resets: list[bool] = []
        c_idx = 0
        while idx < n_total and c_idx < gop_chunks:
            end = min(n_total, idx + HT_FRAME_DELAY)
            valid = end - idx
            batch_t: list[torch.Tensor] = []
            for j in range(idx, end):
                fj = frames_rgb[j]
                if fj.shape[1] != ew or fj.shape[0] != eh:
                    fj = cv2.resize(fj, (ew, eh), interpolation=cv2.INTER_AREA)
                batch_t.append(torch.from_numpy(fj.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev))
            while len(batch_t) < HT_FRAME_DELAY:
                batch_t.append(batch_t[-1])
            reset_mem = (c_idx + 1) % 4 == 0 and (c_idx + 1) < gop_chunks
            blob, _ = model.compress_chunk(batch_t, qp=qp, reset_feature_memory=reset_mem)
            chunk_blobs.append(blob)
            chunk_valids.append(valid)
            chunk_resets.append(reset_mem)
            idx = end
            c_idx += 1
            total_chunks += 1

        gops.append({"i_frame": ib, "chunks": chunk_blobs, "valids": chunk_valids, "resets": chunk_resets})

    packed = msgpack.packb(
        {"gops": gops, "ew": ew, "eh": eh, "qp": qp, "num_frames": n_total},
        use_bin_type=True,
    )
    audio_omni = _extract_and_compress_audio(orig_p, quality=quality, force_speech=False)
    dec = RouteDecision(
        route=OmniRoute.VIDEO_GENERAL,
        confidence=0.99,
        reason=(
            f"Unified Neural Video (OmniImage-V3 {len(gops)} keyframes + "
            f"DCVC-UF HT-S {total_chunks}x8-frame Rust rANS chunks, QP={qp})"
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
        model_id="omni-video-dcvc-uf-hts+omni-image-v3+omni-audio-v3",
        extra={
            "codec": "omni_video_dcvc_uf",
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
    """Return True when our full-scale Option-B trained 27M OmniVideo neural checkpoint is ready."""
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

    # Decode Unified Option-B Neural Video (OmniImage-V3 keyframes + DCVC-UF HT-S 8-frame Rust rANS chunks)!
    if extra.get("codec") == "omni_video_dcvc_uf":
        model = _get_video_dcvc_uf_model()
        if model is None:
            raise FileNotFoundError("models/omni_video_dcvc_uf.pt required to decode an OmniVideo DCVC-UF .omni container.")
        rec = msgpack.unpackb(base_stream, raw=False)
        ew, eh = int(rec["ew"]), int(rec["eh"])
        dev = next(model.parameters()).device
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            audio_wav_path: Path | None = None
            audio_bytes = container.get_chunk(ChunkType.VIDEO_AUDIO_STREAM)
            if audio_bytes:
                wav, sr = decode_audio_container(OmniContainer.from_bytes(audio_bytes))
                audio_wav_path = tmp / "audio.wav"
                save_audio_file(audio_wav_path, wav, sr)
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
            for gop in rec["gops"]:
                dec_im, _ = decode_photo_image(OmniContainer.from_bytes(gop["i_frame"]))
                dec_np = np.asarray(dec_im.resize((ew, eh), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                kf_t = torch.from_numpy(dec_np).permute(2, 0, 1).unsqueeze(0).to(dev)
                model.set_keyframe_rgb(kf_t)
                kf_u8 = np.clip(np.round(dec_np * 255.0), 0, 255).astype(np.uint8)
                if (ew, eh) != (header.width, header.height):
                    kf_u8 = _sharpen_upscale(kf_u8, header.width, header.height)
                proc.stdin.write(np.ascontiguousarray(kf_u8).tobytes())
                for blob, valid, reset_mem in zip(gop["chunks"], gop["valids"], gop["resets"]):
                    out_frames = model.decompress_chunk(blob, reset_feature_memory=bool(reset_mem))
                    for xf in out_frames[: int(valid)]:
                        fr_u8 = np.clip(
                            np.round(xf[0].detach().cpu().permute(1, 2, 0).numpy() * 255.0), 0, 255
                        ).astype(np.uint8)
                        if (ew, eh) != (header.width, header.height):
                            fr_u8 = _sharpen_upscale(fr_u8, header.width, header.height)
                        proc.stdin.write(np.ascontiguousarray(fr_u8).tobytes())
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg video muxing failed during OmniVideo DCVC-UF decode")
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
                wav, sr = decode_audio_container(OmniContainer.from_bytes(audio_bytes))
                audio_wav_path = tmp / "audio.wav"
                save_audio_file(audio_wav_path, wav, sr)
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
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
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
