"""Unified Neural Video Codec (.omni) with full 4K + 10-bit HDR (HLG/PQ/BT.2020) preservation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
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
    sanitize_ffmpeg_color_tags,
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
from omnicodec.neural._pg_fast import same_device
from omnicodec.router import RouteDecision, probe_video, route_video

_VIDEO_UF_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "sha8": "", "model": None}
_VIDEO_UF_ARCHIVE: dict[str, Any] = {}  # sha8 -> cached model (max 2) for bit-exact hot-swap safety
_VIDEO_V5_REF_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "model": None}
_VIDEO_PROGRESS_TLS = threading.local()

_FFMPEG_CAP_LOCK = threading.Lock()
_FFMPEG_ENCODERS_TEXT: dict[str, str] = {}
_FFMPEG_ENCODER_PIXFMTS: dict[tuple[str, str], set[str]] = {}
_FFMPEG_ENCODER_PROBE_CACHE: dict[tuple[str, str, str], bool] = {}


def _clear_ffmpeg_encoder_cache() -> None:
    with _FFMPEG_CAP_LOCK:
        _FFMPEG_ENCODERS_TEXT.clear(); _FFMPEG_ENCODER_PIXFMTS.clear(); _FFMPEG_ENCODER_PROBE_CACHE.clear()


def _sanitize_fps(fps: Any, default: float = 30.0) -> float:
    try:
        v = float(fps)
    except (TypeError, ValueError):
        return float(default)
    return min(240.0, max(0.1, v)) if (math.isfinite(v) and v > 0.0) else float(default)


def _format_ffmpeg_stderr(stderr_text: str, max_chars: int = 1600) -> str:
    txt = (stderr_text or "").strip()
    return txt if len(txt) <= max_chars else ("…" + txt[-max_chars:])


def _run_ffmpeg_checked(cmd: list[str], desc: str, timeout: int | None = None) -> None:
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=timeout)
    if res.returncode != 0:
        err = _format_ffmpeg_stderr(res.stderr)
        raise RuntimeError(f"{desc} (exit {res.returncode}): {err}" if err else f"{desc} (exit {res.returncode})")


def _probe_ffmpeg_encoder(encoder: str, pix_fmt: str, extra_args: list[str] | None = None, ffmpeg_bin: str | None = None) -> bool:
    """Verify `encoder` + `pix_fmt` actually opens and encodes a 1-frame rawvideo pipe at runtime."""
    fb = ffmpeg_bin or shutil.which("ffmpeg") or "ffmpeg"
    key = (fb, encoder, pix_fmt)
    with _FFMPEG_CAP_LOCK:
        if key in _FFMPEG_ENCODER_PROBE_CACHE:
            return _FFMPEG_ENCODER_PROBE_CACHE[key]
        compiled, fmts = _FFMPEG_ENCODERS_TEXT.get(fb), _FFMPEG_ENCODER_PIXFMTS.get((fb, encoder))
    ok = False
    if not (encoder.endswith("_nvenc") and os.environ.get("OMNI_DISABLE_NVENC", "").strip().lower() in {"1", "true", "yes"}):
        if compiled is None:
            try:
                compiled = subprocess.check_output([fb, "-hide_banner", "-encoders"], text=True, stderr=subprocess.DEVNULL, timeout=5)
            except Exception:
                compiled = ""
            with _FFMPEG_CAP_LOCK:
                _FFMPEG_ENCODERS_TEXT[fb] = compiled
        if compiled and encoder in compiled:
            if fmts is None:
                fmts = set()
                try:
                    for ln in subprocess.check_output([fb, "-hide_banner", "-h", f"encoder={encoder}"], text=True, stderr=subprocess.DEVNULL, timeout=5).splitlines():
                        if "Supported pixel formats:" in ln:
                            fmts.update(ln.split("Supported pixel formats:", 1)[1].strip().split())
                            break
                except Exception:
                    pass
                with _FFMPEG_CAP_LOCK:
                    _FFMPEG_ENCODER_PIXFMTS[(fb, encoder)] = fmts
            if not fmts or pix_fmt in fmts:
                nbytes = 256 * 256 * (3 if pix_fmt in {"p010le", "yuv420p10le"} else 3 // 2)
                if pix_fmt not in {"p010le", "yuv420p10le"}:
                    nbytes = (256 * 256 * 3) // 2
                cmd = [fb, "-hide_banner", "-v", "error", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", "256x256", "-r", "25", "-i", "pipe:0", "-frames:v", "1", "-c:v", encoder, *(extra_args or []), "-pix_fmt", pix_fmt, "-f", "null", "-"]
                try:
                    ok = subprocess.run(cmd, input=b"\x00" * nbytes, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=6).returncode == 0
                except Exception:
                    ok = False
    with _FFMPEG_CAP_LOCK:
        _FFMPEG_ENCODER_PROBE_CACHE[key] = ok
    return ok


def _mark_ffmpeg_encoder_broken(encoder: str, pix_fmt: str, ffmpeg_bin: str | None = None) -> None:
    with _FFMPEG_CAP_LOCK:
        _FFMPEG_ENCODER_PROBE_CACHE[(ffmpeg_bin or shutil.which("ffmpeg") or "ffmpeg", encoder, pix_fmt)] = False


def _select_ffmpeg_video_encoder(is_hdr: bool, use_cuda: bool, width: int, height: int) -> tuple[str, str, str | None]:
    """Return runtime-verified `(encoder, out_pix_fmt, direct_pix_fmt)` with HW->SW & 10-bit->8-bit fallback."""
    even = (width % 2 == 0 and height % 2 == 0)
    nv_h264 = use_cuda and even and 160 <= width <= 4096 and 160 <= height <= 4096
    nv_hevc = use_cuda and even and 160 <= width <= 8192 and 160 <= height <= 8192
    nv_f, x265_f, x264_f = ["-preset", "p4", "-rc", "vbr", "-cq", "18", "-b:v", "0"], ["-preset", "veryfast", "-crf", "17", "-x265-params", "log-level=error"], ["-preset", "veryfast", "-crf", "17"]
    cands = (
        [("hevc_nvenc", "p010le", "p010le", nv_f, nv_hevc), ("libx265", "yuv420p10le", None, x265_f, True), ("libx265", "yuv420p", None, x265_f, True), ("h264_nvenc", "nv12", "nv12", nv_f, nv_h264), ("libx264", "yuv420p", None, x264_f, True), ("libopenh264", "yuv420p", None, [], True), ("mpeg4", "yuv420p", None, [], True)]
        if is_hdr else
        [("h264_nvenc", "nv12", "nv12", nv_f, nv_h264), ("libx264", "yuv420p", None, x264_f, True), ("libx265", "yuv420p", None, x265_f, True), ("libopenh264", "yuv420p", None, [], True), ("mpeg4", "yuv420p", None, [], True)]
    )
    for enc, out_pf, direct_pf, flg, allowed in cands:
        if allowed and _probe_ffmpeg_encoder(enc, out_pf, extra_args=flg):
            return enc, out_pf, direct_pf
    return ("libx265", "yuv420p10le", None) if is_hdr else ("libx264", "yuv420p", None)


class _FFmpegFramePipe:
    """Deadlock-free rawvideo pipe writer with temp-file stderr capture and fail-fast BrokenPipe detection."""

    def __init__(self, cmd: list[str], stderr_log: Path, async_write: bool = True) -> None:
        import queue as _queue
        self._q_mod, self._log, self._async = _queue, stderr_log, async_write
        self._stderr_f = stderr_log.open("wb")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._stderr_f)
        assert self.proc.stdin is not None
        self.write_err: list[BaseException] = []
        self._q: _queue.Queue[bytes | None] = _queue.Queue(maxsize=64)
        self._t: threading.Thread | None = None
        if async_write:
            def _loop() -> None:
                try:
                    assert self.proc.stdin is not None
                    while (item := self._q.get()) is not None:
                        self.proc.stdin.write(item)
                except BaseException as exc:
                    self.write_err.append(exc)
            self._t = threading.Thread(target=_loop, daemon=True)
            self._t.start()

    def write(self, data: bytes) -> None:
        if not self._async:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write(data)
            except BaseException as exc:
                self.write_err.append(exc)
                raise RuntimeError("__ffmpeg_pipe_abort__") from exc
            return
        while True:
            if self.write_err:
                raise RuntimeError("__ffmpeg_pipe_abort__")
            if self._t is not None and not self._t.is_alive():
                self.write_err.append(BrokenPipeError("ffmpeg writer stopped unexpectedly"))
                raise RuntimeError("__ffmpeg_pipe_abort__")
            try:
                self._q.put(data, timeout=0.2)
                return
            except self._q_mod.Full:
                continue

    def close(self, aborted: bool = False) -> tuple[int, str]:
        if self._t is not None and self._t.is_alive():
            if self.write_err or aborted:
                while not self._q.empty():
                    try:
                        self._q.get_nowait()
                    except self._q_mod.Empty:
                        break
            try:
                self._q.put(None, timeout=0.5)
            except self._q_mod.Full:
                pass
            self._t.join(timeout=5.0)
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            rc = self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            rc = self.proc.wait()
        self._stderr_f.close()
        txt = _format_ffmpeg_stderr(self._log.read_text("utf-8", "replace")) if self._log.exists() else ""
        return rc, txt


def _mux_hevc_nals(raw_h265: Path, out_p: Path, hdr_payload: dict[str, Any], cm: dict[str, Any], fps: float, audio_wav: Path | None, *, use_mov: bool = False, seg_fmt: str | None = None, t_start: float = 0.0, frame_offset: int = 0) -> None:
    inj_h265 = raw_h265.with_name(raw_h265.stem + "_inj.h265")
    inject_hevc_hdr_nals(raw_h265, inj_h265, hdr_payload, frame_offset=frame_offset)
    cs_m, cp_m, ct_m = sanitize_ffmpeg_color_tags(cm)
    mcmd = ["ffmpeg", "-y", "-v", "error", "-r", f"{fps:.6f}", "-i", str(inj_h265)]
    if audio_wav is not None and audio_wav.exists() and audio_wav.stat().st_size > 44:
        mcmd += ["-i", str(audio_wav), "-c:a", "aac", "-b:a", "320k", *(["-shortest"] if seg_fmt else [])]
    mcmd += ["-c:v", "copy", "-tag:v", "hvc1", "-color_range", ffmpeg_mux_range(str(cm.get("color_range") or "tv")), "-colorspace", cs_m, "-color_primaries", cp_m, "-color_trc", ct_m]
    if seg_fmt == "ts":
        mcmd += ["-output_ts_offset", f"{t_start:.6f}", "-f", "mpegts", str(out_p)]
    elif seg_fmt:
        mcmd += ["-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(out_p)]
    else:
        mcmd += [*(["-f", "mov"] if use_mov else []), "-movflags", "+faststart", str(out_p)]
    _run_ffmpeg_checked(mcmd, desc="ffmpeg HDR HEVC muxing failed")


def _get_video_v5_refiner(use_refiner: bool | None = None) -> Any | None:
    """Load optional OmniVideo-V5 TemporalStaticLockRefinerV5 ONLY when explicitly opted in.

    Disabled by default to match benchmarked OmniVideo-V5.4 (`refiner=None`);
    opt in via `use_refiner=True` or `OMNI_VIDEO_REFINER=1`.
    """
    enabled = (
        os.environ.get("OMNI_VIDEO_REFINER", "0").strip().lower() in {"1", "true", "yes"}
        if use_refiner is None
        else bool(use_refiner)
    )
    if not enabled:
        return None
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


def _get_video_dcvc_uf_model(target_sha8: str | None = None, target_device: Any | None = None) -> tuple[Any | None, str]:
    from omnicodec.neural.video_dcvc_uf import OmniVideoDCVCUF, find_video_dcvc_uf_checkpoint

    dev = target_device if target_device is not None else get_device()
    if target_sha8 and target_sha8 in _VIDEO_UF_ARCHIVE:
        m = _VIDEO_UF_ARCHIVE[target_sha8]
        if not same_device(next(m.parameters()).device, dev):
            m.to(dev); m.enable_fast_inference()
        return m, target_sha8
    arch_dir = Path(tempfile.gettempdir()) / "omnicodec_ckpt_archive"
    if target_sha8:
        arch_p = arch_dir / f"omni_video_dcvc_uf_{target_sha8}.pt"
        if arch_p.exists() and arch_p.stat().st_size > 20_000_000:
            m = OmniVideoDCVCUF.load_checkpoint(arch_p, device=dev)
            m.enable_fast_inference()
            if len(_VIDEO_UF_ARCHIVE) >= 2: _VIDEO_UF_ARCHIVE.clear()
            _VIDEO_UF_ARCHIVE[target_sha8] = m
            return m, target_sha8

    p = find_video_dcvc_uf_checkpoint()
    if p is None:
        return None, ""
    mt = p.stat().st_mtime
    if _VIDEO_UF_CACHE["path"] != str(p) or _VIDEO_UF_CACHE["mtime"] != mt:
        sha8 = _file_sha8(p)
        if not os.environ.get("SPACE_ID"):
            try:
                arch_dir.mkdir(parents=True, exist_ok=True)
                dst = arch_dir / f"omni_video_dcvc_uf_{sha8}.pt"
                if not dst.exists(): shutil.copy2(p, dst)
                snaps = sorted(arch_dir.glob("omni_video_dcvc_uf_*.pt"), key=lambda q: q.stat().st_mtime, reverse=True)
                for old in snaps[24:]: old.unlink(missing_ok=True)
            except Exception:
                pass
        m = OmniVideoDCVCUF.load_checkpoint(p, device=dev)
        m.enable_fast_inference()
        _VIDEO_UF_CACHE.update({"path": str(p), "mtime": mt, "sha8": sha8, "model": m})
        if len(_VIDEO_UF_ARCHIVE) >= 2: _VIDEO_UF_ARCHIVE.clear()
        _VIDEO_UF_ARCHIVE[sha8] = m
    elif _VIDEO_UF_CACHE["model"] is not None:
        m = _VIDEO_UF_CACHE["model"]
        if not same_device(next(m.parameters()).device, dev):
            m.to(dev); m.enable_fast_inference()
    return _VIDEO_UF_CACHE["model"], str(_VIDEO_UF_CACHE["sha8"])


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
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    est_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    ok0, bgr0 = cap.read()
    cap.release()
    if ok0 and bgr0 is not None:
        height, width = int(bgr0.shape[0]), int(bgr0.shape[1])
    if width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0.0:
        try:
            vs = next((s for s in probe_video(orig_p).get("streams", []) if s.get("codec_type") == "video"), None)
            if vs is not None:
                if width <= 0 or height <= 0:
                    pw, ph = int(vs.get("width") or 0), int(vs.get("height") or 0)
                    rot = next((int(round(float(sd["rotation"]))) for sd in (vs.get("side_data_list") or []) if "rotation" in sd), 0)
                    width, height = (ph, pw) if abs(rot) % 180 == 90 else (pw, ph)
                if not math.isfinite(fps) or fps <= 0.0:
                    rt = str(vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "30/1")
                    fps = (float(rt.split("/")[0]) / float(rt.split("/")[1])) if ("/" in rt and float(rt.split("/")[1]) > 0) else float(rt)
                if est_frames <= 1 and vs.get("nb_frames"):
                    est_frames = max(1, int(vs["nb_frames"]))
        except Exception:
            pass
    if width <= 0 or height <= 0:
        raise ValueError(f"Empty or unreadable video file: {orig_p}")
    fps = _sanitize_fps(fps, default=30.0)
    if max(width, height) <= max_dim:
        ew, eh = max(2, (width // 2) * 2), max(2, (height // 2) * 2)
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
        frame_bytes, vf_str, shape_tail, dt = ew * eh * 3 // 2, f"scale={ew}:{eh},format=nv12", (eh * 3 // 2, ew), np.uint8
    elif pix_fmt == "p010le":
        frame_bytes, vf_str, shape_tail, dt = ew * eh * 3, f"scale={ew}:{eh},format=p010le", (eh * 3 // 2, ew), np.uint16
    else:
        frame_bytes = ew * eh * 3
        vf_str = f"scale={ew}:{eh}:in_color_matrix={in_mat}:in_range={in_rng}:out_range=full:flags=accurate_rnd+full_chroma_int,format=rgb24"
        shape_tail, dt = (eh, ew, 3), np.uint8
    cmd = ["ffmpeg", "-v", "error", "-threads", "0", "-i", str(orig_p), "-vf", vf_str, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"]
    stderr_f = tempfile.TemporaryFile(mode="w+b")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_f)
    assert proc.stdout is not None
    read_bytes = max(frame_bytes * 8, min(64 * 1024 * 1024, frame_bytes * gop_frames))
    cur: list[np.ndarray] = []
    saw_blank, rem, yielded_any, natural_eof = False, b"", False, False
    def _luma_s(fr: np.ndarray) -> np.ndarray:
        if pix_fmt == "nv12": return fr[:eh:8, ::8].astype(np.float32)
        if pix_fmt == "p010le": return (fr[:eh:8, ::8] >> 8).astype(np.float32)
        return fr[::8, ::8].astype(np.float32)
    try:
        while True:
            buf = proc.stdout.read(read_bytes)
            if not buf:
                natural_eof = True
                break
            data = rem + buf if rem else buf
            n_full = len(data) // frame_bytes
            if n_full > 0:
                arr = np.frombuffer(data[: n_full * frame_bytes], dtype=dt).reshape(n_full, *shape_tail).copy()
                for i in range(n_full):
                    fr = arr[i]
                    a_s = _luma_s(fr)
                    a_std = float(a_s.std())
                    if len(cur) >= 9:
                        b_s, k_s = _luma_s(cur[-1]), _luma_s(cur[0])
                        diff_prev = np.abs(a_s - b_s)
                        mad_prev, mad_kf = float(diff_prev.mean()), float(np.abs(a_s - k_s).mean())
                        hard_cut = mad_prev > 35.0 or (mad_prev > 4.0 and float((diff_prev > 75.0).mean()) > 0.02)
                        fade_in = saw_blank and a_std > 16.0 and mad_prev < 12.0 and len(cur) >= 16
                        scene_repl = False
                        if (not hard_cut) and (not fade_in) and len(cur) >= 25 and mad_kf > 18.0 and mad_prev < 10.0:
                            a0, k0 = a_s - a_s.mean(), k_s - k_s.mean()
                            corr_kf = float((a0 * k0).sum() / (float(np.sqrt((a0 * a0).sum() * (k0 * k0).sum())) + 1e-6))
                            scene_repl = corr_kf < 0.15
                        if hard_cut or fade_in or scene_repl:
                            yielded_any = True
                            yield cur
                            cur = []
                            saw_blank = False
                    if a_std < 8.0 and len(cur) >= 4:
                        saw_blank = True
                    cur.append(fr)
                    if len(cur) == gop_frames:
                        yielded_any = True
                        yield cur
                        cur = []
                        saw_blank = False
            rem = data[n_full * frame_bytes :]
        if cur:
            yielded_any = True
            yield cur
    finally:
        try:
            proc.stdout.close()
        except OSError:
            pass
        try:
            rc = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
        stderr_f.seek(0)
        err_txt = _format_ffmpeg_stderr(stderr_f.read().decode("utf-8", "replace"))
        stderr_f.close()
        if natural_eof and not yielded_any and rc != 0:
            raise RuntimeError(f"ffmpeg video frame read failed (exit {rc}): {err_txt or 'no stderr'}")


def compute_optimal_gop_chunks(fps: float, ew: int, eh: int) -> int:
    """Choose resolution-aware GOP length (8-frame chunks): ~5s <=1080p, ~3s 1440p, ~2.2s 4K for bounded RAM/GPU."""
    from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY
    mp = (int(ew) * int(eh)) / 1_000_000.0
    if mp > 5.0: return max(6, min(10, int(round((float(fps) * 2.2 - 1.0) / float(HT_FRAME_DELAY)))))
    if mp > 2.5: return max(8, min(14, int(round((float(fps) * 3.0 - 1.0) / float(HT_FRAME_DELAY)))))
    return max(12, min(24, int(round((float(fps) * 5.0 - 1.0) / float(HT_FRAME_DELAY)))))


def _rans_pool_workers() -> int:
    return max(2, min(4, (os.cpu_count() or 4) // 2))


def _make_progress_emitter(progress_cb: Callable[[float, str], None] | None, report_progress: bool, progress_range: tuple[float, float]):
    p_lo, p_hi = float(progress_range[0]), float(progress_range[1])
    if progress_cb is None and not report_progress:
        return None
    def _emit(frac: float, msg: str) -> None:
        pct = p_lo + (p_hi - p_lo) * max(0.0, min(1.0, frac))
        if progress_cb is not None:
            try: progress_cb(pct, msg)
            except Exception: pass
        else: _report_video_progress(pct, msg)
    return _emit


def _encode_video_gops_core(
    model: Any, gop_iter: Any, ew: int, eh: int, quality: int, color_meta: dict[str, Any],
    use_nv12: bool, est_frames: int = 1, report_progress: bool = True, in_pix_fmt: str | None = None,
    preview_write_fn: Callable[[bytes], Any] | None = None, preview_pix_fmt: str | None = None,
    timings: dict[str, float] | None = None, progress_cb: Callable[[float, str], None] | None = None,
    progress_range: tuple[float, float] = (4.0, 94.0), frame_offset: int = 0, total_frames_all: int | None = None, segment_label: str = "",
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Shared neural GOP encoder used by streaming `encode_video_dcvc_uf` and decoupled staging."""
    from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, quality_to_dcvc_qp, ycbcr_to_rgb
    from omnicodec.neural.video_fast_gpu import dcvc_ycbcr_to_nv12_bytes, nv12_batch_to_dcvc_ycbcr, p010le_batch_to_dcvc_ycbcr

    dev, qp = next(model.parameters()).device, quality_to_dcvc_qp(int(quality))
    pf = in_pix_fmt or ("nv12" if use_nv12 else "rgb24")
    in_mat = ffmpeg_swscale_matrix(str(color_meta.get("color_space") or ("bt2020nc" if color_meta.get("is_hdr") else "bt709")))
    batch_gops = _optimal_gop_batch(dev, ew, eh, compiled=bool(getattr(model, "_compiled", False)))
    nv12_full = ffmpeg_swscale_range(str(color_meta.get("color_range") or "tv")) == "full"
    gops_out: list[dict[str, Any]] = []
    n_total, frames_encoded, total_chunks, est_seg_frames = 0, 0, 0, max(1, int(est_frames))
    tot_f_disp, prefix = max(est_seg_frames, int(total_frames_all or est_seg_frames)), (f"{segment_label} · " if segment_label else "")
    _emit = _make_progress_emitter(progress_cb, report_progress, progress_range)
    rans_pool, pending_gop, eof, it = ThreadPoolExecutor(max_workers=_rans_pool_workers()), None, False, iter(gop_iter)
    def _to_yc_batch(arr_np: np.ndarray) -> torch.Tensor:
        if pf == "nv12":
            return nv12_batch_to_dcvc_ycbcr(torch.from_numpy(arr_np).to(dev, non_blocking=True), eh, ew, full_range=nv12_full, dtype=torch.float32)
        if pf == "p010le":
            return p010le_batch_to_dcvc_ycbcr(torch.from_numpy(arr_np.view(np.int16)).to(dev, non_blocking=True), eh, ew, full_range=nv12_full, matrix=in_mat, dtype=torch.float32)
        raise RuntimeError(f"Unsupported YUV pix_fmt: {pf}")
    try:
        while not eof or pending_gop is not None:
            cur_frames: list[list[np.ndarray]] = []
            if pending_gop is not None:
                cur_frames.append(pending_gop); pending_gop = None
            while len(cur_frames) < batch_gops and not eof:
                try: nxt = next(it)
                except StopIteration: eof = True; break
                if cur_frames:
                    c0 = (max(0, len(cur_frames[0]) - 1) + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY
                    cn = (max(0, len(nxt) - 1) + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY
                    if cn != c0: pending_gop = nxt; break
                cur_frames.append(nxt)
            if not cur_frames: break
            b_sz = len(cur_frames)
            n_total += sum(len(gf) for gf in cur_frames)
            g0_chunks = (max(0, len(cur_frames[0]) - 1) + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY
            if _emit is not None:
                _emit(frames_encoded / float(max(est_seg_frames, frames_encoded + 1)), f"Encoding {prefix}keyframe {len(gops_out) + 1}…")
            t_kf0 = time.perf_counter()
            if pf in {"nv12", "p010le"}:
                kf_yc = _to_yc_batch(np.stack([gf[0] for gf in cur_frames], axis=0))[:, :, :eh, :ew]
                kf_rgb_np = ycbcr_to_rgb(kf_yc + 0.5, clamp=True).mul_(255.0).round().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                kf_in_list = [kf_rgb_np[bi] for bi in range(b_sz)]
            else:
                kf_in_list = [gf[0] for gf in cur_frames]
            kf_bytes_b, kf_rec_t = encode_video_keyframes_batch(kf_in_list, quality=int(quality), r_pool=rans_pool)
            kf_rec_dev = kf_rec_t.to(dev, non_blocking=True)
            if g0_chunks > 0:
                model.set_keyframe_rgb(kf_rec_dev)
            frames_encoded += b_sz
            if timings is not None: timings["kf_ms"] = timings.get("kf_ms", 0.0) + (time.perf_counter() - t_kf0) * 1000.0
            prev_bufs: list[list[bytes]] = [[] for _ in range(b_sz)]
            if preview_write_fn is not None and preview_pix_fmt:
                t_p0 = time.perf_counter()
                for bi in range(b_sz):
                    if preview_pix_fmt in {"nv12", "p010le"}:
                        fb0 = _gpu_rgb_to_yuv_frames(kf_rec_dev[bi : bi + 1], color_meta, preview_pix_fmt)
                    else:
                        fb0 = kf_rec_dev[bi].detach().float().mul(255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy().tobytes()
                    preview_write_fn(fb0) if b_sz == 1 else prev_bufs[bi].append(fb0)
                if timings is not None: timings["prev_ms"] = timings.get("prev_ms", 0.0) + (time.perf_counter() - t_p0) * 1000.0
            per_gop_futs: list[list[Any]] = [[] for _ in range(b_sz)]
            per_gop_done: list[list[bytes]] = [[] for _ in range(b_sz)]
            per_gop_valids: list[list[int]] = [[] for _ in range(b_sz)]
            per_gop_resets: list[list[bool]] = [[] for _ in range(b_sz)]
            want_prev = preview_write_fn is not None and bool(preview_pix_fmt)
            max_inflight = 2 if (ew * eh > 4_000_000) else 4
            for c_idx in range(g0_chunks):
                dt_b = np.uint16 if pf == "p010le" else np.uint8
                batch_np = np.empty((b_sz, HT_FRAME_DELAY, eh * 3 // 2, ew) if pf in {"nv12", "p010le"} else (b_sz, HT_FRAME_DELAY, eh, ew, 3), dtype=dt_b)
                chunk_frames = 0
                for bi, gf in enumerate(cur_frames):
                    f_start, f_end = 1 + c_idx * HT_FRAME_DELAY, min(len(gf), 1 + (c_idx + 1) * HT_FRAME_DELAY)
                    valid = f_end - f_start
                    chunk_frames += valid
                    per_gop_valids[bi].append(valid)
                    for fi in range(valid): batch_np[bi, fi] = gf[f_start + fi]
                    for fi in range(valid, HT_FRAME_DELAY): batch_np[bi, fi] = gf[f_end - 1]
                reset_mem = (c_idx + 1) % 10 == 0 and (c_idx + 1) < g0_chunks
                for bi in range(b_sz): per_gop_resets[bi].append(reset_mem)
                t_dc0 = time.perf_counter()
                if pf in {"nv12", "p010le"}:
                    yc_flat = _to_yc_batch(batch_np.reshape(b_sz * HT_FRAME_DELAY, eh * 3 // 2, ew))
                    out_c = model.compress_chunk_batch(None, qp=qp, reset_feature_memory=reset_mem, r_pool=rans_pool, ycbcr_pre=(yc_flat.reshape(b_sz, HT_FRAME_DELAY * 3, yc_flat.shape[2], yc_flat.shape[3]), eh, ew), return_recon_ycbcr=want_prev)
                    del yc_flat
                else:
                    batch_t = torch.from_numpy(batch_np).to(dev, non_blocking=True).permute(0, 1, 4, 2, 3).float().mul_(1.0 / 255.0)
                    out_c = model.compress_chunk_batch(batch_t, qp=qp, reset_feature_memory=reset_mem, r_pool=rans_pool, return_recon_ycbcr=want_prev)
                    del batch_t
                del batch_np
                if timings is not None: timings["dcvc_ms"] = timings.get("dcvc_ms", 0.0) + (time.perf_counter() - t_dc0) * 1000.0
                futs, rec_yc = out_c if want_prev else (out_c, None)
                if want_prev and rec_yc is not None:
                    t_p0 = time.perf_counter()
                    for bi in range(b_sz):
                        if (valid := per_gop_valids[bi][-1]) > 0:
                            if preview_pix_fmt == "nv12" and not color_meta.get("is_hdr") and in_mat == "bt709":
                                fb = dcvc_ycbcr_to_nv12_bytes(rec_yc[bi, :valid], eh, ew, full_range=nv12_full)
                            else:
                                rgb_v = ycbcr_to_rgb(rec_yc[bi, :valid].float() + 0.5, clamp=True)[:, :, :eh, :ew]
                                fb = _gpu_rgb_to_yuv_frames(rgb_v, color_meta, preview_pix_fmt) if preview_pix_fmt in {"nv12", "p010le"} else rgb_v.mul(255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy().tobytes()
                            preview_write_fn(fb) if b_sz == 1 else prev_bufs[bi].append(fb)
                    if timings is not None: timings["prev_ms"] = timings.get("prev_ms", 0.0) + (time.perf_counter() - t_p0) * 1000.0
                for bi in range(b_sz):
                    per_gop_futs[bi].append(futs[bi])
                    if len(per_gop_futs[bi]) > max_inflight:
                        per_gop_done[bi].append(per_gop_futs[bi].pop(0).result())
                total_chunks += b_sz
                frames_encoded += chunk_frames
                if _emit is not None:
                    shown_f = min(tot_f_disp, frame_offset + frames_encoded)
                    _emit(frames_encoded / float(max(est_seg_frames, frames_encoded)), f"Encoding {prefix}frames {shown_f} / {tot_f_disp}")
            for bi in range(b_sz):
                for fb in prev_bufs[bi]:
                    if preview_write_fn is not None: preview_write_fn(fb)
                per_gop_done[bi].extend(f.result() for f in per_gop_futs[bi])
                gops_out.append({"i_frame": kf_bytes_b[bi], "chunks": per_gop_done[bi], "valids": per_gop_valids[bi], "resets": per_gop_resets[bi]})
            if hasattr(model, "clear_dpb"): model.clear_dpb()
    finally:
        rans_pool.shutdown(wait=True)
    return gops_out, n_total, total_chunks, qp


def encode_video_dcvc_uf(
    video_path: str | Path,
    quality: int = 50,
    gop_chunks: int | None = None,
    max_dim: int = 3840,
) -> tuple[OmniContainer, RouteDecision]:
    """Unified Neural Video Codec: Streaming-Overlapped OmniImage-V5.5 keyframes + Batched BF16 OmniVideo-V5.4 DCVC-UF HT-L + OmniAudio-V7."""
    import queue as _queue
    from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY

    model, model_sha8 = _get_video_dcvc_uf_model()
    if model is None:
        raise FileNotFoundError("models/omni_video_dcvc_uf.pt not found — run Stage 3 DCVC-UF first.")

    orig_p = Path(video_path)
    orig_size = orig_p.stat().st_size
    _report_video_progress(2.0, "Reading video stream & extracting soundtrack…")

    dev = next(model.parameters()).device
    if dev.type == "mps":
        audio_pool, audio_fut, audio_omni_seq = None, None, _extract_and_compress_audio(orig_p, quality, False)
    else:
        audio_pool = ThreadPoolExecutor(max_workers=1)
        audio_fut, audio_omni_seq = audio_pool.submit(_extract_and_compress_audio, orig_p, quality, False), None

    color_meta = probe_video_color_info(orig_p)
    hdr_blob = extract_video_hdr_payload(orig_p, color_meta)
    width, height, ew, eh, fps, est_frames = _probe_video_encode_dims(orig_p, max_dim=max_dim)
    eff_gop_chunks = int(gop_chunks) if gop_chunks is not None else compute_optimal_gop_chunks(fps, ew, eh)
    gop_frames = 1 + eff_gop_chunks * HT_FRAME_DELAY
    batch_gops = _optimal_gop_batch(dev, ew, eh, compiled=bool(getattr(model, "_compiled", False)))
    fast_nv12 = bool(dev.type == "cuda" and not bool(color_meta.get("is_hdr")) and ffmpeg_swscale_matrix(str(color_meta.get("color_space") or "bt709")) == "bt709" and ew % 2 == 0 and eh % 2 == 0)

    gop_q: _queue.Queue[list[np.ndarray] | None] = _queue.Queue(maxsize=2 if (ew * eh > 4_000_000) else max(2, batch_gops * 2))
    read_err: list[BaseException] = []

    def _reader() -> None:
        try:
            for gf in _iter_video_gops_stream(orig_p, ew, eh, gop_frames, color_meta, pix_fmt="nv12" if fast_nv12 else "rgb24"):
                gop_q.put(gf)
        except BaseException as exc:
            read_err.append(exc)
        finally:
            gop_q.put(None)

    def _q_iter():
        while (item := gop_q.get()) is not None:
            yield item

    reader_t = threading.Thread(target=_reader, daemon=True)
    reader_t.start()
    try:
        gops_out, n_total, total_chunks, qp = _encode_video_gops_core(model, _q_iter(), ew, eh, quality, color_meta, use_nv12=fast_nv12, est_frames=est_frames, report_progress=True)
    finally:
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
            f"Unified Neural Video (OmniImage-V5.5 {len(gops_out)} keyframes + "
            f"OmniVideo-V5.4 DCVC-UF {m_struct.upper()} {total_chunks}x8-frame zero-drift Rust rANS chunks, QP={qp})"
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
        model_id=f"omni-video-dcvc-uf-{m_struct}+omni-image-v5.5+omni-audio-v7",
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


def _first_decodable_audio_stream_index(video_path: Path) -> int | None:
    """Return index of first decodable audio stream (skipping undecodable tracks like Apple `apac`)."""
    for s in probe_video(video_path).get("streams", []):
        if s.get("codec_type") == "audio" and s.get("codec_name") and s.get("index") is not None:
            return int(s["index"])
    return None


def _has_audio_stream(video_path: Path) -> bool:
    return _first_decodable_audio_stream_index(video_path) is not None


def _extract_and_compress_audio(video_path: Path, quality: int, force_speech: bool = False) -> bytes | None:
    audio_idx = _first_decodable_audio_stream_index(video_path)
    if audio_idx is None:
        return None
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        _run_ffmpeg_checked(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(video_path),
                "-map", f"0:{audio_idx}", "-vn", "-ac", "1" if force_speech else "2", "-ar", "48000", tmp.name,
            ],
            desc="ffmpeg audio extraction failed",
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
        _run_ffmpeg_checked(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(video_path),
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2:in_range=full:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
                "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-color_range", "tv",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                str(out_mp4),
            ],
            desc="ffmpeg animated image normalization failed",
        )
        return out_mp4
    return video_path


def _build_ffmpeg_video_out_args(
    cm: dict[str, Any],
    enc_list: str = "",
    raw_hevc_inject: bool = False,
    gop_len: int | None = None,
    direct_pix_fmt: str | None = None,
    selected_encoder: str | None = None,
    out_pix_fmt: str | None = None,
    input_is_yuv: bool = False,
) -> list[str]:
    """Build exact color-space/range/HDR-preserving ffmpeg output flags (symmetric with _iter_video_gops_stream)."""
    is_hdr = bool(cm.get("is_hdr"))
    cs, cp, ct = sanitize_ffmpeg_color_tags(cm)
    sw_rng = ffmpeg_swscale_range(str(cm.get("color_range") or "tv"))
    mux_rng = ffmpeg_mux_range(str(cm.get("color_range") or "tv"))
    mat = ffmpeg_swscale_matrix(cs)
    if selected_encoder is not None:
        enc = selected_encoder
        out_pf = out_pix_fmt or ("p010le" if enc == "hevc_nvenc" else ("yuv420p10le" if (is_hdr and enc == "libx265") else ("nv12" if enc == "h264_nvenc" else "yuv420p")))
    elif is_hdr:
        enc = "hevc_nvenc" if "hevc_nvenc" in enc_list else "libx265"
        out_pf = out_pix_fmt or ("p010le" if enc == "hevc_nvenc" else "yuv420p10le")
    elif "h264_nvenc" in enc_list:
        enc = "h264_nvenc"
        out_pf = out_pix_fmt or (direct_pix_fmt or "yuv420p")
    else:
        enc = "libx264"
        out_pf = out_pix_fmt or "yuv420p"

    eff_inject = bool(raw_hevc_inject and enc in {"hevc_nvenc", "libx265"})
    if direct_pix_fmt:
        vf_args: list[str] = []
    elif input_is_yuv:
        vf_args = ["-vf", f"scale=trunc(iw/2)*2:trunc(ih/2)*2,format={out_pf},setparams=range={mux_rng}:colorspace={cs}:color_primaries={cp}:color_trc={ct}"]
    else:
        vf_args = ["-vf", f"scale=trunc(iw/2)*2:trunc(ih/2)*2:in_range=full:out_range={sw_rng}:out_color_matrix={mat}:flags=accurate_rnd+full_chroma_int,format={out_pf},setparams=range={mux_rng}:colorspace={cs}:color_primaries={cp}:color_trc={ct}"]
    color_flags = ["-color_range", mux_rng, "-colorspace", cs, "-color_primaries", cp, "-color_trc", ct]
    if enc == "hevc_nvenc":
        args = [*vf_args, "-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "18", "-b:v", "0", "-maxrate", "20M", "-bufsize", "40M", "-pix_fmt", out_pf]
        args += ["-bf", "0"] if eff_inject else ["-tag:v", "hvc1"]
    elif enc == "libx265":
        x265_p = "log-level=error:bframes=0" if eff_inject else "log-level=error"
        args = [*vf_args, "-c:v", "libx265", "-preset", "ultrafast", "-crf", "17", "-x265-params", x265_p, "-pix_fmt", out_pf]
        if not eff_inject:
            args += ["-tag:v", "hvc1"]
    elif enc == "h264_nvenc":
        args = [*vf_args, "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "18", "-b:v", "0", "-maxrate", "14M", "-bufsize", "28M", "-pix_fmt", direct_pix_fmt or out_pf]
    elif enc == "libx264":
        args = [*vf_args, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "17", "-pix_fmt", out_pf]
    else:
        args = [*vf_args, "-c:v", enc, "-pix_fmt", out_pf]
    if gop_len is not None:
        args += ["-g", str(max(1, gop_len))]
        if enc != "libopenh264":
            args += ["-keyint_min", str(max(1, gop_len))]
    return args + color_flags


def encode_video_file(
    video_path: str | Path,
    quality: int = 50,
    route_override: str | None = None,
    photo_engine: str = "auto",
    _allow_scene_split: bool = False,
) -> tuple[OmniContainer, RouteDecision]:
    """Unified Video Codec: ZERO content-category routers; standard GOP scene-cut I-frame placement.
    Routes directly to Pure Neural OmniVideo-V5.4 DCVC-UF HT-L (120.54M) + OmniImage-V5.5 keyframes + OmniAudio-V7.
    Raises RuntimeError if neural weights are missing (ZERO silent classical AV1 fallback).
    """
    _ = (photo_engine, _allow_scene_split)
    orig_p = Path(video_path)
    ro = (route_override or "").lower().strip()
    if ro and ro not in {"dcvc_uf", "dcvc-uf", "dcvc", "neural"}:
        route_video(orig_p, override=route_override)
    with tempfile.TemporaryDirectory() as norm_dir:
        src_p = _normalize_animated_or_hdr_video(orig_p, Path(norm_dir))
        try:
            return encode_video_dcvc_uf(src_p, quality=quality)
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Missing models/omni_video_dcvc_uf.pt required for OmniVideo-V5.4 encoding (zero silent AV1 fallback)."
            ) from exc


def _decode_video_gops_core(
    model: Any, gops_list: list[dict[str, Any]], ew: int, eh: int, cm: dict[str, Any], extra: dict[str, Any],
    pix_fmt: str | None, write_fn: Callable[[bytes], Any], use_refiner: bool | None = None, report_progress: bool = True,
    timings: dict[str, float] | None = None, progress_cb: Callable[[float, str], None] | None = None,
    progress_range: tuple[float, float] = (6.0, 94.0), frame_offset: int = 0, total_frames_all: int | None = None, segment_label: str = "",
) -> int:
    """Shared neural GOP decoder writing raw frame bytes (`nv12`/`p010le`/`rgb24`) to any sink."""
    import struct as _struct
    from omnicodec.neural.video_rans import is_video_y_v5

    dev, is_hdr = next(model.parameters()).device, bool(cm.get("is_hdr"))
    direct_pix = pix_fmt if pix_fmt in {"nv12", "p010le"} else None
    batch_gops = _optimal_gop_batch(dev, ew, eh, compiled=bool(getattr(model, "_compiled", False)))
    rans_pool, frames_written = ThreadPoolExecutor(max_workers=_rans_pool_workers()), 0
    seg_frames = max(1, sum(1 + sum(int(v) for v in (g.get("valids") or [])) for g in gops_list))
    tot_f_disp, prefix = max(seg_frames, int(total_frames_all or seg_frames)), (f"{segment_label} · " if segment_label else "")
    _emit = _make_progress_emitter(progress_cb, report_progress, progress_range)
    try:
        g_idx, n_gops = 0, len(gops_list)
        if _emit is not None:
            _emit(0.0, f"Decoding {prefix}frames {frame_offset} / {tot_f_disp}…")
        while g_idx < n_gops:
            cur_gops, n_ch0 = [g_idx], len(gops_list[g_idx]["chunks"])
            while len(cur_gops) < batch_gops and (g_idx + len(cur_gops)) < n_gops and len(gops_list[g_idx + len(cur_gops)]["chunks"]) == n_ch0:
                cur_gops.append(g_idx + len(cur_gops))
            b_sz = len(cur_gops)
            has_v5_batch = any(
                len(bl) >= 13 and is_video_y_v5(bl[13 + _struct.unpack(">II", bl[5:13])[0] : 13 + _struct.unpack(">II", bl[5:13])[0] + _struct.unpack(">II", bl[5:13])[1]])
                for gi in cur_gops for bl in (gops_list[gi].get("chunks") or [])
            )
            all_v2_batch = all(len(bl) >= 5 and bool(bl[4] & 0x80) for gi in cur_gops for bl in (gops_list[gi].get("chunks") or []))
            t_kf0 = time.perf_counter()
            kf_t_batch = decode_video_keyframes_batch([gops_list[gi]["i_frame"] for gi in cur_gops], r_pool=rans_pool, quantize_u8=not has_v5_batch).to(dev, non_blocking=True)
            if kf_t_batch.shape[-2:] != (eh, ew):
                kf_t_batch = torch.nn.functional.interpolate(kf_t_batch, size=(eh, ew), mode="bilinear", align_corners=False)
            if n_ch0 > 0:
                model.set_keyframe_rgb(kf_t_batch)
            if timings is not None: timings["kf_ms"] = timings.get("kf_ms", 0.0) + (time.perf_counter() - t_kf0) * 1000.0
            v5_ref = _get_video_v5_refiner(use_refiner)
            direct_ycbcr_nv12 = bool(v5_ref is None and direct_pix == "nv12" and not is_hdr and all_v2_batch and n_ch0 > 0 and ffmpeg_swscale_matrix(str(cm.get("color_space") or "bt709")) == "bt709")
            nv12_full_dec = ffmpeg_swscale_range(str(cm.get("color_range") or "tv")) == "full"
            if direct_ycbcr_nv12:
                from omnicodec.neural.video_fast_gpu import dcvc_ycbcr_to_nv12_bytes
            prev_dec_b, prev_enh_b, qp_norm_v5 = kf_t_batch.float(), kf_t_batch.float(), float(extra.get("dcvc_qp", 32)) / 63.0
            if direct_pix:
                per_gop_frames: list[list[bytes]] = [[_gpu_rgb_to_yuv_frames(kf_t_batch[bi : bi + 1], cm, direct_pix)] for bi in range(b_sz)]
            else:
                kf_u8 = kf_t_batch.detach().float().mul(255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
                per_gop_frames = [[kf_u8[bi].tobytes()] for bi in range(b_sz)]
            frames_written += b_sz
            if b_sz == 1:
                write_fn(per_gop_frames[0].pop())
            next_pf = model.prefetch_rans_chunk_batch([gops_list[gi]["chunks"][0] for gi in cur_gops], r_pool=rans_pool) if n_ch0 > 0 else None
            for c_idx in range(n_ch0):
                blobs_c = [gops_list[gi]["chunks"][c_idx] for gi in cur_gops]
                cur_pf, next_pf = next_pf, (model.prefetch_rans_chunk_batch([gops_list[gi]["chunks"][c_idx + 1] for gi in cur_gops], r_pool=rans_pool) if (c_idx + 1) < n_ch0 else None)
                t_dc0 = time.perf_counter()
                batch_out = model.decompress_chunk_batch(blobs_c, reset_feature_memory=bool(gops_list[cur_gops[0]]["resets"][c_idx]), r_pool=rans_pool, prefetched_zy=cur_pf, return_stacked=not direct_ycbcr_nv12, return_ycbcr=direct_ycbcr_nv12)
                if timings is not None: timings["dcvc_ms"] = timings.get("dcvc_ms", 0.0) + (time.perf_counter() - t_dc0) * 1000.0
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
                        if (valid := int(gops_list[gi]["valids"][c_idx])) > 0:
                            fb = dcvc_ycbcr_to_nv12_bytes(batch_out[bi, :valid], eh, ew, full_range=nv12_full_dec)
                            frames_written += valid; write_fn(fb) if b_sz == 1 else per_gop_frames[bi].append(fb)
                elif direct_pix:
                    all_t = batch_out if isinstance(batch_out, torch.Tensor) else torch.stack([torch.cat(batch_out[bi], dim=0) for bi in range(b_sz)], dim=0)
                    for bi, gi in enumerate(cur_gops):
                        if (valid := int(gops_list[gi]["valids"][c_idx])) > 0:
                            fb = _gpu_rgb_to_yuv_frames(all_t[bi, :valid], cm, direct_pix)
                            frames_written += valid; write_fn(fb) if b_sz == 1 else per_gop_frames[bi].append(fb)
                else:
                    all_t = batch_out if isinstance(batch_out, torch.Tensor) else torch.stack([torch.cat(batch_out[bi], dim=0) for bi in range(b_sz)], dim=0)
                    all_u8 = all_t.detach().float().mul(255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 1, 3, 4, 2).contiguous().cpu().numpy()
                    for bi, gi in enumerate(cur_gops):
                        if (valid := int(gops_list[gi]["valids"][c_idx])) > 0:
                            fb = all_u8[bi, :valid].tobytes()
                            frames_written += valid; write_fn(fb) if b_sz == 1 else per_gop_frames[bi].append(fb)
                if _emit is not None:
                    shown_f = min(tot_f_disp, frame_offset + frames_written)
                    _emit(frames_written / float(max(seg_frames, frames_written)), f"Decoding {prefix}frames {shown_f} / {tot_f_disp}")
            for bi in range(b_sz):
                for fb in per_gop_frames[bi]:
                    write_fn(fb)
            if hasattr(model, "clear_dpb"): model.clear_dpb()
            g_idx += b_sz
    finally:
        rans_pool.shutdown(wait=True)
    return frames_written


def decode_video_container(
    container: OmniContainer,
    output_mp4_path: str | Path,
    neural_upscale_frames: bool = False,
    use_refiner: bool | None = None,
) -> Path:
    """Decode a video .omni container back into a standard playable .mp4 file."""
    out_path = Path(output_mp4_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header, extra = container.header, container.header.extra
    fps = _sanitize_fps(header.fps, default=24.0)
    base_stream = container.get_chunk(ChunkType.VIDEO_BASE_STREAM)
    if base_stream is None:
        raise ValueError("Missing VIDEO_BASE_STREAM chunk in video .omni container")
    if extra.get("codec") != "omni_video_dcvc_uf":
        raise ValueError("Unsupported legacy video stream; re-compress with OmniVideo-V5.4 (omni_video_dcvc_uf).")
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
    ew, eh, gops_list = int(rec["ew"]), int(rec["eh"]), (rec.get("gops") or [])
    if ew < 2 or eh < 2:
        raise ValueError(f"Invalid video dimensions in .omni container: {ew}x{eh}")
    if not gops_list:
        raise ValueError("Video .omni container contains no GOPs")
    dev = next(model.parameters()).device
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        audio_bytes = container.get_chunk(ChunkType.VIDEO_AUDIO_STREAM)
        audio_pool = None if dev.type == "mps" else ThreadPoolExecutor(max_workers=1)
        audio_fut, audio_wav_seq = None, None
        try:
            if audio_bytes:
                def _dec_audio() -> Path:
                    wav, sr = decode_audio_container(OmniContainer.from_bytes(audio_bytes))
                    ap = tmp / "audio.wav"
                    save_audio_file(ap, wav, sr)
                    return ap
                audio_fut = audio_pool.submit(_dec_audio) if audio_pool is not None else None
                audio_wav_seq = None if audio_pool is not None else _dec_audio()

            cm = extra.get("color_meta") or {}
            is_hdr = bool(cm.get("is_hdr"))
            hdr_payload = unpack_video_hdr_payload(container.get_chunk(ChunkType.VIDEO_HDR_METADATA))
            want_inject = bool(is_hdr and needs_hevc_nal_injection(hdr_payload))
            use_mov = needs_qt_mov_container(hdr_payload)
            raw_h265_path, has_audio_out = tmp / "video_raw.h265", (audio_fut is not None or audio_wav_seq is not None)
            allow_hw, inject_nals, video_only_path = (dev.type == "cuda"), False, out_path
            for attempt in range(2):
                sel_enc, out_pf, direct_pix = _select_ffmpeg_video_encoder(is_hdr=is_hdr, use_cuda=allow_hw, width=ew, height=eh)
                inject_nals = bool(want_inject and sel_enc in {"hevc_nvenc", "libx265"})
                video_only_path = raw_h265_path if inject_nals else ((tmp / "video_only.mp4") if has_audio_out else out_path)
                video_only_path.unlink(missing_ok=True)
                cs_in, cp_in, ct_in = sanitize_ffmpeg_color_tags(cm)
                in_cf = ["-color_range", ffmpeg_mux_range(str(cm.get("color_range") or "tv")), "-colorspace", cs_in, "-color_primaries", cp_in, "-color_trc", ct_in] if direct_pix else []
                cmd = [
                    "ffmpeg", "-y", "-v", "error", "-threads", "0",
                    "-f", "rawvideo", "-pix_fmt", direct_pix or "rgb24", "-s", f"{ew}x{eh}", "-r", f"{fps:.6f}",
                    *in_cf, "-i", "pipe:0",
                ] + _build_ffmpeg_video_out_args(cm, "", raw_hevc_inject=inject_nals, direct_pix_fmt=direct_pix, selected_encoder=sel_enc, out_pix_fmt=out_pf)
                cmd += (["-f", "hevc", str(video_only_path)] if inject_nals else (["-f", "mov", "-movflags", "+faststart", str(video_only_path)] if use_mov else ["-movflags", "+faststart", str(video_only_path)]))

                pipe = _FFmpegFramePipe(cmd, tmp / f"ffmpeg_encode_{attempt}.log", async_write=True)
                aborted = False
                try:
                    _decode_video_gops_core(model, gops_list, ew, eh, cm, extra, direct_pix or "rgb24", pipe.write, use_refiner=use_refiner, report_progress=True)
                except RuntimeError as exc:
                    if str(exc) != "__ffmpeg_pipe_abort__":
                        raise
                    aborted = True
                finally:
                    rc, stderr_txt = pipe.close(aborted=aborted)
                if not pipe.write_err and rc == 0:
                    break
                if attempt == 0 and sel_enc.endswith("_nvenc"):
                    _mark_ffmpeg_encoder_broken(sel_enc, out_pf)
                    allow_hw = False
                    continue
                if pipe.write_err:
                    raise RuntimeError(f"ffmpeg pipe write failed ({sel_enc}): {pipe.write_err[0]}" + (f": {stderr_txt}" if stderr_txt else ""))
                raise RuntimeError(f"ffmpeg video muxing failed during OmniVideo DCVC-UF decode ({sel_enc}, exit {rc})" + (f": {stderr_txt}" if stderr_txt else ""))

            _report_video_progress(95.0, "Finalizing video…")
            audio_wav_path = audio_fut.result() if audio_fut is not None else audio_wav_seq
            has_valid_audio = bool(audio_wav_path is not None and audio_wav_path.exists() and audio_wav_path.stat().st_size > 44)
            if inject_nals:
                assert hdr_payload is not None
                _mux_hevc_nals(raw_h265_path, out_path, hdr_payload, cm, fps, audio_wav_path if has_valid_audio else None, use_mov=use_mov)
            elif has_valid_audio and audio_wav_path is not None:
                _run_ffmpeg_checked(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(video_only_path), "-i", str(audio_wav_path), "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", *(["-f", "mov"] if use_mov else []), "-movflags", "+faststart", str(out_path)],
                    desc="ffmpeg audio+video muxing failed",
                )
            elif video_only_path != out_path:
                shutil.copyfile(video_only_path, out_path)
            apply_mp4_hdr_boxes(out_path, hdr_payload)
        finally:
            if audio_pool is not None:
                audio_pool.shutdown(wait=True)
    return out_path


# ---------------------------------------------------------------------------
# Streaming / Random-Seek GOP Video Decode API (~2s startup + HLS .m3u8)
# ---------------------------------------------------------------------------


def get_video_gop_index(container: OmniContainer) -> dict[str, Any]:
    """Read instant (<5ms) independent GOP streaming & seek index from a video .omni container."""
    hdr = container.header
    extra = hdr.extra or {}
    fps = _sanitize_fps(hdr.fps, default=30.0)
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
    use_refiner: bool | None = None,
) -> Path:
    """Decode ONE standalone ~2-second GOP (`gop_idx`) into a playable MPEG-TS (HLS) or fragmented MP4 segment.

    Enables instant ~2s playback startup and arbitrary timestamp seeking without decoding earlier minutes of video!
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    extra = container.header.extra or {}
    fps = _sanitize_fps(container.header.fps, default=30.0)
    if extra.get("codec") != "omni_video_dcvc_uf":
        raise ValueError("Unsupported legacy video stream; re-compress with OmniVideo-V5.4 (omni_video_dcvc_uf).")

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
    if ew < 2 or eh < 2:
        raise ValueError(f"Invalid video dimensions in .omni container: {ew}x{eh}")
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
    chunks = g.get("chunks") or []
    valids = g.get("valids") or []
    resets = g.get("resets") or [False] * len(chunks)
    import struct as _struct
    from omnicodec.neural.video_rans import is_video_y_v5
    has_v5_g = any(
        len(bl) >= 13 and is_video_y_v5(bl[13 + _struct.unpack(">II", bl[5:13])[0] : 13 + _struct.unpack(">II", bl[5:13])[0] + _struct.unpack(">II", bl[5:13])[1]])
        for bl in chunks
    )
    if has_v5_g:
        kf_t = decode_video_keyframes_batch([g["i_frame"]], quantize_u8=False).to(dev)
        if kf_t.shape[-2:] != (eh, ew):
            kf_t = torch.nn.functional.interpolate(kf_t, size=(eh, ew), mode="bilinear", align_corners=False)
        kf_u8 = np.ascontiguousarray(
            kf_t[0].detach().float().mul(255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        )
    else:
        kf_img, _ = decode_photo_image(OmniContainer.from_bytes(g["i_frame"]))
        if kf_img.size != (ew, eh):
            kf_img = kf_img.resize((ew, eh), Image.Resampling.BILINEAR)
        kf_u8 = np.array(kf_img.convert("RGB"), dtype=np.uint8, copy=True)
        kf_t = torch.from_numpy(kf_u8).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(dev)
    frames_bytes: list[bytes] = [kf_u8.tobytes()]

    if chunks:
        model.set_keyframe_rgb(kf_t)
        v5_ref = _get_video_v5_refiner(use_refiner)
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
                from omnicodec.codecs.audio import (
                    get_audio_stream_info,
                    iter_decode_audio_chunks,
                    make_streaming_wav_header,
                )

                ac = OmniContainer.from_bytes(audio_bytes)
                sinfo = get_audio_stream_info(ac)
                asr = int(sinfo.get("sample_rate") or ac.header.sample_rate or 48000)
                ach = max(1, int(sinfo.get("channels") or ac.header.channels or 2))
                pcm_bytes = b"".join(
                    iter_decode_audio_chunks(ac, start_sec=t_start, end_sec=t_end, chunk_sec=10.0)
                )
                if pcm_bytes:
                    n_samples = len(pcm_bytes) // (2 * ach)
                    audio_wav = tmp / "seg_audio.wav"
                    audio_wav.write_bytes(
                        make_streaming_wav_header(asr, ach, total_samples=n_samples) + pcm_bytes
                    )

        cm = extra.get("color_meta") or {}
        is_hdr = bool(cm.get("is_hdr"))
        hdr_payload = unpack_video_hdr_payload(container.get_chunk(ChunkType.VIDEO_HDR_METADATA))
        sel_enc, out_pf, _ = _select_ffmpeg_video_encoder(is_hdr=is_hdr, use_cuda=False, width=ew, height=eh)
        inject_nals = bool(is_hdr and needs_hevc_nal_injection(hdr_payload) and sel_enc in {"hevc_nvenc", "libx265"})
        has_valid_audio = bool(audio_wav is not None and audio_wav.exists() and audio_wav.stat().st_size > 44)
        seg_raw_h265 = tmp / "seg_raw.h265"
        cmd = ["ffmpeg", "-y", "-v", "error", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ew}x{eh}", "-r", f"{fps:.6f}", "-i", "pipe:0"]
        if has_valid_audio and audio_wav is not None and not inject_nals:
            cmd += ["-i", str(audio_wav), "-c:a", "aac", "-b:a", "320k"]
        cmd += _build_ffmpeg_video_out_args(cm, "", raw_hevc_inject=inject_nals, gop_len=len(frames_bytes), selected_encoder=sel_enc, out_pix_fmt=out_pf)
        cmd += (["-f", "hevc", str(seg_raw_h265)] if inject_nals else (["-output_ts_offset", f"{t_start:.6f}", "-f", "mpegts", str(out_p)] if fmt == "ts" else ["-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(out_p)]))
        pipe = _FFmpegFramePipe(cmd, tmp / "ffmpeg_seg.log", async_write=False)
        aborted = False
        try:
            for fb in frames_bytes:
                pipe.write(fb)
        except RuntimeError as exc:
            if str(exc) != "__ffmpeg_pipe_abort__":
                raise
            aborted = True
        finally:
            rc, err_txt = pipe.close(aborted=aborted)
        if pipe.write_err or rc != 0:
            raise RuntimeError(f"ffmpeg failed while muxing streaming video GOP {gop_idx} ({sel_enc}, exit {rc})" + (f": {err_txt}" if err_txt else ""))
        if inject_nals:
            assert hdr_payload is not None
            _mux_hevc_nals(seg_raw_h265, out_p, hdr_payload, cm, fps, audio_wav if has_valid_audio else None, seg_fmt=fmt, t_start=t_start, frame_offset=start_frame)
        if fmt != "ts":
            apply_mp4_hdr_boxes(out_p, hdr_payload)

    return out_p
