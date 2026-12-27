"""Decoupled GPU-Neural / CPU-FFmpeg Video Staging for Instant ZeroGPU Release."""

from __future__ import annotations

import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import torch

import omnicodec.codecs.video as vid_mod
from omnicodec.codecs.audio import encode_audio_array, load_audio_file, save_audio_file
from omnicodec.codecs.hdr_metadata import (
    apply_mp4_hdr_boxes, extract_video_hdr_payload, ffmpeg_mux_range, ffmpeg_swscale_matrix,
    needs_hevc_nal_injection, needs_qt_mov_container, probe_video_color_info,
    sanitize_ffmpeg_color_tags, unpack_video_hdr_payload,
)
from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.router import RouteDecision

MAX_STAGE_DECODE_BYTES = 4 * 1024 * 1024 * 1024
MAX_STAGE_ENCODE_BYTES = 2 * 1024 * 1024 * 1024


def video_stage_pix_fmt(ew: int, eh: int, cm: dict[str, Any]) -> tuple[str, int]:
    is_hdr = bool(cm.get("is_hdr"))
    mat = ffmpeg_swscale_matrix(str(cm.get("color_space") or ("bt2020nc" if is_hdr else "bt709")))
    if ew % 2 == 0 and eh % 2 == 0:
        return ("p010le", ew * eh * 3) if is_hdr else (("nv12", (ew * eh * 3) // 2) if mat == "bt709" else ("rgb24", ew * eh * 3))
    return "rgb24", ew * eh * 3


def _free_bytes(root: Path, fallback: int) -> int:
    try:
        return int(shutil.disk_usage(root).free)
    except Exception:
        return fallback


def _unpack_video_omni(cont: OmniContainer) -> tuple[dict[str, Any], int, int, list[dict[str, Any]], dict[str, Any]]:
    extra = cont.header.extra or {}
    if extra.get("codec") != "omni_video_dcvc_uf":
        raise ValueError("Unsupported legacy video stream; re-compress with OmniVideo-V5.4 (omni_video_dcvc_uf).")
    bs = cont.get_chunk(ChunkType.VIDEO_BASE_STREAM)
    if bs is None:
        raise ValueError("Missing VIDEO_BASE_STREAM chunk in video .omni container")
    rec = msgpack.unpackb(bs, raw=False)
    ew, eh, gops = int(rec.get("ew") or cont.header.width or 0), int(rec.get("eh") or cont.header.height or 0), (rec.get("gops") or [])
    if ew < 2 or eh < 2 or not gops:
        raise ValueError(f"Invalid video stream in .omni container ({ew}x{eh}, gops={len(gops)})")
    return rec, ew, eh, gops, extra


def inspect_video_decode_plan(src: str | Path | OmniContainer, staging_root: str | Path | None = None) -> dict[str, Any]:
    """Inspect a video `.omni` container on CPU (<5ms) for tight GPU duration & staging budget."""
    cont = src if isinstance(src, OmniContainer) else OmniContainer.load(Path(src))
    omni_bytes = 0 if isinstance(src, OmniContainer) else (int(Path(src).stat().st_size) if Path(src).exists() else 0)
    rec, ew, eh, gops, extra = _unpack_video_omni(cont)
    nf = max(sum(1 + sum(int(v) for v in (g.get("valids") or [])) for g in gops), int(rec.get("num_frames") or extra.get("num_frames") or 1))
    fps, cm = vid_mod._sanitize_fps(cont.header.fps, default=24.0), (extra.get("color_meta") or {})
    stage_pf, bpf = video_stage_pix_fmt(ew, eh, cm)
    est_raw = int(nf) * int(bpf)
    free_b = _free_bytes(Path(staging_root) if staging_root else Path(tempfile.gettempdir()), MAX_STAGE_DECODE_BYTES * 4)
    return {
        "ew": ew, "eh": eh, "pixels": ew * eh, "num_frames": nf, "num_gops": len(gops), "fps": fps,
        "duration_s": round(nf / max(1.0, fps), 3), "has_audio": cont.get_chunk(ChunkType.VIDEO_AUDIO_STREAM) is not None,
        "is_hdr": bool(cm.get("is_hdr")), "omni_bytes": omni_bytes, "stage_pix_fmt": stage_pf,
        "est_raw_bytes": est_raw, "can_stage": est_raw <= min(MAX_STAGE_DECODE_BYTES, max(256 * 1024 * 1024, free_b // 3)),
    }


def decode_video_neural_to_staging(omni_path: str | Path, staging_dir: str | Path, use_refiner: bool | None = None) -> dict[str, Any]:
    """Run ONLY neural video + audio decoding to raw staged frames/WAV (ZERO ffmpeg calls)."""
    from omnicodec.neural._pg_fast import get_pg_fast_lib

    t0, st_dir = time.perf_counter(), Path(staging_dir)
    st_dir.mkdir(parents=True, exist_ok=True)
    cont = OmniContainer.load(Path(omni_path))
    _, ew, eh, gops, extra = _unpack_video_omni(cont)
    want_sha8 = str(extra.get("model_sha8") or "").strip()
    t_ld = time.perf_counter()
    model, loaded_sha8 = vid_mod._get_video_dcvc_uf_model(target_sha8=want_sha8 or None)
    load_ms = (time.perf_counter() - t_ld) * 1000.0
    if model is None:
        raise FileNotFoundError("models/omni_video_dcvc_uf.pt required to decode an OmniVideo DCVC-UF .omni container.")
    if want_sha8 and loaded_sha8 and loaded_sha8 != want_sha8:
        raise ValueError(f"Checkpoint mismatch ({want_sha8} vs {loaded_sha8}); please re-compress with the current model.")

    dev, cm = next(model.parameters()).device, (extra.get("color_meta") or {})
    stage_pf, _ = video_stage_pix_fmt(ew, eh, cm)
    hdr_raw = cont.get_chunk(ChunkType.VIDEO_HDR_METADATA)
    hdr_p = (st_dir / "hdr_meta.bin") if hdr_raw is not None else None
    if hdr_p is not None and hdr_raw is not None:
        hdr_p.write_bytes(hdr_raw)
    audio_bytes = cont.get_chunk(ChunkType.VIDEO_AUDIO_STREAM)
    audio_pool = None if dev.type == "mps" else ThreadPoolExecutor(max_workers=1)
    audio_fut, audio_wav_seq, frames_p = None, None, st_dir / "frames.raw"
    try:
        if audio_bytes:
            def _dec_a() -> Path:
                wav, sr = vid_mod.decode_audio_container(OmniContainer.from_bytes(audio_bytes))
                ap = st_dir / "audio.wav"; save_audio_file(ap, wav, sr); return ap
            audio_fut = audio_pool.submit(_dec_a) if audio_pool is not None else None
            audio_wav_seq = None if audio_pool is not None else _dec_a()
        timings: dict[str, float] = {}
        with frames_p.open("wb", buffering=8 * 1024 * 1024) as f_out:
            nf_w = vid_mod._decode_video_gops_core(model, gops, ew, eh, cm, extra, stage_pf, f_out.write, use_refiner=use_refiner, report_progress=False, timings=timings)
        t_aw = time.perf_counter()
        aw = audio_fut.result() if audio_fut is not None else audio_wav_seq
        audio_ms = (time.perf_counter() - t_aw) * 1000.0
        has_a = bool(aw is not None and aw.exists() and aw.stat().st_size > 44)
        print(f"[hf_zero] video_phase op=decode load_ms={load_ms:.1f} kf_ms={timings.get('kf_ms', 0.0):.1f} dcvc_ms={timings.get('dcvc_ms', 0.0):.1f} audio_wait_ms={audio_ms:.1f} pg_fast={get_pg_fast_lib() is not None}", flush=True)
    finally:
        if audio_pool is not None:
            audio_pool.shutdown(wait=True)
        if dev.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.empty_cache()
    return {
        "frames_path": str(frames_p), "pix_fmt": stage_pf, "ew": ew, "eh": eh, "fps": vid_mod._sanitize_fps(cont.header.fps, default=24.0),
        "num_frames": nf_w, "audio_wav_path": str(aw) if (has_a and aw) else None, "color_meta": cm,
        "hdr_blob_path": str(hdr_p) if hdr_p else None, "use_mov": needs_qt_mov_container(unpack_video_hdr_payload(hdr_raw)),
        "gpu_ms": round((time.perf_counter() - t0) * 1000.0, 1), "neural_device": str(dev),
    }


def mux_staged_video_to_file(stage_meta: dict[str, Any], output_mp4_path: str | Path) -> float:
    """Mux raw staged video frames + optional WAV into MP4/MOV strictly on CPU (0 GPU seconds)."""
    t0, out_p = time.perf_counter(), Path(output_mp4_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    frames_p, in_pf = Path(stage_meta["frames_path"]), str(stage_meta["pix_fmt"])
    ew, eh, fps = int(stage_meta["ew"]), int(stage_meta["eh"]), vid_mod._sanitize_fps(stage_meta.get("fps"), default=24.0)
    cm = stage_meta.get("color_meta") or {}
    is_hdr, use_mov = bool(cm.get("is_hdr")), bool(stage_meta.get("use_mov"))
    hp = Path(stage_meta["hdr_blob_path"]) if stage_meta.get("hdr_blob_path") else None
    hdr_pl = unpack_video_hdr_payload(hp.read_bytes()) if (hp and hp.exists()) else None
    aw = Path(stage_meta["audio_wav_path"]) if stage_meta.get("audio_wav_path") else None
    has_a = bool(aw is not None and aw.exists() and aw.stat().st_size > 44)
    sel_enc, out_pf, _ = vid_mod._select_ffmpeg_video_encoder(is_hdr=is_hdr, use_cuda=False, width=ew, height=eh)
    inject_nals = bool(is_hdr and needs_hevc_nal_injection(hdr_pl) and sel_enc in {"hevc_nvenc", "libx265"})
    in_yuv = in_pf in {"nv12", "p010le"}
    cs, cp, ct = sanitize_ffmpeg_color_tags(cm)
    in_cf = ["-color_range", ffmpeg_mux_range(str(cm.get("color_range") or "tv")), "-colorspace", cs, "-color_primaries", cp, "-color_trc", ct] if in_yuv else []
    out_args = vid_mod._build_ffmpeg_video_out_args(cm, "", raw_hevc_inject=inject_nals, selected_encoder=sel_enc, out_pix_fmt=out_pf, input_is_yuv=in_yuv)
    with tempfile.TemporaryDirectory() as tmpdir:
        base_in = ["ffmpeg", "-y", "-v", "error", "-threads", "0", "-f", "rawvideo", "-pix_fmt", in_pf, "-s", f"{ew}x{eh}", "-r", f"{fps:.6f}", *in_cf, "-i", str(frames_p)]
        if inject_nals:
            raw_h265 = Path(tmpdir) / "video_raw.h265"
            vid_mod._run_ffmpeg_checked([*base_in, *out_args, "-f", "hevc", str(raw_h265)], desc=f"ffmpeg CPU video encode failed ({sel_enc})")
            assert hdr_pl is not None
            vid_mod._mux_hevc_nals(raw_h265, out_p, hdr_pl, cm, fps, aw if has_a else None, use_mov=use_mov)
        else:
            cmd = [*base_in, *(["-i", str(aw), "-c:a", "aac", "-b:a", "320k"] if (has_a and aw) else []), *out_args, *(["-f", "mov", "-movflags", "+faststart", str(out_p)] if use_mov else ["-movflags", "+faststart", str(out_p)])]
            vid_mod._run_ffmpeg_checked(cmd, desc=f"ffmpeg CPU video muxing failed ({sel_enc})")
    apply_mp4_hdr_boxes(out_p, hdr_pl)
    return round((time.perf_counter() - t0) * 1000.0, 1)


def prepare_video_encode_staging(video_path: str | Path, staging_dir: str | Path, max_dim: int = 3840, gop_chunks: int | None = None) -> dict[str, Any]:
    """Run all CPU preprocessing before GPU video encoding (normalize, probe, HDR, WAV, raw pre-decode)."""
    from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY

    t0, orig_p, st_dir = time.perf_counter(), Path(video_path), Path(staging_dir)
    st_dir.mkdir(parents=True, exist_ok=True)
    src_p = vid_mod._normalize_animated_or_hdr_video(orig_p, st_dir)
    cm = probe_video_color_info(src_p)
    hdr_blob = extract_video_hdr_payload(src_p, cm)
    hdr_p = (st_dir / "hdr_meta.bin") if hdr_blob is not None else None
    if hdr_p is not None and hdr_blob is not None:
        hdr_p.write_bytes(hdr_blob)
    width, height, ew, eh, fps, est_frames = vid_mod._probe_video_encode_dims(src_p, max_dim=max_dim)
    gop_frames = 1 + (int(gop_chunks) if gop_chunks is not None else max(12, min(28, int(round((fps * 5.3 - 1.0) / float(HT_FRAME_DELAY)))))) * HT_FRAME_DELAY
    in_pf, bpf = video_stage_pix_fmt(ew, eh, cm)
    aidx = vid_mod._first_decodable_audio_stream_index(src_p)

    def _extract_audio() -> tuple[Path | None, float]:
        if aidx is None: return None, 0.0
        cand = st_dir / "audio_48k.wav"
        vid_mod._run_ffmpeg_checked(["ffmpeg", "-y", "-v", "error", "-i", str(src_p), "-map", f"0:{aidx}", "-vn", "-ac", "2", "-ar", "48000", str(cand)], desc="ffmpeg audio extraction failed")
        try:
            import soundfile as sf
            si = sf.info(str(cand))
            if int(si.frames) >= 1000: return cand, round(float(si.duration), 3)
        except Exception:
            pass
        cand.unlink(missing_ok=True)
        return None, 0.0

    raw_p, gop_lens, nf = None, [], est_frames
    with ThreadPoolExecutor(max_workers=1) as apool:
        afut = apool.submit(_extract_audio) if aidx is not None else None
        if int(est_frames) * bpf <= min(MAX_STAGE_ENCODE_BYTES, max(256 * 1024 * 1024, _free_bytes(st_dir, MAX_STAGE_ENCODE_BYTES * 4) // 4)):
            raw_p, n_w = st_dir / "in_frames.raw", 0
            with raw_p.open("wb", buffering=8 * 1024 * 1024) as f_raw:
                for gf in vid_mod._iter_video_gops_stream(src_p, ew, eh, gop_frames, cm, pix_fmt=in_pf):
                    gop_lens.append(len(gf)); n_w += len(gf)
                    for fr in gf: f_raw.write(np.ascontiguousarray(fr).tobytes())
            if n_w == 0: raise ValueError(f"Empty video file: {orig_p}")
            nf = n_w
        aw, audio_dur_s = afut.result() if afut is not None else (None, 0.0)
    return {"orig_path": str(orig_p), "orig_bytes": int(orig_p.stat().st_size), "orig_format": orig_p.suffix.lstrip("."), "src_path": str(src_p), "width": width, "height": height, "ew": ew, "eh": eh, "pixels": ew * eh, "fps": fps, "num_frames": nf, "num_gops": len(gop_lens) if gop_lens else max(1, (nf + gop_frames - 1) // gop_frames), "gop_frames": gop_frames, "duration_s": round(nf / max(1.0, fps), 3), "color_meta": cm, "hdr_blob_path": str(hdr_p) if hdr_p else None, "audio_wav_path": str(aw) if aw else None, "has_audio": aw is not None, "audio_dur_s": audio_dur_s, "in_pix_fmt": in_pf, "predecoded": bool(raw_p and gop_lens), "raw_frames_path": str(raw_p) if raw_p else None, "gop_lengths": gop_lens, "pre_cpu_ms": round((time.perf_counter() - t0) * 1000.0, 1)}


def encode_video_neural_from_staging(stage_meta: dict[str, Any], quality: int, staging_dir: str | Path, preview_dir: str | Path | None = None) -> dict[str, Any]:
    """Run ONLY neural video + audio encoding from CPU-staged inputs (optionally emitting zero-extra-pass preview frames)."""
    from omnicodec.neural._pg_fast import get_pg_fast_lib

    t0, st_dir = time.perf_counter(), Path(staging_dir); st_dir.mkdir(parents=True, exist_ok=True)
    t_ld = time.perf_counter()
    model, model_sha8 = vid_mod._get_video_dcvc_uf_model()
    load_ms = (time.perf_counter() - t_ld) * 1000.0
    if model is None: raise RuntimeError("Missing models/omni_video_dcvc_uf.pt required for OmniVideo-V5.4 encoding (zero silent AV1 fallback).")
    dev, ew, eh, in_pf = next(model.parameters()).device, int(stage_meta["ew"]), int(stage_meta["eh"]), str(stage_meta.get("in_pix_fmt") or "rgb24")
    cm = stage_meta.get("color_meta") or {}
    aw = Path(stage_meta["audio_wav_path"]) if stage_meta.get("audio_wav_path") else None
    pdir = Path(preview_dir) if preview_dir else None
    if pdir is not None: pdir.mkdir(parents=True, exist_ok=True)
    prev_pf, _ = video_stage_pix_fmt(ew, eh, cm) if pdir is not None else (None, 0)
    prev_frames_p = (pdir / "frames.raw") if pdir is not None else None
    prev_audio_p = (pdir / "audio.wav") if pdir is not None else None
    audio_pool = None if (dev.type == "mps" or aw is None or not aw.exists()) else ThreadPoolExecutor(max_workers=1)
    audio_fut, audio_omni_seq = None, None
    def _enc_a(wp: Path) -> bytes | None:
        wav, sr = load_audio_file(wp, target_sr=48000, preserve_stereo=True)
        if len(wav) < 1000: return None
        ac, _ = encode_audio_array(wav, sr, quality=int(quality), original_size_bytes=len(wav) * (4 if wav.ndim == 2 else 2), original_format="wav")
        if prev_audio_p is not None:
            dw, dsr = vid_mod.decode_audio_container(ac)
            save_audio_file(prev_audio_p, dw, dsr)
        return ac.to_bytes()
    if aw is not None and aw.exists():
        audio_fut = audio_pool.submit(_enc_a, aw) if audio_pool is not None else None
        audio_omni_seq = None if audio_pool is not None else _enc_a(aw)
    def _iter_gops():
        if stage_meta.get("predecoded") and stage_meta.get("raw_frames_path"):
            if in_pf == "nv12": tail, bpf, dt = (eh * 3 // 2, ew), (ew * eh * 3) // 2, np.uint8
            elif in_pf == "p010le": tail, bpf, dt = (eh * 3 // 2, ew), ew * eh * 3, np.uint16
            else: tail, bpf, dt = (eh, ew, 3), ew * eh * 3, np.uint8
            with Path(stage_meta["raw_frames_path"]).open("rb") as f_raw:
                for g_len in stage_meta["gop_lengths"]:
                    buf = f_raw.read(int(g_len) * bpf)
                    if len(buf) < int(g_len) * bpf: raise RuntimeError("Truncated staged video raw frame file")
                    arr = np.frombuffer(buf, dtype=dt).reshape(int(g_len), *tail).copy()
                    yield [arr[i] for i in range(int(g_len))]
        else:
            yield from vid_mod._iter_video_gops_stream(Path(stage_meta["src_path"]), ew, eh, int(stage_meta["gop_frames"]), cm, pix_fmt=in_pf)
    prev_f = prev_frames_p.open("wb", buffering=8 * 1024 * 1024) if prev_frames_p is not None else None
    timings: dict[str, float] = {}
    try:
        gops_out, n_total, total_chunks, qp = vid_mod._encode_video_gops_core(model, _iter_gops(), ew, eh, int(quality), cm, use_nv12=(in_pf == "nv12"), est_frames=int(stage_meta.get("num_frames") or 1), report_progress=False, in_pix_fmt=in_pf, preview_write_fn=(prev_f.write if prev_f is not None else None), preview_pix_fmt=prev_pf, timings=timings)
        t_aw = time.perf_counter()
        audio_omni = audio_fut.result() if audio_fut is not None else audio_omni_seq
        audio_ms = (time.perf_counter() - t_aw) * 1000.0
        print(f"[hf_zero] video_phase op=encode load_ms={load_ms:.1f} kf_ms={timings.get('kf_ms', 0.0):.1f} dcvc_ms={timings.get('dcvc_ms', 0.0):.1f} prev_ms={timings.get('prev_ms', 0.0):.1f} audio_wait_ms={audio_ms:.1f} pg_fast={get_pg_fast_lib() is not None}", flush=True)
    finally:
        if prev_f is not None: prev_f.close()
        if audio_pool is not None: audio_pool.shutdown(wait=True)
        if dev.type == "cuda": torch.cuda.synchronize(); torch.cuda.empty_cache()
    if n_total == 0: raise ValueError("Empty video stream during neural encode")
    vb_p = st_dir / "video_base.msgpack"; vb_p.write_bytes(msgpack.packb({"gops": gops_out, "ew": ew, "eh": eh, "qp": qp, "num_frames": n_total}, use_bin_type=True))
    ao_p = (st_dir / "audio_stream.omni") if audio_omni is not None else None
    if ao_p is not None and audio_omni is not None: ao_p.write_bytes(audio_omni)
    prev_stage = None
    if pdir is not None and prev_frames_p is not None and prev_frames_p.exists() and prev_frames_p.stat().st_size > 0:
        hdr_copy = None
        if stage_meta.get("hdr_blob_path") and Path(stage_meta["hdr_blob_path"]).exists():
            hdr_copy = pdir / "hdr_meta.bin"; shutil.copy2(stage_meta["hdr_blob_path"], hdr_copy)
        hdr_raw = hdr_copy.read_bytes() if hdr_copy else None
        prev_stage = {"frames_path": str(prev_frames_p), "pix_fmt": prev_pf, "ew": ew, "eh": eh, "fps": vid_mod._sanitize_fps(stage_meta.get("fps"), default=24.0), "num_frames": n_total, "audio_wav_path": str(prev_audio_p) if (prev_audio_p and prev_audio_p.exists() and prev_audio_p.stat().st_size > 44) else None, "color_meta": cm, "hdr_blob_path": str(hdr_copy) if hdr_copy else None, "use_mov": needs_qt_mov_container(unpack_video_hdr_payload(hdr_raw))}
    return {"num_frames": n_total, "num_gops": len(gops_out), "total_chunks": total_chunks, "qp": qp, "model_structure": str(getattr(model, "model_structure", "htl")).lower(), "model_sha8": model_sha8, "video_base_path": str(vb_p), "audio_omni_path": str(ao_p) if ao_p else None, "preview_stage": prev_stage, "gpu_ms": round((time.perf_counter() - t0) * 1000.0, 1), "neural_device": str(dev)}


def pack_video_omni_from_staging(stage_meta: dict[str, Any], enc_meta: dict[str, Any], output_path: str | Path, quality: int) -> tuple[OmniContainer, RouteDecision, int]:
    """Assemble and save a video `.omni` container strictly on CPU (0 GPU seconds)."""
    out_p = Path(output_path); out_p.parent.mkdir(parents=True, exist_ok=True)
    fps, n_tot, m_struct, qp = vid_mod._sanitize_fps(stage_meta.get("fps"), default=30.0), int(enc_meta["num_frames"]), str(enc_meta.get("model_structure") or "htl").lower(), int(enc_meta["qp"])
    ab, hb = (Path(enc_meta["audio_omni_path"]).read_bytes() if enc_meta.get("audio_omni_path") else None), (Path(stage_meta["hdr_blob_path"]).read_bytes() if stage_meta.get("hdr_blob_path") else None)
    dec = RouteDecision(OmniRoute.VIDEO_GENERAL, 0.99, f"Unified Neural Video (OmniImage-V5.5 {int(enc_meta['num_gops'])} keyframes + OmniVideo-V5.4 DCVC-UF {m_struct.upper()} {int(enc_meta['total_chunks'])}x8-frame zero-drift Rust rANS chunks, QP={qp})", {"fps": round(fps, 2), "total_frames": float(n_tot)})
    cont = OmniContainer(header=OmniHeader(route=OmniRoute.VIDEO_GENERAL, quality=int(quality), width=int(stage_meta["width"]), height=int(stage_meta["height"]), fps=fps, duration_ms=int(round((n_tot / max(1.0, fps)) * 1000.0)), original_size_bytes=int(stage_meta["orig_bytes"]), original_format=str(stage_meta.get("orig_format") or ""), model_id=f"omni-video-dcvc-uf-{m_struct}+omni-image-v5.5+omni-audio-v7", extra={"codec": "omni_video_dcvc_uf", "model_structure": m_struct, "model_sha8": str(enc_meta.get("model_sha8") or ""), "encoded_size": [int(stage_meta["ew"]), int(stage_meta["eh"])], "gop_frames": int(stage_meta["gop_frames"]), "dcvc_qp": qp, "num_frames": n_tot, "has_audio": ab is not None, "color_meta": stage_meta.get("color_meta") or {}, "has_hdr_metadata": hb is not None, "has_qt_hdr_meta": needs_qt_mov_container(unpack_video_hdr_payload(hb)), "router_reason": dec.reason}))
    cont.add_chunk(ChunkType.VIDEO_BASE_STREAM, Path(enc_meta["video_base_path"]).read_bytes(), compress=False)
    if ab is not None: cont.add_chunk(ChunkType.VIDEO_AUDIO_STREAM, ab, compress=False)
    if hb is not None: cont.add_chunk(ChunkType.VIDEO_HDR_METADATA, hb, compress=True)
    return cont, dec, cont.save(out_p)
