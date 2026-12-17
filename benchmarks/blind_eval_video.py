"""Crisp HD (720p/1080p) Audiovisual Video builder for public blind eval suites (/eval).

Every clip is open-licensed / real-world HD footage WITH a real synchronized soundtrack:
- Keyframes: OmniImage-V5.4 E2E (V4 fallback if V5 bundle absent).
- Inter-frames: OmniVideo (DCVC-UF HT-L + active Stage-2A/V5.3 model).
- Soundtrack: OmniAudio-V7 (48 kHz stereo Adaptive M/S + BiHierPrior + 2-step StereoFlow).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
import torch
from PIL import Image

from benchmarks.blind_eval_media import psnr_u8, resolve_models_dir

_BLENDER_MOVIES = (
    ("bbb", "https://ftp.nluug.nl/pub/graphics/blender/demo/movies/BBB/bbb_sunflower_1080p_30fps_normal.mp4.zip", (52.0, 128.0, 215.0, 310.0, 412.0, 488.0)),
    ("tos", "https://ftp.nluug.nl/pub/graphics/blender/demo/movies/ToS/tears_of_steel_720p.mov", (45.0, 132.0, 240.0, 355.0, 468.0, 580.0)),
)


def _extract_audio_48k_stereo(mp: Path, start_sec: float, duration_sec: float, min_rms: float = 0.012) -> np.ndarray | None:
    try:
        has_a = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(mp)],
            text=True, timeout=15,
        ).strip()
        if not has_a:
            return None
        raw = subprocess.check_output(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, start_sec):.3f}", "-i", str(mp),
             "-t", f"{duration_sec + 0.25:.3f}", "-vn", "-ar", "48000", "-ac", "2", "-f", "f32le", "pipe:1"],
            timeout=30,
        )
    except Exception:
        return None
    n_want = max(4800, int(round(duration_sec * 48000)))
    arr = np.frombuffer(raw, dtype="<f4").copy()
    n_fr = len(arr) // 2
    if n_fr < int(n_want * 0.85):
        return None
    wav = arr[: n_fr * 2].reshape(n_fr, 2).T
    wav = wav[:, :n_want] if wav.shape[1] >= n_want else np.pad(wav, ((0, 0), (0, n_want - wav.shape[1])))
    rms = float(np.sqrt(np.mean(wav * wav)))
    if not np.isfinite(rms) or rms < min_rms:
        return None
    pk = float(np.max(np.abs(wav)))
    return (wav * (0.95 / pk) if pk > 0.95 else wav).astype(np.float32)


def _write_mp4(frames: list[np.ndarray], fps: float, out_path: Path, audio_48k: np.ndarray | None = None) -> None:
    h2, w2 = frames[0].shape[0] & ~1, frames[0].shape[1] & ~1
    tmp_wav: Path | None = None
    try:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w2}x{h2}", "-r", f"{fps:.3f}", "-i", "pipe:0"]
        if audio_48k is not None:
            fd, nm = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            tmp_wav = Path(nm)
            sf.write(tmp_wav, np.clip(audio_48k.T, -1.0, 1.0), 48000, subtype="PCM_16")
            cmd += ["-i", str(tmp_wav), "-map", "0:v:0", "-map", "1:a:0"]
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p"]
        if audio_48k is not None:
            cmd += ["-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2", "-shortest"]
        cmd += ["-movflags", "+faststart", str(out_path)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert p.stdin is not None
        for fr in frames:
            p.stdin.write(np.ascontiguousarray(fr[:h2, :w2]).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {out_path.name}")
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)


def _sample_clean_av(
    mp: Path, target_frames: int = 121, max_side: int = 1920, min_lap: float = 350.0,
    start_sec: float | None = None, min_audio_rms: float = 0.012,
) -> tuple[list[np.ndarray], np.ndarray, float, float] | None:
    cap = cv2.VideoCapture(str(mp))
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w0, h0, n_tot = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if w0 < 1280 or h0 < 720 or w0 < h0 or raw_fps < 20.0:
        cap.release()
        return None
    stride = max(1, int(round(raw_fps / 30.0)))
    if raw_fps / stride > 35.0:
        stride += 1
    out_fps = max(24.0, min(30.0, raw_fps / stride))
    need_raw = target_frames * stride + 10
    start_frame = min(15, max(0, n_tot - need_raw)) if start_sec is None else int(round(start_sec * raw_fps))
    if n_tot > 0 and start_frame + need_raw > n_tot:
        cap.release()
        return None
    audio_48k = _extract_audio_48k_stereo(mp, start_frame / raw_fps, target_frames / out_fps, min_rms=min_audio_rms)
    if audio_48k is None:
        cap.release()
        return None
    sc = min(1.0, float(max_side) / float(max(w0, h0)))
    tw, th = max(64, (int(round(w0 * sc)) // 16) * 16), max(64, (int(round(h0 * sc)) // 16) * 16)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frs, idx = [], 0
    while len(frs) < target_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frs.append(cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA) if (rgb.shape[1], rgb.shape[0]) != (tw, th) else rgb)
        idx += 1
    cap.release()
    if len(frs) < target_frames:
        return None
    probe = [frs[0], frs[target_frames // 3], frs[(2 * target_frames) // 3], frs[-1]]
    med_lap = float(np.median([float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()) for f in probe]))
    lumas = [float(np.mean(f)) for f in probe]
    motion = float(np.mean(np.abs(frs[target_frames // 2].astype(np.float32) - frs[0].astype(np.float32))))
    if med_lap < min_lap or min(lumas) < 22.0 or max(lumas) > 238.0 or motion < 2.2:
        return None
    return frs, audio_48k, out_fps, med_lap


def _iter_hd_av_candidates(tmp_src: Path, want_cinema: int, want_real: int):
    from huggingface_hub import HfApi, hf_hub_download

    if want_cinema > 0:
        for tag, url, timestamps in _BLENDER_MOVIES:
            is_zip = url.endswith(".zip")
            dst = tmp_src / f"blender_{tag}{'.mp4' if is_zip else (Path(url).suffix or '.mp4')}"
            if not (dst.exists() and dst.stat().st_size > 1_000_000):
                dl = tmp_src / f"blender_{tag}.dl"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "OmniCodecEval/1.0"})
                    with urllib.request.urlopen(req, timeout=180) as resp, dl.open("wb") as fout:
                        while chunk := resp.read(1024 * 1024):
                            fout.write(chunk)
                    if is_zip:
                        with zipfile.ZipFile(dl, "r") as zf:
                            mp4_m = next(m for m in zf.namelist() if m.endswith((".mp4", ".mov")))
                            with zf.open(mp4_m) as src_f, dst.open("wb") as out_f:
                                while buf := src_f.read(1024 * 1024):
                                    out_f.write(buf)
                        dl.unlink(missing_ok=True)
                    else:
                        dl.replace(dst)
                except Exception as e:
                    print(f"  [video] download skip {dst.name}: {e}", flush=True)
                    dl.unlink(missing_ok=True)
                    continue
            for ts in timestamps:
                yield "Cinema HD", dst, ts

    if want_real > 0:
        try:
            api = HfApi()
            big_mp4: list[str] = []
            for sh in range(8):
                tree = api.list_repo_tree(
                    "chikuwa-AI/AudioSet_balanced_video",
                    path_in_repo=f"balanced_train_segments/{sh:05d}",
                    repo_type="dataset",
                )
                big_mp4.extend(f.path for f in tree if f.path.endswith(".mp4") and getattr(f, "size", 0) >= 3_500_000)
                if len(big_mp4) >= max(160, want_real * 4):
                    break
            step = max(1, len(big_mp4) // max(140, want_real * 3))
            for rel in big_mp4[::step]:
                try:
                    yield "Real HD", Path(hf_hub_download("chikuwa-AI/AudioSet_balanced_video", rel, repo_type="dataset")), None
                except Exception:
                    continue
        except Exception as e:
            print(f"  [video] AudioSet_balanced_video unavailable: {e}", flush=True)


def _load_keyframe_codec(models_dir: Path, dev: torch.device):
    v5_bundle = models_dir / "omni_image_v5_pulse"
    if (v5_bundle / "model.pt").exists() and (v5_bundle / "entropy_control_int.pt").exists():
        from omnicodec.codecs.image_photo import _quality_to_pulse_qp
        from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
        ensure_pulse_importable()
        from codec.checkpoint import load_model
        v5 = OmniImageV5PulseROI(load_model(v5_bundle, device=dev, entropy=True), refiner=None).to(dev).eval()
        return lambda rgb: (lambda b: (b, v5.decompress_rgb_u8(b, use_refiner=False)))(
            v5.compress_rgb_u8(rgb, qp=_quality_to_pulse_qp(32, rgb.shape[1], rgb.shape[0]), use_roi=False)[0]
        )
    from omnicodec.neural.image_dcvc_uf import OmniImageV4Codec
    img_kf = OmniImageV4Codec.from_checkpoint(models_dir / "omni_image_v4_dcvc.pt", device=dev, load_encoder_vlm=False).eval()
    return lambda rgb: (lambda b: (b, np.asarray(img_kf.decompress_pil(b), dtype=np.uint8)))(
        img_kf.compress_pil(Image.fromarray(rgb), quality=62)[0]
    )


def _split_scene_gops(frs: list[np.ndarray]) -> list[list[np.ndarray]]:
    """Split frame sequence into scene-cut GOPs (matching production omnicodec/codecs/video.py)."""
    gops: list[list[np.ndarray]] = []
    cur: list[np.ndarray] = []
    for fr in frs:
        if len(cur) >= 9:
            a_s = fr[::8, ::8].astype(np.float32)
            b_s = cur[-1][::8, ::8].astype(np.float32)
            diff = np.abs(a_s - b_s)
            mad = float(diff.mean())
            if mad > 32.0 or (mad > 22.0 and float(np.percentile(diff, 98)) > 110.0):
                gops.append(cur)
                cur = []
        cur.append(fr)
    if cur:
        gops.append(cur)
    return gops


def build_video_suites(dev: torch.device, out_dir: Path) -> list[dict[str, Any]]:
    from omnicodec.neural.audio_v7_codec import OmniAudioV7Codec
    from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, OmniVideoDCVCUF
    from omnicodec.neural.video_v5_refiner import TemporalStaticLockRefinerV5

    models_dir = resolve_models_dir()
    vdir, tmp_src = out_dir / "video", Path("/tmp/hq_1080p_eval_src_vids")
    vdir.mkdir(parents=True, exist_ok=True)
    tmp_src.mkdir(parents=True, exist_ok=True)

    dcvc = OmniVideoDCVCUF(model_structure="htl").to(dev).eval()
    dcvc.load_state_dict(torch.load(models_dir / "omni_video_dcvc_uf.pt", map_location="cpu", weights_only=False).get("state_dict", {}), strict=False)
    refiner = None
    if os.environ.get("OMNI_EVAL_VIDEO_NO_REFINER", "0") != "1":
        ref_path = Path(os.environ.get("OMNI_EVAL_VIDEO_REFINER", str(models_dir / "omni_video_v5_refiner_s2.pt")))
        if not ref_path.exists():
            ref_path = models_dir / "omni_video_v5_refiner.pt"
        ck = torch.load(ref_path, map_location="cpu", weights_only=False)
        refiner = TemporalStaticLockRefinerV5(**dict(ck.get("cfg", {"base_ch": 96}))).to(dev).eval()
        refiner.load_state_dict(ck["state_dict"], strict=True)

    enc_dec_kf = _load_keyframe_codec(models_dir, dev)
    aud_codec = OmniAudioV7Codec(device=dev, prior_ckpt=models_dir / "omni_audio_v7_prior.pt", flow_ckpt=models_dir / "omni_audio_v7_flow.pt")

    n_chunks = (int(os.environ.get("OMNI_EVAL_VIDEO_FRAMES", "121")) - 1) // HT_FRAME_DELAY
    target_frames = 1 + n_chunks * HT_FRAME_DELAY
    max_side = int(os.environ.get("OMNI_EVAL_VIDEO_MAX_SIDE", "1920"))
    want_cin, want_real = int(os.environ.get("OMNI_EVAL_VIDEO_CINEMA", "12")), int(os.environ.get("OMNI_EVAL_VIDEO_REAL", "48"))
    vid_qp, ver_tag = int(os.environ.get("OMNI_EVAL_VIDEO_QP", "26")), os.environ.get("OMNI_EVAL_VIDEO_TAG", "OmniVideo-V5.2")

    abx, pref, n_cin, n_real = [], [], 0, 0
    for kind, mp, start_sec in _iter_hd_av_candidates(tmp_src, want_cin, want_real):
        if (kind == "Cinema HD" and n_cin >= want_cin) or (kind == "Real HD" and n_real >= want_real):
            continue
        sampled = _sample_clean_av(mp, target_frames, max_side, 300.0 if kind == "Cinema HD" else 380.0, start_sec, 0.012 if kind == "Cinema HD" else 0.018)
        if sampled is None:
            continue
        frs, orig_aud, fps, med_lap = sampled
        th, tw = frs[0].shape[:2]
        if kind == "Cinema HD":
            n_cin += 1
            cid, label = f"hq_cin_{n_cin:02d}", f"Cinema HD · #{n_cin:02d} ({tw}×{th})"
        else:
            n_real += 1
            cid, label = f"hq_real_{n_real:02d}", f"Real HD · #{n_real:02d} ({tw}×{th})"

        tot_b, v0, v5 = 0, [], []
        gops = _split_scene_gops(frs)
        for gop in gops:
            kf_blob, kf_u8 = enc_dec_kf(gop[0])
            tot_b += len(kf_blob)
            v0.append(kf_u8)
            v5.append(kf_u8)
            rem = gop[1:]
            if not rem:
                continue
            kf_t = torch.from_numpy(kf_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            dcvc.set_keyframe_rgb(kf_t)
            blobs, valids = [], []
            with torch.no_grad():
                for pos in range(0, len(rem), HT_FRAME_DELAY):
                    sl = rem[pos : pos + HT_FRAME_DELAY]
                    valids.append(len(sl))
                    if len(sl) < HT_FRAME_DELAY:
                        sl = sl + [sl[-1]] * (HT_FRAME_DELAY - len(sl))
                    ch = [torch.from_numpy(f.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev) for f in sl]
                    b, _ = dcvc.compress_chunk(ch, qp=vid_qp, reset_feature_memory=False)
                    tot_b += len(b)
                    blobs.append(b)
                dcvc.set_keyframe_rgb(kf_t)
                dec_t: list[torch.Tensor] = []
                for b, nv in zip(blobs, valids):
                    dec_t.extend(x.clamp(0, 1) for x in dcvc.decompress_chunk(b, reset_feature_memory=False)[:nv])
                ref_t = refiner.refine_sequence(dec_t, kf_t, qp_norm=float(vid_qp) / 63.0, use_static_lock=True) if refiner is not None else dec_t
            v0.extend((x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8) for x in dec_t)
            v5.extend((x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8) for x in ref_t)

        aud_blob, aud_meta = aud_codec.encode(orig_aud, sr=48000, quality=16, use_adaptive_ms=True, psycho_jnd=True, use_prior=True, use_flow=True)
        omni_aud, _ = aud_codec.decode(aud_blob, flow_steps=2, force_no_flow=False)
        n_s = min(orig_aud.shape[1], omni_aud.shape[1])
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        p_o, p_v5, p_v0 = vdir / f"{cid}_orig.mp4", vdir / f"{cid}_v5.mp4", vdir / f"{cid}_v0.mp4"
        _write_mp4(frs, fps, p_o, audio_48k=orig_aud[:, :n_s])
        _write_mp4(v5, fps, p_v5, audio_48k=omni_aud[:, :n_s])
        _write_mp4(v0, fps, p_v0, audio_48k=omni_aud[:, :n_s])

        dur = len(frs) / fps
        v_kbps, a_kbps = (tot_b * 8.0) / dur / 1000.0, float(aud_meta["kbps"])
        ps0, ps5 = float(np.mean([psnr_u8(a, b) for a, b in zip(frs[1:], v0[1:])])), float(np.mean([psnr_u8(a, b) for a, b in zip(frs[1:], v5[1:])]))
        l5 = f"{ver_tag} + Audio-V7 ({v_kbps:.0f} + {a_kbps:.1f} kbps · {ps5:.1f} dB)"
        l0 = f"Base DCVC-UF + Audio-V7 ({v_kbps:.0f} + {a_kbps:.1f} kbps · {ps0:.1f} dB)"
        abx.append({"label": label, "orig": f"/api/eval/media/video/{p_o.name}", "omni": f"/api/eval/media/video/{p_v5.name}", "omni_label": l5, "has_audio": True})
        pref.append({"label": label, "orig": f"/api/eval/media/video/{p_o.name}", "treatment": f"/api/eval/media/video/{p_v5.name}", "control": f"/api/eval/media/video/{p_v0.name}", "treatment_label": l5, "control_label": l0, "has_audio": True})
        print(f"  [video+audio] {label:32s} | gops={len(gops)} | {dur:.1f}s @ {fps:.0f}fps | lap={med_lap:6.0f} | vid={v_kbps:5.0f}k + aud={a_kbps:4.1f}k | V5={ps5:.2f}dB", flush=True)
        if n_cin >= want_cin and n_real >= want_real:
            break
    return [
        {"id": "video_abx", "title": "Video · Spot", "modality": "video", "mode": "abx", "batch_size": 8, "items": abx},
        {"id": "video_pref", "title": "Video · Better", "modality": "video", "mode": "pref", "batch_size": 8, "items": pref},
    ]
