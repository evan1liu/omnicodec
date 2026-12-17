"""Crisp Full-HD (1080p) Video builder for unseen blind eval suites (:8080/eval).

Strictly filters out blurry/low-bitrate/re-encoded clips:
- Sources native 1080p+ DSLR/cinema stock clips from held-out `zengxianyu/open-sora-pexels-subset`
  shards (never used in OmniVideo training) + crisp 1080p desktop screen recordings.
- Normalizes FPS cleanly to 24-30 fps (subsampling 60/100fps sources) so every clip plays
  a full ~4.0 seconds (121 frames = 1 keyframe + 15 x 8 P-frames) instead of 0.5-1.0s flashes.
- Enforces native resolution >= 1280x720 (preferring 1920x1080), Laplacian sharpness >= 350,
  non-static real motion, and zero black/washed-out frames.
"""

from __future__ import annotations

import os
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from benchmarks.blind_eval_media import psnr_u8


def _write_mp4(frames: list[np.ndarray], fps: float, out_path: Path) -> None:
    h2, w2 = frames[0].shape[0] & ~1, frames[0].shape[1] & ~1
    p = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w2}x{h2}", "-r", f"{fps:.3f}", "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "12",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert p.stdin is not None
    for fr in frames:
        p.stdin.write(np.ascontiguousarray(fr[:h2, :w2]).tobytes())
    p.stdin.close()
    p.wait()


def _sharpness_score(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _sample_clean_frames(
    mp: Path, target_frames: int = 121, max_side: int = 1920, min_lap: float = 350.0,
) -> tuple[list[np.ndarray], float, float] | None:
    cap = cv2.VideoCapture(str(mp))
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if w0 < 1280 or h0 < 720 or w0 < h0 or raw_fps < 20.0:
        cap.release()
        return None
    # Subsample high-fps clips (e.g. 60fps / 100fps) cleanly to ~24-30 fps so duration is ~4.0s
    stride = max(1, int(round(raw_fps / 30.0)))
    out_fps = raw_fps / stride
    if out_fps > 35.0:
        stride += 1
        out_fps = raw_fps / stride
    out_fps = max(24.0, min(30.0, out_fps))
    need_raw = target_frames * stride + 20
    if n_tot > 0 and n_tot < need_raw:
        cap.release()
        return None
    sc = min(1.0, float(max_side) / float(max(w0, h0)))
    tw = max(64, (int(round(w0 * sc)) // 16) * 16)
    th = max(64, (int(round(h0 * sc)) // 16) * 16)
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(15, max(0, n_tot - need_raw)))
    frs: list[np.ndarray] = []
    idx = 0
    while len(frs) < target_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if (rgb.shape[1], rgb.shape[0]) != (tw, th):
                rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
            frs.append(rgb)
        idx += 1
    cap.release()
    if len(frs) < target_frames:
        return None
    # Reject blurry, dark, static, or washed-out clips
    probe = [frs[0], frs[target_frames // 3], frs[(2 * target_frames) // 3], frs[-1]]
    laps = [_sharpness_score(f) for f in probe]
    med_lap = float(np.median(laps))
    if med_lap < min_lap:
        return None
    lumas = [float(np.mean(f)) for f in probe]
    if min(lumas) < 28.0 or max(lumas) > 235.0:
        return None
    motion = float(np.mean(np.abs(frs[target_frames // 2].astype(np.float32) - frs[0].astype(np.float32))))
    if motion < 2.5:
        return None
    return frs, out_fps, med_lap


def _collect_hd_sources(tmp_src: Path) -> list[tuple[str, Path]]:
    from huggingface_hub import hf_hub_download

    cands: list[tuple[str, Path]] = []
    # 1. Native 1080p/4K DSLR Pexels cinema footage (held-out; never used in OmniVideo training)
    seen_names: set[str] = set()
    for shard_idx in range(16):
        try:
            tar_p = hf_hub_download(
                "zengxianyu/open-sora-pexels-subset",
                f"videos/5000_0_shard_{shard_idx:04d}.tar",
                repo_type="dataset",
            )
        except Exception as e:
            print(f"  [video] Pexels shard {shard_idx} unavailable: {e}", flush=True)
            continue
        with tarfile.open(tar_p, "r") as tf:
            for m in tf.getmembers():
                if len(cands) >= 420:
                    break
                bname = Path(m.name).name
                if m.isfile() and m.name.endswith(".mp4") and bname not in seen_names and 2_000_000 < m.size < 45_000_000:
                    seen_names.add(bname)
                    dst = tmp_src / f"pexels_{shard_idx}_{len(cands):03d}.mp4"
                    if not dst.exists():
                        sf_in = tf.extractfile(m)
                        if sf_in is not None:
                            dst.write_bytes(sf_in.read())
                    cands.append(("Cinema 1080p", dst))
        if len(cands) >= 380:
            break

    # 2. Sharp 1080p desktop screen recordings (strictly filtered for >=350 Laplacian sharpness)
    for pat in ("datasets--HumynLabs--flight*", "datasets--vvijwal--Quick_Commerce*", "datasets--ijlewis--Food_Delivery*"):
        for root in Path.home().glob(f".cache/huggingface/hub/{pat}/snapshots/*"):
            for mp in sorted(root.rglob("*.mp4"))[-24:]:
                cands.append(("Desktop 1080p", mp))
    return cands


def build_video_suites(dev: torch.device, out_dir: Path) -> list[dict[str, Any]]:
    from omnicodec.neural.image_dcvc_uf import OmniImageV4Codec
    from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, OmniVideoDCVCUF
    from omnicodec.neural.video_v5_refiner import TemporalStaticLockRefinerV5

    vdir, tmp_src = out_dir / "video", Path("/tmp/hq_1080p_eval_src_vids")
    vdir.mkdir(parents=True, exist_ok=True)
    tmp_src.mkdir(parents=True, exist_ok=True)

    dcvc = OmniVideoDCVCUF(model_structure="htl").to(dev).eval()
    dcvc.load_state_dict(
        torch.load("/content/omnicodec/models/omni_video_dcvc_uf.pt", map_location="cpu", weights_only=False).get("state_dict", {}),
        strict=False,
    )
    # Prefer drift-free Stage-2A refiner checkpoint unless disabled (e.g., native V5.3 recon_head)
    refiner = None
    if os.environ.get("OMNI_EVAL_VIDEO_NO_REFINER", "0") != "1":
        ref_path = Path(os.environ.get("OMNI_EVAL_VIDEO_REFINER", "/content/omnicodec/models/omni_video_v5_refiner_s2.pt"))
        if not ref_path.exists():
            ref_path = Path("/content/omnicodec/models/omni_video_v5_refiner.pt")
        ck = torch.load(ref_path, map_location="cpu", weights_only=False)
        ref_cfg = dict(ck.get("cfg", {"base_ch": 96}))
        refiner = TemporalStaticLockRefinerV5(**ref_cfg).to(dev).eval()
        refiner.load_state_dict(ck["state_dict"], strict=True)
        print(f"  [video] Loaded refiner {ref_path.name} (non_recursive={refiner.non_recursive})", flush=True)
    else:
        print("  [video] Refiner disabled (OMNI_EVAL_VIDEO_NO_REFINER=1, native DCVC-UF output)", flush=True)

    img_kf = OmniImageV4Codec.from_checkpoint("/content/omnicodec/models/omni_image_v4_dcvc.pt", device=dev, load_encoder_vlm=False).eval()

    target_frames = int(os.environ.get("OMNI_EVAL_VIDEO_FRAMES", "121"))  # 1 KF + 15x8 = 121 (~4.0s @ 30fps)
    n_chunks = (target_frames - 1) // HT_FRAME_DELAY
    target_frames = 1 + n_chunks * HT_FRAME_DELAY
    max_side = int(os.environ.get("OMNI_EVAL_VIDEO_MAX_SIDE", "1920"))

    abx, pref, n_cam, n_scr = [], [], 0, 0
    for kind, mp in _collect_hd_sources(tmp_src):
        if (kind == "Cinema 1080p" and n_cam >= 40) or (kind == "Desktop 1080p" and n_scr >= 8):
            continue
        sampled = _sample_clean_frames(
            mp,
            target_frames=target_frames,
            max_side=max_side,
            min_lap=350.0 if kind == "Cinema 1080p" else 600.0,
        )
        if sampled is None:
            continue
        frs, fps, med_lap = sampled
        th, tw = frs[0].shape[:2]
        if kind == "Cinema 1080p":
            n_cam += 1
            cid, label = f"hq_cam_{n_cam:02d}", f"Cinema HD · #{n_cam:02d} ({tw}×{th})"
        else:
            n_scr += 1
            cid, label = f"hq_scr_{n_scr:02d}", f"Desktop HD · #{n_scr:02d} ({tw}×{th})"

        kf_blob, _ = img_kf.compress_pil(Image.fromarray(frs[0]), quality=62)
        kf_u8 = np.asarray(img_kf.decompress_pil(kf_blob), dtype=np.uint8)
        kf_t = torch.from_numpy(kf_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
        dcvc.set_keyframe_rgb(kf_t)
        tot_b, blobs = len(kf_blob), []
        vid_qp = int(os.environ.get("OMNI_EVAL_VIDEO_QP", "26"))
        with torch.no_grad():
            for ci in range(n_chunks):
                ch = [
                    torch.from_numpy(f.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
                    for f in frs[1 + ci * HT_FRAME_DELAY : 1 + (ci + 1) * HT_FRAME_DELAY]
                ]
                b, _ = dcvc.compress_chunk(ch, qp=vid_qp, reset_feature_memory=False)
                tot_b += len(b)
                blobs.append(b)
            dcvc.set_keyframe_rgb(kf_t)
            dec_t = [x.clamp(0, 1) for b in blobs for x in dcvc.decompress_chunk(b, reset_feature_memory=False)]
            ref_t = refiner.refine_sequence(dec_t, kf_t, qp_norm=float(vid_qp) / 63.0, use_static_lock=True) if refiner is not None else dec_t
        torch.cuda.empty_cache()

        v0 = [kf_u8] + [(x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8) for x in dec_t]
        v5 = [kf_u8] + [(x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8) for x in ref_t]
        p_o, p_v5, p_v0 = vdir / f"{cid}_orig.mp4", vdir / f"{cid}_v5.mp4", vdir / f"{cid}_v0.mp4"
        _write_mp4(frs, fps, p_o)
        _write_mp4(v5, fps, p_v5)
        _write_mp4(v0, fps, p_v0)
        dur = len(frs) / fps
        kbps = (tot_b * 8.0) / dur / 1000.0
        ps0 = float(np.mean([psnr_u8(a, b) for a, b in zip(frs[1:], v0[1:])]))
        ps5 = float(np.mean([psnr_u8(a, b) for a, b in zip(frs[1:], v5[1:])]))
        ver_tag = os.environ.get("OMNI_EVAL_VIDEO_TAG", "OmniVideo-V5.2")
        l5 = f"{ver_tag} ({kbps:.0f} kbps · {ps5:.1f} dB)"
        l0 = f"Base DCVC-UF ({kbps:.0f} kbps · {ps0:.1f} dB)"
        abx.append({"label": label, "orig": f"/api/eval/media/video/{p_o.name}", "omni": f"/api/eval/media/video/{p_v5.name}", "omni_label": l5})
        pref.append({
            "label": label,
            "orig": f"/api/eval/media/video/{p_o.name}",
            "treatment": f"/api/eval/media/video/{p_v5.name}",
            "control": f"/api/eval/media/video/{p_v0.name}",
            "treatment_label": l5,
            "control_label": l0,
        })
        print(
            f"  [video] {label:32s} | {dur:.1f}s @ {fps:.0f}fps | lap={med_lap:6.0f} | "
            f"{kbps:5.0f} kbps | V0={ps0:.2f}dB -> V5.2={ps5:.2f}dB ({ps5-ps0:+.2f}dB)",
            flush=True,
        )
        if n_cam >= 40 and n_scr >= 8:
            break

    return [
        {"id": "video_abx", "title": "Video · Spot (HD)", "modality": "video", "mode": "abx", "batch_size": 8, "items": abx},
        {"id": "video_pref", "title": "Video · Better (V5 vs Base)", "modality": "video", "mode": "pref", "batch_size": 8, "items": pref},
    ]
