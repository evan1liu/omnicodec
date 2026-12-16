"""Crisp HD (>=720p) Video builder for expanded unseen blind eval suites (:8080/eval)."""

from __future__ import annotations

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
            "-c:v", "libx264", "-preset", "fast", "-crf", "14",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert p.stdin is not None
    for fr in frames:
        p.stdin.write(np.ascontiguousarray(fr[:h2, :w2]).tobytes())
    p.stdin.close()
    p.wait()


def _collect_hd_sources(tmp_src: Path) -> list[tuple[str, Path]]:
    from huggingface_hub import hf_hub_download

    cands: list[tuple[str, Path]] = []
    for tar_idx in (9, 10):
        tar_p = hf_hub_download(
            "lmms-lab/LLaVA-Video-178K",
            f"0_30_s_youtube_v0_1/0_30_s_youtube_v0_1_videos_{tar_idx}.tar.gz",
            repo_type="dataset",
        )
        with tarfile.open(tar_p, "r:gz") as tf:
            for m in tf.getmembers():
                if len(cands) >= 60:
                    break
                if m.isfile() and m.name.endswith(".mp4") and 500_000 < m.size < 25_000_000:
                    dst = tmp_src / f"yt_{tar_idx}_{len(cands):02d}.mp4"
                    sf_in = tf.extractfile(m)
                    if sf_in is not None: dst.write_bytes(sf_in.read())
                    cap = cv2.VideoCapture(str(dst))
                    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    cap.release()
                    if min(w0, h0) >= 720:
                        cands.append(("HD Camera", dst))
                    else:
                        dst.unlink(missing_ok=True)
        if len(cands) >= 16:
            break
    for pat in ("datasets--HumynLabs--flight*", "datasets--vvijwal--Quick_Commerce*", "datasets--ijlewis--Food_Delivery*"):
        for root in Path.home().glob(f".cache/huggingface/hub/{pat}/snapshots/*"):
            for mp in sorted(root.rglob("*.mp4"))[-12:]:
                cands.append(("HD Screen", mp))
    return cands


def build_video_suites(dev: torch.device, out_dir: Path) -> list[dict[str, Any]]:
    from omnicodec.neural.image_dcvc_uf import OmniImageV4Codec
    from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, OmniVideoDCVCUF
    from omnicodec.neural.video_v5_refiner import TemporalStaticLockRefinerV5

    vdir, tmp_src = out_dir / "video", Path("/tmp/hd_eval_src_vids")
    vdir.mkdir(parents=True, exist_ok=True)
    tmp_src.mkdir(parents=True, exist_ok=True)
    dcvc = OmniVideoDCVCUF(model_structure="htl").to(dev).eval()
    dcvc.load_state_dict(torch.load("/content/omnicodec/models/omni_video_dcvc_uf.pt", map_location="cpu", weights_only=False).get("state_dict", {}), strict=False)
    ck = torch.load("/content/omnicodec/models/omni_video_v5_refiner.pt", map_location="cpu", weights_only=False)
    refiner = TemporalStaticLockRefinerV5(**ck.get("cfg", {"base_ch": 96})).to(dev).eval()
    refiner.load_state_dict(ck["state_dict"])
    img_kf = OmniImageV4Codec.from_checkpoint("/content/omnicodec/models/omni_image_v4_dcvc.pt", device=dev, load_encoder_vlm=False).eval()

    abx, pref, n_cam, n_scr = [], [], 0, 0
    for kind, mp in _collect_hd_sources(tmp_src):
        if (kind == "HD Camera" and n_cam >= 10) or (kind == "HD Screen" and n_scr >= 4):
            continue
        cap = cv2.VideoCapture(str(mp))
        fps, w0, h0 = float(cap.get(cv2.CAP_PROP_FPS) or 30.0), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if min(w0, h0) < 720 or fps < 15.0:
            cap.release()
            continue
        sc = min(1.0, 1280.0 / max(w0, h0))
        tw, th = max(64, (int(round(w0 * sc)) // 16) * 16), max(64, (int(round(h0 * sc)) // 16) * 16)
        frs: list[np.ndarray] = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, 15)
        while len(frs) < 49:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frs.append(cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA) if (rgb.shape[1], rgb.shape[0]) != (tw, th) else rgb)
        cap.release()
        if len(frs) < 49 or float(np.mean(np.abs(frs[24].astype(np.float32) - frs[0].astype(np.float32)))) < 2.0:
            continue
        if kind == "HD Camera":
            n_cam += 1
            cid, label = f"hd_cam_{n_cam:02d}", f"HD Camera · #{n_cam:02d} ({tw}×{th})"
        else:
            n_scr += 1
            cid, label = f"hd_scr_{n_scr:02d}", f"HD Screen · #{n_scr:02d} ({tw}×{th})"
        kf_blob, _ = img_kf.compress_pil(Image.fromarray(frs[0]), quality=55)
        kf_u8 = np.asarray(img_kf.decompress_pil(kf_blob), dtype=np.uint8)
        kf_t = torch.from_numpy(kf_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
        dcvc.set_keyframe_rgb(kf_t)
        tot_b, blobs = len(kf_blob), []
        for ci in range(6):
            ch = [torch.from_numpy(f.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev) for f in frs[1 + ci * HT_FRAME_DELAY : 1 + (ci + 1) * HT_FRAME_DELAY]]
            b, _ = dcvc.compress_chunk(ch, qp=26, reset_feature_memory=False)
            tot_b += len(b)
            blobs.append(b)
        dcvc.set_keyframe_rgb(kf_t)
        dec_t = [x.clamp(0, 1) for b in blobs for x in dcvc.decompress_chunk(b, reset_feature_memory=False)]
        with torch.no_grad():
            ref_t = refiner.refine_sequence(dec_t, kf_t, qp_norm=26.0 / 63.0, use_static_lock=True)
        v0 = [kf_u8] + [(x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8) for x in dec_t]
        v5 = [kf_u8] + [(x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8) for x in ref_t]
        p_o, p_v5, p_v0 = vdir / f"{cid}_orig.mp4", vdir / f"{cid}_v5.mp4", vdir / f"{cid}_v0.mp4"
        _write_mp4(frs, fps, p_o)
        _write_mp4(v5, fps, p_v5)
        _write_mp4(v0, fps, p_v0)
        kbps = (tot_b * 8.0) / (len(frs) / fps) / 1000.0
        ps0 = float(np.mean([psnr_u8(a, b) for a, b in zip(frs[1:], v0[1:])]))
        ps5 = float(np.mean([psnr_u8(a, b) for a, b in zip(frs[1:], v5[1:])]))
        l5, l0 = f"OmniVideo-V5 ({kbps:.0f} kbps · {ps5:.1f} dB)", f"Base DCVC-UF ({kbps:.0f} kbps · {ps0:.1f} dB)"
        abx.append({"label": label, "orig": f"/api/eval/media/video/{p_o.name}", "omni": f"/api/eval/media/video/{p_v5.name}", "omni_label": l5})
        pref.append({"label": label, "orig": f"/api/eval/media/video/{p_o.name}", "treatment": f"/api/eval/media/video/{p_v5.name}", "control": f"/api/eval/media/video/{p_v0.name}", "treatment_label": l5, "control_label": l0})
        print(f"  [video] {label:28s} | {kbps:5.0f} kbps | V0={ps0:.2f}dB -> V5={ps5:.2f}dB ({ps5-ps0:+.2f}dB)", flush=True)
        if n_cam >= 10 and n_scr >= 4:
            break
    return [
        {"id": "video_abx", "title": "Video · Spot (HD)", "modality": "video", "mode": "abx", "batch_size": 5, "items": abx},
        {"id": "video_pref", "title": "Video · Better (V5 vs Base)", "modality": "video", "mode": "pref", "batch_size": 5, "items": pref},
    ]
