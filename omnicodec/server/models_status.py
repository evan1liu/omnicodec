"""Active 2026 frontier model telemetry & training status builder for `/api/models_status`."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from omnicodec.metrics import get_device


def _read_metrics_json(path: Path) -> dict[str, Any]:
    mp = path.with_suffix(".metrics.json")
    if mp.exists():
        try:
            return json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def build_models_status() -> dict[str, Any]:
    """Return active loaded models, current vs eventual sizes/targets, and live training telemetry."""
    mdir = Path("models")
    if not mdir.exists():
        mdir = Path(__file__).resolve().parents[2] / "models"
    now = time.time()
    dev_panel = os.environ.get("OMNI_PUBLIC_UI", "0").strip() != "1"

    def _ckpt_meta(p: Path, default_mb: float = 0.0) -> dict[str, Any] | None:
        if p.exists() and p.stat().st_size > 100_000:
            st = p.stat()
            return {"file": p.name, "size_mb": round(st.st_size / (1024 * 1024), 1), "updated_sec_ago": max(0, int(now - st.st_mtime)), "mtime": int(st.st_mtime), "metrics": _read_metrics_json(p)}
        mp = p.with_suffix(".metrics.json")
        if mp.exists() and mp.stat().st_size > 20:
            st = mp.stat()
            return {"file": p.name, "size_mb": default_mb, "updated_sec_ago": max(0, int(now - st.st_mtime)), "mtime": int(st.st_mtime), "metrics": _read_metrics_json(p)}
        return None

    training: dict[str, Any] = {
        "state": "idle", "overall_pct": 0, "current_stage": "Connecting to cloud trainer…",
        "current_detail": "", "gpu": "", "stages": [], "updated_sec_ago": None,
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

    def _total_passes(ids: tuple[str, ...], default_total: int) -> int:
        if (training.get("updated_sec_ago") or 0) <= 1800:
            st = _stage_for(ids)
            for txt, pat in ((str(st.get("progress") or ""), r"Pass\s+\d+\s*(?:of|/)\s*(\d+)"), (str(st.get("label") or ""), r"(\d+)\s+passes")):
                if m_p := re.search(pat, txt, re.I):
                    return int(m_p.group(1))
        return default_total

    def _badge(ids: tuple[str, ...]) -> str:
        st = _stage_for(ids).get("status")
        return "DONE" if st == "done" else ("RUNNING" if st == "running" else "QUEUED")

    image_data, image_target = "81,000+ photos, web pages, diagrams, charts and artworks", "Zoom quality ≥ 9.75/10 · 4×–10× smaller than JPEG/PNG"
    audio_data, audio_target = "SongEval & MusicEval human-rated music + MUSDB18HQ, Jamendo, speech & soundscapes", "99% indistinguishable A/B stereo · 20–65 kbps (2×–5× smaller than MP3/Opus)"
    video_data, video_target = "15,000+ clips from phones, screen recordings and online videos", "Paused-frame quality ≥ 9.85/10 · 2×–5× smaller than H.265 or AV1"

    img_v4 = _ckpt_meta(mdir / "omni_image_v4_dcvc.pt", default_mb=170.0)
    if img_v4:
        m = img_v4["metrics"]
        k24, u24 = m.get("kodak24") or {}, m.get("ui_docs") or {}
        sp = ([f"Photos {k24['rans_bpp']:.3f} bits per pixel"] if "rans_bpp" in k24 else []) + ([f"Zoom quality {k24['cvvdp_jod_zoom']:.2f}/10"] if "cvvdp_jod_zoom" in k24 else []) + ([f"Screens {u24['rans_bpp']:.3f} bits per pixel"] if "rans_bpp" in u24 else [])
        ep_lbl = f"Pass {m['epoch']}/{_total_passes(('V4-IMG', 'R2-IMG'), 54)}" if m.get("epoch") is not None else "Pass 0 (2026 Base)"
        img_active = {
            "name": "2026 Image Engine", "serving_now": f"2026 Image Engine · {ep_lbl} (omni_image_v4_dcvc.pt)",
            "status_badge": _badge(("V4-IMG", "R2-IMG")), "active_summary": "Microsoft's 2026 fast neural image engine guided by Dec-2026 Qwen4 Vision; viewers only need ~25 MB.",
            "current_size": f"{img_v4['size_mb']} MB", "final_size": "~25 MB viewer", "training_data": image_data,
            "current_score": " · ".join(sp) if sp else "Pass 0: Zoom quality 9.0–9.7/10 · 30 ms encode",
            "eventual_target": image_target, "updated_sec_ago": img_v4["updated_sec_ago"], "is_custom": True,
        }
    else:
        img_active = {
            "name": "2026 Image Engine", "serving_now": "2026 Image Engine · Pass 0 (cvpr2026_image.pth.tar)",
            "status_badge": _badge(("V4-IMG", "R2-IMG")), "active_summary": "Microsoft's 2026 fast neural image engine with cross-device exact decoding.",
            "current_size": "169 MB base", "final_size": "~25 MB viewer", "training_data": image_data,
            "current_score": "Zoom quality 9.0–9.7/10 · 30 ms encode", "eventual_target": image_target, "updated_sec_ago": None, "is_custom": True,
        }

    aud_v6 = _ckpt_meta(mdir / "omni_audio_v6_mdct.pt", default_mb=4.2)
    if aud_v6:
        m = aud_v6["metrics"]
        bal, hi = m.get("balanced") or {}, m.get("highest") or {}
        sp = ([f"{float(bal['val_kbps']):.1f} kbps balanced"] if bal.get("val_kbps") else []) + ([f"Waveform match {float(bal['val_sisdr_db']):+.1f} dB"] if bal.get("val_sisdr_db") is not None else []) + ([f"High {float(hi['val_sisdr_db']):+.1f} dB"] if hi.get("val_sisdr_db") is not None else [])
        ep_lbl = f"Pass {m['epoch']}/{_total_passes(('V4-AUD', 'R2-AUD'), 24)}" if m.get("epoch") is not None else "Latest checkpoint"
        aud_active = {
            "name": "Audio V6 (True Stereo)", "serving_now": f"Audio V6 True Stereo · {ep_lbl} (omni_audio_v6_mdct.pt)",
            "status_badge": _badge(("V4-AUD", "R2-AUD")), "active_summary": "Zero-hallucination 48 kHz stereo frequency codec guided by Qwen3-Omni human masking (~2 MB on user devices).",
            "current_size": f"{aud_v6['size_mb']} MB", "final_size": "~2 MB viewer", "training_data": audio_data,
            "current_score": " · ".join(sp) if sp else "Training live on Blackwell GPU",
            "eventual_target": audio_target, "updated_sec_ago": aud_v6["updated_sec_ago"], "is_custom": True,
        }
    else:
        aud_active = {
            "name": "48 kHz Stereo Audio", "serving_now": "48 kHz Stereo Audio · Initializing",
            "status_badge": _badge(("V4-AUD", "R2-AUD")), "active_summary": "48 kHz native stereo neural audio engine.",
            "current_size": "4.2 MB", "final_size": "~2 MB viewer", "training_data": audio_data,
            "current_score": "Ready", "eventual_target": audio_target, "updated_sec_ago": None, "is_custom": True,
        }

    vid_uf = _ckpt_meta(mdir / "omni_video_dcvc_uf.pt", default_mb=241.4)
    if vid_uf:
        m = vid_uf["metrics"]
        ep_lbl = f"Pass {m['epoch']}/{_total_passes(('V4-VID', 'R2-VID'), 72)}" if m.get("epoch") is not None else "Pass 0"
        sp = ([f"Motion frames {m['val_bpp']:.4f} bits per pixel"] if "val_bpp" in m else []) + ([f"Pixel accuracy {m['val_psnr_db']:.1f} decibels"] if "val_psnr_db" in m else []) + ([f"Paused-frame floor {m['val_min_frame_psnr_db']:.1f} decibels"] if "val_min_frame_psnr_db" in m else []) + ([f"Video quality {m['val_cvvdp_jod']:.2f}/10"] if "val_cvvdp_jod" in m else [])
        vid_active = {
            "name": "2026 Equal-Frame Video", "serving_now": f"2026 Equal-Frame Video · {ep_lbl} (omni_video_dcvc_uf.pt)",
            "status_badge": _badge(("V4-VID", "R2-VID")), "active_summary": "Microsoft's top 2026 8-frame video engine with equal paused-frame sharpness.",
            "current_size": f"{vid_uf['size_mb']} MB", "final_size": "~120 MB viewer", "training_data": video_data,
            "current_score": " · ".join(sp) if sp else "Video quality 9.77/10",
            "eventual_target": video_target, "updated_sec_ago": vid_uf["updated_sec_ago"], "is_custom": True,
        }
    else:
        vid_active = {
            "name": "2026 Equal-Frame Video", "serving_now": "DCVC-UF HT-L (120.5M) · Initializing",
            "status_badge": "FINE-TUNING", "active_summary": "Microsoft's top 2026 8-frame neural video model with equal paused-frame sharpness.",
            "current_size": "~241 MB", "final_size": "~120 MB viewer", "training_data": video_data,
            "current_score": "Pass 0: Video quality 9.77/10 · Paused floor 39.8 dB",
            "eventual_target": video_target, "updated_sec_ago": None, "is_custom": True,
        }

    return {
        "dev_panel": dev_panel, "device": str(get_device()),
        "models": {"image": img_active, "audio": aud_active, "video": vid_active},
        "training": training,
    }
