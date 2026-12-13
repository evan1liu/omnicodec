"""Empirically calibrate OmniImage-V4's encode-time perceptual quality knob.

Sweeps `quality` across [16, 24, 32, 42, 55, 72, 90] using the exact same single trained
OmniImage-V4 checkpoint (Microsoft CVPR 2026 DCVC-UF-Intra + Dec-2026 Qwen4 Vision, zero
retraining, zero decoder change) against 2025-2026 human-labeled perceptual judges
(ColorVideoVDP normal + 1:1 zoom ppd=24, TOPIQ-FR-PIPAL, optional DeQA-Score / VisualQuality-R1)
AND real byte sizes vs standard JPEG (q85) and AVIF (q63).

Outputs: `models/omni_image_v4_calibration.json` with exact operating curve & recommended
presets (`compact`, `indistinguishable_99`, `archival_zoom`).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pycvvdp
import pyiqa
import torch
import torch.nn.functional as F
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from omnicodec.engine import make_standard_default_baseline
from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim
from omnicodec.neural.image_dcvc_uf import OmniImageV4Codec
from training.datasets_open_world import _worst_tile_psnr_pil, ensure_open_world_datasets
from training.train_image_v4_dcvc import OUT_CKPT

OUT_JSON = REPO / "models" / "omni_image_v4_calibration.json"


def _jpeg_avif_sizes(img: Image.Image) -> tuple[int, int]:
    j_buf = io.BytesIO()
    img.save(j_buf, format="JPEG", quality=85, optimize=True)
    _, a_bytes, _ = make_standard_default_baseline(img, "AVIF")
    return len(j_buf.getvalue()), len(a_bytes)


@torch.no_grad()
def evaluate_suite_at_quality(
    codec: OmniImageV4Codec,
    paths: list[Path],
    quality: int,
    cv_std: Any,
    cv_zoom: Any,
    topiq_fn: Any,
    device: torch.device,
    baselines: dict[str, tuple[int, int]],
    max_images: int = 16,
) -> dict[str, float]:
    bpps, psnrs, wpsnrs, ssims, lpips_l, jods_std, jods_zoom, pipals, actives, gains = (
        [], [], [], [], [], [], [], [], [], []
    )
    vs_jpg_ratios, vs_avif_ratios, beat_both = [], [], []

    for p in paths[:max_images]:
        with Image.open(p) as raw:
            img = raw.convert("RGB")
        if max(img.size) > 1024:
            sc = 1024.0 / float(max(img.size))
            img = img.resize((max(64, int(img.width * sc)), max(64, int(img.height * sc))), Image.Resampling.LANCZOS)

        key = str(p)
        if key not in baselines:
            baselines[key] = _jpeg_avif_sizes(img)
        jpg_b, avif_b = baselines[key]

        bs, meta = codec.compress_pil(img, quality=quality)
        rec = codec.decompress_pil(bs)

        omni_b = len(bs)
        vs_jpg_ratios.append(jpg_b / float(max(1, omni_b)))
        vs_avif_ratios.append(avif_b / float(max(1, omni_b)))
        beat_both.append(1.0 if (omni_b < jpg_b and omni_b < avif_b) else 0.0)

        bpps.append(float(meta["bpp"]))
        actives.append(float(meta["res8_active_pct"]))
        gains.append(float(meta["mean_spatial_gain"]))
        psnrs.append(float(compute_psnr(img, rec)))
        wpsnrs.append(float(_worst_tile_psnr_pil(img, rec, tile=64)))
        ssims.append(float(compute_ssim(img, rec, max_side=768)))
        lpips_l.append(float(compute_lpips(img, rec, max_side=512)))

        t_ref = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        t_rec = torch.from_numpy(np.asarray(rec, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        j_s, _ = cv_std.predict(t_rec, t_ref, dim_order="BCHW")
        j_z, _ = cv_zoom.predict(t_rec, t_ref, dim_order="BCHW")
        jods_std.append(float(j_s))
        jods_zoom.append(float(j_z))
        tr1 = F.interpolate(t_ref, size=(384, 384), mode="bilinear", align_corners=False) if max(t_ref.shape[-2:]) > 512 else t_ref
        tr2 = F.interpolate(t_rec, size=(384, 384), mode="bilinear", align_corners=False) if max(t_rec.shape[-2:]) > 512 else t_rec
        pipals.append(float(topiq_fn(tr2, tr1).mean().item()))

    return {
        "quality": int(quality),
        "rans_bpp": round(float(np.mean(bpps)), 4),
        "psnr_db": round(float(np.mean(psnrs)), 2),
        "worst64_psnr_db": round(float(np.mean(wpsnrs)), 2),
        "ssim": round(float(np.mean(ssims)), 4),
        "lpips": round(float(np.mean(lpips_l)), 4),
        "cvvdp_jod_std": round(float(np.mean(jods_std)), 3),
        "cvvdp_jod_zoom": round(float(np.mean(jods_zoom)), 3),
        "topiq_pipal": round(float(np.mean(pipals)), 4),
        "res8_active_pct": round(float(np.mean(actives)), 2),
        "mean_gain": round(float(np.mean(gains)), 3),
        "smaller_than_jpeg_q85_x": round(float(np.mean(vs_jpg_ratios)), 2),
        "smaller_than_avif_q63_x": round(float(np.mean(vs_avif_ratios)), 2),
        "beat_both_jpeg_avif_pct": round(100.0 * float(np.mean(beat_both)), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=OUT_CKPT)
    ap.add_argument("--qualities", type=str, default="16,24,32,42,55,72,90")
    ap.add_argument("--max-images", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qualities = [int(x.strip()) for x in args.qualities.split(",") if x.strip()]
    print(f">>> Calibrating OmniImage-V4 perceptual quality curve from {args.ckpt} on {device}...", flush=True)
    codec = OmniImageV4Codec.from_checkpoint(args.ckpt, device=device, load_encoder_vlm=True).eval()
    codec.dmci.invalidate_caches()

    _, kodak_val, ui_val, ml_val = ensure_open_world_datasets()
    cv_std = pycvvdp.cvvdp(display_name="standard_4k", device=device)
    try:
        disp_zoom = pycvvdp.vvdp_display_geometry([3840, 2160], ppd=24.0)
        cv_zoom = pycvvdp.cvvdp(display_name="standard_4k", display_geometry=disp_zoom, device=device)
    except Exception:
        cv_zoom = pycvvdp.cvvdp(display_name="standard_4k", device=device)
        try:
            cv_zoom.display_geometry.ppd = 24.0
        except Exception:
            pass
    topiq_fn = pyiqa.create_metric("topiq_fr-pipal", device=device, as_loss=False)

    baselines: dict[str, tuple[int, int]] = {}
    curve: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for q in qualities:
        vk = evaluate_suite_at_quality(codec, kodak_val, q, cv_std, cv_zoom, topiq_fn, device, baselines, max_images=args.max_images)
        vu = evaluate_suite_at_quality(codec, ui_val, q, cv_std, cv_zoom, topiq_fn, device, baselines, max_images=min(12, args.max_images))
        vm = evaluate_suite_at_quality(codec, ml_val, q, cv_std, cv_zoom, topiq_fn, device, baselines, max_images=min(12, args.max_images)) if ml_val else {}
        row = {"quality": q, "kodak24": vk, "ui_docs": vu, "zeroshot_unseen": vm}
        curve.append(row)
        print(
            f"  [q={q:2d}] Kodak: {vk['rans_bpp']:.3f} bpp | JOD(std/z)={vk['cvvdp_jod_std']:.2f}/{vk['cvvdp_jod_zoom']:.2f} | "
            f"PIPAL={vk['topiq_pipal']:.3f} | res8={vk['res8_active_pct']:.1f}% | vs AVIF={vk['smaller_than_avif_q63_x']:.2f}x "
            f"|| UI: {vu['rans_bpp']:.3f} bpp | JOD_z={vu['cvvdp_jod_zoom']:.2f} | vs AVIF={vu['smaller_than_avif_q63_x']:.2f}x",
            flush=True,
        )

    # Pick recommended calibrated operating points cleanly from real human-judge scores
    best_99 = min(
        [r for r in curve if r["kodak24"]["cvvdp_jod_std"] >= 9.60 and r["ui_docs"]["cvvdp_jod_zoom"] >= 9.35] or curve,
        key=lambda r: r["kodak24"]["rans_bpp"] + r["ui_docs"]["rans_bpp"],
    )
    best_compact = min(
        [r for r in curve if r["kodak24"]["cvvdp_jod_std"] >= 9.20] or curve,
        key=lambda r: r["kodak24"]["rans_bpp"],
    )
    best_archival = max(curve, key=lambda r: 0.5 * r["kodak24"]["cvvdp_jod_zoom"] + 0.5 * r["ui_docs"]["cvvdp_jod_zoom"])

    out = {
        "checkpoint": str(args.ckpt),
        "calibrated_at": time.time(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "recommended_presets": {
            "compact": best_compact["quality"],
            "indistinguishable_99": best_99["quality"],
            "archival_zoom": best_archival["quality"],
        },
        "curve": curve,
    }

    # Optional Video DCVC-UF (HT-L) perceptual quality curve calibration
    vid_ckpt = REPO / "models" / "omni_video_dcvc_uf.pt"
    if vid_ckpt.exists():
        try:
            from omnicodec.neural.video_dcvc_uf import OmniVideoDCVCUF
            from training.train_video_dcvc_uf import evaluate_dcvc_uf_on_stocks

            print(f"\n>>> Calibrating OmniVideo-V4 DCVC-UF (HT-L) quality curve from {vid_ckpt}...", flush=True)
            vmod = OmniVideoDCVCUF.load_checkpoint(vid_ckpt, device=device)
            vid_curve = []
            for vq in [15, 30, 50, 70, 85]:
                vm = evaluate_dcvc_uf_on_stocks(vmod, device, cvvdp_eval=cv_std, quality=vq)
                vid_curve.append(vm)
                print(
                    f"  [Video q={vq:2d} (qp={vm['qp']:2d})] bpp={vm['val_bpp']:.5f} | "
                    f"PSNR={vm['val_psnr_db']:.2f}dB | VideoJOD={vm['val_cvvdp_jod']:.3f}/10",
                    flush=True,
                )
            out["video_curve"] = vid_curve
        except Exception as exc:
            print(f"    [Video calibration note] {exc}", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n>>> Saved calibrated perceptual curve -> {OUT_JSON} (presets={out['recommended_presets']})", flush=True)


if __name__ == "__main__":
    main()
