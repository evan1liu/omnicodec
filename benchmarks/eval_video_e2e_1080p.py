"""Non-circular 1080p Video BD-Rate Gate: Stock Microsoft Pass 0 vs Prev vs Unfrozen E2E."""

from __future__ import annotations

import argparse, json
from pathlib import Path
from typing import Any
import cv2, numpy as np, torch
from PIL import Image, ImageDraw

from benchmarks.blind_eval_media import psnr_u8
from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, OmniVideoDCVCUF
from training.train_pulse_e2e_human import _bd_rate


def _load_clip(mp4: Path, max_frames: int = 49) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(mp4))
    fps, frs = float(cap.get(cv2.CAP_PROP_FPS) or 30.0), []
    while len(frs) < max_frames:
        ok, bgr = cap.read()
        if not ok: break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frs.append(rgb[: (rgb.shape[0] // 16) * 16, : (rgb.shape[1] // 16) * 16])
    cap.release()
    return frs[: 1 + ((len(frs) - 1) // HT_FRAME_DELAY) * HT_FRAME_DELAY], fps


@torch.no_grad()
def eval_model(name: str, ckpt: Path, clips: list, img_kf: OmniImageV5PulseROI, topiq: Any, cv_vid: Any, dev: torch.device, crop_out: Path | None = None, refiner_ckpt: Path | None = None) -> list[dict[str, Any]]:
    m = OmniVideoDCVCUF(model_structure="htl").to(dev).eval()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(ck.get("state_dict", ck) if isinstance(ck, dict) else ck, strict=False)
    v5_ref = None
    if refiner_ckpt is not None and refiner_ckpt.exists():
        from omnicodec.neural.video_v5_refiner import TemporalStaticLockRefinerV5
        rck = torch.load(refiner_ckpt, map_location="cpu", weights_only=False)
        rcfg = dict(rck.get("cfg", {"base_ch": 96}))
        if "non_recursive" not in rcfg and "non_recursive" in rck:
            rcfg["non_recursive"] = bool(rck["non_recursive"])
        v5_ref = TemporalStaticLockRefinerV5(**rcfg).to(dev).eval()
        v5_ref.load_state_dict(rck["state_dict"])
    curve, crops = [], []
    for qp in (14, 26, 37, 48):
        kb, tq, jd, ps, mp, bl = [], [], [], [], [], []
        kf_qp = 0 if qp <= 18 else (1 if qp <= 30 else (2 if qp <= 42 else 3))
        for cid, frs, fps in clips:
            kfb, _ = img_kf.compress_rgb_u8(frs[0], qp=kf_qp, use_roi=False)
            kfu = img_kf.decompress_rgb_u8(kfb, use_refiner=False)
            kft = torch.from_numpy(kfu.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            m.set_keyframe_rgb(kft)
            tot_b, blobs = len(kfb), []
            for ci in range((len(frs) - 1) // HT_FRAME_DELAY):
                ch = [torch.from_numpy(f.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev) for f in frs[1 + ci * HT_FRAME_DELAY : 1 + (ci + 1) * HT_FRAME_DELAY]]
                b, _ = m.compress_chunk(ch, qp=qp, reset_feature_memory=False)
                tot_b += len(b); blobs.append(b)
            m.set_keyframe_rgb(kft)
            raw_dt = [x.clamp(0, 1) for b in blobs for x in m.decompress_chunk(b, reset_feature_memory=False)]
            if v5_ref is not None:
                dt = [x.clamp(0, 1) for x in v5_ref.refine_sequence(raw_dt, kft, qp_norm=float(qp) / 63.0, use_static_lock=True)]
            else:
                dt = raw_dt
            du = [(x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8) for x in dt]
            kb.append((tot_b * 8.0) / (len(frs) / fps) / 1000.0)
            fpsnrs = [psnr_u8(a, b) for a, b in zip(frs[1:], du)]
            ps.append(float(np.mean(fpsnrs))); mp.append(float(np.min(fpsnrs)))
            bvals = [float(np.mean(np.abs(np.mean(np.abs(du[k].astype(np.float32) - du[k - 1].astype(np.float32)), 2)[mask] - od[mask]))) for k in range(1, len(du)) for od in [np.mean(np.abs(frs[k + 1].astype(np.float32) - frs[k].astype(np.float32)), 2)] for mask in [od < 3.0] if mask.any()]
            if bvals: bl.append(float(np.mean(bvals)))
            tq.append(float(np.mean([float(topiq(dt[pi], torch.from_numpy(frs[pi + 1].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)).mean().item()) for pi in (3, min(19, len(du) - 1), min(35, len(du) - 1))])))
            n_j, (h, w) = min(16, len(dt)), frs[1].shape[:2]
            c0, c1 = max(0, (h - 720) // 2), max(0, (w - 1280) // 2)
            ov = torch.stack([torch.from_numpy(frs[1 + k][c0 : c0 + 720, c1 : c1 + 1280].astype(np.float32) / 255.0).permute(2, 0, 1) for k in range(n_j)], 1).unsqueeze(0).to(dev)
            rv = torch.stack([dt[k][0, :, c0 : c0 + 720, c1 : c1 + 1280] for k in range(n_j)], 1).unsqueeze(0)
            jd.append(float(cv_vid.predict(rv, ov, dim_order="BCFHW", frames_per_second=30.0)[0].item()))
            if qp == 26 and len(crops) < 4:
                pi = min(19, len(du) - 1)
                crops.append((f"{cid} f{pi+1}", frs[pi + 1][h // 2 - 160 : h // 2 + 160, w // 2 - 160 : w // 2 + 160], du[pi][h // 2 - 160 : h // 2 + 160, w // 2 - 160 : w // 2 + 160]))
        row = {"qp": qp, "kbps": round(float(np.mean(kb)), 1), "topiq_unseen": round(float(np.mean(tq)), 5), "cvvdp_jod": round(float(np.mean(jd)), 4), "psnr_db": round(float(np.mean(ps)), 3), "min_paused_psnr_db": round(float(np.mean(mp)), 3), "static_boil": round(float(np.mean(bl)) if bl else 0.0, 4)}
        curve.append(row)
        print(f"  [{name:12s} qp={qp:2d}] {row['kbps']:6.1f} kbps | TOPIQ={row['topiq_unseen']:.4f} | JOD={row['cvvdp_jod']:.3f} | PSNR={row['psnr_db']:.2f} (min={row['min_paused_psnr_db']:.2f}) | boil={row['static_boil']:.3f}", flush=True)
    if crop_out and crops:
        cv_im = Image.new("RGB", (652, 348 * len(crops)), (18, 20, 26))
        dr = ImageDraw.Draw(cv_im)
        for i, (lbl, oc, rc) in enumerate(crops):
            dr.text((8, i * 348 + 6), f"ORIGINAL — {lbl}", fill=(220, 230, 255)); dr.text((332, i * 348 + 6), f"{name} qp=26 1:1", fill=(255, 220, 140))
            cv_im.paste(Image.fromarray(oc), (0, i * 348 + 26)); cv_im.paste(Image.fromarray(rc), (332, i * 348 + 26))
        cv_im.save(crop_out)
    del m; torch.cuda.empty_cache()
    return curve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=Path("/content/omnicodec/eval_blind_suites/video"))
    ap.add_argument("--stock-ckpt", type=Path, default=Path("/content/omnicodec/models/base_weights/cvpr2026_video_htl.pth.tar"))
    ap.add_argument("--prev-ckpt", type=Path, default=Path("/content/omnicodec/models/omni_video_dcvc_uf.pt"))
    ap.add_argument("--prev-refiner", type=Path, default=Path("/content/omnicodec/models/omni_video_v5_refiner.pt"))
    ap.add_argument("--kf-bundle", type=Path, default=Path("/content/omnicodec/models/omni_image_v5_pulse"))
    ap.add_argument("--cand-ckpt", type=Path, required=True)
    ap.add_argument("--cand-refiner", type=Path, default=None)
    ap.add_argument("--max-clips", type=int, default=8)
    ap.add_argument("--out-json", type=Path, default=Path("/content/omnicodec/eval_video_e2e_1080p.json"))
    args = ap.parse_args()
    import pycvvdp, pyiqa
    from training.train_video_dcvc_uf import ensure_pretrained_dcvc_uf
    if not args.stock_ckpt.exists():
        args.stock_ckpt = ensure_pretrained_dcvc_uf("htl")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    topiq, cv_vid = pyiqa.create_metric("topiq_fr-pipal", device=dev), pycvvdp.cvvdp(display_name="standard_4k", device=dev, quiet=True)
    kf_dir = args.kf_bundle if (args.kf_bundle / "model.pt").exists() else Path("models/omni_image_v5_pulse")
    ensure_pulse_importable()
    from codec.checkpoint import load_model
    img_kf = OmniImageV5PulseROI(load_model(kf_dir, device=dev, entropy=True), refiner=None).to(dev).eval()
    clips = [(p.stem.replace("_orig", ""), *_load_clip(p)) for p in sorted(args.eval_dir.glob("hq_*_orig.mp4"))[: args.max_clips]]
    if not clips:
        clips = [(p.stem.replace("_orig", ""), *_load_clip(p)) for p in sorted(args.eval_dir.glob("*_orig.mp4"))[: args.max_clips]]
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    cs = eval_model("stock_ms_p0", args.stock_ckpt, clips, img_kf, topiq, cv_vid, dev, args.out_json.parent / f"{args.out_json.stem}_crops_stock.png")
    prev_ref = args.prev_refiner if args.prev_refiner and args.prev_refiner.exists() else None
    cp = eval_model("prev_v52", args.prev_ckpt, clips, img_kf, topiq, cv_vid, dev, refiner_ckpt=prev_ref) if args.prev_ckpt.exists() else []
    cc = eval_model("e2e_cand", args.cand_ckpt, clips, img_kf, topiq, cv_vid, dev, args.out_json.parent / f"{args.out_json.stem}_crops_cand.png", refiner_ckpt=args.cand_refiner)
    bdr = {k: (None if not ref else round(_bd_rate([x["kbps"] for x in ref], [x[mk] for x in ref], [x["kbps"] for x in cc], [x[mk] for x in cc]) or 0.0, 2)) for k, ref, mk in [("vs_Stock_TOPIQ", cs, "topiq_unseen"), ("vs_Stock_JOD", cs, "cvvdp_jod"), ("vs_Stock_PSNR", cs, "psnr_db"), ("vs_Stock_MinPSNR", cs, "min_paused_psnr_db"), ("vs_Prev_TOPIQ", cp, "topiq_unseen"), ("vs_Prev_JOD", cp, "cvvdp_jod")]}
    args.out_json.write_text(json.dumps({"clips": [c[0] for c in clips], "stock": cs, "prev": cp, "cand": cc, "bd_rate_pct": bdr}, indent=2))
    print("\n=== 1080P VIDEO E2E BD-RATE (%) ===\n" + json.dumps(bdr, indent=2), flush=True)


if __name__ == "__main__":
    main()
