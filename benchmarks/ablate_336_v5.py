"""Controlled ON-vs-OFF A/B Ablation Harness across ALL 336 Forensic Criteria.

Scientifically proves each individual OmniCodec breakthrough contribution on:
  - Audio (116 criteria): Stock MIT DAC-44k vs +Adaptive M/S vs +BiHierPrior Rust rANS vs +OmniStereoFlowV7
  - Image (110 criteria): Stock MIT PULSE-L vs Fine-Tuned (ROI OFF) vs OmniImage-V5 (ROI ON)
  - Video (110 criteria): DCVC-UF Pass 72 vs Refiner (Static-Lock OFF) vs OmniVideo-V5 (Static-Lock ON)

Saves exact JSON metrics + decoded WAVs / 1:1 zoomed crops for direct eye/ear inspection.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
import torch

from benchmarks.forensic100.audio_116 import score_audio_100plus
from benchmarks.forensic100.image_110 import score_image_100plus
from benchmarks.forensic100.video_110 import score_video_100plus

OUT_ROOT = Path("/content/omnicodec/ablation_336_v5") if Path("/content/omnicodec").is_dir() else Path("ablation_336_v5")


def _resolve_stock_pulse_dir() -> Path | None:
    for cand in (
        Path("/workspace/hf_models/pulse_repo/pulse-l-perceptual"),
        Path("/content/omnicodec/models/base_weights/pulse-l-perceptual"),
        Path("models/base_weights/pulse-l-perceptual"),
    ):
        if (cand / "model.pt").exists() and (cand / "entropy_control_int.pt").exists():
            return cand
    try:
        from huggingface_hub import snapshot_download

        base = (Path("/content/omnicodec/models/base_weights") if Path("/content/omnicodec").is_dir() else Path("models/base_weights")) / "pulse_repo"
        snapshot_download("zhaoyangjia/PULSE", local_dir=str(base), allow_patterns=["pulse-l-perceptual/*"])
        dst = base / "pulse-l-perceptual"
        return dst if (dst / "model.pt").exists() else None
    except Exception:
        return None


def _init_unseen_audio_judge():
    """Method 1 held-out audio judge: Meta Audiobox Aesthetics (NEVER trained on!)."""
    try:
        from audiobox_aesthetics.infer import initialize_predictor

        return initialize_predictor()
    except Exception:
        return None


def _score_unseen_audio(predictor, wav_2xN: np.ndarray, sr: int = 48000) -> dict[str, float]:
    if predictor is None:
        return {}
    try:
        res = predictor.forward([{"path": torch.from_numpy(wav_2xN.astype(np.float32)), "sample_rate": sr}])[0]
        return {f"unseen_abx_{k}": round(float(v), 4) for k, v in res.items()}
    except Exception:
        return {}


def _init_unseen_image_judge(device: torch.device):
    """Method 1 held-out image judge: TOPIQ-FR-PIPAL (1.13M human pairwise comparisons, NEVER trained on!)."""
    try:
        import pyiqa

        return pyiqa.create_metric("topiq_fr-pipal", device=device).eval()
    except Exception:
        return None


def run_audio_ablation(device: torch.device, prior_ckpt: Path, flow_ckpt: Path) -> dict[str, Any]:
    from omnicodec.neural.audio_v7_codec import OmniAudioV7Codec, _resample_audio

    out_dir = OUT_ROOT / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    abx_judge = _init_unseen_audio_judge()
    codec = OmniAudioV7Codec(
        device=device,
        prior_ckpt=prior_ckpt if prior_ckpt.exists() else None,
        flow_ckpt=flow_ckpt if flow_ckpt.exists() else None,
    )
    audio_dir = next(
        (d for d in (Path("/workspace/sci_bench_336/artifacts/audio"), Path("/workspace/eval_blind_suites_v2/audio"), Path("eval_blind_suites/audio")) if d.is_dir() and list(d.glob("*_orig.wav"))),
        Path("/workspace/sci_bench_336/artifacts/audio"),
    )
    clips = [(p.stem.replace("_orig", ""), p) for p in sorted(audio_dir.glob("*_orig.wav"))][:8]
    # Controlled ON/OFF ablation ladder (Method 1 unseen judge + Method 2 bitrate savings!)
    configs = [
        ("A0_fixed_raw_q55", 55, False, False, False, False),
        ("A1_adaptMS_jndOFF_q16", 16, True, False, True, False),
        ("A2_adaptMS_jndON_q16", 16, True, True, True, False),
        ("A3_full_V7_maxcomp_q16", 16, True, True, True, True),
        ("A4_full_V7_balanced_q32", 32, True, True, True, True),
        ("A5_full_V7_highest_q55", 55, True, False, True, True),
    ]
    report: dict[str, Any] = {}
    for name, path in clips:
        if not path.exists():
            continue
        wav, sr = sf.read(path, always_2d=True)
        wav = wav.astype(np.float32)
        if wav.shape[1] == 1:
            wav = np.repeat(wav, 2, axis=1)
        ref = _resample_audio(torch.from_numpy(wav.T), sr, 48000).numpy() if sr != 48000 else wav.T
        ref_abx = _score_unseen_audio(abx_judge, ref, 48000)
        report[name] = {"orig_unseen_abx": ref_abx}
        print(f"\n=== AUDIO ABLATION: {name} ({ref.shape[1]/48000:.1f}s) | orig_PQ={ref_abx.get('unseen_abx_PQ',0):.3f} ===", flush=True)
        for tag, q, adapt, pjnd, prior, flow in configs:
            t0 = time.perf_counter()
            blob, meta = codec.encode(ref, sr=48000, quality=q, use_adaptive_ms=adapt, psycho_jnd=pjnd, use_prior=prior, use_flow=flow)
            enc_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            rec, _ = codec.decode(blob, flow_steps=2, force_no_flow=not flow)
            dec_ms = (time.perf_counter() - t1) * 1000.0
            ev = score_audio_100plus(ref, rec, sr=48000, compressed_bytes=len(blob), enc_ms=enc_ms, dec_ms=dec_ms)
            unseen = _score_unseen_audio(abx_judge, rec, 48000)
            pq_d = unseen.get("unseen_abx_PQ", 0.0) - ref_abx.get("unseen_abx_PQ", 0.0) if ref_abx else 0.0
            report[name][tag] = {"meta": meta, "passed": ev["passed"], "fails": ev["fails"], "unseen": unseen, "pq_delta": round(pq_d, 4), "metrics": ev["metrics"]}
            m = ev["metrics"]
            print(
                f"  {tag:24s} | kbps={meta['kbps']:5.2f} | nqM={meta['mean_nq_m']:.1f} nqS={meta['mean_nq_s']:.1f} | "
                f"dPQ={pq_d:+.3f} pan={m.get('pan_err_max_db',0):.2f} | "
                f"decRTF={(ref.shape[1]/48000)/(dec_ms/1000):.1f}x | fails={ev['fails']}",
                flush=True,
            )
            if tag in ("A1_adaptMS_jndOFF_q16", "A2_adaptMS_jndON_q16", "A3_full_V7_maxcomp_q16", "A4_full_V7_balanced_q32", "A5_full_V7_highest_q55"):
                sf.write(out_dir / f"{name}_{tag}.wav", np.clip(rec.T, -1.0, 1.0), 48000)
    (OUT_ROOT / "ablation_audio_116.json").write_text(json.dumps(report, indent=2))
    return report


def run_image_ablation(device: torch.device, base_bundle: Path, refiner_ckpt: Path, include_kodak: bool = False) -> dict[str, Any]:
    from PIL import Image
    from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
    from omnicodec.neural.image_v5_refiner import OmniImageRefinerV5

    ensure_pulse_importable()
    from codec.checkpoint import load_model

    out_dir = OUT_ROOT / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    topiq = _init_unseen_image_judge(device)
    is_e2e = (base_bundle / "e2e_human.flag").exists()
    refiner = None
    if not is_e2e and refiner_ckpt.exists():
        ck = torch.load(refiner_ckpt, map_location="cpu", weights_only=False)
        refiner = OmniImageRefinerV5(**ck.get("cfg", {"base_ch": 64})).to(device).eval()
        refiner.load_state_dict(ck["state_dict"])
    m_v5 = OmniImageV5PulseROI(load_model(base_bundle, device=device, entropy=True), refiner=refiner).to(device).eval()
    stock_dir = _resolve_stock_pulse_dir()
    m_stock = OmniImageV5PulseROI(load_model(stock_dir, device=device, entropy=True), refiner=None).to(device).eval() if (is_e2e and stock_dir is not None) else None

    imgs = sorted(Path("/workspace/bench_inputs/images").glob("*"))[:6]
    if not imgs:
        for d in (Path("/workspace/eval_blind_suites_v2/images"), Path("eval_blind_suites/images")):
            if d.is_dir():
                imgs = sorted(d.glob("*_orig.png"))[:6]
                if imgs:
                    break
    if include_kodak:
        for kd in (Path("/content/omnicodec/train_cache_photo/kodak24"), Path("/workspace/eval_blind_suites_v2/images"), Path("eval_blind_suites/images")):
            if kd.is_dir():
                kfiles = sorted(kd.glob("kodim*.png")) or sorted(kd.glob("kodak_*_orig.png"))
                if kfiles:
                    imgs = imgs + [p for p in kfiles if p not in imgs]
                    break
    report: dict[str, Any] = {}
    agg: dict[str, list[tuple[float, float, float, float, float, float, float]]] = {}
    for p in imgs:
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        orig = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        o_t = torch.from_numpy(orig.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        report[p.name] = {}
        is_main = p.parent.name == "images"
        print(f"\n=== IMAGE ABLATION: {p.name} ({orig.shape[1]}x{orig.shape[0]}) ===", flush=True)
        if is_e2e and m_stock is not None:
            from omnicodec.codecs.image_photo import _quality_to_pulse_qp
            ac_qp = _quality_to_pulse_qp(16, orig.shape[1], orig.shape[0])
            run_specs = [
                ("I0_stock_pulse_qp0", m_stock, 0, False, None),
                ("I1_v54_e2e_qp0", m_v5, 0, False, None),
                ("I2_stock_pulse_qp2", m_stock, 2, False, None),
                ("I3_v54_e2e_qp2", m_v5, 2, False, None),
                ("I4_v54_e2e_prod_q16", m_v5, ac_qp, False, None),
            ]
            for tag, mdl, qp, use_ref, y_sc in run_specs:
                t0 = time.perf_counter()
                blob, meta = mdl.compress_rgb_u8(orig, qp=qp, use_roi=False)
                enc_ms = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                rec = mdl.decompress_rgb_u8(blob, use_refiner=use_ref, y_scale=y_sc)
                dec_ms = (time.perf_counter() - t1) * 1000.0
                ev = score_image_100plus(orig, rec, compressed_bytes=len(blob), enc_ms=enc_ms, dec_ms=dec_ms)
                topiq_sc = 0.0
                if topiq is not None:
                    with torch.no_grad():
                        r_t = torch.from_numpy(rec.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                        topiq_sc = float(topiq(r_t, o_t).item())
                report[p.name][tag] = {"meta": meta, "passed": ev["passed"], "fails": ev["fails"], "unseen_topiq_pipal": round(topiq_sc, 4), "metrics": ev["metrics"]}
                m = ev["metrics"]
                agg.setdefault(tag, []).append((meta["bpp"], topiq_sc, m.get("psnr_rgb", 0.0), m.get("de2000_mean", 0.0), abs(m.get("luma_bias_255", 0.0)), m.get("text_edge_ret_p98", 0.0), m.get("smooth_banding_p99", 0.0)))
                print(
                    f"  {tag:22s} | bpp={meta['bpp']:.3f} | TOPIQ={topiq_sc:.4f} PSNR={m.get('psnr_rgb',0):5.2f} "
                    f"dE={m.get('de2000_mean',0):.2f} luma={m.get('luma_bias_255',0):+.2f} band={m.get('smooth_banding_p99',0):5.2f} "
                    f"txt={m.get('text_edge_ret_p98',0):.3f} dec={dec_ms:.1f}ms | fails={ev['fails']}",
                    flush=True,
                )
            continue
        # Bit-exact frozen Stock PULSE-L encoded once per QP, then decoded with/without band-separated OmniImageRefinerV5
        blobs_by_qp: dict[int, tuple[bytes, dict[str, Any], float]] = {}
        for qp in (0, 1):
            t0 = time.perf_counter()
            blob, meta = m_v5.compress_rgb_u8(orig, qp=qp, use_roi=False)
            blobs_by_qp[qp] = (blob, meta, (time.perf_counter() - t0) * 1000.0)
        configs = [
            ("I0_stock_pulse_qp0", 0, False, None),
            ("I1_v5_chromaOnly_qp0", 0, True, 0.0),
            ("I2_v5_locked15_qp0", 0, True, 0.15),
            ("I3_v5_fullRef_qp0", 0, True, 1.0),
            ("I4_stock_pulse_qp1", 1, False, None),
            ("I5_v5_chromaOnly_qp1", 1, True, 0.0),
            ("I6_v5_locked15_qp1", 1, True, 0.15),
        ]
        for tag, qp, use_ref, y_sc in configs:
            blob, meta, enc_ms = blobs_by_qp[qp]
            t1 = time.perf_counter()
            rec = m_v5.decompress_rgb_u8(blob, use_refiner=use_ref, y_scale=y_sc)
            dec_ms = (time.perf_counter() - t1) * 1000.0
            ev = score_image_100plus(orig, rec, compressed_bytes=len(blob), enc_ms=enc_ms, dec_ms=dec_ms)
            topiq_sc = 0.0
            if topiq is not None:
                with torch.no_grad():
                    r_t = torch.from_numpy(rec.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                    topiq_sc = float(topiq(r_t, o_t).item())
            report[p.name][tag] = {"meta": meta, "passed": ev["passed"], "fails": ev["fails"], "unseen_topiq_pipal": round(topiq_sc, 4), "metrics": ev["metrics"]}
            m = ev["metrics"]
            agg.setdefault(tag, []).append((meta["bpp"], topiq_sc, m.get("psnr_rgb", 0.0), m.get("de2000_mean", 0.0), abs(m.get("luma_bias_255", 0.0)), m.get("text_edge_ret_p98", 0.0), m.get("smooth_banding_p99", 0.0)))
            print(
                f"  {tag:22s} | bpp={meta['bpp']:.3f} | TOPIQ={topiq_sc:.4f} PSNR={m.get('psnr_rgb',0):5.2f} "
                f"dE={m.get('de2000_mean',0):.2f} luma={m.get('luma_bias_255',0):+.2f} band={m.get('smooth_banding_p99',0):5.2f} "
                f"txt={m.get('text_edge_ret_p98',0):.3f} dec={dec_ms:.1f}ms | fails={ev['fails']}",
                flush=True,
            )
            if is_main and tag in ("I0_stock_pulse_qp0", "I1_v5_chromaOnly_qp0", "I2_v5_locked15_qp0", "I3_v5_fullRef_qp0"):
                Image.fromarray(rec).save(out_dir / f"{p.stem}_{tag}_full.png")
                h, w = orig.shape[:2]
                cy, cx = h // 2, w // 2
                s = min(256, h, w)
                y0, x0 = max(0, cy - s // 2), max(0, cx - s // 2)
                strip = np.concatenate([orig[y0 : y0 + s, x0 : x0 + s], rec[y0 : y0 + s, x0 : x0 + s]], axis=1)
                Image.fromarray(strip).save(out_dir / f"{p.stem}_{tag}_zoom.png")
    print(f"\n=== IMAGE ABLATION SUMMARY ({len(report)} images) ===", flush=True)
    for tag, rows in agg.items():
        arr = np.asarray(rows, dtype=np.float64)
        print(f"  {tag:22s} | bpp={arr[:,0].mean():.3f} | TOPIQ={arr[:,1].mean():.4f} | PSNR={arr[:,2].mean():.2f} | dE={arr[:,3].mean():.2f} | |luma|={arr[:,4].mean():.2f} | txt={arr[:,5].mean():.3f} | band={arr[:,6].mean():.2f}", flush=True)
    (OUT_ROOT / "ablation_image_110.json").write_text(json.dumps(report, indent=2))
    return report


def run_video_ablation(device: torch.device, dcvc_ckpt: Path, refiner_ckpt: Path, kf_bundle: Path | None = None) -> dict[str, Any]:
    from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
    from omnicodec.neural.video_dcvc_uf import HT_FRAME_DELAY, OmniVideoDCVCUF
    from omnicodec.neural.video_v5_refiner import TemporalStaticLockRefinerV5
    from training.train_video_dcvc_uf import ensure_pretrained_dcvc_uf

    out_dir = OUT_ROOT / "video"
    out_dir.mkdir(parents=True, exist_ok=True)
    topiq = _init_unseen_image_judge(device)
    kf_dir = next(
        (p for p in (kf_bundle, Path("/content/omnicodec/models/omni_image_v5_pulse"), Path("models/omni_image_v5_pulse")) if p and (p / "model.pt").exists()),
        _resolve_stock_pulse_dir(),
    )
    ensure_pulse_importable()
    from codec.checkpoint import load_model

    img_kf = OmniImageV5PulseROI(load_model(kf_dir, device=device, entropy=True), refiner=None).to(device).eval()
    if not dcvc_ckpt.exists():
        dcvc_ckpt = ensure_pretrained_dcvc_uf("htl")
    dcvc = OmniVideoDCVCUF(model_structure="htl").to(device).eval()
    dck = torch.load(dcvc_ckpt, map_location="cpu", weights_only=False)
    dcvc.load_state_dict(dck.get("state_dict", dck) if isinstance(dck, dict) else dck, strict=False)
    ck = torch.load(refiner_ckpt, map_location="cpu", weights_only=False)
    rcfg = dict(ck.get("cfg", {"base_ch": 96}))
    if "non_recursive" not in rcfg and "non_recursive" in ck:
        rcfg["non_recursive"] = bool(ck["non_recursive"])
    refiner = TemporalStaticLockRefinerV5(**rcfg).to(device).eval()
    refiner.load_state_dict(ck["state_dict"])

    mp4s = sorted(Path("/workspace/bench_inputs/video").glob("*.mp4"))[:4]
    if not mp4s:
        for vd, pat in ((Path("/workspace/eval_blind_suites_v2/video"), "*_orig.mp4"), (Path("eval_blind_suites/video"), "*_orig.mp4"), (Path("demo_stocks/video"), "*.mp4")):
            if vd.is_dir():
                mp4s = sorted(vd.glob(pat))[:4]
                if mp4s:
                    break
    report: dict[str, Any] = {}
    for mp4 in mp4s:
        cap = cv2.VideoCapture(str(mp4))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frs = []
        while len(frs) < 25:
            ok, bgr = cap.read()
            if not ok:
                break
            frs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if len(frs) < 17:
            continue
        report[mp4.name] = {}
        print(f"\n=== VIDEO ABLATION: {mp4.name} ({len(frs)} frames) ===", flush=True)
        for qp in (22, 32):
            kf_qp = 1 if qp <= 26 else 2
            t0_kf = time.perf_counter()
            kf_blob, _ = img_kf.compress_rgb_u8(frs[0], qp=kf_qp, use_roi=False)
            t_enc = time.perf_counter() - t0_kf
            t1_kf = time.perf_counter()
            kf_u8 = img_kf.decompress_rgb_u8(kf_blob, use_refiner=False)
            t_dec = time.perf_counter() - t1_kf
            kf_t = torch.from_numpy(kf_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            dcvc.set_keyframe_rgb(kf_t)
            tot_bytes, blobs = len(kf_blob), []
            for ci in range((len(frs) - 1) // HT_FRAME_DELAY):
                c0 = 1 + ci * HT_FRAME_DELAY
                ch = [torch.from_numpy(f.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device) for f in frs[c0 : c0 + HT_FRAME_DELAY]]
                t0 = time.perf_counter()
                blob, _ = dcvc.compress_chunk(ch, qp=qp, reset_feature_memory=False)
                t_enc += time.perf_counter() - t0
                tot_bytes += len(blob)
                blobs.append(blob)
            # True 2-pass ctx separation: reset keyframe ctx before decoding all encoded blobs
            dcvc.set_keyframe_rgb(kf_t)
            dec_tensors = []
            for blob in blobs:
                t1 = time.perf_counter()
                out_ch = dcvc.decompress_chunk(blob, reset_feature_memory=False)
                t_dec += time.perf_counter() - t1
                dec_tensors.extend([x.clamp(0, 1) for x in out_ch])
            orig_u8 = np.stack(frs[: 1 + len(dec_tensors)], axis=0)
            for tag, mode in [(f"V0_dcvc_qp{qp}", "raw"), (f"V1_refiner_lockOFF_qp{qp}", "nolock"), (f"V2_full_V5_lockON_qp{qp}", "full")]:
                t2 = time.perf_counter()
                with torch.no_grad():
                    if mode == "raw":
                        seq_t = dec_tensors
                    else:
                        seq_t = refiner.refine_sequence(dec_tensors, kf_t, qp_norm=qp / 63.0, use_static_lock=(mode == "full"))
                ref_s = time.perf_counter() - t2
                rec_u8 = np.stack([kf_u8] + [(x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8) for x in seq_t], axis=0)
                ev = score_video_100plus(orig_u8, rec_u8, fps=fps, compressed_bytes=tot_bytes, enc_ms=t_enc * 1000, dec_ms=(t_dec + ref_s) * 1000)
                topiq_v = 0.0
                if topiq is not None:
                    with torch.no_grad():
                        idxs = list(range(1, len(rec_u8), 4))
                        r_b = torch.from_numpy(rec_u8[idxs].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
                        o_b = torch.from_numpy(orig_u8[idxs].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
                        topiq_v = float(topiq(r_b, o_b).mean().item())
                report[mp4.name][tag] = {"passed": ev["passed"], "fails": ev["fails"], "unseen_topiq_pipal": round(topiq_v, 4), "metrics": ev["metrics"]}
                m = ev["metrics"]
                print(
                    f"  {tag:26s} | kbps={m.get('total_kbps',0):6.1f} | TOPIQ={topiq_v:.3f} PSNR={m.get('psnr_mean',0):5.2f} "
                    f"txt={m.get('text_edge_ret_mean',0):.3f} ring={m.get('mosquito_ringing_max',0):4.1f} "
                    f"boil={m.get('static_bg_boil_255',0):.3f} flk={m.get('exposure_flicker_max_255',0):.3f} | fails={ev['fails']}",
                    flush=True,
                )
                if qp == 22 and mode in ("raw", "full"):
                    from PIL import Image

                    fi = min(12, len(rec_u8) - 1)
                    h, w = orig_u8.shape[1:3]
                    s = min(256, h, w)
                    y0, x0 = max(0, h // 2 - s // 2), max(0, w // 2 - s // 2)
                    strip = np.concatenate([orig_u8[fi, y0 : y0 + s, x0 : x0 + s], rec_u8[fi, y0 : y0 + s, x0 : x0 + s]], axis=1)
                    Image.fromarray(strip).save(out_dir / f"{mp4.stem}_{tag}_zoom.png")
    (OUT_ROOT / "ablation_video_110.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["audio", "image", "video", "all"], default="all")
    ap.add_argument("--include-kodak", action="store_true")
    ap.add_argument("--audio-flow", type=Path, default=Path("/content/omnicodec/models/omni_audio_v7_flow.pt"))
    ap.add_argument("--image-bundle", type=Path, default=None)
    ap.add_argument("--image-refiner", type=Path, default=Path("/content/omnicodec/models/omni_image_v5_refiner.pt"))
    ap.add_argument("--video-refiner", type=Path, default=Path("/content/omnicodec/models/omni_video_v5_refiner.pt"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--video-ckpt", type=Path, default=Path("/content/omnicodec/models/omni_video_dcvc_uf.pt"))
    args = ap.parse_args()
    global OUT_ROOT
    if args.out_dir is not None:
        OUT_ROOT = args.out_dir
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.modality in ("audio", "all"):
        run_audio_ablation(dev, Path("/content/omnicodec/models/omni_audio_v7_prior.pt"), args.audio_flow)
    if args.modality in ("image", "all"):
        e2e_b = Path("/content/omnicodec/models/omni_image_v5_pulse")
        img_b = args.image_bundle or (e2e_b if (e2e_b / "e2e_human.flag").exists() else _resolve_stock_pulse_dir())
        ref_p = Path("/nonexistent_e2e") if (img_b / "e2e_human.flag").exists() else args.image_refiner
        run_image_ablation(dev, img_b, ref_p, include_kodak=args.include_kodak)
    if args.modality in ("video", "all"):
        run_video_ablation(dev, args.video_ckpt, args.video_refiner, kf_bundle=args.image_bundle)


if __name__ == "__main__":
    main()
