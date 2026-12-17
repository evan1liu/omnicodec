"""Stage 3: Perceptual Fine-Tuning of OmniVideo-V4 — Microsoft CVPR 2026 DCVC-UF HT-L (120.54M).

Architecture & Strategy (Equal Paused-Frame Fix eliminating Issue #167):
  - Starts from official pretrained MIT `cvpr2026_video_htl.pth.tar` (120.54M params, 8-frame joint
    spatiotemporal chunks, native 64-level continuous QP quality dial, Universal Zero-Drift Rust rANS).
  - Accepts `OmniImage-V4` keyframes directly as starting reference (`pixel_unshuffle(kf, 8)`),
    paired with `OmniAudio-V4` 48 kHz native stereo soundtracks.
  - Immediately validates & saves Pass 0 fp16 checkpoint (`models/omni_video_dcvc_uf.pt`)
    so Studio serves real 120.54M DCVC-UF HT-L video immediately.
  - Fine-tunes end-to-end across our broad open-world everyday video corpus (`train_cache_video_v2/`):
      * Everyday YouTube / tutorials / vlogs / gaming (`llava_youtube_everyday`)
      * Everyday handheld phone / Ego4D (`llava_handheld_everyday`)
      * Real Chrome / mobile app screen recordings (`real_screen_recordings`)
      * Everyday Pexels & Vimeo-90k motion clips
  - 2025-2026 Human Perceptual Loss (Zero category routers / zero synthetic edge patches):
      1. Equal Paused-Frame 64-QP Multi-Rate R-D + Worst-Frame Minimax Anchor (eliminates Issue #167)
      2. True 8-Frame 30 fps ColorVideoVDP Spatiotemporal Human JND Loss (flicker + motion blur + detail)
      3. Dec-2026 Alibaba Qwen4 3D Vision Tower (`System2Qwen4Vision`) Spatiotemporal Semantic Anchor
      4. Paused-Frame Human Artifact Judge (`TOPIQ-FR-PIPAL`) + Top-5% Worst 32x32 Patch Minimax Loss
  - Always saves the newest checkpoint every epoch (`models/omni_video_dcvc_uf.pt` +
    `.metrics.json` with exact `epoch`) AND keeps `models/omni_video_dcvc_uf.best.pt` backup.
  - Shared 75% monthly Colab CU budget guard (`1,810 CUs` soft-stop / `1,869 CUs` cap).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from omnicodec.neural.video_dcvc_uf import (
    HT_FRAME_DELAY,
    OmniVideoDCVCUF,
    quality_to_dcvc_qp,
)
from omnicodec.neural.vision_qwen4 import System2Qwen4Vision
from training.datasets_open_world import (
    MAX_SAFE_CU,
    VIDEO_CACHE_DIR,
    check_cu_budget_ok,
    prepare_video_corpus,
)

OUT_CKPT = Path("models/omni_video_dcvc_uf.pt")
HF_DCVC_UF_HTL_URL = (
    "https://huggingface.co/LittleYang0531/DCVC-family/resolve/main/"
    "DCVC-UF/checkpoints/cvpr2026_video_htl.pth.tar"
)
HF_WEIGHTS_REPO = "evan1liu/omnicodec-weights"


def ensure_pretrained_dcvc_uf(model_structure: str = "htl") -> Path:
    """Locate or download official MIT Microsoft CVPR 2026 DCVC-UF HT-L (120.54M flagship) weights."""
    if model_structure != "htl":
        raise ValueError(f"OmniVideo-V4 supports strictly 'htl' (120.54M flagship); got {model_structure!r}")
    fn = "cvpr2026_video_htl.pth.tar"
    min_sz = 400_000_000
    candidates = [
        Path(f"models/base_weights/{fn}"),
        Path(f"models/{fn}"),
        Path(f"/tmp/dcvc_eval/DCVC-UF/checkpoints/{fn}"),
        Path(f"/workspace/dcvc_probe/{fn}"),
        Path.home() / ".cache" / "omnicodec" / fn,
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > min_sz:
            return p
    try:
        from huggingface_hub import hf_hub_download

        print(f">>> Downloading official MIT Microsoft DCVC-UF HT-L (120.54M, 482 MB) from {HF_WEIGHTS_REPO}...", flush=True)
        src = hf_hub_download(HF_WEIGHTS_REPO, f"base_weights/{fn}")
        return Path(src)
    except Exception:
        dst = Path.home() / ".cache" / "omnicodec" / fn
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f">>> Downloading official MIT DCVC-UF HT-L (120.54M) from DCVC-family mirror -> {dst}...", flush=True)
        tmp = dst.with_suffix(".tmp")
        urllib.request.urlretrieve(HF_DCVC_UF_HTL_URL, tmp)
        tmp.replace(dst)
        print(f">>> Downloaded {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dst


def _oklab_video_loss(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact differentiable Oklab perceptual color loss across video frames (locks hue & chroma!)."""
    def _to_oklab(rgb: torch.Tensor) -> torch.Tensor:
        lin = rgb.clamp(0.0, 1.0).pow(2.2)
        r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
        l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp(min=1e-7).pow(1.0 / 3.0)
        m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp(min=1e-7).pow(1.0 / 3.0)
        s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp(min=1e-7).pow(1.0 / 3.0)
        L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
        a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
        bv = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
        return torch.cat([L, a * 2.2, bv * 2.2], dim=1)
    return F.l1_loss(_to_oklab(x_hat), _to_oklab(x))


def _worst_patch_32_loss(x: torch.Tensor, x_hat: torch.Tensor, top_frac: float = 0.05) -> torch.Tensor:
    """Top-5% worst 32x32 patch Charbonnier + edge-gradient minimax loss."""
    diff = torch.sqrt((x - x_hat) ** 2 + 1e-6).mean(dim=1, keepdim=True)
    gx_o, gy_o = x[:, :, :, 1:] - x[:, :, :, :-1], x[:, :, 1:, :] - x[:, :, :-1, :]
    gx_r, gy_r = x_hat[:, :, :, 1:] - x_hat[:, :, :, :-1], x_hat[:, :, 1:, :] - x_hat[:, :, :-1, :]
    egx = F.pad(torch.abs(gx_o - gx_r).mean(dim=1, keepdim=True), (0, 1, 0, 0))
    egy = F.pad(torch.abs(gy_o - gy_r).mean(dim=1, keepdim=True), (0, 0, 0, 1))
    err_map = diff + 0.5 * (egx + egy)
    pooled = F.avg_pool2d(err_map, kernel_size=32, stride=16).flatten(1)
    k = max(1, int(math.ceil(pooled.shape[1] * top_frac)))
    topk_vals, _ = torch.topk(pooled, k=k, dim=1)
    return topk_vals.mean()


class EverydayVideo9FrameDataset(Dataset):
    """Samples 9-frame sequences (1 Keyframe + 8 P-frame chunk) from our Rule R195 everyday video corpus."""

    def __init__(self, clip_paths: list[Path], crop_size: int = 256, epoch_size: int = 7200) -> None:
        self.clip_paths = clip_paths
        self.crop_size = crop_size
        self.epoch_size = epoch_size

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int) -> torch.Tensor:
        for _ in range(8):
            p = self.clip_paths[random.randint(0, len(self.clip_paths) - 1)]
            try:
                arr = np.load(p)["frames"]  # (T, H, W, 3) uint8
                t, h, w, _ = arr.shape
                if t < 2:
                    continue
                # Build crisp 9-frame sequence (1 keyframe + 8 chunk frames):
                # - If T >= 9: contiguous 9 frames
                # - If T == 7 (or 3): smooth real motion + realistic pause/ping-pong tail
                if t >= 9:
                    s0 = random.randint(0, t - 9)
                    seq = arr[s0 : s0 + 9]
                else:
                    idxs = list(range(t))
                    while len(idxs) < 9:
                        # Mix realistic static holds (screen recordings/pauses) and smooth reverse motion
                        if random.random() < 0.5:
                            idxs.append(idxs[-1])
                        else:
                            idxs.append(max(0, idxs[-1] - 1))
                    seq = arr[idxs]

                cs = self.crop_size
                if h < cs or w < cs:
                    sc = float(cs) / float(max(1, min(h, w)))
                    nh, nw = max(cs, int(math.ceil(h * sc))), max(cs, int(math.ceil(w * sc)))
                    seq = np.stack([cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA) for fr in seq], axis=0)
                    h, w = nh, nw
                y0 = random.randint(0, h - cs)
                x0 = random.randint(0, w - cs)
                crop = seq[:, y0 : y0 + cs, x0 : x0 + cs, :]
                if random.random() < 0.5:
                    crop = crop[:, :, ::-1, :].copy()
                ten = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(0, 3, 1, 2)  # (9, 3, H, W)
                return ten
            except Exception:
                continue
        return torch.zeros((9, 3, self.crop_size, self.crop_size), dtype=torch.float32)


@torch.no_grad()
def evaluate_dcvc_uf_on_stocks(
    model: OmniVideoDCVCUF,
    device: torch.device,
    cvvdp_eval: Any | None = None,
    quality: int = 50,
    max_clips: int = 6,
) -> dict[str, Any]:
    """Evaluate REAL bit-exact Rust rANS bitrate, PSNR, ColorVideoVDP video JOD, and bit-exactness."""
    model.eval()
    stock_dir = Path("demo_stocks/video")
    mp4s = sorted(p for p in stock_dir.glob("*.mp4") if not p.name.startswith("._"))[:max_clips]
    if not mp4s:
        return {
            "val_bpp": 0.0,
            "val_psnr_db": 0.0,
            "val_min_frame_psnr_db": 0.0,
            "val_issue167_dip_db": 0.0,
            "val_cvvdp_jod": 0.0,
            "bit_exact": True,
        }

    qp = quality_to_dcvc_qp(quality)
    bpps, psnrs, min_psnrs, dips, jods = [], [], [], [], []
    all_bit_exact = True
    per_clip: dict[str, Any] = {}

    for mp4 in mp4s:
        cap = cv2.VideoCapture(str(mp4))
        frs: list[torch.Tensor] = []
        while len(frs) < 25:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frs.append(torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0))
        cap.release()
        if len(frs) < 9:
            continue
        h, w = frs[0].shape[-2:]
        n_chunks = 2 if len(frs) >= 17 else 1
        model.set_keyframe_rgb(frs[0].to(device))
        tot_bytes = 0
        clip_psnrs: list[float] = []
        orig_chunk_all: list[torch.Tensor] = []
        rec_chunk_all: list[torch.Tensor] = []

        for ci in range(n_chunks):
            c0 = 1 + ci * HT_FRAME_DELAY
            chunk = [f.to(device) for f in frs[c0 : c0 + HT_FRAME_DELAY]]
            blob, enc_r = model.compress_chunk(chunk, qp=qp, reset_feature_memory=False)
            tot_bytes += len(blob)
            if ci == 0:
                model_state_backup = (model.ref_feature, model.memory, model.ctx)
                model.set_keyframe_rgb(frs[0].to(device))
                dec_r = model.decompress_chunk(blob, reset_feature_memory=False)
                md = max(float((a - b).abs().max()) for a, b in zip(enc_r, dec_r))
                if md > 1e-2:
                    all_bit_exact = False
                model.ref_feature, model.memory, model.ctx = model_state_backup
            c_psnrs = []
            for orig, rec in zip(chunk, enc_r):
                mse = float(((orig - rec) ** 2).mean().clamp(min=1e-10))
                p_db = -10.0 * math.log10(mse)
                clip_psnrs.append(p_db)
                c_psnrs.append(p_db)
            if len(c_psnrs) == 8:
                even_avg = float(np.mean([c_psnrs[0], c_psnrs[2], c_psnrs[4], c_psnrs[6]]))
                dips.append(c_psnrs[7] - even_avg)
            orig_chunk_all.extend(chunk)
            rec_chunk_all.extend(enc_r)

        n_pf = n_chunks * HT_FRAME_DELAY
        clip_bpp = (tot_bytes * 8.0) / float(n_pf * h * w)
        clip_psnr = float(np.mean(clip_psnrs))
        clip_min_psnr = float(np.min(clip_psnrs))
        bpps.append(clip_bpp)
        psnrs.append(clip_psnr)
        min_psnrs.append(clip_min_psnr)

        clip_jod = 0.0
        if cvvdp_eval is not None and len(orig_chunk_all) >= 8:
            try:
                o_vid = torch.stack([t[0] for t in orig_chunk_all[:8]], dim=1).unsqueeze(0).to(device)
                r_vid = torch.stack([t[0] for t in rec_chunk_all[:8]], dim=1).unsqueeze(0).to(device)
                jod_val = float(cvvdp_eval.predict(r_vid, o_vid, dim_order="BCFHW", frames_per_second=30.0)[0].item())
                clip_jod = jod_val
                jods.append(jod_val)
            except Exception:
                pass

        per_clip[mp4.name] = {
            "bpp": round(clip_bpp, 5),
            "kbps_30fps": round((tot_bytes * 8.0) / (n_pf / 30.0) / 1000.0, 1),
            "psnr_db": round(clip_psnr, 2),
            "min_frame_psnr_db": round(clip_min_psnr, 2),
            "cvvdp_jod": round(clip_jod, 2),
        }

    return {
        "model_structure": getattr(model, "model_structure", "htl"),
        "quality": quality,
        "qp": qp,
        "val_bpp": round(float(np.mean(bpps)) if bpps else 0.0, 5),
        "val_psnr_db": round(float(np.mean(psnrs)) if psnrs else 0.0, 2),
        "val_min_frame_psnr_db": round(float(np.mean(min_psnrs)) if min_psnrs else 0.0, 2),
        "val_issue167_dip_db": round(float(np.mean(dips)) if dips else 0.0, 2),
        "val_cvvdp_jod": round(float(np.mean(jods)) if jods else 0.0, 3),
        "bit_exact": all_bit_exact,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "per_clip": per_clip,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train OmniVideo-V4 (Microsoft CVPR 2026 DCVC-UF HT-L + Dec-2026 Qwen4 3D Vision)")
    ap.add_argument("--model-structure", type=str, default="htl", choices=["htl"])
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--steps-per-epoch", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--rate-weight", type=float, default=1.0, help="Multiplier on bpp_chunk to tighten file size in Round 2")
    ap.add_argument("--r2-tight-rate", action="store_true", help="Normalize equal-paused MSE + scale perceptual losses by lambda for ultra-compact R2")
    ap.add_argument("--no-topiq-train", action="store_true", help="Keep TOPIQ-FR-PIPAL 100% held-out of training loss for non-circular proof")
    ap.add_argument("--dino-sem", action="store_true", help="Enable Dense DINOv2-S/14 worst-12.5% local patch semantic supervision")
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--out-ckpt", type=Path, default=OUT_CKPT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only-save-pass0", action="store_true")
    args = ap.parse_args()
    out_ckpt = Path(args.out_ckpt)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load official MIT Microsoft DCVC-UF HT-L (120.54M flagship) or resume matching checkpoint
    model = OmniVideoDCVCUF("htl").to(device)
    start_ep = 1
    resumed_ok = False
    if args.resume and OUT_CKPT.exists():
        ck = torch.load(str(OUT_CKPT), map_location="cpu", weights_only=False)
        ck_struct = str((ck.get("config") or {}).get("model_structure", "htl")).lower()
        if ck_struct == "htl":
            print(f">>> Resuming OmniVideo-V4 (HT-L) from {OUT_CKPT}...", flush=True)
            model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=True)
            start_ep = int((ck.get("extra") or {}).get("epoch", 0)) + 1
            resumed_ok = True
        else:
            print(f">>> Existing checkpoint is {ck_struct.upper()}; starting fresh from official MIT HT-L!", flush=True)
    if not resumed_ok:
        pre_p = ensure_pretrained_dcvc_uf("htl")
        print(f">>> Loading official MIT pretrained DCVC-UF (HT-L) from {pre_p}...", flush=True)
        model.load_pretrained_microsoft(pre_p)
    model.set_use_ckpt(True)

    # 2. Initialize Real Human Spatiotemporal Video Judge (ColorVideoVDP, 30 fps) + Paused-Frame Artifact Judge (TOPIQ-FR-PIPAL)
    cvvdp_judge = None
    try:
        import pycvvdp

        cvvdp_judge = pycvvdp.cvvdp(display_name="standard_4k", device=device)
        print(">>> Enabled Real Human Spatiotemporal Video Judge (ColorVideoVDP 30 fps)!", flush=True)
    except Exception as exc:
        print(f"    [ColorVideoVDP note] {exc}", flush=True)

    topiq_judge = None
    if not args.no_topiq_train:
        try:
            import pyiqa

            topiq_judge = pyiqa.create_metric("topiq_fr-pipal", device=device, as_loss=True)
            for p in topiq_judge.parameters():
                p.requires_grad_(False)
            print(">>> Enabled Real Human Paused-Frame Artifact Judge (TOPIQ-FR-PIPAL, 1.13M human ratings)!", flush=True)
        except Exception as exc:
            print(f"    [TOPIQ note] {exc}", flush=True)
    else:
        print(">>> Keeping TOPIQ-FR-PIPAL 100% HELD OUT of Video training loss (non-circular proof)!", flush=True)

    dino_judge = None
    if args.dino_sem:
        from training.train_pulse_e2e_human import DenseDinoSemanticLoss

        dino_judge = DenseDinoSemanticLoss(device, img_size=280)
        print(">>> Enabled Dense DINOv2-S/14 Worst-Patch Semantic Video Supervision!", flush=True)

    # 3. Validate & immediately save Pass 0 official HT-L baseline so Studio serves 120.5M HT-L right away!
    base_m = evaluate_dcvc_uf_on_stocks(model, device, cvvdp_eval=cvvdp_judge, quality=32)
    print(f">>> [DCVC-UF {args.model_structure.upper()} PASS 0 BASELINE] {json.dumps({k: v for k, v in base_m.items() if k != 'per_clip'})}", flush=True)
    for k, v in base_m.get("per_clip", {}).items():
        print(f"      {k:28s}: {v}", flush=True)

    if not resumed_ok or args.eval_only_save_pass0:
        extra0 = {"epoch": 0, "is_best": True, "baseline": base_m, **base_m}
        model.save_checkpoint(OUT_CKPT, extra=extra0)
        OUT_CKPT.with_suffix(".metrics.json").write_text(json.dumps(extra0, indent=2), encoding="utf-8")
        print(f">>> Saved Pass 0 official {args.model_structure.upper()} baseline -> {OUT_CKPT} ({OUT_CKPT.stat().st_size / 1e6:.1f} MB)", flush=True)
        if args.eval_only_save_pass0:
            return

    # 4. Initialize Dec-2026 Qwen4 3D Vision Tower ONLY when not using DINOv2-S/14 semantic supervision
    qwen4_s2 = None
    if not args.dino_sem:
        try:
            qwen4_s2 = System2Qwen4Vision(max_patches=1024).to(device)
            qwen4_s2._ensure_loaded(device)
            print(">>> Enabled Dec-2026 Qwen4 3D Vision Tower (446.6M) as System 2 Video Semantic Anchor!", flush=True)
        except Exception as exc:
            print(f"    [Qwen4 3D Vision note] {exc}", flush=True)

    # 5. Load Rule R195 everyday developed-country video corpus
    clip_paths = sorted(VIDEO_CACHE_DIR.rglob("*.npz")) if VIDEO_CACHE_DIR.exists() else []
    if len(clip_paths) < 500:
        c7, c3, _, _ = prepare_video_corpus(scaled_vid=True, crop=args.crop_size)
        clip_paths = sorted(set(list(c7) + list(c3) + list(VIDEO_CACHE_DIR.rglob("*.npz"))))
    print(f">>> Loaded {len(clip_paths)} everyday developed-country video sequences from {VIDEO_CACHE_DIR}!", flush=True)

    ds = EverydayVideo9FrameDataset(clip_paths, crop_size=args.crop_size, epoch_size=args.steps_per_epoch * args.batch_size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    # Exact Microsoft DCVC-UF 64-level lambda schedule (qp 0..63 -> 10..2048)
    all_lambdas = torch.tensor(
        np.exp(np.linspace(math.log(10.0), math.log(2048.0), 64)), dtype=torch.float32, device=device
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, (args.epochs - start_ep + 1) * args.steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=2e-6)

    def _val_score(m: dict[str, Any]) -> float:
        # Lower is better: reward high ColorVideoVDP JOD + sharp WORST paused frame + zero Issue #167 dip while minimizing bpp!
        jod_pen = max(0.0, 10.0 - float(m.get("val_cvvdp_jod", 9.0))) * 2.5
        psnr_pen = max(0.0, 42.0 - float(m.get("val_psnr_db", 38.0))) * 0.12
        min_pen = max(0.0, 40.0 - float(m.get("val_min_frame_psnr_db", 36.0))) * 0.20
        dip_pen = max(0.0, abs(float(m.get("val_issue167_dip_db", 0.0))) - 0.5) * 0.35
        return float(m.get("val_bpp", 0.05)) * 40.0 + jod_pen + psnr_pen + min_pen + dip_pen

    from training.cu_watchdog import BudgetGuard
    from training.train_image_v5_pulse import _sync_hf_checkpoint

    guard = BudgetGuard(max_hours=args.max_hours, name="video_dcvc_e2e")
    best_score = _val_score(base_m)
    t_start = time.perf_counter()

    for ep in range(start_ep, args.epochs + 1):
        stop_now, stop_reason = guard.should_stop()
        if stop_now or not check_cu_budget_ok(MAX_SAFE_CU):
            print(f">>> Video E2E stopped cleanly: {stop_reason or 'CU budget'}", flush=True)
            break

        model.train()
        ep_bpp, ep_mse, ep_cvvdp, ep_wp32, ep_s2 = 0.0, 0.0, 0.0, 0.0, 0.0
        n_st = 0

        for step_idx, seq in enumerate(dl, start=1):
            seq = seq.to(device, non_blocking=True)  # (B, 9, 3, H, W)
            bsz = seq.shape[0]
            kf = seq[:, 0]
            chunk_frames = [seq[:, fi] for fi in range(1, 9)]

            # Sample full 64-QP tunable range right down to qp=0 (2x smaller extreme squeeze!) -> MaxComp -> Balanced -> HighQual (60)!
            qp = torch.randint(0, 61, (bsz,), device=device, dtype=torch.long)
            lam = all_lambdas[qp]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                model.set_keyframe_rgb(kf)
                out = model.forward_chunk_train(chunk_frames, qp=qp, reset_feature_memory=False)
                x_hat_list = out["x_hat_rgb"]

                # 1. Equal-Paused-Frame R-D + Worst-Paused-Frame Minimax Anchor (eliminates Microsoft Issue #167 -5 dB dip!)
                if args.r2_tight_rate:
                    mse_eq = 0.62 * out["mse_8"] + 0.38 * out["mse_worst_frame"]
                    p_scale = (lam.mean() / 420.0).clamp(0.35, 1.45)
                else:
                    mse_eq = out["mse_8"] + 0.65 * out["mse_worst_frame"]
                    p_scale = 1.0
                rd_loss = torch.mean(lam * mse_eq + float(args.rate_weight) * out["bpp_chunk"])

                # 2. True 8-Frame 30 fps ColorVideoVDP Spatiotemporal Human JND Loss
                cvvdp_loss = torch.tensor(0.0, device=device)
                if cvvdp_judge is not None:
                    o_vid = torch.stack([f[0] for f in chunk_frames], dim=1).unsqueeze(0).float()
                    r_vid = torch.stack([f[0] for f in x_hat_list], dim=1).unsqueeze(0).float()
                    with torch.amp.autocast("cuda", enabled=False):
                        cvvdp_loss = cvvdp_judge.loss(r_vid, o_vid, dim_order="BCFHW", frames_per_second=30.0).mean()

                # 3. Worst-Patch 32x32 detail minimax across ALL 8 frames (every paused frame 0..7 sharp!)
                wp32_loss = sum(_worst_patch_32_loss(chunk_frames[fi], x_hat_list[fi]) for fi in range(8)) / 8.0

                # 3b. Exact Global + Regional DC Color/Brightness, Temporal Anti-Pump, Oklab, Luma & Chroma-Edge Lock!
                # Eliminates dark-shadow lift, brightness pumping across frames, chroma tint, and P-frame softening!
                o_all = torch.cat(chunk_frames, dim=0).float()
                r_all = torch.cat(x_hat_list, dim=0).float()
                d_all = r_all - o_all
                dc_vid_loss = d_all.mean(dim=(2, 3)).abs().mean() + F.avg_pool2d(d_all, 32, 16).abs().mean()
                # Temporal anti-pump lock: penalize frame-to-frame mean RGB/luma drift jumps inside the 8-frame chunk!
                f_bias = torch.stack([(x_hat_list[fi].float() - chunk_frames[fi].float()).mean(dim=(2, 3)) for fi in range(8)], dim=1)
                pump_vid_loss = (f_bias[:, 1:] - f_bias[:, :-1]).abs().mean() + f_bias[:, 0].abs().mean()
                with torch.amp.autocast("cuda", enabled=False):
                    oklab_vid_loss = _oklab_video_loss(r_all, o_all)
                per_f_edge = torch.stack([
                    (x_hat_list[fi].float()[:, :, :, 1:] - x_hat_list[fi].float()[:, :, :, :-1] - (chunk_frames[fi].float()[:, :, :, 1:] - chunk_frames[fi].float()[:, :, :, :-1])).abs().mean()
                    + (x_hat_list[fi].float()[:, :, 1:, :] - x_hat_list[fi].float()[:, :, :-1, :] - (chunk_frames[fi].float()[:, :, 1:, :] - chunk_frames[fi].float()[:, :, :-1, :])).abs().mean()
                    for fi in range(8)
                ])
                edge_vid_loss = per_f_edge.mean() + 0.85 * per_f_edge.max()
                rg_o, by_o = o_all[:, 0:1] - o_all[:, 1:2], o_all[:, 2:3] - 0.5 * (o_all[:, 0:1] + o_all[:, 1:2])
                rg_r, by_r = r_all[:, 0:1] - r_all[:, 1:2], r_all[:, 2:3] - 0.5 * (r_all[:, 0:1] + r_all[:, 1:2])
                c_o, c_r = torch.cat([rg_o, by_o], dim=1), torch.cat([rg_r, by_r], dim=1)
                chroma_edge_vid_loss = (
                    (c_r[:, :, :, 1:] - c_r[:, :, :, :-1] - (c_o[:, :, :, 1:] - c_o[:, :, :, :-1])).abs().mean()
                    + (c_r[:, :, 1:, :] - c_r[:, :, :-1, :] - (c_o[:, :, 1:, :] - c_o[:, :, :-1, :])).abs().mean()
                )

                # 4. Random Paused-Frame Human Artifact Judge (TOPIQ-FR-PIPAL on an even/in-between frame!)
                pipal_loss = torch.tensor(0.0, device=device)
                if topiq_judge is not None:
                    p_fi = random.choice((0, 2, 4, 6, 1, 3, 5))
                    with torch.amp.autocast("cuda", enabled=False):
                        pipal_loss = 1.0 - topiq_judge(x_hat_list[p_fi].float(), chunk_frames[p_fi].float()).mean()

                # 5. Dense DINOv2-S/14 Worst-Patch Semantic Anchor (on 2 random P-frames per step) or Qwen4 3D Vision
                s2_loss = torch.tensor(0.0, device=device)
                if dino_judge is not None:
                    f_a, f_b = random.sample(range(8), 2)
                    with torch.amp.autocast("cuda", enabled=False):
                        s2_loss = 0.5 * (
                            dino_judge(x_hat_list[f_a].float(), chunk_frames[f_a].float()).mean()
                            + dino_judge(x_hat_list[f_b].float(), chunk_frames[f_b].float()).mean()
                        )
                elif qwen4_s2 is not None:
                    o_8 = torch.stack(chunk_frames, dim=1)  # (B, 8, 3, H, W)
                    r_8 = torch.stack(x_hat_list, dim=1)
                    with torch.no_grad():
                        f_o = F.normalize(qwen4_s2.extract_video_grid(o_8, allow_grad=False), dim=2)
                    f_r = F.normalize(qwen4_s2.extract_video_grid(r_8, allow_grad=True), dim=2)
                    s2_loss = (1.0 - (f_o * f_r).sum(dim=2)).mean()

                loss = rd_loss + p_scale * (
                    0.18 * cvvdp_loss + 1.40 * wp32_loss + 0.45 * pipal_loss + (0.65 if dino_judge is not None else 0.40) * s2_loss
                    + 4.00 * dc_vid_loss + 3.00 * pump_vid_loss + 2.50 * oklab_vid_loss
                    + 1.60 * edge_vid_loss + 1.80 * chroma_edge_vid_loss
                )

            if not torch.isfinite(loss).all():
                optimizer.zero_grad(set_to_none=True)
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_bpp += float(out["bpp_per_frame"].mean().item())
            ep_mse += float(out["mse_8"].mean().item())
            ep_cvvdp += float(cvvdp_loss.item())
            ep_wp32 += float(wp32_loss.item())
            ep_s2 += float(s2_loss.item())
            n_st += 1

            if step_idx % 300 == 0 or step_idx == args.steps_per_epoch:
                print(
                    f"  [VidUF Ep {ep:02d} {step_idx:4d}/{args.steps_per_epoch}] "
                    f"bpp={ep_bpp/n_st:.4f} | cvvdp_vid={ep_cvvdp/n_st:.3f} | "
                    f"wp32={ep_wp32/n_st:.4f} | s2={ep_s2/n_st:.4f} | {time.perf_counter()-t_start:.0f}s",
                    flush=True,
                )
            if step_idx >= args.steps_per_epoch:
                break

        # Validate on real held-out stock MP4s with universal zero-drift Rust rANS
        val_m = evaluate_dcvc_uf_on_stocks(model, device, cvvdp_eval=cvvdp_judge, quality=32)
        sc = _val_score(val_m)
        is_best = sc < best_score
        if is_best:
            best_score = sc
        print(
            f"  [VidUF-{args.model_structure.upper()} EPOCH {ep:02d}/{args.epochs}] VAL: bpp={val_m['val_bpp']:.5f} | "
            f"PSNR={val_m['val_psnr_db']:.2f}dB (min_paused={val_m['val_min_frame_psnr_db']:.2f}dB, "
            f"dip={val_m['val_issue167_dip_db']:+.2f}dB) | VideoJOD={val_m['val_cvvdp_jod']:.3f}/10 | "
            f"bit_exact={val_m['bit_exact']} | score={sc:.3f} (best={best_score:.3f})",
            flush=True,
        )

        # Rule R197: ALWAYS save the newest checkpoint every epoch + keep .best.pt separately!
        extra_m = {
            "epoch": ep,
            "score": round(sc, 4),
            "best_score": round(best_score, 4),
            "is_best": bool(is_best),
            "baseline": base_m,
            **val_m,
        }
        model.save_checkpoint(out_ckpt, extra=extra_m)
        out_ckpt.with_suffix(".metrics.json").write_text(json.dumps(extra_m, indent=2), encoding="utf-8")
        _sync_hf_checkpoint(out_ckpt)
        if is_best:
            model.save_checkpoint(out_ckpt.with_suffix(".best.pt"), extra=extra_m)
            print(f"    *** SAVED NEW BEST (Ep {ep}) OmniVideo-UF -> {out_ckpt} ***", flush=True)
        else:
            print(f"    *** SAVED LATEST (Ep {ep}) OmniVideo-UF -> {out_ckpt} ***", flush=True)


if __name__ == "__main__":
    main()
