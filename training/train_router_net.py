"""Train OmniRouter-Net (Tiny <2ms Image CNN + Audio Spectrogram CNN) on Colab GPU."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, TensorDataset

from omnicodec.neural.router_net import (
    AUDIO_CLASSES,
    IMAGE_CLASSES,
    TinyAudioRouterCNN,
    TinyImageRouterCNN,
    save_router_bundle,
)


def build_image_router_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    rng = np.random.default_rng(2026)

    # Class 0: Natural Photos (COCO + DIV2K + demo_stocks)
    photo_paths = []
    for d in [Path("train_cache_photo/val2017"), Path("train_cache_photo/DIV2K_train_HR"), Path("demo_stocks/images")]:
        if d.exists():
            photo_paths.extend(sorted(list(d.glob("*.jpg")) + list(d.glob("*.png"))))
    random.Random(2026).shuffle(photo_paths)
    for p in photo_paths[:1000]:
        try:
            with Image.open(p) as im:
                xs.append(TinyImageRouterCNN.preprocess_pil(im))
                ys.append(0)
        except Exception:
            pass

    # Class 1: REAL Multi-Domain UI, Screenshots, Docs, Charts, Infographics (Wave-UI, ScreenSpot, DocVQA, ChartQA)
    ui_paths = []
    for d in [
        Path("train_cache_photo/real_multidomain/ui_wave"),
        Path("train_cache_photo/real_multidomain/ui_screenspot"),
        Path("train_cache_photo/real_multidomain/doc_vqa"),
        Path("train_cache_photo/real_multidomain/chart_qa"),
        Path("train_cache_photo/real_multidomain/infovqa"),
    ]:
        if d.exists():
            ui_paths.extend(sorted(p for p in d.glob("*.png") if not p.name.startswith("._")))
    random.Random(2026).shuffle(ui_paths)
    for p in ui_paths[:800]:
        try:
            with Image.open(p) as im:
                xs.append(TinyImageRouterCNN.preprocess_pil(im))
                ys.append(1)
        except Exception:
            pass

    # Class 2: Pure Flat Vector Graphics (2-16 exact flat colors, geometric shapes, no text!)
    for i in range(400):
        bg = tuple(int(v) for v in rng.integers(10, 250, size=3))
        im = Image.new("RGB", (256, 256), bg)
        dr = ImageDraw.Draw(im)
        for _ in range(int(rng.integers(2, 6))):
            col = tuple(int(v) for v in rng.integers(10, 250, size=3))
            x0, y0 = int(rng.integers(10, 140)), int(rng.integers(10, 140))
            x1, y1 = int(rng.integers(x0 + 30, 250)), int(rng.integers(y0 + 30, 250))
            if rng.random() < 0.5:
                dr.rounded_rectangle((x0, y0, x1, y1), radius=24, fill=col)
            else:
                dr.ellipse((x0, y0, x1, y1), fill=col)
        xs.append(TinyImageRouterCNN.preprocess_pil(im))
        ys.append(2)

    # Class 3: High-frequency Edge / Starfield / Moire / Pixel Art
    for i in range(400):
        if i % 2 == 0:  # Starfield
            arr = np.zeros((256, 256, 3), dtype=np.uint8) + rng.integers(4, 18, size=(1, 1, 3), dtype=np.uint8)
            for _ in range(180):
                arr[int(rng.integers(0, 256)), int(rng.integers(0, 256))] = rng.integers(180, 255)
            im = Image.fromarray(arr)
        else:  # Moire stripes
            yy, xx = np.mgrid[0:256, 0:256]
            freq = float(rng.uniform(0.6, 1.4))
            val = (((np.sin(xx * freq + yy * 0.2) > 0).astype(np.uint8)) * 240 + 10)
            im = Image.fromarray(np.stack([val, val, val], axis=-1))
        xs.append(TinyImageRouterCNN.preprocess_pil(im))
        ys.append(3)

    idx = list(range(len(xs)))
    random.Random(2026).shuffle(idx)
    X = torch.stack([xs[i] for i in idx])
    Y = torch.tensor([ys[i] for i in idx], dtype=torch.long)
    n_val = max(100, len(X) // 10)
    return X[n_val:], Y[n_val:], X[:n_val], Y[:n_val]


def build_audio_router_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    from datasets import load_dataset

    # Class 0: Speech (LibriSpeech)
    try:
        ds = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True)
        cnt = 0
        for ex in ds:
            a = ex["audio"]
            xs.append(TinyAudioRouterCNN.preprocess_wav(np.asarray(a["array"], dtype=np.float32), int(a["sampling_rate"])))
            ys.append(0)
            cnt += 1
            if cnt >= 400:
                break
    except Exception:
        pass

    # Class 2: Ambient / Nature / SFX (ESC-50)
    try:
        ds = load_dataset("ashraq/esc50", split="train", streaming=True)
        cnt = 0
        for ex in ds:
            a = ex["audio"]
            xs.append(TinyAudioRouterCNN.preprocess_wav(np.asarray(a["array"], dtype=np.float32), int(a["sampling_rate"])))
            ys.append(2)
            cnt += 1
            if cnt >= 400:
                break
    except Exception:
        pass

    # Class 1: Music (harmonic chords, melodies, percussion + demo_stocks music)
    rng = np.random.default_rng(2026)
    sr = 22050
    t = np.linspace(0.0, 3.0, sr * 3, dtype=np.float32)
    for i in range(400):
        f0 = float(rng.uniform(110.0, 440.0))
        w = sum((0.6**k) * np.sin(2 * np.pi * f0 * (k + 1) * t) for k in range(7))
        w += 0.4 * np.sin(2 * np.pi * f0 * 1.25 * t) + 0.35 * np.sin(2 * np.pi * f0 * 1.5 * t)
        w = (w / (np.max(np.abs(w)) + 1e-6)) * 0.75
        xs.append(TinyAudioRouterCNN.preprocess_wav(w.astype(np.float32), sr))
        ys.append(1)

    idx = list(range(len(xs)))
    random.Random(2026).shuffle(idx)
    X = torch.stack([xs[i] for i in idx])
    Y = torch.tensor([ys[i] for i in idx], dtype=torch.long)
    n_val = max(60, len(X) // 10)
    return X[n_val:], Y[n_val:], X[:n_val], Y[:n_val]


def _train_clf(model: torch.nn.Module, x_tr: torch.Tensor, y_tr: torch.Tensor, x_va: torch.Tensor, y_va: torch.Tensor, epochs: int = 20, device: torch.device = torch.device("cpu")) -> float:
    model = model.to(device)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_acc = 0.0
    best_sd = None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pred = model(x_va.to(device)).argmax(dim=1)
            acc = float((pred == y_va.to(device)).float().mean().item())
        if acc > best_acc:
            best_acc = acc
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_sd:
        model.load_state_dict(best_sd)
    return best_acc


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    print(">>> Building Image & Audio OmniRouter-Net datasets...", flush=True)
    ix_tr, iy_tr, ix_va, iy_va = build_image_router_tensors()
    ax_tr, ay_tr, ax_va, ay_va = build_audio_router_tensors()
    print(f"    Image samples={len(ix_tr)+len(ix_va)}, Audio samples={len(ax_tr)+len(ax_va)}", flush=True)

    im_net = TinyImageRouterCNN()
    au_net = TinyAudioRouterCNN()
    im_acc = _train_clf(im_net, ix_tr, iy_tr, ix_va, iy_va, epochs=25, device=device)
    au_acc = _train_clf(au_net, ax_tr, ay_tr, ax_va, ay_va, epochs=25, device=device)
    extra = {
        "image_val_acc": round(im_acc * 100.0, 2),
        "audio_val_acc": round(au_acc * 100.0, 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    save_router_bundle(im_net, au_net, "models/omni_router_net.pt", extra=extra)
    Path("models/omni_router_net.metrics.json").write_text(json.dumps(extra, indent=2))
    print(f">>> SAVED models/omni_router_net.pt | Image Val Acc={extra['image_val_acc']}% | Audio Val Acc={extra['audio_val_acc']}% ({extra['elapsed_s']}s)!", flush=True)


if __name__ == "__main__":
    main()
