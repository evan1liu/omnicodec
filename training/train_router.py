"""Train the lightweight neural OmniRouterNet classifier for automatic image routing.

Usage:
  uv run python training/train_router.py --data-dir ./router_dataset --output models/omni_image_router.pt

Directory layout expected under --data-dir:
  router_dataset/
    vector/   (logos, icons, diagrams, flat illustrations)
    ui/       (screenshots, code editors, documents, web UIs)
    photo/    (natural photos, portraits, landscapes, street scenes)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from omnicodec.router import IMAGE_EXTS, OmniRouterNet, extract_image_features

CLASSES = ["vector", "ui", "photo"]
FEATURE_KEYS = [
    "unique_colors",
    "unique_color_ratio",
    "flat_ratio",
    "sharp_edge_ratio",
    "smooth_noise",
    "color_entropy",
    "axis_line_ratio",
    "text_like_rows",
]


def load_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    xs: list[list[float]] = []
    ys: list[int] = []
    for cls_idx, cls_name in enumerate(CLASSES):
        folder = data_dir / cls_name
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                img = Image.open(p).convert("RGB")
                feats = extract_image_features(img)
                xs.append([float(feats[k]) for k in FEATURE_KEYS])
                ys.append(cls_idx)
            except Exception as exc:
                print(f"[warn] skipping {p}: {exc}")
    if not xs:
        raise RuntimeError(f"No training images found in {data_dir}/{{vector,ui,photo}}")
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def train_router(data_dir: Path, output_path: Path, epochs: int = 120, lr: float = 3e-3) -> None:
    x_all, y_all = load_dataset(data_dir)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(x_all))
    x_all, y_all = x_all[perm], y_all[perm]

    split = max(1, int(len(x_all) * 0.85))
    x_tr, y_tr = x_all[:split], y_all[:split]
    x_va, y_va = x_all[split:], y_all[split:]

    model = OmniRouterNet(in_features=len(FEATURE_KEYS), num_classes=len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()

    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=32, shuffle=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(bx)
        if epoch % 20 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                if len(x_va) > 0:
                    preds = model(torch.from_numpy(x_va)).argmax(dim=-1).numpy()
                    acc = float(np.mean(preds == y_va))
                else:
                    acc = 1.0
            print(f"Epoch {epoch:3d}/{epochs} | train_loss={total_loss / len(x_tr):.4f} | val_acc={acc:.2%}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "feature_keys": FEATURE_KEYS,
            "classes": CLASSES,
            "state_dict": model.state_dict(),
        },
        output_path,
    )
    print(f"Saved trained OmniRouterNet ({output_path.stat().st_size / 1024:.1f} KB) -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("models/omni_image_router.pt"))
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()
    train_router(args.data_dir, args.output, epochs=args.epochs)
