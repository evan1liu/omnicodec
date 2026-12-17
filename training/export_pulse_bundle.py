"""Export a trained unfrozen PULSE-L checkpoint into a full bit-exact MetaPrior + y_cdf bundle."""

from __future__ import annotations

import argparse, json, shutil, subprocess, sys
from copy import deepcopy
from pathlib import Path
import torch

from omnicodec.neural.image_v5_pulse_roi import ensure_pulse_importable
from training.datasets_open_world import ensure_open_world_datasets
from training.train_pulse_e2e_human import BASE_BUNDLE, _clear_entropy_caches, _load_pulse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/content/omnicodec/models/omni_image_v5_pulse"))
    ap.add_argument("--num-images", type=int, default=1000)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    ensure_pulse_importable()
    from codec.checkpoint import save_model

    raw_dir = Path("/tmp/pulse_e2e_raw_export")
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(args.device)
    model = _load_pulse(dev, ckpt=args.ckpt)
    _clear_entropy_caches(model)
    cfg = deepcopy(model.release_config)
    cfg["meta_prior_fitted"] = False
    cfg["model_id"] = "omni-image-v5-2-human"
    save_model(model, cfg, raw_dir)

    full_train, _, _, _ = ensure_open_world_datasets()
    calib_txt = Path("/tmp/pulse_calib_train_list.txt")
    calib_txt.write_text("\n".join(str(p) for p in full_train[: max(args.num_images, 2500)]) + "\n", encoding="utf-8")

    staged = args.out_dir.with_name(args.out_dir.name + "_new")
    if staged.exists():
        shutil.rmtree(staged)
    cmd = [
        sys.executable, "/workspace/GenCodec/PULSE/postprocess.py",
        "--model", str(raw_dir), "--data", str(calib_txt), "--output", str(staged),
        "--num-images", str(args.num_images), "--crop", "512", "--device", args.device,
    ]
    print(">>> Running PULSE postprocess (64-bank MetaPrior + Int8 CDF + part_specific y_cdf):", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    (staged / "e2e_human.flag").write_text(json.dumps({"ckpt": str(args.ckpt), "e2e_unfrozen": True}), encoding="utf-8")
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    staged.rename(args.out_dir)
    print(f">>> Exported full validated OmniImage-V5.2 bundle -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
