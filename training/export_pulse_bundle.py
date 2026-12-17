"""Export a trained unfrozen PULSE-L checkpoint into a full bit-exact MetaPrior + y_cdf bundle."""

from __future__ import annotations

import argparse, json, shutil, subprocess, sys
from copy import deepcopy
from pathlib import Path
import torch

from omnicodec.neural.image_v5_pulse_roi import ensure_pulse_importable
from training.datasets_open_world import ensure_open_world_datasets
from training.train_pulse_e2e_human import (
    BASE_BUNDLE,
    REPORT_JSON,
    _bd_rate,
    _clear_entropy_caches,
    _load_pulse,
    evaluate_pulse_rd,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/content/omnicodec/models/omni_image_v5_pulse"))
    ap.add_argument("--num-images", type=int, default=1000)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--eval-kodak", action="store_true", help="Evaluate post-MetaPrior bundle vs Stock MIT MetaPrior on Kodak24")
    args = ap.parse_args()

    ensure_pulse_importable()
    from codec.checkpoint import load_model, save_model

    raw_dir = Path("/tmp/pulse_e2e_raw_export")
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(args.device)
    model = load_model(BASE_BUNDLE, device=dev, entropy=False)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    sd = {k: v for k, v in sd.items() if not k.startswith("entropy_model.scale_dec.")}
    model.load_state_dict(sd, strict=False)
    _clear_entropy_caches(model)
    cfg = deepcopy(model.release_config)
    cfg["meta_prior_fitted"] = False
    cfg["model_id"] = "omni-image-v5-3-human"
    save_model(model, cfg, raw_dir)

    hr_list = Path("/workspace/hr_native_768_list.txt")
    if hr_list.exists():
        full_train = [Path(l) for l in hr_list.read_text().splitlines() if l.strip()]
        kodak_val = sorted(Path("/content/omnicodec/train_cache_photo/kodak24").glob("kodim*.png"))
    else:
        full_train, kodak_val, _, _ = ensure_open_world_datasets()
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
    print(f">>> Exported full validated OmniImage-V5.3 bundle -> {args.out_dir}", flush=True)

    if args.eval_kodak:
        import pycvvdp, pyiqa
        topiq_fn = pyiqa.create_metric("topiq_fr-pipal", device=dev)
        cv_std = pycvvdp.cvvdp(display_name="standard_4k", device=dev, quiet=True)
        exported_m = load_model(args.out_dir, device=dev, entropy=True)
        c_post = evaluate_pulse_rd(exported_m, kodak_val, topiq_fn, cv_std, dev, tag="exported_post_mp", fresh_cdfs=False)
        if REPORT_JSON.exists():
            rep = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
            c_stock_mp = rep.get("curve_stock_mp", [])
            if c_stock_mp:
                bdr_post = {
                    "PostMP_vs_StockMP_UNSEEN_TOPIQ": round(_bd_rate([x["bpp"] for x in c_stock_mp], [x["topiq_unseen"] for x in c_stock_mp], [x["bpp"] for x in c_post], [x["topiq_unseen"] for x in c_post]) or 0.0, 2),
                    "PostMP_vs_StockMP_JOD": round(_bd_rate([x["bpp"] for x in c_stock_mp], [x["cvvdp_jod"] for x in c_stock_mp], [x["bpp"] for x in c_post], [x["cvvdp_jod"] for x in c_post]) or 0.0, 2),
                    "PostMP_vs_StockMP_LPIPS": round(_bd_rate([x["bpp"] for x in c_stock_mp], [-x["lpips"] for x in c_stock_mp], [x["bpp"] for x in c_post], [-x["lpips"] for x in c_post]) or 0.0, 2),
                    "PostMP_vs_StockMP_PSNR": round(_bd_rate([x["bpp"] for x in c_stock_mp], [x["psnr_db"] for x in c_stock_mp], [x["bpp"] for x in c_post], [x["psnr_db"] for x in c_post]) or 0.0, 2),
                }
                rep["curve_exported_post_mp"] = c_post
                rep["bd_rate_exported_post_mp_pct"] = bdr_post
                REPORT_JSON.write_text(json.dumps(rep, indent=2), encoding="utf-8")
                print("\n=== POST-METAPRIOR PRODUCTION BD-RATE vs STOCK MIT METAPRIOR (%) ===\n" + json.dumps(bdr_post, indent=2), flush=True)


if __name__ == "__main__":
    main()
