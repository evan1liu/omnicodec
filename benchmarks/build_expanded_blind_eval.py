"""CLI builder for expanded unseen public-stock HD blind eval suites (/eval)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from benchmarks.blind_eval_media import build_audio_suites, build_image_suites
from benchmarks.blind_eval_video import build_video_suites


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/eval_blind_suites_v2"))
    ap.add_argument("--only", choices=("all", "audio", "image", "video"), default="all")
    args = ap.parse_args()
    t0 = time.perf_counter()
    dev = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = args.out_dir / "manifest.json"
    existing: dict[str, dict] = {}
    if args.only != "all" and manifest_p.exists():
        try:
            for s in json.loads(manifest_p.read_text()).get("suites", []):
                existing[s["id"]] = s
        except Exception:
            pass
    suites = []
    if args.only in ("all", "audio"):
        print("=== BUILDING EXPANDED PUBLIC-STOCK AUDIO SUITES (180 unique tracks) ===", flush=True)
        suites.extend(build_audio_suites(dev, args.out_dir))
    else:
        for sid in ("audio_abx", "audio_pref"):
            if sid in existing:
                suites.append(existing[sid])
    if args.only in ("all", "image"):
        print("\n=== BUILDING EXPANDED PUBLIC-STOCK IMAGE SUITES (250 unseen photos) ===", flush=True)
        suites.extend(build_image_suites(dev, args.out_dir))
    else:
        for sid in ("image_v5_abx", "image_v4_abx", "image_pref"):
            if sid in existing:
                suites.append(existing[sid])
    if args.only in ("all", "video"):
        print("\n=== BUILDING EXPANDED PUBLIC-STOCK HD VIDEO+AUDIO SUITES (60 clips w/ OmniAudio-V7) ===", flush=True)
        suites.extend(build_video_suites(dev, args.out_dir))
    else:
        for sid in ("video_abx", "video_pref"):
            if sid in existing:
                suites.append(existing[sid])
    manifest = {"version": 2, "generated_at": int(time.time()), "suites": suites}
    manifest_p.write_text(json.dumps(manifest, indent=2))
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {manifest_p}", flush=True)
    for s in suites:
        print(f"  suite {s['id']:16s} | {s['title']:28s} | {len(s['items']):2d} items", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
