#!/usr/bin/env python3
"""Build exact same-size WebP, Opus, and 2-pass H.265 baselines for :8080/eval."""
from __future__ import annotations

import argparse, concurrent.futures as cf
import io, json, math, os, pathlib, re, subprocess, tempfile, time
from typing import Any
import numpy as np
from PIL import Image

SUITES_DIR = pathlib.Path(__file__).resolve().parent.parent / "eval_blind_suites"
MANIFEST_PATH = SUITES_DIR / "manifest.json"


def _num(label: str, unit: str) -> float:
    m = re.search(rf"([0-9]+(?:\.[0-9]+)?)\s*{unit}", label)
    if not m:
        raise ValueError(f"Cannot parse {unit} from {label!r}")
    return float(m.group(1))


def _path(url: str) -> pathlib.Path:
    return SUITES_DIR / url.removeprefix("/api/eval/media/")


def _dur(p: pathlib.Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(p)], text=True
    ).strip()
    return max(0.1, float(out))


def _build_webp(it: dict[str, Any]) -> dict[str, Any]:
    src = _path(it["orig"])
    omni_p = _path(it["omni"])
    kb = _num(it["omni_label"], "KB")
    target = max(512, int(round(kb * 1024)))
    out_p = src.parent / f"{src.name.removesuffix('_orig.png')}_webp_same.webp"
    with Image.open(src) as im, Image.open(omni_p) as im_c:
        rgb = im.convert("RGB")
        rgb_c = im_c.convert("RGB")
        if rgb.size != rgb_c.size:
            raise ValueError(f"Mismatched dimensions for {it['label']}: orig={rgb.size} vs omni={rgb_c.size}")
        mse = float(np.mean((np.asarray(rgb, np.float32) - np.asarray(rgb_c, np.float32)) ** 2))
        psnr_oc = 99.0 if mse < 1e-9 else 20.0 * math.log10(255.0 / math.sqrt(mse))
        if psnr_oc < 18.0:
            raise ValueError(f"Mismatched image content for {it['label']}: PSNR(orig, omni)={psnr_oc:.2f} dB")
        px = max(1, rgb.size[0] * rgb.size[1])

        def enc(q: int) -> bytes:
            b = io.BytesIO()
            rgb.save(b, format="WEBP", quality=q, method=4)
            return b.getvalue()

        lo, hi, best = 1, 100, (50, b"", 1e18)
        while lo <= hi:
            mid = (lo + hi) // 2
            d = enc(mid)
            err = abs(len(d) - target) * (1.0 if len(d) >= target * 0.96 else 1.15)
            if err < best[2]:
                best = (mid, d, err)
            if len(d) < target:
                lo = mid + 1
            elif len(d) > target:
                hi = mid - 1
            else:
                break
        for q2 in (best[0] - 2, best[0] - 1, best[0] + 1, best[0] + 2):
            if 1 <= q2 <= 100:
                d = enc(q2)
                err = abs(len(d) - target) * (1.0 if len(d) >= target * 0.96 else 1.15)
                if err < best[2]:
                    best = (q2, d, err)
        out_p.write_bytes(best[1])
        act_kb, act_bpp = len(best[1]) / 1024.0, (len(best[1]) * 8.0) / px
    return {
        **it,
        "baseline": f"/api/eval/media/images/{out_p.name}",
        "baseline_label": f"WebP q={best[0]} ({act_kb:.1f} KB · {act_bpp:.2f} bpp)",
        "same_size_label": f"~{kb:.1f} KB",
    }


def _build_opus(it: dict[str, Any]) -> dict[str, Any]:
    src = _path(it["orig"])
    kbps = _num(it["omni_label"], "kbps")
    out_w = src.parent / f"{src.name.removesuffix('_orig.wav')}_opus_same.wav"
    dur = _dur(src)
    with tempfile.TemporaryDirectory(prefix="opus_") as td:
        ogg = pathlib.Path(td) / "e.ogg"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c:a", "libopus",
             "-b:a", f"{max(6.0, kbps):.1f}k", "-vbr", "on", "-application", "audio", str(ogg)],
            check=True,
        )
        act = max(6.0, ((ogg.stat().st_size - 250) * 8.0) / dur / 1000.0)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(ogg), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(out_w)],
            check=True,
        )
    return {
        **it,
        "baseline": f"/api/eval/media/audio/{out_w.name}",
        "baseline_label": f"Opus ({act:.1f} kbps)",
        "same_size_label": f"~{kbps:.1f} kbps",
    }


def _build_h265(it: dict[str, Any]) -> dict[str, Any]:
    src = _path(it["orig"])
    kbps = _num(it["omni_label"], "kbps")
    out_v = src.parent / f"{src.name.removesuffix('_orig.mp4')}_h265_same.mp4"
    dur = _dur(src)
    with tempfile.TemporaryDirectory(prefix="h265_") as td:
        log = pathlib.Path(td) / "p.log"
        hevc = pathlib.Path(td) / "e.mp4"
        base = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-an", "-c:v", "libx265",
                "-preset", "medium", "-pix_fmt", "yuv420p", "-b:v", f"{int(round(kbps))}k"]
        subprocess.run(base + ["-x265-params", f"pass=1:stats={log}:log-level=error", "-f", "null", os.devnull], check=True)
        subprocess.run(base + ["-x265-params", f"pass=2:stats={log}:log-level=error", str(hevc)], check=True)
        br = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=bit_rate", "-of", "default=nw=1:nk=1", str(hevc)],
            text=True,
        ).strip()
        act = int(br) / 1000.0 if br.isdigit() else (hevc.stat().st_size * 8.0) / dur / 1000.0
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(hevc), "-an", "-c:v", "libx264",
             "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_v)],
            check=True,
        )
    return {
        **it,
        "baseline": f"/api/eval/media/video/{out_v.name}",
        "baseline_label": f"H.265 ({act:.0f} kbps)",
        "same_size_label": f"~{kbps:.0f} kbps",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "image", "audio", "video"], default="all")
    args = ap.parse_args()
    t0 = time.time()
    m = json.loads(MANIFEST_PATH.read_text())
    by_id = {s["id"]: s for s in m["suites"]}
    img_out = by_id["image_v5_abx"]["items"]
    aud_out = by_id["audio_abx"]["items"]
    vid_out = by_id["video_abx"]["items"]
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        if args.only in ("all", "image"):
            img_out = list(ex.map(_build_webp, img_out))
            print(f"Images ({len(img_out)}) done in {time.time()-t0:.1f}s · {img_out[0]['omni_label']} vs {img_out[0]['baseline_label']}", flush=True)
        if args.only in ("all", "audio"):
            t1 = time.time()
            aud_out = list(ex.map(_build_opus, aud_out))
            print(f"Audio  ({len(aud_out)}) done in {time.time()-t1:.1f}s · {aud_out[0]['omni_label']} vs {aud_out[0]['baseline_label']}", flush=True)
    if args.only in ("all", "video"):
        t2 = time.time()
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            vid_out = list(ex.map(_build_h265, vid_out))
        print(f"Video  ({len(vid_out)}) done in {time.time()-t2:.1f}s · {vid_out[0]['omni_label']} vs {vid_out[0]['baseline_label']}", flush=True)

    by_id["image_v5_abx"]["items"] = img_out
    by_id["audio_abx"]["items"] = aud_out
    by_id["video_abx"]["items"] = vid_out
    to_pref = lambda items: [{
        "label": it["label"], "orig": it["orig"], "treatment": it["omni"], "control": it["baseline"],
        "treatment_label": it["omni_label"], "control_label": it["baseline_label"],
        "same_size_label": it.get("same_size_label", ""),
    } for it in items]
    by_id["audio_pref"]["items"] = to_pref(aud_out)
    by_id["audio_pref"]["title"] = "Audio · Better (Same-Size vs Opus)"
    by_id["video_pref"]["items"] = to_pref(vid_out)
    by_id["video_pref"]["title"] = "Video · Better (Same-Size vs H.265)"
    if "image_v5_pref" not in by_id:
        m["suites"].append({
            "id": "image_v5_pref", "title": "Images · Better (Same-Size vs WebP)",
            "modality": "image", "mode": "pref", "batch_size": 10, "items": to_pref(img_out),
        })
    else:
        by_id["image_v5_pref"]["items"] = to_pref(img_out)
    m["version"], m["generated_at"] = 3, int(time.time())
    MANIFEST_PATH.write_text(json.dumps(m, indent=2))
    print(f"ALL DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
