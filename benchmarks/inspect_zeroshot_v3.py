"""Zero-Shot Visual Inspection Harness for Option-B OmniImage-V3.

Tests a trained `models/omni_image_v3_dual.pt` checkpoint strictly ZERO-SHOT on:
  - Any user-specified image(s) (e.g. Traditional Chinese architectural floorplan)
  - Real public stock images (`demo_stocks/images/`)
Exports `[Original 1:1 | .omni V3 1:1 | 5x Amplified Diff]` worst-region zoom crops
into `/tmp/omni_v3_zeroshot_inspect/` (strictly outside git & `demo_stocks/`!) so
we can inspect actual reconstructed strokes natively with `read_file`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from omnicodec.engine import (
    compress_file,
    decompress_file,
    load_image_rgb_clean,
    make_standard_default_baseline,
)
from omnicodec.metrics import (
    compute_color_delta_e_stats as _color_delta_e_stats,
    compute_lpips,
    compute_psnr,
    compute_ssim,
    compute_worst_subtile_psnr as _worst_subtile_psnr,
)


def _worst_crop_box(a: Image.Image, b: Image.Image, tile: int = 320) -> tuple[int, int, int, int, float]:
    aa = np.asarray(a.convert("RGB"), dtype=np.float32)
    bb = np.asarray(b.convert("RGB"), dtype=np.float32)
    sq = (aa - bb) ** 2
    h, w = aa.shape[:2]
    tw, th = min(tile, w), min(tile, h)
    worst_psnr = 99.0
    best = (0, 0, tw, th)
    for y in range(0, max(1, h - th + 1), max(32, th // 2)):
        for x in range(0, max(1, w - tw + 1), max(32, tw // 2)):
            mse = float(np.mean(sq[y : y + th, x : x + tw]))
            p = 99.0 if mse < 1e-6 else float(10.0 * math.log10((255.0**2) / mse))
            if p < worst_psnr:
                worst_psnr = p
                best = (x, y, x + tw, y + th)
    return (*best, worst_psnr)


def inspect_image(src: Path, out_dir: Path, tag: str, quality: int = 50) -> dict:
    omni_p = out_dir / f"{tag}.omni"
    dec_p = out_dir / f"{tag}_decoded.png"
    comp = compress_file(src, omni_p, quality=quality)
    dec = decompress_file(omni_p, dec_p)

    orig = load_image_rgb_clean(src)
    recon = Image.open(dec_p).convert("RGB")
    if recon.size != orig.size:
        recon = recon.resize(orig.size, Image.Resampling.LANCZOS)

    psnr = compute_psnr(orig, recon)
    ssim = compute_ssim(orig, recon)
    lpips = compute_lpips(orig, recon)
    wt128 = _worst_subtile_psnr(orig, recon, tile=128)
    de_mean, de_p99, ch_bias = _color_delta_e_stats(orig, recon)
    bpp = (comp.omni_bytes * 8.0) / float(orig.width * orig.height)

    # Evaluation-only zero-shot QR scannability check (never used inside codec!)
    qr_status = None
    try:
        import cv2
        det = cv2.QRCodeDetector()
        ok_o, dec_o, _, _ = det.detectAndDecodeMulti(cv2.cvtColor(np.asarray(orig), cv2.COLOR_RGB2BGR))
        orig_qrs = [t for t in (dec_o if ok_o and dec_o is not None else []) if t]
        if orig_qrs:
            ok_d, dec_d, _, _ = det.detectAndDecodeMulti(cv2.cvtColor(np.asarray(recon), cv2.COLOR_RGB2BGR))
            dec_qrs = [t for t in (dec_d if ok_d and dec_d is not None else []) if t]
            qr_status = f"PASS ({len(dec_qrs)}/{len(orig_qrs)} scanned)" if dec_qrs == orig_qrs else f"FAIL (orig={orig_qrs}, dec={dec_qrs})"
    except Exception:
        pass

    # Apples-to-apples standard real-world defaults: JPEG q85 & AVIF q63
    jpeg_kb, avif_kb = None, None
    try:
        _, j_b, _ = make_standard_default_baseline(orig, fmt="JPEG")
        jpeg_kb = round(len(j_b) / 1024.0, 1)
    except Exception:
        pass
    try:
        _, a_b, _ = make_standard_default_baseline(orig, fmt="AVIF")
        avif_kb = round(len(a_b) / 1024.0, 1)
    except Exception:
        pass

    x0, y0, x1, y1, wp320 = _worst_crop_box(orig, recon, tile=320)
    co, cd = orig.crop((x0, y0, x1, y1)), recon.crop((x0, y0, x1, y1))
    diff = Image.fromarray(
        np.clip(np.abs(np.asarray(cd, dtype=np.float32) - np.asarray(co, dtype=np.float32)) * 5.0, 0, 255).astype(np.uint8)
    )
    cw, ch = co.size
    strip = Image.new("RGB", (cw * 3 + 8, ch + 34), (16, 20, 28))
    strip.paste(co, (0, 34))
    strip.paste(cd, (cw + 4, 34))
    strip.paste(diff, (cw * 2 + 8, 34))
    dr = ImageDraw.Draw(strip)
    dr.text((8, 9), f"{tag} ORIG 1:1 ({x0},{y0})", fill=(248, 250, 252))
    dr.text((cw + 12, 9), f".OMNI V3 ({comp.omni_bytes/1024:.1f}KB, {bpp:.3f}bpp, w320={wp320:.1f}dB)", fill=(56, 189, 248))
    dr.text((cw * 2 + 16, 9), f"5x DIFF | JPEG85={jpeg_kb}KB AVIF63={avif_kb}KB", fill=(245, 196, 81))
    strip_p = out_dir / f"{tag}_1to1_zoom.png"
    strip.save(strip_p)

    # Also save 2x pixel-nearest zoom of the worst 160x160 patch (for crisp tiny-glyph legibility check!)
    zx0, zy0, zx1, zy1, wp160 = _worst_crop_box(orig, recon, tile=160)
    zo = orig.crop((zx0, zy0, zx1, zy1)).resize(((zx1 - zx0) * 2, (zy1 - zy0) * 2), Image.Resampling.NEAREST)
    zd = recon.crop((zx0, zy0, zx1, zy1)).resize(((zx1 - zx0) * 2, (zy1 - zy0) * 2), Image.Resampling.NEAREST)
    zdiff = Image.fromarray(
        np.clip(np.abs(np.asarray(zd, dtype=np.float32) - np.asarray(zo, dtype=np.float32)) * 5.0, 0, 255).astype(np.uint8)
    )
    zw, zh = zo.size
    zstrip = Image.new("RGB", (zw * 3 + 8, zh + 34), (16, 20, 28))
    zstrip.paste(zo, (0, 34))
    zstrip.paste(zd, (zw + 4, 34))
    zstrip.paste(zdiff, (zw * 2 + 8, 34))
    zdr = ImageDraw.Draw(zstrip)
    zdr.text((8, 9), f"{tag} ORIG 2x PIXEL ZOOM ({zx0},{zy0})", fill=(248, 250, 252))
    zdr.text((zw + 12, 9), f".OMNI V3 2x ZOOM (w160={wp160:.1f}dB, LPIPS={lpips:.4f})", fill=(56, 189, 248))
    zdr.text((zw * 2 + 16, 9), "5x AMPLIFIED DIFF (black=exact)", fill=(245, 196, 81))
    zstrip_p = out_dir / f"{tag}_2x_glyph_zoom.png"
    zstrip.save(zstrip_p)

    return {
        "tag": tag,
        "file": str(src),
        "orig_kb": round(comp.original_bytes / 1024.0, 1),
        "omni_kb": round(comp.omni_bytes / 1024.0, 1),
        "jpeg85_kb": jpeg_kb,
        "avif63_kb": avif_kb,
        "bpp": round(bpp, 4),
        "ratio_vs_orig": round(comp.compression_ratio, 2),
        "psnr_db": round(psnr, 2),
        "worst128_db": round(wt128, 2),
        "ssim": round(ssim, 4),
        "lpips": round(lpips, 4),
        "delta_e": round(de_mean, 3),
        "rgb_bias": round(ch_bias, 3),
        "qr_zeroshot": qr_status,
        "enc_s": round(comp.encode_seconds, 2),
        "dec_s": round(dec.decode_seconds, 2),
        "strip": str(strip_p),
        "zoom2x_strip": str(zstrip_p),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("/tmp/omni_v3_zeroshot_inspect"))
    ap.add_argument("--quality", type=int, default=50)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, p in enumerate(args.images):
        if not p.exists():
            continue
        r = inspect_image(p, args.out, f"{idx:02d}_{p.stem}", quality=args.quality)
        rows.append(r)
        print(
            f"[{r['tag']}] {r['orig_kb']}KB -> {r['omni_kb']}KB ({r['ratio_vs_orig']}x) | "
            f"PSNR={r['psnr_db']}dB (w128={r['worst128_db']}) SSIM={r['ssim']} LPIPS={r['lpips']} dE={r['delta_e']} | "
            f"enc={r['enc_s']}s dec={r['dec_s']}s -> {r['strip']}",
            flush=True,
        )
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
