#!/usr/bin/env python
"""
How OmniCodec works -- a 3Blue1Brown / Welch Labs style explainer, rendered end to end.

    python benchmarks/render_3b1b_explainer.py --stage all            # neural -> tts -> render -> assemble -> verify
    python benchmarks/render_3b1b_explainer.py --stage neural          # real codec data (re-execs with the repo .venv)
    python benchmarks/render_3b1b_explainer.py --stage render -q l --chapters 2 4   # quick 480p layout pass

Output: x_demo_videos/04_how_omnicodec_works_3b1b.mp4 (1920x1080, 30 fps, H.264 yuv420p +faststart,
AAC 192 kbps 48 kHz stereo).

One idea carries the whole video: compression = prediction.  The better a network predicts the next piece
of a file, the fewer bits it takes to record the surprise (bits = -log2 p).  The same picture -- a predictor's
bet laid out as slices of a [0, 1] ruler -- is reused for pixels (ch1), image latents (ch2), audio tokens (ch3),
video residuals (ch4) and cross-platform determinism (ch5).

Rules this renderer enforces:
  * every visible mobject stays inside x in [-6.55, 6.55], y in [-3.55, 3.55] on EVERY frame, and no two
    Text/MathTex mobjects ever overlap -- `check_layout()` raises on any violation;
  * every number on screen is read from models/*.metrics.json, benchmark_results/full_audit_57.json or is
    measured fresh by the `neural` stage on public-domain / CC0 media (Wikimedia Commons, see MANIFEST.json);
  * scratch lives in /tmp/omnicodec_3b1b_v3; the only repo outputs are this file and the mp4.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path("/tmp/omnicodec_3b1b_v3")
ASSETS = WORK / "assets"
SRC_DIR = ASSETS / "dl"                    # downloaded CC0 / public-domain sources (+ MANIFEST.json)
NEU = ASSETS / "neural"                  # measured codec data (json + png + wav)
VOICE_DIR = WORK / "voice"
VERIFY_DIR = Path("/tmp/verify_3b1b_v3")
OUT_MP4 = REPO / "x_demo_videos" / "04_how_omnicodec_works_3b1b.mp4"
VENV_BIN = Path("/tmp/explainer_venv/bin")
REPO_PY = REPO / ".venv" / "bin" / "python"
FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"
ENV_PATH = "/Library/TeX/texbin:/opt/homebrew/bin:" + os.environ.get("PATH", "")

SR = 48000
FPS = 30
TTS_VOICE = "en-US-AndrewMultilingualNeural"
TTS_RATE = "-6%"

# Palette: matte slate canvas, ivory type, three calm accents.  No neon / dark-green glow anywhere.
BG = "#0A0D14"
IVORY = "#F4F1EA"
MUTED = "#9DA3AF"
FAINT = "#5B6270"
RULE = "#2A303C"
SKY = "#4CC9F0"       # prediction / probability
AMBER = "#F5B74F"     # bits / cost
VIOLET = "#A78BFA"    # neural networks
ROSE = "#F27A7A"      # surprise / failure
SANS = "Avenir Next"
MONO = "Menlo"

# Safe area (Manim units; frame is 14.222 x 8)
SAFE_X = 6.55
SAFE_Y = 3.55


# ---------------------------------------------------------------- small utils
def run(cmd, **kw):
    env = dict(os.environ, PATH=ENV_PATH)
    return subprocess.run([str(c) for c in cmd], check=True, env=env, **kw)


def ffprobe_duration(path) -> float:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return float(out)


def load_json(path):
    return json.loads(Path(path).read_text())


def dump_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))


# =====================================================================================================
# STAGE: NEURAL  (runs inside the repo .venv: torch + omnicodec, read-only use of the library)
# =====================================================================================================
def _neural_setup():
    os.chdir(REPO)                      # omnicodec resolves models/ relative to the repo root
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    NEU.mkdir(parents=True, exist_ok=True)


def _src(key: str) -> Path:
    man = load_json(SRC_DIR / "MANIFEST.json")
    return Path(man[key]["path"])


def _save_png(arr, path):
    from PIL import Image
    Image.fromarray(arr).save(path, optimize=True)


def _enc_still(img, fmt: str, q: int) -> bytes:
    import io
    b = io.BytesIO()
    if fmt == "JPEG":
        img.save(b, format="JPEG", quality=q, optimize=True, progressive=True)
    elif fmt == "WEBP":
        img.save(b, format="WEBP", quality=q, method=6)
    else:
        img.save(b, format="AVIF", quality=q, speed=4)
    return b.getvalue()


def _encode_best_under(img, fmt: str, max_bytes: int):
    """Largest-quality JPEG / WebP / AVIF whose size is <= max_bytes (best effort for the baseline)."""
    import io
    from PIL import Image
    lo, hi, best = 1, 100, None
    while lo <= hi:
        mid = (lo + hi) // 2
        raw = _enc_still(img, fmt, mid)
        if len(raw) <= max_bytes:
            best = (mid, raw)
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        best = (1, _enc_still(img, fmt, 1))
    q, raw = best
    return q, raw, Image.open(io.BytesIO(raw)).convert("RGB")


def _encode_to_lpips(img, fmt: str, target_lpips: float, lpips_fn):
    """Smallest file (bisection on quality) whose LPIPS <= target: the matched-quality size."""
    import io
    from PIL import Image
    lo, hi, best = 1, 100, None
    while lo <= hi:
        mid = (lo + hi) // 2
        raw = _enc_still(img, fmt, mid)
        lp = lpips_fn(img, Image.open(io.BytesIO(raw)).convert("RGB"))
        if lp <= target_lpips:
            best = (mid, len(raw), lp)
            hi = mid - 1
        else:
            lo = mid + 1
    return best                          # (q, bytes, lpips) or None if even q=100 cannot reach it


PHOTO_KEY = "balloon_bluesky"            # hook, chapter 1 and chapter 2 all follow one CC0 photo
PHOTO_SIZE = (1800, 1200)


def neural_photo():
    """Hook + chapters 1-2 on one CC0 photo: the real production .omni, a real pixel strip, real predictor
    statistics, the real MS-ILLM latent (hyperprior vs checkerboard bits) and matched-byte / matched-quality
    JPEG / WebP / AVIF baselines."""
    import numpy as np
    import torch
    from PIL import Image
    from omnicodec.engine import compress_file, decompress_file
    from omnicodec.metrics import compute_lpips, compute_psnr, compute_ssim, get_device
    from omnicodec.neural.msillm import MAX_LATENT_SYM, OmniMSILLMCodec, find_or_download_msillm
    from omnicodec.neural.photo_prior_msillm import OmniPhotoPriorMSILLM, find_msillm_photo_prior_checkpoint

    out = {"key": PHOTO_KEY}
    src = Image.open(_src(PHOTO_KEY)).convert("RGB")
    im = src.resize(PHOTO_SIZE, Image.LANCZOS)
    W, H = PHOTO_SIZE
    orig_p, omni_p, dec_p = NEU / "photo_orig.png", NEU / "photo.omni", NEU / "photo_omni.png"
    im.save(orig_p, optimize=True)
    t0 = time.time()
    r = compress_file(orig_p, omni_p, quality=50)
    out["enc_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    decompress_file(omni_p, dec_p)
    out["dec_s"] = round(time.time() - t0, 2)
    extra = {k: str(v)[:200] for k, v in (getattr(r, "extra", None) or {}).items() if k != "router_features"}
    out.update({"w": W, "h": H, "png_bytes": orig_p.stat().st_size, "omni_bytes": omni_p.stat().st_size,
                "raw_bytes": W * H * 3, "source_jpeg_bytes": _src(PHOTO_KEY).stat().st_size,
                "route": str(getattr(r, "route", "")), "extra": extra})
    assert (
        extra.get("msillm_tier") in ("0.14bpp", "0.3bpp")
        or str(extra.get("pure_neural_v3", "")).lower() == "true"
        or extra.get("engine") == "omni-image-v3"
    ), f"engine did not take the neural path: {extra}"
    nbytes = out["omni_bytes"]
    out["ratio_vs_png"] = out["png_bytes"] / nbytes
    out["ratio_vs_raw"] = out["raw_bytes"] / nbytes
    out["bpp"] = nbytes * 8 / (W * H)
    dec = Image.open(dec_p).convert("RGB")
    out["omni"] = {"lpips": compute_lpips(im, dec), "psnr": compute_psnr(im, dec), "ssim": compute_ssim(im, dec)}
    a = np.asarray(im).astype(np.int32)

    # --- MED (LOCO-I) predictor residual statistics, all three channels
    ents = []
    for c in range(3):
        x = a[:, :, c]
        A, B, C = x[1:, :-1], x[:-1, 1:], x[:-1, :-1]
        pred = np.where(C >= np.maximum(A, B), np.minimum(A, B),
                        np.where(C <= np.minimum(A, B), np.maximum(A, B), A + B - C))
        res = (x[1:, 1:] - pred).ravel()
        h = np.bincount(res + 255, minlength=511).astype(np.float64)
        p = h[h > 0] / h.sum()
        ents.append(float(-(p * np.log2(p)).sum()))
    out["med_entropy_bits"] = ents
    out["med_entropy_mean"] = float(np.mean(ents))

    # --- A real six-pixel strip (blue channel): five calm sky pixels, then the balloon's edge
    blue = a[:, :, 2]
    best = None
    for y in range(int(H * 0.45), int(H * 0.72)):
        for x in range(int(W * 0.35), int(W * 0.62)):
            sky = blue[y, x - 5:x]
            drop = int(blue[y, x - 1]) - int(blue[y, x])
            if sky.min() > 150 and np.ptp(sky) <= 2 and drop >= 90:
                score = drop - abs(y - H * 0.6) * 0.05
                if best is None or score > best[0]:
                    best = (score, y, x)
    assert best is not None, "no sky->edge strip found"
    _, y, x = best
    strip = [[int(v) for v in a[y, xx]] for xx in range(x - 5, x + 1)]   # 4 known + next (sky) + edge
    out["strip"] = {"y": int(y), "x0": int(x - 5), "rgb": strip, "blue": [s[2] for s in strip]}
    print("[neural] photo", json.dumps({k: v for k, v in out.items() if k not in ("extra",)}), flush=True)

    # --- Matched bytes: every baseline gets its best quality that fits in the same byte budget.
    #     Baselines carry no metadata (Pillow's AVIF writer would otherwise copy ~16 KB of source EXIF/XMP),
    #     while the .omni total still includes its 3 KB ICC profile -- a conservative comparison.
    im = im.copy()
    im.info = {}
    out["matched_bytes"] = {}
    for fmt in ("JPEG", "WEBP", "AVIF"):
        q, raw, img = _encode_best_under(im, fmt, nbytes)
        img.save(NEU / f"photo_{fmt.lower()}.png")
        out["matched_bytes"][fmt] = {"q": q, "bytes": len(raw), "lpips": compute_lpips(im, img),
                                     "psnr": compute_psnr(im, img), "ssim": compute_ssim(im, img)}
    # --- Matched quality: the smallest baseline file whose LPIPS is as good as .omni's.
    out["matched_quality"] = {}
    for fmt in ("JPEG", "WEBP", "AVIF"):
        best_q = _encode_to_lpips(im, fmt, out["omni"]["lpips"], compute_lpips)
        out["matched_quality"][fmt] = None if best_q is None else {
            "q": best_q[0], "bytes": best_q[1], "lpips": best_q[2], "x_omni": best_q[1] / nbytes}
    print("[neural] photo codecs", json.dumps({k: out[k] for k in ("omni", "matched_bytes", "matched_quality")}), flush=True)

    # --- Latent anatomy: the same tier the engine chose, stock MS-ILLM vs + our checkerboard prior
    tier = extra.get("msillm_tier", "0.3bpp")
    dev = get_device()
    codec = OmniMSILLMCodec.from_checkpoint(find_or_download_msillm(tier), device=dev, tier=None)
    prior = OmniPhotoPriorMSILLM.load_checkpoint(find_msillm_photo_prior_checkpoint(tier), use_fp64=False)
    with torch.no_grad():
        xt = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
        x_pad, oh, ow = codec._pad_to_64(xt)
        y_dev = codec.encoder(x_pad)
        z_dev = codec.hyper_analysis(y_dev)
        yv = y_dev.float().cpu()
        _, z_hat = codec.hyper_bottleneck.compress(z_dev.float().cpu())
        means64, scales64 = codec._run_hyper_synth_fp64(z_hat)
        r_hat = torch.round(yv.double() - means64).clamp(-MAX_LATENT_SYM, MAX_LATENT_SYM)
        bits_base = OmniPhotoPriorMSILLM.discretized_gaussian_bits(r_hat, torch.zeros_like(r_hat), scales64)
        dmu, psc = prior.forward_params(r_hat.float(), means64.float(), scales64.float())
        bits_prior = OmniPhotoPriorMSILLM.discretized_gaussian_bits(r_hat, dmu.double(), psc.double())
        codec.photo_prior = None
        stock_stream, stock_info = codec.compress_pil(im)
        codec.photo_prior = prior
        prior_stream, prior_info = codec.compress_pil(im)
    bb = bits_base[0].float().numpy()
    bp = bits_prior[0].float().numpy()
    rh = r_hat[0].numpy().astype(np.int32)
    C, h, w = rh.shape
    n_msillm = sum(p.numel() for n, p in codec.named_parameters()
                   if not n.startswith(("photo_prior", "_mean_cpu64", "_scale_cpu64")))   # skip CPU twins
    out["latent"] = {
        "tier": tier, "C": C, "h": h, "w": w, "n": int(rh.size),
        "params_msillm_M": round(n_msillm / 1e6, 1),
        "params_prior_M": round(sum(p.numel() for p in prior.parameters()) / 1e6, 2),
        "frac_zero": float(np.mean(rh == 0)),
        "frac_p99_base": float(np.mean(bb < -math.log2(0.99))),
        "frac_p95_base": float(np.mean(bb < -math.log2(0.95))),
        "frac_p95_prior": float(np.mean(bp < -math.log2(0.95))),
        "bits_base_total": float(bb.sum()), "bits_prior_total": float(bp.sum()),
        "est_savings_pct": float(100 * (1 - bp.sum() / bb.sum())),
        "stock_bytes": len(stock_stream), "prior_bytes": len(prior_stream),
        "real_savings_pct": float(100 * (1 - len(prior_stream) / len(stock_stream))),
        "stock_bpp": stock_info["bpp"], "prior_bpp": prior_info["bpp"],
    }
    np.save(NEU / "photo_bits_base.npy", bb.sum(0))
    np.save(NEU / "photo_bits_prior.npy", bp.sum(0))
    # full per-integer arrays: chapter 1 picks a real row of six latents (and the network's real bets) from these
    np.save(NEU / "photo_rhat.npy", rh.astype(np.int16))
    np.save(NEU / "photo_bits_base_full.npy", bb.astype(np.float32))
    np.save(NEU / "photo_bits_prior_full.npy", bp.astype(np.float32))
    np.save(NEU / "photo_sigma_base_full.npy", scales64[0].float().numpy())
    out["latent"]["y_bytes"] = int(extra.get("y_bytes", 0))
    out["latent"]["z_bytes"] = int(extra.get("z_bytes", 0))
    out["latent"]["icc_bytes"] = 3144 if "icc_profile_bytes': 3144" in extra.get("edge_flags", "") else None
    out["latent"]["blind_bits_per_int"] = math.log2(2 * MAX_LATENT_SYM + 1)
    var = rh.reshape(C, -1).std(1)
    chans = [int(c) for c in np.argsort(-var)[:4]]
    out["latent"]["show_channels"] = chans
    np.save(NEU / "photo_latent_channels.npy", (r_hat + means64)[0].float().numpy()[chans])
    np.save(NEU / "photo_rhat_c0.npy", rh[chans[0]])

    # A real 6x6 patch (strongest channel) where the checkerboard context helps most.
    c0 = chans[0]
    best = None
    for yy in range(1, h - 7):
        for xx in range(1, w - 7):
            win = rh[c0, yy:yy + 6, xx:xx + 6]
            if np.count_nonzero(win) < 10 or np.abs(win).max() > 9:
                continue
            gain = float(bb[c0, yy:yy + 6, xx:xx + 6].sum() - bp[c0, yy:yy + 6, xx:xx + 6].sum())
            if best is None or gain > best[0]:
                best = (gain, yy, xx)
    _, py, px = best
    sl = (c0, slice(py, py + 6), slice(px, px + 6))
    patch = {
        "channel": c0, "y": int(py), "x": int(px), "gain_bits": round(best[0], 3),
        "r": rh[sl].tolist(),
        "base_sigma": scales64[0][sl].numpy().round(3).tolist(),
        "prior_mu": dmu[0].double()[sl].numpy().round(3).tolist(),
        "prior_sigma": psc[0].double()[sl].numpy().round(3).tolist(),
        "bits_base": bb[sl].round(3).tolist(),
        "bits_prior": bp[sl].round(3).tolist(),
    }
    cand = []
    for i in range(6):
        for j in range(6):
            if (py + i + px + j) % 2 == 1 and patch["r"][i][j] != 0:
                cand.append((patch["bits_base"][i][j] - patch["bits_prior"][i][j], i, j))
    cand.sort(reverse=True)
    patch["featured"] = [cand[0][1], cand[0][2]] if cand else [1, 2]
    out["patch"] = patch
    dump_json(NEU / "photo.json", out)
    print("[neural] photo latent", json.dumps(out["latent"]), "patch", json.dumps(patch)[:700], flush=True)
    return out


def _rans_tables(sigma: float, L: int, scale_bits: int = 16):
    """Cumulative integer counts for a zero-mean discretized Gaussian over symbols [-L, L] (every count >= 1)."""
    n = 2 * L + 1
    free = (1 << scale_bits) - n
    lo = 0.5 * math.erfc((L + 0.5) / (sigma * math.sqrt(2.0)))
    span = 1.0 - 2.0 * lo
    cum = [0] * (n + 1)
    for j in range(1, n):
        f = (0.5 * math.erfc(-(-L - 0.5 + j) / (sigma * math.sqrt(2.0))) - lo) / span
        cum[j] = j + int(math.floor(f * free))
    cum[n] = 1 << scale_bits
    return cum


def _rans_encode(syms, sigmas, L):
    """Textbook byte-wise rANS (32-bit state, 16-bit probabilities) driven by float-computed count tables."""
    RANS_L = 1 << 23
    x, out = RANS_L, bytearray()
    cache = {}
    for s, sg in zip(reversed(syms), reversed(sigmas)):
        cum = cache.get(sg)
        if cum is None:
            cum = cache[sg] = _rans_tables(sg, L)
        k = s + L
        start, freq = cum[k], cum[k + 1] - cum[k]
        x_max = ((RANS_L >> 16) << 8) * freq
        while x >= x_max:
            out.append(x & 0xFF)
            x >>= 8
        x = ((x // freq) << 16) + (x % freq) + start
    for _ in range(4):
        out.append(x & 0xFF)
        x >>= 8
    return bytes(reversed(out))


def _rans_decode(data, sigmas, L):
    import bisect
    RANS_L = 1 << 23
    pos = 0
    x = 0
    for _ in range(4):
        x = (x << 8) | data[pos]
        pos += 1
    res = []
    cache = {}
    for sg in sigmas:
        cum = cache.get(sg)
        if cum is None:
            cum = cache[sg] = _rans_tables(sg, L)
        slot = x & 0xFFFF
        k = bisect.bisect_right(cum, slot) - 1
        res.append(k - L)
        x = (cum[k + 1] - cum[k]) * (x >> 16) + slot - cum[k]
        while x < RANS_L:
            x = (x << 8) | (data[pos] if pos < len(data) else 0)
            pos += 1
    return res


def neural_desync():
    """Chapter 5: a real cross-device desync.  The hyperprior's sigma for every latent integer is computed twice --
    once on the CPU and once on the GPU (Apple MPS), both float32 -- then turned into 16-bit integer counts with
    float math and run through a textbook rANS coder.  Encode with the CPU's counts, decode with the GPU's."""
    import copy
    import numpy as np
    import torch
    from PIL import Image
    from omnicodec.metrics import get_device
    from omnicodec.neural.entropy import quantize_scales_deterministic
    from omnicodec.neural.msillm import MAX_LATENT_SYM, OmniMSILLMCodec, find_or_download_msillm

    out = {}
    im = Image.open(NEU / "photo_orig.png").convert("RGB").resize((768, 512), Image.LANCZOS)
    dev = get_device()
    codec = OmniMSILLMCodec.from_checkpoint(find_or_download_msillm("0.3bpp"), device=dev, tier=None)
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
        x_pad, oh, ow = codec._pad_to_64(x)
        y = codec.encoder(x_pad).float().cpu()
        z = codec.hyper_analysis(y.to(dev)).float().cpu()
        _, z_hat = codec.hyper_bottleneck.compress(z)
        means64, _ = codec._run_hyper_synth_fp64(z_hat)
        s_cpu = codec._scale_cpu64(z_hat.float()).double().clamp(0.11, 25.0)               # machine A: CPU
        gpu_mod = copy.deepcopy(codec.hyper_synthesis_scale).float().to(dev).eval()
        s_gpu = gpu_mod(z_hat.float().to(dev)).cpu().double().clamp(0.11, 25.0)            # machine B: GPU
        r_hat = torch.round(y.double() - means64).clamp(-MAX_LATENT_SYM, MAX_LATENT_SYM)
    C, h, w = r_hat.shape[1:]
    # spatial-major order (row by row, all channels of a position together) so a desync shows up as a boundary
    order = lambda t: t[0].permute(1, 2, 0).reshape(-1)
    syms = order(r_hat).numpy().astype(np.int64)
    L = int(max(8, np.abs(syms).max()))
    sa = [float(v) for v in order(s_cpu).numpy()]
    sb = [float(v) for v in order(s_gpu).numpy()]
    rel = np.abs(np.array(sa) - np.array(sb)) / np.array(sa)
    out.update({"n_symbols": int(syms.size), "L": L, "latent_hw": [int(h), int(w)], "C": int(C),
                "n_sigma_differ": int(np.sum(rel > 0)), "max_rel_diff": float(rel.max()),
                "median_rel_diff": float(np.median(rel[rel > 0])) if np.any(rel > 0) else 0.0})
    t0 = time.time()
    blob = _rans_encode([int(v) for v in syms], sa, L)
    dec_a = np.array(_rans_decode(blob, sa, L))
    dec_b = np.array(_rans_decode(blob, sb, L))
    out["rans_s"] = round(time.time() - t0, 1)
    out["bytes"] = len(blob)
    out["same_machine_exact"] = bool(np.array_equal(dec_a, syms))
    wrong = np.nonzero(dec_b != syms)[0]
    out["first_wrong"] = int(wrong[0]) if len(wrong) else -1
    out["first_wrong_row"] = int(wrong[0] // (w * C)) if len(wrong) else -1
    out["frac_wrong"] = float(len(wrong) / syms.size)
    # tables differ?  count how many of the distinct sigmas produce different integer tables
    diff_tables = sum(1 for a_, b_ in zip(sa[:20000], sb[:20000]) if a_ != b_ and _rans_tables(a_, L) != _rans_tables(b_, L))
    out["tables_differ_in_first_20k"] = int(diff_tables)
    # with the fixed 64-entry sigma table both machines snap to identical values
    ta = quantize_scales_deterministic(s_cpu)
    tb = quantize_scales_deterministic(s_gpu)
    out["snapped_identical"] = bool(np.array_equal(ta, tb))
    out["snapped_mismatch"] = int(np.sum(ta != tb))

    def render(sym_spatial):
        rr = torch.from_numpy(np.asarray(sym_spatial, dtype=np.float64).reshape(h, w, C)).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            rec = codec.decoder((rr + means64).float().to(dev))[:, :, :oh, :ow].clamp(0, 1)
        return (rec[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)

    _save_png(render(dec_a), NEU / "desync_ok.png")
    _save_png(render(dec_b), NEU / "desync_bad.png")

    # A real float32 summation-order example: eight probabilities summed left-to-right vs as a GPU-style tree.
    rng = np.random.default_rng(7)
    found = None
    for _ in range(50000):
        v = np.round(rng.dirichlet(np.ones(8)), 3).astype(np.float32)
        seq = np.float32(0)
        for t in v:
            seq = np.float32(seq + t)
        tree = v.copy()
        while len(tree) > 1:
            tree = (tree[0::2] + tree[1::2]).astype(np.float32)
        if seq != tree[0]:
            found = (v, seq, tree[0])
            break
    v, seq, tree = found
    out["fsum"] = {"values": [f"{t:.3f}" for t in v], "sequential": f"{seq:.9f}", "tree": f"{tree:.9f}",
                   "seq_hex": hex(int(np.float32(seq).view(np.uint32))),
                   "tree_hex": hex(int(np.float32(tree).view(np.uint32))),
                   "ulps": int(abs(int(np.float32(seq).view(np.int32)) - int(np.float32(tree).view(np.int32))))}
    dump_json(NEU / "desync.json", out)
    print("[neural] desync", json.dumps(out), flush=True)
    return out


AUDIO_T0, AUDIO_T1 = 2.0, 16.0           # Figaro overture: pianissimo strings, then the forte tutti at ~8.7 s
LISTEN_T0, LISTEN_T1 = 5.0, 10.6         # the "listen" clip (quiet strings into the tutti entrance)


def _token_bits(prior, codes, chunk=512):
    """Exact per-token cost (-log2 of the coder's dyadic probability) of a (Q, T) DAC token grid."""
    import numpy as np
    import torch
    from omnicodec.neural.audio_prior_dac import STAGES
    Q, T = codes.shape
    bits = np.zeros((Q, T), dtype=np.float64)
    dev = next(prior.parameters()).device
    with torch.no_grad():
        for c0 in range(0, T, chunk):
            sub = codes[:, c0:c0 + chunk].astype(np.int64)
            t = torch.from_numpy(sub).unsqueeze(0).to(dev)
            tl = sub.shape[1]
            for s_idx, (qs, qe, _tm, tr) in enumerate(STAGES):
                if qs >= min(qe, Q) or tr >= tl:
                    continue
                known = prior.build_masked_input_for_stage(t, s_idx)
                preds, t_idxs = prior.predict_stage_logits(known, s_idx, num_q=Q)
                for q, logits in preds:
                    probs = prior._quantize_probs_tensor(logits[0])
                    pt = probs[np.arange(len(t_idxs)), sub[q, t_idxs]].astype(np.float64)
                    bits[q, c0 + t_idxs] = -np.log2(pt)
    return bits


def neural_audio():
    """Chapter 3 on a public-domain Musopen recording (Figaro overture): production .omni, the DAC token grid,
    per-token bits under the shipping stage-1 prior and under the joint-trained v2 prototype."""
    import numpy as np
    import soundfile as sf
    import torch
    from omnicodec.codecs import audio as A
    from omnicodec.engine import compress_file, decompress_file
    from omnicodec.neural.audio_prior_dac import OmniAudioPriorDAC44k, find_dac44k_prior_checkpoint

    out = {}
    src = _src("audio_figaro")
    info = sf.info(str(src))
    x, sr = sf.read(str(src), start=int(AUDIO_T0 * info.samplerate), stop=int(AUDIO_T1 * info.samplerate),
                    dtype="float32", always_2d=True)
    ex_flac = NEU / "figaro_excerpt.flac"
    sf.write(ex_flac, x, sr, subtype=info.subtype, format="FLAC")      # the "original file" (same format as source)
    ex_wav16 = NEU / "figaro_excerpt_16bit.wav"
    sf.write(ex_wav16, x, sr, subtype="PCM_16")                        # context: plain CD-style WAV
    out.update({"src_sr": sr, "src_subtype": info.subtype, "t0": AUDIO_T0, "t1": AUDIO_T1,
                "flac_bytes": ex_flac.stat().st_size, "wav16_bytes": ex_wav16.stat().st_size})
    omni_p, dec_p = NEU / "figaro.omni", NEU / "figaro_omni.wav"
    t0 = time.time()
    r = compress_file(ex_flac, omni_p, quality=50)
    out["enc_s"] = round(time.time() - t0, 2)
    decompress_file(omni_p, dec_p)
    dur = AUDIO_T1 - AUDIO_T0
    out["omni_bytes"] = omni_p.stat().st_size
    out["omni_kbps"] = out["omni_bytes"] * 8 / dur / 1000
    out["ratio_vs_flac"] = out["flac_bytes"] / out["omni_bytes"]
    out["ratio_vs_wav16"] = out["wav16_bytes"] / out["omni_bytes"]
    out["route"] = str(getattr(r, "route", ""))
    out["extra"] = {k: str(v)[:200] for k, v in (getattr(r, "extra", None) or {}).items()}
    print("[neural] audio production", json.dumps(out), flush=True)

    # listen clips (original vs .omni), 48 kHz stereo float wav for the final mix
    def clip(path, t_a, t_b):
        y, ysr = sf.read(str(path), dtype="float32", always_2d=True)
        a0, b0 = int((t_a - AUDIO_T0) * ysr), int((t_b - AUDIO_T0) * ysr)
        return y[a0:b0], ysr
    for name, path in (("orig", ex_flac), ("omni", dec_p)):
        y, ysr = clip(path, LISTEN_T0, LISTEN_T1)
        if ysr != SR:
            from scipy.signal import resample_poly
            g = math.gcd(SR, ysr)
            y = resample_poly(y, SR // g, ysr // g, axis=0).astype(np.float32)
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        sf.write(NEU / f"listen_{name}.wav", y, SR, subtype="FLOAT")

    # ---- token anatomy on the mid channel, 44.1 kHz (exactly what the codec sees)
    mono, _ = A.load_audio_file(ex_flac, target_sr=44100, preserve_stereo=False)
    model, device = A._load_dac_44khz()                   # official DAC 44.1 kHz (v2 is gated off in production)
    codes = A._dac_encode_channel(model, device, mono.astype(np.float32), num_q=18, target_sr=44100)
    prior1 = OmniAudioPriorDAC44k.load_checkpoint(find_dac44k_prior_checkpoint(), device="cpu", use_fp64=True)
    t0 = time.time()
    bits1 = _token_bits(prior1, codes)
    out["prior1_s"] = round(time.time() - t0, 1)
    fps = 44100 / 512.0
    out["frames"] = int(codes.shape[1])
    out["frame_rate"] = fps
    out["prior1_bits_per_token"] = float(bits1.mean())
    out["prior1_kbps"] = float(bits1.sum() / (codes.shape[1] / fps) / 1000)
    out["raw_kbps"] = 18 * 10 * fps / 1000
    out["params_prior1_M"] = round(sum(p.numel() for p in prior1.parameters()) / 1e6, 2)
    out["params_dac_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)

    # ---- v2 prototype: jointly fine-tuned DAC + prior (read straight from its checkpoint)
    v2p = REPO / "models" / "omni_audio_v2_dac44k.pt"
    raw_v2 = torch.load(str(v2p), map_location="cpu", weights_only=False)
    model2 = A._load_dac_from_official_pth(A._find_or_download_dac_pth("44khz_16kbps"))
    model2.load_state_dict({k: v.float() for k, v in raw_v2["dac_state_dict"].items()}, strict=True)
    model2 = model2.to(device).eval()
    codes2 = A._dac_encode_channel(model2, device, mono.astype(np.float32), num_q=18, target_sr=44100)
    prior2 = OmniAudioPriorDAC44k(**raw_v2["prior_config"])
    prior2.load_state_dict({k: v.float() for k, v in raw_v2["prior_state_dict"].items()}, strict=True)
    prior2 = prior2.eval().double()
    bits2 = _token_bits(prior2, codes2)
    out["prior2_bits_per_token"] = float(bits2.mean())
    out["prior2_kbps"] = float(bits2.sum() / (codes2.shape[1] / fps) / 1000)
    out["params_prior2_M"] = round(sum(p.numel() for p in prior2.parameters()) / 1e6, 2)
    out["v2_metrics"] = load_json(REPO / "models" / "omni_audio_v2_dac44k.metrics.json")

    # per-frame bits (sum over 18 layers), smoothed for display, + loudness envelope
    def per_frame(b):
        f = b.sum(0)
        k = 9
        return np.convolve(f, np.ones(k) / k, mode="same")
    np.save(NEU / "audio_bits1_frame.npy", per_frame(bits1))
    np.save(NEU / "audio_bits2_frame.npy", per_frame(bits2))
    hop = 512
    env = np.array([np.sqrt(np.mean(mono[i * hop:(i + 1) * hop] ** 2)) for i in range(codes.shape[1])])
    np.save(NEU / "audio_env.npy", env)
    # a small real token window for the grid (first frames of the tutti)
    f_tutti = int((8.75 - AUDIO_T0) * fps)
    out["grid_f0"] = f_tutti - 12
    np.save(NEU / "audio_codes_window.npy", codes[:, f_tutti - 12:f_tutti + 12])
    np.save(NEU / "audio_bits1_window.npy", bits1[:, f_tutti - 12:f_tutti + 12])
    # quiet vs loud kbps for both models
    qa, qb = int((3.0 - AUDIO_T0) * fps), int((8.5 - AUDIO_T0) * fps)
    la, lb = int((9.0 - AUDIO_T0) * fps), int((15.5 - AUDIO_T0) * fps)
    for nm, b in (("prior1", bits1), ("prior2", bits2)):
        out[f"{nm}_kbps_quiet"] = float(b[:, qa:qb].sum() / ((qb - qa) / fps) / 1000)
        out[f"{nm}_kbps_loud"] = float(b[:, la:lb].sum() / ((lb - la) / fps) / 1000)
    # waveform (min/max per pixel column) for drawing
    n_cols = 700
    seg = len(mono) // n_cols
    wf = np.array([[mono[i * seg:(i + 1) * seg].min(), mono[i * seg:(i + 1) * seg].max()] for i in range(n_cols)])
    np.save(NEU / "audio_waveform.npy", wf)
    dump_json(NEU / "audio.json", out)
    print("[neural] audio", json.dumps({k: v for k, v in out.items() if k != "extra"}), flush=True)
    return out


def _ff_frames(path, idxs, out_pattern):
    """Decode specific frame indices to PNG."""
    sel = "+".join(f"eq(n\\,{i})" for i in idxs)
    run([FFMPEG, "-v", "error", "-y", "-i", path, "-vf", f"select='{sel}'", "-vsync", "0", out_pattern])


def _ssim_psnr(ref, dist):
    r = subprocess.run([FFMPEG, "-v", "info", "-i", str(dist), "-i", str(ref), "-lavfi",
                        "[0:v]setpts=PTS-STARTPTS[a];[1:v]setpts=PTS-STARTPTS[b];[a][b]ssim;[0:v][1:v]psnr",
                        "-f", "null", "-"], capture_output=True, text=True).stderr
    import re
    ss = re.findall(r"All:([0-9.]+)", r)
    ps = re.findall(r"average:([0-9.inf]+)", r)
    return (float(ss[-1]) if ss else None, float(ps[-1]) if ps and ps[-1] != "inf" else None)


def _video_flow_figures(frames, out, vd):
    """Motion compensation on the real frames with classical dense optical flow (DIS): the motion field, the
    warped prediction, its residual, and an open-loop chain of 16 warps (prediction without correction)."""
    import cv2
    import numpy as np
    from PIL import Image

    gray = lambda f: cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    hh, ww = frames[0].shape[:2]
    gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))

    def back_flow(cur, prev):                       # for each pixel of cur: where it came from in prev
        return dis.calc(gray(cur), gray(prev), None)

    def warp(img, fl):
        return cv2.remap(img, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    f0, f1 = frames[0], frames[1]
    fl = back_flow(f1, f0)
    pred = warp(f0, fl)
    Image.fromarray(pred).save(vd / "flow_pred.png")
    res = np.abs(f1.astype(np.float32) - pred.astype(np.float32)).mean(2)
    raw = np.abs(f1.astype(np.float32) - f0.astype(np.float32)).mean(2)
    Image.fromarray(np.clip(res * 4, 0, 255).astype(np.uint8)).save(vd / "flow_residual.png")
    step, k = 96, 24
    arrows = []
    for y in range(step // 2, hh, step):
        for x in range(step // 2, ww, step):
            arrows.append([x, y, -float(fl[y - k:y + k, x - k:x + k, 0].mean()), -float(fl[y - k:y + k, x - k:x + k, 1].mean())])
    out["flow"] = {"arrows": arrows, "raw_mean": float(raw.mean()), "residual_mean": float(res.mean()),
                   "raw_energy": float((raw ** 2).mean()), "residual_energy": float((res ** 2).mean()),
                   "raw_lt4_pct": float(np.mean(raw < 4) * 100), "residual_lt4_pct": float(np.mean(res < 4) * 100),
                   "max_motion_px": float(np.abs(fl).max())}
    chain = f0.copy()
    psnr = []
    for i in range(1, len(frames)):
        chain = warp(chain, back_flow(frames[i], frames[i - 1]))
        mse = float(np.mean((chain.astype(np.float64) - frames[i].astype(np.float64)) ** 2))
        psnr.append(10 * math.log10(255 ** 2 / max(mse, 1e-9)))
    Image.fromarray(chain).save(vd / "flow_chain_open.png")
    Image.fromarray(frames[-1]).save(vd / "flow_chain_true.png")
    out["flow"]["chain_open_psnr"] = psnr
    print("[neural] video flow", json.dumps({k_: v for k_, v in out["flow"].items() if k_ != "arrows"}), flush=True)


def _video_net_pass(model, frames, fa, out, vd):
    """The real OmniVideo network on real frames at the production encode size: its quantized motion field, its
    motion-compensated prediction, one coded P-frame vs one neural keyframe, and open- vs closed-loop chains."""
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from omnicodec.codecs.image_photo import encode_photo_image
    from omnicodec.metrics import compute_psnr
    from omnicodec.neural.video_n1 import MAX_SYM, warp_frame_or_feat

    H0, W0 = frames[0].shape[:2]
    ew = 640
    eh = (int(round(H0 * ew / W0)) // 16) * 16
    small = [cv2.resize(f, (ew, eh), interpolation=cv2.INTER_AREA) for f in frames]
    dev = next(model.parameters()).device
    tt = lambda im: torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
    u8 = lambda t: (t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)

    def motion(cur, ref):
        """Decoded (quantized) backward flow in encode pixels, padded size, exactly what the decoder rebuilds."""
        cur_p, oh, ow = model._pad64(cur)
        ref_p, _, _ = model._pad64(ref)
        fl = model.mv_dec(torch.round(model.mv_enc(model.flow_est(cur_p, ref_p))).clamp(-MAX_SYM, MAX_SYM))
        if fl.shape[-2:] != ref_p.shape[-2:]:
            sh, sw = ref_p.shape[-2] / fl.shape[-2], ref_p.shape[-1] / fl.shape[-1]
            fl = F.interpolate(fl, size=ref_p.shape[-2:], mode="bilinear", align_corners=False)
            fl = torch.stack([fl[:, 0] * sw, fl[:, 1] * sh], 1)
        return fl, oh, ow

    with torch.no_grad():
        a, b = tt(small[0]), tt(small[1])
        fl, oh, ow = motion(b, a)
        pred = warp_frame_or_feat(model._pad64(a)[0], fl)[:, :, :oh, :ow]
        pb, x_hat, _ = model.compress_p_frame(b, a, None)
    pred_u8 = u8(pred)
    Image.fromarray(pred_u8).save(vd / "net_pred.png")
    Image.fromarray(small[0]).save(vd / "net_prev.png")
    Image.fromarray(small[1]).save(vd / "net_cur.png")
    res = np.abs(small[1].astype(np.float32) - pred_u8.astype(np.float32)).mean(2)
    raw = np.abs(small[1].astype(np.float32) - small[0].astype(np.float32)).mean(2)
    Image.fromarray(np.clip(res * 4, 0, 255).astype(np.uint8)).save(vd / "net_residual.png")
    Image.fromarray(np.clip(raw * 4, 0, 255).astype(np.uint8)).save(vd / "net_diff.png")
    ic, _ = encode_photo_image(Image.fromarray(small[1]), quality=50, enable_roi=False)
    flow = fl[0, :, :oh, :ow].cpu().numpy()                       # (2, eh, ew): for each pixel of b, where in a
    step, k = 32, 8
    sx = W0 / ew
    arrows = []
    for y in range(step // 2, eh, step):
        for x in range(step // 2, ew, step):
            dx = -float(flow[0, y - k:y + k, x - k:x + k].mean())   # forward motion a -> b
            dy = -float(flow[1, y - k:y + k, x - k:x + k].mean())
            arrows.append([x * sx, y * sx, dx * sx, dy * sx])
    out["net"] = {
        "enc_size": [ew, eh], "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "pframe_bytes": len(pb), "iframe_bytes": len(ic.to_bytes()),
        "pframe_psnr": compute_psnr(small[1], u8(x_hat)),
        "raw_diff_mean": float(raw.mean()), "residual_mean": float(res.mean()),
        "raw_lt4_pct": float(np.mean(raw < 4) * 100), "residual_lt4_pct": float(np.mean(res < 4) * 100),
        "max_motion_px": float(np.abs(flow).max() * sx), "arrows": arrows,
    }

    # Photocopies of photocopies: chain the motion alone (no correction) vs the real closed-loop codec.
    chain = {"open": [], "closed": [], "true": []}
    with torch.no_grad():
        opened = tt(small[0])
        closed, feat = tt(small[0]), None
        for i in range(1, len(small)):
            cur, prev = tt(small[i]), tt(small[i - 1])
            fl_i, oh_i, ow_i = motion(cur, prev)
            opened = warp_frame_or_feat(model._pad64(opened)[0], fl_i)[:, :, :oh_i, :ow_i]
            _, closed, feat = model.compress_p_frame(cur, closed, feat)
            chain["open"].append(compute_psnr(small[i], u8(opened)))
            chain["closed"].append(compute_psnr(small[i], u8(closed)))
        Image.fromarray(u8(opened)).save(vd / "chain_open.png")
        Image.fromarray(u8(closed)).save(vd / "chain_closed.png")
        Image.fromarray(small[-1]).save(vd / "chain_true.png")
    out["chain"] = {"n": len(small) - 1, "open_psnr": chain["open"], "closed_psnr": chain["closed"]}
    print("[neural] video net", json.dumps({k: v for k, v in out["net"].items() if k != "arrows"}),
          json.dumps(out["chain"]), flush=True)


def neural_video():
    """Chapter 4 on CC0 footage (VW T2 on a causeway): frame difference, the real OmniVideo network's motion field,
    prediction, residual and drift, then .omni (shipping pipeline and pure-neural path) vs H.264 / H.265."""
    import numpy as np
    from PIL import Image
    from omnicodec.codecs.video import _get_video_n1_model
    from omnicodec.engine import compress_file, decompress_file

    out = {}
    src = _src("video_vw")
    vd = NEU / "video"
    vd.mkdir(exist_ok=True)
    # reference: lossless decode for metrics
    ref = vd / "ref.mkv"
    run([FFMPEG, "-v", "error", "-y", "-i", src, "-c:v", "ffv1", "-an", ref])
    n_frames = int(subprocess.run([FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                                   "stream=nb_read_frames", "-of", "csv=p=0", str(ref)],
                                  capture_output=True, text=True).stdout.strip())
    out["frames"] = n_frames
    out["src_bytes"] = src.stat().st_size
    out["duration"] = ffprobe_duration(src)

    # --- two consecutive full-resolution frames (the van mid-way) + 16 more for the drift chain
    fa, n_chain = 120, 16
    _ff_frames(ref, list(range(fa, fa + n_chain + 1)), str(vd / "seq_%02d.png"))
    frames = [np.asarray(Image.open(vd / f"seq_{i + 1:02d}.png").convert("RGB")) for i in range(n_chain + 1)]
    Image.fromarray(frames[0]).save(vd / "pair_1.png")
    Image.fromarray(frames[1]).save(vd / "pair_2.png")
    g0 = frames[0].astype(np.float32).mean(2)
    g1 = frames[1].astype(np.float32).mean(2)
    diff = np.abs(g1 - g0)
    out["diff_lt4_pct"] = float(np.mean(diff < 4) * 100)
    out["diff_mean"] = float(diff.mean())
    Image.fromarray(np.clip(diff * 4, 0, 255).astype(np.uint8)).save(vd / "diff.png")
    out["pair_index"] = fa
    _video_flow_figures(frames, out, vd)
    _video_net_pass(_get_video_n1_model(), frames, fa, out, vd)

    # cv2 misreads this VP8 webm's frame rate (24000 fps), which the shipping AV1 path passes straight to
    # ffmpeg; both .omni paths therefore read a near-lossless x264 mezzanine of the same frames at 24000/1001.
    mezz = vd / "vw_mezz.mp4"
    run([FFMPEG, "-v", "error", "-y", "-i", ref, "-c:v", "libx264", "-crf", "8", "-preset", "slow",
         "-pix_fmt", "yuv420p", "-r", "24000/1001", "-an", mezz])

    # --- pure-neural OmniVideo path (I-frames: neural image codec, P-frames: the network above)
    n1_p = vd / "vw_n1.omni"
    t0 = time.time()
    r1 = compress_file(mezz, n1_p, quality=50, route_override="neural_n1")
    out["n1_enc_s"] = round(time.time() - t0, 1)
    out["n1_bytes"] = n1_p.stat().st_size
    out["n1_extra"] = {k: str(v)[:200] for k, v in (getattr(r1, "extra", None) or {}).items()}
    decompress_file(n1_p, vd / "vw_n1.mp4")
    out["n1_ssim"], out["n1_psnr"] = _ssim_psnr(ref, vd / "vw_n1.mp4")

    # --- shipping .omni encode of the clip + baselines (audit settings: H.264 CRF 23, H.265 CRF 28)
    omni_p = vd / "vw.omni"
    t0 = time.time()
    r = compress_file(mezz, omni_p, quality=50)
    out["omni_enc_s"] = round(time.time() - t0, 1)
    out["omni_bytes"] = omni_p.stat().st_size
    out["extra"] = {k: str(v)[:200] for k, v in (getattr(r, "extra", None) or {}).items()}
    dec_p = vd / "vw_omni.mp4"
    decompress_file(omni_p, dec_p)
    out["omni_ssim"], out["omni_psnr"] = _ssim_psnr(ref, dec_p)
    for name, args in (("h264_crf23", ["-c:v", "libx264", "-crf", "23", "-preset", "medium"]),
                       ("h265_crf28", ["-c:v", "libx265", "-crf", "28", "-preset", "medium", "-x265-params", "log-level=error"])):
        pth = vd / f"{name}.mp4"
        run([FFMPEG, "-v", "error", "-y", "-i", ref, *args, "-pix_fmt", "yuv420p", "-an", pth])
        out[f"{name}_bytes"] = pth.stat().st_size
        out[f"{name}_ssim"], out[f"{name}_psnr"] = _ssim_psnr(ref, pth)
    # H.264 squeezed to the .omni size (two-pass ABR) for the one-to-one frame comparison
    kbps = max(20, int(out["omni_bytes"] * 8 / out["duration"] / 1000))
    h264m = vd / "h264_matched.mp4"
    for ps in (1, 2):
        run([FFMPEG, "-v", "error", "-y", "-i", ref, "-c:v", "libx264", "-b:v", f"{kbps}k", "-preset", "medium",
             "-pass", str(ps), "-passlogfile", str(vd / "x264pass"), "-pix_fmt", "yuv420p", "-an",
             *(["-f", "mp4", "/dev/null"] if ps == 1 else [str(h264m)])])
    out["h264_matched_bytes"] = h264m.stat().st_size
    out["h264_matched_ssim"], out["h264_matched_psnr"] = _ssim_psnr(ref, h264m)
    cmp_i = 150
    out["cmp_index"] = cmp_i
    _ff_frames(ref, [cmp_i], str(vd / "cmp_ref_%d.png"))
    _ff_frames(dec_p, [cmp_i], str(vd / "cmp_omni_%d.png"))
    _ff_frames(h264m, [cmp_i], str(vd / "cmp_h264_%d.png"))
    _ff_frames(vd / "h265_crf28.mp4", [cmp_i], str(vd / "cmp_h265_%d.png"))
    _ff_frames(vd / "vw_n1.mp4", [cmp_i], str(vd / "cmp_n1_%d.png"))
    dump_json(NEU / "video.json", out)
    print("[neural] video", json.dumps({k: v for k, v in out.items() if k not in ("net", "extra", "n1_extra")}),
          out["extra"].get("model_id", ""), out["n1_extra"].get("router_reason", ""), flush=True)
    return out


def stage_neural_inner(parts):
    _neural_setup()
    if "photo" in parts:
        neural_photo()
    if "desync" in parts:
        neural_desync()
    if "audio" in parts:
        neural_audio()
    if "video" in parts:
        neural_video()


def stage_neural(parts):
    """Re-exec this file with the repo .venv (torch + omnicodec), keeping the explainer venv torch-free."""
    run([REPO_PY, Path(__file__).resolve(), "--stage", "neural-inner", "--parts", *parts], cwd=REPO)



# =====================================================================================================
# NARRATION -- one entry per sentence: (key, text[, extra pause after]).  Every animation is keyed to these
# sentences and to individual spoken words (edge-tts word boundaries), so picture and voice stay locked.
# =====================================================================================================
INTRO_DUR = 2.4                    # chapter card before the first sentence
SENT_GAP = 0.42                    # breath between sentences
CLIP_LEAD, CLIP_TAIL = 0.35, 0.6   # silence around the chapter-3 listening clip
TAIL_PAD = {1: 1.6, 2: 1.6, 3: 1.6, 4: 1.6, 5: 6.0}
CH1_ROW = (217, 41, 41)            # latent channel, row, first column of the six real integers in chapter 1
SCN = WORK / "scene"               # display-ready PNGs (1:1 at 1080p)
PX = 135.0                         # 1080p pixels per Manim unit

CHAPTERS = {
    1: {"title": "Compression is prediction", "accent": SKY, "lines": [
        ("png", "This photo is two megabytes, saved as a lossless PNG."),
        ("omni", "As dot omni, it's seventeen kilobytes: a hundred and twenty-two times smaller. "
                 "Side by side, they look the same."),
        ("where", "So where did ninety-nine percent of the bytes go?", 0.8),
        ("ints", "First, a network turns the image into small whole numbers. Here are six of them: "
                 "five patches of sky, then the balloon's edge."),
        ("blind", "Stored blindly, each could be any of five hundred and eleven values. Nine bits apiece."),
        ("bet", "But a second network has seen a rough sketch of the image, and it places bets. "
                "On the first number: ninety-four percent on zero."),
        ("ruler", "Think of the file as a ruler. Each bet splits the ruler, and the true value keeps its slice. "
                  "Zero keeps ninety-four percent, so the ruler barely shrinks."),
        ("four", "Four more patches of sky, four more good bets."),
        ("edge", "Then the edge. The true value, a two, got less than one percent, "
                 "and the ruler collapses to a sliver.", 0.4),
        ("cost", "That's arithmetic coding. A slice of width p costs minus log two of p bits, "
                 "so this row costs about eight bits, not fifty-four."),
        ("exact", "And nothing is lost. The decoder makes the same bets, and reads back the same numbers."),
        ("idea", "That's the core of dot omni. Compression is prediction. "
                 "A better predictor never blurs a pixel; it just spends fewer bits.", 0.3),
    ]},
    2: {"title": "Images", "accent": SKY, "lines": [
        ("base", "So where do those numbers come from? Dot omni starts from Meta's open image model, M S I L L M."),
        ("enc", "Its encoder turns each sixteen-by-sixteen patch of pixels into two hundred and twenty integers."),
        ("dec", "Its decoder paints realistic texture back. JPEG, squeezed to the same size, breaks into blocks."),
        ("zoom", "Zoom into one channel. Stock M S I L L M bets on each square alone. It never looks next door."),
        ("stock", "This one: ninety-three percent on zero. It was a one. Five bits."),
        ("checker", "Our fix is a checkerboard. Decode the light squares first, then let a small network "
                    "read each dark square's four neighbors before it bets."),
        ("prior", "Mostly ones, so the bet shifts toward one. Three quarters of a bit."),
        ("lossless", "Same integers, same pixels, six percent smaller.", 0.4),
        ("joint", "Then we unfroze everything, and trained the encoder, the bets and the decoder together, "
                  "on photos, screenshots, documents and charts."),
        ("ui", "After one pass, screenshots already take almost fifteen percent fewer bits, "
               "at about the same quality."),
        ("guards", "A few things get exact, rule-based guards instead: QR codes, transparency, "
                   "pixel art and optical illusions."),
        ("payoff", "The payoff: to match dot omni's quality on this photo, AVIF needs ninety-nine kilobytes, "
                   "and JPEG about a hundred. Dot omni needs seventeen."),
    ]},
    3: {"title": "Audio", "accent": AMBER, "clip": NEU / "listen_orig.wav", "lines": [
        ("dac", "For sound, dot omni builds on D A C, the open Descript Audio Codec."),
        ("tokens", "Every eleven milliseconds of audio becomes a column of eighteen tokens: "
                   "coarse sound at the bottom, finer and finer detail above."),
        ("flat", "Each token is one of one thousand and twenty-four codes, so stock D A C spends a flat "
                 "ten bits on every one. Listen: quiet strings, then the full orchestra."),
        ("clip", None),
        ("both", "Fifteen and a half kilobits per second, for both."),
        ("prior", "Our first predictor bets on each token from its neighbors in time, and from the coarser "
                  "layers below. It barely helps. D A C's codes look almost random."),
        ("joint", "So we let the code itself change. We trained D A C and the predictor together, "
                  "with file size in the loss."),
        ("breathe", "The encoder learns tokens the predictor can guess, and the bitrate starts to breathe "
                    "with the music."),
        ("half", "On held-out audio: six point four kilobits per second. Less than half.", 0.4),
        ("gate", "But clarity dropped by two point three decibels, so this version waits behind our quality "
                 "gate. Today's files use stock D A C, plus the predictor."),
    ]},
    4: {"title": "Video", "accent": VIOLET, "lines": [
        ("pair", "Neighboring video frames barely differ. Here are two in a row. Subtract one from the other."),
        ("still", "Eighty-five percent of the pixels hardly change. Nothing appeared. Things moved."),
        ("arrows", "So estimate the motion: one arrow per patch, showing where it went."),
        ("warp", "Slide the previous frame along the arrows, and you've predicted this one. "
                 "Only the residual is left, with eleven times less energy."),
        ("net", "OmniVideo learns this loop from scratch, in seven million weights. It codes the arrows, "
                "warps feature maps instead of pixels, and writes the residual with the same bets and ruler."),
        ("drift", "But predictions of predictions drift, like photocopies of photocopies.", 0.3),
        ("fix", "So it always predicts from what the decoder will actually see, restarts from a keyframe "
                "every sixteen frames, and trains across several frames at once."),
        ("status", "That network is still training. Shipping dot omni video uses an A V one stream, "
                   "stores static backgrounds once as a neural still, and adds our neural audio."),
        ("audit", "Across five everyday clips in our audit, that's one point nine times smaller than "
                  "H two sixty-five, at about the same S S I M."),
        ("fresh", "On this fresh clip, H two sixty-five is still slightly ahead. "
                  "Closing that gap is the network's job."),
    ]},
    5: {"title": "Made exact", "accent": SKY, "lines": [
        ("trap", "One last trap. The encoder and decoder must make exactly the same bets, often on different chips."),
        ("float", "But floating-point addition depends on order. Added in a row, these eight probabilities "
                  "sum to exactly one. Added as a tree, the way a GPU does, they fall one tiny step short."),
        ("test", "We computed this photo's bets on a CPU and on a GPU, encoded with one, and decoded with the other."),
        ("garbage", "Four thousand symbols in, the decoder took a wrong slice of the ruler, "
                    "and everything after turned to garbage.", 0.3),
        ("fix", "So dot omni computes its bets the same careful way everywhere, snaps them to a fixed grid, "
                "and turns them into whole-number counts that always sum to sixty-five thousand, "
                "five hundred and thirty-six."),
        ("ints", "Integers add up the same way on every chip."),
        ("table", "Here's where each part stands today, measured on an Apple M3."),
        ("idea", "Images, audio and video. One idea: compression is prediction, made exact."),
    ]},
}


def _norm_word(w: str) -> str:
    return "".join(c for c in w.lower() if c.isalnum())


def _pg(v: float, sigma: float, mu: float = 0.0) -> float:
    """P(integer v) under a discretized Gaussian -- the bet a hyperprior / context model places."""
    F = lambda t: 0.5 * (1.0 + math.erf((t - mu) / (sigma * math.sqrt(2.0))))
    return F(v + 0.5) - F(v - 0.5)


# =====================================================================================================
# STAGE: TTS  (sentence by sentence, with word timestamps)
# =====================================================================================================
def _trim_silence(x, thresh=0.004, head_s=0.05, tail_s=0.12):
    """Trim leading/trailing silence; returns (trimmed, index of the first kept sample)."""
    import numpy as np
    win = int(0.01 * SR)
    env = np.convolve(np.abs(x), np.ones(win) / win, mode="same")
    idx = np.where(env > thresh)[0]
    if len(idx) == 0:
        return x, 0
    a = max(0, idx[0] - int(head_s * SR))
    b = min(len(x), idx[-1] + int(tail_s * SR))
    return x[a:b], a


def _tts_line(text: str, mp3: Path) -> list:
    """Synthesize one sentence to mp3; returns word boundaries [[word, t0, t1], ...] in seconds."""
    import edge_tts

    async def go():
        comm = edge_tts.Communicate(text, TTS_VOICE, rate=TTS_RATE, boundary="WordBoundary")
        words = []
        with open(mp3, "wb") as f:
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    f.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    words.append([chunk["text"], chunk["offset"] / 1e7, (chunk["offset"] + chunk["duration"]) / 1e7])
        return words

    last = None
    for attempt in range(6):
        try:
            return asyncio.run(go())
        except Exception as e:          # network hiccups
            last = e
            time.sleep(2.0 + 3.0 * attempt)
    raise RuntimeError(f"edge-tts failed for {text[:40]!r}: {last}")


def stage_tts(chapters, force=False):
    import numpy as np
    import soundfile as sf

    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    meta_p = WORK / "voice.json"
    meta = load_json(meta_p) if meta_p.exists() else {}
    for ch in chapters:
        info = CHAPTERS[ch]
        segs, lines, clips, n_s, prev_pause = [], [], [], 0, 0.0
        for i, entry in enumerate(info["lines"]):
            key, text = entry[0], entry[1]
            if i:
                gap = np.zeros(int(round((SENT_GAP + prev_pause) * SR)), np.float32)
                segs.append(gap)
                n_s += len(gap)
            prev_pause = entry[2] if len(entry) > 2 else 0.0
            t = n_s / SR
            if text is None:            # listening slot: silence in the voice track, the clip is mixed in later
                d = sf.info(str(info["clip"])).duration
                clips.append({"key": key, "path": str(info["clip"]), "start": round(t + CLIP_LEAD, 4), "dur": round(d, 4)})
                lines.append({"key": key, "text": "", "start": round(t + CLIP_LEAD, 4),
                              "end": round(t + CLIP_LEAD + d, 4), "words": []})
                seg = np.zeros(int(round((CLIP_LEAD + d + CLIP_TAIL) * SR)), np.float32)
                segs.append(seg)
                n_s += len(seg)
                continue
            mp3, wav, wj = (VOICE_DIR / f"ch{ch}_{key}.{e}" for e in ("mp3", "wav", "json"))
            old = load_json(wj) if wj.exists() else {}
            if force or not wav.exists() or old.get("text") != text or old.get("rate") != TTS_RATE:
                words = _tts_line(text, mp3)
                run([FFMPEG, "-y", "-loglevel", "error", "-i", mp3, "-ac", "1", "-ar", SR, wav])
                dump_json(wj, {"text": text, "voice": TTS_VOICE, "rate": TTS_RATE, "words": words})
            words = load_json(wj)["words"]
            x, sr = sf.read(str(wav), dtype="float32")
            assert sr == SR
            x, a = _trim_silence(x)
            lines.append({"key": key, "text": text, "start": round(t, 4), "end": round(t + len(x) / SR, 4),
                          "words": [[w, round(s - a / SR, 4), round(e - a / SR, 4)] for w, s, e in words]})
            segs.append(x.astype(np.float32))
            n_s += len(x)
        voice = np.concatenate(segs)
        active = voice[np.abs(voice) > 0.002]
        gain = min(0.145 / float(np.sqrt(np.mean(active ** 2))), 0.9 / float(np.max(np.abs(voice))))
        out_wav = VOICE_DIR / f"ch{ch}_voice.wav"
        sf.write(out_wav, (voice * gain).astype(np.float32), SR, subtype="FLOAT")
        speech = len(voice) / SR
        meta[str(ch)] = {"title": info["title"], "intro": INTRO_DUR, "lines": lines, "clips": clips,
                         "speech_dur": round(speech, 4), "tail": TAIL_PAD[ch],
                         "scene_dur": round(INTRO_DUR + speech + TAIL_PAD[ch], 4), "wav": str(out_wav)}
        print(f"[tts] ch{ch}: {len(lines)} lines, speech {speech:.1f}s -> scene {meta[str(ch)]['scene_dur']:.1f}s", flush=True)
    dump_json(meta_p, meta)
    total = sum(m["scene_dur"] for m in meta.values())
    print(f"[tts] total runtime {total:.1f}s ({total / 60:.2f} min)", flush=True)
    with open(WORK / "voice_words.txt", "w") as f:      # handy when keying animations to words
        for ch, m in sorted(meta.items()):
            for ln in m["lines"]:
                f.write(f"ch{ch} {ln['key']:9s} {ln['start']:7.2f}-{ln['end']:7.2f}  " +
                        " ".join(f"{w}@{s:.2f}" for w, s, _ in ln["words"]) + "\n")
    return meta


# =====================================================================================================
# STAGE: PREP  (display-ready crops / zooms, sized for 1:1 pixels at 1080p)
# =====================================================================================================
def stage_prep():
    import numpy as np
    from PIL import Image

    SCN.mkdir(parents=True, exist_ok=True)
    px = lambda u: int(round(u * PX))

    def fit(im, w=None, h=None):
        W, H = im.size
        w = w if w is not None else round(W * h / H)
        h = h if h is not None else round(H * w / W)
        return im.resize((int(w), int(h)), Image.LANCZOS)

    rgb = lambda p: Image.open(p).convert("RGB")
    orig, omni = rgb(NEU / "photo_orig.png"), rgb(NEU / "photo_omni.png")
    fit(orig, h=px(4.6)).save(SCN / "photo_orig_hero.png")
    fit(omni, h=px(4.6)).save(SCN / "photo_omni_hero.png")
    fit(orig, h=px(2.9)).save(SCN / "photo_small.png")
    _, y, x = CH1_ROW
    for k in range(6):                                  # the six 16x16 patches behind chapter 1's integers
        orig.crop((16 * (x + k), 16 * y, 16 * (x + k + 1), 16 * (y + 1))).resize((160, 160), Image.NEAREST) \
            .save(SCN / f"ch1_tile_{k}.png")
    lat = np.load(NEU / "photo_latent_channels.npy")    # 4 strongest latent channels -> diverging heat maps
    base, pos, neg = (np.array(c, float) for c in ((20, 25, 37), (245, 183, 79), (167, 139, 250)))
    for i, a in enumerate(lat):
        v = np.clip(a / (np.percentile(np.abs(a), 99.5) + 1e-6), -1, 1)[..., None]
        img = np.where(v >= 0, base + (pos - base) * np.abs(v) ** 0.7, base + (neg - base) * np.abs(v) ** 0.7)
        Image.fromarray(img.astype(np.uint8)).resize((a.shape[1] * 3, a.shape[0] * 3), Image.NEAREST) \
            .save(SCN / f"latent_{i}.png")
    for name in ("omni", "jpeg"):                       # matched-bytes crops, 2x nearest zoom
        rgb(NEU / f"photo_{name}.png").crop((760, 600, 1060, 850)).resize((600, 500), Image.NEAREST) \
            .save(SCN / f"crop_{name}.png")
    vd = NEU / "video"
    fit(rgb(vd / "pair_1.png"), w=px(4.0)).save(SCN / "pair_1.png")
    fit(rgb(vd / "pair_2.png"), w=px(4.0)).save(SCN / "pair_2.png")
    fit(rgb(vd / "pair_2.png"), w=px(9.4)).save(SCN / "frame_big.png")
    fit(rgb(vd / "diff.png"), w=px(5.4)).save(SCN / "diff.png")
    for name in ("flow_pred", "flow_residual", "flow_chain_open", "flow_chain_true"):
        fit(rgb(vd / f"{name}.png"), w=px(5.6)).save(SCN / f"{name}.png")
    for name in ("ref", "omni", "h265"):                # true 1:1 crops of frame 150
        rgb(vd / f"cmp_{name}_1.png").crop((720, 690, 1200, 1050)).save(SCN / f"cmp_{name}.png")
    for name in ("desync_ok", "desync_bad"):
        fit(rgb(NEU / f"{name}.png"), h=px(3.3)).save(SCN / f"{name}.png")
    print(f"[prep] wrote {len(list(SCN.glob('*.png')))} display images -> {SCN}", flush=True)



# =====================================================================================================
# MANIM SCENES  (only the explainer venv has Manim; the neural stage re-execs without it)
# =====================================================================================================
try:
    import manim as _manim  # noqa: F401
    HAVE_MANIM = True
except ImportError:
    HAVE_MANIM = False

if HAVE_MANIM:
    import numpy as np
    from manim import *  # noqa: F401,F403
    from manim.mobject.types.image_mobject import AbstractImageMobject

    config.background_color = BG
    TEXT_TYPES = (Text, MarkupText, MathTex, Tex, SingleStringMathTex, DecimalNumber, Integer, Paragraph)

    def T(s, size=30, color=IVORY, weight=NORMAL):
        return Text(s, font=SANS, font_size=size, color=color, weight=weight)

    def Mo(s, size=24, color=MUTED):
        return Text(s, font=MONO, font_size=size, color=color)

    def Mx(s, size=48, color=IVORY):
        return MathTex(s, font_size=size, color=color)

    def Pic(name, height=None, width=None, nearest=False):
        m = ImageMobject(str(SCN / name))            # default scale: 1 image pixel = 1 screen pixel at 1080p
        if nearest:
            m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        if height is not None:
            m.scale_to_fit_height(height)
        elif width is not None:
            m.scale_to_fit_width(width)
        return m

    def sv(v) -> str:
        return str(int(v)).replace("-", "−")

    def _opacity(m) -> float:
        best = 0.0
        for sm in m.family_members_with_points():
            if isinstance(sm, AbstractImageMobject):
                pa = sm.get_pixel_array()
                best = max(best, float(pa[..., 3].max()) / 255.0 if pa.shape[-1] == 4 else 1.0)
            elif isinstance(sm, VMobject):
                o = sm.get_fill_opacity()
                if sm.get_stroke_width() > 0:
                    o = max(o, sm.get_stroke_opacity())
                best = max(best, float(o))
        return best

    def _desc(m) -> str:
        s = getattr(m, "text", None) or getattr(m, "tex_string", None) or ""
        return f"{type(m).__name__}({str(s)[:44]!r})"

    def _box(m):
        return m.get_left()[0], m.get_right()[0], m.get_bottom()[1], m.get_top()[1]

    def chip(label, size=26, color=MUTED, pad=0.28):
        t = T(label, size, IVORY)
        r = RoundedRectangle(corner_radius=0.14, width=t.width + 2 * pad, height=t.height + 2 * pad * 0.8,
                             stroke_color=color, stroke_width=2, fill_color=color, fill_opacity=0.10)
        return VGroup(r, t.move_to(r))

    def mini_ruler(width=2.2, h=0.34, probs=(0.07, 0.16, 0.54, 0.16, 0.07), keep=2):
        g, x = VGroup(), -width / 2
        for i, p in enumerate(probs):
            w = width * p
            g.add(Rectangle(width=w, height=h, stroke_color=MUTED, stroke_width=1.2,
                            fill_color=SKY if i == keep else RULE, fill_opacity=0.9 if i == keep else 1.0)
                  .move_to([x + w / 2, 0, 0]))
            x += w
        return g

    def loop_diagram(names, colors, loss_tex, y=0.95):
        """encoder -> bets -> decoder, trained as one loop on L = D + lambda R (shared by chapters 2 and 3)."""
        boxes, labels = VGroup(), VGroup()
        for x, nm, col in zip((-3.7, 0.0, 3.7), names, colors):
            b = RoundedRectangle(corner_radius=0.14, width=2.8, height=1.1, stroke_color=col, stroke_width=2.5,
                                 fill_color=col, fill_opacity=0.10).move_to([x, y, 0])
            boxes.add(b)
            labels.add(T(nm, 26, IVORY).move_to(b))
        arrows = VGroup(*[Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), buff=0.08, color=MUTED, stroke_width=3,
                                tip_length=0.16, max_tip_length_to_length_ratio=0.4) for i in range(2)])
        back = CurvedArrow(boxes[2].get_bottom() + DOWN * 0.08, boxes[0].get_bottom() + DOWN * 0.08,
                           angle=-1.0, color=AMBER, stroke_width=3, tip_length=0.18)
        loss = Mx(loss_tex, 46, AMBER).move_to([0, y - 2.05, 0])
        return boxes, labels, arrows, back, loss

    def chip_icon(label, w=2.3, h=1.5, pins=6):
        body = RoundedRectangle(corner_radius=0.14, width=w, height=h, stroke_color=MUTED, stroke_width=2.5,
                                fill_color=RULE, fill_opacity=1)
        legs = VGroup()
        for i in range(pins):
            x = -w / 2 + w * (i + 0.5) / pins
            legs.add(Line([x, h / 2, 0], [x, h / 2 + 0.18, 0], color=FAINT, stroke_width=3),
                     Line([x, -h / 2, 0], [x, -h / 2 - 0.18, 0], color=FAINT, stroke_width=3))
        return VGroup(legs, body, T(label, 32, IVORY, MEDIUM))

    class Base(Scene):
        CH = 0

        def setup(self):
            meta = load_json(WORK / "voice.json")[str(self.CH)]
            self.meta, self.intro_dur = meta, meta["intro"]
            self.L = {ln["key"]: ln for ln in meta["lines"]}
            self.info = CHAPTERS[self.CH]
            self.cues, self.late, self.n_checks, self.n_frames = [], [], 0, 0
            self.header = None

        # ---------------------------------------------------------------- timing (voice-locked)
        def now(self) -> float:
            return float(self.renderer.time)

        def t_of(self, key, word=None, frac=0.0, nth=1) -> float:
            ln = self.L[key]
            if word is None:
                return self.intro_dur + ln["start"] + frac * (ln["end"] - ln["start"])
            w0 = _norm_word(word)
            hits = [w for w in ln["words"] if _norm_word(w[0]) == w0] or \
                   [w for w in ln["words"] if _norm_word(w[0]).startswith(w0)]
            if not hits:
                raise KeyError(f"Chapter{self.CH}: {word!r} not spoken in {key!r}: {[w[0] for w in ln['words']]}")
            return self.intro_dur + ln["start"] + hits[min(nth, len(hits)) - 1][1]

        def wait_to(self, t: float, key=None, word=None):
            rem = t - self.now()
            if rem > 0.5 / FPS:
                self.wait(rem)
            elif rem < -1.5 / FPS and key is not None:
                self.late.append([key, word, round(-rem, 3)])

        def at(self, key, word=None, frac=0.0, nth=1, lead=0.0):
            """Key beat: assert the layout, then hold until the narration reaches this sentence / word."""
            self.check_layout(f"{key}/{word or frac}")
            self.wait_to(self.t_of(key, word, frac, nth) - lead, key, word)

        def cue(self, kind, dt=0.0, **kw):
            self.cues.append({"t": round(self.now() + dt, 4), "kind": kind, **kw})

        def go(self, *anims, rt=0.8, sfx=None, **kw):
            if sfx:
                self.cue(sfx)
            self.play(*anims, run_time=rt, **kw)

        # ---------------------------------------------------------------- the layout guard
        def _scan(self, min_op, prune):
            vis, texts = [], []

            def visit(m):
                if getattr(m, "is_bg", False):
                    return
                if prune and m.has_points() or prune and m.submobjects:
                    l, r, b, t = _box(m)
                    if l >= -SAFE_X and r <= SAFE_X and b >= -SAFE_Y and t <= SAFE_Y and \
                            not any(isinstance(s, TEXT_TYPES) for s in m.get_family()):
                        return                           # whole subtree inside the safe area, no text in it
                if isinstance(m, TEXT_TYPES):
                    if _opacity(m) > min_op:
                        vis.append(m)
                        texts.append(m)
                    return
                if isinstance(m, AbstractImageMobject):
                    if _opacity(m) > min_op:
                        vis.append(m)
                    return
                if isinstance(m, VMobject) and m.has_points():
                    o = m.get_fill_opacity()
                    if m.get_stroke_width() > 0:
                        o = max(o, m.get_stroke_opacity())
                    if o > min_op:
                        vis.append(m)
                for s in m.submobjects:
                    visit(s)

            for m in self.mobjects:
                visit(m)
            return vis, texts

        def check_layout(self, tag="", strict=True):
            """Every visible non-background mobject inside x in [-6.55, 6.55], y in [-3.55, 3.55]; no two
            Text / MathTex bounding boxes overlap.  strict: at beats (any opacity); per frame: settled text."""
            vis, texts = self._scan(0.01 if strict else 0.05, prune=not strict)
            bad = []
            for m in vis:
                l, r, b, t = _box(m)
                if l < -SAFE_X - 1e-3 or r > SAFE_X + 1e-3 or b < -SAFE_Y - 1e-3 or t > SAFE_Y + 1e-3:
                    bad.append(f"OUTSIDE SAFE AREA {_desc(m)} x=[{l:.3f}, {r:.3f}] y=[{b:.3f}, {t:.3f}]")
            if not strict:
                texts = [m for m in texts if _opacity(m) >= 0.95]
            boxes = [(m, *_box(m)) for m in texts]
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, c = boxes[i], boxes[j]
                    ox = min(a[2], c[2]) - max(a[1], c[1])
                    oy = min(a[4], c[4]) - max(a[3], c[3])
                    if ox > 0.005 and oy > 0.005:
                        bad.append(f"TEXT OVERLAP {_desc(a[0])} x {_desc(c[0])} ({ox:.3f} x {oy:.3f})")
            if strict:
                self.n_checks += 1
            else:
                self.n_frames += 1
            if bad:
                raise AssertionError(f"check_layout failed: Chapter{self.CH} t={self.now():.2f}s [{tag}]\n  "
                                     + "\n  ".join(bad))

        def update_to_time(self, t):
            super().update_to_time(t)
            self.check_layout("frame", strict=False)     # every rendered animation frame

        # ---------------------------------------------------------------- recurring pieces
        def intro(self):
            k = Mo(f"CHAPTER {self.CH}", 24, self.info["accent"])
            ttl = T(self.info["title"], 60, IVORY, MEDIUM)
            card = VGroup(k, ttl).arrange(DOWN, buff=0.34).move_to(UP * 0.15)
            self.cue("chime")
            self.play(FadeIn(k, shift=DOWN * 0.1), FadeIn(ttl, shift=UP * 0.1), run_time=0.9)
            self.wait_to(self.intro_dur - 0.6)
            hdr = Mo(f"{self.CH}  {self.info['title']}", 22, FAINT)
            hdr.move_to([-SAFE_X + 0.25 + hdr.width / 2, SAFE_Y - 0.32, 0])
            self.play(FadeOut(card), FadeIn(hdr), run_time=0.5)
            self.header = hdr

        def clear(self, *keep, rt=0.45, sfx="swoosh"):
            ids = {id(m) for m in keep} | {id(self.header)}
            mobs = [m for m in self.mobjects if id(m) not in ids]
            if mobs:
                self.go(*[FadeOut(m) for m in mobs], rt=rt, sfx=sfx)

        def finish(self):
            self.check_layout("final")
            self.wait_to(self.meta["scene_dur"])
            q = f"{config.pixel_height}p"
            over = round(self.now() - self.meta["scene_dur"], 3)
            rep = {"chapter": self.CH, "quality": q, "passed": True, "beat_checks": self.n_checks,
                   "frame_checks": self.n_frames, "late_beats": self.late,
                   "max_late_s": max([x[2] for x in self.late], default=0.0), "overrun_s": max(0.0, over),
                   "duration_s": round(self.now(), 3)}
            dump_json(WORK / f"layout_ch{self.CH}_{q}.json", rep)
            dump_json(WORK / f"cues_ch{self.CH}.json", self.cues)
            print(f"[layout] Chapter{self.CH} {q}: PASS  beats={self.n_checks} frames={self.n_frames} "
                  f"late={len(self.late)} (max {rep['max_late_s']:.2f}s) overrun={rep['overrun_s']:.2f}s", flush=True)

    # ------------------------------------------------------------------------------------------ chapter 1
    TX = [-3.875 + 1.55 * k for k in range(6)]       # six tiles / integers / bits, one column each
    TILE, TY, VY, BY = 160 / PX, 2.05, 0.95, 0.38
    CXS = [-2.7 + 0.9 * i for i in range(7)]          # bet chart, values -3..3
    CB, CHH = -2.75, 2.3                              # chart baseline, height of probability 1
    RX0, RX1, RY, RH = -5.2, 5.2, -1.15, 0.44         # the ruler

    class Chapter1(Base):
        CH = 1

        def bars(self, probs, hi=None, color=SKY):
            g = VGroup()
            for i, v in enumerate(range(-3, 4)):
                h = max(CHH * probs[v], 0.014)
                g.add(Rectangle(width=0.62, height=h, stroke_width=0, fill_color=color if v == hi else MUTED,
                                fill_opacity=0.95).move_to([CXS[i], CB + h / 2, 0]))
            return g

        def base_rect(self):
            return Rectangle(width=RX1 - RX0, height=RH, stroke_color=MUTED, stroke_width=1.2, fill_color=RULE,
                             fill_opacity=1).move_to([(RX0 + RX1) / 2, RY, 0])

        def split(self, probs):
            """The ruler cut into one slice per value, widths = the bets (values beyond +-3 are < 1e-6 wide)."""
            tot = sum(probs.values())
            x, sl, labs = RX0, {}, VGroup()
            for v in range(-3, 4):
                w = (RX1 - RX0) * probs[v] / tot
                sl[v] = Rectangle(width=max(w, 0.006), height=RH, stroke_color=MUTED, stroke_width=1.0,
                                  fill_color=RULE, fill_opacity=1).move_to([x + w / 2, RY, 0])
                if w > 0.6:
                    labs.add(Mo(sv(v), 22, MUTED).move_to([x + w / 2, RY - 0.5, 0]))
                x += w
            return sl, labs

        def zoom(self, sl, labs, keep, rt=0.45, extra=()):
            """The true value's slice becomes the whole ruler: the cost of this number is -log2(its width)."""
            others = [r for v, r in sl.items() if v != keep]
            self.play(Transform(sl[keep], self.base_rect()), *[FadeOut(r) for r in others], FadeOut(labs),
                      *extra, run_time=rt)
            return sl[keep]

        def counter(self, total, color=AMBER):
            return Mo(f"so far: {total:.2f} bits", 26, color).move_to([0, -2.45, 0])

        def construct(self):
            P = load_json(NEU / "photo.json")
            rh = np.load(NEU / "photo_rhat.npy")
            sg = np.load(NEU / "photo_sigma_base_full.npy")
            c, y, x = CH1_ROW
            vals = [int(v) for v in rh[c, y, x:x + 6]]
            probs = [{v: _pg(v, float(s)) for v in range(-3, 4)} for s in sg[c, y, x:x + 6]]
            bits = [-math.log2(probs[k][vals[k]]) for k in range(6)]
            self.intro()

            # -- the puzzle --------------------------------------------------------------------------
            self.at("png")
            hero = Pic("photo_orig_hero.png").move_to([0, 0.4, 0])
            l_png = Mo(f"PNG  ·  {P['png_bytes'] / 1e6:.2f} MB", 28, IVORY).next_to(hero, DOWN, buff=0.3)
            self.go(FadeIn(hero), FadeIn(l_png, shift=UP * 0.1), rt=1.0, sfx="pop")
            self.at("omni", "omni")
            self.go(hero.animate.scale_to_fit_height(3.6).move_to([-3.1, 0.5, 0]),
                    l_png.animate.move_to([-3.1, -1.62, 0]), rt=0.8)
            dec = Pic("photo_omni_hero.png", height=3.6).move_to([3.1, 0.5, 0])
            l_omni = Mo(f".omni  ·  {P['omni_bytes'] / 1e3:.1f} KB", 28, SKY).move_to([3.1, -1.62, 0])
            self.go(FadeIn(dec, shift=LEFT * 0.2), FadeIn(l_omni), rt=0.7, sfx="pop")
            self.at("omni", "hundred")
            ratio = T(f"{P['ratio_vs_png']:.0f}× smaller", 44, AMBER, MEDIUM).move_to([0, -2.72, 0])
            self.go(FadeIn(ratio, scale=0.92), rt=0.6, sfx="chime")

            self.at("where")
            self.clear()
            q = T("Where did 99% of the bytes go?", 44).move_to([0, 2.2, 0])
            bw = 10.4
            b_png = Rectangle(width=bw, height=0.5, stroke_width=0, fill_color=MUTED, fill_opacity=0.5)
            b_png.move_to([0, 0.3, 0])
            b_omni = Rectangle(width=bw * P["omni_bytes"] / P["png_bytes"], height=0.5, stroke_width=0,
                               fill_color=SKY, fill_opacity=1)
            b_omni.move_to([-bw / 2 + b_omni.width / 2, -1.05, 0])
            t_png = Mo(f"PNG  {P['png_bytes'] / 1e3:,.0f} KB", 24, IVORY).next_to(b_png, UP, buff=0.2).align_to(b_png, LEFT)
            t_omni = Mo(f".omni  {P['omni_bytes'] / 1e3:.0f} KB  ({100 * P['omni_bytes'] / P['png_bytes']:.1f}%)",
                        24, SKY).next_to(b_omni, RIGHT, buff=0.25)
            self.go(FadeIn(q, shift=DOWN * 0.1), rt=0.6)
            self.go(GrowFromEdge(b_png, LEFT), FadeIn(t_png), rt=0.7, sfx="bar")
            self.go(GrowFromEdge(b_omni, LEFT), FadeIn(t_omni), rt=0.5, sfx="pop")

            # -- six real integers from the real latent -------------------------------------------------
            self.at("ints")
            self.clear()
            ph = Pic("photo_orig_hero.png", height=4.4).move_to([0, -0.1, 0])
            s = ph.width / P["w"]
            px0, py0 = ph.get_left()[0] + 16 * x * s, ph.get_top()[1] - 16 * y * s
            box = Rectangle(width=96 * s, height=16 * s, stroke_color=AMBER, stroke_width=3)
            box.move_to([px0 + 48 * s, py0 - 8 * s, 0])
            self.go(FadeIn(ph), rt=0.7)
            self.at("ints", "Here")
            self.go(Create(box), rt=0.4, sfx="tick")
            tiles = [Pic(f"ch1_tile_{k}.png", nearest=True) for k in range(6)]
            for k, tl in enumerate(tiles):
                tl.scale_to_fit_width(16 * s).move_to([px0 + (16 * k + 8) * s, py0 - 8 * s, 0])
            self.add(*tiles)
            self.go(FadeOut(ph), FadeOut(box),
                    *[tl.animate.scale_to_fit_width(TILE).move_to([TX[k], TY, 0]) for k, tl in enumerate(tiles)],
                    rt=1.2, sfx="swoosh")
            ints = [Mo(sv(v), 36, IVORY).move_to([TX[k], VY, 0]) for k, v in enumerate(vals)]
            lab_v = Mo("value", 20, FAINT).move_to([-5.3, VY, 0])
            self.go(FadeIn(lab_v), LaggedStart(*[FadeIn(m, shift=DOWN * 0.1) for m in ints], lag_ratio=0.12),
                    rt=0.8, sfx="tick")

            self.at("blind")
            flat = self.bars({v: 1 / 511 for v in range(-3, 4)})
            vlabs = VGroup(*[Mo(sv(v), 22, FAINT).move_to([CXS[i], CB - 0.3, 0]) for i, v in enumerate(range(-3, 4))])
            dots = VGroup(Mo("…", 22, FAINT).move_to([CXS[0] - 0.85, CB - 0.3, 0]),
                          Mo("…", 22, FAINT).move_to([CXS[-1] + 0.85, CB - 0.3, 0]))
            cap = Mo("every value equally likely: 1 in 511", 22, MUTED).move_to([0, -1.55, 0])
            self.go(FadeIn(flat), FadeIn(vlabs), FadeIn(dots), FadeIn(cap), rt=0.7, sfx="tick")
            self.at("blind", "Nine")
            lab_b = Mo("bits", 20, FAINT).move_to([-5.3, BY, 0])
            nine = [Mo("9", 26, AMBER).move_to([TX[k], BY, 0]) for k in range(6)]
            self.go(FadeIn(lab_b), LaggedStart(*[FadeIn(m) for m in nine], lag_ratio=0.1), rt=0.8, sfx="tick")

            # -- a bet, then the ruler ------------------------------------------------------------------
            self.at("bet", "bets")
            spike = self.bars(probs[0], hi=0)
            self.go(FadeOut(cap), *[Transform(flat[i], spike[i]) for i in range(7)], rt=0.8, sfx="draw")
            self.at("bet", "first")
            focus = Square(side_length=TILE + 0.14, stroke_color=AMBER, stroke_width=3).move_to([TX[0], TY, 0])
            self.go(Create(focus), rt=0.4, sfx="tick")
            self.at("bet", "ninety")
            pct = Mo(f"{100 * probs[0][0]:.0f}%", 26, SKY).next_to(flat[3], UP, buff=0.15)
            self.go(FadeIn(pct, shift=UP * 0.1), rt=0.4, sfx="pop")

            self.at("ruler", "ruler")
            sl, labs = self.split(probs[0])
            self.go(*[Transform(flat[i], sl[v]) for i, v in enumerate(range(-3, 4))],
                    FadeOut(vlabs), FadeOut(dots), FadeOut(pct), rt=1.0, sfx="swoosh")
            self.remove(flat)
            self.add(*sl.values())
            self.go(FadeIn(labs), rt=0.3)
            self.at("ruler", "keeps")
            self.go(sl[0].animate.set_fill(SKY, 0.9), rt=0.4, sfx="pop")
            self.at("ruler", "barely")
            nb = [None] * 6
            nb[0] = Mo(f"{bits[0]:.2f}", 26, AMBER).move_to([TX[0], BY, 0])
            cnt = self.counter(bits[0])
            rbase = self.zoom(sl, labs, 0, rt=0.6, extra=[FadeOut(nine[0]), FadeIn(nb[0]), FadeIn(cnt)])

            self.at("four")
            for k in range(1, 5):
                self.go(focus.animate.move_to([TX[k], TY, 0]), rt=0.2)
                sl, labs = self.split(probs[k])
                sl[vals[k]].set_fill(SKY, 0.9)
                self.go(*[FadeIn(r) for r in sl.values()], FadeIn(labs), rt=0.25, sfx="tick")
                self.remove(rbase)
                nb[k] = Mo(f"{bits[k]:.2f}", 26, AMBER).move_to([TX[k], BY, 0])
                new_cnt = self.counter(sum(bits[:k + 1]))
                rbase = self.zoom(sl, labs, vals[k], rt=0.35,
                                  extra=[FadeOut(nine[k]), FadeIn(nb[k]), FadeOut(cnt), FadeIn(new_cnt)])
                cnt = new_cnt

            self.at("edge", "edge")
            self.go(focus.animate.move_to([TX[5], TY, 0]), rt=0.3, sfx="tick")
            sl, labs = self.split(probs[5])
            self.go(*[FadeIn(r) for r in sl.values()], FadeIn(labs), rt=0.4)
            self.remove(rbase)
            self.at("edge", "two")
            tip = sl[vals[5]].get_top()
            ptr = Arrow(tip + UP * 0.75, tip + UP * 0.06, buff=0, color=ROSE, stroke_width=3, tip_length=0.14)
            plab = Mo(f"{100 * probs[5][vals[5]]:.2f}%", 22, ROSE).next_to(ptr, UP, buff=0.1)
            self.go(sl[vals[5]].animate.set_fill(ROSE, 1.0), GrowArrow(ptr), FadeIn(plab), rt=0.5, sfx="pop")
            self.at("edge", "collapses")
            nb[5] = Mo(f"{bits[5]:.2f}", 26, ROSE).move_to([TX[5], BY, 0])
            new_cnt = self.counter(sum(bits))
            rbase = self.zoom(sl, labs, vals[5], rt=1.0, extra=[FadeOut(nine[5]), FadeIn(nb[5]), FadeOut(ptr),
                                                                FadeOut(plab), FadeOut(cnt), FadeIn(new_cnt)])
            cnt = new_cnt

            # -- name it, then the one formula ---------------------------------------------------------
            self.at("cost")
            self.go(FadeOut(rbase), FadeOut(cnt), FadeOut(focus), rt=0.4)
            name = T("Arithmetic coding", 40, IVORY, MEDIUM).move_to([0, -0.85, 0])
            self.go(FadeIn(name, shift=UP * 0.1), rt=0.6, sfx="pop")
            self.at("cost", "slice")
            f = Mx(r"\text{bits} = -\log_2 p", 54).move_to([0, -1.9, 0])
            self.go(Write(f), rt=1.0, sfx="draw")
            self.at("cost", "eight")
            tot = Mo(f"this row: {sum(bits):.1f} bits     blind: {6 * 9} bits", 28, AMBER).move_to([0, -2.95, 0])
            self.go(FadeIn(tot), rt=0.5, sfx="chime")

            self.at("exact")
            self.go(FadeOut(name), FadeOut(f), FadeOut(tot), rt=0.4)
            self.at("exact", "decoder")
            dl = Mo("decoded", 20, FAINT).move_to([-5.3, -1.0, 0])
            dints = [Mo(sv(v), 36, SKY).move_to([TX[k], -1.0, 0]) for k, v in enumerate(vals)]
            self.go(FadeIn(dl), LaggedStart(*[FadeIn(m, shift=DOWN * 0.15) for m in dints], lag_ratio=0.12),
                    rt=1.0, sfx="swoosh")
            self.at("exact", "reads")
            ok = T("identical  ✓", 30, SKY).move_to([0, -2.1, 0])
            self.go(FadeIn(ok, scale=0.9), rt=0.5, sfx="chime")

            self.at("idea")
            self.clear(rt=0.6)
            self.at("idea", "Compression")
            big = T("Compression = Prediction", 64, IVORY, MEDIUM).move_to([0, 0.45, 0])
            self.go(FadeIn(big, shift=UP * 0.15), rt=0.9, sfx="chime")
            self.at("idea", "predictor")
            self.go(FadeIn(Mx(r"\text{bits} = -\log_2 p", 48, SKY).move_to([0, -0.85, 0])), rt=0.6)
            self.finish()


    # ------------------------------------------------------------------------------------------ shared charts
    def hbar(name, w, label, color, y, x0, size=26, h=0.46):
        """One horizontal bar: name right-aligned left of x0, value label right of the bar."""
        bar = Rectangle(width=max(w, 0.02), height=h, stroke_width=0, fill_color=color, fill_opacity=0.9)
        bar.move_to([x0 + bar.width / 2, y, 0])
        nm = T(name, size, IVORY).move_to([x0 - 0.3, y, 0], aligned_edge=RIGHT)
        val = Mo(label, size - 4, color).next_to(bar, RIGHT, buff=0.25)
        return nm, bar, val

    def show_bar(scene, row, rt=0.7, sfx="bar"):
        nm, bar, val = row
        scene.go(FadeIn(nm), GrowFromEdge(bar, LEFT), FadeIn(val, shift=RIGHT * 0.1), rt=rt, sfx=sfx)

    def wave_poly(wf, X0, X1, yc, amp, color=AMBER, op=0.8):
        c = lambda v: np.sign(v) * np.abs(v) ** 0.6           # gentle compression so the strings stay visible
        k = amp / float(np.max(np.abs(c(wf))))
        xs = np.linspace(X0, X1, len(wf))
        top = [[x, yc + k * c(v), 0] for x, v in zip(xs, wf[:, 1])]
        bot = [[x, yc + k * c(v), 0] for x, v in zip(xs[::-1], wf[::-1, 0])]
        return Polygon(*top, *bot, stroke_width=0, fill_color=color, fill_opacity=op)

    # ------------------------------------------------------------------------------------------ chapter 2
    GX, GY, GP = -2.85, 0.0, 0.68                       # 6x6 latent squares
    BX, BB, BH = [1.4 + k for k in range(4)], -1.7, 2.6  # bet chart for one square, values -1..2
    FEAT = (4, 1)                                        # the square narrated in chapter 2 (row, col)

    class Chapter2(Base):
        CH = 2

        def bets(self, mu, sigma, hi, color):
            g = VGroup()
            for k, v in enumerate(range(-1, 3)):
                h = max(BH * _pg(v, sigma, mu), 0.014)
                g.add(Rectangle(width=0.62, height=h, stroke_width=0, fill_color=color if v == hi else MUTED,
                                fill_opacity=0.95).move_to([BX[k], BB + h / 2, 0]))
            return g

        def construct(self):
            P = load_json(NEU / "photo.json")
            pa, lt, mq = P["patch"], P["latent"], P["matched_quality"]
            fi, fj = FEAT
            r_true = pa["r"][fi][fj]
            self.intro()

            # -- the base model -----------------------------------------------------------------------
            self.at("base", "Meta")
            name = T("MS-ILLM", 64, IVORY, MEDIUM).move_to([0, 0.55, 0])
            sub = Mo(f"Meta AI  ·  open weights  ·  {lt['params_msillm_M']:.1f} M weights", 24, MUTED)
            sub.move_to([0, -0.45, 0])
            self.go(FadeIn(name, shift=UP * 0.1), FadeIn(sub), rt=0.8, sfx="pop")

            self.at("enc")
            self.clear()
            img = Pic("photo_small.png").move_to([-4.15, 0.3, 0])
            enc = Polygon([-1.5, 1.5, 0], [0.3, 0.8, 0], [0.3, -0.2, 0], [-1.5, -0.9, 0], stroke_color=VIOLET,
                          stroke_width=2.5, fill_color=VIOLET, fill_opacity=0.12)
            enc_t = T("encoder", 24, IVORY).move_to(enc.get_center() + LEFT * 0.12)
            self.go(FadeIn(img), FadeIn(enc), FadeIn(enc_t), rt=0.7)
            self.at("enc", "patch")
            stack = Group(*[Pic(f"latent_{k}.png", nearest=True).move_to([3.3 + 0.18 * k, 0.05 + 0.18 * k, 0])
                            for k in range(3, -1, -1)])
            a1 = Arrow(img.get_right(), enc.get_left() + DOWN * 0.0, buff=0.08, color=MUTED, stroke_width=3,
                       tip_length=0.14)
            a2 = Arrow([0.3, 0.3, 0], [1.95, 0.3, 0], buff=0.08, color=MUTED, stroke_width=3, tip_length=0.14)
            self.go(GrowArrow(a1), GrowArrow(a2), LaggedStart(*[FadeIn(m) for m in stack], lag_ratio=0.25),
                    rt=1.0, sfx="swoosh")
            self.at("enc", "integers")
            lab = Mo("220 integers per 16 × 16 patch", 24, IVORY).move_to([3.0, -1.45, 0])
            self.go(FadeIn(lab, shift=UP * 0.1), rt=0.5, sfx="tick")

            self.at("dec", "decoder")
            self.clear()
            c_omni = Pic("crop_omni.png", nearest=True).move_to([-2.45, 0.4, 0])
            l_omni = Mo(f".omni  ·  {P['omni_bytes'] / 1e3:.1f} KB", 24, SKY).next_to(c_omni, DOWN, buff=0.25)
            self.go(FadeIn(c_omni), FadeIn(l_omni), rt=0.7, sfx="pop")
            self.at("dec", "JPEG")
            c_jpg = Pic("crop_jpeg.png", nearest=True).move_to([2.45, 0.4, 0])
            l_jpg = Mo(f"JPEG  ·  {P['matched_bytes']['JPEG']['bytes'] / 1e3:.1f} KB", 24, ROSE)
            l_jpg.next_to(c_jpg, DOWN, buff=0.25)
            self.go(FadeIn(c_jpg), FadeIn(l_jpg), rt=0.7, sfx="pop")
            self.at("dec", "blocks")
            note = Mo("same file size  ·  2× zoom", 20, FAINT).move_to([0, -2.75, 0])
            self.go(FadeIn(note), rt=0.4)

            # -- one channel, 6 x 6 squares: stock bets look at each square alone ---------------------------
            self.at("zoom")
            self.clear()
            cells, nums = VGroup(), VGroup()
            for i in range(6):
                for j in range(6):
                    c = Square(side_length=0.62, stroke_color=FAINT, stroke_width=1.5, fill_color=RULE, fill_opacity=1)
                    c.move_to([GX + (j - 2.5) * GP, GY - (i - 2.5) * GP, 0])
                    cells.add(c)
                    nums.add(Mo(sv(pa["r"][i][j]), 24, IVORY).move_to(c))
            cap = Mo(f"one latent channel  ·  6 × 6 squares", 22, MUTED).move_to([GX, 2.5, 0])
            self.go(FadeIn(cells), FadeIn(nums), FadeIn(cap), rt=0.9, sfx="swoosh")
            k0 = 6 * fi + fj
            feat = Square(side_length=0.7, stroke_color=AMBER, stroke_width=4).move_to(cells[k0])
            self.at("zoom", "alone")
            others = [m for k in range(36) if k != k0 for m in (cells[k], nums[k])]
            self.go(Create(feat), *[m.animate.set_opacity(0.18) for m in others], rt=0.7, sfx="tick")

            self.at("stock")
            sig0 = pa["base_sigma"][fi][fj]
            bars = self.bets(0.0, sig0, None, MUTED)
            vl = VGroup(*[Mo(sv(v), 22, FAINT).move_to([BX[k], BB - 0.3, 0]) for k, v in enumerate(range(-1, 3))])
            ttl = Mo("stock bet for this square", 22, MUTED).move_to([2.9, 1.75, 0])
            self.go(FadeIn(bars), FadeIn(vl), FadeIn(ttl), rt=0.7, sfx="draw")
            self.at("stock", "ninety")
            p0 = Mo(f"{100 * _pg(0, sig0):.0f}%", 24, MUTED).next_to(bars[1], UP, buff=0.12)
            self.go(FadeIn(p0, shift=UP * 0.1), rt=0.4, sfx="tick")
            self.at("stock", "was")
            self.go(bars[r_true + 1].animate.set_fill(ROSE, 1.0), nums[k0].animate.set_color(ROSE), rt=0.5, sfx="pop")
            self.at("stock", "Five")
            cost = Mo(f"{pa['bits_base'][fi][fj]:.1f} bits", 30, ROSE).move_to([2.9, -2.75, 0])
            self.go(FadeIn(cost, scale=0.9), rt=0.5, sfx="tick")

            # -- the checkerboard ---------------------------------------------------------------------------
            self.at("checker", "checkerboard")
            light = [6 * i + j for i in range(6) for j in range(6) if (i + j) % 2 == 0]
            dark = [k for k in range(36) if k not in light]
            self.go(*[cells[k].animate.set_opacity(1).set_fill(SKY, 0.32) for k in light],
                    *[nums[k].animate.set_opacity(1) for k in light],
                    *[cells[k].animate.set_opacity(1) for k in dark if k != k0],
                    *[nums[k].animate.set_opacity(0.22) for k in dark if k != k0], rt=0.9, sfx="swoosh")
            self.at("checker", "four")
            nbr = [6 * (fi - 1) + fj, 6 * (fi + 1) + fj, 6 * fi + fj - 1, 6 * fi + fj + 1]
            rings = VGroup(*[Square(side_length=0.66, stroke_color=SKY, stroke_width=4).move_to(cells[k]) for k in nbr])
            self.go(Create(rings), rt=0.6, sfx="tick")

            self.at("prior", "Mostly")
            self.go(*[Indicate(nums[k], color=SKY, scale_factor=1.25) for k in nbr], rt=0.8)
            self.at("prior", "shifts")
            mu, sg = pa["prior_mu"][fi][fj], pa["prior_sigma"][fi][fj]
            nb = self.bets(mu, sg, r_true, SKY)
            ttl2 = Mo("bet after reading the neighbors", 22, SKY).move_to(ttl)
            self.go(*[Transform(bars[k], nb[k]) for k in range(4)], FadeOut(p0), FadeOut(ttl), FadeIn(ttl2),
                    rt=0.9, sfx="draw")
            self.at("prior", "Three")
            cost2 = Mo(f"{pa['bits_prior'][fi][fj]:.2f} bits", 30, SKY).move_to(cost)
            self.go(FadeOut(cost), FadeIn(cost2), rt=0.5, sfx="chime")

            self.at("lossless")
            self.clear()
            x0, mx = -1.6, 5.0
            s_b, p_b = lt["stock_bytes"], lt["prior_bytes"]
            r1 = hbar("stock MS-ILLM", mx, f"{s_b:,} B", MUTED, 0.55, x0)
            r2 = hbar("+ checkerboard", mx * p_b / s_b, f"{p_b:,} B  −{lt['real_savings_pct']:.1f}%", SKY, -0.45, x0)
            t3 = Mo("this photo's integers, entropy-coded", 22, FAINT).move_to([0, 1.7, 0])
            self.go(FadeIn(t3), rt=0.4)
            show_bar(self, r1)
            self.at("lossless", "six")
            show_bar(self, r2, sfx="pop")
            foot = Mo(f"checkerboard prior  ·  {lt['params_prior_M']:.1f} M weights  ·  24 MB  ·  bit-exact", 20, FAINT)
            self.go(FadeIn(foot.move_to([0, -1.75, 0])), rt=0.4)

            # -- train it all together ----------------------------------------------------------------------
            self.at("joint", "unfroze")
            self.clear()
            boxes, labels, arrows, back, loss = loop_diagram(("encoder", "bets", "decoder"), (VIOLET, SKY, VIOLET),
                                                             r"\mathcal{L} = D + \lambda R")
            self.go(FadeIn(boxes), FadeIn(labels), rt=0.7, sfx="pop")
            self.at("joint", "together")
            self.go(*[GrowArrow(a) for a in arrows], Create(back), rt=0.8, sfx="draw")
            self.go(Write(loss), rt=0.7)
            lcap = Mo("quality loss + λ · file size", 22, MUTED).next_to(loss, DOWN, buff=0.2)
            self.go(FadeIn(lcap), rt=0.4)
            self.at("joint", "photos")
            data = Mo("photos  ·  screenshots  ·  documents  ·  charts", 24, IVORY).move_to([0, -2.75, 0])
            self.go(FadeIn(data, shift=UP * 0.1), rt=0.6, sfx="tick")

            self.at("ui")
            self.clear()
            U0, U1 = load_json(REPO / "models" / "omni_photo_v2_0.14bpp.metrics.json")["ui_baseline"], \
                load_json(REPO / "models" / "omni_photo_v2_0.14bpp.metrics.json")["ui_metrics"]
            b0, b1 = U0["prior_rans_bpp"], U1["prior_rans_bpp"]
            t4 = Mo("screenshots & UI  ·  held out", 22, FAINT).move_to([0, 1.7, 0])
            u_a = hbar("before", 5.0, f"{b0:.3f} bpp", MUTED, 0.55, -1.6)
            u_b = hbar("after one pass", 5.0 * b1 / b0, f"{b1:.3f} bpp  −{100 * (1 - b1 / b0):.1f}%", SKY, -0.45, -1.6)
            self.go(FadeIn(t4), rt=0.4)
            show_bar(self, u_a)
            self.at("ui", "fifteen")
            show_bar(self, u_b, sfx="pop")
            self.at("ui", "quality")
            q = Mo(f"SSIM {U0['ssim']:.3f} → {U1['ssim']:.3f}   ·   PSNR {U0['psnr_db']:.1f} → {U1['psnr_db']:.1f} dB",
                   22, MUTED).move_to([0, -1.75, 0])
            self.go(FadeIn(q), rt=0.5)

            self.at("guards")
            self.clear()
            g_t = T("exact, rule-based guards", 36, IVORY).move_to([0, 1.55, 0])
            self.go(FadeIn(g_t, shift=UP * 0.1), rt=0.6)
            chips = [chip(s, 28, AMBER) for s in ("QR codes", "transparency", "pixel art", "optical illusions")]
            for c, p in zip(chips, ([-2.4, 0.1], [2.4, 0.1], [-2.4, -1.25], [2.4, -1.25])):
                c.move_to([p[0], p[1], 0])
            for c, w in zip(chips, ("QR", "transparency", "pixel", "optical")):
                self.at("guards", w)
                self.go(FadeIn(c, scale=0.9), rt=0.4, sfx="pop")

            self.at("payoff")
            self.clear()
            ttl3 = Mo("bytes needed to match .omni's quality on this photo", 22, MUTED).move_to([0, 2.35, 0])
            self.go(FadeIn(ttl3), rt=0.5)
            kb = lambda b: f"{b / 1e3:.1f} KB"
            x0, mx, top = -2.6, 5.6, mq["WEBP"]["bytes"]
            rows = {f: hbar(f if f != "WEBP" else "WebP", mx * mq[f]["bytes"] / top,
                            f"{kb(mq[f]['bytes'])}   {mq[f]['x_omni']:.1f}×", MUTED, y, x0)
                    for f, y in (("AVIF", 0.3), ("JPEG", -0.6), ("WEBP", -1.5))}
            r_o = hbar(".omni", mx * P["omni_bytes"] / top, kb(P["omni_bytes"]), SKY, 1.2, x0)
            self.at("payoff", "AVIF")
            show_bar(self, rows["AVIF"])
            self.at("payoff", "JPEG")
            show_bar(self, rows["JPEG"])
            show_bar(self, rows["WEBP"], rt=0.5)
            self.at("payoff", "seventeen")
            show_bar(self, r_o, sfx="chime")
            foot2 = Mo(f"every bar: LPIPS ≤ {P['omni']['lpips']:.4f}", 20, FAINT).move_to([0, -2.55, 0])
            self.go(FadeIn(foot2), rt=0.4)
            self.finish()

    # ------------------------------------------------------------------------------------------ chapter 3
    WX0, WX1, WYC, WAMP = -5.5, 5.5, 1.75, 0.62          # waveform of the 14 s excerpt
    KB0, KBH = -2.85, 2.1                                # kbps chart: baseline, height of 20 kbps

    class Chapter3(Base):
        CH = 3

        def tx(self, t):
            return WX0 + (WX1 - WX0) * t / (AUDIO_T1 - AUDIO_T0)

        def ky(self, kbps):
            return KB0 + KBH * kbps / 20.0

        def grid(self, codes, cx, cy, side, pitch):
            g = VGroup()
            R, C = codes.shape
            lo, hi = ManimColor("#1B2232"), ManimColor(AMBER)
            for q in range(R):                              # q = 0 (coarsest) at the bottom
                for t in range(C):
                    g.add(Square(side_length=side, stroke_width=0, fill_opacity=1,
                                 fill_color=interpolate_color(lo, hi, 0.2 + 0.8 * codes[q, t] / 1023.0))
                          .move_to([cx + (t - (C - 1) / 2) * pitch, cy + (q - (R - 1) / 2) * pitch, 0]))
            return g

        def construct(self):
            A = load_json(NEU / "audio.json")
            wf = np.load(NEU / "audio_waveform.npy")
            codes = np.load(NEU / "audio_codes_window.npy")
            fps = A["frame_rate"]
            self.intro()

            self.at("dac", "Descript")
            name = T("DAC", 64, IVORY, MEDIUM).move_to([0, 0.55, 0])
            sub = Mo(f"Descript Audio Codec  ·  44.1 kHz  ·  {A['params_dac_M']:.1f} M weights", 24, MUTED)
            self.go(FadeIn(name, shift=UP * 0.1), FadeIn(sub.move_to([0, -0.45, 0])), rt=0.8, sfx="pop")

            # -- audio -> columns of 18 tokens ------------------------------------------------------------
            self.at("tokens")
            self.clear()
            wave = wave_poly(wf, WX0, WX1, WYC, WAMP)
            self.go(FadeIn(wave, shift=RIGHT * 0.1), rt=0.8)
            self.at("tokens", "eleven")
            f0 = A["grid_f0"]
            wa, wb = self.tx(f0 / fps), self.tx((f0 + codes.shape[1]) / fps)
            win = Rectangle(width=wb - wa, height=1.55, stroke_color=IVORY, stroke_width=2.5).move_to([(wa + wb) / 2, WYC, 0])
            self.go(Create(win), rt=0.4, sfx="tick")
            self.at("tokens", "column")
            S, PT, CX, CY = 0.13, 0.155, -2.4, -1.45
            grid = self.grid(codes, CX, CY, S, PT)
            gl, gr, gt = grid.get_left()[0], grid.get_right()[0], grid.get_top()[1]
            zl = VGroup(DashedLine(win.get_corner(DL), [gl, gt + 0.05, 0], color=FAINT, stroke_width=1.5),
                        DashedLine(win.get_corner(DR), [gr, gt + 0.05, 0], color=FAINT, stroke_width=1.5))
            self.go(Create(zl), LaggedStart(*[FadeIn(grid[q * 24 + t]) for t in range(24) for q in range(18)],
                                            lag_ratio=0.002), rt=1.0, sfx="swoosh")
            self.at("tokens", "eighteen")
            ccx = CX + (12 - 11.5) * PT
            col = Rectangle(width=PT + 0.04, height=18 * PT + 0.06, stroke_color=IVORY, stroke_width=2.5).move_to([ccx, CY, 0])
            ms = Mo(f"{1000 / fps:.1f} ms", 20, IVORY).move_to([ccx, CY - 9 * PT - 0.3, 0])
            self.go(Create(col), FadeIn(ms), rt=0.5, sfx="tick")
            self.at("tokens", "coarse")
            l_c = Mo("coarse", 20, MUTED).move_to([gl - 0.2, CY - 8 * PT, 0], aligned_edge=RIGHT)
            self.go(FadeIn(l_c), rt=0.4)
            self.at("tokens", "finer")
            l_f = Mo("fine", 20, MUTED).move_to([gl - 0.2, CY + 8 * PT, 0], aligned_edge=RIGHT)
            self.go(FadeIn(l_f), rt=0.4)

            self.at("flat", "thousand")
            c1 = Mo("1,024 possible codes", 26, IVORY).move_to([3.3, -0.95, 0])
            self.go(FadeIn(c1, shift=LEFT * 0.1), rt=0.5, sfx="tick")
            self.at("flat", "ten")
            c2 = Mo("→ 10 bits each, every time", 26, AMBER).move_to([3.3, -1.7, 0])
            self.go(FadeIn(c2, shift=LEFT * 0.1), rt=0.5, sfx="tick")

            self.at("flat", "Listen")
            self.clear(wave)
            axis = Line([WX0, KB0, 0], [WX1, KB0, 0], color=FAINT, stroke_width=2)
            flat = Line([WX0, self.ky(A["raw_kbps"]), 0], [WX1, self.ky(A["raw_kbps"]), 0], color=AMBER, stroke_width=3)
            fl_t = Mo(f"stock DAC  ·  {A['raw_kbps']:.1f} kbps per channel", 22, AMBER)
            fl_t.move_to([WX1, self.ky(A["raw_kbps"]) + 0.35, 0], aligned_edge=RIGHT)
            self.go(Create(axis), Create(flat), FadeIn(fl_t), rt=0.8, sfx="draw")
            self.at("flat", "quiet")
            q_t = Mo("quiet strings", 22, MUTED).move_to([self.tx(3.75), 2.78, 0])
            self.go(FadeIn(q_t), rt=0.4)
            self.at("flat", "orchestra")
            o_t = Mo("full orchestra", 22, MUTED).move_to([self.tx(10.25), 2.78, 0])
            self.go(FadeIn(o_t), rt=0.4)

            self.at("clip")                            # the listening clip plays here (mixed in by `assemble`)
            clip = self.meta["clips"][0]
            ph = Line([0, KB0, 0], [0, 2.55, 0], color=IVORY, stroke_width=2.5).move_to(
                [self.tx(LISTEN_T0 - AUDIO_T0), (KB0 + 2.55) / 2, 0])
            self.add(ph)
            self.play(ph.animate.set_x(self.tx(LISTEN_T1 - AUDIO_T0)), run_time=clip["dur"], rate_func=linear)

            self.at("both", "Fifteen")
            self.play(FadeOut(ph), flat.animate.set_stroke(width=7), run_time=0.5)
            self.at("both", "both")
            self.play(flat.animate.set_stroke(width=3), run_time=0.5)

            # -- a predictor over the tokens -------------------------------------------------------------
            self.at("prior")
            self.clear()
            S2, P2, CX2, CY2 = 0.17, 0.2, -2.7, -0.1
            g2 = self.grid(codes, CX2, CY2, S2, P2)
            cell = lambda q, t: g2[q * 24 + t]
            self.go(FadeIn(g2), rt=0.7, sfx="swoosh")
            tq, tt = 9, 12
            ring = lambda q, t, c: Square(side_length=P2, stroke_color=c, stroke_width=3.5).move_to(cell(q, t))
            tgt = ring(tq, tt, IVORY)
            self.go(Create(tgt), rt=0.4, sfx="tick")
            self.at("prior", "time")
            r_time = VGroup(*[ring(tq, t, SKY) for t in range(tt - 4, tt)])
            self.go(Create(r_time), rt=0.5, sfx="tick")
            self.at("prior", "coarser")
            r_low = VGroup(*[ring(q, tt, VIOLET) for q in range(tq)])
            self.go(Create(r_low), rt=0.6, sfx="tick")
            self.at("prior", "barely")
            b1 = Mo(f"{A['prior1_bits_per_token']:.2f} bits per token", 30, AMBER).move_to([3.4, 0.55, 0])
            b0 = Mo(f"stock: {float(A['token_bits'] if 'token_bits' in A else A['extra'].get('token_bits', 10.0)):.2f}", 22, MUTED)
            b0.move_to([3.4, -0.1, 0])
            self.go(FadeIn(b1), FadeIn(b0), rt=0.6, sfx="tick")
            self.at("prior", "random")
            rnd = Mo("the codes look almost random", 22, MUTED).move_to([3.4, -1.3, 0])
            self.go(FadeIn(rnd), rt=0.5)

            self.at("joint")
            self.clear()
            boxes, labels, arrows, back, loss = loop_diagram(("DAC encoder", "predictor", "DAC decoder"),
                                                             (VIOLET, SKY, VIOLET), r"\mathcal{L} = D + \lambda R")
            self.go(FadeIn(boxes), FadeIn(labels), rt=0.7, sfx="pop")
            self.at("joint", "together")
            self.go(*[GrowArrow(a) for a in arrows], Create(back), rt=0.8, sfx="draw")
            self.at("joint", "file")
            lcap = Mo("quality loss + λ · file size", 22, MUTED)
            self.go(Write(loss), rt=0.7)
            self.go(FadeIn(lcap.next_to(loss, DOWN, buff=0.2)), rt=0.4)

            self.at("breathe")
            self.clear()
            wave2 = wave_poly(wf, WX0, WX1, WYC, WAMP)
            axis2 = Line([WX0, KB0, 0], [WX1, KB0, 0], color=FAINT, stroke_width=2)
            flat2 = DashedLine([WX0, self.ky(A["raw_kbps"]), 0], [WX1, self.ky(A["raw_kbps"]), 0], color=MUTED,
                               stroke_width=2)
            fl2 = Mo(f"stock DAC  {A['raw_kbps']:.1f}", 20, MUTED)
            fl2.move_to([WX1, self.ky(A["raw_kbps"]) + 0.3, 0], aligned_edge=RIGHT)
            self.go(FadeIn(wave2), Create(axis2), Create(flat2), FadeIn(fl2), rt=0.8)
            self.at("breathe", "breathe")
            b2 = np.load(NEU / "audio_bits2_frame.npy")
            fr = list(range(5, len(b2) - 5, 3))
            curve = VMobject(color=SKY, stroke_width=3).set_points_smoothly(
                [[self.tx(f / fps), self.ky(b2[f] * fps / 1000.0), 0] for f in fr])
            self.go(Create(curve), rt=1.8, rate_func=linear, sfx="draw")
            cq = Mo(f"quiet  {A['prior2_kbps_quiet']:.1f} kbps", 20, SKY).move_to([self.tx(3.75), KB0 + 0.3, 0])
            cl = Mo(f"loud  {A['prior2_kbps_loud']:.1f} kbps", 20, SKY).move_to([self.tx(10.25), KB0 + 0.3, 0])
            self.go(FadeIn(cq), FadeIn(cl), rt=0.5)

            self.at("half")
            self.clear()
            v2 = A["v2_metrics"]
            k0, k1 = v2["baseline"]["real_rans_kbps"], v2["real_rans_kbps"]
            t5 = Mo("held-out audio  ·  per channel", 22, FAINT).move_to([0, 1.7, 0])
            h_a = hbar("stock DAC + predictor", 5.0, f"{k0:.2f} kbps", MUTED, 0.55, -1.6)
            h_b = hbar("trained together", 5.0 * k1 / k0, f"{k1:.2f} kbps", SKY, -0.45, -1.6)
            self.go(FadeIn(t5), rt=0.4)
            show_bar(self, h_a)
            self.at("half", "six")
            show_bar(self, h_b, sfx="pop")
            self.at("half", "Less")
            pct = Mo(f"−{100 * (1 - k1 / k0):.0f}%", 26, AMBER).next_to(h_b[2], RIGHT, buff=0.35)
            self.go(FadeIn(pct, scale=0.9), rt=0.4, sfx="chime")

            self.at("gate", "clarity")
            self.clear()
            sd0, sd1 = v2["baseline"]["si_sdr_db"], v2["si_sdr_db"]
            g1 = Mo(f"clarity (SI-SDR)   {sd0:.2f} → {sd1:.2f} dB", 28, IVORY).move_to([0, 1.3, 0])
            self.go(FadeIn(g1), rt=0.6, sfx="tick")
            self.at("gate", "gate")
            g2t = Mo("quality gate allows at most −0.6 dB", 26, AMBER).move_to([0, 0.35, 0])
            g3 = Mo("→ not shipped yet", 26, ROSE).move_to([0, -0.35, 0])
            self.go(FadeIn(g2t), rt=0.5)
            self.go(FadeIn(g3), rt=0.4, sfx="pop")
            self.at("gate", "Today")
            today = chip("today: stock DAC + predictor", 28, SKY).move_to([0, -1.75, 0])
            self.go(FadeIn(today, scale=0.95), rt=0.6, sfx="chime")
            self.finish()

    # ------------------------------------------------------------------------------------------ chapter 4
    class Chapter4(Base):
        CH = 4

        def construct(self):
            V = load_json(NEU / "video.json")
            fl = V["flow"]
            audit = [r for r in load_json(REPO / "benchmark_results" / "full_audit_57.json")["video"]
                     if r["file"][:2].isdigit()]            # the five everyday clips (adv_* are stress tests)
            mean = lambda k: sum(r[k] for r in audit) / len(audit)
            self.intro()

            # -- two frames, their difference -----------------------------------------------------------
            self.at("pair")
            f1 = Pic("pair_1.png").move_to([-2.6, 1.75, 0])
            f2 = Pic("pair_2.png").move_to([2.6, 1.75, 0])
            self.go(FadeIn(f1), FadeIn(f2), rt=0.8)
            self.at("pair", "Here")
            i0 = V["pair_index"]
            l1 = Mo(f"frame {i0}", 22, MUTED).next_to(f1, DOWN, buff=0.18)
            l2 = Mo(f"frame {i0 + 1}", 22, MUTED).next_to(f2, DOWN, buff=0.18)
            self.go(FadeIn(l1), FadeIn(l2), rt=0.5, sfx="tick")
            self.at("pair", "Subtract")
            minus = T("−", 48, MUTED).move_to([0, 1.75, 0])
            diff = Pic("diff.png").move_to([0, -1.55, 0])
            dl = VGroup(Mo("difference", 20, MUTED), Mo("(4× brighter)", 20, FAINT)).arrange(DOWN, buff=0.12)
            dl.move_to([diff.get_left()[0] - 0.3, -1.55, 0], aligned_edge=RIGHT)
            self.go(FadeIn(minus), rt=0.3)
            self.go(FadeIn(diff), FadeIn(dl), rt=0.8, sfx="swoosh")

            self.at("still", "Eighty")
            big = T(f"{V['diff_lt4_pct']:.0f}%", 60, AMBER, MEDIUM).move_to([4.55, -1.0, 0])
            s1 = VGroup(Mo("of pixels change", 20, IVORY), Mo("by less than 4/255", 20, IVORY)).arrange(DOWN, buff=0.12)
            s1.next_to(big, DOWN, buff=0.2)
            self.go(FadeIn(big, scale=0.9), FadeIn(s1), rt=0.6, sfx="pop")

            # -- motion arrows ----------------------------------------------------------------------------
            self.at("arrows", "motion")
            self.clear()
            frame = Pic("frame_big.png").move_to([0, -0.15, 0])
            self.go(FadeIn(frame), rt=0.6)
            self.at("arrows", "arrow")
            s = frame.width / 1920.0
            X0, Y0, K = frame.get_left()[0], frame.get_top()[1], 12.0
            dots, arrs = VGroup(), VGroup()
            for x, y, dx, dy in fl["arrows"]:
                p = np.array([X0 + x * s, Y0 - y * s, 0])
                dots.add(Dot(p, radius=0.022, color=SKY, fill_opacity=0.8))
                if math.hypot(dx, dy) >= 1.0:
                    arrs.add(Arrow(p, p + np.array([dx * s * K, -dy * s * K, 0]), buff=0, color=SKY, stroke_width=3,
                                   tip_length=0.1, max_tip_length_to_length_ratio=0.45))
            self.go(FadeIn(dots), rt=0.5, sfx="tick")
            self.go(LaggedStart(*[GrowArrow(a) for a in arrs], lag_ratio=0.04), rt=1.0, sfx="flow")
            cap = Mo(f"one arrow per patch  ·  drawn {K:.0f}× longer", 20, FAINT).move_to([0, -3.15, 0])
            self.go(FadeIn(cap), rt=0.4)

            self.at("warp", "Slide")
            self.clear()
            pred = Pic("flow_pred.png").move_to([-3.0, 0.75, 0])
            lp = Mo(f"frame {i0}, slid along the arrows", 20, MUTED).next_to(pred, DOWN, buff=0.2)
            self.go(FadeIn(pred), FadeIn(lp), rt=0.8, sfx="swoosh")
            self.at("warp", "residual")
            res = Pic("flow_residual.png").move_to([3.0, 0.75, 0])
            lr = Mo("what's left (4× brighter)", 20, MUTED).next_to(res, DOWN, buff=0.2)
            self.go(FadeIn(res), FadeIn(lr), rt=0.7, sfx="pop")
            self.at("warp", "eleven")
            e1 = T(f"{fl['raw_energy'] / fl['residual_energy']:.0f}× less energy", 36, AMBER, MEDIUM).move_to([3.0, -1.85, 0])
            e2 = Mo(f"mean squared error  {fl['raw_energy']:.0f} → {fl['residual_energy']:.1f}", 20, FAINT)
            e2.next_to(e1, DOWN, buff=0.2)
            self.go(FadeIn(e1, scale=0.9), FadeIn(e2), rt=0.6, sfx="chime")

            # -- the network ------------------------------------------------------------------------------
            self.at("net", "OmniVideo")
            self.clear()
            n_t = Mo(f"OmniVideo  ·  {V['net']['params_M']:.2f} M weights  ·  trained from scratch", 24, IVORY)
            self.go(FadeIn(n_t.move_to([0, 2.1, 0])), rt=0.6, sfx="pop")
            bx = []
            for x, s_ in zip((-4.75, -1.75, 1.25), ("code the\narrows", "warp\nfeatures", "code the\nresidual")):
                b = RoundedRectangle(corner_radius=0.14, width=2.4, height=1.25, stroke_color=VIOLET, stroke_width=2.5,
                                     fill_color=VIOLET, fill_opacity=0.10).move_to([x, 0.35, 0])
                bx.append(VGroup(b, T(s_, 24, IVORY).move_to(b)))
            ar = [Arrow(bx[i][0].get_right(), bx[i + 1][0].get_left(), buff=0.06, color=MUTED, stroke_width=3,
                        tip_length=0.14) for i in range(2)]
            mr = mini_ruler().move_to([4.6, 0.35, 0])
            ar.append(Arrow(bx[2][0].get_right(), mr.get_left(), buff=0.12, color=MUTED, stroke_width=3, tip_length=0.14))
            mr_t = Mo("same bets + ruler", 20, SKY).next_to(mr, DOWN, buff=0.35)
            for i, w in enumerate(("codes", "warps", "writes")):
                self.at("net", w)
                self.go(FadeIn(bx[i], shift=UP * 0.1), *([GrowArrow(ar[i - 1])] if i else []), rt=0.5, sfx="tick")
            self.at("net", "ruler")
            self.go(GrowArrow(ar[2]), FadeIn(mr), FadeIn(mr_t), rt=0.6, sfx="pop")

            self.at("drift")
            self.clear()
            tr = Pic("flow_chain_true.png").move_to([-3.0, 0.55, 0])
            op = Pic("flow_chain_open.png").move_to([3.0, 0.55, 0])
            n = len(fl["chain_open_psnr"])
            lt_ = Mo(f"the real frame, {n} frames later", 20, IVORY).next_to(tr, DOWN, buff=0.2)
            lo_ = Mo(f"{n} predictions of predictions", 20, ROSE).next_to(op, DOWN, buff=0.2)
            self.go(FadeIn(tr), FadeIn(lt_), rt=0.6)
            self.at("drift", "drift")
            self.go(FadeIn(op), FadeIn(lo_), rt=0.7, sfx="swoosh")
            self.at("drift", "photocopies")
            ps = Mo(f"PSNR after 1 step: {fl['chain_open_psnr'][0]:.0f} dB    after {n}: {fl['chain_open_psnr'][-1]:.0f} dB",
                    22, AMBER).move_to([0, -2.45, 0])
            self.go(FadeIn(ps), rt=0.5, sfx="tick")

            self.at("fix")
            self.clear()
            sq = VGroup()
            for i in range(33):
                key = i % 16 == 0
                sq.add(Square(side_length=0.28, stroke_width=1.2, stroke_color=AMBER if key else VIOLET,
                              fill_color=AMBER if key else VIOLET, fill_opacity=0.85 if key else 0.22)
                       .move_to([(i - 16) * 0.355, 1.6, 0]))
            self.go(LaggedStart(*[FadeIn(m) for m in sq], lag_ratio=0.04), rt=0.9, sfx="swoosh")
            caps = [Mo(s_, 22, IVORY) for s_ in ("1  predict from the decoded frame, not the original",
                                                 "2  restart from a keyframe every 16 frames",
                                                 "3  train through several frames at once")]
            for c, y in zip(caps, (0.25, -0.55, -1.35)):
                c.move_to([-5.6, y, 0], aligned_edge=LEFT)
            self.at("fix", "decoder")
            self.go(FadeIn(caps[0], shift=RIGHT * 0.1), rt=0.5, sfx="tick")
            self.at("fix", "keyframe")
            kl = VGroup(*[Mo("K", 18, AMBER).next_to(sq[i], UP, buff=0.12) for i in (0, 16, 32)])
            self.go(FadeIn(caps[1], shift=RIGHT * 0.1), FadeIn(kl), rt=0.5, sfx="tick")
            self.at("fix", "trains")
            br = Brace(VGroup(*sq[1:5]), DOWN, color=SKY, buff=0.08)
            self.go(FadeIn(caps[2], shift=RIGHT * 0.1), FadeIn(br), rt=0.5, sfx="tick")

            # -- where it stands ----------------------------------------------------------------------------
            self.at("status")
            self.clear()
            VM = load_json(REPO / "models" / "omni_video_n1.metrics.json")
            s_t = T("The OmniVideo network is still training", 34, IVORY).move_to([0, 2.0, 0])
            s_m = Mo(f"epoch {VM['epoch']}  ·  P-frames {VM['p_frame_rans_bpp']:.3f} bpp  ·  SSIM {VM['ssim']:.3f}",
                     22, MUTED).move_to([0, 1.35, 0])
            self.go(FadeIn(s_t), FadeIn(s_m), rt=0.7)
            self.at("status", "Shipping")
            sh = Mo("shipping .omni video today", 22, FAINT).move_to([0, 0.25, 0])
            self.go(FadeIn(sh), rt=0.4)
            cps = [chip(s_, 26, c_) for s_, c_ in (("AV1 stream", MUTED), ("+ static background as a neural still", SKY),
                                                   ("+ neural audio", AMBER))]
            for c, y, w in zip(cps, (-0.6, -1.45, -2.3), ("stream", "static", "audio")):
                self.at("status", w)
                self.go(FadeIn(c.move_to([0, y, 0]), scale=0.95), rt=0.4, sfx="pop")

            self.at("audit")
            self.clear()
            a_t = Mo(f"{len(audit)} everyday clips  ·  our audit", 22, FAINT).move_to([0, 2.0, 0])
            self.go(FadeIn(a_t), rt=0.4)
            r65, r64 = mean("ratio_vs_h265"), mean("ratio_vs_h264")
            u = 1.3
            row65 = hbar("vs H.265 (CRF 28)", u * r65, f"{r65:.1f}× smaller", SKY, 0.8, -1.4)
            row64 = hbar("vs H.264 (CRF 23)", u * r64, f"{r64:.1f}× smaller", MUTED, -0.2, -1.4)
            self.at("audit", "nine")
            show_bar(self, row65, sfx="pop")
            show_bar(self, row64, rt=0.5)
            self.at("audit", "same")
            f_a = Mo(f"mean SSIM   .omni {mean('ssim'):.3f}  ·  H.265 {mean('h265_ssim'):.3f}  ·  H.264 {mean('h264_ssim'):.3f}",
                     20, MUTED).move_to([0, -1.45, 0])
            f_b = Mo(f"mean of per-clip ratios  ·  vs the original files: {mean('ratio_vs_orig'):.1f}× smaller", 20, FAINT)
            self.go(FadeIn(f_a), rt=0.5)
            self.go(FadeIn(f_b.move_to([0, -2.0, 0])), rt=0.4)

            self.at("fresh", "fresh")
            self.clear()
            f_t = Mo(f"fresh clip  ·  frame {V['cmp_index']}  ·  1:1 pixels", 22, FAINT).move_to([0, 2.45, 0])
            cols = (("cmp_ref.png", "original", f"{V['src_bytes'] / 1e6:.2f} MB file", IVORY),
                    ("cmp_omni.png", ".omni", f"{V['omni_bytes'] / 1e6:.2f} MB  ·  SSIM {V['omni_ssim']:.3f}", SKY),
                    ("cmp_h265.png", "H.265", f"{V['h265_crf28_bytes'] / 1e6:.2f} MB  ·  SSIM {V['h265_crf28_ssim']:.3f}",
                     MUTED))
            stats = []
            self.go(FadeIn(f_t), rt=0.4)
            for x, (img_, nm, st, c_) in zip((-4.0, 0.0, 4.0), cols):
                im = Pic(img_).move_to([x, 0.6, 0])
                a_ = T(nm, 26, c_).next_to(im, DOWN, buff=0.2)
                b_ = Mo(st, 20, MUTED).next_to(a_, DOWN, buff=0.15)
                stats.append(b_)
                self.go(FadeIn(im), FadeIn(a_), FadeIn(b_), rt=0.45, sfx="tick")
            self.at("fresh", "ahead")
            self.go(stats[2].animate.set_color(AMBER), rt=0.4)
            self.finish()

    # ------------------------------------------------------------------------------------------ chapter 5
    class Chapter5(Base):
        CH = 5

        def construct(self):
            D = load_json(NEU / "desync.json")
            P, A, V = load_json(NEU / "photo.json"), load_json(NEU / "audio.json"), load_json(NEU / "video.json")
            audit = [r for r in load_json(REPO / "benchmark_results" / "full_audit_57.json")["video"]
                     if r["file"][:2].isdigit()]
            self.intro()

            # -- same bets on both sides ------------------------------------------------------------------
            self.at("trap", "encoder")
            gpu = chip_icon("GPU").move_to([-3.6, -0.75, 0])
            cpu = chip_icon("CPU").move_to([3.6, -0.75, 0])
            r_e = T("encoder", 28, MUTED).next_to(gpu, DOWN, buff=0.35)
            r_d = T("decoder", 28, MUTED).next_to(cpu, DOWN, buff=0.35)
            self.go(FadeIn(gpu), FadeIn(r_e), rt=0.5, sfx="pop")
            self.at("trap", "decoder")
            self.go(FadeIn(cpu), FadeIn(r_d), rt=0.5, sfx="pop")
            self.at("trap", "same")
            m1, m2 = mini_ruler().move_to([-3.6, 1.45, 0]), mini_ruler().move_to([3.6, 1.45, 0])
            eq = Mx("=", 72, AMBER).move_to([0, 1.45, 0])
            self.go(FadeIn(m1), FadeIn(m2), FadeIn(eq), rt=0.6, sfx="tick")

            # -- float addition depends on order ----------------------------------------------------------
            self.at("float")
            self.clear()
            fs = D["fsum"]
            xs = [-5.25 + 1.5 * i for i in range(8)]
            vals = VGroup(*[Mo(v, 28, IVORY).move_to([x, 2.05, 0]) for v, x in zip(fs["values"], xs)])
            self.at("float", "Added")
            self.go(LaggedStart(*[FadeIn(v, shift=DOWN * 0.1) for v in vals], lag_ratio=0.1), rt=0.8, sfx="tick")
            self.at("float", "row")
            sweep = Arrow([-5.9, 2.6, 0], [5.9, 2.6, 0], buff=0, color=SKY, stroke_width=3, tip_length=0.16)
            self.go(GrowArrow(sweep), rt=1.0, rate_func=linear, sfx="draw")
            self.at("float", "exactly")
            res1 = Mo(f"in a row   = {fs['sequential']}", 30, SKY).move_to([0, -1.3, 0])
            self.go(FadeIn(res1), rt=0.5, sfx="pop")
            self.at("float", "tree")
            lv, ys = [xs], [1.72, 1.2, 0.68, 0.16]
            lines = VGroup()
            for d in range(3):
                nxt = [(lv[d][2 * i] + lv[d][2 * i + 1]) / 2 for i in range(len(lv[d]) // 2)]
                for i, x in enumerate(nxt):
                    for c_ in (lv[d][2 * i], lv[d][2 * i + 1]):
                        lines.add(Line([c_, ys[d], 0], [x, ys[d + 1], 0], color=VIOLET, stroke_width=3))
                lv.append(nxt)
            self.go(Create(lines), rt=1.2, sfx="draw")
            self.at("float", "short")
            res2 = Mo(f"as a tree  = {fs['tree']}", 30, ROSE).move_to([0, -2.0, 0])
            ulp = Mo(f"{fs['ulps']} step (1 ULP) short", 24, AMBER).move_to([0, -2.75, 0])
            self.go(FadeIn(res2), rt=0.5, sfx="pop")
            self.go(FadeIn(ulp), rt=0.4)

            self.at("test", "photo")
            self.clear()
            ok = Pic("desync_ok.png").move_to([-2.85, 0.45, 0])
            bad = Pic("desync_bad.png").move_to([2.85, 0.45, 0])
            lo = Mo("decoded with the same bets", 20, SKY).next_to(ok, DOWN, buff=0.2)
            lb = Mo("the other chip's bets", 20, ROSE).next_to(bad, DOWN, buff=0.2)
            self.go(FadeIn(ok), FadeIn(lo), rt=0.6, sfx="pop")
            self.at("test", "other")
            self.go(FadeIn(bad), FadeIn(lb), rt=0.6, sfx="pop")
            self.at("garbage", "Four")
            fw = Mo(f"first wrong symbol: #{D['first_wrong']:,} of {D['n_symbols']:,}", 22, AMBER)
            self.go(FadeIn(fw.next_to(lb, DOWN, buff=0.25)), rt=0.5, sfx="tick")
            self.at("garbage", "garbage")
            box = SurroundingRectangle(bad, color=ROSE, buff=0.06, stroke_width=3)
            self.go(Create(box), rt=0.5)

            # -- the fix: a fixed grid and integer counts --------------------------------------------------
            self.at("fix", "careful")
            self.clear()
            same = Mo("same math, same order, on every chip", 22, MUTED).move_to([0, 2.6, 0])
            self.go(FadeIn(same), rt=0.5)
            self.at("fix", "snaps")
            tx = [-5.0 + 10.0 * k / 63 for k in range(64)]
            axis = Line([-5.0, 1.75, 0], [5.0, 1.75, 0], color=FAINT, stroke_width=2)
            ticks = VGroup(*[Line([x, 1.66, 0], [x, 1.84, 0], color=MUTED, stroke_width=1.5) for x in tx])
            g_l = Mo("64 fixed levels", 20, FAINT).move_to([-5.0, 2.1, 0], aligned_edge=LEFT)
            d_c = Dot([0.02, 1.75, 0], radius=0.07, color=SKY)
            d_g = Dot([0.06, 1.75, 0], radius=0.07, color=ROSE)
            self.go(Create(axis), Create(ticks), FadeIn(g_l), FadeIn(d_c), FadeIn(d_g), rt=0.7, sfx="draw")
            snap = min(tx, key=lambda x: abs(x - 0.04))
            self.go(d_c.animate.move_to([snap, 1.75, 0]), d_g.animate.move_to([snap, 1.75, 0]), rt=0.5, sfx="tick")
            self.at("fix", "whole")
            cum = _rans_tables(0.2649, 10)
            cnt = [cum[i + 1] - cum[i] for i in range(21)]
            x, segs, labs = RX0, VGroup(), VGroup()
            for i, n in enumerate(cnt):
                w = (RX1 - RX0) * n / 65536
                segs.add(Rectangle(width=max(w, 0.004), height=RH, stroke_color=MUTED, stroke_width=1.0,
                                   fill_color=SKY if i == 10 else RULE, fill_opacity=0.9 if i == 10 else 1)
                         .move_to([x + w / 2, 0.35, 0]))
                if n > 1000:
                    labs.add(Mo(f"{n:,}", 20, IVORY).next_to(segs[-1], DOWN, buff=0.22))
                x += w
            self.go(FadeIn(segs), rt=0.6, sfx="swoosh")
            self.go(FadeIn(labs), rt=0.4)
            self.at("fix", "sixty")
            tot = Mo("Σ n = 65,536", 30, AMBER).move_to([0, -1.15, 0])
            pf = Mx(r"p = \frac{n}{65536}", 48, IVORY).move_to([0, -2.3, 0])
            self.go(FadeIn(tot), rt=0.5, sfx="chime")
            self.go(Write(pf), rt=0.7)

            self.at("ints")
            self.clear()
            for x_, nm in zip((-4.2, 0.0, 4.2), ("GPU", "CPU", "phone")):
                c = chip_icon(nm).move_to([x_, 0.45, 0])
                s_ = Mo("Σ n = 65,536  ✓", 22, SKY).next_to(c, DOWN, buff=0.45)
                self.go(FadeIn(c), FadeIn(s_), rt=0.4, sfx="tick")

            # -- where each part stands ---------------------------------------------------------------------
            self.at("table")
            self.clear()
            r65 = sum(r["ratio_vs_h265"] for r in audit) / len(audit)
            L = P["latent"]
            rows = [("Image", SKY, ("MS-ILLM + checkerboard prior", f"{L['params_msillm_M'] + L['params_prior_M']:.0f} M weights"),
                     (f"{P['enc_s']:.1f} s", f"per {P['w'] * P['h'] / 1e6:.1f} MP photo"),
                     (f"{P['ratio_vs_png']:.0f}× smaller than PNG",
                      f"AVIF: {P['matched_quality']['AVIF']['x_omni']:.1f}× the bytes")),
                    ("Audio", AMBER, ("DAC 44.1 kHz + token predictor", f"{A['params_dac_M'] + A['params_prior1_M']:.0f} M weights"),
                     (f"{A['enc_s']:.1f} s", f"per {A['t1'] - A['t0']:.0f} s clip"),
                     (f"{A['ratio_vs_flac']:.0f}× smaller than FLAC", f"v2 {A['v2_metrics']['real_rans_kbps']:.1f} kbps: gated")),
                    ("Video", VIOLET, ("AV1 + neural stills & audio", f"OmniVideo {V['net']['params_M']:.2f} M: training"),
                     (f"{V['omni_enc_s']:.1f} s", f"per {V['duration']:.1f} s 1080p clip"),
                     (f"{r65:.1f}× smaller than H.265", "same SSIM  ·  5-clip audit"))]
            cells = []
            for nm, c_, *cs in rows:
                row = [T(nm, 26, c_, MEDIUM)]
                for k, (a_, b_) in enumerate(cs):
                    row.append(VGroup(T(a_, 22 if k == 1 else 19, IVORY), Mo(b_, 16, MUTED))
                               .arrange(DOWN, aligned_edge=LEFT, buff=0.12))
                cells.append(row)
            heads = [Mo(h, 16, FAINT) for h in ("", "model", "encode on Apple M3", "result")]
            widths = [max(r[k].width for r in cells + [heads]) for k in range(4)]
            gap = (2 * 6.3 - sum(widths)) / 3
            assert gap >= 0.35, f"table too wide: gap {gap:.2f}"
            xs_, x = [], -6.3
            for w in widths:
                xs_.append(x)
                x += w + gap
            for r, y in zip(cells + [heads], (1.2, -0.05, -1.3, 2.3)):
                for k, m in enumerate(r):
                    m.move_to([xs_[k], y, 0], aligned_edge=LEFT)
            seps = VGroup(*[Line([-6.3, y, 0], [6.3, y, 0], color=RULE, stroke_width=1.5) for y in (1.9, 0.58, -0.68)])
            self.go(FadeIn(VGroup(*heads[1:])), Create(seps), rt=0.6)
            for r in cells:
                self.go(*[FadeIn(m, shift=UP * 0.08) for m in r], rt=0.5, sfx="tick")

            self.at("idea", "One")
            self.clear(rt=0.6)
            self.at("idea", "compression")
            big = T("Compression = Prediction", 60, IVORY, MEDIUM).move_to([0, 0.45, 0])
            self.go(FadeIn(big, shift=UP * 0.12), rt=0.8, sfx="chime")
            self.at("idea", "exact")
            me = T("made exact", 36, SKY).move_to([0, -0.6, 0])
            self.go(FadeIn(me), rt=0.6)
            self.wait_to(self.t_of("idea", frac=1.0) + 0.9)
            self.clear(rt=0.6, sfx=None)
            card = VGroup(T(".omni", 110, IVORY, MEDIUM),
                          T("Open-Source Universal Neural Media Format", 34, MUTED),
                          Mo("github.com/evan1liu/omnicodec", 30, SKY)).arrange(DOWN, buff=0.45).move_to([0, 0.1, 0])
            self.cue("chime")
            self.play(FadeOut(self.header), FadeIn(card[0], shift=UP * 0.1), run_time=0.9)
            self.play(FadeIn(card[1]), FadeIn(card[2]), run_time=0.8)
            self.finish()


# =====================================================================================================
# STAGE: RENDER, ASSEMBLE & VERIFY
# =====================================================================================================
def _chapter_mp4(ch: int, quality: str) -> Path:
    h_map = {"l": "480", "m": "720", "h": "1080"}
    base = WORK / "media" / "videos" / "render_3b1b_explainer"
    cand = base / f"{h_map[quality]}p{FPS}" / f"Chapter{ch}.mp4"
    if cand.exists():
        return cand
    # fallback if manim wrote default fps folder
    for p in sorted(base.glob(f"{h_map[quality]}p*/Chapter{ch}.mp4")):
        return p
    return cand


def stage_render(chapters, quality="h"):
    if not (SCN / "photo_orig_hero.png").exists():
        stage_prep()
    manim_bin = VENV_BIN / "manim"
    for ch in chapters:
        t0 = time.time()
        cmd = [
            manim_bin, f"-q{quality}", "--fps", str(FPS),
            "--media_dir", str(WORK / "media"),
            str(Path(__file__).resolve()), f"Chapter{ch}",
        ]
        print(f"[render] Chapter{ch} (-q{quality}, {FPS}fps)...", flush=True)
        run(cmd)
        print(f"[render] Chapter{ch} done in {time.time() - t0:.1f}s -> {_chapter_mp4(ch, quality)}", flush=True)


def _synth_sfx(kind: str, idx: int = 0):
    import numpy as np
    from scipy import signal as sps

    if kind == "chime":
        t = np.linspace(0, 0.55, int(0.55 * SR), dtype=np.float32)
        s = (
            0.55 * np.sin(2 * np.pi * 523.25 * t)
            + 0.35 * np.sin(2 * np.pi * 783.99 * t)
            + 0.25 * np.sin(2 * np.pi * 1046.5 * t)
        ) * np.exp(-t * 6.5)
        return (s / (np.max(np.abs(s)) + 1e-6) * 0.14).astype(np.float32)
    if kind == "swoosh":
        n = int(0.32 * SR)
        t = np.linspace(0, 0.32, n, dtype=np.float32)
        rng = np.random.default_rng(77 + idx)
        b, a = sps.butter(2, [400 / (SR / 2), 2600 / (SR / 2)], btype="band")
        s = sps.lfilter(b, a, rng.normal(0, 1, n)).astype(np.float32) * (
            np.maximum(0.0, np.sin(np.pi * t / 0.32)) ** 1.5
        )
        return (s / (np.max(np.abs(s)) + 1e-6) * 0.09).astype(np.float32)
    if kind in ("draw", "flow"):
        n = int(0.18 * SR)
        t = np.linspace(0, 0.18, n, dtype=np.float32)
        f = 420.0 + 180.0 * (t / 0.18)
        s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.maximum(0.0, np.sin(np.pi * t / 0.18))
        return (s * 0.055).astype(np.float32)
    if kind == "bar":
        n = int(0.12 * SR)
        t = np.linspace(0, 0.12, n, dtype=np.float32)
        f = 340.0 * (1.06 ** (idx % 8))
        s = np.sin(2 * np.pi * f * t) * np.exp(-t * 28.0)
        return (s * 0.09).astype(np.float32)
    if kind == "pop":
        n = int(0.10 * SR)
        t = np.linspace(0, 0.10, n, dtype=np.float32)
        s = np.sin(2 * np.pi * (560.0 * np.exp(-t * 16.0) + 220.0) * t) * np.exp(-t * 36.0)
        return (s * 0.095).astype(np.float32)
    # tick
    n = int(0.06 * SR)
    t = np.linspace(0, 0.06, n, dtype=np.float32)
    s = np.sin(2 * np.pi * 1180.0 * t) * np.exp(-t * 65.0)
    return (s * 0.07).astype(np.float32)


def _synth_ambient_bed(n_samples: int):
    """Warm, unobtrusive 3b1b / Welch-Labs ambient synth pad in D minor / F major (48 kHz stereo)."""
    import numpy as np

    t = np.arange(n_samples, dtype=np.float32) / float(SR)
    chords = [
        (146.83, 220.00, 261.63, 329.63),  # Dm9
        (116.54, 174.61, 220.00, 293.66),  # Bbmaj7
        (174.61, 220.00, 261.63, 349.23),  # Fmaj7
        (130.81, 196.00, 246.94, 329.63),  # Cmaj9
    ]
    bar_s = 8.0
    out_l = np.zeros(n_samples, dtype=np.float32)
    out_r = np.zeros(n_samples, dtype=np.float32)
    seg_n = int(bar_s * SR)
    xf = int(1.5 * SR)
    for start in range(0, n_samples, seg_n):
        end = min(n_samples, start + seg_n)
        L = end - start
        ci = (start // seg_n) % len(chords)
        ts = t[start:end]
        pad_l = np.zeros(L, dtype=np.float32)
        pad_r = np.zeros(L, dtype=np.float32)
        for fi, freq in enumerate(chords[ci]):
            det = 1.0 + (fi - 1.5) * 0.0014
            pad_l += 0.25 * np.sin(2 * np.pi * freq * ts) + 0.08 * np.sin(2 * np.pi * freq * 2.0 * ts)
            pad_r += 0.25 * np.sin(2 * np.pi * freq * det * ts + 0.4) + 0.08 * np.sin(
                2 * np.pi * freq * 2.0 * ts + 0.2
            )
        env = np.ones(L, dtype=np.float32)
        fl = min(L // 2, xf)
        if fl > 4:
            env[:fl] *= np.linspace(0.25, 1.0, fl, dtype=np.float32)
            env[-fl:] *= np.linspace(1.0, 0.25, fl, dtype=np.float32)
        out_l[start:end] += pad_l * env
        out_r[start:end] += pad_r * env
    stereo = np.stack([out_l, out_r], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    return (stereo / peak * 0.048).astype(np.float32)


def stage_assemble(chapters, quality="h"):
    import numpy as np
    import soundfile as sf

    meta = load_json(WORK / "voice.json")
    part_mp4s = []
    for ch in chapters:
        vid_p = _chapter_mp4(ch, quality)
        if not vid_p.exists():
            raise FileNotFoundError(f"Missing rendered video for Chapter {ch}: {vid_p}")
        ch_meta = meta[str(ch)]
        dur = ffprobe_duration(vid_p)
        n_tot = int(round(dur * SR))
        mix = _synth_ambient_bed(n_tot)

        # Overlay voiceover starting at intro with gentle bed ducking
        v_wav, sr = sf.read(ch_meta["wav"], dtype="float32")
        assert sr == SR
        v0 = int(round(ch_meta["intro"] * SR))
        vn = min(len(v_wav), n_tot - v0)
        if vn > 0:
            mix[v0 : v0 + vn] *= 0.45
            mix[v0 : v0 + vn, 0] += v_wav[:vn] * 0.94
            mix[v0 : v0 + vn, 1] += v_wav[:vn] * 0.94

        # Overlay listening clips (e.g. Chapter 3 Figaro excerpt) with clean bed mute + fade
        for clip in ch_meta.get("clips", []):
            c_wav, csr = sf.read(clip["path"], dtype="float32")
            assert csr == SR
            if c_wav.ndim == 1:
                c_wav = np.stack([c_wav, c_wav], axis=1)
            c0 = int(round((ch_meta["intro"] + float(clip["start"])) * SR))
            cn = min(len(c_wav), n_tot - c0)
            if c0 >= 0 and cn > 0:
                fade = min(int(0.08 * SR), cn // 4)
                c_env = np.ones((cn, 1), dtype=np.float32)
                if fade > 2:
                    c_env[:fade, 0] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    c_env[-fade:, 0] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
                # Duck ambient bed silently under listening clip
                pad_f = min(int(0.25 * SR), c0)
                mix[c0 : c0 + cn] *= 0.0
                if pad_f > 2:
                    mix[c0 - pad_f : c0] *= np.linspace(1.0, 0.0, pad_f, dtype=np.float32)[:, None]
                    end_f = min(int(0.25 * SR), n_tot - (c0 + cn))
                    if end_f > 2:
                        mix[c0 + cn : c0 + cn + end_f] *= np.linspace(0.0, 1.0, end_f, dtype=np.float32)[:, None]
                mix[c0 : c0 + cn] += c_wav[:cn, :2] * c_env * 0.85

        # Overlay tactile SFX cues at exact Manim animation timestamps
        cues_p = WORK / f"cues_ch{ch}.json"
        if cues_p.exists():
            for ci, c in enumerate(load_json(cues_p)):
                s = _synth_sfx(c.get("kind", "tick"), idx=ci)
                i0 = int(round(float(c["t"]) * SR))
                n = min(len(s), n_tot - i0)
                if 0 <= i0 < n_tot and n > 0:
                    mix[i0 : i0 + n, 0] += s[:n]
                    mix[i0 : i0 + n, 1] += s[:n]

        peak = float(np.max(np.abs(mix)))
        if peak > 0.88:
            mix = mix * (0.88 / peak)
        ch_wav = WORK / f"ch{ch}_final.wav"
        sf.write(ch_wav, np.clip(mix, -0.95, 0.95).astype(np.float32), SR, subtype="PCM_16")
        ch_mp4 = WORK / f"ch{ch}_muxed.mp4"
        run([
            FFMPEG, "-y", "-loglevel", "error", "-i", vid_p, "-i", ch_wav,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2",
            "-shortest", str(ch_mp4),
        ])
        part_mp4s.append(ch_mp4)

    concat_txt = WORK / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p}'" for p in part_mp4s) + "\n")
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    run([
        FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-c", "copy", "-movflags", "+faststart", str(OUT_MP4),
    ])
    print(f"[assemble] WROTE {OUT_MP4} ({ffprobe_duration(OUT_MP4):.2f}s, {OUT_MP4.stat().st_size/1e6:.2f} MB)", flush=True)


def stage_verify():
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    dur = ffprobe_duration(OUT_MP4)
    vol = subprocess.run(
        [FFMPEG, "-i", str(OUT_MP4), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    peaks = [ln.strip() for ln in vol.splitlines() if "max_volume" in ln or "mean_volume" in ln]
    print(f"[verify] {OUT_MP4.name}: {dur:.2f}s | {OUT_MP4.stat().st_size/1e6:.2f} MB | {' | '.join(peaks)}", flush=True)
    sheet = VERIFY_DIR / "welch_labs_sheet.png"
    run([
        FFMPEG, "-y", "-loglevel", "error", "-i", str(OUT_MP4),
        "-vf", f"fps=20/{max(1.0, dur):.2f},scale=480:270,tile=5x4",
        "-frames:v", "1", str(sheet),
    ])
    print(f"[verify] saved contact sheet -> {sheet}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["neural", "neural-inner", "tts", "prep", "render", "assemble", "verify", "all"],
        default="all",
    )
    ap.add_argument("--parts", nargs="*", default=["photo", "audio", "video", "desync"])
    ap.add_argument("--chapters", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    ap.add_argument("-q", "--quality", choices=["l", "m", "h"], default="h")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.stage == "neural-inner":
        stage_neural_inner(args.parts)
        return
    if args.stage in ("neural", "all"):
        stage_neural(args.parts)
    if args.stage in ("tts", "all"):
        stage_tts(args.chapters, force=args.force)
    if args.stage in ("prep", "all"):
        stage_prep()
    if args.stage in ("render", "all"):
        stage_render(args.chapters, quality=args.quality)
    if args.stage in ("assemble", "all"):
        stage_assemble(args.chapters, quality=args.quality)
    if args.stage in ("verify", "all"):
        stage_verify()


if __name__ == "__main__":
    main()
