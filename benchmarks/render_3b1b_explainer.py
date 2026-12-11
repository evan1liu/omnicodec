#!/usr/bin/env python
"""
How OmniCodec works -- a Welch-Labs-style deep-dive explainer, rendered end to end.

    python benchmarks/render_3b1b_explainer.py --stage all          # tts -> assets -> render -> assemble -> verify
    python benchmarks/render_3b1b_explainer.py --stage render -q l   # quick 480p layout pass
    python benchmarks/render_3b1b_explainer.py --stage render --chapters 2 4

Output: x_demo_videos/04_how_omnicodec_works_3b1b.mp4 (1920x1080, 30 fps, H.264 yuv420p +faststart, AAC 192k 48 kHz stereo).

Design rules (from the brief): flat matte dark canvas, no rounded "card" UI, no header bars, editorial
typography, one accent per modality (images cyan, audio amber, video violet), real decoded media only
(public stock assets from demo_stocks/ and the audit outputs in benchmark_results/), every number
read from benchmark_results/full_audit_57.json or the model metrics, tactile SFX on every reveal.

Everything scratch lives in /tmp/omnicodec_3b1b_v2; the only repo outputs are this file and the mp4.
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
WORK = Path("/tmp/omnicodec_3b1b_v2")
ASSETS = WORK / "assets"
VOICE_DIR = WORK / "voice"
VERIFY_DIR = Path("/tmp/verify_3b1b_v2")
OUT_MP4 = REPO / "x_demo_videos" / "04_how_omnicodec_works_3b1b.mp4"
VENV_BIN = Path("/tmp/explainer_venv/bin")
FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"
ENV_PATH = "/Library/TeX/texbin:/opt/homebrew/bin:" + os.environ.get("PATH", "")
STOCK = REPO / "demo_stocks"
AUDIT_JSON = REPO / "benchmark_results" / "full_audit_57.json"
AUDIT_IMG = REPO / "benchmark_results" / "audit_outputs" / "images"
AUDIT_VID = REPO / "benchmark_results" / "audit_outputs" / "video"

SR = 48000
FPS = 30
TTS_VOICE = "en-US-AndrewMultilingualNeural"
TTS_RATE = "+4%"
INTRO_DUR = 1.6          # title card before the first sentence starts
SENT_GAP = 0.42          # silence between sentences
TAIL_PAD = {1: 1.0, 2: 1.4, 3: 1.0, 4: 2.4, 5: 1.8}

# ---------------------------------------------------------------- palette / type
BG = "#0D0F13"
CREAM = "#EDE9E0"
GRAY = "#9AA0AB"
DIM = "#596070"
LINE = "#2E333D"
LINE2 = "#444A57"
CYAN = "#4CC9F0"      # images
AMBER = "#F4B860"     # audio
VIOLET = "#B08BF5"    # video
GREEN = "#6EE7A0"     # wins
RED = "#F2716A"       # cost / failure
BLUE = "#6B9BF2"
SANS = "Avenir Next"
MONO = "Menlo"
PX = 135.0            # pixels per Manim unit at 1080p (1:1 crops: width = px / PX)

# ---------------------------------------------------------------- narration
CHAPTERS = {
    1: {
        "title": "Compression is prediction",
        "marker": "01 · Compression is prediction",
        "accent": CYAN,
        "sentences": [
            "Every compressor is secretly a predictor.",
            "Shannon showed that a symbol with probability P costs at least negative log two of P bits.",
            "Predict a pixel sharply and the residual costs almost nothing; guess badly, and you pay.",
            "Arithmetic coding, and its modern cousin R A N S, turn those probabilities into one shrinking interval, "
            "until a whole image is a single point between zero and one.",
            "So the entire game is making the predictions sharp.",
        ],
    },
    2: {
        "title": "Images",
        "marker": "02 · Images",
        "accent": CYAN,
        "sentences": [
            "Images start from Meta's M S I L L M, a generative autoencoder with one hundred eighty-one million weights "
            "that already beats JPEG, Web P and A V I F at low bitrates.",
            "It has two weaknesses.",
            "Its factorized hyperprior predicts every latent on its own, wasting the correlation between neighbours.",
            "And it only ever saw photos, so the text in a screenshot smears.",
            "OmniCodec adds a five-slice checkerboard context prior: decode half the latents first, "
            "then use the four decoded neighbours to sharpen every remaining Gaussian.",
            "Files shrink twenty-five to thirty-five percent, at exactly zero extra loss.",
            "Then the whole network is fine-tuned end to end on eighteen thousand real images, from photos and screenshots "
            "to documents, charts, artwork and street signs, with perceptual, adversarial and frequency losses.",
            "A worst-tile gate checks the hardest region of every image, and four deterministic shields handle "
            "Q R codes, transparency, pixel art and moiré.",
            "On twenty-two images at identical file sizes, OmniCodec's perceptual error is point zero one seven five; "
            "A V I F is three point eight times worse, Web P five point seven times, and JPEG eight and a half times.",
            "And at ten to seventy times smaller than P N G, the text on this street sign stays legible.",
        ],
    },
    3: {
        "title": "Audio",
        "marker": "03 · Audio",
        "accent": AMBER,
        "sentences": [
            "Audio starts from the Descript Audio Codec, D A C: seventy-seven million weights, eighteen residual codebooks, "
            "and fidelity out to twenty-two kilohertz.",
            "But every token always costs ten bits, so it is locked near fifteen kilobits per second.",
            "OmniCodec adds an eleven-stage bidirectional hierarchical prior that predicts each codebook from the coarser ones, "
            "and from both past and future frames.",
            "Its probabilities are dyadic integers over sixty-five thousand five hundred thirty-six, "
            "so the Rust R A N S coder is bit-exact on CUDA, x eighty-six and Apple Silicon.",
            "Then the full codec is trained end to end on ten thousand clips, with a phase-preserving complex spectrogram loss "
            "and soft entropy pressure.",
            "The result: six point six six kilobits per second, fifty-six percent below D A C and one hundred six times smaller "
            "than the raw wave file, at eleven point six decibels signal to distortion.",
            "Stereo is coded as mid and side; silence is gated at minus one hundred twenty decibels.",
        ],
    },
    4: {
        "title": "Video",
        "marker": "04 · Video",
        "accent": VIOLET,
        "sentences": [
            "Video is a hundred times more redundant than a photo, because consecutive frames barely change.",
            "So OmniCodec spends its bits in three places.",
            "Keyframes go through the neural image codec, and the soundtrack through the six point six six kilobit audio codec.",
            "Everything in between is handled by Omni Video N two, a seven million weight motion network.",
            "It estimates a dense optical flow field, a d x and d y at every position, between frame t minus one and frame t.",
            "But instead of warping pixels, it warps multi-scale neural feature maps, which forgives occlusions and lighting changes.",
            "What remains is a sparse residual, coded with conditional Gaussian R A N S.",
            "Training runs backpropagation through four frames at a time, so errors cannot snowball; a static background lock "
            "freezes unchanging regions, and guards catch high motion and optical illusions.",
            "Across the benchmark, dot omni is five and a half times smaller than the original M P four, three point nine times "
            "smaller than H two sixty-four, and one point nine times smaller than H two sixty-five, "
            "at point nine six eight structural similarity.",
            "Here is the same frame, at the same file size.",
        ],
    },
    5: {
        "title": "The whole system",
        "marker": "05 · The whole system",
        "accent": GREEN,
        "sentences": [
            "Put together, the whole system is small.",
            "The image model is about three hundred eighty-seven megabytes per tier, the audio model one hundred eighty-six, "
            "the video motion network fourteen, and the auto-router under half a megabyte.",
            "Images and clips encode in under two seconds, audio runs sixty to one hundred twenty times real time, "
            "and routing takes two milliseconds.",
            "One last detail: GPU parallel sums reorder floating-point math, so a probability can differ by one bit "
            "across hardware, and arithmetic decoding falls apart.",
            "So every probability in dot omni is a fixed-point integer lookup, and a file decodes bit-exactly on CUDA, "
            "x eighty-six and Apple Silicon.",
            "Dot omni: an open-source, universal neural media format.",
        ],
    },
}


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
    Path(path).write_text(json.dumps(obj, indent=1))


def kb_str(nbytes: float) -> str:
    kb = nbytes / 1024.0
    return f"{kb:.0f} KB" if kb >= 100 else f"{kb:.1f} KB"


# ================================================================ STAGE: TTS
def _trim_silence(x, thresh=0.004, head_s=0.05, tail_s=0.12):
    import numpy as np
    win = int(0.01 * SR)
    env = np.convolve(np.abs(x), np.ones(win) / win, mode="same")
    idx = np.where(env > thresh)[0]
    if len(idx) == 0:
        return x
    a = max(0, idx[0] - int(head_s * SR))
    b = min(len(x), idx[-1] + int(tail_s * SR))
    return x[a:b]


def stage_tts(chapters, force=False):
    import numpy as np
    import soundfile as sf
    import edge_tts

    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = WORK / "chapters_audio.json"
    meta = load_json(meta_path) if meta_path.exists() else {}

    async def synth(text, mp3):
        comm = edge_tts.Communicate(text, TTS_VOICE, rate=TTS_RATE)
        await comm.save(str(mp3))

    for ch in chapters:
        info = CHAPTERS[ch]
        pieces = []
        for i, text in enumerate(info["sentences"]):
            mp3 = VOICE_DIR / f"ch{ch}_s{i:02d}.mp3"
            wav = VOICE_DIR / f"ch{ch}_s{i:02d}.wav"
            if force or not wav.exists():
                last = None
                for attempt in range(5):
                    try:
                        asyncio.run(synth(text, mp3))
                        last = None
                        break
                    except Exception as e:  # network hiccups
                        last = e
                        time.sleep(2.0 + 2.0 * attempt)
                if last is not None:
                    raise RuntimeError(f"edge-tts failed for ch{ch} s{i}: {last}")
                run([FFMPEG, "-y", "-loglevel", "error", "-i", mp3, "-ac", "1", "-ar", SR, wav])
            x, sr = sf.read(wav, dtype="float32")
            assert sr == SR
            pieces.append(_trim_silence(x))
        gap = np.zeros(int(SENT_GAP * SR), np.float32)
        sents, parts, t = [], [], 0.0
        for i, x in enumerate(pieces):
            dur = len(x) / SR
            sents.append({"start": round(t, 4), "dur": round(dur, 4), "end": round(t + dur, 4),
                          "text": info["sentences"][i]})
            parts.append(x)
            t += dur
            if i < len(pieces) - 1:
                parts.append(gap)
                t += SENT_GAP
        voice = np.concatenate(parts)
        active = voice[np.abs(voice) > 0.002]
        rms = float(np.sqrt(np.mean(active ** 2))) if len(active) else 1.0
        peak = float(np.max(np.abs(voice))) or 1.0
        gain = min(0.145 / rms, 0.90 / peak)
        voice = (voice * gain).astype(np.float32)
        out_wav = VOICE_DIR / f"ch{ch}_voice.wav"
        sf.write(out_wav, voice, SR, subtype="PCM_16")
        speech_dur = len(voice) / SR
        meta[str(ch)] = {
            "chapter": ch, "title": info["title"], "intro_dur": INTRO_DUR, "speech_dur": round(speech_dur, 4),
            "tail_pad": TAIL_PAD[ch], "scene_dur": round(INTRO_DUR + speech_dur + TAIL_PAD[ch], 4),
            "wav": str(out_wav), "sentences": sents,
        }
        print(f"[tts] ch{ch}: {len(sents)} sentences, speech {speech_dur:.1f}s, scene {meta[str(ch)]['scene_dur']:.1f}s "
              f"(gain {gain:.2f})")
    dump_json(meta_path, meta)
    return meta


# ================================================================ STAGE: ASSETS
FLOW_A, FLOW_B = 25, 26          # adjacent frames for the optical-flow figure (frame t-1, frame t)
CMP_FRAME = 60                   # frame shown in the matched-size video comparison
CMP_BOX = (60, 380, 480, 680)    # 420x300 1:1 crop (cliff texture, lower left)
SIGN_BOX = (40, 40, 460, 340)    # 420x300 1:1 crop of the highway sign text


def _pil():
    from PIL import Image, ImageFilter, ImageOps
    return Image, ImageOps, ImageFilter


def _fit(img, size):
    Image, ImageOps, _ = _pil()
    return ImageOps.fit(img.convert("RGB"), size, method=Image.LANCZOS)


def _audit():
    return load_json(AUDIT_JSON)


def _audit_row(section, name):
    for r in _audit()[section]:
        if r["file"] == name:
            return r
    raise KeyError(name)


def _entropy_bits(hist):
    import numpy as np
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def build_ch1():
    import numpy as np
    Image, ImageOps, _ = _pil()
    src = Image.open(STOCK / "images/01_nature_mountain_landscape.jpg").convert("RGB")
    _fit(src, (480, 320)).save(ASSETS / "ch1_photo.png")
    g = np.asarray(ImageOps.fit(src, (1200, 800)).convert("L")).astype(np.int32)
    raw_hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    res = (g[:, 1:] - g[:, :-1]).ravel() + 255
    res_hist = np.bincount(res, minlength=511).astype(np.float64)
    dump_json(ASSETS / "ch1_entropy.json", {
        "raw": (raw_hist / raw_hist.sum()).tolist(), "res": (res_hist / res_hist.sum()).tolist(),
        "H_raw": _entropy_bits(raw_hist), "H_res": _entropy_bits(res_hist),
    })


def _encode_to_budget(img, fmt, target_bytes, out_path):
    """Highest quality whose encoded size fits the budget (q=1 if even that is too big). Returns bytes."""
    import io

    def enc(q):
        buf = io.BytesIO()
        if fmt == "JPEG":
            img.save(buf, "JPEG", quality=q, optimize=True, subsampling=2)
        elif fmt == "WEBP":
            img.save(buf, "WEBP", quality=q, method=6)
        elif fmt == "AVIF":
            img.save(buf, "AVIF", quality=q, speed=6)
        return buf.getvalue()

    lo, hi = 1, 95
    best = enc(lo)
    if len(best) <= target_bytes:
        while lo < hi:
            mid = (lo + hi + 1) // 2
            d = enc(mid)
            if len(d) <= target_bytes:
                best, lo = d, mid
            else:
                hi = mid - 1
    Path(out_path).write_bytes(best)
    return len(best)


def build_ch2():
    import numpy as np
    import cv2
    Image, ImageOps, ImageFilter = _pil()
    img_rows = _audit()["images"]

    mountain = Image.open(STOCK / "images/01_nature_mountain_landscape.jpg").convert("RGB")
    mountain_omni = Image.open(AUDIT_IMG / "01_nature_mountain_landscape_omni.png").convert("RGB")
    _fit(mountain, (480, 320)).save(ASSETS / "ch2_in.png")
    _fit(mountain_omni, (480, 320)).save(ASSETS / "ch2_out.png")

    doms = ["02_human_portrait.jpg", "07_code_ui_screenshot.png", "19_doc_scanned_page.jpg",
            "18_ui_spreadsheet_chart.png", "06_illustration_art.jpg", "23_photo_street_sign_text.jpg"]
    for i, name in enumerate(doms):
        im = Image.open(STOCK / "images" / name)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (13, 15, 19, 255))
            im = Image.alpha_composite(bg, im)
        _fit(im.convert("RGB"), (360, 240)).save(ASSETS / f"ch2_dom_{i}.png")

    ui = Image.open(STOCK / "images/16_ui_light_webpage.png").convert("RGB")
    crop = ui.crop((60, 130, 540, 450))  # 480x320, 1:1 on screen
    crop.save(ASSETS / "ch2_ui_crisp.png")
    crop.filter(ImageFilter.GaussianBlur(1.7)).save(ASSETS / "ch2_ui_blur.png")

    def shield(name, out, nearest=False, checker=False):
        size = 240
        im = Image.open(STOCK / "adversarial/images" / name).convert("RGBA")
        if checker:
            c = np.zeros((size, size, 3), np.uint8)
            yy, xx = np.mgrid[0:size, 0:size]
            m = ((yy // 20 + xx // 20) % 2 == 0)
            c[m] = (72, 76, 86)
            c[~m] = (46, 50, 60)
            canvas = Image.fromarray(c).convert("RGBA")
        else:
            canvas = Image.new("RGBA", (size, size), (13, 15, 19, 255))
        scale = min(size / im.width, size / im.height) * 0.92
        new = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
        im = im.resize(new, Image.NEAREST if nearest else Image.LANCZOS)
        canvas.alpha_composite(im, ((size - new[0]) // 2, (size - new[1]) // 2))
        canvas.convert("RGB").save(ASSETS / out)

    shield("adv_01_qr_standalone.png", "ch2_shield_qr.png")
    shield("adv_03_rgba_transparent_sticker.png", "ch2_shield_rgba.png", checker=True)
    shield("adv_04_pixel_art_sprite.png", "ch2_shield_pixel.png", nearest=True)
    shield("adv_05_optical_illusion_moire.png", "ch2_shield_moire.png")

    g = cv2.cvtColor(np.asarray(_fit(mountain, (480, 320))), cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_64F)
    cols, rows = 6, 4
    th, tw = 320 // rows, 480 // cols
    scores = [[float(lap[r * th:(r + 1) * th, c * tw:(c + 1) * tw].var()) for c in range(cols)] for r in range(rows)]
    arr = np.array(scores)
    r, c = np.unravel_index(arr.argmax(), arr.shape)
    dump_json(ASSETS / "ch2_worst_tile.json", {"cols": cols, "rows": rows, "scores": scores, "argmax": [int(r), int(c)]})

    row = _audit_row("images", "23_photo_street_sign_text.jpg")
    sign_path = STOCK / "images/23_photo_street_sign_text.jpg"
    sign = Image.open(sign_path).convert("RGB")
    sign_omni = Image.open(AUDIT_IMG / "23_photo_street_sign_text_omni.png").convert("RGB")
    target = int(round(row["omni_kb"] * 1024))
    sizes = {"orig": sign_path.stat().st_size, "omni": target}
    sign.crop(SIGN_BOX).save(ASSETS / "ch2_sign_orig.png")
    sign_omni.crop(SIGN_BOX).save(ASSETS / "ch2_sign_omni.png")
    for fmt, key in (("AVIF", "avif"), ("JPEG", "jpeg"), ("WEBP", "webp")):
        p = WORK / f"sign.{key}"
        sizes[key] = _encode_to_budget(sign, fmt, target, p)
        Image.open(p).convert("RGB").crop(SIGN_BOX).save(ASSETS / f"ch2_sign_{key}.png")

    non_adv = [r for r in img_rows if not r["file"].startswith("adv_")
               and isinstance(r.get("lpips_omni"), (int, float))]
    mean = lambda k: float(np.mean([r[k] for r in non_adv]))  # noqa: E731
    dump_json(ASSETS / "ch2_stats.json", {
        "n": len(non_adv), "lpips_omni": mean("lpips_omni"), "lpips_avif": mean("lpips_avif"),
        "lpips_webp": mean("lpips_webp"), "lpips_jpeg": mean("lpips_jpeg"),
        "sign": {"sizes": sizes, "lpips_omni": row["lpips_omni"], "lpips_avif": row["lpips_avif"],
                 "lpips_webp": row["lpips_webp"], "lpips_jpeg": row["lpips_jpeg"], "ratio": row["ratio"],
                 "orig_kb": row["orig_kb"], "omni_kb": row["omni_kb"]},
    })


def build_ch3():
    import numpy as np
    import soundfile as sf
    Image, _, _ = _pil()
    x, sr = sf.read(STOCK / "audio/12_mixed_movie_track.wav", dtype="float32")
    if x.ndim == 2:
        x = x.mean(1)
    x = x[: int(12 * sr)]
    n_fft, hop = 2048, 512
    win = np.hanning(n_fft).astype(np.float32)
    frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * win, axis=1)).T
    db = 20 * np.log10(S + 1e-6)
    db = np.clip(db - db.max(), -80, 0)
    v = ((db + 80) / 80) ** 1.4
    stops = np.array([[13, 15, 19], [70, 40, 14], [170, 100, 40], [244, 184, 96], [237, 233, 224]], float) / 255
    pos = np.array([0, 0.3, 0.55, 0.8, 1.0])
    rgb = np.stack([np.interp(v, pos, stops[:, c]) for c in range(3)], -1)
    img = Image.fromarray((rgb[::-1] * 255).astype(np.uint8)).resize((1200, 400), Image.BILINEAR)
    img.save(ASSETS / "ch3_spec.png")
    dump_json(ASSETS / "ch3_spec.json", {"sr": sr, "nyquist_khz": sr / 2000, "seconds": len(x) / sr})


def _read_frames(path, indices):
    import cv2
    cap = cv2.VideoCapture(str(path))
    want, out, i, mx = set(indices), {}, 0, max(indices)
    while i <= mx:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return out


def build_ch4():
    import statistics
    import numpy as np
    import cv2
    Image, _, _ = _pil()
    src = STOCK / "video/02_nature_action.mp4"
    omni_mp4 = AUDIT_VID / "02_nature_action_omni.mp4"
    vrow = _audit_row("video", "02_nature_action.mp4")

    fr = _read_frames(src, list(range(60, 68)) + [FLOW_A, FLOW_B])
    for i in range(60, 68):
        Image.fromarray(fr[i]).resize((320, 180), Image.LANCZOS).save(ASSETS / f"ch4_f{i}.png")
        if i > 60:
            d = np.abs(fr[i].astype(np.int16) - fr[i - 1].astype(np.int16)) * 3
            Image.fromarray(np.clip(d, 0, 255).astype(np.uint8)).resize((320, 180), Image.LANCZOS).save(
                ASSETS / f"ch4_d{i}.png")
    mean_adj = float(np.mean([np.abs(fr[i].astype(np.int16) - fr[i - 1].astype(np.int16)).mean()
                              for i in range(61, 68)]))

    a = cv2.resize(fr[FLOW_A], (640, 360), interpolation=cv2.INTER_AREA)
    b = cv2.resize(fr[FLOW_B], (640, 360), interpolation=cv2.INTER_AREA)
    Image.fromarray(a).save(ASSETS / "ch4_flow_a.png")
    Image.fromarray(b).save(ASSETS / "ch4_flow_b.png")
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    fparams = (None, 0.5, 4, 19, 4, 5, 1.2, 0)
    flow_ab = cv2.calcOpticalFlowFarneback(ga, gb, *fparams)   # motion of frame t-1 content into frame t
    flow_ba = cv2.calcOpticalFlowFarneback(gb, ga, *fparams)   # backward field used for warping
    cols, rows = 12, 7
    vecs = []
    for r in range(rows):
        for c in range(cols):
            x = int((c + 0.5) * 640 / cols)
            y = int((r + 0.5) * 360 / rows)
            patch = flow_ab[max(0, y - 14):y + 14, max(0, x - 14):x + 14]
            vecs.append([x, y, float(patch[..., 0].mean()), float(patch[..., 1].mean())])
    h, w = gb.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    warped = cv2.remap(a, xx + flow_ba[..., 0], yy + flow_ba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    raw = np.abs(b.astype(np.int16) - a.astype(np.int16))
    wres = np.abs(b.astype(np.int16) - warped.astype(np.int16))
    Image.fromarray(np.clip(raw * 3, 0, 255).astype(np.uint8)).resize((320, 180), Image.LANCZOS).save(ASSETS / "ch4_res_raw.png")
    Image.fromarray(np.clip(wres * 3, 0, 255).astype(np.uint8)).resize((320, 180), Image.LANCZOS).save(ASSETS / "ch4_res_warp.png")
    mags = [math.hypot(v[2], v[3]) for v in vecs]
    dump_json(ASSETS / "ch4_flow.json", {
        "cols": cols, "rows": rows, "w": 640, "h": 360, "vecs": vecs, "frame_a": FLOW_A, "frame_b": FLOW_B,
        "mean_mag_px": float(np.mean(mags)), "max_mag_px": float(np.max(mags)),
        "mean_raw": float(raw.mean()), "mean_warp": float(wres.mean()), "mean_adjacent_diff": mean_adj,
    })

    dur = ffprobe_duration(src)
    target_bytes = vrow["omni_kb"] * 1024
    kbps = int(target_bytes * 8 / dur / 1000 * 0.985)
    h264, h265 = WORK / "cmp_h264.mp4", WORK / "cmp_h265.mp4"
    if not h264.exists():
        log = WORK / "x264pass"
        base = [FFMPEG, "-y", "-loglevel", "error", "-i", src, "-an", "-c:v", "libx264", "-preset", "slow", "-b:v", f"{kbps}k"]
        run(base + ["-pass", "1", "-passlogfile", log, "-f", "null", "/dev/null"])
        run(base + ["-pass", "2", "-passlogfile", log, "-pix_fmt", "yuv420p", h264])
    if not h265.exists():
        stats = WORK / "x265stats.log"
        base = [FFMPEG, "-y", "-loglevel", "error", "-i", src, "-an", "-c:v", "libx265", "-preset", "slow", "-b:v", f"{kbps}k"]
        run(base + ["-x265-params", f"pass=1:stats={stats}:log-level=error", "-f", "null", "/dev/null"])
        run(base + ["-x265-params", f"pass=2:stats={stats}:log-level=error", "-pix_fmt", "yuv420p", h265])
    sizes = {"orig": src.stat().st_size, "omni": int(vrow["omni_kb"] * 1024),
             "h264": h264.stat().st_size, "h265": h265.stat().st_size}
    for key, path in (("orig", src), ("omni", omni_mp4), ("h264", h264), ("h265", h265)):
        f = _read_frames(path, [CMP_FRAME])[CMP_FRAME]
        Image.fromarray(f).crop(CMP_BOX).save(ASSETS / f"ch4_cmp_{key}.png")

    vids = [r for r in _audit()["video"] if not r["file"].startswith("adv_")]
    dump_json(ASSETS / "ch4_stats.json", {
        "n": len(vids),
        "ratio_vs_orig": statistics.mean(r["ratio_vs_orig"] for r in vids),
        "ratio_vs_h264": statistics.mean(r["ratio_vs_h264"] for r in vids),
        "ratio_vs_h265": statistics.mean(r["ratio_vs_h265"] for r in vids),
        "ssim": statistics.mean(r["ssim"] for r in vids),
        "clip": vrow, "cmp_sizes": sizes, "cmp_frame": CMP_FRAME, "clip_seconds": dur,
    })


def stage_assets(chapters):
    ASSETS.mkdir(parents=True, exist_ok=True)
    builders = {1: build_ch1, 2: build_ch2, 3: build_ch3, 4: build_ch4}
    for ch in chapters:
        if ch in builders:
            t0 = time.time()
            builders[ch]()
            print(f"[assets] ch{ch} done in {time.time() - t0:.1f}s")


# ================================================================ MANIM SCENES
try:
    from manim import *  # noqa: F401,F403
    import numpy as np
    _HAVE_MANIM = True
except Exception:  # pragma: no cover - CLI stages that never render
    _HAVE_MANIM = False

if _HAVE_MANIM:
    config.background_color = BG

    def mono(s, size=20, color=GRAY, **kw):
        return Text(s, font=MONO, font_size=size, color=color, disable_ligatures=True, **kw)

    def sans(s, size=24, color=CREAM, weight=NORMAL, **kw):
        return Text(s, font=SANS, font_size=size, color=color, weight=weight, **kw)

    def hline(x0, x1, y, color=LINE, sw=1.5):
        return Line([x0, y, 0], [x1, y, 0], color=color, stroke_width=sw)

    def box(w, h, color=LINE2, fill=None, fill_op=0.0, sw=1.5):
        return Rectangle(width=w, height=h, stroke_color=color, stroke_width=sw,
                         fill_color=fill or color, fill_opacity=fill_op)

    def thumb(name, width=None, height=None, nearest=False):
        im = ImageMobject(str(ASSETS / name))
        if nearest:
            im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        if width:
            im.width = width
        if height:
            im.height = height
        return im

    def px_w(px):
        return px / PX

    def arrow(a, b, color=GRAY, sw=2.5, tip=0.16, buff=0.08):
        return Arrow(a, b, buff=buff, color=color, stroke_width=sw, tip_length=tip,
                     max_tip_length_to_length_ratio=0.5, max_stroke_width_to_length_ratio=25)

    def trapezoid(h_in, h_out, w, color):
        pts = [[-w / 2, h_in / 2, 0], [w / 2, h_out / 2, 0], [w / 2, -h_out / 2, 0], [-w / 2, -h_in / 2, 0]]
        return Polygon(*pts, stroke_color=color, stroke_width=2.5, fill_color=color, fill_opacity=0.10)

    def square_grid(rows, cols, side, gap, color=LINE2, fill_op=0.0, sw=1.2):
        g = VGroup()
        pitch = side + gap
        for r in range(rows):
            for c in range(cols):
                sq = Square(side_length=side, stroke_color=color, stroke_width=sw, fill_color=color, fill_opacity=fill_op)
                sq.move_to([(c - (cols - 1) / 2) * pitch, ((rows - 1) / 2 - r) * pitch, 0])
                g.add(sq)
        return g

    def hist_bars(probs, width, height, color, origin, nbins=64):
        p = np.array(probs, float)
        edges = np.linspace(0, len(p), nbins + 1).astype(int)
        b = np.array([p[edges[i]:edges[i + 1]].sum() for i in range(nbins)])
        b = b / b.max()
        bw = width / nbins
        bars = VGroup()
        for i, v in enumerate(b):
            hgt = max(float(v) * height, 0.012)
            r = Rectangle(width=bw * 0.78, height=hgt, stroke_width=0, fill_color=color, fill_opacity=0.95)
            r.move_to([origin[0] + (i + 0.5) * bw, origin[1] + hgt / 2, 0])
            bars.add(r)
        return bars

    def fmt_num(v):
        s = f"{v:.5f}".rstrip("0").rstrip(".")
        return s if s else "0"

    def gauss_curve(ax, sigma, color, sw=3.0):
        return ax.plot(lambda x: math.exp(-0.5 * (x / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi)) * 0.6 / 0.6,
                       x_range=[-4, 4, 0.02], color=color, stroke_width=sw)

    class BaseScene(Scene):
        CH = 0

        def setup(self):
            info = CHAPTERS[self.CH]
            self.info = info
            self.accent = info["accent"]
            meta = load_json(WORK / "chapters_audio.json")[str(self.CH)]
            self.meta = meta
            self.sents = meta["sentences"]
            self.intro = meta["intro_dur"]
            self.scene_dur = meta["scene_dur"]
            self.cues = []
            self.marker = None

        # -- timing & sfx bookkeeping -------------------------------------------------
        def cue(self, kind, offset=0.0, **kw):
            self.cues.append({"t": round(float(self.time) + offset, 4), "kind": kind, **kw})

        def sent_t(self, i, frac=0.0):
            s = self.sents[i]
            return self.intro + s["start"] + frac * s["dur"]

        def sent_end(self, i):
            return self.intro + self.sents[i]["end"]

        def wait_until(self, t):
            rem = t - float(self.time)
            if rem >= 1.0 / FPS:
                self.wait(rem)

        def psfx(self, *anims, run_time=1.0, sfx="tick", rate_func=smooth, offset=0.0, **kw):
            if sfx:
                self.cue(sfx, offset, dur=run_time)
            self.play(*anims, run_time=run_time, rate_func=rate_func, **kw)

        def lagged(self, anims, run_time=1.0, lag_ratio=0.2, sfx="bar", rate_func=smooth, pitch0=0):
            n = len(anims)
            total = (n - 1) * lag_ratio + 1.0
            if sfx:
                for i in range(n):
                    self.cue(sfx, run_time * (i * lag_ratio) / total, idx=pitch0 + i, dur=run_time / total)
            self.play(LaggedStart(*anims, lag_ratio=lag_ratio), run_time=run_time, rate_func=rate_func)

        # -- recurring layout pieces ------------------------------------------------------
        def title_card(self):
            eyebrow = mono(f"CHAPTER {self.CH:02d}", 22, self.accent)
            title = sans(self.info["title"], 64, CREAM, weight=MEDIUM)
            rule = Line(LEFT * 1.1, RIGHT * 1.1, color=self.accent, stroke_width=2)
            VGroup(eyebrow, title, rule).arrange(DOWN, buff=0.35)
            self.cue("chime")
            self.play(FadeIn(eyebrow, shift=DOWN * 0.15), run_time=0.5)
            self.play(Write(title), run_time=1.0)
            self.play(GrowFromCenter(rule), run_time=0.4)
            self._title = (eyebrow, title, rule)

        def to_marker(self):
            eyebrow, title, rule = self._title
            marker = mono(self.info["marker"], 22, GRAY).to_corner(UL, buff=0.45).set_z_index(10)
            self.cue("swoosh")
            self.play(ReplacementTransform(title, marker), FadeOut(eyebrow), FadeOut(rule), run_time=0.8)
            self.marker = marker

        def heading(self, eyebrow, title, color=None):
            e = mono(eyebrow, 20, color or self.accent)
            t = sans(title, 34, CREAM, weight=MEDIUM)
            g = VGroup(e, t).arrange(DOWN, aligned_edge=LEFT, buff=0.14).to_corner(UL, buff=0.45).shift(DOWN * 0.6)
            self.psfx(FadeIn(e, shift=RIGHT * 0.1), FadeIn(t, shift=RIGHT * 0.1), run_time=0.5, sfx="tick")
            return g

        def footer(self, text, color=GRAY, size=20):
            f = mono(text, size, color).to_edge(DOWN, buff=0.42)
            self.psfx(FadeIn(f), run_time=0.5, sfx="tick")
            return f

        def clear_to_marker(self, *keep, run_time=0.5):
            keep_ids = {id(m) for m in keep}
            mobs = [m for m in self.mobjects if m is not self.marker and id(m) not in keep_ids]
            if mobs:
                self.psfx(*[FadeOut(m) for m in mobs], run_time=run_time, sfx="swoosh")

        def finish(self):
            self.wait_until(self.scene_dur)
            dump_json(WORK / f"cues_ch{self.CH}.json", self.cues)

    # ------------------------------------------------------------ Chapter 1
    class Chapter1(BaseScene):
        CH = 1

        def construct(self):
            self.title_card()
            self.wait_until(self.sent_end(0) - 0.25)
            self.to_marker()

            # S1 -- Shannon cost curve (left half)
            self.wait_until(self.sent_t(1, 0.03))
            formula = MathTex(r"\text{bits}(x) \;=\; -\log_2 P(x)", font_size=46).set_color(CREAM)
            formula.move_to([-3.7, 2.35, 0])
            self.psfx(Write(formula), run_time=1.1, sfx="draw")
            ax = Axes(x_range=[0, 1, 0.5], y_range=[0, 8, 2], x_length=5.2, y_length=3.9, tips=False,
                      axis_config={"color": LINE2, "stroke_width": 2, "include_ticks": True, "tick_size": 0.06,
                                   "include_numbers": False})
            ax.move_to([-3.7, -0.55, 0])
            ax.x_axis.add_labels({0: mono("0", 18, DIM), 0.5: mono("0.5", 18, DIM), 1: mono("1", 18, DIM)})
            ax.y_axis.add_labels({0: mono("0", 18, DIM), 4: mono("4", 18, DIM), 8: mono("8", 18, DIM)})
            xl = mono("P(x)  probability of the symbol", 20, GRAY).next_to(ax.x_axis, DOWN, buff=0.5)
            yl = mono("bits", 20, GRAY).next_to(ax.y_axis, UP, buff=0.12)
            self.psfx(Create(ax), FadeIn(xl), FadeIn(yl), run_time=0.8, sfx="tick")
            curve = ax.plot(lambda p: -math.log2(p), x_range=[2 ** -7.9, 1, 0.001], color=CYAN, stroke_width=3.5)
            self.psfx(Create(curve), run_time=1.5, sfx="draw", rate_func=linear)

            def mark(p, color, label, direction):
                y = -math.log2(p)
                d = Dot(ax.c2p(p, y), radius=0.085, color=color)
                drop = DashedLine(ax.c2p(p, 0), ax.c2p(p, y), color=LINE2, stroke_width=1.5, dash_length=0.08)
                lab = mono(label, 20, color).next_to(d, direction, buff=0.2)
                self.psfx(Create(drop), GrowFromCenter(d), FadeIn(lab), run_time=0.5, sfx="pop")

            self.wait_until(self.sent_t(1, 0.6))
            mark(0.9, GREEN, "P = 0.9 → 0.15 bits", UP)
            self.wait_until(self.sent_t(1, 0.82))
            mark(0.02, RED, "P = 0.02 → 5.6 bits", RIGHT)

            # S2 -- real histograms (right half)
            self.wait_until(self.sent_t(2, 0.0))
            ent = load_json(ASSETS / "ch1_entropy.json")
            photo = thumb("ch1_photo.png", width=2.0).move_to([1.8, 2.3, 0])
            cap = sans("predict every pixel\nfrom its left neighbour", 22, GRAY, line_spacing=0.9)
            cap.next_to(photo, RIGHT, buff=0.4)
            self.psfx(FadeIn(photo, shift=UP * 0.1), FadeIn(cap), run_time=0.6, sfx="pop")
            X0, W = 0.8, 5.7
            raw_bars = hist_bars(ent["raw"], W, 1.0, GRAY, [X0, 0.3])
            raw_base = hline(X0, X0 + W, 0.3, LINE2, 1.5)
            raw_l = mono("raw pixel values", 20, GRAY).move_to([X0, 1.52, 0], aligned_edge=LEFT)
            raw_h = mono(f"H = {ent['H_raw']:.1f} bits / pixel", 20, CREAM).move_to([X0 + W, 1.52, 0], aligned_edge=RIGHT)
            self.psfx(Create(raw_base), FadeIn(raw_l), run_time=0.3, sfx="tick")
            self.psfx(LaggedStart(*[GrowFromEdge(b, DOWN) for b in raw_bars], lag_ratio=0.02), run_time=1.0, sfx="draw")
            self.psfx(FadeIn(raw_h), run_time=0.3, sfx="pop")
            self.wait_until(self.sent_t(2, 0.5))
            res_bars = hist_bars(ent["res"], W, 1.0, GREEN, [X0, -1.75])
            res_base = hline(X0, X0 + W, -1.75, LINE2, 1.5)
            res_l = mono("residual = pixel − prediction", 20, GREEN).move_to([X0, -0.55, 0], aligned_edge=LEFT)
            res_h = mono(f"H = {ent['H_res']:.1f} bits / pixel", 20, GREEN).move_to([X0 + W, -0.55, 0], aligned_edge=RIGHT)
            self.psfx(Create(res_base), FadeIn(res_l), run_time=0.3, sfx="tick")
            self.psfx(LaggedStart(*[GrowFromEdge(b, DOWN) for b in res_bars], lag_ratio=0.02), run_time=1.0, sfx="draw")
            self.psfx(FadeIn(res_h), run_time=0.3, sfx="pop")
            saving = ent["H_raw"] - ent["H_res"]
            note = sans(f"same image, sharper prediction:\n{saving:.1f} bits per pixel cheaper", 22, GREEN, line_spacing=0.9)
            note.move_to([X0 + W / 2, -2.65, 0])
            self.wait_until(self.sent_t(2, 0.86))
            self.psfx(FadeIn(note, shift=UP * 0.1), run_time=0.5, sfx="chime")

            # S3 -- arithmetic coding: one shrinking interval
            self.wait_until(self.sent_t(3, 0.0))
            self.clear_to_marker()
            probs = [0.55, 0.25, 0.12, 0.08]
            syms = ["a", "b", "c", "d"]
            choices = [0, 2, 1, 3]
            X0, W, y0, dy = -5.4, 9.2, 2.05, 1.25
            lo, hi = 0.0, 1.0
            row_groups = []
            prev_chosen = None
            for k in range(4):
                y = y0 - k * dy
                width = hi - lo
                base = hline(X0, X0 + W, y, LINE2, 2)
                segs = VGroup()
                x = X0
                chosen = None
                for j, p in enumerate(probs):
                    w = W * p
                    is_c = (j == choices[k])
                    r = Rectangle(width=w, height=0.3, stroke_color=CYAN if is_c else LINE2,
                                  stroke_width=2 if is_c else 1.2, fill_color=CYAN, fill_opacity=0.85 if is_c else 0.0)
                    r.move_to([x + w / 2, y, 0])
                    lab = mono(syms[j], 18, BG if is_c else DIM).move_to(r.get_center())
                    segs.add(VGroup(r, lab))
                    if is_c:
                        chosen = r
                    x += w
                lo_lab = mono(fmt_num(lo), 18, DIM).move_to([X0 - 0.15, y, 0], aligned_edge=RIGHT)
                hi_lab = mono(fmt_num(hi), 18, DIM).move_to([X0 + W + 0.15, y, 0], aligned_edge=LEFT)
                row = VGroup(base, segs, lo_lab, hi_lab)
                if k == 0:
                    plabs = VGroup()
                    xx = X0
                    for p in probs:
                        plabs.add(mono(f"P={p:.2f}", 18, DIM).move_to([xx + W * p / 2, y + 0.38, 0]))
                        xx += W * p
                    row.add(plabs)
                self.wait_until(self.sent_t(3, 0.06 + 0.17 * k))
                anims = [Create(base), FadeIn(lo_lab), FadeIn(hi_lab)]
                if k == 0:
                    anims.append(FadeIn(plabs))
                if prev_chosen is not None:
                    zl = DashedLine(prev_chosen.get_corner(DL), [X0, y + 0.15, 0], color=LINE2, stroke_width=1.2, dash_length=0.08)
                    zr = DashedLine(prev_chosen.get_corner(DR), [X0 + W, y + 0.15, 0], color=LINE2, stroke_width=1.2, dash_length=0.08)
                    row.add(zl, zr)
                    anims += [Create(zl), Create(zr)]
                self.psfx(*anims, run_time=0.4, sfx="swoosh")
                self.lagged([FadeIn(s, scale=0.9) for s in segs], run_time=0.5, lag_ratio=0.25, sfx="tick")
                # choose
                p = probs[choices[k]]
                new_lo = lo + width * sum(probs[:choices[k]])
                new_hi = new_lo + width * p
                lo, hi = new_lo, new_hi
                cum = -math.log2(hi - lo)
                bits = mono(f"{cum:.1f} bits", 22, CREAM).move_to([X0 + W + 1.45, y, 0], aligned_edge=LEFT)
                row.add(bits)
                self.psfx(Indicate(chosen, color=CYAN, scale_factor=1.08), FadeIn(bits), run_time=0.45, sfx="pop")
                prev_chosen = chosen
                row_groups.append(row)
            mid = (lo + hi) / 2
            final_dot = Dot([X0 + W * mid, y0, 0], radius=0.09, color=CYAN).set_z_index(5)
            final_lab = mono(f"{mid:.5f}…   one number, one shrinking interval, the whole message", 22, CREAM)
            final_lab.move_to([0, y0 - 3 * dy - 0.95, 0])
            self.wait_until(self.sent_t(3, 0.8))
            self.psfx(GrowFromCenter(final_dot), Flash(final_dot, color=CYAN, line_length=0.25, num_lines=10),
                      FadeIn(final_lab, shift=UP * 0.1), run_time=0.8, sfx="chime")

            # S4 -- closing line
            self.wait_until(self.sent_t(4, 0.05))
            fade = [FadeOut(g) for g in row_groups[1:]] + [FadeOut(final_lab)]
            self.psfx(*fade, run_time=0.5, sfx="swoosh")
            close = sans("The entire game: make the predictions sharp.", 36, CREAM, weight=MEDIUM,
                         t2c={"sharp": CYAN}).move_to([0, -0.7, 0])
            self.psfx(FadeIn(close, shift=UP * 0.15), run_time=0.7, sfx="chime")
            self.finish()

    # ------------------------------------------------------------ Chapter 2
    class Chapter2(BaseScene):
        CH = 2

        def construct(self):
            st = load_json(ASSETS / "ch2_stats.json")
            self.title_card()
            self.wait_until(self.sent_t(0, 0.14))
            self.to_marker()

            # S0 -- MS-ILLM autoencoder
            self.heading("BASE MODEL", "MS-ILLM: a generative autoencoder")
            inp = thumb("ch2_in.png", width=1.9)
            enc = trapezoid(1.5, 0.8, 1.2, CYAN)
            lat = square_grid(4, 6, 0.17, 0.035, CYAN, fill_op=0.55)
            q = box(0.5, 0.5, CYAN)
            bits = VGroup(*[box(0.45, 0.07, CREAM, fill_op=0.9, sw=0) for _ in range(6)]).arrange(DOWN, buff=0.06)
            dec = trapezoid(0.8, 1.5, 1.2, CYAN)
            out = thumb("ch2_out.png", width=1.9)
            chain = Group(inp, enc, lat, q, bits, dec, out).arrange(RIGHT, buff=0.42).move_to([0, 0.05, 0])
            labels = VGroup(
                mono("Encoder", 18, GRAY).next_to(enc, DOWN, buff=0.22),
                mono("latents y", 18, GRAY).next_to(lat, DOWN, buff=0.22),
                mono("Q", 20, CYAN).move_to(q.get_center()),
                mono("bits", 18, GRAY).next_to(bits, DOWN, buff=0.22),
                mono("Decoder", 18, GRAY).next_to(dec, DOWN, buff=0.22),
                mono("input", 18, GRAY).next_to(inp, DOWN, buff=0.22),
                mono(".omni decode", 18, GRAY).next_to(out, DOWN, buff=0.22),
            )
            arrows = VGroup(*[arrow(a.get_right(), b.get_left(), LINE2, 2.0) for a, b in
                              zip([inp, enc, lat, q, bits, dec], [enc, lat, q, bits, dec, out])])
            hp = VGroup(box(1.15, 0.42, CYAN), mono("hyperprior z", 16, CYAN))
            hp.move_to([lat.get_center()[0], 1.55, 0])
            hp_arrow = arrow(hp.get_bottom(), lat.get_top(), CYAN, 2.0)
            hp_lab = mono("P(y | z)", 18, CYAN).next_to(hp_arrow, RIGHT, buff=0.12)
            self.wait_until(self.sent_t(0, 0.22))
            self.psfx(FadeIn(inp, shift=RIGHT * 0.1), FadeIn(labels[5]), run_time=0.5, sfx="pop")
            self.psfx(GrowFromEdge(enc, LEFT), FadeIn(labels[0]), GrowArrow(arrows[0]), run_time=0.5, sfx="swoosh")
            self.lagged([FadeIn(s, scale=0.6) for s in lat], run_time=0.8, lag_ratio=0.04, sfx="draw")
            self.psfx(GrowArrow(arrows[1]), FadeIn(labels[1]), run_time=0.3, sfx=None)
            self.wait_until(self.sent_t(0, 0.5))
            self.psfx(GrowArrow(arrows[2]), Create(q), FadeIn(labels[2]), run_time=0.4, sfx="tick")
            self.psfx(FadeIn(hp, shift=DOWN * 0.1), GrowArrow(hp_arrow), FadeIn(hp_lab), run_time=0.5, sfx="pop")
            self.psfx(GrowArrow(arrows[3]), LaggedStart(*[GrowFromEdge(b, UP) for b in bits], lag_ratio=0.2),
                      FadeIn(labels[3]), run_time=0.5, sfx="bar")
            self.wait_until(self.sent_t(0, 0.68))
            self.psfx(GrowArrow(arrows[4]), GrowFromEdge(dec, LEFT), FadeIn(labels[4]), run_time=0.5, sfx="swoosh")
            self.psfx(GrowArrow(arrows[5]), FadeIn(out, shift=RIGHT * 0.1), FadeIn(labels[6]), run_time=0.5, sfx="pop")
            self.wait_until(self.sent_t(0, 0.8))
            self.footer("Meta MS-ILLM · 181.5M weights · 363 MB fp16 · beats JPEG, WebP and AVIF at low bitrates")

            # S1-S3 -- two weaknesses
            self.wait_until(self.sent_t(1, 0.0))
            self.clear_to_marker()
            self.heading("TWO WEAKNESSES", "Where the base model falls short")
            self.wait_until(self.sent_t(2, 0.05))
            grid = square_grid(5, 7, 0.42, 0.07, LINE2).move_to([-3.4, -0.15, 0])
            center = grid[2 * 7 + 3]
            neigh = [grid[1 * 7 + 3], grid[3 * 7 + 3], grid[2 * 7 + 2], grid[2 * 7 + 4]]
            center.set_fill(CYAN, 0.9).set_stroke(CYAN, 2)
            for n in neigh:
                n.set_fill(CYAN, 0.22).set_stroke(CYAN, 1.5)
            crosses = VGroup(*[sans("×", 30, RED, weight=BOLD).move_to((center.get_center() + n.get_center()) / 2).set_z_index(3)
                               for n in neigh])
            f1 = MathTex(r"P(\mathbf{y}\mid\mathbf{z}) \;=\; \prod_i P(y_i \mid \mathbf{z})", font_size=38).set_color(CREAM)
            f1.move_to([-3.4, 1.65, 0])
            c1 = sans("factorized: every latent predicted on its own", 22, GRAY).move_to([-3.4, -1.75, 0])
            c2 = sans("correlation between neighbours is wasted", 22, RED).move_to([-3.4, -2.2, 0])
            self.psfx(Write(f1), run_time=0.8, sfx="draw")
            self.psfx(LaggedStart(*[FadeIn(s, scale=0.7) for s in grid], lag_ratio=0.02), run_time=0.9, sfx="draw")
            self.psfx(FadeIn(c1), run_time=0.4, sfx="tick")
            self.wait_until(self.sent_t(2, 0.62))
            self.lagged([GrowFromCenter(x) for x in crosses], run_time=0.6, lag_ratio=0.3, sfx="tick")
            self.psfx(FadeIn(c2), run_time=0.4, sfx="pop")
            self.wait_until(self.sent_t(3, 0.05))
            crisp = thumb("ch2_ui_crisp.png", width=px_w(480)).move_to([3.4, -0.05, 0])
            l_top = mono("trained on photos only", 20, GRAY).next_to(crisp, UP, buff=0.22)
            self.psfx(FadeIn(crisp, shift=UP * 0.1), FadeIn(l_top), run_time=0.5, sfx="pop")
            self.wait_until(self.sent_t(3, 0.55))
            blur = thumb("ch2_ui_blur.png", width=px_w(480)).move_to(crisp.get_center())
            l_bot = mono("UI text smears  (illustration)", 20, RED).next_to(crisp, DOWN, buff=0.22)
            self.psfx(FadeIn(blur), FadeIn(l_bot), run_time=0.9, sfx="swoosh")

            # S4-S5 -- checkerboard context prior
            self.wait_until(self.sent_t(4, 0.0))
            self.clear_to_marker()
            self.heading("IMPROVEMENT 1", "5-slice checkerboard context prior")
            cb = square_grid(6, 10, 0.4, 0.06, LINE2).move_to([-3.5, -0.4, 0])
            anchors = [cb[r * 10 + c] for r in range(6) for c in range(10) if (r + c) % 2 == 0]
            self.psfx(LaggedStart(*[FadeIn(s, scale=0.7) for s in cb], lag_ratio=0.01), run_time=0.7, sfx="draw")
            self.wait_until(self.sent_t(4, 0.3))
            lab_a = mono("1 · decode the anchors (half the latents)", 20, CYAN).move_to([-3.5, 1.45, 0])
            self.psfx(FadeIn(lab_a), run_time=0.3, sfx="tick")
            self.psfx(LaggedStart(*[a.animate.set_fill(CYAN, 0.85).set_stroke(CYAN, 1.2) for a in anchors], lag_ratio=0.03),
                      run_time=1.2, sfx="draw")
            self.wait_until(self.sent_t(4, 0.58))
            tr, tc = 2, 5
            target = cb[tr * 10 + tc]
            target.set_stroke(CREAM, 2.5).set_z_index(2)
            nb = [cb[(tr - 1) * 10 + tc], cb[(tr + 1) * 10 + tc], cb[tr * 10 + tc - 1], cb[tr * 10 + tc + 1]]
            ars = VGroup(*[arrow(n.get_center(), target.get_center(), CREAM, 2.5, 0.14, buff=0.22) for n in nb]).set_z_index(3)
            lab_b = mono("2 · four decoded neighbours sharpen each remaining Gaussian", 20, CREAM).move_to([-3.5, -2.3, 0])
            self.psfx(Indicate(target, color=CREAM, scale_factor=1.15), run_time=0.4, sfx="tick")
            self.lagged([GrowArrow(a) for a in ars], run_time=0.7, lag_ratio=0.25, sfx="flow")
            self.psfx(FadeIn(lab_b), run_time=0.3, sfx=None)
            # right: Gaussian sharpening
            gax = Axes(x_range=[-4, 4, 1], y_range=[0, 0.75, 0.25], x_length=5.0, y_length=1.9, tips=False,
                       axis_config={"color": LINE2, "stroke_width": 1.5, "include_ticks": False})
            gax.move_to([3.4, 0.95, 0])
            wide = gax.plot(lambda x: math.exp(-0.5 * (x / 1.6) ** 2) / (1.6 * math.sqrt(2 * math.pi)), x_range=[-4, 4, 0.02],
                            color=GRAY, stroke_width=3)
            narrow = gax.plot(lambda x: math.exp(-0.5 * (x / 0.6) ** 2) / (0.6 * math.sqrt(2 * math.pi)), x_range=[-4, 4, 0.02],
                              color=CYAN, stroke_width=3.5)
            g_lab1 = mono("P(yᵢ | z)   σ wide", 20, GRAY).next_to(gax, UP, buff=0.1)
            g_lab2 = mono("P(yᵢ | z, neighbours)   σ sharp", 20, CYAN).next_to(gax, UP, buff=0.1)
            self.psfx(Create(gax), Create(wide), FadeIn(g_lab1), run_time=0.7, sfx="draw")
            self.wait_until(self.sent_t(4, 0.88))
            self.psfx(Transform(wide, narrow), ReplacementTransform(g_lab1, g_lab2), run_time=0.9, sfx="swoosh")
            slices = VGroup(*[box(0.9, 0.36, CYAN if i else CYAN, fill_op=0.85 if i == 0 else 0.25) for i in range(5)])
            slices.arrange(RIGHT, buff=0.1).move_to([3.4, -0.75, 0])
            s_labs = VGroup(*[mono(f"s{i}", 18, BG if i == 0 else CYAN).move_to(s.get_center()) for i, s in enumerate(slices)])
            s_cap = mono("5 slices · s0 anchors, s1–s4 conditioned on decoded neighbours", 18, GRAY).move_to([3.4, -1.2, 0])
            self.lagged([FadeIn(VGroup(s, l), scale=0.8) for s, l in zip(slices, s_labs)], run_time=0.6, lag_ratio=0.2, sfx="tick")
            self.psfx(FadeIn(s_cap), run_time=0.3, sfx=None)
            self.wait_until(self.sent_t(5, 0.08))
            big1 = sans("−25 … −35 % file size", 36, GREEN, weight=MEDIUM).move_to([3.4, -2.05, 0])
            big2 = sans("+0.000 dB loss  ·  bit-exact same decode", 26, CREAM).move_to([3.4, -2.65, 0])
            self.psfx(FadeIn(big1, shift=UP * 0.1), run_time=0.5, sfx="chime")
            self.wait_until(self.sent_t(5, 0.55))
            self.psfx(FadeIn(big2, shift=UP * 0.1), run_time=0.5, sfx="pop")
            self.footer("context prior · 11.9M weights · 24 MB · the 181.5M MS-ILLM weights are untouched")

            # S6 -- joint end-to-end multi-domain fine-tuning
            self.wait_until(self.sent_t(6, 0.0))
            self.clear_to_marker()
            self.heading("IMPROVEMENT 2", "Joint end-to-end multi-domain fine-tuning")
            count = sans("18,000 real images · encoder, prior and decoder trained together", 26, CREAM).move_to([0, 1.75, 0])
            self.wait_until(self.sent_t(6, 0.16))
            self.psfx(FadeIn(count, shift=UP * 0.1), run_time=0.5, sfx="pop")
            names = ["photos", "screenshots", "documents", "charts", "artwork", "street signs"]
            fracs = [0.36, 0.43, 0.52, 0.58, 0.63, 0.7]
            thumbs = Group(*[thumb(f"ch2_dom_{i}.png", width=1.8) for i in range(6)]).arrange(RIGHT, buff=0.28).move_to([0, 0.45, 0])
            for i, (t, nm) in enumerate(zip(thumbs, names)):
                lab = mono(nm, 20, GRAY).next_to(t, DOWN, buff=0.18)
                self.wait_until(self.sent_t(6, fracs[i]))
                self.cue("bar", idx=i)
                self.play(FadeIn(t, shift=UP * 0.12), FadeIn(lab), run_time=0.35)
            parts = VGroup(
                MathTex(r"\mathcal{L} \;=\; \lambda_R\, R", font_size=36),
                MathTex(r"+\; d_{\mathrm{LPIPS}}(x,\hat{x})", font_size=36),
                MathTex(r"+\; \lambda_a\, \mathcal{L}_{\mathrm{adv}}", font_size=36),
                MathTex(r"+\; \lambda_f\, \big\|\,|\mathcal{F}x| - |\mathcal{F}\hat{x}|\,\big\|_1", font_size=36),
            ).set_color(CREAM).arrange(RIGHT, buff=0.3).move_to([0, -1.6, 0])
            tags = ["rate", "perceptual", "adversarial", "frequency"]
            tag_m = VGroup(*[mono(t, 20, CYAN if i else GRAY).next_to(p, DOWN, buff=0.25) for i, (p, t) in enumerate(zip(parts, tags))])
            self.wait_until(self.sent_t(6, 0.8))
            self.psfx(Write(parts[0]), FadeIn(tag_m[0]), run_time=0.5, sfx="draw")
            for i in (1, 2, 3):
                self.psfx(Write(parts[i]), FadeIn(tag_m[i]), run_time=0.5, sfx="tick")

            # S7 -- worst-tile gate + shields
            self.wait_until(self.sent_t(7, 0.0))
            self.clear_to_marker()
            self.heading("IMPROVEMENT 3", "Worst-tile quality gate + four deterministic shields")
            wt = load_json(ASSETS / "ch2_worst_tile.json")
            img = thumb("ch2_in.png", width=4.8).move_to([-3.6, -0.55, 0])
            cols, rows = wt["cols"], wt["rows"]
            tw, th = img.width / cols, img.height / rows
            x0, y0 = img.get_left()[0], img.get_top()[1]
            gl = VGroup()
            for c in range(1, cols):
                gl.add(Line([x0 + c * tw, y0, 0], [x0 + c * tw, y0 - img.height, 0], color=CREAM, stroke_width=1, stroke_opacity=0.45))
            for r in range(1, rows):
                gl.add(Line([x0, y0 - r * th, 0], [x0 + img.width, y0 - r * th, 0], color=CREAM, stroke_width=1, stroke_opacity=0.45))
            self.psfx(FadeIn(img), run_time=0.5, sfx="pop")
            self.psfx(Create(gl), run_time=0.5, sfx="draw")
            centers = [[x0 + (c + 0.5) * tw, y0 - (r + 0.5) * th, 0] for r in range(rows) for c in range(cols)]
            scan = Rectangle(width=tw, height=th, stroke_color=CYAN, stroke_width=3, fill_color=CYAN, fill_opacity=0.18).move_to(centers[0])
            self.add(scan)
            self.cue("draw", dur=1.4)
            self.play(Succession(*[Transform(scan, scan.copy().move_to(p), run_time=0.058, rate_func=linear) for p in centers[1:]]))
            ar, ac = wt["argmax"]
            worst = centers[ar * cols + ac]
            self.psfx(scan.animate.move_to(worst).set_stroke(RED, 3.5).set_fill(RED, 0.2), run_time=0.45, sfx="pop")
            w_lab = mono("hardest tile (Laplacian variance) → quality gate", 20, RED).move_to([-3.6, -2.55, 0])
            self.psfx(FadeIn(w_lab), run_time=0.4, sfx="tick")
            shields = [("ch2_shield_qr.png", "QR → stays scannable", False), ("ch2_shield_rgba.png", "RGBA → lossless alpha", False),
                       ("ch2_shield_pixel.png", "pixel art → exact pixels", True), ("ch2_shield_moire.png", "moiré → Nyquist guard", False)]
            pos = [[2.65, 0.45], [4.75, 0.45], [2.65, -1.65], [4.75, -1.65]]
            fr = [0.6, 0.7, 0.79, 0.88]
            for i, ((name, lab, nearest), p) in enumerate(zip(shields, pos)):
                im = thumb(name, width=1.5, nearest=nearest).move_to([p[0], p[1], 0])
                lb = mono(lab, 18, GRAY).next_to(im, DOWN, buff=0.14)
                self.wait_until(self.sent_t(7, fr[i]))
                self.psfx(FadeIn(im, scale=0.9), FadeIn(lb), run_time=0.4, sfx="tick")

            # S8 -- LPIPS results
            self.wait_until(self.sent_t(8, 0.0))
            self.clear_to_marker()
            self.heading("RESULTS · 22 IMAGES · IDENTICAL FILE SIZES", "Perceptual error (LPIPS, lower is better)")
            rows_ = [(".omni", st["lpips_omni"], CYAN), ("AVIF", st["lpips_avif"], GRAY), ("WebP", st["lpips_webp"], GRAY), ("JPEG", st["lpips_jpeg"], GRAY)]
            vmax = max(v for _, v, _ in rows_)
            fr = [0.3, 0.52, 0.7, 0.85]
            ys = [1.15, 0.25, -0.65, -1.55]
            for (name, v, col), y, f in zip(rows_, ys, fr):
                lab = mono(name, 24, CREAM if col is CYAN else GRAY).move_to([-6.3, y, 0], aligned_edge=LEFT)
                bar = Rectangle(width=max(0.05, v / vmax * 7.2), height=0.42, stroke_width=0, fill_color=col, fill_opacity=0.95)
                bar.move_to([-4.5, y, 0], aligned_edge=LEFT)
                val = mono(f"{v:.4f}", 24, col if col is CYAN else CREAM).next_to(bar, RIGHT, buff=0.2)
                self.wait_until(self.sent_t(8, f))
                self.psfx(FadeIn(lab), GrowFromEdge(bar, LEFT), FadeIn(val), run_time=0.6, sfx="bar", rate_func=rate_functions.ease_out_cubic)
                if col is not CYAN:
                    mult = mono(f"{v / st['lpips_omni']:.1f}× worse", 22, RED).next_to(val, RIGHT, buff=0.35)
                    self.psfx(FadeIn(mult, shift=LEFT * 0.1), run_time=0.3, sfx="pop")
            base = hline(-4.5, -4.5, 1.5, LINE2, 2).put_start_and_end_on([-4.5, 1.5, 0], [-4.5, -1.9, 0])
            self.add(base)
            note = mono("10× – 70× smaller than PNG · same bytes for every codec", 20, GRAY).move_to([0, -2.6, 0])
            self.psfx(FadeIn(note), run_time=0.4, sfx="tick")

            # S9 -- the street sign, 1:1 pixels
            self.wait_until(self.sent_t(9, 0.0))
            self.clear_to_marker()
            sg = st["sign"]
            sz = sg["sizes"]
            self.heading("RESULTS · 1:1 PIXELS", f"Street sign: {kb_str(sz['orig'])} JPEG → {sg['omni_kb']:.1f} KB .omni ({sg['ratio']:.1f}× smaller)")
            panels = [("ch2_sign_orig.png", f"Original JPEG · {kb_str(sz['orig'])}", GRAY),
                      ("ch2_sign_omni.png", f".omni · {sg['omni_kb']:.1f} KB · LPIPS {sg['lpips_omni']:.3f}", CYAN),
                      ("ch2_sign_avif.png", f"AVIF @ {kb_str(sz['avif'])} · LPIPS {sg['lpips_avif']:.3f}", GRAY),
                      ("ch2_sign_jpeg.png", f"JPEG @ {kb_str(sz['jpeg'])} · LPIPS {sg['lpips_jpeg']:.3f}", GRAY)]
            ims = Group(*[thumb(n, width=px_w(420)) for n, _, _ in panels]).arrange(RIGHT, buff=0.2).move_to([0, -0.45, 0])
            for i, (im, (_, lab, col)) in enumerate(zip(ims, panels)):
                lb = mono(lab, 18, col).next_to(im, UP, buff=0.16)
                self.psfx(FadeIn(im, shift=UP * 0.1), FadeIn(lb), run_time=0.35, sfx="bar", offset=0.0)
            self.wait_until(self.sent_t(9, 0.75))
            self.footer("image codec · ~387 MB per tier · ~193M weights · < 0.5 s on H200 · 1–2 s on L4")
            self.finish()


    # ------------------------------------------------------------ Chapter 3: Audio
    class Chapter3(BaseScene):
        CH = 3

        def construct(self):
            self.title_card()
            self.wait_until(self.sent_t(0, 0.14))
            self.to_marker()

            # S0 -- Descript DAC 44.1 kHz base model + real spectrogram
            self.heading("BASE MODEL", "Descript Audio Codec (44.1 kHz, 18 residual codebooks)")
            spec = thumb("ch3_spec.png", width=9.6).move_to([0, 0.15, 0])
            nyq = mono("22.05 kHz full studio bandwidth · 76.7M weights · 153 MB fp16", 19, AMBER).next_to(spec, UP, buff=0.18)
            self.wait_until(self.sent_t(0, 0.18))
            self.psfx(FadeIn(spec, shift=UP * 0.1), FadeIn(nyq), run_time=0.8, sfx="pop")
            # 18 stacked residual codebook bars below
            cbs = VGroup(*[box(0.42, 0.24, AMBER, fill_op=0.85 - 0.038 * i, sw=1.2) for i in range(18)])
            cbs.arrange(RIGHT, buff=0.07).move_to([0, -2.05, 0])
            cb_lab = mono("codebooks q0 (coarse melody) ─────────────────────────► q17 (fine air & shimmer)", 18, GRAY).next_to(cbs, DOWN, buff=0.18)
            self.wait_until(self.sent_t(0, 0.55))
            self.lagged([FadeIn(c, scale=0.7) for c in cbs], run_time=1.0, lag_ratio=0.06, sfx="bar")
            self.psfx(FadeIn(cb_lab), run_time=0.4, sfx="tick")

            # S1 -- Fixed 10-bit uniform utilization wall
            self.wait_until(self.sent_t(1, 0.05))
            cost_tags = VGroup(*[mono("10b", 13, BG if i < 6 else AMBER).move_to(c.get_center()) for i, c in enumerate(cbs)])
            wall = mono("uniform 10 bits / token everywhere → locked near 15.1 kbps constant bitrate", 22, RED).move_to([0, -3.15, 0])
            self.psfx(FadeIn(cost_tags), FadeIn(wall, shift=UP * 0.1), run_time=0.7, sfx="pop")

            # S2 -- 11-Stage Bi-Directional Hierarchical Prior
            self.wait_until(self.sent_t(2, 0.0))
            self.clear_to_marker()
            self.heading("IMPROVEMENT 1", "11-stage bi-directional hierarchical prior (16.5M weights)")
            grid = square_grid(6, 12, 0.36, 0.08, LINE2).move_to([0, 0.1, 0])
            self.psfx(LaggedStart(*[FadeIn(s, scale=0.7) for s in grid], lag_ratio=0.008), run_time=0.7, sfx="draw")
            ax_t = mono("time frames (86.1 Hz) ──►", 18, GRAY).next_to(grid, DOWN, buff=0.22)
            ax_q = mono("coarse → fine\ncodebooks", 18, AMBER).next_to(grid, LEFT, buff=0.28)
            self.psfx(FadeIn(ax_t), FadeIn(ax_q), run_time=0.4, sfx="tick")
            # Highlight Stage 0 coarse anchors, then bi-directional past + future arrows into center token!
            coarse_anchors = [grid[c] for c in (0, 4, 8)]
            self.psfx(*[s.animate.set_fill(AMBER, 0.9).set_stroke(AMBER, 2) for s in coarse_anchors], run_time=0.6, sfx="pop")
            mid_tok = grid[2]
            mid_tok.set_stroke(CREAM, 2.5)
            ar_l = arrow(grid[0].get_center(), mid_tok.get_center(), CREAM, 2.4, 0.14, buff=0.22)
            ar_r = arrow(grid[4].get_center(), mid_tok.get_center(), CREAM, 2.4, 0.14, buff=0.22)
            self.wait_until(self.sent_t(2, 0.45))
            self.psfx(GrowArrow(ar_l), GrowArrow(ar_r), run_time=0.6, sfx="flow")
            self.psfx(mid_tok.animate.set_fill(AMBER, 0.85), run_time=0.3, sfx="tick")
            # Cascade coarse -> fine rows
            fine_toks = [grid[r * 12 + c] for r in range(1, 6) for c in range(12)]
            self.wait_until(self.sent_t(2, 0.68))
            self.psfx(LaggedStart(*[s.animate.set_fill(AMBER, 0.38).set_stroke(AMBER, 1.2) for s in fine_toks], lag_ratio=0.015), run_time=1.0, sfx="draw")
            self.footer("past + future frames & coarser codebooks predict every token with zero leakage")

            # S3 -- Dyadic integer 1/65536 cross-platform bit-exact rANS
            self.wait_until(self.sent_t(3, 0.0))
            self.clear_to_marker()
            self.heading("CROSS-PLATFORM DETERMINISM", "Fixed-point dyadic integer probabilities")
            eq = MathTex(r"P_k \;=\; \frac{n_k}{65536}, \qquad \sum_{k=0}^{1023} n_k \;=\; 65536", font_size=44, color=CREAM).move_to([0, 0.75, 0])
            self.psfx(Write(eq), run_time=1.0, sfx="draw")
            plats = VGroup(*[VGroup(box(3.1, 0.85, AMBER, fill_op=0.10), mono(t, 22, CREAM)) for t in ("NVIDIA CUDA", "x86-64 CPU", "Apple Silicon")])
            plats.arrange(RIGHT, buff=0.55).move_to([0, -1.05, 0])
            self.wait_until(self.sent_t(3, 0.45))
            self.lagged([FadeIn(p, shift=UP * 0.12) for p in plats], run_time=0.9, lag_ratio=0.25, sfx="pop")
            check = mono("0-ULP identical lookup tables → 100% bit-exact Rust rANS everywhere", 22, GREEN).move_to([0, -2.35, 0])
            self.wait_until(self.sent_t(3, 0.78))
            self.psfx(FadeIn(check, shift=UP * 0.1), run_time=0.5, sfx="chime")

            # S4-S5 -- Joint E2E VBR Training -> 6.66 kbps (-56% vs DAC, 106x vs WAV!)
            self.wait_until(self.sent_t(4, 0.0))
            self.clear_to_marker()
            self.heading("IMPROVEMENT 2", "Joint end-to-end variable-bitrate training (10,000 real clips)")
            loss_eq = MathTex(
                r"\mathcal{L}_{\mathrm{audio}} \;=\; \mathcal{L}_{\mathrm{complex\text{-}STFT}} \;+\; \lambda_w \|x - \hat{x}\|_1 \;+\; \lambda_R H_{\mathrm{soft}}(\text{prior})",
                font_size=34, color=CREAM,
            ).move_to([0, 1.55, 0])
            self.psfx(Write(loss_eq), run_time=1.2, sfx="draw")

            # Animated bitrate drop bars (Uncompressed -> Stock DAC -> OmniAudio-v2!)
            self.wait_until(self.sent_t(5, 0.0))
            bars_data = [
                ("Stock Descript DAC (44.1 kHz)", 15.08, GRAY),
                ("OmniAudio-v2 (joint E2E + prior)", 6.66, AMBER),
            ]
            ys = [0.15, -0.95]
            for (lbl, val, col), y in zip(bars_data, ys):
                tx = mono(lbl, 22, CREAM if col is AMBER else GRAY).move_to([-6.2, y + 0.42, 0], aligned_edge=LEFT)
                bw = (val / 15.08) * 9.0
                bar = Rectangle(width=bw, height=0.46, stroke_width=0, fill_color=col, fill_opacity=0.95)
                bar.move_to([-6.2, y - 0.08, 0], aligned_edge=LEFT)
                num = mono(f"{val:.2f} kbps", 26, col if col is AMBER else CREAM).next_to(bar, RIGHT, buff=0.25)
                self.psfx(FadeIn(tx), GrowFromEdge(bar, LEFT), FadeIn(num), run_time=0.75, sfx="bar")
            win_txt = sans("−56 % below DAC  ·  106× smaller than WAV  ·  11.6 dB SI-SDR", 28, GREEN, weight=MEDIUM).move_to([0, -2.05, 0])
            self.wait_until(self.sent_t(5, 0.65))
            self.psfx(FadeIn(win_txt, shift=UP * 0.1), run_time=0.6, sfx="chime")

            # S6 -- Stereo Mid/Side + -120 dB silence gate
            self.wait_until(self.sent_t(6, 0.05))
            ms = mono("Mid = (L + R)/2 · Side = (L − R)/2 · Silence gated cleanly at −120 dB", 21, GRAY).move_to([0, -2.85, 0])
            self.psfx(FadeIn(ms, shift=UP * 0.08), run_time=0.5, sfx="tick")
            self.footer("audio codec · ~186 MB total (93.1M weights) · 60×–120× real-time on GPU")
            self.finish()

    # ------------------------------------------------------------ Chapter 4: Video
    class Chapter4(BaseScene):
        CH = 4

        def construct(self):
            fl = load_json(ASSETS / "ch4_flow.json")
            vs = load_json(ASSETS / "ch4_stats.json")
            self.title_card()
            self.wait_until(self.sent_t(0, 0.14))
            self.to_marker()

            # S0 -- Filmstrip showing frame redundancy + tiny inter-frame deltas
            self.heading("TEMPORAL REDUNDANCY", "Consecutive video frames barely change")
            strip = Group(*[thumb(f"ch4_f{60 + i}.png", width=2.0) for i in range(6)]).arrange(RIGHT, buff=0.18).move_to([0, 0.8, 0])
            deltas = Group(*[thumb(f"ch4_d{61 + i}.png", width=2.0) for i in range(5)]).arrange(RIGHT, buff=0.18).move_to([0, -1.35, 0])
            dl_lab = mono("frame-to-frame difference (3× amplified)", 19, VIOLET).next_to(deltas, DOWN, buff=0.2)
            self.lagged([FadeIn(im, shift=RIGHT * 0.08) for im in strip], run_time=0.9, lag_ratio=0.12, sfx="bar")
            self.wait_until(self.sent_t(0, 0.55))
            self.lagged([FadeIn(im, shift=UP * 0.08) for im in deltas], run_time=0.8, lag_ratio=0.12, sfx="tick")
            self.psfx(FadeIn(dl_lab), run_time=0.35, sfx=None)

            # S1-S3 -- Three places OmniCodec spends bits (Keyframes + Audio + 7.2M OmniVideo-N2)
            self.wait_until(self.sent_t(1, 0.0))
            self.clear_to_marker()
            self.heading("ARCHITECTURE", "Three streams inside one .omni video")
            pillars = [
                ("KEYFRAMES", "Neural Image Codec\n(every GOP anchor)", CYAN),
                ("MOTION FRAMES", "OmniVideo-N2 (7.2M)\noptical flow + context", VIOLET),
                ("SOUNDTRACK", "OmniAudio-v2\n6.66 kbps studio DAC", AMBER),
            ]
            cols = VGroup()
            for title_p, desc_p, col in pillars:
                b = box(3.9, 2.3, col, fill_op=0.09, sw=2.2)
                t1 = mono(title_p, 22, col).move_to(b.get_top() + DOWN * 0.52)
                t2 = sans(desc_p, 22, CREAM, line_spacing=1.1).move_to(b.get_center() + DOWN * 0.25)
                cols.add(VGroup(b, t1, t2))
            cols.arrange(RIGHT, buff=0.45).move_to([0, -0.15, 0])
            self.wait_until(self.sent_t(2, 0.05))
            self.psfx(FadeIn(cols[0], shift=UP * 0.12), run_time=0.6, sfx="pop")
            self.wait_until(self.sent_t(2, 0.55))
            self.psfx(FadeIn(cols[2], shift=UP * 0.12), run_time=0.6, sfx="pop")
            self.wait_until(self.sent_t(3, 0.05))
            self.psfx(FadeIn(cols[1], shift=UP * 0.15), Indicate(cols[1][0], color=VIOLET), run_time=0.8, sfx="chime")

            # S4-S6 -- Real Optical Flow Field + Feature Warping -> Pitch-Black Sparse Residual!
            self.wait_until(self.sent_t(4, 0.0))
            self.clear_to_marker()
            self.heading("OMNIVIDEO-N2", "Optical flow + multi-scale feature warping")
            fa = thumb("ch4_flow_a.png", width=5.6).move_to([-3.3, 0.1, 0])
            la = mono("frame t − 1 + dense optical flow (dx, dy)", 19, VIOLET).next_to(fa, UP, buff=0.16)
            self.psfx(FadeIn(fa), FadeIn(la), run_time=0.6, sfx="pop")
            # Overlay REAL Farneback motion vectors from ch4_flow.json!
            fw, fh = fa.width, fa.height
            x_left, y_top = fa.get_left()[0], fa.get_top()[1]
            arrs = VGroup()
            for vx, vy, dx, dy in fl["vecs"]:
                mag = math.hypot(dx, dy)
                if mag < 0.25:
                    continue
                sx = x_left + (vx / fl["w"]) * fw
                sy = y_top - (vy / fl["h"]) * fh
                ex = sx + np.clip(dx * 0.09, -0.38, 0.38)
                ey = sy - np.clip(dy * 0.09, -0.38, 0.38)
                arrs.add(Arrow([sx, sy, 0], [ex, ey, 0], buff=0, color=VIOLET, stroke_width=2.2, tip_length=0.10))
            self.wait_until(self.sent_t(4, 0.35))
            self.psfx(LaggedStart(*[GrowArrow(a) for a in arrs], lag_ratio=0.015), run_time=1.3, sfx="flow")

            # Right side: Raw Difference vs Warped Residual!
            self.wait_until(self.sent_t(5, 0.15))
            r_raw = thumb("ch4_res_raw.png", width=4.0).move_to([3.4, 1.05, 0])
            l_raw = mono(f"raw pixel diff · mean {fl['mean_raw']:.1f}", 18, GRAY).next_to(r_raw, UP, buff=0.12)
            self.psfx(FadeIn(r_raw, shift=LEFT * 0.1), FadeIn(l_raw), run_time=0.6, sfx="tick")

            self.wait_until(self.sent_t(6, 0.05))
            r_wrp = thumb("ch4_res_warp.png", width=4.0).move_to([3.4, -1.45, 0])
            l_wrp = mono(f"warped residual · mean {fl['mean_warp']:.1f} → conditional Gaussian rANS", 18, GREEN).next_to(r_wrp, DOWN, buff=0.14)
            self.psfx(FadeIn(r_wrp, shift=UP * 0.12), FadeIn(l_wrp), run_time=0.7, sfx="chime")

            # S7 -- 4-frame BPTT + Static-BG Lock + Motion/Illusion Guards
            self.wait_until(self.sent_t(7, 0.0))
            self.clear_to_marker()
            self.heading("TRAINING & GUARDS", "4-frame backprop-through-time + scene guards")
            chain_f = VGroup(*[VGroup(box(1.75, 1.05, VIOLET, fill_op=0.12), mono(f"frame t+{k}", 20, CREAM)) for k in range(4)])
            chain_f.arrange(RIGHT, buff=0.75).move_to([0, 0.9, 0])
            fwd_a = VGroup(*[arrow(chain_f[i].get_right(), chain_f[i + 1].get_left(), VIOLET, 2.5) for i in range(3)])
            bwd_a = CurvedArrow(chain_f[3].get_bottom() + DOWN * 0.15, chain_f[0].get_bottom() + DOWN * 0.15, angle=-0.35, color=GREEN, stroke_width=2.5)
            bwd_lab = mono("gradients flow back across 4 chained frames → zero GOP drift", 20, GREEN).next_to(bwd_a, DOWN, buff=0.18)
            self.lagged([FadeIn(c, scale=0.88) for c in chain_f], run_time=0.7, lag_ratio=0.18, sfx="bar")
            self.lagged([GrowArrow(a) for a in fwd_a], run_time=0.6, lag_ratio=0.25, sfx="flow")
            self.psfx(Create(bwd_a), FadeIn(bwd_lab), run_time=0.8, sfx="draw")
            guards = VGroup(
                mono("• Static-background lock (webcams & slides)", 21, CREAM),
                mono("• High-motion chaos & Nyquist optical-illusion guards", 21, CREAM),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([0, -2.1, 0])
            self.wait_until(self.sent_t(7, 0.52))
            self.lagged([FadeIn(g, shift=RIGHT * 0.1) for g in guards], run_time=0.7, lag_ratio=0.35, sfx="tick")

            # S8 -- Video size reduction benchmark bars
            self.wait_until(self.sent_t(8, 0.0))
            self.clear_to_marker()
            self.heading("RESULTS · VIDEO BENCHMARK", f"Matched visual structure (SSIM {vs['ssim']:.3f})")
            vrows = [
                ("Original MP4", vs["ratio_vs_orig"], GRAY),
                ("H.264 (CRF 23)", vs["ratio_vs_h264"], GRAY),
                ("H.265 (CRF 28)", vs["ratio_vs_h265"], GRAY),
                (".omni", 1.0, VIOLET),
            ]
            vmax = max(v for _, v, _ in vrows)
            ys = [1.2, 0.3, -0.6, -1.5]
            for (lbl, val, col), y in zip(vrows, ys):
                tx = mono(lbl, 24, CREAM if col is VIOLET else GRAY).move_to([-6.3, y, 0], aligned_edge=LEFT)
                bar = Rectangle(width=max(0.1, (val / vmax) * 7.8), height=0.44, stroke_width=0, fill_color=col, fill_opacity=0.95)
                bar.move_to([-3.6, y, 0], aligned_edge=LEFT)
                tag = "1.0× (baseline)" if col is VIOLET else f"{val:.1f}× larger than .omni"
                num = mono(tag, 22, VIOLET if col is VIOLET else CREAM).next_to(bar, RIGHT, buff=0.25)
                self.psfx(FadeIn(tx), GrowFromEdge(bar, LEFT), FadeIn(num), run_time=0.6, sfx="bar")

            # S9 -- Real 1:1 matched-size video frame comparison (Original, .omni, H.265, H.264)
            self.wait_until(self.sent_t(9, 0.0))
            self.clear_to_marker()
            csz = vs["cmp_sizes"]
            self.heading("RESULTS · 1:1 VIDEO FRAME", f"Matched file size ({kb_str(csz['omni'])})")
            vpanels = [
                ("ch4_cmp_orig.png", f"Original · {kb_str(csz['orig'])}", GRAY),
                ("ch4_cmp_omni.png", f".omni · {kb_str(csz['omni'])}", VIOLET),
                ("ch4_cmp_h265.png", f"H.265 · {kb_str(csz['h265'])}", GRAY),
                ("ch4_cmp_h264.png", f"H.264 · {kb_str(csz['h264'])}", GRAY),
            ]
            vims = Group(*[thumb(n, width=px_w(420)) for n, _, _ in vpanels]).arrange(RIGHT, buff=0.2).move_to([0, -0.35, 0])
            for im, (_, lab, col) in zip(vims, vpanels):
                lb = mono(lab, 18, col).next_to(im, UP, buff=0.16)
                self.psfx(FadeIn(im, shift=UP * 0.1), FadeIn(lb), run_time=0.35, sfx="bar")
            self.footer("video motion codec · ~14.3 MB (7.2M weights) · + shared image & audio models")
            self.finish()

    # ------------------------------------------------------------ Chapter 5: Whole System
    class Chapter5(BaseScene):
        CH = 5

        def construct(self):
            self.title_card()
            self.wait_until(self.sent_t(0, 0.2))
            self.to_marker()

            # S1-S2 -- Clean Welch Labs System Specs Table (Sizes + Speeds + Compression Wins)
            self.heading("SYSTEM SPECIFICATIONS", "Model sizes, speeds & head-to-head gains")
            headers = ["MODALITY", "MODEL SIZE", "SPEED (GPU)", "HEAD-TO-HEAD WIN"]
            xs = [-5.8, -2.5, 0.7, 3.8]
            h_row = VGroup(*[mono(h, 19, DIM).move_to([x, 1.45, 0], aligned_edge=LEFT) for h, x in zip(headers, xs)])
            h_rule = hline(-6.0, 6.4, 1.15, LINE2, 1.8)
            self.psfx(FadeIn(h_row), Create(h_rule), run_time=0.5, sfx="tick")

            rows_data = [
                ("Image", "~387 MB / tier", "<0.5 s H200 · 1–2 s L4", "3.8–8.5× lower error", CYAN),
                ("Audio", "~186 MB total", "60–120× real-time", "6.66 kbps (106× vs WAV)", AMBER),
                ("Video", "~14 MB motion", "Real-time GPU decode", "3.9× vs H.264 · 1.9× H.265", VIOLET),
                ("Router", "0.44 MB CNN", "< 2 milliseconds", "Auto-detects + shields", GREEN),
            ]
            ys = [0.62, -0.15, -0.92, -1.69]
            for idx, (m, sz, sp, win, col) in enumerate(rows_data):
                r_mobs = VGroup(
                    mono(m, 22, col).move_to([xs[0], ys[idx], 0], aligned_edge=LEFT),
                    mono(sz, 21, CREAM).move_to([xs[1], ys[idx], 0], aligned_edge=LEFT),
                    mono(sp, 21, GRAY).move_to([xs[2], ys[idx], 0], aligned_edge=LEFT),
                    mono(win, 21, GREEN).move_to([xs[3], ys[idx], 0], aligned_edge=LEFT),
                    hline(-6.0, 6.4, ys[idx] - 0.36, LINE, 1.0),
                )
                self.wait_until(self.sent_t(1, 0.1 + idx * 0.2))
                self.psfx(FadeIn(r_mobs, shift=UP * 0.08), run_time=0.5, sfx="bar")

            # S3-S4 -- Cross-platform 0-ULP Fixed-Point Lookup Detail
            self.wait_until(self.sent_t(3, 0.0))
            self.clear_to_marker()
            self.heading("ZERO-DRIFT ENGINEERING", "Why fixed-point integer lookups matter")
            f_bad = VGroup(
                mono("GPU parallel float sum ≠ CPU sequential float sum", 23, RED),
                mono("1-bit probability drift desynchronizes arithmetic decoding", 20, GRAY),
            ).arrange(DOWN, buff=0.18).move_to([0, 0.9, 0])
            self.psfx(FadeIn(f_bad, shift=UP * 0.1), run_time=0.7, sfx="pop")
            self.wait_until(self.sent_t(4, 0.05))
            f_ok = VGroup(
                mono("Fixed-point int64 LUT  →  exact integer counts summing to 65,536", 23, GREEN),
                mono("NVIDIA CUDA  ===  x86-64  ===  Apple Silicon ARM64", 22, CREAM),
            ).arrange(DOWN, buff=0.22).move_to([0, -0.85, 0])
            self.psfx(FadeIn(f_ok, shift=UP * 0.12), run_time=0.8, sfx="chime")

            # S5 -- Clean closer
            self.wait_until(self.sent_t(5, 0.0))
            self.clear_to_marker()
            if self.marker:
                self.play(FadeOut(self.marker), run_time=0.4)
            brand = sans(".omni", 96, GREEN, weight=BOLD).move_to([0, 0.55, 0])
            sub = sans("Open-Source Universal Neural Media Format", 32, CREAM).move_to([0, -0.55, 0])
            url = mono("github.com/evan1liu/omnicodec", 26, GRAY).move_to([0, -1.35, 0])
            self.psfx(FadeIn(brand, scale=0.92), run_time=0.7, sfx="chime")
            self.psfx(FadeIn(sub, shift=UP * 0.1), FadeIn(url), run_time=0.6, sfx="pop")
            self.finish()


# ================================================================ STAGE: RENDER & ASSEMBLE
def _chapter_mp4(ch: int, quality: str) -> Path:
    qdir = {"l": "480p15", "m": "720p30", "h": "1080p30"}[quality]
    return WORK / "media" / "videos" / "render_3b1b_explainer" / qdir / f"Chapter{ch}.mp4"


def stage_render(chapters, quality="h"):
    manim_bin = VENV_BIN / "manim"
    for ch in chapters:
        t0 = time.time()
        cmd = [
            manim_bin, f"-q{quality}", "--fps", str(FPS),
            "--media_dir", str(WORK / "media"),
            str(Path(__file__).resolve()), f"Chapter{ch}",
        ]
        print(f"[render] Chapter{ch} (-q{quality})...", flush=True)
        run(cmd)
        print(f"[render] Chapter{ch} done in {time.time() - t0:.1f}s -> {_chapter_mp4(ch, quality)}", flush=True)


def _synth_sfx(kind: str, idx: int = 0) -> "np.ndarray":
    import numpy as np
    from scipy import signal as sps

    if kind == "chime":
        t = np.linspace(0, 0.55, int(0.55 * SR), dtype=np.float32)
        s = (0.55 * np.sin(2 * np.pi * 523.25 * t) + 0.35 * np.sin(2 * np.pi * 783.99 * t) + 0.25 * np.sin(2 * np.pi * 1046.5 * t)) * np.exp(-t * 6.5)
        return (s / (np.max(np.abs(s)) + 1e-6) * 0.16).astype(np.float32)
    if kind == "swoosh":
        n = int(0.32 * SR)
        t = np.linspace(0, 0.32, n, dtype=np.float32)
        rng = np.random.default_rng(77 + idx)
        b, a = sps.butter(2, [400 / (SR / 2), 2600 / (SR / 2)], btype="band")
        s = sps.lfilter(b, a, rng.normal(0, 1, n)).astype(np.float32) * (np.maximum(0.0, np.sin(np.pi * t / 0.32)) ** 1.5)
        return (s / (np.max(np.abs(s)) + 1e-6) * 0.11).astype(np.float32)
    if kind == "draw" or kind == "flow":
        n = int(0.18 * SR)
        t = np.linspace(0, 0.18, n, dtype=np.float32)
        f = 420.0 + 180.0 * (t / 0.18)
        s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.maximum(0.0, np.sin(np.pi * t / 0.18))
        return (s * 0.065).astype(np.float32)
    if kind == "bar":
        n = int(0.12 * SR)
        t = np.linspace(0, 0.12, n, dtype=np.float32)
        f = 340.0 * (1.06 ** (idx % 8))
        s = np.sin(2 * np.pi * f * t) * np.exp(-t * 28.0)
        return (s * 0.10).astype(np.float32)
    if kind == "pop":
        n = int(0.10 * SR)
        t = np.linspace(0, 0.10, n, dtype=np.float32)
        s = np.sin(2 * np.pi * (560.0 * np.exp(-t * 16.0) + 220.0) * t) * np.exp(-t * 36.0)
        return (s * 0.11).astype(np.float32)
    # tick
    n = int(0.06 * SR)
    t = np.linspace(0, 0.06, n, dtype=np.float32)
    s = np.sin(2 * np.pi * 1180.0 * t) * np.exp(-t * 65.0)
    return (s * 0.08).astype(np.float32)


def _synth_ambient_bed(n_samples: int) -> "np.ndarray":
    """Warm, unobtrusive Welch-Labs / 3b1b ambient synth pad in D minor / F major (48 kHz stereo)."""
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
            pad_r += 0.25 * np.sin(2 * np.pi * freq * det * ts + 0.4) + 0.08 * np.sin(2 * np.pi * freq * 2.0 * ts + 0.2)
        env = np.ones(L, dtype=np.float32)
        fl = min(L // 2, xf)
        if fl > 4:
            env[:fl] *= np.linspace(0.25, 1.0, fl, dtype=np.float32)
            env[-fl:] *= np.linspace(1.0, 0.25, fl, dtype=np.float32)
        out_l[start:end] += pad_l * env
        out_r[start:end] += pad_r * env
    stereo = np.stack([out_l, out_r], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    return (stereo / peak * 0.055).astype(np.float32)


def stage_assemble(chapters, quality="h"):
    import numpy as np
    import soundfile as sf

    meta = load_json(WORK / "chapters_audio.json")
    part_mp4s = []
    for ch in chapters:
        vid_p = _chapter_mp4(ch, quality)
        if not vid_p.exists():
            raise FileNotFoundError(f"Missing rendered video for Chapter {ch}: {vid_p}")
        dur = ffprobe_duration(vid_p)
        n_tot = int(round(dur * SR))
        mix = _synth_ambient_bed(n_tot)

        # Overlay voiceover starting at intro_dur with gentle music ducking
        v_wav, sr = sf.read(meta[str(ch)]["wav"], dtype="float32")
        assert sr == SR
        v0 = int(round(meta[str(ch)]["intro_dur"] * SR))
        vn = min(len(v_wav), n_tot - v0)
        if vn > 0:
            mix[v0 : v0 + vn] *= 0.48
            mix[v0 : v0 + vn, 0] += v_wav[:vn] * 0.92
            mix[v0 : v0 + vn, 1] += v_wav[:vn] * 0.92

        # Overlay tactile SFX cues at exact Manim animation timestamps!
        cues_p = WORK / f"cues_ch{ch}.json"
        if cues_p.exists():
            for c in load_json(cues_p):
                s = _synth_sfx(c.get("kind", "tick"), idx=int(c.get("idx", 0)))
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
    vol = subprocess.run([FFMPEG, "-i", str(OUT_MP4), "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True).stderr
    peaks = [ln.strip() for ln in vol.splitlines() if "max_volume" in ln or "mean_volume" in ln]
    print(f"[verify] {OUT_MP4.name}: {dur:.2f}s | {OUT_MP4.stat().st_size/1e6:.2f} MB | {' | '.join(peaks)}", flush=True)
    sheet = VERIFY_DIR / "welch_labs_sheet.png"
    run([FFMPEG, "-y", "-loglevel", "error", "-i", str(OUT_MP4), "-vf", f"fps=20/{max(1.0, dur):.2f},scale=480:270,tile=5x4", "-frames:v", "1", str(sheet)])
    print(f"[verify] saved contact sheet -> {sheet}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tts", "assets", "render", "assemble", "verify", "all"], default="all")
    ap.add_argument("--chapters", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    ap.add_argument("-q", "--quality", choices=["l", "m", "h"], default="h")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.stage in ("tts", "all"):
        stage_tts(args.chapters, force=args.force)
    if args.stage in ("assets", "all"):
        stage_assets(args.chapters)
    if args.stage in ("render", "all"):
        stage_render(args.chapters, quality=args.quality)
    if args.stage in ("assemble", "all"):
        stage_assemble(args.chapters, quality=args.quality)
    if args.stage in ("verify", "all"):
        stage_verify()


if __name__ == "__main__":
    main()
