#!/usr/bin/env python3
"""OmniCodec • How OmniCodec Works (Welch Labs / 3Blue1Brown Educational Explainer).

    /tmp/explainer_venv/bin/python benchmarks/render_3b1b_explainer.py --stage tts
    /tmp/explainer_venv/bin/python benchmarks/render_3b1b_explainer.py --stage render -q l
    /tmp/explainer_venv/bin/python benchmarks/render_3b1b_explainer.py --stage all -q h

Combines:
  - Strict CheckedRenderer (0 text overlaps, 0 safe-area clips across 100% of frames)
  - WordBoundary-synced narration (en-US-AndrewMultilingualNeural, rate=-5%)
  - Subtle Welch Labs ambient pad (completely muted during live stereo Mid/Side demo) + tactile SFX
  - Real V5 / V7 / V5.2 metrics loaded dynamically from benchmarks/explainer_metrics.json

Output: x_demo_videos/02_how_omnicodec_works_explainer.mp4 (1920x1080, 30 fps, H.264 + AAC 192k).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path("/tmp/omnicodec_explainer_v5")
METRICS_PATH = REPO / "benchmarks" / "explainer_metrics.json"
OUT_MP4 = REPO / "x_demo_videos" / "02_how_omnicodec_works_explainer.mp4"

FPS, SR = 30, 48_000
SAFE_X, SAFE_Y = 6.55, 3.55
BG, IVORY, SKY = "#0A0D14", "#F4F1EA", "#4CC9F0"
AMBER, VIOLET, CORAL = "#F5B74F", "#A78BFA", "#F27A7A"
MINT, MUTED, RULE, PANEL = "#52E3B6", "#A3AEBF", "#2E384B", "#151D2C"

VOICE = "en-US-AndrewMultilingualNeural"
RATE = "-5%"

TITLES = {
    1: ("Prediction & Packing", SKY),
    2: ("Fix Only the Broken Layer", VIOLET),
    3: ("Images, Audio & Video", AMBER),
    4: ("Proving It Honestly", CORAL),
    5: ("By the Numbers", SKY),
}

# Fresh CC0 / public-domain local media strictly distinct from X Demo Video 1 (viral_media/).
MEDIA = {
    "fjord": REPO / "demo_stocks" / "images" / "08_photo_river_valley.jpg",
    "highlands": REPO / "demo_stocks" / "images" / "01_nature_mountain_landscape.jpg",
    "tower": REPO / "demo_stocks" / "images" / "04_city_architecture.jpg",
    "coast_vid": REPO / "demo_stocks" / "video" / "02_nature_action.mp4",
}

# Plain English BEFORE names. Pronunciations tuned for AndrewMultilingualNeural.
NARRATION = {
    1: {
        "hook": "Shrink a sharp landscape photo nearly nine times smaller than JPEG, and studio stereo music ten times smaller than Opus, inside one dot omni file. How does it work under the hood?",
        "predict": "Compression is prediction. Over smooth blue sky, the next pixel is an easy guess. Cross onto the jagged cliff edge, and suddenly you're surprised. Good predictions are cheap; surprises cost bits.",
        "ruler": "Lay every possibility along a ruler from zero to one by probability. A fifty-fifty guess takes one bit; a one-in-eight surprise takes three. In general, ideal bits equal minus log base two of p.",
        "drift": "To unpack that file, sender and receiver must agree on every boundary. If an Nvidia GPU rounds one float slightly differently from your Mac, one slot shifts, and every symbol after it turns into garbage.",
        "rans": "So we snap probabilities onto one integer grid summing to sixty-five thousand five hundred thirty-six, packed by an exact integer state machine in Rust called R A N S. Identical bytes on every chip.",
    },
    2: {
        "foundation": "Open neural codecs trained by big labs already compress photos, audio, and video three to twelve times smaller than classical formats. So why wasn't that enough?",
        "flaws": "Look closely and each one breaks in a predictable layer. Tiny neural photos show sky banding, color casts, and checkerboard grain. Neural audio adds vocal roughness and hiss. And neural video makes static walls shimmer from frame to frame.",
        "backfire": "Passing the whole decoded output through a cleanup network backfires. Fixing smooth skies blurs crisp textures, dropping unseen human image scores. And full-band audio cleanup injects loud hiss into quiet gaps.",
        "principle": "Our core insight is universal band separation. Split the decoded output into the sharp layer to keep and the narrow layer that's broken. Let a tiny gated refiner fix only the broken layer, adding zero extra file bytes.",
    },
    3: {
        "img_base": "First, images. Omni Image V five freezes PULSE-L bit-exact, shrinking Kodak photos to eleven point one kilobytes: eight point eight times smaller than JPEG and four point five times smaller than AVIF, with slight sky banding and checkerboard foliage.",
        "img_refiner": "Our one point five five million parameter refiner splits color and brightness in Y C B C R, fixing color everywhere while locking brightness edits to fifteen percent in smooth areas via an edge mask—trained with DeepGaze Three and Color Video V D P at zero extra bits.",
        "img_sweep": "On thirty unseen images, unrestricted cleanup softens texture and hurts human quality. Locking smooth brightness to fifteen percent wins on every metric: higher quality, lower color error, and twenty-four percent less exposure drift.",
        "img_v4": "For strict pixel-faithful archival work with zero generative shift, Omni Image V four uses our fine-tuned D C V C U F Intra at twenty-five point three kilobytes: thirteen point four percent smaller than Microsoft's base checkpoint at higher quality.",
        "aud_ms": "Audio is our biggest independent gain. Raw DAC codes left and right separately at fifteen point seven kilobits per second. Omni Audio V seven rotates stereo into Mid, the center sum, and Side, the spatial difference. Listen.",
        "aud_demo_stereo": "",
        "aud_cancel": "Now subtract right from left. The centered chord vanishes, leaving only stereo width.",
        "aud_demo_side": "",
        "aud_prior": "Mono speech needs almost zero Side bits. Adaptive frame depth feeds our twenty-three million parameter causal autocomplete model, BiHier Audio Prior V seven, driving Rust R A N S—shrinking stereo twenty-three to thirty-seven percent to nine point nine to twelve kilobits per second, and voice to seven point one.",
        "aud_flow": "An eight million parameter rectified flow network then cleans roughness strictly below six kilohertz via a smooth cosine taper, leaving upper air untouched, while independent Mid and Side gates kill quiet hiss. It beats raw DAC on four of four unseen songs on Meta Audiobox quality at thirty-six times real time.",
        "vid_base": "In video, one dot omni file combines Omni Image keyframes, Microsoft's CVPR twenty twenty-six D C V C U F H T L coding eight frames together—four to thirteen times smaller than H two sixty-four—and an Omni Audio V seven soundtrack.",
        "vid_catch": "Our two point eight million parameter static-lock refiner cut shimmer up to eighty-six percent on twenty-five-frame clips. Then forty-nine-frame seven-twenty-p H D tests with compressed keyframes caught a trap: feeding enhanced frames back into the network drifted minus one point seven decibels by frame forty-eight.",
        "vid_fix": "V five point two fixes this mathematically: the network reads only raw decoded frames—never its own prior output—paired with a cumulative-bounded static lock. Shimmer drops forty-two to eighty-six percent with zero point zero decibels of drift.",
    },
    4: {
        "goodhart": "Compression gains are easy to fake if you test on the same score you trained on. By Goodhart's Law, the proxy climbs while real human quality drops.",
        "split": "We prove every gain with three non-circular methods. Method one separates training teachers—eye-tracking and vision J N D—from held-out evaluation judges never touched in training: Top I Q PIPAL and Meta Audiobox Aesthetics.",
        "ablate": "Method two runs controlled on-versus-off ablations across three hundred thirty-six forensic checks. When our spatial region adapter inflated real unseen bitrates by eight point six percent, we cut it immediately.",
        "blind": "Method three is live blind human testing: under four-millisecond switching, a brief blank delay mask, zero labels until finished, and exact binomial p-values.",
    },
    5: {
        "sizes": "Every post-refiner sits between one point five five and eight million parameters at zero extra bytes, while our twenty-three million parameter audio prior cuts stereo bitrates up to thirty-seven percent.",
        "speeds": "Decode stays fast on consumer hardware: four milliseconds per ten-eighty-p image, thirty-six to thirty-eight times real-time stereo audio, and drift-free eight-frame video chunks.",
        "close": "Everything returns to that ruler from zero to one. Predict what you can, fix only the broken layer, and verify without cheating. That's OmniCodec.",
    },
}


def run(*args, **kw):
    return subprocess.run([str(v) for v in args], check=True, **kw)


def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text())


def _norm_word(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def voice_paths(key: str):
    line = next(lines[key] for lines in NARRATION.values() if key in lines)
    sig = hashlib.sha256(f"{VOICE}|{RATE}|{line}".encode()).hexdigest()[:12]
    base = WORK / "voice" / f"{key}_{sig}"
    return base.with_suffix(".flac"), base.with_suffix(".json")


async def synthesize(chapters):
    """Synthesize & cache trimmed 48 kHz mono narration + WordBoundary timings."""
    import edge_tts
    import numpy as np
    import soundfile as sf

    (WORK / "voice").mkdir(parents=True, exist_ok=True)
    gate = asyncio.Semaphore(6)

    async def one(key: str, line: str):
        if not line:
            return
        flac, meta_p = voice_paths(key)
        if flac.exists() and meta_p.exists():
            return
        mp3 = flac.with_suffix(".mp3")
        wav = flac.with_suffix(".raw.wav")
        async with gate:
            words = []
            for attempt in range(5):
                try:
                    words = []
                    comm = edge_tts.Communicate(line, VOICE, rate=RATE, boundary="WordBoundary")
                    with open(mp3, "wb") as f:
                        async for chunk in comm.stream():
                            if chunk["type"] == "audio":
                                f.write(chunk["data"])
                            elif chunk["type"] == "WordBoundary":
                                t0 = chunk["offset"] / 1e7
                                t1 = (chunk["offset"] + chunk["duration"]) / 1e7
                                words.append([chunk["text"], round(t0, 4), round(t1, 4)])
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    await asyncio.sleep(2 ** attempt)
            run("ffmpeg", "-nostdin", "-v", "error", "-y", "-i", mp3, "-ar", SR, "-ac", 1, wav)
            x, sr = sf.read(str(wav), dtype="float32")
            assert sr == SR
            win = max(1, int(0.015 * SR))
            env = np.convolve(np.abs(x), np.ones(win, dtype=np.float32) / win, mode="same")
            idx = np.where(env > 0.004)[0]
            a = max(0, int(idx[0]) - int(0.05 * SR)) if len(idx) else 0
            b = min(len(x), int(idx[-1]) + int(0.10 * SR)) if len(idx) else len(x)
            trimmed = x[a:b]
            active = trimmed[np.abs(trimmed) > 0.008]
            if not len(active):
                raise ValueError(f"Silent TTS clip for {key}")
            gain = min(0.86 / float(np.max(np.abs(trimmed))), 0.145 / float(np.sqrt(np.mean(active ** 2))))
            tmp = flac.with_suffix(".part.flac")
            sf.write(str(tmp), np.clip(trimmed * gain, -0.95, 0.95), SR, subtype="PCM_16")
            tmp.replace(flac)
            shift = a / SR
            adj = [[w, round(max(0.0, s - shift), 4), round(max(0.0, e - shift), 4)] for w, s, e in words]
            meta_p.write_text(json.dumps({"key": key, "dur": round(len(trimmed) / SR, 4), "words": adj}, indent=1))
            mp3.unlink(missing_ok=True)
            wav.unlink(missing_ok=True)
            print(f"TTS    {key:16s} {len(trimmed)/SR:5.2f}s  ({len(adj)} words)", flush=True)

    await asyncio.gather(*(one(k, v) for ch in chapters for k, v in NARRATION[ch].items()))
    total = 0.0
    for ch in chapters:
        ch_s = sum(3.0 if not v else json.loads(voice_paths(k)[1].read_text())["dur"] + 0.45 for k, v in NARRATION[ch].items())
        total += ch_s
        print(f"ACT {ch}  estimated speech+demo: {ch_s:6.1f}s", flush=True)
    print(f"TOTAL  estimated runtime:     {total:6.1f}s ({total/60:.2f} min)", flush=True)


def rust_example() -> str:
    """Run real Rust constriction rANS on two toy symbols to show live deterministic bytes."""
    code = (
        "import constriction as c, numpy as np\n"
        "m = c.stream.model.Categorical(np.array([.5, .25, .125, .125]), perfect=False)\n"
        "s = np.array([0, 2], dtype=np.int32)\n"
        "enc = c.stream.stack.AnsCoder(); enc.encode_reverse(s, m)\n"
        "w = enc.get_compressed(); dec = c.stream.stack.AnsCoder(w)\n"
        "assert np.array_equal(dec.decode(m, 2), s)\n"
        "print(w.astype('<u4').tobytes().hex(' ').upper())\n"
    )
    py = REPO / ".venv/bin/python"
    return run(py if py.exists() else sys.executable, "-B", "-c", code, capture_output=True, text=True).stdout.strip()


def extract_coast_frames():
    """Extract crisp 640x360 frames from Iceland black-sand coastline clip (02_nature_action.mp4)."""
    out = WORK / "coast_frames"
    if (out / "f01.png").exists() and (out / "f48.png").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    run("ffmpeg", "-nostdin", "-y", "-v", "error", "-i", MEDIA["coast_vid"],
        "-vf", "scale=640:360", "-vframes", "48", str(out / "f%02d.png"))


# Re-exec into /tmp/explainer_venv when launched from another Python.
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(WORK), PYTHONDONTWRITEBYTECODE="1",
                      PATH="/opt/homebrew/bin:" + os.environ.get("PATH", ""))
    venv = Path("/tmp/explainer_venv")
    if (venv / "bin/manim").is_file() and Path(sys.prefix).resolve() != venv.resolve():
        os.execv(venv / "bin/python", [str(venv / "bin/python"), "-B", str(Path(__file__).resolve()), *sys.argv[1:]])

import manim as m
import numpy as np
import soundfile as sf
from PIL import Image, ImageFilter
from scipy import signal as sps


# --------------------------------------------------------------------------- audio craft (Opus 5.5)
def stereo_chord_demo(dur: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Musical stereo Rhodes chord (centered -> Mid) + panned stereo chimes (wide -> Side)."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / float(SR)
    center = np.zeros(n, dtype=np.float32)
    # Warm centered Dm9 chord strikes at 0.05s and 1.50s (identical in L & R -> cancels in Side!)
    for onset in (0.05, 1.50):
        dt = np.maximum(0.0, t - onset)
        active = (t >= onset).astype(np.float32)
        env = active * (1.0 - np.exp(-dt * 90.0)) * np.exp(-dt * 2.1)
        chord = (
            0.42 * np.sin(2 * np.pi * 146.83 * dt)
            + 0.30 * np.sin(2 * np.pi * 220.00 * dt)
            + 0.24 * np.sin(2 * np.pi * 261.63 * dt)
            + 0.14 * np.sin(2 * np.pi * 329.63 * dt)
            + 0.08 * np.sin(2 * np.pi * 440.00 * dt)
        )
        center += chord * env

    # Sparkling stereo chimes panned alternately L / R (survives cleanly in Side!)
    side_sig = np.zeros(n, dtype=np.float32)
    notes = [(0.20, 659.25, +1.0), (0.62, 880.00, -1.0), (1.04, 1046.50, +1.0),
             (1.65, 783.99, -1.0), (2.05, 1174.66, +1.0), (2.42, 1318.51, -1.0)]
    for onset, freq, pan in notes:
        dt = np.maximum(0.0, t - onset)
        active = (t >= onset).astype(np.float32)
        env = active * (1.0 - np.exp(-dt * 220.0)) * np.exp(-dt * 4.5)
        bell = (0.65 * np.sin(2 * np.pi * freq * dt) + 0.22 * np.sin(2 * np.pi * freq * 2.003 * dt)) * env
        side_sig += pan * 0.55 * bell

    left = center + side_sig
    right = center - side_sig
    fade = int(0.08 * SR)
    ramp = np.ones(n, dtype=np.float32)
    ramp[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    ramp[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    left, right = left * ramp, right * ramp
    pk = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    return (left / pk * 0.52).astype(np.float32), (right / pk * 0.52).astype(np.float32)


def clip_audio(key: str) -> tuple[np.ndarray, list]:
    if key in ("aud_demo_stereo", "aud_demo_side"):
        left, right = stereo_chord_demo(3.0)
        if key == "aud_demo_side":
            s = (left - right) * 0.5
            pk = max(float(np.max(np.abs(s))), 1e-6)
            s = s / pk * 0.48
            return np.column_stack([s, s]).astype(np.float32), []
        return np.column_stack([left, right]).astype(np.float32), []
    flac, meta_p = voice_paths(key)
    wave, sr = sf.read(str(flac), dtype="float32")
    assert sr == SR
    words = json.loads(meta_p.read_text()).get("words", [])
    return np.column_stack([wave, wave]).astype(np.float32), words


def _synth_sfx(kind: str, idx: int = 0) -> np.ndarray:
    """Crisp, subtle tactile SFX (Opus 5.5 palette)."""
    if kind == "chime":
        t = np.linspace(0, 0.52, int(0.52 * SR), dtype=np.float32)
        s = (0.55 * np.sin(2 * np.pi * 523.25 * t) + 0.35 * np.sin(2 * np.pi * 783.99 * t)
             + 0.25 * np.sin(2 * np.pi * 1046.5 * t)) * np.exp(-t * 6.5)
        return (s / (np.max(np.abs(s)) + 1e-6) * 0.11).astype(np.float32)
    if kind == "swoosh":
        n = int(0.28 * SR)
        t = np.linspace(0, 0.28, n, dtype=np.float32)
        rng = np.random.default_rng(77 + idx)
        b, a = sps.butter(2, [400 / (SR / 2), 2500 / (SR / 2)], btype="band")
        s = sps.lfilter(b, a, rng.normal(0, 1, n)).astype(np.float32) * (np.maximum(0.0, np.sin(np.pi * t / 0.28)) ** 1.5)
        return (s / (np.max(np.abs(s)) + 1e-6) * 0.065).astype(np.float32)
    if kind in ("draw", "flow"):
        n = int(0.16 * SR)
        t = np.linspace(0, 0.16, n, dtype=np.float32)
        f = 420.0 + 180.0 * (t / 0.16)
        s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.maximum(0.0, np.sin(np.pi * t / 0.16))
        return (s * 0.045).astype(np.float32)
    if kind == "bar":
        n = int(0.11 * SR)
        t = np.linspace(0, 0.11, n, dtype=np.float32)
        s = np.sin(2 * np.pi * (340.0 * (1.06 ** (idx % 8))) * t) * np.exp(-t * 28.0)
        return (s * 0.07).astype(np.float32)
    if kind == "pop":
        n = int(0.09 * SR)
        t = np.linspace(0, 0.09, n, dtype=np.float32)
        s = np.sin(2 * np.pi * (560.0 * np.exp(-t * 16.0) + 220.0) * t) * np.exp(-t * 36.0)
        return (s * 0.075).astype(np.float32)
    n = int(0.055 * SR)
    t = np.linspace(0, 0.055, n, dtype=np.float32)
    return (np.sin(2 * np.pi * 1180.0 * t) * np.exp(-t * 65.0) * 0.055).astype(np.float32)


def _synth_ambient_bed(n_samples: int) -> np.ndarray:
    """Warm, unobtrusive Welch Labs ambient synth pad in D minor / F major (48 kHz stereo)."""
    t = np.arange(n_samples, dtype=np.float32) / float(SR)
    chords = [
        (146.83, 220.00, 261.63, 329.63),  # Dm9
        (116.54, 174.61, 220.00, 293.66),  # Bbmaj7
        (174.61, 220.00, 261.63, 349.23),  # Fmaj7
        (130.81, 196.00, 246.94, 329.63),  # Cmaj9
    ]
    seg_n, xf = int(8.0 * SR), int(1.6 * SR)
    out_l = np.zeros(n_samples, dtype=np.float32)
    out_r = np.zeros(n_samples, dtype=np.float32)
    for start in range(0, n_samples, seg_n):
        end = min(n_samples, start + seg_n)
        L = end - start
        ci = (start // seg_n) % len(chords)
        ts = t[start:end]
        pl = np.zeros(L, dtype=np.float32)
        pr = np.zeros(L, dtype=np.float32)
        for fi, freq in enumerate(chords[ci]):
            det = 1.0 + (fi - 1.5) * 0.0014
            pl += 0.25 * np.sin(2 * np.pi * freq * ts) + 0.07 * np.sin(2 * np.pi * freq * 2.0 * ts)
            pr += 0.25 * np.sin(2 * np.pi * freq * det * ts + 0.4) + 0.07 * np.sin(2 * np.pi * freq * 2.0 * ts + 0.2)
        env = np.ones(L, dtype=np.float32)
        fl = min(L // 2, xf)
        if fl > 4:
            env[:fl] *= np.linspace(0.28, 1.0, fl, dtype=np.float32)
            env[-fl:] *= np.linspace(1.0, 0.28, fl, dtype=np.float32)
        out_l[start:end] += pl * env
        out_r[start:end] += pr * env
    stereo = np.stack([out_l, out_r], axis=1)
    return (stereo / (float(np.max(np.abs(stereo))) + 1e-6) * 0.044).astype(np.float32)


# --------------------------------------------------------------------------- primitives & CheckedRenderer
def pos(x, y):
    return np.array([float(x), float(y), 0.0])


def fit(obj, x, y, limit):
    if obj.width > limit:
        obj.scale_to_fit_width(limit)
    return obj.move_to(pos(x, y))


def label(s, x, y, size=27, color=IVORY, limit=12.2, font="Avenir Next"):
    return fit(m.Text(str(s), font=font, font_size=size, color=color), x, y, limit)


def mono(s, x, y, size=20, color=MUTED, limit=12.2):
    return label(s, x, y, size, color, limit, "Menlo")


def formula(markup_str, x, y, size=38, color=IVORY, limit=12.2):
    """Crisp serif mathematical typography via STIXGeneral Pango markup (no TeX dependency)."""
    return fit(m.MarkupText(str(markup_str), font="STIXGeneral", font_size=size, color=color), x, y, limit)


def box(x, y, w, h, color=RULE, fill=0.0, stroke=2.0):
    return m.Rectangle(width=w, height=h, color=color, stroke_width=stroke,
                       fill_color=color, fill_opacity=fill).move_to(pos(x, y))


def rbox(x, y, w, h, color=RULE, fill=0.14, stroke=2.0, r=0.12):
    return m.RoundedRectangle(width=w, height=h, corner_radius=r, color=color,
                              stroke_width=stroke, fill_color=color, fill_opacity=fill).move_to(pos(x, y))


def line(x, y, u, v, color=RULE, width=2.0):
    return m.Line(pos(x, y), pos(u, v), color=color, stroke_width=width)


def arrow(x, y, u, v, color=SKY):
    return m.Arrow(pos(x, y), pos(u, v), buff=0, color=color, stroke_width=2.8, tip_length=0.14)


def dot(x, y, color=SKY, r=0.07):
    return m.Dot(pos(x, y), radius=r, color=color)


def ruler(x, y, width, h=0.52, probs=(0.5, 0.25, 0.125, 0.125), colors=(SKY, VIOLET, AMBER, CORAL)):
    g = m.VGroup()
    left = x - width / 2
    for p, c in zip(probs, colors):
        if p <= 0:
            continue
        w = width * p
        g.add(box(left + w / 2, y, w, h, c, 0.88, 0).set_stroke(BG, width=1.6))
        left += w
    return g


def chain(*items, lag=0.14):
    return m.LaggedStart(*(m.FadeIn(obj, shift=0.06 * m.UP) for obj in items), lag_ratio=lag)


def signal(x, y, w, amp, values, color, sw=2.6):
    pts = np.column_stack((np.linspace(x - w / 2, x + w / 2, len(values)),
                           y + amp * values, np.zeros(len(values))))
    return m.VMobject(stroke_color=color, stroke_width=sw).set_points_as_corners(pts)


def network(x, y, layers=(3, 5, 4, 2), color=VIOLET, step=0.55):
    nodes, wires, prev = m.VGroup(), m.VGroup(), []
    for i, n in enumerate(layers):
        col = [pos(x + step * (i - (len(layers) - 1) / 2), y + 0.30 * (j - (n - 1) / 2)) for j in range(n)]
        for p in col:
            for q in prev:
                wires.add(m.Line(q, p, stroke_width=1.2, color=color, stroke_opacity=0.42))
            nodes.add(m.Dot(p, radius=0.065, color=color))
        prev = col
    return m.VGroup(wires, nodes)


@lru_cache(maxsize=6)
def load_photo(key: str) -> Image.Image:
    with Image.open(MEDIA[key]) as src:
        return src.convert("RGB")


def picture(data, x, y, w, nearest=False):
    im = m.ImageMobject(np.asarray(data, dtype=np.uint8)).scale_to_fit_width(w).move_to(pos(x, y))
    if nearest:
        im.set_resampling_algorithm(m.RESAMPLING_ALGORITHMS["nearest"])
    return im


def photo_mob(key: str, x: float, y: float, w: float, crop_box=None, max_w: int = 720):
    im = load_photo(key)
    if crop_box is not None:
        im = im.crop(crop_box)
    im = im.resize((max_w, max(16, round(max_w * im.height / im.width))), Image.Resampling.LANCZOS)
    return picture(im, x, y, w)


TEXT_TYPES = (m.Text, m.MarkupText, m.MathTex, m.Tex, m.SingleStringMathTex, m.DecimalNumber, m.Paragraph)


def geometry(roots):
    texts, extents, seen = [], [], set()

    def visit(obj):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        is_text = isinstance(obj, TEXT_TYPES)
        if is_text or obj.has_points():
            pts = obj.get_all_points() if is_text else obj.points
            if pts.size:
                pad = 0.0
                if isinstance(obj, m.VMobject):
                    pad = 0.5 * m.config.frame_height / m.config.pixel_height * obj.get_stroke_width()
                b = (float(pts[:, 0].min()) - pad, float(pts[:, 0].max()) + pad,
                     float(pts[:, 1].min()) - pad, float(pts[:, 1].max()) + pad)
                name = getattr(obj, "text", None) or getattr(obj, "original_text", None) or type(obj).__name__
                extents.append((str(name)[:48], *b))
                if is_text:
                    texts.append((str(name)[:48], *b))
        if not is_text:
            for ch in obj.submobjects:
                visit(ch)

    for r in roots:
        visit(r)
    return extents, texts


def check_layout(boxes, tag):
    extents, texts = boxes
    for name, x0, x1, y0, y1 in extents:
        if not (-SAFE_X <= x0 <= x1 <= SAFE_X and -SAFE_Y <= y0 <= y1 <= SAFE_Y):
            raise AssertionError(f"{tag} SAFE AREA {name!r} x=({x0:.3f},{x1:.3f}) y=({y0:.3f},{y1:.3f})")
    for i, (name, x0, x1, y0, y1) in enumerate(texts):
        for other, l, r, b, t in texts[i + 1:]:
            if min(x1, r) > max(x0, l) and min(y1, t) > max(y0, b):
                raise AssertionError(
                    f"{tag} TEXT OVERLAP {name!r} [{x0:.2f},{x1:.2f}]x[{y0:.2f},{y1:.2f}] "
                    f"vs {other!r} [{l:.2f},{r:.2f}]x[{b:.2f},{t:.2f}]"
                )


class CheckedRenderer(m.CairoRenderer):
    """Verify exact geometry (0 overlaps, 0 border clips) on 100% of emitted frames."""

    def init_scene(self, scene, *args, **kwargs):
        self.scene = scene
        self.checked = 0
        super().init_scene(scene, *args, **kwargs)

    def add_frame(self, frame, num_frames=1):
        if self.skip_animations:
            raise RuntimeError("Cannot verify a skipped animation")
        boxes = geometry(self.scene.mobjects)
        for _ in range(num_frames):
            check_layout(boxes, f"Act{self.scene.CH} {self.scene.key} frame {self.checked}")
            self.checked += 1
        super().add_frame(frame, num_frames)


class Chapter(m.Scene):
    def setup(self):
        self.key = "init"
        self.track = []
        self.sfx_events = []
        self.end = 0
        self.words = []
        self.accent = TITLES[self.CH][1]
        self.header = m.VGroup(
            mono(f"0{self.CH}   /   {TITLES[self.CH][0].upper()}", 0, 3.24, 17, self.accent)
            .align_to(pos(-6.22, 0), m.LEFT),
            *(line(4.15 + i * 0.44, 3.24, 4.47 + i * 0.44, 3.24,
                   TITLES[i + 1][1] if i < self.CH else RULE, 4.0) for i in range(5)),
        )
        self.add(self.header)

    @property
    def frame(self) -> int:
        return self.renderer.checked

    def ping(self, kind: str | None):
        if kind:
            self.sfx_events.append({"frame": self.frame, "kind": kind})

    def go(self, *animations, sec=0.72, sfx=None, **kwargs):
        self.ping(sfx)
        self.play(*animations, run_time=sec, **kwargs)

    def show(self, *objects, sec=0.62, lag=0.14, sfx=None):
        self.go(chain(*objects, lag=lag), sec=sec, sfx=sfx)

    def drop(self, *objects, sec=0.28):
        if objects:
            self.play(m.FadeOut(m.Group(*objects)), run_time=sec)
            self.remove(*objects)

    def until(self, frame: int):
        left = frame - self.frame
        if left > 0:
            self.wait((left + 0.01) / FPS, frozen_frame=True)

    def at(self, target):
        """Sync to an exact spoken word (WordBoundary) or fraction of current cue."""
        if isinstance(target, (int, float)):
            self.until(self.start + round(self.length * float(target)))
            return
        needle = _norm_word(str(target))
        for w, t0, _ in self.words:
            if _norm_word(w) == needle or needle in _norm_word(w):
                self.until(self.start + round(t0 * FPS))
                return
        # Fallback if word was normalized away
        self.until(self.start + round(self.length * 0.45))

    def wipe(self, sfx="swoosh"):
        old = [ob for ob in self.mobjects if ob is not self.header]
        if old:
            self.go(m.FadeOut(m.Group(*old)), sec=0.34, sfx=sfx)
        self.clear()
        self.add(self.header)

    def cue(self, key: str, title: str | None = None):
        self.until(self.end)
        if title is not None:
            self.wipe()
        self.key = key
        self.start = self.frame
        audio, words = clip_audio(key)
        self.words = words
        self.length = math.ceil(len(audio) * FPS / SR)
        pad = 6 if key.startswith("aud_demo") else 12
        self.end = self.start + self.length + pad
        self.track.append({"key": key, "frame": self.start, "speech_frames": self.length,
                           "mute_bed": key.startswith("aud_demo")})
        if title:
            self.show(label(title, 0, 2.48, 38, IVORY, 12.1, font="Georgia"), sec=0.52, sfx="pop")

    def takeaway(self, text, color=IVORY, y=-2.96, sfx=None):
        self.show(label(text, 0, y, 25, color, 12.1), sec=0.55, sfx=sfx)

    def finish(self, tail=0.9):
        self.until(self.end + round(tail * FPS))
        if [a["key"] for a in self.track] != list(NARRATION[self.CH]):
            raise ValueError(f"Missing/out-of-order narration in Act {self.CH}")
        self.go(m.FadeOut(m.Group(*self.mobjects)), sec=0.52)
        self.clear()


# =========================================================================== ACT 1
class Act1(Chapter):
    CH = 1

    def construct(self):
        M = self.metrics
        # 1.1 Hook: concrete photo + stereo audio shrinking into .omni
        self.cue("hook", "How does OmniCodec work?")
        ph = photo_mob("fjord", -3.45, 0.32, 4.45)
        self.show(ph, mono("NORWEGIAN FJORD  ·  CC0", -3.45, -1.42, 16, MUTED), sec=0.75, sfx="pop")
        self.show(rbox(-3.45, -2.02, 4.35, 0.56, SKY, 0.14),
                  mono(f"JPEG {M['images_v5']['jpeg_kb']} KB  →  .omni {M['images_v5']['kodak_kb']} KB  ({M['images_v5']['ratio_vs_jpeg']})",
                       -3.45, -2.02, 16, SKY, 4.15), sec=0.55, sfx="bar")
        self.at("stereo")
        t = np.linspace(0, 1, 360)
        wav = np.sin(2 * np.pi * 11 * t) * np.exp(-1.5 * np.abs(t - 0.5)) * (0.55 + 0.45 * np.sin(2 * np.pi * 37 * t))
        wbox = rbox(3.25, 0.32, 5.1, 2.75, AMBER, 0.08)
        self.go(m.FadeIn(wbox), m.Create(signal(3.25, 0.72, 4.5, 0.48, wav, AMBER)),
                m.Create(signal(3.25, -0.18, 4.5, 0.42, wav * 0.85, SKY)), sec=0.95, sfx="draw")
        self.show(mono("48 kHz STUDIO STEREO", 3.25, -1.42, 16, MUTED),
                  rbox(3.25, -2.02, 5.1, 0.56, AMBER, 0.14),
                  mono(f"Opus ~115 kbps  →  .omni {M['audio_v7']['stereo_kbps']}  ({M['audio_v7']['ratio_vs_opus']})",
                       3.25, -2.02, 16, AMBER, 4.85), sec=0.6, sfx="bar")
        self.at("hood")
        self.takeaway("One unified .omni format for photos, studio audio, and HD video.", IVORY, sfx="chime")

        # 1.2 Compression = Prediction
        self.cue("predict", "Compression = Prediction")
        im = photo_mob("fjord", -3.45, -0.05, 4.75)
        self.show(im, sec=0.65, sfx="pop")
        # Crop a clean strip transitioning from blue sky into jagged rock
        src = load_photo("fjord").resize((600, 400), Image.Resampling.LANCZOS)
        rect = box(-4.52, 0.62, 1.35, 0.24, AMBER, 0, 3)
        self.go(m.Create(rect), sec=0.5, sfx="tick")

        tiles = []
        for k in range(6):
            cx = 90 + k * 26
            crop = src.crop((cx, 128, cx + 24, 152))
            tiles.append(picture(crop, -0.15 + k * 0.96, 0.65, 0.84, True))
        self.show(*tiles[:4], box(3.69, 0.65, 0.84, 0.84, SKY, 0.12, 2.5),
                  label("?", 3.69, 0.65, 32, SKY), sec=0.85, lag=0.1, sfx="tick")
        self.show(mono("smooth sky  →  easy guess", 2.25, -0.15, 19, SKY), sec=0.45)

        self.at("cliff")
        cliff_tiles = []
        for k in range(6):
            cx = 165 + k * 24
            crop = src.crop((cx, 250, cx + 24, 274))
            cliff_tiles.append(picture(crop, -0.15 + k * 0.96, -1.05, 0.84, True))
        self.go(rect.animate.move_to(pos(-3.85, -0.58)).set_color(CORAL),
                chain(*cliff_tiles[:5], lag=0.08),
                m.FadeIn(box(4.65, -1.05, 0.86, 0.86, CORAL, 0.14, 3)),
                m.FadeIn(label("!", 4.65, -1.05, 32, CORAL)), sec=0.95, sfx="pop")
        self.show(mono("jagged cliff  →  surprise!", 2.25, -1.85, 19, CORAL), sec=0.45)
        self.takeaway("Predictable pixels cost almost nothing. Surprises cost more bits.", AMBER)

        # 1.3 The [0, 1] Probability Ruler & bits = -log2(p)
        self.cue("ruler", "The [0, 1] Probability Ruler")
        bar = ruler(0, 1.15, 10.6, 0.62)
        self.show(bar, mono("0", -5.3, 0.60, 19, MUTED), mono("1", 5.3, 0.60, 19, MUTED), sec=0.75, sfx="draw")
        names = ("0  ·  1/2", "−1  ·  1/4", "+1  ·  1/8", "other")
        cols = (SKY, VIOLET, AMBER, CORAL)
        self.show(*(mono(n, b.get_x(), 1.72, 17, c, max(0.8, b.width - 0.08)) for n, b, c in zip(names, bar, cols)),
                  sec=0.55, sfx="tick")
        self.at("fifty")
        for j, (frac_s, bits_s, col) in enumerate((("1/2", "1 bit", SKY), ("1/4", "2 bits", VIOLET), ("1/8", "3 bits", AMBER))):
            y = -0.12 - j * 0.68
            if j == 2:
                self.at("eight")
            n_seg = 2 ** (j + 1)
            seg_w = 7.6 / n_seg
            segs = [box(-4.2 + (k + 0.5) * seg_w, y, seg_w - 0.04, 0.42, col if k == 0 else RULE, 0.85, 0)
                    for k in range(n_seg)]
            self.go(chain(*segs, lag=0.04), m.FadeIn(mono(frac_s, -5.0, y, 20, MUTED)),
                    m.FadeIn(mono(bits_s, 4.55, y, 22, col)), sec=0.58, sfx="bar")
        self.at("minus")
        self.show(formula("ideal bits  =  −log<sub>2</sub>( p )", 0, -2.55, 42, IVORY), sec=0.75, sfx="chime")

        # 1.4 Cross-Chip 1-ULP Float Drift Trap
        self.cue("drift", "Why Tiny Rounding Errors Break Files")
        gpu = rbox(-4.2, 1.15, 3.2, 1.05, VIOLET, 0.16)
        mac = rbox(4.2, 1.15, 3.2, 1.05, SKY, 0.16)
        self.show(gpu, label("Nvidia GPU", -4.2, 1.30, 24, VIOLET), mono("encoder", -4.2, 0.86, 17, MUTED),
                  mac, label("Mac Laptop", 4.2, 1.30, 24, SKY), mono("decoder", 4.2, 0.86, 17, MUTED),
                  sec=0.75, sfx="pop")
        r_top = ruler(0.85, -0.05, 8.8, 0.48)
        r_bot = ruler(0.85, -0.78, 8.8, 0.48, probs=(0.5, 0.375, 0.0, 0.125), colors=(SKY, VIOLET, AMBER, CORAL))
        self.show(r_top, mono("encoder ruler", -4.95, -0.05, 16, VIOLET, 2.2), sec=0.55, sfx="tick")
        self.at("rounds")
        self.show(r_bot, mono("decoder ruler", -4.95, -0.78, 16, SKY, 2.2), sec=0.6, sfx="tick")
        mark = box(0.85 + 8.8 * 0.3125, -0.41, 8.8 * 0.125 + 0.14, 1.48, CORAL, 0.0, 3.2)
        self.go(m.Create(mark), m.FadeIn(mono("1 tiny rounding step  →  boundary shifts!", 0, -1.68, 21, CORAL)),
                sec=0.65, sfx="pop")
        self.at("garbage")
        self.show(mono("0, +1, 0, −1, 0  →  0, +1,  #?@%  GARBAGE", 0, -2.35, 22, CORAL), sec=0.65)
        self.takeaway("One shifted probability slot corrupts the rest of the file.", CORAL)

        # 1.5 Universal Zero-Drift Rust rANS
        self.cue("rans", "Exact Integer Math: Rust rANS")
        axis = line(-5.0, 1.18, 5.0, 1.18, MUTED, 2.5)
        ticks = m.VGroup(*(line(-5.0 + 10.0 * k / 32, 1.06, -5.0 + 10.0 * k / 32, 1.30, SKY, 1.6) for k in range(33)))
        d1, d2 = dot(-0.42, 1.18, VIOLET, 0.09), dot(-0.24, 1.18, SKY, 0.09)
        self.go(m.Create(axis), m.Create(ticks), m.FadeIn(d1), m.FadeIn(d2),
                m.FadeIn(mono("Shared integer grid  ·  Σ n = 65,536", 0, 1.68, 20, SKY)), sec=0.85, sfx="draw")
        snap_x = -5.0 + 10.0 * 15 / 32
        self.go(d1.animate.move_to(pos(snap_x, 1.18)), d2.animate.move_to(pos(snap_x, 1.18)), sec=0.55, sfx="tick")

        self.at("Rust")
        left_c = rbox(-3.65, -0.58, 4.3, 1.62, VIOLET, 0.12)
        right_c = rbox(3.65, -0.58, 4.3, 1.62, SKY, 0.12)
        self.show(left_c, label("GPU Encode", -3.65, -0.08, 24, VIOLET),
                  mono(self.hex_word, -3.65, -0.78, 24, AMBER, 3.9),
                  formula("=", 0, -0.58, 48, MINT),
                  right_c, label("Mac / CPU Decode", 3.65, -0.08, 24, SKY),
                  mono(self.hex_word, 3.65, -0.78, 24, AMBER, 3.9), sec=0.85, sfx="chime")
        self.show(mono("Live Rust constriction rANS bytes  ·  0 rounding drift", 0, -1.96, 19, MINT), sec=0.5)
        self.takeaway("Exact integer state machine  →  bit-identical decode on every chip.", MINT)
        self.finish()


# =========================================================================== ACT 2
class Act2(Chapter):
    CH = 2

    def construct(self):
        # 2.1 What pretrained foundation models already do
        self.cue("foundation", "What Foundation Codecs Already Do")
        cards = [
            (-4.25, "Images", "PULSE-L", "8.8× vs JPEG", SKY),
            (0.0,   "Audio",  "DAC",     "~15.7 kbps stereo", AMBER),
            (4.25,  "Video",  "DCVC-UF", "4×–13× vs H.264", VIOLET),
        ]
        for x, title, sub, stat, col in cards:
            self.show(rbox(x, 0.10, 3.75, 2.70, col, 0.12),
                      label(title, x, 0.92, 30, col),
                      mono(sub, x, 0.22, 22, IVORY),
                      mono(stat, x, -0.62, 20, MUTED), sec=0.52, sfx="pop")
        self.at("enough")
        self.takeaway("Huge compression ratios — yet all three fail in predictable ways.", AMBER)

        # 2.2 Three real failure modes
        self.cue("flaws", "Where Pretrained Codecs Still Break")
        # Visual 1: Banded sky gradient
        sky_src = np.asarray(load_photo("fjord").crop((200, 30, 740, 390)).resize((240, 160)), dtype=np.float32)
        banded = (np.floor(sky_src / 28.0) * 28.0).clip(0, 255).astype(np.uint8)
        self.show(rbox(-4.25, -0.05, 3.85, 3.55, SKY, 0.08),
                  label("Images", -4.25, 1.30, 26, SKY),
                  picture(banded, -4.25, 0.12, 3.25),
                  mono("sky banding & color cast", -4.25, -1.28, 16, CORAL, 3.55), sec=0.65, sfx="pop")
        # Visual 2: Rough audio + hiss in quiet gap
        self.at("audio")
        t = np.linspace(0, 1, 240)
        rng = np.random.default_rng(11)
        hiss = np.where((t > 0.35) & (t < 0.65), rng.normal(0, 0.18, len(t)),
                        0.75 * np.sin(2 * np.pi * 16 * t) + 0.15 * rng.normal(0, 1, len(t)))
        self.show(rbox(0.0, -0.05, 3.85, 3.55, AMBER, 0.08),
                  label("Audio", 0.0, 1.30, 26, AMBER),
                  signal(0.0, 0.12, 3.25, 0.58, hiss, CORAL, 2.2),
                  mono("vocal roughness & gap hiss", 0.0, -1.28, 16, CORAL, 3.55), sec=0.65, sfx="pop")
        # Visual 3: Shimmering static wall
        self.at("video")
        wall_box = rbox(4.25, -0.05, 3.85, 3.55, VIOLET, 0.08)
        grid = m.VGroup(*(box(3.15 + (j % 5) * 0.55, 0.68 - (j // 5) * 0.45, 0.48, 0.38,
                              CORAL if j in (3, 7, 11) else RULE, 0.55, 1.0) for j in range(15)))
        self.show(wall_box, label("Video", 4.25, 1.30, 26, VIOLET), grid,
                  mono("static wall shimmer ('boil')", 4.25, -1.28, 16, CORAL, 3.55), sec=0.65, sfx="pop")
        # Animate static wall shimmer wobble
        for k in range(2):
            self.go(*(c.animate.set_fill(CORAL if (i + k) % 4 == 0 else RULE, 0.65) for i, c in enumerate(grid)),
                    sec=0.32, sfx="tick")
        self.takeaway("Each backbone fails in a specific layer — not everywhere at once.", IVORY)

        # 2.3 Why naive full-signal cleanup backfires
        self.cue("backfire", "Why Full-Signal Cleanup Backfires")
        self.show(rbox(-4.35, 0.55, 3.2, 1.35, SKY, 0.14),
                  label("Decoded Output", -4.35, 0.72, 24, SKY),
                  mono("sharp detail + flaw", -4.35, 0.22, 17, MUTED),
                  arrow(-2.65, 0.55, -1.72, 0.55, CORAL),
                  rbox(0.0, 0.55, 3.25, 1.35, CORAL, 0.14),
                  label("Unrestricted Net", 0.0, 0.72, 24, CORAL),
                  mono("edits 100% of signal", 0.0, 0.22, 17, MUTED),
                  arrow(1.72, 0.55, 2.65, 0.55, CORAL),
                  rbox(4.35, 0.55, 3.2, 1.35, CORAL, 0.14),
                  label("Good Layer Ruined", 4.35, 0.72, 24, CORAL),
                  mono("blur · hiss · drift", 4.35, 0.22, 17, AMBER), sec=0.95, sfx="draw")
        self.at("blurs")
        self.show(rbox(-3.15, -1.28, 5.6, 1.30, CORAL, 0.10),
                  label("Images: Full 100% Cleanup", -3.15, -0.96, 22, CORAL),
                  mono("Unseen TOPIQ drops  0.7073 → 0.6996", -3.15, -1.52, 18, IVORY, 5.2), sec=0.6, sfx="pop")
        self.at("full")
        self.show(rbox(3.15, -1.28, 5.6, 1.30, CORAL, 0.10),
                  label("Audio: Full-Band Flow", 3.15, -0.96, 22, CORAL),
                  mono("+5 to +12 dB hiss in quiet gaps", 3.15, -1.52, 18, IVORY, 5.2), sec=0.6, sfx="pop")
        self.takeaway("Averaging over uncertain high frequencies destroys what already worked.", CORAL)

        # 2.4 Universal Band-Separation Principle
        self.cue("principle", "Universal Band-Separation Principle")
        # Top branch: Keep Layer (untouched)
        self.show(rbox(-4.65, 0.28, 2.65, 1.25, SKY, 0.14),
                  label("Frozen Base", -4.65, 0.48, 23, SKY),
                  mono("x₀  (0 extra bits)", -4.65, 0.02, 17, MUTED), sec=0.55, sfx="pop")
        self.go(m.GrowArrow(arrow(-3.25, 0.65, -1.95, 1.15, MINT)),
                m.FadeIn(rbox(0.0, 1.25, 3.7, 0.92, MINT, 0.14)),
                m.FadeIn(label("Keep Layer (Untouched)", 0.0, 1.42, 22, MINT, 3.45)),
                m.FadeIn(mono("sharp edges · >6 kHz air · motion", 0.0, 1.02, 15, IVORY, 3.5)),
                sec=0.75, sfx="tick")
        # Bottom branch: Fix Layer through gated tiny refiner
        self.go(m.GrowArrow(arrow(-3.25, -0.05, -1.95, -0.62, VIOLET)),
                m.FadeIn(rbox(0.0, -0.68, 3.7, 1.15, VIOLET, 0.16)),
                m.FadeIn(label("Tiny Post-Refiner", 0.0, -0.44, 22, VIOLET)),
                m.FadeIn(mono("1.55M–8.0M  ·  smooth gate", 0.0, -0.92, 16, AMBER, 3.45)),
                sec=0.75, sfx="draw")
        self.go(m.GrowArrow(arrow(1.92, 1.15, 3.18, 0.55, MINT)),
                m.GrowArrow(arrow(1.92, -0.62, 3.18, 0.05, VIOLET)),
                m.FadeIn(rbox(4.65, 0.28, 2.75, 1.25, AMBER, 0.16)),
                m.FadeIn(label("Clean Output", 4.65, 0.48, 23, AMBER)),
                m.FadeIn(mono("0 extra file bytes", 4.65, 0.02, 17, MINT)), sec=0.75, sfx="chime")
        self.at("zero")
        self.show(formula("x̂  =  x<sub>0</sub>  +  Gate(x<sub>0</sub>) · FixOnly( f(x<sub>0</sub>) )", 0, -2.02, 36, IVORY),
                  sec=0.65)
        self.takeaway("Fix only the broken subspace — keep the compressed file bit-exact.", MINT)
        self.finish()


# =========================================================================== ACT 3
class Act3(Chapter):
    CH = 3

    def construct(self):
        self.part_images()
        self.part_audio()
        self.part_video()
        self.finish()

    # ------------------------------------------------------------ 3A: Images
    def part_images(self):
        M = self.metrics
        iv5, iv4 = M["images_v5"], M["images_v4"]

        self.cue("img_base", "Images: Frozen PULSE-L + Tiny Refiner")
        self.show(photo_mob("highlands", -3.80, 0.15, 4.35),
                  mono("SCOTTISH HIGHLANDS  ·  CC0", -3.80, -1.58, 16, MUTED), sec=0.65, sfx="pop")
        # Size comparison horizontal bars (Kodak24 mean KB)
        bars = [
            ("JPEG q85", iv5["jpeg_kb"], MUTED),
            ("AVIF q63", iv5["avif_kb"], VIOLET),
            ("OmniImage-V5", iv5["kodak_kb"], SKY),
        ]
        for i, (name, kb, col) in enumerate(bars):
            y = 1.05 - i * 0.92
            bw = 3.55 * (kb / 100.0)
            self.show(mono(name, -0.05, y, 18, col, 2.2),
                      box(1.30 + bw / 2, y, bw, 0.44, col, 0.85, 0),
                      mono(f"{kb:.1f} KB", 1.30 + bw + 0.78, y, 18, IVORY, 1.35), sec=0.45, sfx="bar")
        self.at("slight")
        self.show(rbox(2.55, -1.68, 6.4, 0.72, CORAL, 0.12),
                  mono("Base flaws: sky banding · color cast · 2×2 foliage grid", 2.55, -1.68, 16, CORAL, 6.15),
                  sec=0.55, sfx="tick")
        self.takeaway(f"Kodak24 mean: {iv5['kodak_kb']} KB ({iv5['ratio_vs_jpeg']} vs JPEG, {iv5['ratio_vs_avif']} vs AVIF)", SKY)

        self.cue("img_refiner", "OmniImageRefinerV5: Split Color & Brightness")
        self.show(rbox(-4.7, 0.25, 2.55, 1.2, SKY, 0.14),
                  label("PULSE-L Out", -4.7, 0.44, 22, SKY),
                  mono("Y, Cb, Cr split", -4.7, -0.02, 16, MUTED), sec=0.5, sfx="pop")
        # Chroma branch (100%)
        self.go(m.GrowArrow(arrow(-3.35, 0.62, -2.05, 1.15, AMBER)),
                m.FadeIn(rbox(0.15, 1.20, 4.2, 0.95, AMBER, 0.14)),
                m.FadeIn(label("Color (Cb, Cr): 100%", 0.15, 1.38, 22, AMBER)),
                m.FadeIn(mono("removes global cast & tint", 0.15, 0.96, 16, IVORY)), sec=0.65, sfx="draw")
        # Luma branch (15% smooth-masked)
        self.at("fifteen")
        self.go(m.GrowArrow(arrow(-3.35, -0.10, -2.05, -0.68, VIOLET)),
                m.FadeIn(rbox(0.15, -0.72, 4.2, 1.18, VIOLET, 0.16)),
                m.FadeIn(label(f"Brightness (Y): {iv5['y_scale_pct']}% Masked", 0.15, -0.45, 22, VIOLET)),
                m.FadeIn(formula("s(Y) = exp(−|∇Y| / 0.035)", 0.15, -0.98, 24, SKY)), sec=0.75, sfx="draw")
        self.go(m.GrowArrow(arrow(2.32, 1.15, 3.42, 0.52, AMBER)),
                m.GrowArrow(arrow(2.32, -0.65, 3.42, -0.02, VIOLET)),
                m.FadeIn(rbox(4.78, 0.25, 2.55, 1.2, MINT, 0.16)),
                m.FadeIn(label("1.55M Params", 4.78, 0.44, 21, MINT)),
                m.FadeIn(mono("0 extra bits", 4.78, -0.02, 17, IVORY)), sec=0.65, sfx="chime")
        self.at("DeepGaze")
        self.takeaway("Trained on 53,283 real images · DeepGazeIII eye-tracking + ColorVideoVDP", SKY)

        self.cue("img_sweep", "30 Unseen Images: Band-Separation Sweep")
        # Bar chart of unseen TOPIQ-FR-PIPAL (higher is better)
        sweep = [
            ("Stock\nPULSE-L", iv5["topiq_stock"], MUTED),
            ("Chroma\n0% Y", 0.7101, SKY),
            ("Locked\n15% Y", iv5["topiq_locked"], MINT),
            ("Full\n100% Y", iv5["topiq_full"], CORAL),
        ]
        base_y, lo, hi = -1.25, 0.695, 0.713
        self.show(line(-5.1, base_y, 5.1, base_y, RULE, 2.5),
                  mono("Unseen TOPIQ-FR-PIPAL  (higher is better)", 0, 1.72, 19, MUTED), sec=0.45)
        for i, (lbl, val, col) in enumerate(sweep):
            x = -3.75 + i * 2.50
            h = 2.45 * (val - lo) / (hi - lo)
            self.show(box(x, base_y + h / 2, 1.45, h, col, 0.85, 0),
                      mono(f"{val:.4f}", x, base_y + h + 0.26, 20, col),
                      mono(lbl.replace("\n", " "), x, base_y - 0.36, 17, IVORY, 2.2), sec=0.48, sfx="bar")
        self.at("every")
        self.show(rbox(0, -2.30, 11.4, 0.62, MINT, 0.12),
                  mono(f"Locked 15% wins EVERY metric:  TOPIQ {iv5['topiq_delta']}  ·  PSNR {iv5['psnr_delta']}  ·  Color {iv5['de2000_delta']} dE  ·  Exposure {iv5['luma_bias_delta']}",
                       0, -2.30, 17, MINT, 11.1), sec=0.65, sfx="chime")
        self.takeaway("Unrestricted cleanup blurs texture; 15% smooth-masked brightness dominates.", IVORY)

        self.cue("img_v4", "Dual-Mode Option: Pixel-Faithful V4")
        # Side-by-side comparison cards: OmniImage-V5 vs OmniImage-V4
        self.show(rbox(-3.20, 0.15, 5.75, 3.15, SKY, 0.11),
                  label("OmniImage-V5 (Generative)", -3.20, 1.25, 24, SKY, 5.25),
                  mono(f"{iv5['kodak_kb']} KB Kodak  ({iv5['ratio_vs_jpeg']} vs JPEG)", -3.20, 0.52, 19, IVORY, 5.25),
                  mono(f"TOPIQ {iv5['topiq_locked']}  ·  0 extra refiner bits", -3.20, -0.18, 17, MUTED, 5.25),
                  mono("Best for maximum compression", -3.20, -0.92, 17, SKY, 5.25), sec=0.65, sfx="pop")
        self.show(rbox(3.20, 0.15, 5.75, 3.15, MINT, 0.12),
                  label("OmniImage-V4 (Pixel-Faithful)", 3.20, 1.25, 24, MINT, 5.25),
                  mono(f"{iv4['kodak_kb']} KB Kodak ({iv4['savings_vs_ms']} vs MS Pass 0)", 3.20, 0.52, 19, IVORY, 5.25),
                  mono(f"TOPIQ {iv4['topiq']} vs {iv4['ms_pass0_topiq']} · PSNR {iv4['psnr_db']} dB", 3.20, -0.18, 17, MUTED, 5.25),
                  mono("Zero generative pixel-shift at 1:1", 3.20, -0.92, 17, MINT, 5.25), sec=0.65, sfx="chime")
        self.takeaway("Both live in one .omni format — honest Rate–Distortion–Perception choice.", IVORY)

    # ------------------------------------------------------------ 3B: Audio
    def part_audio(self):
        M = self.metrics["audio_v7"]

        self.cue("aud_ms", "Audio: Mid / Side Stereo Rotation")
        left, right = stereo_chord_demo(3.0)
        # Show short crisp waveform window for L & R -> M & S
        sl = slice(int(0.22 * SR), int(0.245 * SR), 2)
        l_w, r_w = left[sl], right[sl]
        self.show(mono("Raw DAC: 15.68 kbps  (codes L & R separately at fixed depth)", 0, 1.72, 19, MUTED), sec=0.45)
        self.show(mono("L", -5.5, 0.85, 24, SKY), signal(0.3, 0.85, 10.2, 0.52, l_w, SKY),
                  mono("R", -5.5, -0.35, 24, AMBER), signal(0.3, -0.35, 10.2, 0.52, r_w, AMBER),
                  sec=0.85, sfx="draw")
        self.at("Mid")
        self.show(formula("M = (L + R) / 2   (center)", -3.1, -1.68, 30, IVORY),
                  formula("S = (L − R) / 2   (stereo width)", 3.1, -1.68, 30, AMBER), sec=0.65, sfx="pop")
        self.takeaway("Listen closely: warm chord in the center, sparkling chimes panned wide.", AMBER)

        # Live listening demo 1: Full stereo (ambient bed COMPLETELY MUTED)
        self.cue("aud_demo_stereo", "")
        self.audio_playhead(solo=False)

        self.cue("aud_cancel", "Subtract Right from Left")
        m_w, s_w = (l_w + r_w) * 0.5, (l_w - r_w) * 0.5
        self.show(mono("M", -5.5, 0.72, 24, IVORY), signal(0.3, 0.72, 10.2, 0.58, m_w, IVORY),
                  mono("S", -5.5, -0.78, 24, AMBER), signal(0.3, -0.78, 10.2, 0.72, s_w, AMBER), sec=0.8, sfx="draw")
        self.takeaway("Centered chord cancels to zero — only stereo width survives in S.", AMBER)

        # Live listening demo 2: Side channel solo (ambient bed COMPLETELY MUTED)
        self.cue("aud_demo_side", "")
        self.audio_playhead(solo=True)

        # Causal Prior + Rust rANS
        self.cue("aud_prior", "BiHierAudioPriorV7 + Zero-Drift rANS")
        # Visual 2D token grid showing causal time + codebook depth autocomplete
        grid = m.VGroup()
        for q in range(6):
            for ti in range(10):
                cx = -5.3 + ti * 0.44
                cy = 1.15 - q * 0.36
                past = (ti < 6) or (ti == 6 and q < 3)
                cur = (ti == 6 and q == 3)
                col = AMBER if cur else (SKY if past else RULE)
                grid.add(box(cx, cy, 0.36, 0.28, col, 0.88 if (past or cur) else 0.28, 1.0))
        self.show(grid, mono("past frames + coarser layers → predict next token", -3.3, -1.32, 16, SKY, 5.2),
                  sec=0.8, sfx="draw")
        self.at("autocomplete")
        self.show(arrow(-0.6, 0.25, 0.35, 0.25, VIOLET),
                  rbox(3.35, 0.95, 5.4, 1.05, VIOLET, 0.15),
                  label("BiHierAudioPriorV7 (23.18M)", 3.35, 1.15, 22, VIOLET, 5.1),
                  mono("causal autocomplete → Rust rANS", 3.35, 0.70, 17, IVORY), sec=0.7, sfx="pop")
        self.at("twenty")
        # Bitrate reduction bars
        rates = [("Raw DAC", 15.68, MUTED), ("V7 Stereo", 10.8, AMBER), ("V7 Voice", 7.1, MINT)]
        for i, (nm, kbps, col) in enumerate(rates):
            y = -0.18 - i * 0.62
            bw = 2.60 * (kbps / 16.0)
            self.show(mono(nm, 1.00, y, 17, col, 1.55),
                      box(1.92 + bw / 2, y, bw, 0.36, col, 0.85, 0),
                      mono(f"{kbps:.1f} kbps" if i != 1 else "9.9–12.0 kbps", 1.92 + bw + 1.02, y, 16, IVORY, 1.85),
                      sec=0.45, sfx="bar")
        self.takeaway(f"Saves {M['savings_vs_dac']} vs raw DAC  ·  {M['ratio_vs_opus']} smaller than 96–128k Opus/M4A", AMBER)

        # Band-limited 0-6 kHz Rectified Flow + per-channel M/S gate + 4/4 unseen PQ
        self.cue("aud_flow", "OmniStereoFlowV7: 0–6 kHz Taper & M/S Gate")
        # Left: Cosine crossover frequency response curve w(f)
        freqs = np.linspace(0.0, 24.0, 240)
        wf = 0.5 * (1.0 + np.cos(np.pi * np.clip((freqs - 5.5) / 1.0, 0.0, 1.0)))
        ax_x0, ax_x1, ax_y0, ax_y1 = -5.85, -0.55, -0.75, 1.35
        xs = ax_x0 + (ax_x1 - ax_x0) * (freqs / 24.0)
        ys = ax_y0 + (ax_y1 - ax_y0) * wf
        curve = m.VMobject(stroke_color=AMBER, stroke_width=3.2).set_points_as_corners(
            np.column_stack((xs, ys, np.zeros(len(xs)))))
        self.show(line(ax_x0, ax_y0, ax_x1, ax_y0, RULE, 2.2),
                  line(ax_x0, ax_y0, ax_x0, ax_y1, RULE, 2.2),
                  curve,
                  mono("0 kHz", ax_x0 + 0.28, ax_y0 - 0.30, 15, MUTED),
                  mono("6 kHz", ax_x0 + (ax_x1 - ax_x0) * 6 / 24, ax_y0 - 0.30, 16, AMBER),
                  mono("24 kHz", ax_x1 - 0.35, ax_y0 - 0.30, 15, MUTED),
                  mono("Flow fixes 0–6 kHz", -4.45, 1.62, 16, AMBER),
                  mono("6.5–24 kHz DAC air untouched", -1.95, 0.38, 15, MINT, 2.7), sec=0.85, sfx="draw")
        # Independent Mid & Side energy gates
        self.at("Independent")
        self.show(rbox(-3.2, -1.86, 5.4, 1.02, SKY, 0.12),
                  mono("Independent M & S energy gates:", -3.2, -1.60, 16, SKY, 4.95),
                  mono("0 hiss in gaps · 0 phantom stereo on mono", -3.2, -2.08, 15, IVORY, 4.95), sec=0.55, sfx="tick")
        # Right: 4/4 unseen stereo songs beating raw DAC on Meta Audiobox PQ
        self.at("four")
        self.show(label("4 / 4 Unseen Stereo Songs", 3.25, 1.48, 24, MINT),
                  mono("Unseen Meta Audiobox PQ  (higher = better)", 3.25, 1.02, 15, MUTED, 5.6), sec=0.45)
        for i, tr in enumerate(M["tracks"]):
            y = 0.42 - i * 0.62
            self.show(rbox(3.25, y, 5.55, 0.48, MINT, 0.10),
                      mono(f"{tr['label']}  {tr['v7_kbps']:.1f}k", 1.55, y, 16, IVORY, 1.9),
                      mono(f"{tr['raw_pq']:.2f} → {tr['v7_pq']:.2f}", 3.55, y, 16, SKY, 1.8),
                      mono(tr["delta_pq"], 5.25, y, 17, MINT, 1.1), sec=0.36, sfx="bar")
        self.takeaway(f"8.0M 2-step flow · {M['pq_mean_gain']} mean gain · {M['decode_speed']} decode", MINT, sfx="chime")

    def audio_playhead(self, solo: bool = False):
        pcm, _ = clip_audio(self.key)
        self.add(label("Side Channel Solo:  S = (L − R) / 2" if solo else "Full Stereo:  Left & Right",
                       0, 2.48, 36, AMBER if solo else SKY, 12.0, font="Georgia"))
        n_bars = 300
        for i in range(1 if solo else 2):
            peaks = np.abs(pcm[:, i]).reshape(n_bars, -1).max(axis=1)
            y = 0.05 if solo else (0.85 - i * 1.75)
            col = AMBER if (solo or i == 1) else SKY
            xs = np.linspace(-5.1, 5.5, n_bars)
            pts = [pos(x, y + sgn * 1.45 * a) for sgn in (1, -1) for x, a in zip(xs[::sgn], peaks[::sgn])]
            self.add(m.Polygon(*pts, fill_color=col, fill_opacity=0.85, stroke_width=0),
                     mono("S" if solo else "LR"[i], -5.65, y, 26, col))
        self.add(mono("0.0 s", -5.1, -2.05, 18, MUTED), mono("3.0 s", 5.3, -2.05, 18, MUTED),
                 mono("LIVE AUDIO  ·  ambient music muted", 0, -2.85, 19, MINT))
        marker = line(-5.1, -1.75, -5.1, 1.65, IVORY, 3.0)
        self.add(marker)
        self.go(marker.animate.set_x(5.5), rate_func=m.linear, sec=3.0)
        self.remove(marker)

    # ------------------------------------------------------------ 3C: Video
    def part_video(self):
        M = self.metrics["video_v52"]
        f_dir = WORK / "coast_frames"
        f01 = np.asarray(Image.open(f_dir / "f01.png").convert("RGB"))

        self.cue("vid_base", "Video: Three Streams Inside One .omni File")
        # Strip of 6 real coastline frames (static cliff left, moving waves right)
        thumbs = []
        for i, idx in enumerate((1, 8, 16, 24, 32, 40)):
            im = np.asarray(Image.open(f_dir / f"f{idx:02d}.png").convert("RGB"))
            thumbs.append(picture(im, -4.65 + i * 1.86, 0.72, 1.72))
        self.show(*thumbs, sec=0.85, lag=0.08, sfx="pop")
        self.show(box(-4.65, 0.72, 1.80, 1.04, SKY, 0, 3.2),
                  mono("OmniImage Keyframe", -4.65, -0.18, 16, SKY, 2.3),
                  mono("DCVC-UF HT-L (120.5M)  ·  8-frame chunks  ·  4×–13× vs H.264", 1.15, -0.18, 17, VIOLET, 8.6),
                  sec=0.65, sfx="tick")
        self.at("Audio")
        t = np.linspace(0, 1, 420)
        wave = np.sin(2 * np.pi * 24 * t) * (0.4 + 0.6 * np.sin(2 * np.pi * 3 * t) ** 2)
        self.go(m.Create(signal(0, -1.42, 10.8, 0.42, wave, AMBER)),
                m.FadeIn(mono("OmniAudio-V7  ·  48 kHz Stereo Soundtrack", 0, -2.18, 18, AMBER)),
                sec=0.8, sfx="draw")
        self.takeaway("One container: Image keyframes + 8-frame neural video + stereo audio.", IVORY)

        # Real engineering catch: 48-frame 720p HD recursive feedback drift (-1.7 dB)
        self.cue("vid_catch", "The 48-Frame Recursive Feedback Catch")
        # Left: real Iceland frame highlighting static cliff vs rolling waves
        self.show(picture(f01, -3.65, 0.48, 4.45),
                  box(-4.92, 0.15, 1.75, 1.55, MINT, 0.0, 2.8),
                  mono("static cliff", -4.92, -1.02, 16, MINT),
                  box(-2.45, 0.35, 1.75, 1.45, SKY, 0.0, 2.8),
                  mono("moving waves", -2.45, -1.02, 16, SKY), sec=0.75, sfx="pop")
        # Right: Stage-1 recursive loop diagram + PSNR drift curve over 48 frames
        self.at("trap")
        self.show(rbox(2.95, 1.25, 5.2, 0.82, CORAL, 0.14),
                  mono("Stage-1 Bug: prev_enhanced → U-Net stem", 2.95, 1.25, 17, CORAL, 4.95), sec=0.55, sfx="tick")
        ax_x0, ax_x1, ax_y0, ax_y1 = 0.55, 5.45, -1.35, 0.45
        fs = np.linspace(0, 48, 49)
        base_y = np.full_like(fs, ax_y1 - 0.28)
        drift_y = (ax_y1 - 0.28) - 1.25 * (fs / 48.0) ** 1.7
        xs = ax_x0 + (ax_x1 - ax_x0) * (fs / 48.0)
        c_base = m.VMobject(stroke_color=SKY, stroke_width=2.8).set_points_as_corners(
            np.column_stack((xs, base_y, np.zeros(len(xs)))))
        c_drift = m.VMobject(stroke_color=CORAL, stroke_width=3.2).set_points_as_corners(
            np.column_stack((xs, drift_y, np.zeros(len(xs)))))
        self.go(m.Create(line(ax_x0, ax_y0, ax_x1, ax_y0, RULE, 2.0)),
                m.Create(line(ax_x0, ax_y0, ax_x0, ax_y1, RULE, 2.0)),
                m.Create(c_base), m.Create(c_drift),
                m.Create(line(ax_x1, float(base_y[-1]), ax_x1, float(drift_y[-1]), CORAL, 3.0)), sec=1.1, sfx="draw")
        self.show(mono("Frame 1", ax_x0 + 0.40, ax_y0 - 0.30, 15, MUTED),
                  mono("Frame 48 (720p HD)", ax_x1 - 0.95, ax_y0 - 0.30, 15, CORAL),
                  mono(f"{M['stage1_drift_db']} drift", 4.35, -0.22, 19, CORAL), sec=0.55, sfx="pop")
        self.takeaway("Short 25-frame clips hid recursive drift; 49-frame 720p HD exposed it.", CORAL)

        # Clean V5.2 fix: non-recursive U-Net + cumulative-bounded static lock
        self.cue("vid_fix", "OmniVideo-V5.2: Mathematically Drift-Free")
        self.show(rbox(-4.55, 0.65, 2.85, 1.32, SKY, 0.14),
                  label("Raw Decoded", -4.55, 0.88, 22, SKY),
                  mono("x_dec[t], x_dec[t−1]", -4.55, 0.34, 16, IVORY, 2.65),
                  arrow(-3.05, 0.65, -2.15, 0.65, MINT),
                  rbox(-0.25, 0.65, 3.6, 1.32, VIOLET, 0.15),
                  label("Non-Recursive U-Net", -0.25, 0.88, 22, VIOLET, 3.4),
                  mono("2.80M  ·  no feedback!", -0.25, 0.34, 16, MINT),
                  arrow(1.62, 0.65, 2.45, 0.65, MINT),
                  rbox(4.35, 0.65, 3.55, 1.32, MINT, 0.14),
                  label("Bounded Static Lock", 4.35, 0.88, 22, MINT, 3.35),
                  mono("cap ≤ 0.65 · no pan ghost", 4.35, 0.34, 16, IVORY, 3.35), sec=0.95, sfx="draw")
        self.at("cumulative")
        self.show(formula("d<sub>t</sub> = max( |x<sub>dec,t</sub> − x<sub>dec,t−1</sub>|,  |enh<sub>t</sub> − out<sub>t−1</sub>| )",
                          0, -0.78, 30, IVORY), sec=0.65, sfx="tick")
        self.at("Shimmer")
        self.show(rbox(-3.1, -1.90, 5.4, 0.82, MINT, 0.14),
                  mono(f"Static shimmer: {M['shimmer_reduction']}", -3.1, -1.90, 21, MINT),
                  rbox(3.1, -1.90, 5.4, 0.82, SKY, 0.14),
                  mono(f"48-frame drift: {M['drift_v52']}  (Frame 1 ≡ Frame 1M)", 3.1, -1.90, 20, SKY, 5.15),
                  sec=0.65, sfx="chime")
        self.takeaway("Identical input distribution at Frame 1 and Frame 1,000,000.", MINT)


# =========================================================================== ACT 4
class Act4(Chapter):
    CH = 4

    def construct(self):
        V = self.metrics["verification"]

        # 4.1 Goodhart's Law visually
        self.cue("goodhart", "Goodhart's Law in Compression")
        ax_x0, ax_x1, ax_y0, ax_y1 = -4.6, 4.6, -1.45, 1.45
        self.show(line(ax_x0, ax_y0, ax_x1, ax_y0, RULE, 2.4),
                  line(ax_x0, ax_y0, ax_x0, ax_y1, RULE, 2.4),
                  mono("Training steps optimizing one proxy score  →", 0, ax_y0 - 0.35, 18, MUTED), sec=0.55)
        u = np.linspace(0, 1, 180)
        xs = ax_x0 + (ax_x1 - ax_x0) * u
        proxy_y = ax_y0 + 0.35 + 2.35 * (1.0 - np.exp(-3.2 * u))
        human_y = ax_y0 + 0.35 + 1.55 * np.sin(np.pi * 0.72 * u) - 0.55 * np.maximum(0.0, u - 0.48) ** 1.4 * 2.5
        c1 = m.VMobject(stroke_color=AMBER, stroke_width=3.5).set_points_as_corners(
            np.column_stack((xs, proxy_y, np.zeros(len(xs)))))
        c2 = m.VMobject(stroke_color=CORAL, stroke_width=3.5).set_points_as_corners(
            np.column_stack((xs, human_y, np.zeros(len(xs)))))
        self.go(m.Create(c1), m.FadeIn(mono("Proxy score climbs ↑", 3.1, 1.50, 20, AMBER)), sec=0.95, sfx="draw")
        self.at("while")
        self.go(m.Create(c2), m.FadeIn(mono("Real human quality bends ↓", 3.0, -0.58, 20, CORAL)), sec=0.95, sfx="pop")
        self.takeaway("Never grade a neural codec using the same judge you trained it on.", CORAL)

        # 4.2 Method 1: Train Judge != Eval Judge
        self.cue("split", "Method 1: Strict Train ≠ Eval Judge Split")
        self.show(rbox(-3.65, 0.10, 4.75, 3.05, VIOLET, 0.12),
                  label("Training Teachers", -3.65, 1.15, 26, VIOLET),
                  mono("DeepGazeIII  (eye-tracking)", -3.65, 0.42, 18, IVORY, 4.4),
                  mono("ColorVideoVDP  (vision JND)", -3.65, -0.18, 18, IVORY, 4.4),
                  mono("LPIPS · Oklab · STFT", -3.65, -0.78, 18, MUTED, 4.4), sec=0.75, sfx="pop")
        # Hard wall in center
        wall = line(0, -1.55, 0, 1.75, CORAL, 5.0)
        self.go(m.Create(wall), m.FadeIn(formula("≠", 0, -2.02, 46, CORAL)), sec=0.6, sfx="tick")
        self.at("held")
        self.show(rbox(3.65, 0.10, 4.75, 3.05, MINT, 0.12),
                  label("Held-Out Eval Judges", 3.65, 1.15, 26, MINT),
                  mono("TOPIQ-FR-PIPAL  (1.13M ratings)", 3.65, 0.42, 18, IVORY, 4.45),
                  mono("Meta Audiobox Aesthetics (PQ)", 3.65, -0.18, 18, IVORY, 4.45),
                  mono("NEVER trained on or backpropped", 3.65, -0.78, 17, MINT, 4.45), sec=0.75, sfx="chime")
        self.takeaway("Zero gradient leakage from evaluation judges into model weights.", MINT)

        # 4.3 Method 2: 336-Criterion ON-vs-OFF Ablations + Honesty Cut
        self.cue("ablate", "Method 2: 336-Criterion ON vs OFF Ablations")
        pills = [(-4.1, f"{V['audio_criteria']} Audio", AMBER),
                 (0.0,  f"{V['image_criteria']} Image", SKY),
                 (4.1,  f"{V['video_criteria']} Video", VIOLET)]
        for x, txt, col in pills:
            self.show(rbox(x, 1.12, 3.35, 0.92, col, 0.14), label(txt, x, 1.12, 26, col), sec=0.42, sfx="bar")
        self.at("spatial")
        # Honest card showing SpatialROIAdapter cut
        self.show(rbox(0, -0.78, 10.6, 1.95, CORAL, 0.12),
                  label("Cut Hypothesis: SpatialROIAdapter", 0, -0.22, 27, CORAL),
                  mono(f"Training loss looked great  →  real unseen bitrate regressed {V['cut_spatial_roi_bpp']}",
                       0, -0.86, 19, IVORY, 10.1),
                  mono("Verdict: DELETED  ·  never perturb frozen autoregressive latents",
                       0, -1.40, 18, AMBER, 10.1), sec=0.8, sfx="pop")
        self.takeaway("Every component must earn its keep on unseen files — or get deleted.", IVORY)

        # 4.4 Method 3: Live Blind Human Testing
        self.cue("blind", "Method 3: Live Blind Human Testing")
        steps = [
            (-4.2, "A", "Original or .omni?", SKY),
            (0.0,  "Mask", "Brief blank delay", MUTED),
            (4.2,  "B", "Randomized Mystery", AMBER),
        ]
        for i, (x, big, sub, col) in enumerate(steps):
            self.show(rbox(x, 0.35, 3.15, 2.05, col, 0.14),
                      label(big, x, 0.72, 38, col, font="Georgia"),
                      mono(sub, x, -0.15, 17, IVORY, 2.9), sec=0.48, sfx="tick")
            if i < 2:
                self.go(m.GrowArrow(arrow(x + 1.65, 0.35, x + 2.55, 0.35, IVORY)), sec=0.28)
        self.show(rbox(0, -1.58, 10.8, 0.82, MINT, 0.12),
                  mono(f"Sample-locked {V['abx_switch_ms']} switch  ·  zero labels until finish  ·  exact binomial p-value",
                       0, -1.58, 18, MINT, 10.4), sec=0.65, sfx="chime")
        self.takeaway("Honesty before hype: report every win and every cut hypothesis.", MINT)
        self.finish()


# =========================================================================== ACT 5
class Act5(Chapter):
    CH = 5

    def _draw_table(self, headings, rows, widths, colors):
        left = -sum(widths) / 2
        xs = [left + sum(widths[:i]) + w / 2 for i, w in enumerate(widths)]
        self.show(*(mono(h, x, 1.56, 17, MUTED, w - 0.22) for h, x, w in zip(headings, xs, widths)),
                  sec=0.45, sfx="tick")
        for i, (row, col) in enumerate(zip(rows, colors)):
            y = 0.78 - i * 0.96
            self.go(m.Create(line(left, y + 0.44, -left, y + 0.44, RULE, 1.6)),
                    chain(*(label(v, x, y, 21, col if j == 0 else IVORY, w - 0.24)
                            for j, (v, x, w) in enumerate(zip(row, xs, widths))), lag=0.06),
                    sec=0.52, sfx="bar")

    def construct(self):
        M = self.metrics
        iv5, iv4, au, vd, vr = (M["images_v5"], M["images_v4"], M["audio_v7"], M["video_v52"], M["verification"])

        # 5.1 Network Sizes & Compression
        self.cue("sizes", "Network Sizes & Compression Gains")
        self._draw_table(
            ("Modality", "What We Built", "Extra Bits", "Verified Compression"),
            [
                ("Images V5",  f"{iv5['refiner_params_m']:.2f}M YCbCr refiner", "0 B",
                 f"{iv5['kodak_kb']} KB Kodak ({iv5['ratio_vs_jpeg']} JPEG / {iv5['ratio_vs_avif']} AVIF)"),
                ("Images V4",  f"{iv4['params_m']:.1f}M pixel-faithful",        iv4["savings_vs_ms"],
                 f"{iv4['kodak_kb']} KB · zero shift at 1:1"),
                ("Audio V7",   f"{au['prior_params_m']:.1f}M prior + {au['flow_params_m']:.0f}M flow", "−23%–37%",
                 f"{au['stereo_kbps']} stereo · {au['voice_kbps']} voice"),
                ("Video V5.2", f"{vd['base_params_m']:.1f}M HT-L + {vd['refiner_params_m']:.1f}M lock", "0 B",
                 f"{vd['ratio_vs_h264']} vs H.264 · {vd['drift_v52']} drift"),
            ],
            (2.15, 3.65, 1.65, 4.95),
            (SKY, MINT, AMBER, VIOLET),
        )
        self.takeaway("Every post-refiner adds 0 extra bytes — the frozen bitstream stays bit-exact.", MINT)

        # 5.2 Speeds & Non-Circular Verification
        self.cue("speeds", "Real-World Speeds & Verification")
        self._draw_table(
            ("Stream", "Decode Speed", "Held-Out Perceptual Win"),
            [
                ("Images V5",  iv5["speed_1080p"],  f"Unseen TOPIQ {iv5['topiq_delta']} · {iv5['de2000_delta']} dE · {iv5['luma_bias_delta']} luma bias"),
                ("Audio V7",   au["decode_speed"],  f"{au['pq_wins']} beat raw DAC ({au['pq_mean_gain']})"),
                ("Video V5.2", vd["speed_note"],    f"{vd['shimmer_reduction']} static shimmer · {vd['drift_v52']} 48f drift"),
                ("Protocol",   "Zero-drift Rust rANS", f"{vr['total_criteria']} forensic checks · Train ≠ Eval · Blind ABX"),
            ],
            (2.25, 3.45, 6.70),
            (SKY, AMBER, VIOLET, MINT),
        )
        self.takeaway("Practical consumer GPU speeds with mathematically exact cross-chip decode.", SKY)

        # 5.3 Clean Close: [0, 1] Ruler Callback + .omni Logo (ZERO GitHub URL!)
        self.cue("close", "")
        cb = ruler(0, 1.25, 9.6, 0.50)
        self.show(cb, mono("0", -4.8, 0.78, 18, MUTED), mono("1", 4.8, 0.78, 18, MUTED), sec=0.85, sfx="draw")
        self.at("Predict")
        self.show(label("Predict what you can.", 0, 0.05, 34, IVORY, 11.8, font="Georgia"), sec=0.55, sfx="tick")
        self.at("broken")
        self.show(label("Fix only the broken layer. Verify without cheating.", 0, -0.68, 28, SKY, 11.8), sec=0.65, sfx="tick")
        self.at("verify")
        self.show(rbox(0, -2.02, 5.2, 1.08, SKY, 0.14, 2.6, 0.18),
                  label("OmniCodec   ·   .omni", 0, -2.02, 34, IVORY, 4.9, font="Georgia"),
                  sec=0.85, sfx="chime")
        self.finish(tail=1.8)


SCENES = {1: Act1, 2: Act2, 3: Act3, 4: Act4, 5: Act5}


# --------------------------------------------------------------------------- rendering & assembly
def probe_video(path: Path):
    info = json.loads(run("ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_read_frames,width,height,r_frame_rate",
                          "-of", "json", path, capture_output=True, text=True).stdout)
    v = info["streams"][0]
    if v["r_frame_rate"] != f"{FPS}/1":
        raise ValueError(f"Unexpected frame rate: {v}")
    return int(v["nb_read_frames"]), int(v["width"]), int(v["height"])


def render_act(ch: int, folder: Path, dims: tuple[int, int], metrics: dict, hex_word: str):
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK, prefix=f"cairo-act{ch}-") as media:
        with m.tempconfig(dict(pixel_width=dims[0], pixel_height=dims[1], frame_rate=FPS,
                               background_color=BG, media_dir=media, text_dir=str(Path(media) / "text"),
                               write_to_movie=True, format="mp4", progress_bar="none",
                               disable_caching=True, verbosity="ERROR")):
            scene = SCENES[ch](renderer=CheckedRenderer())
            scene.metrics = metrics
            scene.hex_word = hex_word
            scene.render()
            src = Path(scene.renderer.file_writer.movie_file_path)
            n, w, h = probe_video(src)
            if (w, h) != dims or n != scene.frame or not n:
                raise RuntimeError(f"Act {ch}: {w}x{h} has {n} decoded frames vs {scene.frame} checked")
            dst = folder / f"act{ch}.mp4"
            src.replace(dst)
            report = dict(chapter=ch, width=w, height=h, fps=FPS, frame_checks=n,
                          decoded_frames=n, passed=True, cues=scene.track, sfx=scene.sfx_events)
            (folder / f"layout_act{ch}.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"PASS   Act {ch}   {n:,} checked / {n:,} decoded   {w}×{h}  ({n/FPS:.2f}s)", flush=True)
            return report


def assemble(folder: Path, reports: list[dict], output: Path):
    """Assemble checked acts with warm ducked Welch Labs ambient pad, muted live demos, & tactile SFX."""
    spf = SR // FPS
    total_frames = sum(r["decoded_frames"] for r in reports)
    total_samples = total_frames * spf

    bed = _synth_ambient_bed(total_samples)
    voice_mix = np.zeros((total_samples, 2), dtype=np.float32)
    demo_mix = np.zeros((total_samples, 2), dtype=np.float32)
    sfx_mix = np.zeros((total_samples, 2), dtype=np.float32)
    bed_mask = np.ones(total_samples, dtype=np.float32)

    offset_f = 0
    for r in reports:
        for cue in r["cues"]:
            s0 = (offset_f + cue["frame"]) * spf
            clip, _ = clip_audio(cue["key"])
            n = min(len(clip), total_samples - s0)
            if n <= 0:
                continue
            if cue.get("mute_bed"):
                # Completely mute ambient underscore during live Mid/Side listening demo!
                demo_mix[s0:s0 + n] += clip[:n]
                fade = int(0.25 * SR)
                bed_mask[s0:s0 + n] = 0.0
                if s0 >= fade:
                    bed_mask[s0 - fade:s0] = np.minimum(bed_mask[s0 - fade:s0], np.linspace(1.0, 0.0, fade))
                e1 = min(total_samples, s0 + n + fade)
                if e1 > s0 + n:
                    bed_mask[s0 + n:e1] = np.minimum(bed_mask[s0 + n:e1], np.linspace(0.0, 1.0, e1 - (s0 + n)))
            else:
                voice_mix[s0:s0 + n] += clip[:n]
        for ci, ev in enumerate(r.get("sfx", [])):
            s0 = (offset_f + ev["frame"]) * spf
            s = _synth_sfx(ev["kind"], idx=ci)
            n = min(len(s), total_samples - s0)
            if 0 <= s0 < total_samples and n > 0:
                sfx_mix[s0:s0 + n, 0] += s[:n]
                sfx_mix[s0:s0 + n, 1] += s[:n]
        offset_f += r["decoded_frames"]

    # Smooth gentle sidechain ducking of ambient pad whenever narrator speaks
    v_abs = np.abs(voice_mix[:, 0])
    win = int(0.35 * SR)
    v_env = np.convolve(v_abs, np.ones(win, dtype=np.float32) / win, mode="same")
    duck = np.where(v_env > 0.008, 0.58, 1.0).astype(np.float32)
    # Smooth duck envelope to prevent clicks
    duck = np.convolve(duck, np.ones(int(0.18 * SR), dtype=np.float32) / int(0.18 * SR), mode="same")
    # Global fade-in / fade-out of ambient pad
    fi, fo = int(1.0 * SR), int(1.6 * SR)
    bed_mask[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    bed_mask[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

    mix = bed * (bed_mask * duck)[:, None] + voice_mix + demo_mix + sfx_mix
    peak = float(np.max(np.abs(mix)))
    if peak > 0.88:
        mix *= 0.88 / peak

    with tempfile.TemporaryDirectory(dir=WORK, prefix="mux-") as scratch:
        tmp = Path(scratch)
        concat = tmp / "concat.txt"
        concat.write_text("".join(f"file '{folder}/act{r['chapter']}.mp4'\n" for r in reports))
        wav_p = tmp / "mix.flac"
        sf.write(str(wav_p), np.clip(mix, -0.95, 0.95), SR, subtype="PCM_16")
        movie = tmp / "film.mp4"
        tick = f"(TB*{FPS})"
        clock = (f"setts=pts=STARTDTS+(N+round((PTS-DTS)*{tick}))/{tick}"
                 f":dts=STARTDTS+N/{tick}:duration=1/{tick}")
        output.parent.mkdir(parents=True, exist_ok=True)
        run("ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", concat,
            "-i", wav_p, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-bsf:v", clock,
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2", "-movflags", "+faststart", movie)
        n, w, h = probe_video(movie)
        if n != total_frames:
            raise RuntimeError(f"Assembled frames {n} != checked frames {total_frames}")
        movie.replace(output)
        print(f"WROTE  {output}  ·  {w}×{h}  ·  {n:,} frames ({n/FPS:.2f}s)  ·  {output.stat().st_size/1e6:.2f} MB", flush=True)


def verify_output(output: Path):
    info = json.loads(run("ffprobe", "-v", "error", "-show_entries",
                          "format=duration,size:stream=codec_type,codec_name,width,height,pix_fmt,r_frame_rate,sample_rate,channels,bit_rate",
                          "-of", "json", output, capture_output=True, text=True).stdout)
    vol = subprocess.run(["ffmpeg", "-nostdin", "-i", str(output), "-af", "volumedetect", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    peaks = [ln.strip() for ln in vol.splitlines() if "mean_volume" in ln or "max_volume" in ln]
    print("VERIFY", json.dumps(info, indent=1), flush=True)
    print("AUDIO ", " | ".join(peaks), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tts", "render", "assemble", "verify", "all"], default="all")
    ap.add_argument("--chapters", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    ap.add_argument("-q", "--quality", choices=["l", "h"], default="h")
    args = ap.parse_args()

    dims = (854, 480) if args.quality == "l" else (1920, 1080)
    folder = WORK / f"render_{dims[1]}p"
    metrics = load_metrics()
    extract_coast_frames()
    hex_word = rust_example()

    if args.stage in ("tts", "all"):
        asyncio.run(synthesize(args.chapters))
    if args.stage in ("render", "all"):
        for ch in args.chapters:
            render_act(ch, folder, dims, metrics, hex_word)
    if args.stage in ("assemble", "all"):
        reports = [json.loads((folder / f"layout_act{ch}.json").read_text()) for ch in args.chapters]
        out = OUT_MP4 if args.quality == "h" else WORK / "preview_480p.mp4"
        assemble(folder, reports, out)
    if args.stage in ("verify", "all"):
        out = OUT_MP4 if args.quality == "h" else WORK / "preview_480p.mp4"
        verify_output(out)


if __name__ == "__main__":
    main()
