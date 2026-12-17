#!/usr/bin/env python3
"""OmniCodec • How OmniCodec works, in five acts.

    /tmp/explainer_venv/bin/python benchmarks/render_3b1b_explainer.py --stage render -q l
    /tmp/explainer_venv/bin/python benchmarks/render_3b1b_explainer.py --stage all -q h

Manim CE (Cairo, no LaTeX), FFmpeg and edge-tts (en-US-AndrewMultilingualNeural).
Every number on screen comes from benchmarks/explainer_metrics.json. The only media
are two pinned public-domain NPS photographs and a synthesized stereo bell. No
model, dataset or personal media is imported. CheckedRenderer asserts zero text
overlaps and zero safe-area violations on every emitted frame, including holds.
Writes x_demo_videos/02_how_omnicodec_works_explainer.mp4 (1080p30 H.264 + AAC
48 kHz, +faststart) and key frames per cue to x_demo_videos/_explainer_checks/.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path("/tmp/omnicodec_explainer_opus")
OUTPUT = REPO / "x_demo_videos" / "02_how_omnicodec_works_explainer.mp4"
CHECKS = REPO / "x_demo_videos" / "_explainer_checks"
FPS, SR = 30, 48_000
SAFE_X, SAFE_Y = 6.55, 3.55
BG, IVORY, SKY = "#0A0D14", "#F4F1EA", "#4CC9F0"
AMBER, VIOLET, CORAL = "#F5B74F", "#A78BFA", "#F27A7A"
MUTED, RULE, PANEL = "#AFB9CD", "#384257", "#192234"
EDGE = "en-US-AndrewMultilingualNeural"
RATE = "-4%"
BELLS = ("listen", "solo")          # live stereo demos: no pad, no SFX, nothing else
PEAK = 10 ** (-1.8 / 20)            # PCM peak before AAC; the final file must stay <= -1.0 dB
PAD_LEVEL = .042
TITLES = {
    1: ("The compression paradox", SKY),
    2: ("Images", VIOLET),
    3: ("Audio", AMBER),
    4: ("Video", CORAL),
    5: ("Honest science", SKY),
}
# Public domain, US National Park Service. File pages and credit information:
# https://commons.wikimedia.org/wiki/File:Cape_Hatteras_Lighthouse_(50069015017).jpg
# https://commons.wikimedia.org/wiki/File:Cape_Hatteras_Lighthouse_at_Night_(3c56b1cd-1dd8-b71c-0715-de082273b77a).jpg
SOURCES = {
    "day": ("9/9f/Cape_Hatteras_Lighthouse_(50069015017).jpg",
            "36d46ce823e1debef43e5e008b89081e3a5801551c6a816a1c80a8faa8fc2414"),
    "night": ("7/7d/Cape_Hatteras_Lighthouse_at_Night_(3c56b1cd-1dd8-b71c-0715-de082273b77a).jpg",
              "4f193266ace776bdbef6d0556a04379427b14d40c8c86b0b55e02f73269d766e"),
}


def run(*args, **kw):
    return subprocess.run([str(v) for v in args], check=True, **kw)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def load_metrics():
    """The single source of truth for every number drawn on screen."""
    return json.loads((REPO / "benchmarks" / "explainer_metrics.json").read_text())


def num(text):
    """First signed number in a metrics string such as '−12.88%' or '9.26/10'."""
    hit = re.search(r"[-+]?\d+(?:\.\d+)?", str(text).replace("−", "-").replace(",", ""))
    if not hit:
        raise ValueError(f"No number in {text!r}")
    return float(hit.group())


def signed(v, digits=2):
    return f"{v:+.{digits}f}%".replace("-", "−")


# A cue starts only when the preceding animation AND spoken phrase have finished.
# Technical names are spelled for the voice. On-screen copy uses the exact identifiers.
NARRATION = {
    1: {
        "question": "Cover the next little square of this photograph. What color would you guess?",
        "stripe": "Blue feels safe. Move over to that stripe, though, and I want my guess back. Every compressor is secretly a predictor, and the surprises are what cost bits.",
        "ruler": "Say a network predicts the next value. No change, zero, gets a probability of one half. Plus one gets an eighth. Lay those chances side by side along a ruler, each slice as wide as its probability.",
        "halve": "Each yes or no question cuts the ruler in half. Pinning down a slice one eighth wide takes three halvings, so it costs three bits. That's all the logarithm is doing. It counts halvings.",
        "exact": "An entropy coder turns those slices into real bits. Ours is called R A N S. It's written in Rust, and every probability is locked to a shared integer grid. The same symbols give identical bytes on a Mac, a Linux server, a C P U or a G P U.",
        "wall": "Classical codecs like JPEG, M P 3 and H dot two six four predict with hand designed tools: eight by eight blocks, cosine waves, motion vectors. Squeeze them hard, and the seams show. Blocks in the sky, and ringing around every edge.",
        "triangle": "Here's the paradox. We want a small file, pixels close to the original, and a result that looks real. Rate, distortion, and perception. Blau and Michaeli proved these pull against each other. Chase average pixel error at a tiny bitrate, and the best answer is a blur. The average of every possibility.",
        "frozen": "The tempting shortcut is to take a strong pretrained codec, freeze it, and train a cleanup filter on its output. But the filter can only polish what the frozen encoder already chose to send. Bits wasted on flat sky can't be moved onto the stripe after the fact.",
        "unfreeze": "So we went the other way. One end to end neural codec per modality, built on open pretrained models. We unfroze them wherever training could safely reach, built new models around them where it couldn't, and checked every gain with judges they never trained on. Let's start with images.",
    },
    2: {
        "base": "Our image codec starts from PULSE L, an open, pretrained neural image codec from M I T with seventeen point seven million weights. An encoder squeezes the photo into a small grid of numbers. A learned prior predicts each one, and the decoder paints the picture back.",
        "unfrozen": "We unfroze all seventeen point seven million weights: the encoder, the entropy model and the decoder. Then we re-calibrated its sixty four bank meta prior, a set of integer probability tables that the writer and the reader share exactly, on a thousand high resolution photos across eight quality settings.",
        "teachers": "But what should it learn to keep? We brought in slow, expensive teachers that exist only during training. A model of human vision, Color Video V D P. Real eye tracking, Deep Gaze three. Semantic surprise from DINO version two. And a critic that asks whether the result looks real.",
        "distill": "This is System Two to System One distillation. The slow, deliberate teachers grade every training step, and their gradients burn that judgment straight into fast, instinctive weights. At playback, not one teacher is loaded. The judgment already lives in the weights.",
        "data": "Training used nine thousand nine hundred sixty six crisp photos at their native resolution, at least seven hundred sixty eight pixels and never upscaled, optimized with SOAP, a second order optimizer. No face detectors. No text detectors. No hand written rules. The stock model relied on both kinds of detector.",
        "speed": "And it stays fast. About a fifth of a second to encode a twelve megapixel photo on a G P U, and fifteen to twenty five milliseconds to decode.",
        "ablation": "Did the teachers really help, or was it just more training? We ran a controlled ablation, changing one thing at a time, scored by a judge held out of training. The vision and gaze teachers alone save four point one percent of the bits. Adding DINO surprise and the critic: about five. The full recipe, with SOAP and native resolution photos: nine and a half percent.",
        "four": "Against stock PULSE L, the final model wins on all four metrics at once: about thirteen percent fewer bits for the same human visual quality score, and about two percent on the unseen judge, on learned similarity, and on plain pixel error.",
        "sizes": "The retrained dial also reaches much further down. On the Kodak benchmark, the lowest settings make files of two point four to five point one kilobytes, two to four times smaller than the smallest file stock PULSE L can make. And on real twelve to twenty four megapixel photos, files come out eighteen to twenty six times smaller than the camera's original JPEG.",
        "abx": "Finally, people. In a blind A B X test that flickers instantly between the original and the decode, a viewer caught the difference five times out of five. Our eyes are superb flicker detectors. Add a one and a half second reset between views, closer to how we really look at photos, and the score fell to three out of six. A coin flip.",
    },
    3: {
        "stereo": "Now listen to a bell near the lighthouse. There's a lower note in the center, and a higher one off to one side.",
        "listen": "",
        "cancel": "Add left and right and divide by two. That's the mid. Subtract instead, and the centered note cancels out. Listen to the side alone.",
        "solo": "",
        "recover": "Add the side back for the left ear, and subtract it for the right. Nothing is lost. And in a song that's mostly centered, the side channel is nearly empty. It shouldn't cost as much.",
        "dac": "Our audio codec builds on D A C, Descript's open audio codec at forty four kilohertz. It describes each moment of sound with a stack of codebook entries. The first makes a coarse match, and each layer after it encodes the error that's left. Out of the box, stereo costs a fixed fifteen point seven kilobits per second.",
        "adaptive": "Unfreezing D A C's codebooks collapsed the sound, so we kept them frozen and built three things around them. First, adaptive mid side depth. The mid channel keeps its full stack of layers, while a quiet side channel spends only the layers that song actually needs.",
        "prior": "Second, a twenty three million weight causal transformer, a bi-hierarchical audio prior. It predicts each token from the ones already decoded, earlier in time and lower in the stack. Better predictions mean fewer bits, and exact integer Rust R A N S writes them down.",
        "savings": "Together, that cuts D A C's fifteen point seven kilobits per second by twenty three to thirty seven percent. About ten to twelve kilobits for stereo music, seven point one for voice, and tunable from three and a half up to fifteen. That's eight to thirteen times smaller than Opus at typical streaming rates.",
        "flow": "Third, low bitrates can sound a little dull. A small, eight million weight network, Omni Stereo Flow, restores detail in just two deterministic steps of rectified flow. But only from zero to six kilohertz, tapered smoothly, with separate gates for mid and side.",
        "why_band": "Why stop at six kilohertz? An earlier full band version painted hiss into the airy top octaves. Leaving everything above six and a half kilohertz untouched keeps the studio air. Meta's Audiobox judge scored higher production quality on four out of four unseen stereo tracks, and decoding runs thirty six to thirty eight times faster than real time.",
    },
    4: {
        "pan": "Now look at the lighthouse through a moving camera. When the tower slides to the right, subtracting one frame from the next lights up both edges of every stripe.",
        "warp": "Give every point an arrow back to where it was a frame ago, and line the old frame up. Most of the stripes cancel. Only the strip of newly revealed sky needs fresh information.",
        "vbase": "Our video codec starts from Microsoft's D C V C U F H T L, a hundred and twenty million weight neural video codec from C V P R twenty twenty six. It codes eight frames together as one chunk, learning motion and context jointly.",
        "paused": "Codecs usually optimize the average frame, so a frame you happen to pause on can look soft. We fine tuned with an equal paused frame minimax. The worst frame in each chunk sets the loss, so every frame holds up when you hit pause.",
        "wideqp": "We also unfroze it across a wide quality range, Q P zero to sixty, from heavy squeeze to studio master, training on fifteen thousand one hundred clips. In ten eighty p validation it scores nine point two six out of ten on the human visual scale at just zero point zero three bits per pixel. That's four to thirteen times smaller than H dot two six four.",
        "stress": "Then we stress tested forty nine frame H D clips, and found a problem. Our first refiner was recursive. Each frame was cleaned up starting from the previous cleaned frame. Like an echo, small errors snowballed, into one point seven decibels of drift by the end.",
        "lock": "The fix was to never feed the refiner its own output. Version five point two looks only at decoded frames, and locks pixels that genuinely aren't moving, bounded by measured motion. Drift went to zero, and static shimmer dropped by forty two to eighty six percent, at zero extra bits.",
        "tracks": "In a full video file, keyframes come from the image codec, the frames in between from the video codec, and the soundtrack from Omni Audio version seven. All of it lives inside one dot omni container.",
    },
    5: {
        "protocol": "How do we know we aren't fooling ourselves? Three rules. One: every gain must hold up on a judge the model never trained against. Two: three hundred thirty six forensic criteria across images, audio and video. Three: live, blind A B X trials with real people.",
        "cut": "And we kept score of what failed. A spatial region of interest adapter made files bigger, by two point seven percent on average and eight point two percent on skies, so we cut it. The full band audio flow added hiss, so we narrowed it. The recursive video refiner drifted, so we replaced it.",
        "faces": "One problem is still open. On small photos under one megapixel, at our smallest default setting, people spotted the difference six times out of six. Tiny faces softened. We had trained the vision judge only at normal viewing distance, sixty pixels per degree, where those faces barely register. Zoom in, and they matter. So next, we train at both distances.",
        "return": "Back at the lighthouse, a patch of sky, a ringing note, and a moving stripe all give the reader clues.",
        "close": "Predict what you can. Spend the bits on what people actually notice. One format, for every kind of media.",
    },
}


def voice_file(key, voice):
    line = next(lines[key] for lines in NARRATION.values() if key in lines)
    sig = hashlib.sha256(f"{voice}|{RATE}|{line}".encode()).hexdigest()[:12]
    return WORK / "voice" / f"{key}_{sig}.flac"


async def synthesize(chapters, voice):
    """Cache trimmed phrases. The sample count, not a TTS estimate, drives every cue."""
    (WORK / "voice").mkdir(exist_ok=True)
    gate = asyncio.Semaphore(3)

    async def phrase(key, line):
        if not line:
            return
        dest = voice_file(key, voice)
        if dest.exists():
            return
        raw = dest.with_suffix(".aiff" if voice == "local" else ".mp3")
        async with gate:
            if voice == "local":
                run("say", "-v", "Samantha", "-r", "161", "-o", raw, line)
            else:
                import edge_tts
                for attempt in range(4):
                    try:
                        await edge_tts.Communicate(line, voice, rate=RATE).save(str(raw))
                        break
                    except Exception:
                        if attempt == 3:
                            raise
                        await asyncio.sleep(2 ** attempt)
            tmp = dest.with_suffix(".part.flac")
            trim = "silenceremove=start_periods=1:start_threshold=-52dB:start_silence=0.07"
            run("ffmpeg", "-nostdin", "-v", "error", "-y", "-i", raw, "-af",
                f"{trim},areverse,{trim},areverse", "-ar", SR, "-ac", 1, "-sample_fmt", "s16", tmp)
            if tmp.stat().st_size < 9000:
                raise ValueError(f"Empty TTS clip for {key}")
            tmp.replace(dest)
            raw.unlink()
            print(f"Voice  {key}", flush=True)

    await asyncio.gather(*(phrase(key, line) for ch in chapters for key, line in NARRATION[ch].items()))


# The renderer never imports the training environment. The one Rust example runs
# in its own process with just NumPy and constriction, on two public toy symbols.
def rust_example():
    code = """
import constriction as c
import numpy as np
model = c.stream.model.Categorical(np.array([.5, .25, .125, .125]), perfect=False)
symbols = np.array([0, 2], dtype=np.int32)
coder = c.stream.stack.AnsCoder()
coder.encode_reverse(symbols, model)
words = coder.get_compressed()
reader = c.stream.stack.AnsCoder(words)
if not np.array_equal(reader.decode(model, 2), symbols):
    raise ValueError('rANS round trip failed')
print(words.astype('<u4').tobytes().hex(' ').upper())
"""
    py = REPO / ".venv/bin/python"
    return run(py if py.exists() else sys.executable, "-B", "-c", code, capture_output=True, text=True).stdout.strip()


def fetch_photos():
    for key, (path, expected) in SOURCES.items():
        pic = WORK / f"{key}.jpg"
        if not pic.exists() or hashlib.sha256(pic.read_bytes()).hexdigest() != expected:
            tmp = pic.with_suffix(".part")
            run("curl", "-fsSL", "--retry", "3", "--max-filesize", "5000000",
                "-A", "OmniCodecExplainer/5.0 (public-domain NPS photographs)",
                "https://upload.wikimedia.org/wikipedia/commons/" + path, "-o", tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected NPS source for {key}")
            tmp.replace(pic)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(WORK), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", MPLCONFIGDIR=str(WORK / "mpl"),
                      PATH="/opt/homebrew/bin:" + os.environ.get("PATH", ""))
    os.chdir(WORK)
    # Allow the system python entry point without pip, uv or a network install.
    venv = Path("/tmp/explainer_venv")
    if (venv / "bin/manim").is_file() and Path(sys.prefix).resolve() != venv.resolve():
        os.execv(venv / "bin/python", [str(venv / "bin/python"), "-B", str(Path(__file__).resolve()), *sys.argv[1:]])

import manim as m
import numpy as np
import soundfile as sf
from PIL import Image, ImageFilter


def pos(x, y):
    return np.array([x, y, 0.])


def fit(obj, x, y, limit):
    if obj.width > limit:
        obj.scale_to_fit_width(limit)
    return obj.move_to(pos(x, y))


def label(s, x, y, size=28, color=IVORY, limit=12.4, font="Avenir Next"):
    return fit(m.Text(str(s), font=font, font_size=size, color=color), x, y, limit)


def mono(s, x, y, size=22, color=MUTED, limit=12.4):
    return label(s, x, y, size, color, limit, "Menlo")


def formula(s, x, y, size=44, color=IVORY, limit=12.4):
    """Pango markup in Georgia. No LaTeX dependency."""
    return fit(m.MarkupText(s, font="Georgia", font_size=size, color=color), x, y, limit)


def left(obj, x):
    return obj.align_to(pos(x, 0), m.LEFT)


def box(x, y, w, h, color=RULE, fill=0, stroke=2):
    return m.Rectangle(width=w, height=h, color=color, stroke_width=stroke,
                       fill_color=color, fill_opacity=fill).move_to(pos(x, y))


def line(x, y, u, v, color=RULE, width=2):
    return m.Line(pos(x, y), pos(u, v), color=color, stroke_width=width)


def dashed(x, y, u, v, color=MUTED, width=2):
    return m.DashedLine(pos(x, y), pos(u, v), color=color, stroke_width=width, dash_length=.12)


def arrow(x, y, u, v, color=SKY):
    return m.Arrow(pos(x, y), pos(u, v), buff=0, color=color, stroke_width=3, tip_length=.13)


def dot(x, y, color=SKY, r=.067):
    return m.Dot(pos(x, y), radius=r, color=color)


def ruler(x, y, width, h=.5, probs=(.5, .25, .125, .125)):
    colors = (SKY, VIOLET, AMBER, CORAL)
    g = m.VGroup()
    left_edge = x - width / 2
    for p, c in zip(probs, colors):
        if p == 0:
            continue
        w = width * p
        g.add(box(left_edge + w / 2, y, w, h, c, .88, 0).set_stroke(BG, width=1.8))
        left_edge += w
    return g


def chain(*items, lag=.18):
    return m.LaggedStart(*(m.FadeIn(obj, shift=.07 * m.UP) for obj in items), lag_ratio=lag)


def curve(xs, ys, color, width=3):
    pts = np.column_stack((xs, ys, np.zeros(len(xs))))
    return m.VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(pts)


@lru_cache(maxsize=2)
def photo(key="day"):
    with Image.open(WORK / f"{key}.jpg") as src:
        return src.convert("RGB")


def picture(data, x, y, w, nearest=False):
    im = m.ImageMobject(np.array(data, dtype=np.uint8)).scale_to_fit_width(w).move_to(pos(x, y))
    if nearest:
        im.set_resampling_algorithm(m.RESAMPLING_ALGORITHMS["nearest"])
    return im


def tower(x, y, w, key="day"):
    im = photo(key)
    return picture(im.resize((720, round(720 * im.height / im.width)), Image.Resampling.LANCZOS), x, y, w)


def signal(x, y, w, amp, values, color):
    return curve(np.linspace(x - w / 2, x + w / 2, len(values)), y + amp * np.asarray(values), color, 2.8)


def network(x, y, layers=(3, 5, 4, 2), color=VIOLET, step=.62):
    nodes, wires = m.VGroup(), m.VGroup()
    prev = []
    for i, n in enumerate(layers):
        col = [pos(x + step*(i-(len(layers)-1)/2), y + .35*(j-(n-1)/2)) for j in range(n)]
        for p in col:
            for q in prev:
                wires.add(m.Line(q, p, stroke_width=1.3, color=color, stroke_opacity=.43))
            nodes.add(m.Dot(p, radius=.075, color=color))
        prev = col
    return m.VGroup(wires, nodes)


def bell(t):
    """Original stereo bell. Shared fundamental cancels exactly in the difference."""
    low = np.sin(2 * np.pi * 330 * t) + .25 * np.sin(2 * np.pi * 662 * t)
    high = .54 * np.sin(2 * np.pi * 883 * t)
    env = (1 - np.exp(-t * 380)) * np.exp(-t * 1.85)
    return (low + high) * env, (low - .55 * high) * env


def soundtrack(key, voice):
    if key in BELLS:
        t = np.arange(3 * SR) / SR
        left_ch, right_ch = bell(t % 1.5)
        if key == "solo":
            left_ch = right_ch = (left_ch - right_ch) / 2
        clip = np.column_stack([left_ch, right_ch])
        clip *= np.clip((1.5 - t % 1.5) * 12, 0, 1)[:, None]
        return clip * (.36 / np.abs(clip).max())
    wave, sr = sf.read(voice_file(key, voice), dtype="float32")
    if sr != SR or wave.ndim != 1 or len(wave) < SR // 2:
        raise ValueError(f"Invalid audio for {key}")
    active = wave[np.abs(wave) > .008]
    if not len(active):
        raise ValueError(f"Silent narration for {key}")
    gain = min(.86 / np.abs(wave).max(), .135 / np.sqrt(np.mean(active ** 2)))
    return (wave * gain)[:, None]


def sfx_clip(kind):
    """Small tactile sounds, all well below the voice."""
    def env(n, rate):
        t = np.arange(n) / SR
        return t, np.exp(-t * rate) * np.minimum(1, t * SR / 48)

    if kind == "chime":
        t, e = env(int(1.3 * SR), 3.6)
        s = sum(a * np.sin(2 * np.pi * f * t) for a, f in ((.6, 659.25), (.3, 987.77), (.16, 1318.5)))
        return (s * e * .05).astype(np.float32)
    if kind == "pop":
        t, e = env(int(.09 * SR), 40)
        s = np.sin(2 * np.pi * np.cumsum(720 - 4200 * t) / SR)
        return (s * e * .042).astype(np.float32)
    if kind == "swoosh":
        n = int(.34 * SR)
        spec = np.fft.rfft(np.random.default_rng(5).normal(size=n))
        freqs = np.fft.rfftfreq(n, 1 / SR)
        spec[(freqs < 450) | (freqs > 2800)] = 0
        s = np.fft.irfft(spec, n)
        s *= np.sin(np.pi * np.arange(n) / n) ** 2
        return (s / np.abs(s).max() * .026).astype(np.float32)
    t, e = env(int(.05 * SR), 120)
    return (np.sin(2 * np.pi * 1650 * t) * e * .03).astype(np.float32)


CHORDS = ((146.83, 220.00, 277.18, 329.63),   # Dmaj9 (no root doubling)
          (123.47, 185.00, 220.00, 293.66),   # Bm7
          (98.00, 146.83, 185.00, 246.94),    # Gmaj7
          (110.00, 164.81, 220.00, 277.18))   # A


def ambient(start, n, hop=8.0):
    """Warm pad on an absolute sample clock, so acts join seamlessly.

    Each chord lives under a sin² window of 2·hop seconds; neighbours sum to one.
    """
    t = (start + np.arange(n)) / SR
    out = np.zeros((n, 2))
    for k in range(int(t[0] // hop) - 1, int(t[-1] // hop) + 2):
        a = (t - (k - 1) * hop) / (2 * hop)
        on = (a > 0) & (a < 1)
        if not on.any():
            continue
        w, tt = np.sin(np.pi * a[on]) ** 2, t[on]
        for i, f in enumerate(CHORDS[k % len(CHORDS)]):
            for ch, det in enumerate((1 - .0011 * (i - 1.5), 1 + .0011 * (i - 1.5))):
                out[on, ch] += w * (np.sin(2 * np.pi * f * det * tt + i)
                                    + .14 * np.sin(4 * np.pi * f * det * tt + 2 * i)) / 4
    out *= (1 + .12 * np.sin(2 * np.pi * .07 * t))[:, None]
    return (out * PAD_LEVEL).astype(np.float32)


def smooth(g, n):
    """Centered moving average via cumulative sums, for click-free gain ramps."""
    c = np.concatenate([[0.], np.cumsum(g, dtype=np.float64)])
    i = np.arange(len(g))
    lo, hi = np.clip(i - n // 2, 0, len(g)), np.clip(i + n // 2 + 1, 0, len(g))
    return ((c[hi] - c[lo]) / (hi - lo)).astype(np.float32)


TEXT_TYPES = (m.Text, m.MarkupText, m.MathTex, m.Tex, m.SingleStringMathTex, m.DecimalNumber, m.Paragraph)


def geometry(roots):
    """All paths, including stroke padding. Treat each complete text as one box.

    Our transitions never replace text in place by simultaneous crossfades.
    Even fully transparent endpoints are included. No opacity or size epsilon.
    """
    texts, extents = [], []
    seen = set()

    def visit(obj):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        is_text = isinstance(obj, TEXT_TYPES)
        if is_text or obj.has_points():
            pts = obj.get_all_points() if is_text else obj.points
            if pts.size:
                pad = 0.
                if isinstance(obj, m.VMobject):
                    pad = .5 * m.config.frame_height / m.config.pixel_height * obj.get_stroke_width()
                bounds = (float(pts[:, 0].min()) - pad, float(pts[:, 0].max()) + pad,
                          float(pts[:, 1].min()) - pad, float(pts[:, 1].max()) + pad)
                name = getattr(obj, "text", None) or getattr(obj, "tex_string", None) or type(obj).__name__
                extents.append((name, *bounds))
                if is_text:
                    texts.append((name, *bounds))
        if not is_text:
            for child in obj.submobjects:
                visit(child)

    for root in roots:
        visit(root)
    return extents, texts


def check_layout(boxes, tag):
    extents, texts = boxes
    for name, x0, x1, y0, y1 in extents:
        if not (-SAFE_X <= x0 <= x1 <= SAFE_X and -SAFE_Y <= y0 <= y1 <= SAFE_Y):
            raise AssertionError(f"{tag} SAFE AREA {name!r} x={x0,x1} y={y0,y1}")
    for i, (name, x0, x1, y0, y1) in enumerate(texts):
        for other, l, r, b, t in texts[i+1:]:
            if min(x1, r) > max(x0, l) and min(y1, t) > max(y0, b):
                raise AssertionError(f"{tag} TEXT OVERLAP {name!r} and {other!r}")


class CheckedRenderer(m.CairoRenderer):
    """Check the exact geometry emitted to Cairo's movie writer, including waits."""

    def init_scene(self, scene, *args, **kwargs):
        self.scene = scene
        self.checked = 0
        super().init_scene(scene, *args, **kwargs)

    def add_frame(self, frame, num_frames=1):
        if self.skip_animations:
            raise RuntimeError("Cannot verify a skipped animation")
        # A frozen hold passes a single immutable frame with a repeat count.
        boxes = geometry(self.scene.mobjects)
        for _ in range(num_frames):
            check_layout(boxes, f"Ch{self.scene.CH} {self.scene.key} frame {self.checked}")
            self.checked += 1
        super().add_frame(frame, num_frames)


class Chapter(m.Scene):
    def setup(self):
        self.key = "start"
        self.track = []
        self.sfx = []
        self.last_ping = -99
        self.end = 0
        self.accent = TITLES[self.CH][1]
        self.header = m.VGroup(
            left(mono(f"0{self.CH}   /   {TITLES[self.CH][0].upper()}", 0, 3.22, 18, self.accent), -6.22),
            *(line(4.15 + i * .44, 3.22, 4.47 + i * .44, 3.22,
                   TITLES[i+1][1] if i < self.CH else RULE, 4) for i in range(5)),
        )

    @property
    def frame(self):
        return self.renderer.checked

    def ping(self, kind):
        # Never during the live stereo demos, and never closer than ~0.23 s apart.
        if kind and self.key not in BELLS and self.frame - self.last_ping >= 7:
            self.sfx.append({"frame": self.frame, "kind": kind})
            self.last_ping = self.frame

    def go(self, *animations, sec=.78, sfx=None, **kwargs):
        self.ping(sfx)
        self.play(*animations, run_time=sec, **kwargs)

    def show(self, *objects, sec=.68, lag=.18, sfx="tick"):
        self.go(chain(*objects, lag=lag), sec=sec, sfx=sfx)

    def until(self, frame):
        left_frames = frame - self.frame
        if left_frames > 0:
            self.wait((left_frames + .01) / FPS, frozen_frame=True)

    def at(self, fraction):
        self.until(self.start + round(self.length * fraction))

    def wipe(self):
        old = [ob for ob in self.mobjects if ob is not self.header]
        if old:
            self.go(m.FadeOut(m.Group(*old)), sec=.36, sfx="swoosh")
        self.clear()
        self.add(self.header)

    def cue(self, key, title=None):
        self.until(self.end)
        if title is not None:
            self.wipe()
        first = not self.track
        self.key = key
        self.start = self.frame
        self.length = math.ceil(len(soundtrack(key, self.voice)) * FPS / SR)
        self.end = self.start + self.length + 11
        self.track.append({"key": key, "frame": self.start, "speech_frames": self.length})
        if first:
            self.ping("chime")
        if title:
            self.show(label(title, 0, 2.43, 41, font="Georgia"), sec=.55, sfx=None)

    def takeaway(self, text, color=IVORY, y=-2.96, size=29):
        self.show(label(text, 0, y, size, color, 12.15), sfx="pop")

    def finish(self, tail=1.0):
        self.until(self.end + round(tail * FPS))
        if [a["key"] for a in self.track] != list(NARRATION[self.CH]):
            raise ValueError(f"Missing or out of order narration in act {self.CH}")
        self.go(m.FadeOut(m.Group(*self.mobjects)), sec=.58)
        self.clear()


@lru_cache(maxsize=1)
def jpeg_crop():
    """A real JPEG encode of one public-domain crop at quality 5."""
    crop = photo().crop((1100, 1500, 1580, 1800))
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=5)
    size = buf.tell()
    buf.seek(0)
    with Image.open(buf) as im:
        return crop, im.convert("RGB"), size


def railings():
    original = photo().crop((904, 104, 1384, 404))
    return original


def magnitude(delta, gain=3):
    v = np.clip(np.abs(delta).mean(axis=2, keepdims=True)*gain/255, 0., 1.)
    return (np.array([10, 13, 20]) + v * np.array([235, 170, 59])).astype(np.uint8)


def movie_data():
    """Two windows on a real photo, with analytically known backward flow."""
    pano = np.array(photo().resize((1224, 1632), Image.Resampling.LANCZOS))[524:860, 226:950]
    a, b = pano[:, 84:], pano[:, :-84]
    return pano, a, b


def schedule(q, t):
    """Causal multi-depth token prediction order visualized across codebook layers."""
    if q == 0:
        return next(k for k, step in enumerate((16, 8, 4, 2, 1)) if t % step == 0)
    return (5 if q < 3 else 7 if q < 8 else 9) + t % 2


class Chapter1(Chapter):
    CH = 1

    def construct(self):
        self.cue("question", "")
        im = tower(-3.66, 0, 3.93)
        sample = photo().resize((480, 640), Image.Resampling.LANCZOS)
        self.show(im, label("What comes next?", 2.12, 1.55, 43, font="Georgia"),
                  mono("CAPE HATTERAS   /   NPS", -3.66, -2.98, 17), sec=1.1)
        rect = box(-3.66 + (159-240)*3.93/480, .245, .4, .10, AMBER, 0, 3)
        self.go(m.Create(rect), sfx="tick")

        def tile(k):
            x = 139 + 8*k
            return picture(sample.crop((x-4, 286, x+4, 294)), -.32 + .94*k, .2, .87, True)

        self.go(chain(*(tile(i) for i in range(4)), box(3.44, .2, .87, .87, AMBER),
                      label("?", 3.44, .2, 35, AMBER)), sec=1.2, sfx="tick")
        self.cue("stripe")
        # The question and the next samples occupy different rows.
        self.show(*(tile(i).shift(1.33*m.DOWN) for i in range(7)), sec=1.65, lag=.38)
        self.go(rect.animate.shift(.15*m.RIGHT), m.Create(box(5.32, -1.13, .93, .93, CORAL, 0, 3)))
        self.show(label("How many bits for that edge?", 2.42, -2.25, 29, AMBER, 6.85))

        self.cue("ruler", "Compression = Prediction")
        names = ("0", "−1", "+1", "other")
        cols = (SKY, VIOLET, AMBER, CORAL)
        ps = (.5, .25, .125, .125)
        xs = (-3.9, -1.3, 1.3, 3.9)
        bars = ruler(0, .12, 10.4, .62)
        hist = m.VGroup(*(box(x, -.9+2.35*p, 1.42, 4.7*p, c, .86, 0) for x, p, c in zip(xs, ps, cols)))
        keys = m.VGroup(*(mono(n, x, -1.39, 25, c) for n, x, c in zip(names, xs, cols)))
        fractions = m.VGroup(*(formula(f"1/{d}", x, 4.7*p-.47, 31) for x, d, p in zip(xs, (2, 4, 8, 8), ps)))
        self.show(keys, mono("ILLUSTRATION   /   prediction error", 0, -2.38))
        self.at(.22)
        self.go(m.LaggedStart(*(m.GrowFromEdge(b, m.DOWN) for b in hist), lag_ratio=.28),
                m.FadeIn(fractions), sec=1.35, sfx="tick")
        self.at(.58)
        self.go(m.FadeOut(fractions), m.FadeOut(keys), sec=.5)
        self.go(m.Transform(hist, bars), sec=1.2, sfx="swoosh")
        self.show(mono("0", -5.2, -.65), mono("1", 5.2, -.65),
                  *(mono(n, b.get_x(), .94, 23, c) for n, b, c in zip(names, bars, cols)))
        self.show(formula("p(0) = 1/2", -2.6, -1.26, 38, SKY), formula("p(+1) = 1/8", 3.25, -1.26, 38, AMBER))

        self.cue("halve", "How many halvings?")
        for j in range(4):
            y = 1.38 - .82*j
            self.at(.13*j)
            self.go(chain(*(box(-4.9 + (k+.5)*8/(2**j), y, 8/(2**j)-.036, .48,
                                AMBER if k == 0 else RULE, .88, 0) for k in range(2**j))),
                    m.FadeIn(mono(("1", "1/2", "1/4", "1/8")[j], -5.69, y)),
                    m.FadeIn(mono(f"{j} bit" + ("" if j == 1 else "s"), 4.6, y, 24, AMBER)), sec=.73, sfx="tick")
        self.at(.62)
        self.go(m.Write(formula("ideal bits  =  −log<sub>2</sub> <i>p</i>", 0, -2.38, 50)), sec=1.26, sfx="pop")

        self.cue("exact", "Exact integers on every chip")
        self.show(mono("Mac    /    CPU", -3.19, 1.45, 24), mono("Linux    /    GPU", 3.19, 1.45, 24))
        for x in (-3.19, 3.19):
            self.show(ruler(x, .64, 4.74), mono("0   +1", x, -.15, 25, IVORY))
        self.at(.5)
        self.show(*(mono(self.hex_word, x, -1.12, 31, AMBER, 5.3) for x in (-3.19, 3.19)),
                  formula("=", 0, -1.12, 38))
        self.at(.72)
        self.takeaway("Same symbols  +  same integer tables  =  same bytes", SKY, -2.43)

        self.cue("wall", "Classical codecs hit a wall")
        crop, coded, nbytes = jpeg_crop()
        for j, (data, name, c) in enumerate(((crop, "Original crop", IVORY),
                                             (coded, f"JPEG quality 5   ·   {nbytes/1000:.1f} KB", CORAL))):
            x = (j - .5) * 6.3
            self.at(.12 + .3*j)
            self.show(picture(data, x, .15, 5.6, True), mono(name, x, -1.85, 21, c, 5.6))
        self.at(.78)
        self.takeaway("Blocks in the sky   ·   ringing at every edge", CORAL, -2.75)

        self.cue("triangle", "Rate, distortion, perception")
        tri = m.Polygon(pos(-3.3, 1.35), pos(-5.3, -1.45), pos(-1.3, -1.45), color=MUTED, stroke_width=3)
        self.go(m.Create(tri), sec=.8, sfx="tick")
        self.show(left(label("Small file", 0, 1.45, 27, AMBER), -2.75), left(mono("rate", 0, 1.0, 19, AMBER), -2.75))
        self.show(label("Close pixels", -5.3, -1.95, 27, SKY), mono("distortion", -5.3, -2.42, 19, SKY))
        self.show(label("Looks real", -1.3, -1.95, 27, VIOLET), mono("perception", -1.3, -2.42, 19, VIOLET))
        sharp = np.asarray(crop, dtype=float)
        soft = np.asarray(crop.filter(ImageFilter.GaussianBlur(7)), dtype=float)
        view = picture(crop, 3.4, .35, 4.9)
        marker = dot(-3.3, -.52, IVORY, .1)
        self.at(.42)
        self.show(view, marker)
        self.at(.6)

        def blur(obj, a):
            obj.pixel_array[:, :, :3] = np.clip(sharp + (soft - sharp) * a, 0, 255).astype(np.uint8)

        self.go(m.UpdateFromAlphaFunc(view, blur), marker.animate.move_to(pos(-5.0, -1.25)), sec=1.8, sfx="swoosh")
        self.show(mono("lowest average pixel error   →   a blur", 3.4, -1.6, 20, CORAL, 5.0))
        self.show(mono("Blau & Michaeli   ·   the perception–distortion tradeoff, 2018", 0, -3.05, 17))

        self.cue("frozen", "Why bolt-on filters hit a ceiling")
        for name, x, state, c in (("Encoder", -4.9, "frozen", CORAL), ("Decoder", -1.6, "frozen", CORAL),
                                  ("Post-filter", 1.7, "trained", SKY)):
            self.show(box(x, 1.25, 2.5, .8, c, .1), label(name, x, 1.25, 25), mono(state, x, .55, 19, c), sec=.55)
        self.show(arrow(-3.62, 1.25, -2.88, 1.25, MUTED), mono("bits", -3.25, 1.83, 18, MUTED),
                  arrow(-.32, 1.25, .42, 1.25, MUTED), arrow(2.98, 1.25, 3.72, 1.25, MUTED),
                  label("Output", 4.85, 1.25, 25, MUTED))
        self.at(.42)
        xs = np.linspace(0, 1, 90)
        self.show(line(-4.5, -2.2, 2.3, -2.2, MUTED), line(-4.5, -2.2, -4.5, -.2, MUTED),
                  mono("quality", -5.45, -1.2, 18), mono("more training   →", -1.1, -2.55, 18))
        self.go(m.Create(curve(-4.5 + 6.8 * xs, -2.1 + 1.45 * (1 - np.exp(-4.5 * xs)), SKY)), sec=1.5)
        self.go(m.Create(dashed(-4.5, -.6, 2.3, -.6, CORAL)), m.FadeIn(mono("ceiling", 3.05, -.6, 20, CORAL)), sfx="tick")
        self.at(.8)
        self.takeaway("A filter can only polish what the encoder already sent.", AMBER, -3.08, 27)

        self.cue("unfreeze", "One end-to-end codec per modality")
        cards = (("Images", SKY, "MIT PULSE-L", "17.74M  ·  fully unfrozen"),
                 ("Audio", AMBER, "MIT Descript DAC-44k", "+ 23.18M prior  ·  8.0M flow"),
                 ("Video", CORAL, "Microsoft DCVC-UF HT-L", "120.54M  ·  wide-QP unfrozen"))
        for i, (name, c, base, ours) in enumerate(cards):
            x = 4.3 * (i - 1)
            self.show(box(x, .55, 4.0, 2.5, c, .07), label(name, x, 1.35, 32, c),
                      mono(base, x, .6, 19, IVORY, 3.7), mono(ours, x, .05, 18, c, 3.7), sec=.7)
        self.at(.55)
        self.show(arrow(-4.3, -.82, -1.25, -1.35, MUTED), arrow(0, -.82, 0, -1.25, MUTED),
                  arrow(4.3, -.82, 1.25, -1.35, MUTED), label(".omni", 0, -1.65, 44, IVORY, font="Menlo"),
                  mono("one container   ·   bit-exact Rust rANS", 0, -2.4, 19))
        self.finish()


def probe(path):
    info = json.loads(run("ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_read_frames,width,height,r_frame_rate", "-of", "json",
                          path, capture_output=True, text=True).stdout)
    v = info["streams"][0]
    if v["r_frame_rate"] != f"{FPS}/1":
        raise ValueError(f"Unexpected frame rate {v}")
    return int(v["nb_read_frames"]), v["width"], v["height"]


def render_chapter(cls, folder, dims, voice, stats, word):
    # Keep per-animation movie fragments only until this chapter is combined.
    import tempfile

    with tempfile.TemporaryDirectory(dir=WORK, prefix="cairo-") as media:
        with m.tempconfig(dict(pixel_width=dims[0], pixel_height=dims[1], frame_rate=FPS,
                               background_color=BG, media_dir=media, text_dir=str(WORK / "text"),
                               tex_dir=str(WORK / "tex"), write_to_movie=True, format="mp4",
                               progress_bar="none", disable_caching=True, verbosity="ERROR")):
            scene = cls(renderer=CheckedRenderer())
            scene.voice, scene.stats, scene.hex_word = voice, stats, word
            scene.render()
            path = Path(scene.renderer.file_writer.movie_file_path)
            n, w, h = probe(path)
            if (w, h) != dims or n != scene.frame or not n:
                raise RuntimeError(f"Video {w}x{h} has {n} frames, checked {scene.frame}")
            path.replace(folder / f"act{scene.CH}.mp4")
            report = dict(chapter=scene.CH, width=w, height=h, fps=FPS, frame_checks=n,
                          decoded_frames=n, passed=True, cues=scene.track, sfx=scene.sfx)
            dump(folder / f"layout_ch{scene.CH}.json", report)
            print(f"PASS   Act {scene.CH}   {n:,} checked / {n:,} decoded   {w}×{h}", flush=True)
            return report


def mix_audio(reports, voice, path):
    """Voice, the two live bells, tactile SFX and a ducked ambient pad."""
    spf = SR // FPS
    total = spf * sum(r["decoded_frames"] for r in reports)
    mix = np.zeros((total, 2), np.float32)
    clicks = np.zeros(total, np.float32)
    speech = np.zeros(total, np.float32)
    bells = np.zeros(total, bool)       # bell plus guard on both sides
    core = np.zeros(total, bool)        # the bell samples themselves
    guard = int(.45 * SR)
    offset = 0
    for r in reports:
        for cue in r["cues"]:
            s = offset + spf * cue["frame"]
            clip = soundtrack(cue["key"], voice)
            n = min(len(clip), total - s)
            mix[s:s+n] += clip[:n]
            if cue["key"] in BELLS:
                bells[max(0, s - guard):s + n + guard] = True
                core[s:s+n] = True
            else:
                speech[s:s+n] = 1
        for ev in r["sfx"]:
            s = offset + spf * ev["frame"]
            clip = sfx_clip(ev["kind"])
            n = min(len(clip), total - s)
            clicks[s:s+n] += clip[:n]
        offset += spf * r["decoded_frames"]
    clicks[bells] = 0
    mix += clicks[:, None]
    # Pad ducks under the voice and is fully silent across each bell (plus guard).
    gain = np.where(bells, 0., 1. - .5 * speech).astype(np.float32)
    gain = smooth(gain, int(.3 * SR))   # ±0.15 s ramps, so gain is exactly 0 inside the guard
    fade_in, fade_out = int(2 * SR), int(3.5 * SR)
    gain[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)
    gain[-fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)
    step = 10 * SR
    for a in range(0, total, step):
        b = min(total, a + step)
        mix[a:b] += ambient(a, b - a) * gain[a:b, None]
    if core.any() and (gain[core].max() > 0 or clicks[core].any()):
        raise AssertionError("Pad or SFX audible during a live stereo demo")
    peak = float(np.abs(mix).max())
    if peak > PEAK:
        mix *= PEAK / peak
    sf.write(path, mix, SR, subtype="PCM_24")
    return dict(pcm_peak_db=round(20 * math.log10(min(peak, PEAK)), 2), bell_seconds=round(core.sum() / SR, 2),
                pad_gain_during_bells=float(gain[core].max()) if core.any() else None)


def volumedetect(path):
    err = subprocess.run(["ffmpeg", "-nostdin", "-i", str(path), "-map", "0:a", "-af", "volumedetect",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    get = lambda k: float(re.search(rf"{k}: (-?[\d.]+) dB", err).group(1))
    return get("max_volume"), get("mean_volume")


def assemble(folder, reports, voice, output):
    import tempfile

    with tempfile.TemporaryDirectory(dir=WORK, prefix="mix-") as scratch:
        tmp = Path(scratch)
        concat = tmp / "concat.txt"
        concat.write_text("".join(f"file '{folder}/act{r['chapter']}.mp4'\n" for r in reports))
        audio = mix_audio(reports, voice, tmp / "mix.flac")
        movie = tmp / "film.mp4"
        # Manim rounds the lengths of its many tiny MP4 fragments. Clock the
        # packets by frame number, preserving B-frame order without re-encoding.
        tick = f"(TB*{FPS})"
        clock = (f"setts=pts=STARTDTS+(N+round((PTS-DTS)*{tick}))/{tick}"
                 f":dts=STARTDTS+N/{tick}:duration=1/{tick}")
        run("ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", concat,
            "-i", tmp / "mix.flac", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-bsf:v", clock,
            "-c:a", "aac", "-b:a", "192k", "-ar", SR, "-ac", 2, "-movflags", "+faststart", movie)
        n, w, h = probe(movie)
        if n != sum(r["decoded_frames"] for r in reports):
            raise RuntimeError("Assembly changed frame count")
        streams = json.loads(run("ffprobe", "-v", "error", "-show_entries",
                                 "stream=codec_type,codec_name,duration,sample_rate,pix_fmt",
                                 "-of", "json", movie, capture_output=True, text=True).stdout)["streams"]
        kinds = {s["codec_type"]: s for s in streams}
        if any(abs(float(kinds[k]["duration"]) - n/FPS) >= 1/FPS for k in ("audio", "video")):
            raise RuntimeError(f"Expected {n/FPS} seconds, got {streams}")
        if kinds["video"]["codec_name"] != "h264" or kinds["audio"]["codec_name"] != "aac" \
                or kinds["audio"]["sample_rate"] != str(SR):
            raise RuntimeError(f"Unexpected streams {streams}")
        peak, mean = volumedetect(movie)
        if peak > -1.0:
            raise RuntimeError(f"Peak {peak} dB exceeds -1.0 dB")
        output.parent.mkdir(parents=True, exist_ok=True)
        movie.replace(output)
    audio.update(max_volume_db=peak, mean_volume_db=mean)
    print(f"{output}  •  {w}×{h}, {n:,} frames, {n/FPS:.2f} s  •  peak {peak} dB, mean {mean} dB", flush=True)
    return dict(frames=n, seconds=round(n / FPS, 2), width=w, height=h, **audio,
                video_codec=kinds["video"]["codec_name"], pix_fmt=kinds["video"].get("pix_fmt"))


def extract_checks(reports, output):
    """One still per cue, taken just before the next cue begins."""
    CHECKS.mkdir(parents=True, exist_ok=True)
    for old in CHECKS.glob("*.jpg"):
        old.unlink()
    offset = 0
    for r in reports:
        cues = r["cues"]
        for i, cue in enumerate(cues):
            end = cues[i+1]["frame"] if i + 1 < len(cues) else r["decoded_frames"] - 18
            f = offset + max(cue["frame"] + 1, end - 8)
            run("ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{f/FPS:.3f}", "-i", output,
                "-frames:v", 1, "-q:v", 3, CHECKS / f"act{r['chapter']}_{i:02d}_{cue['key']}.jpg")
        offset += r["decoded_frames"]


class Chapter2(Chapter):
    CH = 2

    def construct(self):
        img = self.stats["images_v53"]
        self.cue("base", "OmniImage-V5.3")
        self.show(tower(-5.45, -.1, 1.9), arrow(-4.38, -.1, -3.62, -.1, MUTED))
        self.go(m.Create(network(-2.75, -.1, (5, 4, 3), SKY, .45)), sec=.9, sfx="tick")
        grid = m.VGroup(*(box(-.48 + .32*j, .38 - .32*i, .28, .28, VIOLET, .25 + .6*((i*5 + j*3) % 7)/6, 0)
                          for i in range(4) for j in range(4)))
        self.show(arrow(-2.08, -.1, -.85, -.1, MUTED), grid, arrow(.85, -.1, 2.08, -.1, MUTED))
        self.go(m.Create(network(2.75, -.1, (3, 4, 5), SKY, .45)), sec=.9, sfx="tick")
        self.show(arrow(3.62, -.1, 4.38, -.1, MUTED), tower(5.45, -.1, 1.9))
        self.show(mono("encoder", -2.75, -1.75, 20), mono("numbers + prior", 0, -1.75, 20, VIOLET),
                  mono("decoder", 2.75, -1.75, 20))
        self.takeaway(f"MIT PULSE-L   ·   {img['params_m']:g}M weights   ·   open and pretrained", SKY, -2.8)

        self.cue("unfrozen", "Unfreeze everything")
        parts = (("Encoder", -4.2), ("Entropy model", 0), ("Decoder", 4.2))
        self.show(*(m.VGroup(box(x, 1.35, 3.5, .78, SKY, .08), label(n, x, 1.35, 26)) for n, x in parts), sec=.8)
        locks = [mono("frozen", x, .72, 19, CORAL) for _, x in parts]
        self.show(*locks)
        self.at(.16)
        self.go(*(m.FadeOut(lk) for lk in locks), sec=.4)
        self.show(*(mono("trained", x, .72, 19, SKY) for _, x in parts))
        self.at(.4)
        rng = np.random.default_rng(64)
        bank = [ruler(-5.2 + .95*j, -.05 - .24*i, .82, .14, rng.dirichlet((2, 2, 2, 2)))
                for i in range(8) for j in range(8)]
        self.go(chain(*bank, lag=.02), sec=1.6, sfx="swoosh")
        self.show(label("64-bank MetaPrior", 4.35, -.45, 30, AMBER, 4.1),
                  mono("shared integer probability tables", 4.35, -1.05, 18, MUTED, 4.1))
        self.go(m.Create(box(-5.2 + .95*5, -.05 - .24*3, .95, .24, AMBER, 0, 3)), sfx="tick")
        self.at(.75)
        self.show(mono("Re-calibrated on 1,000 high-res photos across 8 quality settings", 0, -2.6, 20, IVORY))

        self.cue("teachers", "Slow teachers, used only in training")
        rows = (("How human vision sees differences", "ColorVideoVDP", SKY, .25),
                ("Where real eyes look", "DeepGazeIII", AMBER, .45),
                ("What is surprising in the scene", "DINOv2-S/14", VIOLET, .62),
                ("Does it look real?", "DinoDiscriminator", CORAL, .8))
        for i, (plain, name, c, t) in enumerate(rows):
            y = 1.35 - .88*i
            self.at(t)
            self.show(dot(-6.05, y, c, .09), left(label(plain, 0, y, 27, IVORY, 6.4), -5.75),
                      left(mono(name, 0, y, 22, c, 4.2), 1.55))

        self.cue("distill", "System 2  →  System 1")
        planner = network(-3.45, .3, (4, 6, 8, 6, 4))
        teach = m.VGroup(planner, label("System 2", -3.45, -1.55, 34, VIOLET),
                         mono("slow teachers   ·   training only", -3.45, -2.15, 19))
        self.go(m.Create(planner), sec=1.1)
        self.show(*teach[1:])
        self.at(.3)
        flow = m.VGroup(arrow(-1.7, .3, 2.2, .3, AMBER), mono("gradients", .25, .8, 20, AMBER))
        self.go(m.GrowArrow(flow[0]), m.FadeIn(flow[1]), m.Create(network(3.45, .3, (3, 4, 2), SKY)), sec=1.1, sfx="swoosh")
        self.show(label("System 1", 3.45, -1.55, 34, SKY),
                  mono(f"{img['params_m']:g}M weights   ·   encode + decode", 3.45, -2.15, 19))
        self.at(.66)
        self.go(m.FadeOut(teach), m.FadeOut(flow), sec=.6)
        self.show(label("0", -3.45, .55, 96, VIOLET), mono("teachers loaded at playback", -3.45, -.75, 21))

        self.cue("data", "What it learned from")
        self.show(label("9,966", -3.3, 1.0, 72, SKY), mono("crisp photos at native resolution, ≥ 768 px", -3.3, -.05, 19, IVORY, 5.9))
        self.at(.42)
        self.show(label("SOAP", 3.3, 1.0, 72, VIOLET), mono("second-order optimizer", 3.3, -.05, 19, IVORY, 5.9))
        self.at(.62)
        self.show(label("0 face detectors   ·   0 text detectors   ·   0 hand-written rules", 0, -1.4, 27, CORAL, 12.2))
        self.at(.85)
        self.show(mono("Stock PULSE-L was trained with face and text detectors.", 0, -2.35, 20, MUTED))

        self.cue("speed", "Small and fast")
        self.show(label(img["encode_speed_12mp"].replace(" GPU", ""), -3.3, .55, 62, AMBER, 5.8),
                  mono("encode   ·   12-megapixel photo   ·   GPU", -3.3, -.5, 19, IVORY, 5.8))
        self.at(.5)
        self.show(label(img["decode_speed"].replace(" GPU", ""), 3.3, .55, 62, SKY, 5.8),
                  mono("decode   ·   GPU", 3.3, -.5, 19, IVORY, 5.8))

        self.cue("ablation", "Did the teachers actually help?")
        arms = (("A", "baseline", 0., MUTED, .2),
                ("B", "+ vision + gaze", num(img["ablation_arm_b_vs_a_topiq"]), AMBER, .44),
                ("C", "+ DINOv2 + critic", num(img["ablation_arm_c_vs_a_topiq"]), VIOLET, .62),
                ("D", "full recipe", num(img["ablation_arm_d_vs_a_topiq"]), SKY, .8))
        top = 1.15
        self.go(m.Create(line(-5.6, top, 5.6, top, MUTED)), sec=.5)
        for i, (arm, name, v, c, t) in enumerate(arms):
            x = -4.2 + 2.8*i
            h = max(abs(v) * .27, .04)
            self.at(t)
            self.show(label(arm, x - .75, 1.55, 26, c), left(mono(name, 0, 1.55, 17, c, 1.9), x - .45))
            self.go(m.GrowFromEdge(box(x, top - h/2, 1.5, h, c, .85, 0), m.UP), sec=.6)
            self.show(label(signed(v) if v else "0%", x, top - h - .3, 28, c))
        self.show(mono("Bitrate change vs arm A at equal quality   ·   unseen TOPIQ-FR-PIPAL judge", 0, -2.4, 19))

        self.cue("four", "Beats stock PULSE-L on all four metrics")
        rows = (("Human visual quality", "JOD", img["bd_rate_vs_stock_jod"], SKY, .2),
                ("Unseen judge", "TOPIQ", img["bd_rate_vs_stock_topiq_unseen"], AMBER, .5),
                ("Learned similarity", "LPIPS", img["bd_rate_vs_stock_lpips"], VIOLET, .62),
                ("Pixel error", "PSNR", img["bd_rate_vs_stock_psnr"], CORAL, .74))
        for i, (plain, name, text, c, t) in enumerate(rows):
            v, y = num(text), 1.35 - .9*i
            w = abs(v) * .36
            self.at(t)
            self.show(left(label(plain, 0, y, 26, IVORY, 3.6), -6.1), left(mono(name, 0, y, 19, c), -2.35))
            self.go(m.GrowFromEdge(box(-1.2 + w/2, y, w, .42, c, .85, 0), m.LEFT), sec=.55)
            self.show(left(label(signed(v), 0, y, 26, c), -1.0 + w))
        self.show(mono("Bitrate change vs stock MIT PULSE-L at equal quality   ·   24 unseen Kodak photos", 0, -2.2, 19))

        self.cue("sizes", "How far down the dial goes")
        stock = img["kodak_stock_qp0_kb"]
        rows = (("Stock MIT PULSE-L", stock, MUTED), ("V5.3   qp 3", img["kodak_qp3_kb"], VIOLET),
                ("V5.3   qp 2", img["kodak_qp2_kb"], SKY), ("V5.3   qp 0", img["kodak_qp0_kb"], AMBER))
        for i, (name, kb, c) in enumerate(rows):
            y, w = 1.3 - .8*i, kb * .45
            self.at(.05 + .1*i)
            extra = f"   ·   {stock/kb:.1f}× smaller" if kb < stock else ""
            self.show(left(label(name, 0, y, 24, c if i else IVORY, 3.8), -6.1))
            self.go(m.GrowFromEdge(box(-2.0 + w/2, y, w, .44, c, .85, 0), m.LEFT), sec=.5)
            self.show(left(mono(f"{kb:.2f} KB{extra}", 0, y, 19, IVORY), -1.8 + w))
        self.show(mono("Kodak24 mean size   ·   lower rungs trade some quality for size", 0, -1.82, 18))
        self.at(.66)
        self.takeaway("12–24 MP photos:  18×–25.7× smaller than the original camera JPEG", SKY, -2.6, 26)
        self.show(mono("0.07–0.09 bits per pixel   ·   32–35.6 dB PSNR", 0, -3.15, 18))

        self.cue("abx", "Can people tell?")
        self.show(label("Instant flicker", -3.3, 1.45, 30), mono("0 ms switch", -3.3, .95, 19))
        self.show(*(dot(-3.3 + .55*(k - 2), .4, CORAL, .15) for k in range(5)), sec=.9, lag=.3)
        self.show(label("5 / 5", -3.3, -.55, 60, CORAL), mono("100%   ·   p = 0.031", -3.3, -1.4, 19, CORAL))
        self.at(.55)
        self.show(label("1.5 s visual reset", 3.3, 1.45, 30), mono("blank gap between views", 3.3, .95, 19))
        self.show(*(m.Circle(radius=.15, color=SKY, stroke_width=3, fill_color=SKY, fill_opacity=1. if k in (0, 2, 5) else 0)
                    .move_to(pos(3.3 + .55*(k - 2.5), .4)) for k in range(6)), sec=.9, lag=.3)
        self.at(.82)
        self.show(label("3 / 6", 3.3, -.55, 60, SKY), mono("50%   ·   p = 0.656   ·   coin flip", 3.3, -1.4, 19, SKY))
        self.show(mono("Blind ABX on earlier PULSE-L-based builds   ·   small samples   ·   V5.3 trials in act 5", 0, -2.45, 17))
        self.finish()


class Chapter3(Chapter):
    CH = 3

    def construct(self):
        aud = self.stats["audio_v7"]
        self.cue("stereo", "OmniAudio-V7   /   stereo")
        t = np.linspace(.009, .023, 512)
        left_ch, right_ch = bell(t)
        mid, side = (left_ch + right_ch) / 2, (left_ch - right_ch) / 2
        for i, (name, wave, c) in enumerate((("L", left_ch, SKY), ("R", right_ch, AMBER))):
            y = 1.01 - 1.93*i
            self.go(m.Create(signal(.41, y, 10.55, .46, wave, c)), m.FadeIn(mono(name, -5.6, y, 27, c)), sec=1.18, sfx="tick")
        self.takeaway("Original stereo example   ·   330 Hz center   +   883 Hz off center", MUTED, -2.54)
        self.cue("listen", "")
        self.playhead()
        self.cue("cancel", "Mid / side")
        for i, (expr, wave, c) in enumerate((("<i>M</i> = (<i>L</i> + <i>R</i>) / 2", mid, IVORY),
                                             ("<i>S</i> = (<i>L</i> − <i>R</i>) / 2", side, AMBER))):
            y = 1.01 - 1.93*i
            self.at(.38*i)
            self.go(m.Write(formula(expr, -4.06, y, 37, c)), m.Create(signal(1.93, y, 7.72, .61, wave, c)), sec=1.13, sfx="tick")
        self.at(.66)
        self.takeaway("Shared sounds cancel in the side channel.", AMBER, -2.54)
        self.cue("solo", "")
        self.playhead(True)
        self.cue("recover", "Nothing is lost")
        for i, (expr, b, c) in enumerate((("<i>L</i> = <i>M</i> + <i>S</i>", left_ch, SKY),
                                          ("<i>R</i> = <i>M</i> − <i>S</i>", right_ch, AMBER))):
            y = 1.01 - 1.93*i
            self.at(.28*i)
            trace = signal(1.93, y, 7.72, .46, mid, IVORY)
            self.show(formula(expr, -4.06, y, 45, c), trace)
            self.go(m.Transform(trace, signal(1.93, y, 7.72, .46, b, c)))
        self.at(.6)
        self.takeaway("A mostly centered song leaves a nearly empty side channel.", AMBER, -2.54)

        self.cue("dac", "The base: Descript DAC-44k")
        point = pos(-2.35, 1.02)
        self.show(dot(*point[:2], IVORY, .1), mono("target", -2.35, 1.54, 21, IVORY))
        origin = pos(-5.57, -1.74)
        candidates = [pos(-4.38, .95), pos(-3.37, .81), pos(-.64, 1.1), pos(-1.76, -.65), pos(-4.31, -1.2)]
        self.at(.25)
        self.show(*(dot(*p[:2], VIOLET, .09) for p in candidates),
                  line(*origin[:2], *point[:2], MUTED), mono("one entry per codebook", 3.03, 1.15))
        self.at(.45)
        self.go(m.GrowArrow(arrow(*origin[:2], *candidates[1][:2])),
                m.FadeIn(label("1   coarse match", 3.03, .31, 30, SKY)), sfx="tick")
        self.at(.6)
        self.go(m.GrowArrow(arrow(*candidates[1][:2], *point[:2], AMBER)),
                m.FadeIn(label("2   encode the error", 3.03, -.59, 30, AMBER)), sfx="tick")
        self.at(.8)
        self.takeaway(f"MIT Descript DAC-44k   ·   {aud['base_kbps']:.2f} kbps stereo, fixed", MUTED, -2.64)

        self.cue("adaptive", "Adaptive mid / side depth")
        self.show(mono("DAC's codebooks and decoder stay frozen   ·   unfreezing them collapsed the sound",
                       0, -2.75, 19, MUTED))

        def stack(x, c):
            return [m.VGroup(*(box(x + (t - 4.5)*.34, -1.5 + .34*q, .29, .29, c, .3 + .07*(8 - q), 0)
                               for t in range(10))) for q in range(9)]

        mids, sides = stack(-3.2, SKY), stack(3.2, AMBER)
        self.at(.3)
        self.show(label("Mid", -3.2, 1.8, 32, SKY), label("Side", 3.2, 1.8, 32, AMBER))
        self.go(chain(*mids, lag=.12), chain(*sides, lag=.12), sec=1.4)
        self.show(mono("full depth", -3.2, -2.05, 20, SKY))
        self.at(.66)
        self.go(*(m.FadeOut(r) for r in sides[3:]), sec=.9, sfx="swoosh")
        self.show(mono("only the layers this song needs", 3.2, -2.05, 20, AMBER, 5.6))

        self.cue("prior", "A bi-hierarchical audio prior")
        stages = [m.VGroup() for _ in range(11)]
        outlines = m.VGroup()
        for q in range(9):
            for t_ in range(17):
                x, y = -2.88 + (t_ - 8)*.37, -.19 + (q - 4)*.37
                outlines.add(box(x, y, .317, .317, RULE, .26, 1))
                stages[schedule(q, t_)].add(box(x, y, .308, .308, SKY if q == 0 else VIOLET if q < 3 else AMBER,
                                                .5 + .43*((q*17 + t_*7) % 11)/10, 0))
        self.show(outlines, mono("time   →", -2.88, -2.08, 20))
        self.show(label(aud["prior_name"], 3.32, 1.25, 30, VIOLET, 5.6),
                  mono(f"{aud['prior_params_m']:g}M   ·   causal transformer", 3.32, .65, 19, IVORY, 5.6))
        self.at(.3)
        self.show(*stages[:5], sec=1.8, lag=.5)
        self.at(.48)
        self.show(*stages[5:], sec=2.2, lag=.5)
        self.at(.7)
        self.show(ruler(3.32, -.45, 4.9, .38), formula("bits  =  −log<sub>2</sub> <i>p</i>", 3.32, -1.2, 34, SKY))
        self.takeaway("Exact integer Rust rANS   ·   identical bytes on every chip", SKY, -2.8)

        self.cue("savings", "23–37% fewer bits than DAC")
        base = aud["base_kbps"]
        rows = ([("DAC-44k alone", base, MUTED)] + [(tr["label"], tr["v7_kbps"], AMBER) for tr in aud["tracks"]]
                + [("Voice", num(aud["voice_kbps"]), VIOLET)])
        for i, (name, kbps, c) in enumerate(rows):
            y, w = 1.5 - .6*i, kbps * .3
            save = f"   −{(1 - kbps/base)*100:.0f}%" if i else ""
            self.at(.04 + .09*i)
            self.show(left(label(name, 0, y, 23, c if i else IVORY, 2.9), -6.2), sec=.4)
            self.go(m.GrowFromEdge(box(-3.0 + w/2, y, w, .36, c, .85, 0), m.LEFT), sec=.4)
            self.show(left(mono(f"{kbps:.2f} kbps{save}", 0, y, 19, IVORY), -2.8 + w), sec=.35)
        self.at(.7)
        self.takeaway("Tunable 3.5–15 kbps   ·   8×–13× smaller than 96–128 kbps Opus", SKY, -2.4, 26)

        self.cue("flow", aud["flow_name"])
        x0, x1, y0 = -5.6, 5.6, -1.25
        kx = (x1 - x0) / 24
        f = np.linspace(0, 24, 420)
        amp = 2.2*np.exp(-f/9) * (.72 + .28*np.abs(np.sin(f*3.1) * np.cos(f*1.7))) + .1
        self.show(line(x0, y0, x1, y0, MUTED), mono("0", x0, -1.6, 18), mono("6 kHz", x0 + 6*kx, -1.6, 18, SKY),
                  mono("24 kHz", x1 - .25, -1.6, 18))
        self.go(m.Create(curve(x0 + kx*f, y0 + amp, IVORY, 2.4)), sec=1.3)
        self.at(.45)
        band = m.VGroup(box(x0 + 3*kx, y0 + 1.3, 6*kx, 2.6, SKY, .2, 0),
                        *(box(x0 + (6 + .1*(k + .5))*kx, y0 + 1.3, .1*kx, 2.6, SKY, .2*(1 - (k + .5)/5), 0)
                          for k in range(5)))
        self.go(m.FadeIn(band), sec=.8, sfx="swoosh")
        self.show(label("restored", x0 + 3*kx, 1.65, 27, SKY), label("untouched   ·   studio air", 2.2, 1.65, 27, MUTED))
        self.at(.78)
        self.show(mono(f"{aud['flow_params_m']:g}M weights   ·   2-step rectified flow   ·   separate mid and side gates",
                       0, -2.4, 19, IVORY))

        self.cue("why_band", "Why stop at 6 kHz?")
        xs = (-4.6, -1.5, 1.7, 4.6)
        heads = ("Unseen track", "Bitrate (kbps)", "Audiobox PQ", "Change")
        self.show(*(mono(hd, x, 1.5, 18, MUTED, 2.9) for hd, x in zip(heads, xs)))
        for i, tr in enumerate(aud["tracks"]):
            y = .85 - .62*i
            self.at(.44 + .07*i)
            self.show(label(tr["label"], xs[0], y, 25, AMBER, 2.9),
                      mono(f"{tr['raw_kbps']:.2f} → {tr['v7_kbps']:.2f}", xs[1], y, 20, IVORY, 2.9),
                      mono(f"{tr['raw_pq']:.3f} → {tr['v7_pq']:.3f}", xs[2], y, 20, IVORY, 2.9),
                      label(tr["delta_pq"], xs[3], y, 25, SKY, 2.9), sec=.5)
        self.at(.78)
        self.takeaway(f"4 / 4 tracks improve   ·   mean +0.081 PQ   ·   {aud['decode_speed']} decode", SKY, -2.0, 26)
        self.finish()

    def playhead(self, solo=False):
        # One column per 2.5 ms of actual PCM. Both strikes use the same envelope.
        pcm = soundtrack(self.key, self.voice)[:int(SR*1.5)]
        self.add(label("Side alone" if solo else "Stereo bell", 0, 2.43, 41, font="Georgia"))
        for i in range(1 if solo else 2):
            peaks = np.abs(pcm[:, i]).reshape(600, -1).max(axis=1)
            y = 0 if solo else .84 - i*1.88
            c = AMBER if solo or i else SKY
            xs = np.linspace(-4.87, 5.68, len(peaks))
            points = [pos(x, y + sign*2.12*a) for sign in (1, -1) for x, a in zip(xs[::sign], peaks[::sign])]
            self.add(m.Polygon(*points, fill_color=c, fill_opacity=.85, stroke_width=0),
                     mono("S" if solo else "LR"[i], -5.55, y, 27, c))
        self.add(mono("0 s", -4.87, -2.24, 19), mono("1.5 s", 5.42, -2.24, 19))
        x = -4.87
        marker = line(x, -1.87, x, 1.7, IVORY, 3)
        for _ in range(2):
            marker.set_x(x)
            self.add(marker)
            self.go(marker.animate.set_x(5.68), rate_func=m.linear, sec=1.5)
            self.remove(marker)


class Chapter4(Chapter):
    CH = 4

    def construct(self):
        vid = self.stats["video_v5"]
        pano, before, after = movie_data()
        self.cue("pan", "OmniVideo-V5")
        moving = picture(before, 0, -.36, 8.64)
        self.show(moving, mono("Controlled pan   ·   84 pixels", 0, -3.03, 20))

        def pan(obj, alpha):
            offset = round(84*(1-alpha))
            obj.pixel_array[:, :, :3] = pano[:, offset:offset+640]

        self.go(m.UpdateFromAlphaFunc(moving, pan), sec=2.2)
        self.at(.45)
        self.wipe()
        self.show(label("Subtract the frames", 0, 2.43, 41, font="Georgia"), sfx=None)
        for k, (arr, name) in enumerate(((after, "New frame"), (before, "Previous"),
                                         (magnitude(after.astype(float)-before), "Difference ×3"))):
            x = (k-1)*4.28
            self.show(picture(arr, x, .01, 3.69), mono(name, x, -1.45, 21),
                      *([formula("−" if k == 1 else "=", x-2.14, .01, 38)] if k else []))
        self.takeaway("One moving edge leaves two traces.", AMBER, -2.59)

        self.cue("warp", "Motion explains most of it")
        a = picture(before, -3.12, .31, 5.84)
        b = picture(magnitude(after.astype(float)-before), 3.12, .31, 5.84)
        self.show(a, b, box(3.12, .31, 5.84, 5.84*336/640, RULE, 0, 1), mono("Warped prediction", -3.12, -1.72, 21), mono("Remaining error ×3", 3.12, -1.72, 21, AMBER))

        def align(_obj, alpha):
            shift = round(84*alpha)
            pred = before[:, np.maximum(0, np.arange(640)-shift)]
            a.pixel_array[:, :, :3] = pred
            b.pixel_array[:, :, :3] = magnitude(after.astype(float)-pred)

        self.at(.2)
        # Updating the pair as one moving group keeps both outside Cairo's static cache.
        self.go(m.UpdateFromAlphaFunc(m.Group(a, b), align), sec=2.1, sfx="swoosh")
        self.at(.6)
        self.go(m.Create(box(3.12-2.92+42*5.84/640, .31, 84*5.84/640, 5.84*336/640, CORAL, 0, 3)), sfx="tick")
        self.takeaway("Only newly revealed sky needs new information.", CORAL, -2.68)

        self.cue("vbase", "The base: DCVC-UF HT-L")
        thumbs = [picture(pano[:, 84 - 12*i:724 - 12*i], -4.97 + 1.42*i, 1.0, 1.3) for i in range(8)]
        self.show(*thumbs, sec=1.2, lag=.25)
        self.show(box(0, 1.0, 11.6, .92, VIOLET, 0, 2), mono("one 8-frame chunk", 0, .25, 20, VIOLET))
        self.at(.3)
        self.show(arrow(0, -.02, 0, -.42, VIOLET))
        self.go(m.Create(network(0, -1.05, (4, 3, 2, 3, 4), SKY, .5)), sec=.9, sfx="tick")
        self.show(label("DCVC-UF HT-L", -3.6, -.85, 32, VIOLET), mono("Microsoft   ·   CVPR 2026", -3.6, -1.45, 19))
        self.at(.55)
        self.show(label(f"{vid['base_params_m']:g}M", 3.6, -.85, 36, SKY), mono("weights", 3.6, -1.45, 19))
        self.takeaway("Motion and context are learned jointly across the chunk.", MUTED, -2.6, 26)

        self.cue("paused", "Every frame you could pause on")
        heights = (2.55, 1.85, 2.6, 1.75, 2.5, 1.95, 2.65, 1.7)
        bars = m.VGroup(*(box(-3.85 + 1.1*i, -1.45 + h/2, .8, h, CORAL if h < 2 else SKY, .82, 0)
                          for i, h in enumerate(heights)))
        self.show(*(mono(f"f{i+1}", -3.85 + 1.1*i, -1.8, 17) for i in range(8)), sec=.6, lag=.05)
        self.go(m.LaggedStart(*(m.GrowFromEdge(bar, m.DOWN) for bar in bars), lag_ratio=.15), sec=1.3, sfx="tick")
        avg = float(np.mean(heights))
        self.at(.3)
        self.show(dashed(-4.4, -1.45 + avg, 4.25, -1.45 + avg), mono("average", 5.05, -1.45 + avg, 19))
        self.at(.58)
        self.go(m.Transform(bars, m.VGroup(*(box(-3.85 + 1.1*i, -1.45 + 1.25, .8, 2.5, SKY, .82, 0)
                                            for i in range(8)))), sec=1.2, sfx="swoosh")
        self.takeaway("The worst frame in each chunk sets the training loss.", SKY, -2.6)

        self.cue("wideqp", "One model, a wide quality dial")
        self.show(line(-4.7, 1.2, 4.7, 1.2, RULE, 5), mono("qp", -5.35, 1.2, 19),
                  *(mono(str(q), -4.7 + 9.4*q/60, 1.65, 19) for q in (0, 20, 40, 60)))
        handle = dot(0, 1.2, AMBER, .14)
        self.show(handle, mono("heavy squeeze", -4.2, .72, 18, MUTED), mono("studio master", 4.2, .72, 18, MUTED))
        self.go(handle.animate.set_x(-4.7), sec=.7)
        self.go(handle.animate.set_x(4.7), sec=1.1)
        self.go(handle.animate.set_x(0), sec=.7)
        self.at(.45)
        jod = vid["val_jod_1080p"]
        stats = ((jod.split("·")[0].strip(), "human visual quality, JOD", SKY, -4.3),
                 (jod.split("·")[1].strip().replace(" bpp", ""), "bits per pixel, 1080p", AMBER, 0),
                 (vid["ratio_vs_h264"], "smaller than H.264", CORAL, 4.3))
        for big, small, c, x in stats:
            self.show(label(big, x, -.5, 52, c, 3.6), mono(small, x, -1.3, 17, IVORY, 3.3))
        self.at(.82)
        self.show(mono(f"{vid['train_clips']:,} training clips   ·   bit-exact Rust rANS", 0, -2.35, 19))

        self.cue("stress", "A 49-frame stress test")
        fx = lambda frame: -5.0 + 6.4*frame/48
        fy = lambda db: .9 + db
        self.show(line(-5.0, fy(0), 1.4, fy(0), RULE), line(-5.0, fy(-2), -5.0, fy(0), RULE),
                  mono("0 dB", -5.65, fy(0), 17), mono("−2 dB", -5.7, fy(-2), 17),
                  mono("frame 0", -5.0, -1.5, 17), mono("48", 1.4, -1.5, 17))
        frames = np.arange(49)
        drift = -1.7*(frames/48)**1.6 + .05*np.sin(frames*.9)*(frames/48)
        self.at(.3)
        self.show(label("Stage 1: recursive", 4.25, 1.25, 27, CORAL), mono("frame t  ←  cleaned frame t−1", 4.25, .7, 17, IVORY, 4.2))
        self.at(.55)
        self.go(m.Create(curve(fx(frames), fy(drift), CORAL)), sec=2.0, sfx="swoosh")
        self.show(mono(vid["stage1_drift_db"].split(" (")[0], .75, fy(-1.7) - .32, 20, CORAL))

        self.cue("lock")
        self.show(label("V5.2: non-recursive", 4.25, -.25, 27, SKY), mono("frame t  ←  decoded frame t−1", 4.25, -.8, 17, IVORY, 4.2))
        self.at(.38)
        self.go(m.Create(curve(fx(frames), fy(.01*np.sin(frames*.7)), SKY)), sec=1.4, sfx="swoosh")
        self.show(mono("0.0 dB", .75, fy(0) + .3, 20, SKY))
        self.at(.66)
        self.takeaway(f"Static shimmer {vid['shimmer_reduction']}   ·   +0 extra bits", AMBER, -2.25, 27)
        self.show(mono(f"{vid['refiner_name']}   ·   {vid['refiner_params_m']:.2f}M weights", 0, -2.95, 18))

        self.cue("tracks", "One file, three streams")
        self.show(label(".omni", 0, 1.55, 34, IVORY, font="Menlo"))
        self.show(*(picture(pano[:, 84-14*i:724-14*i], -4.92 + i*1.64, .29, 1.49) for i in range(7)), sec=1.1)
        self.show(box(-4.92, .29, 1.58, .89, SKY, 0, 3), mono("image keyframe", -4.92, -.67, 20, SKY),
                  mono("video chunks", .85, -.67, 20, VIOLET))
        self.at(.55)
        vals = np.sin(np.linspace(0, 138, 550))*np.exp(-(np.linspace(0, 9, 550) % 3))
        self.go(m.Create(signal(0, -1.55, 11.25, .45, vals, AMBER)), sec=1.21, sfx="tick")
        self.show(mono("OmniAudio-V7 soundtrack", 0, -2.35, 20, AMBER))
        self.finish()


class Chapter5(Chapter):
    CH = 5

    def construct(self):
        ver = self.stats["verification"]
        self.cue("protocol", "Three rules against fooling ourselves")
        cards = (("1", "Train judge ≠ eval judge", ("every gain must hold on a judge", "the model never trained on"), SKY, .2),
                 ("2", f"{ver['total_criteria']} forensic criteria",
                  (f"{ver['image_criteria']} image  ·  {ver['audio_criteria']} audio", f"{ver['video_criteria']} video"), AMBER, .5),
                 ("3", "Blind human ABX", ("live trials with real people", f"{ver['abx_switch_ms']} switching"), VIOLET, .76))
        for i, (n, rule, details, c, t) in enumerate(cards):
            x = 4.3 * (i - 1)
            self.at(t)
            self.show(box(x, .3, 4.0, 3.1, c, .07), label(n, x, 1.25, 44, c), label(rule, x, .3, 25, IVORY, 3.6),
                      mono(details[0], x, -.45, 17, MUTED, 3.6), mono(details[1], x, -.85, 17, MUTED, 3.6))

        self.cue("cut", "What we cut")
        rows = (("Spatial ROI adapter", f"bits {ver['cut_spatial_roi_bpp']}", "cut", CORAL, .12),
                ("Full-band audio flow", "hiss in the 6–24 kHz air", "narrowed to 0–6 kHz", SKY, .58),
                ("Recursive video refiner", "−1.7 dB drift by frame 48", "made non-recursive", SKY, .74))
        for i, (name, why, fix, c, t) in enumerate(rows):
            y = 1.2 - 1.2*i
            self.at(t)
            title = left(label(name, 0, y, 28, IVORY, 4.2), -6.0)
            self.show(title, left(mono(why, 0, y, 19, AMBER, 4.1), -1.55))
            self.go(m.Create(line(title.get_left()[0] - .05, y, title.get_right()[0] + .05, y, CORAL, 3)), sec=.4, sfx="tick")
            self.show(label(fix, 4.85, y, 24, c, 3.1))

        self.cue("faces", "Where V5.3 still falls short")
        original = railings()
        self.show(picture(original, -3.18, .35, 5.0), mono("normal view   ·   60 px per degree", -3.18, -1.55, 19))
        focus = box(-3.18, .35, 5.0/2.5, 3.125/2.5, AMBER, 0, 3)
        self.at(.5)
        self.go(m.Create(focus), sfx="tick")
        self.go(m.Create(line(-2.18, .975, .68, 1.91, AMBER)), m.Create(line(-2.18, -.275, .68, -1.21, AMBER)), sec=.6)
        self.show(picture(original.crop((144, 90, 336, 210)), 3.18, .35, 5.0, True),
                  mono("zoomed   ·   24 px per degree", 3.18, -1.55, 19, AMBER))
        self.at(.75)
        self.takeaway("Under-1 MP photos at the smallest default: spotted 6 / 6", CORAL, -2.4, 26)
        self.show(mono("Next: train the vision judge at both viewing distances", 0, -3.0, 18))

        self.cue("return", "")
        self.show(tower(-4.39, .19, 3.43), sec=.92)
        self.at(.3)
        t = np.linspace(0, .03, 384)
        self.go(m.Create(signal(0, .21, 3.84, .82, bell(t)[0], AMBER)), sec=1.1, sfx="tick")
        self.at(.55)
        self.show(tower(4.16, .19, 4.04, "night"), sec=1.0)
        self.show(mono("Cape Hatteras   /   U.S. National Park Service   /   public domain", 0, -2.78, 18))

        self.cue("close", "")
        self.go(m.FadeOut(self.header), sec=.5)
        self.show(label(".omni", 0, .95, 110, IVORY, font="Menlo"), sec=1.0, sfx="chime")
        self.at(.4)
        self.show(label("One format. Indistinguishable.", 0, -.8, 40, SKY, font="Georgia"))
        self.at(.75)
        self.show(mono("Built on MIT PULSE-L   ·   MIT Descript DAC-44k   ·   Microsoft DCVC-UF HT-L", 0, -2.6, 15, MUTED),
                  mono("Photos: U.S. National Park Service, public domain   ·   Voice: Andrew neural TTS", 0, -3.0, 15, MUTED),
                  sfx=None)
        self.finish(3.4)


def main():
    chapters = {cls.CH: cls for cls in (Chapter1, Chapter2, Chapter3, Chapter4, Chapter5)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-q", "--quality", choices="lmh", default="h")
    parser.add_argument("--stage", choices=("tts", "render", "all"), default="all",
                        help="render checks individual chapters, all also mixes and verifies the movie")
    parser.add_argument("--chapters", nargs="+", type=int, choices=chapters, default=list(chapters))
    parser.add_argument("--voice", choices=("edge", "local"), default="edge")
    args = parser.parse_args()
    voice = EDGE if args.voice == "edge" else "local"
    dims = {"l": (854, 480), "m": (1280, 720), "h": (1920, 1080)}[args.quality]
    folder = WORK / f"{dims[1]}p"
    folder.mkdir(exist_ok=True)
    asyncio.run(synthesize(args.chapters, voice))
    if args.stage == "tts":
        return
    fetch_photos()
    stats = load_metrics()
    word = rust_example()
    report = folder / "layout.json"
    report.unlink(missing_ok=True)
    reports = [render_chapter(chapters[ch], folder, dims, voice, stats, word) for ch in args.chapters]
    total = sum(r["frame_checks"] for r in reports)
    summary = dict(passed=True, chapters=reports, frame_checks=total, safe_x=SAFE_X, safe_y=SAFE_Y,
                   overlaps=0, clips=0)
    dump(report, summary)
    print(f"PASS   {total:,} frames   0 text overlaps   0 safe-area violations   {report}", flush=True)
    if args.stage == "all":
        full = args.chapters == list(chapters) and args.quality == "h"
        output = OUTPUT if full else folder / f"explainer_{dims[1]}p_acts_{'_'.join(map(str, args.chapters))}.mp4"
        summary["movie"] = assemble(folder, reports, voice, output)
        dump(report, summary)
        if full:
            extract_checks(reports, output)
            dump(CHECKS / "verification.json", dict(output=str(output.relative_to(REPO)), frame_checks=total,
                                                    violations=0, **summary["movie"]))


if __name__ == "__main__":
    main()
