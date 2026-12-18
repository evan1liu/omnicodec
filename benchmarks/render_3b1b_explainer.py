#!/usr/bin/env python3
"""OmniCodec · How small can a file get?  (Video 2, educational explainer)

    /tmp/explainer_venv/bin/python benchmarks/render_3b1b_explainer.py --stage tts
    /tmp/explainer_venv/bin/python benchmarks/render_3b1b_explainer.py --stage all -q h

Manim CE (Cairo) draws, PIL/NumPy build every image, FFmpeg mixes, edge-tts speaks.
Six acts on one 30 fps timeline:
  1 the question  2 two walls  3 Shannon  4 inside .omni
  5 pretrained model -> its flaws -> our fix (images, audio, video)  6 do the math
Every emitted frame is geometry-checked (safe area, zero text overlap).
Real assets only: two hash-pinned public-domain NPS photographs, the CC0 portrait
with its real .omni file and decode (x_demo_videos/_cache), a CC BY 3.0 song for
the FLAC measurement. PNG, FLAC and JPEG numbers are measured at render time;
benchmark headlines live in FACTS. No codec model is imported.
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
WORK = Path("/tmp/omnicodec_3b1b_v5")
OUTPUT = REPO / "x_demo_videos/02_how_omnicodec_works_explainer.mp4"
FPS, SR = 30, 48_000
SAFE_X, SAFE_Y = 6.55, 3.55
BG, IVORY, SKY = "#0A0D14", "#F4F1EA", "#4CC9F0"
AMBER, VIOLET, CORAL = "#F5B74F", "#A78BFA", "#F27A7A"
MUTED, RULE, PANEL = "#AFB9CD", "#384257", "#192234"
EDGE = "en-US-AndrewMultilingualNeural"
RATE = "+4%"
LUFS, PEAK = -16.0, -1.0
NUM = "Avenir Next"   # lining figures for every number on screen
TITLES = {
    1: ("The question", SKY),
    2: ("Two walls", VIOLET),
    3: ("Shannon", AMBER),
    4: ("Inside .omni", CORAL),
    5: ("Giants, flaws, fixes", SKY),
    6: ("Do the math", AMBER),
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
STOCK = REPO / "demo_stocks/viral_media"
PORTRAIT = STOCK / "images/01_portrait_neon_boston.jpg"   # Alex Iby, CC0
SONG = STOCK / "audio/paint_the_sky.wav"                   # hansatom, CC BY 3.0
CACHE = REPO / "x_demo_videos/_cache"                      # real .omni + decode
# Held-out, non-circular benchmark headlines and model facts shown on screen.
FACTS = dict(
    img="OmniImage-V5.4", pulse_m="17.7M", img_ms="15–25 ms", topiq="−5.14%", jpeg="15×–25×",
    aud="OmniAudio-V7", dac_mono="15.7 kbps", dac_stereo="31.4 kbps", aud_kbps="6–11 kbps",
    opus="8×–13×", pq="+0.081", pq_wins="4 / 4", aud_speed="36×",
    vid="OmniVideo-V5.2", dcvc_m="120.5M", chunk=8, h264="4×–13×", lock_m="2.8M",
    shimmer="−35% to −86%", drift="0.0 dB",
)


def run(*args, **kw):
    return subprocess.run([str(v) for v in args], check=True, **kw)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(WORK), PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(WORK / "mpl"),
                      PATH="/opt/homebrew/bin:" + os.environ.get("PATH", ""))
    os.chdir(WORK)
    # Allow the system python entry point without pip, uv or a network install.
    venv = Path("/tmp/explainer_venv")
    if (venv / "bin/manim").is_file() and Path(sys.prefix).resolve() != venv.resolve():
        os.execv(venv / "bin/python", [str(venv / "bin/python"), "-B", str(Path(__file__).resolve()), *sys.argv[1:]])

import manim as m
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

LANCZOS, BOX_RS, BICUBIC = Image.Resampling.LANCZOS, Image.Resampling.BOX, Image.Resampling.BICUBIC


# ---------------------------------------------------------------- real assets
def fetch_photos():
    for key, (path, expected) in SOURCES.items():
        pic = WORK / f"{key}.jpg"
        if not pic.exists() or hashlib.sha256(pic.read_bytes()).hexdigest() != expected:
            tmp = pic.with_suffix(".part")
            run("curl", "-fsSL", "--retry", "3", "--max-filesize", "5000000",
                "-A", "OmniCodecExplainer/5.0 (github.com/evan1liu/omnicodec)",
                "https://upload.wikimedia.org/wikipedia/commons/" + path, "-o", tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected NPS source for {key}")
            tmp.replace(pic)


@lru_cache(maxsize=2)
def photo(key="day"):
    with Image.open(WORK / f"{key}.jpg") as src:
        return src.convert("RGB")


@lru_cache(maxsize=1)
def portrait():
    with Image.open(PORTRAIT) as src:
        return src.convert("RGB")


@lru_cache(maxsize=1)
def decoded():
    """The real decoder output for PORTRAIT, never a simulation."""
    with Image.open(CACHE / "portrait_omni.png") as src:
        return src.convert("RGB")


def measure():
    """Measured once per WORK dir: PNG and FLAC on real files, the real .omni size."""
    path = WORK / "measure.json"
    if path.exists():
        return json.loads(path.read_text())
    WORK.mkdir(parents=True, exist_ok=True)
    meta = json.loads((CACHE / "results.json").read_text())["portrait"]
    if Path(meta["orig"]).resolve() != PORTRAIT.resolve():
        raise ValueError("results.json portrait entry does not match PORTRAIT")
    im = portrait()
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    flac = WORK / "song.flac"
    run("ffmpeg", "-nostdin", "-v", "error", "-y", "-i", SONG, "-c:a", "flac", "-compression_level", "8", flac)
    data = dict(raw=im.width * im.height * 3, png=len(buf.getvalue()), wav=SONG.stat().st_size,
                flac=flac.stat().st_size, jpeg=PORTRAIT.stat().st_size,
                omni=(CACHE / "portrait.omni").stat().st_size)
    if data["omni"] != meta["omni_bytes"]:
        raise ValueError("portrait.omni size differs from results.json")
    dump(path, data)
    return data


M = measure()
PNG_X, FLAC_X, OMNI_X = M["raw"] / M["png"], M["wav"] / M["flac"], M["jpeg"] / M["omni"]


def mb(n):
    return f"{n / 1e6:.1f} MB"


# ---------------------------------------------------------------- narration
# A cue starts only when the preceding animation AND spoken phrase have finished.
# Technical names are spelled for the voice; the screen uses exact identifiers.
NARRATION = {
    1: {
        "cost": ("Storage is getting expensive. S S D prices and cloud bills keep climbing, while our phones shoot forty eight megapixel photos and 4K video."),
        "question": ("So here's the one question this video is about. How small can we shrink a photo, a song, "
                     "or a video, without a human being able to tell the difference?"),
        "halves": ("Two halves. Small means fewer bits. And no one can tell means we may change the file, as long "
                   "as no eye or ear notices."),
        "ladder": ("We'll climb a ladder to answer it, one rung at a time. And at the top, you'll do the math yourself."),
    },
    2: {
        "pixels": ("Zoom into a photo, and it's just a grid of pixels. Each stores three numbers, red, green and "
                   "blue, from zero to two fifty five. A twelve megapixel photo holds thirty six million of them."),
        "lossless": ("Lossless formats like PNG and FLAC keep every number exactly, writing repeated patterns down "
                     f"once. On this real photo, PNG gets just {PNG_X:.1f} times smaller. On this real song, FLAC "
                     f"gets {FLAC_X:.1f}. Exact copies hit a wall around two times."),
        "noise": ("Why? Even the flattest patch of the photo jitters at random. That's camera sensor noise. "
                  "Nothing can predict it, so a lossless format must store every jitter, exactly."),
        "invisible": ("But you can't see that jitter. Change a blue value from two oh one to two oh two, and no "
                      "eye can tell. So stop storing what nobody sees. That's lossy compression."),
        "jpeg": ("JPEG, WebP, MP3 and H two sixty four share one family of tricks. Chop the signal into small "
                 "blocks, describe each as a mix of fixed cosine patterns, and round away the faint ones."),
        "ceiling": ("It works, at first. But fixed math doesn't know what a face is, or text, or music. Squeeze "
                    "harder, and every block is rounded the same way, until it all turns to blocky mush. That's "
                    "the ceiling."),
        "neural": ("Neural compression breaks through by replacing fixed math with learned understanding. A network trained on real photos, music and video learns what faces, voices and motion look like. It knows what to expect, and what you can expect is cheap to store."),
    },
    3: {
        "shannon": ("In 1948, Claude Shannon founded information theory on one idea: the cost of a message depends "
                    "on how surprising it is. Something that happens half the time costs one bit. A quarter of "
                    "the time, two bits. An eighth, three bits. Twice as rare, one more bit."),
        "symbols": ("Let's check it with an example you can do in your head. Four symbols. A appears half the "
                    "time, B a quarter, C and D an eighth each."),
        "naive": "The naive code gives each symbol two bits: zero zero, zero one, one zero, one one. Two bits, always.",
        "matched": ("Shannon's way: short codes for common symbols, longer ones for rare symbols. A is zero. B is one zero. C is one one zero, D is one one one. No code starts another."),
        "average": ("Now average. Half the time, one bit: zero point five. A quarter of the time, two bits: zero "
                    "point five. Three bits, an eighth of the time, twice: zero point three seven five each. "
                    "Total: one point seven five bits."),
        "rule": ("Same message, twelve and a half percent smaller. The better you predict what comes next, the "
                 "fewer bits you pay. Compression is prediction."),
        "rans": ("Real probabilities aren't neat fractions. Modern range coders like R A N S pack fractional "
                 "probabilities tightly into binary bits with zero rounding waste. So the only question left is "
                 "how good your predictor is."),
    },
    4: {
        "input": "Here's a photo's whole journey through OmniCodec. On the left, the input: millions of pixel numbers.",
        "encoder": ("A neural encoder reads the photo and summarizes it, not as pixels, but in a learned "
                    "vocabulary of patterns: edges, textures, shapes."),
        "latent": ("The result is a compact latent grid, many times fewer numbers than pixels. Each cell says "
                   "something like: smooth sky here, sharp edge there."),
        "predictor": ("A learned probability predictor estimates how likely each value is. Expected values get "
                      "short codes, surprises get long ones, and a range coder packs them into bits."),
        "file": ("That's the dot omni file. Just two things inside: the compressed bits, and a tiny header with "
                 "container metadata, like H D R, EXIF orientation and Display P 3 color. No pixels. No network "
                 "weights."),
        "decoder": ("To decode, run the journey in reverse. The same predictor, installed once with the app, makes "
                    "identical predictions and unpacks the bits into the exact same latent grid."),
        "paint": "Then the neural decoder paints the full photo back from that grid.",
        "real": (f"A real example: an open stock portrait, a {M['jpeg'] / 1e6:.1f} megabyte JPEG. Its dot omni "
                 f"file is {M['omni'] / 1e3:.0f} kilobytes, about {OMNI_X:.0f} times smaller. On the right, what "
                 "the decoder paints back."),
        "same": ("Songs and videos take the same journey, into the same kind of file."),
    },
    5: {
        "template": ("OmniCodec doesn't start from scratch. Each medium gets three steps: start from the best open pretrained model, find where it breaks, fix it."),
        "pulse": ("For photos, we start from Pulse L, an M I T licensed neural image codec with seventeen point "
                  "seven million weights. It decodes a photo in fifteen to twenty five milliseconds."),
        "pulse_flaws": ("At maximum compression, four flaws appear. Small faces go soft. Fine text blurs. Colors "
                        "drift. And metadata like H D R, EXIF orientation and Display P 3 color is lost."),
        "pulse_fix": ("Omni Image version 5.4 unfreezes and retrains all seventeen point seven million weights, "
                      "graded by human perception teachers. One models how eyes see errors. One predicts where "
                      "people look. One checks that each patch keeps its meaning. And metadata rides in the header."),
        "pulse_delete": ("The teachers work only during training, then they're deleted. Your device runs the same fast codec, fifteen to twenty five milliseconds, with no vision language model."),
        "pulse_result": ("An independent judge, Top I Q, never used in training, scored held out photos: five point "
                         "one four percent fewer bits at equal quality. On twelve megapixel photos, files land "
                         "fifteen to twenty five times smaller than JPEG."),
        "to_audio": "A photo is one frozen moment. Sound is a stream. Same three steps.",
        "dac": ("For sound, we start from DAC, the M I T licensed Descript Audio Codec. Each slice of sound becomes "
                "a stack of nine codebook layers, coarse to fine: fifteen point seven kilobits per second per "
                "channel, thirty one point four for naive stereo."),
        "dac_flaws": ("Three flaws. Left and right are coded separately, though they're nearly identical. All nine "
                      "layers are spent, even on silence. And tokens are stored raw, paying two bits where one "
                      "point seven five would do."),
        "dac_fix": ("Omni Audio version 7 turns left and right into mid, what they share, and side, how they "
                    "differ. The quiet side gets few layers, silence almost none. Then a learned predictor guesses "
                    "each token, so the coder pays only for surprise."),
        "dac_flow": ("At playback, a small stereo flow refiner polishes the sound in two steps. Zero extra bits, "
                     "thirty six times faster than real time."),
        "dac_result": ("Result: stereo music at six to eleven kilobits per second, eight to thirteen times smaller "
                       "than Opus. Meta's Audiobox Aesthetics judge, never used in training, scored higher quality "
                       "on four of four unseen stereo songs."),
        "to_video": "Video is photos, plus motion, plus sound. It brings everything together.",
        "dcvc": ("For video, we start from Microsoft's D C V C U F H T L, from C V P R 2026: a hundred and twenty "
                 "point five million weights, coding eight frames at a time from their motion. Already four to "
                 "thirteen times smaller than H two sixty four."),
        "dcvc_flaws": ("Two real flaws. Backgrounds that should stand still shimmer and boil from frame to frame. "
                       "And at a hard scene cut, motion has nothing to predict from."),
        "dcvc_fix": ("Omni Video version 5.2 starts each new shot with a fresh Omni Image keyframe. And a tiny, two "
                     "point eight million weight static lock refiner holds still regions steady. It never reads its "
                     "own output, so errors can't pile up. Shimmer drops thirty five to eighty six percent, with "
                     "zero drift."),
        "dcvc_box": ("Keyframes, motion, and an Omni Audio version 7 stereo soundtrack travel together in one dot "
                     "omni file."),
    },
    6: {
        "four": ("Now, reason out the numbers. Every row starts from the lossy format you already use: JPEG "
                 "photos, Opus audio, H two sixty four video. Each column is something those classic codecs still "
                 "waste, and each step multiplies the last: invisible detail, fixed math instead of learned "
                 "patterns, bits spent where nobody looks, and weak prediction."),
        "photos_math": ("Photos, versus JPEG: each step roughly halves the file. Two times two times two times two "
                        "is sixteen. Big photos repeat even more, so: fifteen to twenty five times."),
        "audio_math": ("Music, versus Opus, which already drops most of what you can't hear: invisible detail, one "
                       "and a half. Learned sound patterns, two. Mid side and adaptive depth, two. Prediction, one "
                       "and a half. One and a half times two times two times one and a half is nine: eight to "
                       "thirteen times smaller than Opus."),
        "video_math": ("Video, versus H two sixty four, which already uses motion: each step is smaller, about one "
                       "and a half. Four of those make about five. Steady scenes give more, chaotic ones less: four "
                       "to thirteen times."),
        "honest": ("Those are rounded intuitions. The measurements are the held out judges and real files you saw. And the best judge is you: take the public blind test."),
        "close": "Compression is prediction. Keep what humans see and hear, and let everything else go.",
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
        dest = voice_file(key, voice)
        if dest.exists():
            return
        raw = dest.with_suffix(".aiff" if voice == "local" else ".mp3")
        async with gate:
            if voice == "local":
                run("say", "-v", "Samantha", "-r", "165", "-o", raw, line)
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


def soundtrack(key, voice):
    wave, sr = sf.read(voice_file(key, voice), dtype="float32")
    if sr != SR or wave.ndim != 1 or len(wave) < SR // 2:
        raise ValueError(f"Invalid audio for {key}")
    active = wave[np.abs(wave) > .008]
    if not len(active):
        raise ValueError(f"Silent narration for {key}")
    gain = min(.86 / np.abs(wave).max(), .135 / np.sqrt(np.mean(active ** 2)))
    return (wave * gain)[:, None]


# ---------------------------------------------------------------- drawing kit
def pos(x, y):
    return np.array([x, y, 0.])


def fit(obj, x, y, limit):
    if obj.width > limit:
        obj.scale_to_fit_width(limit)
    return obj.move_to(pos(x, y))


def label(s, x, y, size=28, color=IVORY, limit=12.4, font="Avenir Next"):
    return fit(m.Text(str(s), font=font, font_size=size, color=color, line_spacing=.8), x, y, limit)


def mono(s, x, y, size=22, color=MUTED, limit=12.4):
    return label(s, x, y, size, color, limit, "Menlo")


def left(obj, x):
    return obj.align_to(pos(x, 0), m.LEFT)


def box(x, y, w, h, color=RULE, fill=0, stroke=2):
    return m.Rectangle(width=w, height=h, color=color, stroke_width=stroke,
                       fill_color=color, fill_opacity=fill).move_to(pos(x, y))


def line(x, y, u, v, color=RULE, width=2):
    return m.Line(pos(x, y), pos(u, v), color=color, stroke_width=width)


def arrow(x, y, u, v, color=SKY, width=3):
    return m.Arrow(pos(x, y), pos(u, v), buff=0, color=color, stroke_width=width, tip_length=.14,
                   max_tip_length_to_length_ratio=.4)


def cross(x, y, r=.2, color=CORAL):
    return m.VGroup(line(x - r, y - r, x + r, y + r, color, 6), line(x - r, y + r, x + r, y - r, color, 6))


def node(x, y, title, color=SKY, w=2.2, h=1.15, size=21):
    return m.VGroup(box(x, y, w, h, color, .13, 2), label(title, x, y, size, IVORY, w - .3))


def ruler(x, y, width, h=.5, probs=(.5, .25, .125, .125)):
    colors = (SKY, VIOLET, AMBER, CORAL)
    g = m.VGroup()
    edge = x - width / 2
    for p, c in zip(probs, colors):
        w = width * p
        g.add(box(edge + w / 2, y, w, h, c, .88, 0).set_stroke(BG, width=1.8))
        edge += w
    return g


def chain(*items, lag=.18):
    return m.LaggedStart(*(m.FadeIn(obj, shift=.07 * m.UP) for obj in items), lag_ratio=lag)


def picture(data, x, y, w, nearest=False):
    im = m.ImageMobject(np.array(data, dtype=np.uint8)).scale_to_fit_width(w).move_to(pos(x, y))
    if nearest:
        im.set_resampling_algorithm(m.RESAMPLING_ALGORITHMS["nearest"])
    return im


def tower(x, y, w, key="day"):
    im = photo(key)
    return picture(im.resize((720, round(720 * im.height / im.width)), LANCZOS), x, y, w)


def signal(x, y, w, amp, values, color, width=2.8):
    points = np.column_stack((np.linspace(x - w / 2, x + w / 2, len(values)),
                              y + amp * np.asarray(values), np.zeros(len(values))))
    return m.VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(points)


def hexrgb(rgb):
    return "#%02X%02X%02X" % tuple(int(v) for v in rgb)


@lru_cache(maxsize=1)
def flat_patch():
    """Top-left of the flattest mid-brightness 64x64 block of the real portrait."""
    small = portrait().resize((480, 320), BOX_RS)
    blur = np.asarray(small.convert("L").filter(ImageFilter.GaussianBlur(1.5)), float)
    best, at = 1e9, (0, 0)
    for by in range(8, 312 - 8, 2):
        for bx in range(8, 472 - 8, 2):
            blk = blur[by:by + 8, bx:bx + 8]
            if 85 < blk.mean() < 190 and blk.std() < best:
                best, at = blk.std(), (bx * 8, by * 8)
    return at


def dct_mosaic(cell=6, gap=4):
    """The 64 fixed JPEG cosine basis patterns, computed exactly."""
    size = 8 * 8 * cell + 9 * gap
    out = np.full((size, size, 3), (10, 13, 20), np.uint8)
    xs = np.arange(8)
    for u in range(8):
        for v in range(8):
            pat = np.outer(np.cos((2 * xs + 1) * u * np.pi / 16), np.cos((2 * xs + 1) * v * np.pi / 16))
            g = (pat - pat.min()) / np.ptp(pat) if (u or v) else np.full((8, 8), .85)
            tile = np.kron(g, np.ones((cell, cell)))
            y0, x0 = gap + u * (8 * cell + gap), gap + v * (8 * cell + gap)
            out[y0:y0 + 8 * cell, x0:x0 + 8 * cell] = (np.array([22, 28, 42]) + tile[..., None] *
                                                       np.array([222, 213, 198])).astype(np.uint8)
    return out


def block_zoom():
    """A real 64x64 eye crop at 8x, with the JPEG 8x8 block grid drawn on top."""
    crop = np.asarray(portrait().crop((1880, 1420, 1944, 1484))).copy()
    big = np.kron(crop, np.ones((8, 8, 1))).astype(np.uint8)
    for k in range(0, 513, 64):
        big[max(0, k - 2):k + 2, :] = (10, 13, 20)
        big[:, max(0, k - 2):k + 2] = (10, 13, 20)
    return big


@lru_cache(maxsize=1)
def jpeg_ladder():
    """Real libjpeg encodes of one 720x480 crop: (quality, bytes, decoded pixels)."""
    crop = portrait().crop((1000, 250, 3400, 1850)).resize((720, 480), LANCZOS)
    out = []
    for q in (60, 15, 3):
        buf = io.BytesIO()
        crop.save(buf, "JPEG", quality=q)
        with Image.open(io.BytesIO(buf.getvalue())) as dec:
            out.append((q, len(buf.getvalue()), np.asarray(dec.convert("RGB"))))
    return out


def latent_image(src, cols=12, rows=8, cell=22, gap=4):
    """Illustration only: a coarse summary grid, tinted, with gaps between cells."""
    small = np.asarray(src.resize((cols, rows), BOX_RS), float)
    lum = small.mean(axis=2, keepdims=True) / 255
    tint = np.array([76, 201, 240]) * lum + np.array([120, 96, 200]) * (1 - lum)
    rgb = .4 * small + .6 * tint
    out = np.full((rows * (cell + gap) + gap, cols * (cell + gap) + gap, 3), (25, 34, 52), np.uint8)
    for i in range(rows):
        for j in range(cols):
            y0, x0 = gap + i * (cell + gap), gap + j * (cell + gap)
            out[y0:y0 + cell, x0:x0 + cell] = rgb[i, j]
    return out


def split(orig, flawed):
    a = np.asarray(orig).copy()
    a[:, a.shape[1] // 2:] = np.asarray(flawed)[:, a.shape[1] // 2:]
    return a


def flaw_tiles():
    """Illustrations of failure modes (left half original, right half the flaw)."""
    face = portrait().crop((1150, 650, 2250, 1750)).resize((540, 540), LANCZOS)
    soft = face.resize((54, 54), BOX_RS).resize((540, 540), BICUBIC)
    sign = Image.new("RGB", (540, 540), (18, 24, 38))
    draw = ImageDraw.Draw(sign)
    for text, y, size in (("GATE 14", 120, 92), ("Departs 9:45", 270, 56), ("Platform B", 370, 56)):
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
        draw.text((270, y), text, fill=(244, 241, 234), font=font, anchor="mm")
    blur = sign.resize((96, 96), BOX_RS).resize((540, 540), BICUBIC)
    neon = portrait().crop((2050, 250, 3150, 1350)).resize((540, 540), LANCZOS)
    hsv = np.asarray(neon.convert("HSV")).astype(int)
    hsv[..., 0] = (hsv[..., 0] + 14) % 256
    hsv[..., 1] = (hsv[..., 1] * .72).astype(int)
    drift = Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB")
    return split(face, soft), split(sign, blur), split(neon, drift)


@lru_cache(maxsize=1)
def pans():
    """Two real panoramas with known horizontal motion (day and night)."""
    day = np.array(photo("day").resize((1224, 1632), LANCZOS))[524:860, 226:950]
    night = np.array(photo("night").resize((724, 543), LANCZOS))[110:446]
    return day, night


def pan_frame(pano, k):
    return pano[:, 84 - 12 * k:724 - 12 * k]


@lru_cache(maxsize=1)
def boil_base():
    im = photo("day").crop((0, 500, 2448, 2132)).resize((540, 360), LANCZOS)
    g = np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(2)), float)
    grad = np.hypot(*np.gradient(g))
    return np.asarray(im, float), np.clip(1 - grad / 10, 0, 1)[..., None]


def boil(k, amp=1.):
    """Illustration of static-background shimmer: low-frequency noise on flat areas."""
    base, mask = boil_base()
    rng = np.random.default_rng(k)
    low = Image.fromarray(((rng.standard_normal((9, 14)) + 3) * 40).clip(0, 255).astype(np.uint8))
    low = np.asarray(low.resize((540, 360), BICUBIC), float)[..., None] / 40 - 3
    fine = rng.standard_normal((360, 540, 1))
    return np.clip(base + amp * mask * (7 * low + 2.5 * fine), 0, 255).astype(np.uint8)


def layer_grid(x0, y0, depths, colors, pitch=.62, cw=.5, rp=.17, rh=.13, rows=9):
    full, active = m.VGroup(), m.VGroup()
    for k, depth in enumerate(depths):
        x = x0 + k * pitch
        for q in range(rows):
            full.add(box(x, y0 + q * rp, cw, rh, RULE, .2, 0))
            if q < depth:
                active.add(box(x, y0 + q * rp, cw, rh, colors[k], .86, 0))
    return full, active


def stereo_pair(t):
    """Original stereo example: left and right share almost everything."""
    shared = np.sin(2 * np.pi * 3 * t) * .8 + .25 * np.sin(2 * np.pi * 11 * t)
    diff = .08 * np.sin(2 * np.pi * 23 * t)
    return shared + diff, shared - diff


# ---------------------------------------------------------------- frame checker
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
        self.end = 0
        self.cap = None
        self.accent = TITLES[self.CH][1]
        self.header = m.VGroup(
            left(mono(f"0{self.CH}   /   {TITLES[self.CH][0].upper()}", 0, 3.22, 18, self.accent), -6.22),
            *(line(3.9 + i * .44, 3.22, 4.22 + i * .44, 3.22,
                   TITLES[i+1][1] if i < self.CH else RULE, 4) for i in range(len(TITLES))),
        )

    @property
    def frame(self):
        return self.renderer.checked

    def go(self, *animations, sec=.78, **kwargs):
        self.play(*animations, run_time=sec, **kwargs)

    def show(self, *objects, sec=.68, lag=.18):
        self.go(chain(*objects, lag=lag), sec=sec)

    def until(self, frame):
        rest = frame - self.frame
        if rest > 0:
            self.wait((rest + .01) / FPS, frozen_frame=True)

    def at(self, fraction):
        self.until(self.start + round(self.length * fraction))

    def wipe(self, header=True):
        old = [ob for ob in self.mobjects if ob is not self.header or not header]
        if old:
            self.go(m.FadeOut(m.Group(*old)), sec=.36)
        self.clear()
        self.cap = None
        if header:
            self.add(self.header)

    def cue(self, key, title=None):
        self.until(self.end)
        if title is not None:
            self.wipe()
        self.key = key
        self.start = self.frame
        self.length = math.ceil(len(soundtrack(key, self.voice)) * FPS / SR)
        self.end = self.start + self.length + 9
        self.track.append({"key": key, "frame": self.start, "speech_frames": self.length})
        if title:
            self.show(label(title, 0, 2.43, 40, font="Georgia"), sec=.55)

    def caption(self, text, color=MUTED, y=-3.05, size=24):
        """One caption slot: the old line leaves before the new one arrives."""
        if self.cap is not None:
            self.go(m.FadeOut(self.cap), sec=.3)
            self.remove(self.cap)
        self.cap = label(text, 0, y, size, color, 12.3)
        self.show(self.cap, sec=.5)

    def finish(self, tail=1.0):
        self.until(self.end + round(tail * FPS))
        if [a["key"] for a in self.track] != list(NARRATION[self.CH]):
            raise ValueError(f"Missing or out of order narration in act {self.CH}")
        if self.mobjects:
            self.go(m.FadeOut(m.Group(*self.mobjects)), sec=.58)
        self.clear()


# ---------------------------------------------------------------- Act 1
class Chapter1(Chapter):
    CH = 1

    def construct(self):
        self.cue("cost", "")
        self.show(label("48 MP photos   ·   hours of audio   ·   4K video", 0, 2.05, 28))
        self.show(left(mono("YOUR STORAGE", 0, 1.25, 19), -5.0), box(0, .45, 10, .9, IVORY, 0, 2))
        edge = -5.0
        for i, (share, color, name) in enumerate(((.27, SKY, "photos"), (.17, AMBER, "songs"), (.45, VIOLET, "videos"))):
            w = 10 * share
            self.at(.14 + .1 * i)
            self.go(m.GrowFromEdge(box(edge + w / 2, .45, w - .05, .8, color, .85, 0), m.LEFT),
                    m.FadeIn(mono(name, edge + w / 2, -.3, 20, color)), sec=.75)
            edge += w
        self.go(m.Create(box(edge + .55, .45, 1.1, .8, CORAL, 0, 3)), m.FadeIn(mono("full", edge + .55, -.3, 20, CORAL)))
        self.at(.45)
        self.show(left(label("SSD and cloud storage prices", 0, -1.7, 32), -5.0),
                  arrow(2.05, -2.35, 3.6, -1.15, CORAL, 7))
        self.cue("question", "")
        self.show(label("How small can we shrink a photo, a song, or a video", 0, 1.2, 40, font="Georgia"), sec=.9)
        self.show(label("without a human being able to tell the difference?", 0, .4, 40, AMBER, font="Georgia"),
                  sec=.9)
        self.at(.55)
        day, _ = pans()
        t = np.linspace(0, 1, 400)
        self.show(tower(-3.7, -1.75, 1.2),
                  signal(0, -1.75, 2.6, .55, np.sin(2 * np.pi * 7 * t) * np.exp(-3 * (t - .5) ** 2) *
                         (.6 + .4 * np.sin(2 * np.pi * 41 * t)), SKY),
                  *(picture(pan_frame(day, 3 * k), 2.75 + .98 * k, -1.75, .92) for k in range(3)), sec=1.1, lag=.3)
        self.cue("halves", "")
        self.show(line(0, 1.7, 0, -1.2, RULE, 2))
        self.show(label("small", -3.3, .95, 56, SKY, 5.6, "Georgia"), mono("fewer bits", -3.3, .0, 26, IVORY))
        self.at(.38)
        self.show(label("no one can tell", 3.3, .95, 50, AMBER, 5.8, "Georgia"),
                  mono("change anything no eye or ear notices", 3.3, .0, 21, IVORY, 5.8))
        self.cue("ladder", "The ladder")
        rungs = ("Why exact copies stall at about 2×", "Why JPEG and MP3 hit a ceiling",
                 "Shannon: the price of surprise", "What is inside a .omni file",
                 "Pretrained giants, their flaws, our fixes", "Do the math yourself")
        ys = [1.55 - .78 * i for i in range(6)]
        self.show(line(-5.75, -2.75, -5.75, 1.95, MUTED, 3), line(-5.05, -2.75, -5.05, 1.95, MUTED, 3))
        for i, (text, y) in enumerate(zip(rungs, ys)):
            self.at(.13 + .13 * i)
            c = (VIOLET, VIOLET, AMBER, CORAL, SKY, AMBER)[i]
            self.go(m.Create(line(-5.75, y, -5.05, y, c, 4)),
                    m.FadeIn(left(label(f"{i + 1}   {text}", 0, y, 28, IVORY, 10.4), -4.6)), sec=.5)
        self.finish()


# ---------------------------------------------------------------- Act 2
class Chapter2(Chapter):
    CH = 2

    def construct(self):
        fx, fy = flat_patch()
        self.cue("pixels", "Every photo is a grid of numbers")
        pw, ph = 5.2, 5.2 * 2560 / 3840
        self.show(picture(portrait().resize((960, 640), LANCZOS), -3.6, -.25, pw), sec=.9)
        mx = -3.6 + ((fx + 32) / 3840 - .5) * pw
        my = -.25 - ((fy + 32) / 2560 - .5) * ph
        self.go(m.Create(box(mx, my, .3, .3, AMBER, 0, 3)))
        self.at(.25)
        self.go(m.Create(line(mx + .15, my + .15, 1.55, 1.65, AMBER, 1.5)),
                m.Create(line(mx + .15, my - .15, 1.55, -2.15, AMBER, 1.5)))
        px = np.asarray(portrait().crop((fx + 30, fy + 30, fx + 34, fy + 34)))
        cells = []
        for i in range(4):
            for j in range(4):
                rgb = px[i, j]
                x, y = 2.025 + .95 * j, 1.175 - .95 * i
                ink = BG if rgb @ (.3, .59, .11) > 140 else IVORY
                cells.append(m.VGroup(box(x, y, .93, .93, hexrgb(rgb), 1, 0),
                                      mono(f"R {rgb[0]}\nG {rgb[1]}\nB {rgb[2]}", x, y, 14, ink, .8)))
        self.show(*cells, sec=1.6, lag=.08)
        self.at(.7)
        self.caption("12-megapixel photo  =  36 million of these numbers", IVORY, -2.85, 27)

        self.cue("lossless", "Lossless: keep every number exactly")
        rows = (("Photo  →  PNG", M["raw"], M["png"], PNG_X, SKY), ("Song  →  FLAC", M["wav"], M["flac"], FLAC_X, AMBER))
        for i, (name, raw, small, ratio, c) in enumerate(rows):
            y = .95 - 1.75 * i
            self.at(.42 + .16 * i)
            self.show(left(label(name, 0, y + .62, 26, c), -5.2),
                      left(mono(f"raw {mb(raw)}   →   {mb(small)}", 0, y + .62, 19, MUTED), -.6))
            self.go(m.Create(box(-.4, y, 9.6, .5, RULE, .25, 1)),
                    m.GrowFromEdge(box(-5.2 + 4.8 / ratio, y, 9.6 / ratio, .5, c, .85, 0), m.LEFT), sec=.8)
            self.show(label(f"{ratio:.1f}×", 5.45, y, 36, c, 1.6, NUM))
        self.at(.82)
        self.caption("Exact copies stall at about 2×", AMBER, -2.25, 30)
        self.show(mono("Real files: CC0 portrait by Alex Iby  ·  “Paint the Sky” by hansatom, CC BY 3.0",
                       0, -3.05, 16))

        self.cue("noise", "Why the wall? Sensor noise")
        patch = portrait().crop((fx, fy, fx + 64, fy + 64))
        arr = np.asarray(patch, float)
        smooth = np.asarray(patch.filter(ImageFilter.GaussianBlur(4)), float)
        jitter = np.clip(128 + 10 * (arr - smooth), 0, 255)
        self.show(picture(patch, -4.3, .15, 3.6, True), mono("flattest patch, real pixels", -4.3, -1.95, 19))
        self.at(.3)
        self.show(picture(jitter, 0, .15, 3.6, True), mono("its jitter × 10", 0, -1.95, 19, AMBER))
        self.at(.45)
        row = arr[32, :, 1]
        self.show(box(4.3, .15, 3.6, 3.6, RULE, .15, 1),
                  signal(4.3, .15, 3.3, 1.4 / max(1, np.ptp(row)), row - row.mean(), AMBER, 2.4),
                  mono("one row of green values", 4.3, -1.95, 19))
        self.at(.68)
        self.caption("No pattern predicts random noise, so lossless must store it", AMBER, -2.85, 27)

        self.cue("invisible", "But you can't see it")
        self.show(box(-2.4, .35, 4.3, 2.6, "#5A8CC9", 1, 0), box(2.4, .35, 4.3, 2.6, "#5A8CCA", 1, 0), sec=.9)
        self.show(mono("blue = 201", -2.4, -1.4, 26, IVORY), mono("blue = 202", 2.4, -1.4, 26, IVORY))
        self.at(.6)
        self.caption("Stop storing what no one can see   →   lossy compression", SKY, -2.6, 30)

        self.cue("jpeg", "JPEG's trick: blocks of cosines")
        self.show(picture(block_zoom(), -3.4, -.05, 3.95), mono("8 × 8 pixel blocks", -3.4, -2.35, 21))
        self.at(.42)
        self.show(picture(dct_mosaic(), 3.4, -.05, 3.95), mono("64 fixed cosine patterns", 3.4, -2.35, 21, AMBER),
                  sec=1.0)
        self.at(.75)
        self.caption("JPEG  ·  WebP  ·  MP3  ·  H.264   —   the same family of fixed math", MUTED, -3.05, 24)

        self.cue("ceiling", "Squeeze harder: blocky mush")
        for i, (q, n, pix) in enumerate(jpeg_ladder()):
            x = (i - 1) * 4.2
            self.at(.12 + .2 * i)
            self.show(picture(pix, x, .2, 3.9), label(f"JPEG  ·  {n / 1e3:.0f} KB", x, -1.5, 26,
                                                       (IVORY, AMBER, CORAL)[i], 3.8),
                      mono(f"quality {q}", x, -1.95, 18))
        self.at(.7)
        self.caption("Fixed math doesn't know faces, text, or music", CORAL, -2.85, 28)

        self.cue("neural", "Neural compression: learned, not fixed")
        cols = (("Lossless", "≈ 2×", "random noise", MUTED), ("Classic lossy", "ceiling", "fixed 8 × 8 math", CORAL),
                ("Neural", "breakthrough", "learned patterns", SKY))
        for i, (head, big, sub, c) in enumerate(cols):
            x = (i - 1) * 4.2
            self.at(.04 + .16 * i)
            self.show(label(head, x, 1.25, 30, IVORY, 3.8), label(big, x, .35, 46, c, 3.8, NUM),
                      mono(sub, x, -.45, 19, MUTED, 3.8),
                      box(x, -2.55 + (.3 + .45 * i) / 2, 2.4, .3 + .45 * i, c, .55, 0))
        self.at(.78)
        self.caption("What you can expect is cheap to store", AMBER, -3.15, 28)
        self.finish()


# ---------------------------------------------------------------- Act 3
PROBS = (.5, .25, .125, .125)
SYM_COLORS = (SKY, VIOLET, AMBER, CORAL)


def code_chart(cx, codes, bits, scale=.5, width=5.0, base=0.):
    bars, words, letters, fracs = m.VGroup(), m.VGroup(), m.VGroup(), m.VGroup()
    edge = cx - width / 2
    for p, c, code, b, sym, frac in zip(PROBS, SYM_COLORS, codes, bits, "ABCD", ("1/2", "1/4", "1/8", "1/8")):
        w, h = width * p, b * scale
        x = edge + w / 2
        bars.add(box(x, base + h / 2, w - .05, h, c, .86, 0))
        words.add(mono(code, x, base + h / 2, 21, BG, w - .14))
        letters.add(label(sym, x, base - .32, 25, c))
        fracs.add(mono(frac, x, base - .75, 19, MUTED, w - .1))
        edge += w
    return bars, words, letters, fracs


class Chapter3(Chapter):
    CH = 3

    def construct(self):
        self.cue("shannon", "Claude Shannon  ·  1948")
        self.show(mono("A Mathematical Theory of Communication", 0, 1.75, 20))
        for i, (p, frac) in enumerate(((.5, "1/2"), (.25, "1/4"), (.125, "1/8"))):
            y = .75 - 1.05 * i
            self.at(.3 + .13 * i)
            w = 12 * p
            self.go(m.GrowFromEdge(box(-5.0 + w / 2, y, w, .55, SYM_COLORS[i], .85, 0), m.LEFT),
                    m.FadeIn(mono(frac, -5.75, y, 24, IVORY)),
                    m.FadeIn(label(f"→   {i + 1} bit" + ("s" if i else ""), 3.9, y, 32, AMBER)), sec=.7)
        self.at(.78)
        self.caption("Twice as rare   →   one more bit", AMBER, -2.55, 30)

        self.cue("symbols", "")
        naive = code_chart(-3.4, ("00", "01", "10", "11"), (2, 2, 2, 2))
        matched = code_chart(3.4, ("0", "10", "110", "111"), (1, 2, 3, 3))
        for k in range(4):
            self.at(.3 + .15 * k)
            self.show(naive[2][k], naive[3][k], sec=.45)
        self.cue("naive")
        self.show(label("Naive", -3.4, 2.45, 34, IVORY, 5, "Georgia"))
        self.go(m.LaggedStart(*(m.GrowFromEdge(b, m.DOWN) for b in naive[0]), lag_ratio=.15), sec=1.0)
        self.show(*naive[1], lag=.25)
        self.at(.6)
        self.show(mono("2.00 bits per symbol", -3.4, 1.9, 22, IVORY))
        self.cue("matched")
        self.show(label("Matched to probability", 3.4, 2.45, 34, IVORY, 5, "Georgia"), *matched[2], *matched[3])
        for k in range(4):
            self.at(.25 + .14 * k)
            self.go(m.GrowFromEdge(matched[0][k], m.DOWN), m.FadeIn(matched[1][k]), sec=.5)
        self.cue("average")
        steps = ("1/2 × 1   +   1/4 × 2   +   1/8 × 3   +   1/8 × 3",
                 "=   0.5   +   0.5   +   0.375   +   0.375",
                 "=   1.75 bits per symbol")
        for i, text in enumerate(steps):
            self.at((.05, .3, .82)[i])
            self.show(label(text, 0, -1.5 - .7 * i, 30, AMBER if i == 2 else IVORY, 11, NUM), sec=.6)
        self.show(mono("1.75 bits per symbol", 3.4, 1.9, 22, AMBER))

        self.cue("rule", "")
        self.show(label("2.00   →   1.75 bits", 0, 1.25, 64, IVORY, 11, NUM), sec=.8)
        self.show(mono("same message   ·   12.5% fewer bits", 0, .25, 24, MUTED))
        self.at(.7)
        self.show(label("Compression = Prediction", 0, -1.4, 60, SKY, 11, "Georgia"), sec=1.0)

        self.cue("rans", "")
        self.show(label("Modern range coders like rANS pack fractional probabilities", 0, 1.0, 32),
                  label("tightly into binary bits with zero rounding waste.", 0, .35, 32), lag=.4)
        self.show(ruler(0, -.6, 6.5, .3, (.53, .21, .17, .09)))
        self.at(.5)
        self.show(label("The only question left: how good is your predictor?", 0, -1.7, 32, AMBER))
        self.finish()


# ---------------------------------------------------------------- Act 4
TOP, BOT, XS = 1.05, -1.65, (-5.35, -2.7, 0., 2.7)


class Chapter4(Chapter):
    CH = 4

    def construct(self):
        self.cue("input", "Inside a .omni file")
        thumb = portrait().resize((600, 400), LANCZOS)
        self.show(picture(thumb, XS[0], TOP, 2.0), mono("input photo", XS[0], .12, 16))
        self.caption("Millions of pixel numbers", MUTED, -3.15, 24)
        self.cue("encoder")
        self.show(arrow(-4.3, TOP, -3.85, TOP), node(XS[1], TOP, "Neural\nEncoder", SKY))
        self.caption("Summarizes the photo in a learned vocabulary of patterns", SKY, -3.15, 24)
        self.cue("latent")
        grid = latent_image(thumb)
        self.show(arrow(-1.55, TOP, -1.0, TOP), picture(grid, 0, TOP, 1.9, True),
                  mono("compact latent grid", 0, .12, 16))
        self.caption("Many times fewer numbers than pixels   ·   illustration", VIOLET, -3.15, 24)
        self.cue("predictor")
        self.show(arrow(1.0, TOP, 1.55, TOP), node(XS[3], TOP, "Probability\nPredictor", AMBER))
        self.at(.35)
        self.show(ruler(XS[3], -.42, 2.1, .24, (.62, .2, .1, .08)))
        self.caption("Expected values get short codes, surprises get longer ones", AMBER, -3.15, 24)
        self.cue("file")
        self.show(arrow(3.85, TOP, 4.3, TOP), box(5.35, -.3, 2.1, 3.6, AMBER, .06, 3),
                  mono(".omni", 5.35, 1.15, 26, AMBER), sec=.8)
        self.at(.3)
        self.show(box(5.35, -1.0, 1.8, 1.8, SKY, .14, 1.5),
                  mono("0110100111\n1011001010\n0010111100\n1101011001", 5.35, -.8, 15, SKY, 1.6),
                  mono("compressed bits", 5.35, -1.62, 14, IVORY, 1.7))
        self.at(.5)
        self.show(box(5.35, .45, 1.8, .7, CORAL, .14, 1.5), mono("header", 5.35, .6, 15, IVORY),
                  mono("HDR · EXIF · P3", 5.35, .3, 13, CORAL, 1.7))
        self.at(.8)
        self.caption("Stored: compressed bits + a tiny metadata header.   No pixels.   No model weights.", IVORY,
                     -3.15, 24)
        self.cue("decoder")
        self.show(arrow(4.3, BOT, 3.85, BOT), node(XS[3], BOT, "Same\nPredictor", AMBER))
        self.at(.45)
        self.show(arrow(1.55, BOT, 1.0, BOT), picture(grid, 0, BOT, 1.9, True), mono("same latent grid", 0, -2.55, 16))
        self.caption("Models install once with the app   ·   each file carries only its bits", AMBER, -3.15, 24)
        self.cue("paint")
        self.show(arrow(-1.0, BOT, -1.55, BOT), node(XS[1], BOT, "Neural\nDecoder", SKY))
        self.show(arrow(-3.85, BOT, -4.3, BOT), picture(decoded().resize((600, 400), LANCZOS), XS[0], BOT, 2.0),
                  mono("reconstructed photo", XS[0], -2.55, 16, MUTED, 2.1))
        self.caption("Encoder   ·   predictor   ·   decoder", SKY, -3.15, 26)

        self.cue("real", "A real file")
        self.show(picture(portrait().resize((1200, 800), LANCZOS), -3.25, -.2, 6.0), sec=.9)
        self.show(label(f"Original JPEG   ·   {mb(M['jpeg'])}", -3.25, -2.5, 26, IVORY, 6))
        self.at(.45)
        self.show(picture(decoded().resize((1200, 800), LANCZOS), 3.25, -.2, 6.0), sec=.9)
        self.show(label(f".omni   ·   {M['omni'] / 1e3:.0f} KB   ·   decoded", 3.25, -2.5, 26, AMBER, 6))
        self.at(.75)
        self.show(mono(f"{OMNI_X:.1f}× smaller   ·   real file sizes   ·   CC0 photo by Alex Iby", 0, -3.1, 18))

        self.cue("same", "Same journey, every medium")
        for i, (name, c) in enumerate((("Photo", SKY), ("Song", AMBER), ("Video", VIOLET))):
            y = 1.1 - 1.1 * i
            self.at(.08 + .14 * i)
            self.show(left(label(name, 0, y, 30, c), -5.6),
                      mono("encoder  →  latent grid  →  predictor  →  bits", .2, y, 20, IVORY),
                      label(".omni", 5.2, y, 30, AMBER, 2, "Menlo"))
        self.at(.7)
        self.caption("Every .omni file: compressed bits + a small header", SKY, -2.6, 28)
        self.finish()


# ---------------------------------------------------------------- Act 5
class Chapter5(Chapter):
    CH = 5

    def construct(self):
        self.cue("template", "Three steps, every medium")
        steps = (("1", "Start from the best\npretrained model", SKY), ("2", "Find exactly\nwhere it breaks", CORAL),
                 ("3", "Fix those\nflaws", AMBER))
        for i, (n, text, c) in enumerate(steps):
            x = (i - 1) * 4.3
            self.at(.25 + .2 * i)
            self.show(box(x, .2, 3.5, 2.2, c, .1, 2), label(n, x, .85, 44, c, 1, NUM),
                      label(text, x, -.25, 26, IVORY, 3.2), *([arrow(x - 2.5, .2, x - 1.8, .2, MUTED)] if i else []))
        self.images()
        self.audio()
        self.video()
        self.finish()

    def stat(self, x, big, sub, notes, color, size=72):
        items = [label(big, x, .85, size, color, 5.4, NUM), label(sub, x, -.3, 28, IVORY, 5.4)]
        items += [mono(n, x, -.9 - .42 * k, 17, MUTED, 5.4) for k, n in enumerate(notes)]
        self.show(*items, sec=.9)

    def images(self):
        self.cue("pulse", "Photos   ·   1   the pretrained model")
        self.show(label("PULSE-L", 0, 1.25, 64, SKY, 8, "Georgia"), sec=.9)
        for i, (big, sub) in enumerate((("MIT", "license"), (FACTS["pulse_m"], "weights"),
                                        (f"≈ {FACTS['img_ms']}", "to decode a photo"))):
            x = (i - 1) * 4.2
            self.at(.2 + .2 * i)
            self.show(label(big, x, -.4, 40, IVORY, 3.9, NUM), mono(sub, x, -1.15, 20, MUTED, 3.9))
        self.cue("pulse_flaws", "Photos   ·   2   where it breaks")
        tiles = flaw_tiles()
        names = ("Soft small faces", "Blurred fine text", "Color drift", "Metadata dropped")
        for i, name in enumerate(names):
            x = -4.65 + 3.1 * i
            self.at(.15 + .14 * i)
            if i < 3:
                parts = [picture(tiles[i], x, .25, 2.75), line(x, -1.125, x, 1.625, IVORY, 2)]
            else:
                parts = [box(x, .25, 2.75, 2.75, RULE, .2, 1)]
                for k, tag in enumerate(("HDR", "EXIF", "Display P3")):
                    y = 1.15 - .85 * k
                    parts += [box(x, y, 2.1, .55, MUTED, .1, 1.5), mono(tag, x, y, 21, IVORY, 1.9),
                              line(x - 1.0, y - .2, x + 1.0, y + .2, CORAL, 4)]
            self.show(*parts, label(name, x, -1.55, 24, CORAL, 2.9))
        self.at(.85)
        self.caption("Left half original  ·  right half the failure mode  ·  illustration, not codec output",
                     MUTED, -2.9, 20)

        self.cue("pulse_fix", f"Photos   ·   3   {FACTS['img']}")
        self.show(box(3.6, .1, 4.1, 2.9, SKY, .1, 2), label("PULSE-L", 3.6, .95, 30, SKY, 3.8),
                  label(f"all {FACTS['pulse_m']} weights", 3.6, .35, 24, IVORY, 3.8),
                  label("unfrozen + retrained", 3.6, -.15, 24, IVORY, 3.8), sec=.9)
        teachers = (("ColorVideoVDP", "how human eyes see errors", SKY), ("DeepGaze III", "where people look", AMBER),
                    ("DINOv2", "what each patch means", VIOLET))
        for i, (name, role, c) in enumerate(teachers):
            y = 1.35 - 1.2 * i
            self.at(.2 + .14 * i)
            self.show(label(name, -3.6, y + .2, 30, c, 4), mono(role, -3.6, y - .25, 18, MUTED, 4),
                      arrow(-1.25, y, 1.45, .1 + .35 * (1 - i), c))
        self.at(.82)
        self.show(mono("+  HDR · EXIF · Display P3 header", 3.6, -.8, 18, CORAL, 3.8))
        self.caption("Human-perception teachers grade every training step", MUTED, -2.6, 24)

        self.cue("pulse_delete", "Teachers train, then leave")
        names = [label(n, (i - 1) * 4.2, 1.25, 32, c, 3.9) for i, (n, _, c) in enumerate(teachers)]
        self.show(*names)
        self.at(.3)
        self.go(*(m.FadeOut(n, scale=.6) for n in names), sec=.9)
        self.show(mono("training only  ·  then deleted", 0, 1.25, 24, CORAL))
        self.at(.55)
        self.show(box(0, -.95, 10.4, 1.6, SKY, .1, 2), mono("what runs on your device", 0, -.5, 19, MUTED),
                  label(f"{FACTS['pulse_m']} weights   ·   {FACTS['img_ms']}   ·   0 vision-language models",
                        0, -1.15, 30, SKY, 10))

        self.cue("pulse_result", "Photos   ·   measured")
        self.stat(-3.3, FACTS["topiq"], "fewer bits at equal quality",
                  ("TOPIQ-FR-PIPAL  ·  held-out photos", "judge never used in training"), SKY)
        self.at(.65)
        self.stat(3.3, FACTS["jpeg"], "smaller than JPEG", ("12-megapixel photos",), AMBER)

        self.cue("to_audio", "")
        self.show(label("A photo is one frozen moment.", 0, .75, 44, IVORY, 11, "Georgia"))
        self.show(label("Sound is a stream.", 0, -.25, 44, AMBER, 11, "Georgia"))

    def audio(self):
        self.cue("dac", "Sound   ·   1   the pretrained model")
        self.show(label("DAC-44k", 0, 1.6, 50, AMBER, 6, "Georgia"),
                  mono("MIT license  ·  Descript Audio Codec", 0, 1.0, 19))
        full, active = layer_grid(-4.65, -1.55, [9] * 16, [AMBER] * 16, rp=.19, rh=.15)
        self.show(full, mono("coarse", -5.75, -1.55, 15), mono("fine", -5.75, -.03, 15),
                  mono("time  →", 0, -1.95, 15), sec=.8)
        self.at(.3)
        self.go(chain(*active, lag=.003), sec=2.0)
        self.at(.78)
        self.caption(f"{FACTS['dac_mono']} per channel   ·   {FACTS['dac_stereo']} naive stereo", AMBER, -2.75, 28)

        self.cue("dac_flaws", "Sound   ·   2   where it breaks")
        t = np.linspace(0, 1, 300)
        lw, rw = stereo_pair(t)
        self.show(signal(-4.3, .9, 3.3, .3, lw, SKY), signal(-4.3, -.1, 3.3, .3, rw, AMBER),
                  mono("L", -6.25, .9, 20, SKY), mono("R", -6.25, -.1, 20, AMBER),
                  label("Left ≈ Right", -4.3, -1.3, 26, CORAL, 3.7), mono("coded twice", -4.3, -1.75, 18))
        self.at(.32)
        wave = np.sin(2 * np.pi * 9 * t) * (np.abs(t - .5) > .2) * (.5 + .5 * np.sin(2 * np.pi * 2 * t))
        sil = [2, 3, 4]
        full, active = layer_grid(-1.44, -.9, [9] * 7, [CORAL if k in sil else AMBER for k in range(7)],
                                  pitch=.48, cw=.4, rp=.16, rh=.12)
        self.show(signal(0, 1.2, 3.3, .3, wave, MUTED), mono("silence", 0, .72, 16, CORAL), full, active,
                  label("All 9 layers", 0, -1.3, 26, CORAL, 3.7), mono("even on silence", 0, -1.75, 18))
        self.at(.6)
        self.show(label("2.00", 4.3, .8, 70, CORAL, 3.5, NUM), mono("bits per symbol, raw", 4.3, -.05, 17),
                  mono("1.75 if predicted", 4.3, -.45, 17, SKY),
                  label("Raw tokens", 4.3, -1.3, 26, CORAL, 3.7), mono("nothing predicted", 4.3, -1.75, 18))

        self.cue("dac_fix", f"Sound   ·   3   {FACTS['aud']}")
        mids = (9, 9, 8, 9, 9, 8, 1, 1, 7, 9, 9, 8, 9, 9, 8, 9)
        sides = (3, 2, 3, 2, 1, 2, 0, 0, 2, 3, 4, 2, 1, 2, 3, 2)
        quiet_x = -4.35 + 6.5 * .62
        self.show(left(mono("MID    what left and right share", 0, 1.85, 19, IVORY), -4.6))
        mf, ma = layer_grid(-4.35, .2, mids, [IVORY] * 16)
        self.show(mf)
        self.go(chain(*ma, lag=.004), sec=1.4)
        self.at(.3)
        self.show(left(mono("SIDE   how they differ", 0, -.25, 19, AMBER), -4.6))
        sf_, sa = layer_grid(-4.35, -1.95, sides, [AMBER] * 16)
        self.show(sf_)
        self.go(chain(*sa, lag=.01), sec=1.0)
        self.show(mono("quiet", quiet_x, -2.35, 15, CORAL))
        self.at(.62)
        self.caption("A learned predictor guesses each token, so the coder pays only for surprise", SKY, -3.0, 23)

        self.cue("dac_flow", "A polish that costs zero bits")
        x0, x1, nyquist = -5.0, 5.0, 22.05
        band = x0 + (x1 - x0) * 6 / nyquist
        self.show(line(x0, -1.35, x1, -1.35, MUTED), mono("0", x0, -1.75, 18),
                  mono("6 kHz", band, -1.75, 18, AMBER), mono("22 kHz", x1, -1.75, 18))
        f = np.linspace(0, nyquist, 420)
        env = .9 * np.exp(-f / 5.5) + .12
        low, high = f <= 6, f >= 6
        noise = np.random.default_rng(6).standard_normal(low.sum())

        def curve(k):
            return signal((x0 + band) / 2, -1.35, band - x0, 2.0, env[low] * (1 + k * noise), CORAL if k else SKY)

        self.show(signal((band + x1) / 2, -1.35, x1 - band, 2.0, env[high], SKY),
                  box((x0 + band) / 2, -.3, band - x0, 2.3, AMBER, .07, 2))
        trace = curve(.32)
        self.go(m.Create(trace), sec=.9)
        self.show(label("OmniStereoFlow", 2.1, .95, 32, SKY, 5.6),
                  mono(f"2 steps  ·  0 extra bits  ·  {FACTS['aud_speed']} real-time", 2.1, .35, 19))
        self.at(.4)
        self.show(mono("step 1  →  step 2", (x0 + band) / 2, 1.25, 18, AMBER))
        self.go(m.Transform(trace, curve(.13)), sec=.9)
        self.go(m.Transform(trace, curve(0)), sec=.9)

        self.cue("dac_result", "Sound   ·   measured")
        cols = ((FACTS["aud_kbps"], "stereo music", ()), (FACTS["opus"], "smaller than Opus", ()),
                (FACTS["pq"], "Audiobox quality", (f"{FACTS['pq_wins']} unseen stereo songs",
                                                  "judge never used in training")))
        for i, (big, sub, notes) in enumerate(cols):
            x = (i - 1) * 4.3
            self.at(.05 + .3 * i)
            self.show(label(big, x, .85, 56, (AMBER, SKY, VIOLET)[i], 4.0, NUM), label(sub, x, -.2, 26, IVORY, 4),
                      *(mono(n, x, -.75 - .42 * k, 16, MUTED, 4.0) for k, n in enumerate(notes)), sec=.8)

        self.cue("to_video", "")
        self.show(label("Video  =  photos  +  motion  +  sound", 0, .3, 46, IVORY, 11.5, "Georgia"))

    def video(self):
        day, night = pans()
        self.cue("dcvc", "Video   ·   1   the pretrained model")
        self.show(label("DCVC-UF HT-L", 0, 1.55, 44, VIOLET, 8, "Georgia"),
                  mono(f"Microsoft  ·  CVPR 2026  ·  {FACTS['dcvc_m']} weights", 0, 1.02, 19))
        xs = [-5.2 + 1.486 * k for k in range(8)]
        self.at(.25)
        self.show(*(picture(pan_frame(day, k), x, .15, 1.4) for k, x in enumerate(xs)), sec=1.2, lag=.15)
        self.show(*(arrow(x + .45, .7, x + 1.03, .7, VIOLET, 2) for x in xs[:-1]), lag=.1)
        self.at(.55)
        self.show(line(-5.9, -.45, 5.9, -.45, MUTED), mono(f"{FACTS['chunk']} frames coded together, predicted from motion",
                                                           0, -.8, 19, IVORY))
        self.at(.8)
        self.caption(f"Already {FACTS['h264']} smaller than H.264", VIOLET, -1.9, 32)

        self.cue("dcvc_flaws", "Video   ·   2   where it breaks")
        still = picture(boil(0, 0), -3.2, .25, 5.2)
        self.show(still, label("Still background shimmers", -3.2, -1.9, 26, CORAL, 4.6))

        def shimmer(obj, alpha):
            obj.pixel_array[:, :, :3] = boil(int(alpha * 120) + 1)

        self.go(m.UpdateFromAlphaFunc(still, shimmer), sec=4.0, rate_func=m.linear)
        self.at(.55)
        self.show(tower(1.9, .25, 2.0), tower(5.0, .25, 2.0, "night"), sec=.8)
        self.show(arrow(3.0, .25, 3.9, .25, MUTED), cross(3.45, .25),
                  label("Hard cut: nothing to predict from", 3.45, -1.9, 26, CORAL, 5.4))
        self.caption("Illustration", MUTED, -2.85, 18)

        self.cue("dcvc_fix", f"Video   ·   3   {FACTS['vid']}")
        frames = [pan_frame(day, k) for k in range(4)] + [pan_frame(night, k) for k in range(4)]
        self.show(*(picture(fr, x, 1.1, 1.3) for fr, x in zip(frames, xs)), sec=1.0, lag=.1)
        self.at(.12)
        self.go(m.Create(box(xs[4], 1.1, 1.42, .8, SKY, 0, 4)))
        self.show(mono(f"{FACTS['img']} keyframe at the cut", xs[4], .42, 17, SKY))
        self.at(.38)
        self.show(mono("decoded frames", -4.6, -1.05, 20, IVORY), arrow(-3.35, -1.05, -2.35, -1.05, MUTED),
                  box(0, -1.05, 4.4, 1.25, SKY, .1, 2), label("Static-lock refiner", 0, -.8, 26, SKY, 4.1),
                  mono(f"{FACTS['lock_m']} weights  ·  never reads its own output", 0, -1.27, 15, IVORY, 4.1),
                  arrow(2.35, -1.05, 3.35, -1.05, MUTED), mono("steady background", 4.75, -1.05, 20, IVORY))
        self.at(.78)
        self.caption(f"Shimmer {FACTS['shimmer']}   ·   {FACTS['drift']} drift   ·   0 extra bits", AMBER, -2.6, 28)

        self.cue("dcvc_box", "One file, three streams")
        tracks = ((f"keyframes  ·  {FACTS['img']}", SKY), ("motion  ·  DCVC-UF HT-L + refiner", VIOLET),
                  (f"stereo sound  ·  {FACTS['aud']}", AMBER))
        for i, (name, c) in enumerate(tracks):
            y = 1.0 - 1.0 * i
            self.at(.06 + .14 * i)
            self.show(box(-2.9, y, 6.4, .62, c, .2, 2), mono(name, -2.9, y, 19, IVORY, 6.1),
                      arrow(.35, y, 2.35, .0, c))
        self.at(.5)
        self.show(box(3.9, 0, 2.8, 2.9, AMBER, .08, 3), label(".omni", 3.9, 0, 44, AMBER, 2.5, "Menlo"))


# ---------------------------------------------------------------- Act 6
COLS = (-3.75, -1.85, .05, 1.95)
RES_X = 4.6


class Chapter6(Chapter):
    CH = 6

    def row(self, y, name, sub, factors, result, notes, color):
        self.show(label(name, -5.5, y + .14, 28, color, 1.9), mono(sub, -5.5, y - .3, 16, MUTED, 1.9))
        for k, (x, f) in enumerate(zip(COLS, factors)):
            self.at(.14 + .11 * k)
            self.show(label(f, x, y, 34, IVORY, 1.45, NUM), sec=.4)
        self.at(.62)
        self.show(label(result, RES_X, y + .14, 34, color, 3.6, NUM),
                  *(mono(n, RES_X, y - .3 - .32 * k, 16, IVORY if k == 0 else MUTED, 3.7) for k, n in enumerate(notes)))

    def construct(self):
        self.cue("four", "Four multipliers")
        heads = (("skip invisible\ndetail", MUTED), ("learned neural\npatterns", SKY),
                 ("human focus +\nadaptive depth", VIOLET), ("Shannon\nprediction", AMBER))
        for k, ((text, c), x) in enumerate(zip(heads, COLS)):
            self.at(.22 + .17 * k)
            self.show(mono(f"{k + 1}", x, 2.0, 20, c), mono(text, x, 1.5, 16, IVORY, 1.6),
                      line(x - .7, 1.08, x + .7, 1.08, c, 4), sec=.5)
        self.show(mono("what JPEG · Opus · H.264\nstill waste", RES_X, 1.5, 16, MUTED, 3.6))
        self.cue("photos_math")
        self.row(.35, "Photos", "vs JPEG", ("×2", "×2", "×2", "×2"), "= 16×",
                 (f"→  {FACTS['jpeg']} smaller than JPEG",), SKY)
        self.cue("audio_math")
        self.row(-.85, "Music", "vs Opus", ("×1.5", "×2", "×2", "×1.5"), "= 9×",
                 (f"→  {FACTS['opus']} smaller than Opus",), AMBER)
        self.cue("video_math")
        self.row(-2.05, "Video", "vs H.264", ("×1.5", "×1.5", "×1.5", "×1.5"), "≈ 5×",
                 (f"→  {FACTS['h264']} smaller than H.264",), VIOLET)
        self.at(.85)
        self.show(mono("Every row starts from the everyday lossy format  ·  rounded intuition, not a measurement",
                       0, -3.1, 17, MUTED))

        self.cue("honest", "Measured, not guessed")
        rows = (("Photos", f"{FACTS['topiq']} bits at equal quality", "TOPIQ-FR-PIPAL  ·  held-out photos", SKY),
                ("Sound", f"{FACTS['pq']} Audiobox quality", f"Meta Audiobox Aesthetics  ·  {FACTS['pq_wins']} unseen stereo songs",
                 AMBER),
                ("Video", f"{FACTS['shimmer']} static shimmer", f"{FACTS['drift']} drift  ·  0 extra bits", VIOLET),
                ("Real file", f"{mb(M['jpeg'])} JPEG  →  {M['omni'] / 1e3:.0f} KB .omni",
                 f"{OMNI_X:.1f}× smaller  ·  open-stock CC0 photo", IVORY))
        for i, (name, value, note, c) in enumerate(rows):
            y = 1.45 - .92 * i
            self.at(.05 + .16 * i)
            self.show(left(label(name, 0, y, 27, c, 2.4), -5.6),
                      left(label(value, 0, y + .14, 27, IVORY, 8.0), -2.9),
                      left(mono(note, 0, y - .28, 16, MUTED, 8.0), -2.9))
        self.at(.82)
        self.show(label("Take the public Blind Test yourself.", 0, -2.55, 36, AMBER, 11, "Georgia"))

        self.cue("close", "")
        self.wipe(header=False)
        self.show(ruler(0, 1.85, 6.0, .2), sec=.6)
        self.show(label("Compression = Prediction", 0, .85, 58, IVORY, 11.5, "Georgia"), sec=.9)
        self.at(.4)
        self.show(label("Keep what humans see and hear", 0, -.25, 36, SKY, 11), sec=.8)
        self.at(.75)
        self.show(label(".omni", 0, -1.7, 64, AMBER, 6, "Menlo"), sec=1.0)
        self.finish(3.2)


# ---------------------------------------------------------------- assembly
def probe(path):
    info = json.loads(run("ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_read_frames,width,height,r_frame_rate", "-of", "json",
                          path, capture_output=True, text=True).stdout)
    v = info["streams"][0]
    if v["r_frame_rate"] != f"{FPS}/1":
        raise ValueError(f"Unexpected frame rate {v}")
    return int(v["nb_read_frames"]), v["width"], v["height"]


def render_chapter(cls, folder, dims, voice):
    import tempfile

    with tempfile.TemporaryDirectory(dir=WORK, prefix="cairo-") as media:
        with m.tempconfig(dict(pixel_width=dims[0], pixel_height=dims[1], frame_rate=FPS,
                               background_color=BG, media_dir=media, text_dir=str(WORK / "text"),
                               write_to_movie=True, format="mp4",
                               progress_bar="none", disable_caching=True, verbosity="ERROR")):
            scene = cls(renderer=CheckedRenderer())
            scene.voice = voice
            scene.render()
            path = Path(scene.renderer.file_writer.movie_file_path)
            n, w, h = probe(path)
            if (w, h) != dims or n != scene.frame or not n:
                raise RuntimeError(f"Video {w}x{h} has {n} frames, checked {scene.frame}")
            path.replace(folder / f"act{scene.CH}.mp4")
            report = dict(chapter=scene.CH, width=w, height=h, fps=FPS, frame_checks=n,
                          decoded_frames=n, passed=True, cues=scene.track)
            dump(folder / f"layout_ch{scene.CH}.json", report)
            print(f"PASS   Act {scene.CH}   {n:,} checked / {n:,} decoded   {w}×{h}", flush=True)
            return report


def loudness(path):
    """Integrated loudness (LUFS) and true peak (dBTP) by ffmpeg's EBU R128 meter."""
    err = run("ffmpeg", "-nostdin", "-hide_banner", "-i", path, "-map", "0:a", "-af", "ebur128=peak=true",
              "-f", "null", "-", capture_output=True, text=True).stderr
    tail = err[err.rfind("Summary:"):]
    return (float(re.search(r"I:\s+(-?[\d.]+) LUFS", tail).group(1)),
            float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", tail).group(1)))


def master(src, dest):
    """Gain to -16 LUFS behind a -2.5 dBFS limiter; re-measure and correct once."""
    gain = LUFS - loudness(src)[0]
    for _ in range(3):
        run("ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src, "-af",
            f"volume={gain:.3f}dB,alimiter=limit=0.75:attack=4:release=60:level=false",
            "-ar", SR, "-c:a", "flac", dest)
        level, _ = loudness(dest)
        if abs(level - LUFS) <= .2:
            return
        gain += LUFS - level
    raise RuntimeError(f"Could not reach {LUFS} LUFS, got {level}")


def assemble(folder, reports, voice, output):
    import tempfile

    samples = SR // FPS
    with tempfile.TemporaryDirectory(dir=WORK, prefix="mix-") as scratch:
        tmp = Path(scratch)
        concat = tmp / "concat.txt"
        concat.write_text("".join(f"file '{folder}/act{r['chapter']}.mp4'\n" for r in reports))
        with sf.SoundFile(tmp / "mix.flac", "w", SR, 2, subtype="PCM_24") as out:
            for report in reports:
                cursor = 0
                for cue in report["cues"]:
                    gap = samples * cue["frame"] - cursor
                    out.write(np.zeros((gap, 2), dtype=np.float32))
                    clip = soundtrack(cue["key"], voice)
                    out.write(np.broadcast_to(clip, (len(clip), 2)).copy())
                    cursor += gap + len(clip)
                out.write(np.zeros((samples * report["decoded_frames"] - cursor, 2), dtype=np.float32))
        master(tmp / "mix.flac", tmp / "master.flac")
        movie = tmp / "film.mp4"
        # Manim rounds the lengths of its many tiny MP4 fragments. Clock the
        # packets by frame number, preserving B-frame order without re-encoding.
        tick = f"(TB*{FPS})"
        clock = (f"setts=pts=STARTDTS+(N+round((PTS-DTS)*{tick}))/{tick}"
                 f":dts=STARTDTS+N/{tick}:duration=1/{tick}")
        run("ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", concat,
            "-i", tmp / "master.flac", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-bsf:v", clock,
            "-c:a", "aac", "-b:a", "192k", "-ar", SR, "-ac", 2, "-movflags", "+faststart", movie)
        n, w, h = probe(movie)
        if n != sum(r["decoded_frames"] for r in reports):
            raise RuntimeError("Assembly changed frame count")
        streams = json.loads(run("ffprobe", "-v", "error", "-show_entries",
                                 "stream=codec_type,codec_name,pix_fmt,duration,sample_rate,channels",
                                 "-of", "json", movie, capture_output=True, text=True).stdout)["streams"]
        kinds = {s["codec_type"]: s for s in streams}
        if (kinds["video"]["codec_name"], kinds["video"]["pix_fmt"]) != ("h264", "yuv420p") or \
                (kinds["audio"]["codec_name"], kinds["audio"]["sample_rate"], kinds["audio"]["channels"]) != \
                ("aac", str(SR), 2):
            raise RuntimeError(f"Unexpected streams {kinds}")
        if any(abs(float(kinds[k]["duration"]) - n / FPS) >= 1 / FPS for k in ("audio", "video")):
            raise RuntimeError(f"Expected {n / FPS} seconds, got {kinds}")
        level, peak = loudness(movie)
        if abs(level - LUFS) > .5 or peak > PEAK:
            raise RuntimeError(f"Loudness {level} LUFS / peak {peak} dBTP outside spec")
        output.parent.mkdir(parents=True, exist_ok=True)
        movie.replace(output)
        print(f"{output}  •  {w}×{h}, {n:,} frames, {n / FPS:.2f} s, {level:.1f} LUFS, peak {peak:.1f} dBTP",
              flush=True)
        return dict(frames=n, seconds=n / FPS, lufs=level, true_peak=peak)


def contact_sheet(movie, folder, seconds):
    """16 evenly spaced 1080p frames as a 4x4 1920x1080 sheet, plus the closing card."""
    check = folder / "check"
    check.mkdir(exist_ok=True)
    tiles = []
    for i in range(16):
        t = (i + .5) * seconds / 16
        frame = check / f"f{i:02d}.png"
        run("ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", movie, "-frames:v", 1, frame)
        tiles.append(Image.open(frame).convert("RGB").resize((480, 270), LANCZOS))
    sheet = Image.new("RGB", (1920, 1080))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (480 * (i % 4), 270 * (i // 4)))
    sheet.save(check / "contact_sheet.jpg", quality=92)
    run("ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{seconds - 1.6:.2f}", "-i", movie, "-frames:v", 1,
        check / "closing_card.png")
    print(f"Contact sheet  {check / 'contact_sheet.jpg'}", flush=True)


def main():
    chapters = {cls.CH: cls for cls in (Chapter1, Chapter2, Chapter3, Chapter4, Chapter5, Chapter6)}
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
        speech = sum(sf.info(voice_file(k, voice)).duration for ch in args.chapters for k in NARRATION[ch])
        words = sum(len(v.split()) for ch in args.chapters for v in NARRATION[ch].values())
        print(f"Speech {speech:.1f} s   {words} words   {60 * words / speech:.0f} wpm", flush=True)
        return
    fetch_photos()
    report = folder / "layout.json"
    report.unlink(missing_ok=True)
    reports = [render_chapter(chapters[ch], folder, dims, voice) for ch in args.chapters]
    total = sum(r["frame_checks"] for r in reports)
    dump(report, dict(passed=True, chapters=reports, frame_checks=total,
                      safe_x=SAFE_X, safe_y=SAFE_Y, overlaps=0, clips=0))
    print(f"PASS   {total:,} frames   0 text overlaps   0 border clips   {report}", flush=True)
    if args.stage == "all":
        complete = args.chapters == list(chapters) and args.quality == "h"
        suffix = "" if args.chapters == list(chapters) else "_acts_" + "_".join(map(str, args.chapters))
        output = OUTPUT if complete else folder / f"02_how_omnicodec_works_explainer{suffix}.mp4"
        info = assemble(folder, reports, voice, output)
        contact_sheet(output, folder, info["seconds"])
        dump(folder / "final.json", dict(output=str(output), **info, frame_checks=total))


if __name__ == "__main__":
    main()
