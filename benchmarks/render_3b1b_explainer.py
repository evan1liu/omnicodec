#!/usr/bin/env python3
"""OmniCodec • How much does a stripe cost?

    /tmp/explainer_venv/bin/python benchmarks/render_3b1b_explainer.py --stage render -q l
    /tmp/explainer_venv/bin/python benchmarks/render_3b1b_explainer.py --stage all -q h

Manim CE (Cairo), FFmpeg and edge-tts. Both sizes use the same 30 fps timeline.
The first run fetches two pinned NPS photographs and synthesizes the public
script. --voice local uses macOS speech instead. No model or dataset imports.
All outputs, including 04_how_omnicodec_works_3b1b.mp4, stay inside WORK.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path("/tmp/omnicodec_3b1b_v4")
FPS, SR = 30, 48_000
SAFE_X, SAFE_Y = 6.55, 3.55
BG, IVORY, SKY = "#0A0D14", "#F4F1EA", "#4CC9F0"
AMBER, VIOLET, CORAL = "#F5B74F", "#A78BFA", "#F27A7A"
MUTED, RULE, PANEL = "#AFB9CD", "#384257", "#192234"
GAINS = (0.60, 0.78, 1.00, 1.28, 1.65, 2.10, 2.75, 3.60)
EDGE = "en-US-AndrewMultilingualNeural"
RATE = "-4%"
TITLES = {
    1: ("Prediction", SKY),
    2: ("Two systems", VIOLET),
    3: ("Image, sound, motion", AMBER),
    4: ("Learning what matters", CORAL),
    5: ("Reading the numbers", SKY),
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


def STATS_LOADER(root=REPO):
    """One read per run. Keep reference specs, validation and file audits separate.

    live_snapshot file totals and medians are frozen aggregates from the 38
    public-stock runs logged in demo_stocks/viral_media/work/results.json
    (grouped by decoded extension, wall seconds). No source names or media.
    The reference budgets are the design brief, not measurements of those runs.
    """
    live_snapshot = {
        # files, original bytes, .omni bytes, median encode and decode seconds
        "images": (21, 69_725_629, 8_230_164, 8.6, 10.7),
        "audio": (7, 153_259_000, 3_338_042, 50.6, 79.9),
        "video": (10, 174_537_037, 38_780_953, 20.2, 8.15),
    }
    specs = {
        # Pure 2026 V4 frontier trio checkpoints.
        "images": (("omni_image_v4_dcvc",), "Image V4", 46.2, 25, "rans_bpp", "bpp"),
        "audio": (("omni_audio_v4_predictor",), "Audio V4", 99.0, 198, "real_rans_kbps", "kb/s stereo"),
        "video": (("omni_video_dcvc_uf",), "Video HT-L", 120.5, 241, "val_bpp", "bpp / frame"),
    }

    def read(path):
        if not path.exists():
            return {}
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"Invalid report {path}")
        return data

    def valid(v):
        return type(v) in (int, float) and math.isfinite(v) and v >= 0

    def median(items, key):
        return statistics.median(r[key] for r in items) if items and all(valid(r.get(key)) for r in items) else None

    def byte_pair(r):
        for a, b, scale in (("orig_bytes", "omni_bytes", 1), ("original_bytes", "omni_bytes", 1),
                            ("orig_kb", "omni_kb", 1024)):
            if all(valid(r.get(k)) and r[k] > 0 for k in (a, b)):
                return r[a] * scale, r[b] * scale
        return None

    audit = read(root / "benchmark_results/stress_audit_1000.json")
    result = {"models": {}, "audit": {}, "source": "stress_audit_1000" if audit else "live_snapshot"}
    for kind, (names, label, params, mb, field, unit) in specs.items():
        base = root / "models"
        name = next((n for n in names if (base / f"{n}.metrics.json").is_file()), names[0])
        data = read(base / f"{name}.metrics.json")
        metrics = data.get("kodak24", data.get("metrics", data))
        weights = base / f"{name}.pt"
        nbytes = data.get("checkpoint_bytes")
        if not valid(nbytes):
            nbytes = weights.stat().st_size if weights.is_file() else None
        nparams = data.get("params_m")
        if not valid(nparams) and valid(data.get("num_params")):
            nparams = data["num_params"] / 1e6
        rate = metrics.get(field)
        result["models"][kind] = dict(
            label=label, name=name if data else "pending", epoch=data.get("epoch"),
            params_m=nparams if valid(nparams) else None, checkpoint_bytes=nbytes,
            reference_m=params, reference_mb=mb, rate=rate if valid(rate) else None, unit=unit,
            quality=metrics.get("si_sdr_db" if kind == "audio" else "ssim"),
            active=metrics.get("res8_active_pct"), zoom=metrics.get("cvvdp_jod_zoom"),
            standard=metrics.get("cvvdp_jod_std"),
        )
        if not audit:
            n, original, compressed, enc, dec = live_snapshot[kind]
            errors = 0
        else:
            section = audit.get(kind, {})
            rows = section.get("items", []) if isinstance(section, dict) else section
            pairs = [(r, byte_pair(r)) for r in rows if isinstance(r, dict) and not r.get("error")]
            items = [r for r, pair in pairs if pair]
            n, errors = len(items), len(rows) - len(items)
            original = sum(pair[0] for _, pair in pairs if pair)
            compressed = sum(pair[1] for _, pair in pairs if pair)
            # The current Colab audio audit omits dec_s. Never borrow a time from a different run.
            enc, dec = median(items, "enc_s"), median(items, "dec_s")
        result["audit"][kind] = dict(
            n=n, excluded=errors, original_bytes=original, omni_bytes=compressed,
            ratio=original / compressed if compressed else None, enc_s=enc, dec_s=dec,
        )
    return result


# A cue starts only when the preceding animation AND spoken phrase have finished.
# Technical names are spelled for the voice. On-screen copy uses the exact identifiers.
NARRATION = {
    1: {
        "question": "Cover the next little square of this photograph. What color would you guess?",
        "stripe": "Blue feels safe. Move over to that spiral, though, and I want my guess back. How many bits should that surprise cost?",
        "symbols": "Imagine a network describing each patch by a number. Here, zero means the prediction was right. Plus one means a small change.",
        "ruler": "Lay the possibilities along a ruler from zero to one. Give each outcome a width equal to its probability. Zero gets half. Plus one gets an eighth.",
        "halve": "A single yes or no question picks a half. An eighth takes three halvings. That's where the logarithm comes from. It counts halvings.",
        "nest": "Suppose we see zero, then plus one. Keep the first half, and divide it in the same proportions. Now the eighth lives inside the half.",
        "prefix": "We're down to one sixteenth. The four binary digits, zero one one zero, pick out that whole interval. The two costs added.",
        "stack": "That ruler explains the price. OmniCodec pays it with an integer machine called R A N S. Watch it work with just eight slots.",
        "push": "Start at eight. Plus one owns just slot six. Eight groups of eight, plus six, gives seventy.",
        "groups": "Zero owns four slots. Divide seventy by four. That's seventeen groups, with two left over. Use slot two in group seventeen. The state only doubled, roughly one extra bit.",
        "pop": "Read the last three bits. Slot two means zero. Undo that step, and slot six means plus one. That's why we put the symbols in backwards.",
        "spill": "As the integer grows, the coder spills bits into the file. The decoder pulls them back as needed. But the two sides have to agree on every boundary.",
        "exact": "Move a boundary by one slot and the reader can get the wrong answer. Universal zero-drift R A N S locks its probability scales to a shared integer grid on the C P U.",
        "rust": "With the same symbols and exactly matching tables, the Rust coder writes identical bytes, whether the front end runs on a Mac, a Linux server, a C P U, or a G P U.",
        "choice": "We get the integers back exactly. But which details of the photograph were worth turning into integers in the first place?",
    },
    2: {
        "eight": "Put a tiny eight on a sky map. Take away just one stroke, and the eight becomes a zero. Hardly any pixels changed. The meaning did.",
        "uniform": "Use fine precision everywhere and you pay to describe tiny fluctuations in the sky. Round everything more aggressively and the middle stroke can disappear.",
        "planner": "Borrow an idea from robotics. A vision language action system can pair a planner that sees the whole scene with a fast controller that acts on its decisions.",
        "tower": "Here the planner is a frozen vision tower from Qwen Four. Its four hundred and forty seven million weights give each patch a sense of its surroundings.",
        "controller": "System One combines that context with local contrast and the image encoder's features. Its controller chooses one of eight precision levels for each sixteen by sixteen patch.",
        "step": "Think of rounding a number to the nearest tick. Turn up the gain before rounding, then divide it back out. The ticks get closer together.",
        "map": "Now the sky and the digit can use different rulers. The file carries a small index for each patch. That's enough to recover its tick spacing.",
        "parcel": "Watch what crosses to the reader. The gain map, a sketch and the base symbols, plus a mask and any fine corrections.",
        "gone": "We can switch off the entire vision tower. The decoder never loads System Two. System One can rebuild the picture from the decisions already in the file.",
    },
    3: {
        "image": "Let's open that file. Omni Image version four starts with Microsoft's C V P R twenty twenty six D C V C U F Intra backbone — forty two million weights, about twenty one megabytes in eight bit.",
        "slices": "Every sixteen pixels across and down, the encoder gives us two hundred and fifty six features. To predict their rounded values, we split them into four spatial checkerboard passes.",
        "checker": "Start with a rough sketch of the image. Read every other square, like the light squares on a chessboard. Those are our anchors.",
        "context": "Now the dark square can see a diagonal stripe coming. Its most likely value gets a wider slice. Both sides know the anchors, so both can make that prediction.",
        "prior": "The four-pass checkerboard spatial prior repeats across all four groups, then universal zero-drift Rust R A N S packs the symbols bit-exact on every chip.",
        "subtract": "Here's a second trick. The writer actually decodes the base image. Subtract it from the original. Where would you spend the next bit?",
        "detail": "A second network works on a grid with eight pixel spacing. That's four places to put a correction where we had one before.",
        "skip": "Each site has thirty two numbers. If they all round to zero, the mask says skip it. If the entire mask is empty, a single byte says we're done.",
        "add": "Otherwise, System One decodes the active values into a correction and adds it to the base. Watch the thin railings return in this illustration.",
        "open": "The training plan draws roughly eighty one thousand samples from open world images, from landscapes to web pages. Entire writing systems can be held out to test what transfers.",
        "stereo": "Now listen to a bell near the lighthouse. There's a lower note in the center, and a higher one off to one side.",
        "listen": "",
        "cancel": "Add left and right and divide by two. That's the mid. Subtract instead, and the centered note cancels out. Listen to the side alone.",
        "solo": "",
        "recover": "Add the side back for the left ear. Subtract it for the right. The stereo information survives this change of coordinates.",
        "rlfq": "In Omni Audio version six, a forty eight kilohertz native stereo M D C T splits mid and side across twenty four human Bark bands, keeping exact phase up to thirteen point five kilohertz and exact residual air above.",
        "tokens": "An encode-only Qwen Three Omni audio brain scores human masking across every time-frequency patch, allocating finer steps where ears are sensitive and shrinking masked frequencies.",
        "audio_prior": "A tiny one point nine megabyte two-D ConvNeXt viewer restorer rebuilds full-band harmonics and stereo depth, packed bit-exact by four-by-four block-skip Rust R A N S.",
        "joint": "Trained across two thousand eight hundred stereo music, speech, meeting, and soundscape clips with human-rated SongEval and MusicEval scores, it shrinks studio stereo to roughly thirty to forty five kilobits per second.",
        "video": "Now look at the lighthouse through a moving camera. When the tower slides to the right, a subtraction lights up both edges of every stripe.",
        "arrows": "Pick a point in the new frame. Where was it in the previous one? Give every point an arrow back to its source. That's motion context.",
        "warp": "Line up the old frame using that motion. Most of the stripes cancel. But a strip of sky just entered on the left. No motion vector can tell us what was outside the frame.",
        "features": "Omni Video version four builds on Microsoft's C V P R twenty twenty six D C V C U F H T L — one hundred and twenty million weights encoding eight frames together with equal paused-frame sharpness.",
        "pyramid": "Fine maps keep track of edges. Coarser maps carry the big shapes. Together they predict eight frames at once, guided during training by Qwen Four's three D vision tower.",
        "feedback": "There's a catch. If I predict from my pristine original, and you predict from your reconstruction, the gap can grow with every frame.",
        "loop": "So the encoder feeds its own reconstruction back in. The two sides now start the next eight-frame chunk with the same picture and the same temporal memory.",
        "unroll": "During training, we balance quality equally across every single frame in the chunk, eliminating paused-frame blur while preserving temporal stability.",
        "tracks": "That motion network learns from everyday real video clips. For a fresh starting frame we reuse Omni Image version four. Underneath runs Omni Audio version six.",
    },
    4: {
        "target": "Remember how little it took to change an eight into a zero? If we average the error across the whole sky, we could almost miss it.",
        "loss": "Training puts a price on bits and a price on damage. We need the second price to reflect what people actually notice.",
        "zoom": "Color Video V D P models human vision. We compare the reconstruction twice, once at a normal distance, then as if we'd zoomed in two and a half times.",
        "ratings": "What if a network invents convincing detail? Top I Q PIPAL, De Q A Score, and Visual Quality R One score reconstructions directly against human perceptual judgments.",
        "gaze": "Deep Gaze learns where people look from eye tracking. A fast head distilled onto Qwen Four gives likely points of human attention extra weight.",
        "worst": "We also score the worst five percent of patches separately. A small, costly mistake can finally compete with a whole sky of easy pixels.",
        "ears": "For sound, Meta Audiobox Aesthetics measures production quality and enjoyment, calibrated against Fraunhofer O D A Q human listening benchmarks.",
        "temporal": "In a movie, brightness can flicker or a paused frame can blur. Color Video V D P, Fine V Q, and Qwen Four watch both thirty frames per second and single paused frames.",
        "judges": "These judges shape the weights during training. At playback we can remove every one of them.",
        "dial": "After training, the image encoder still has a dial, a bit like temperature. Fifty leaves the learned decisions alone.",
        "shift": "Turn it up to eighty five. Move two rungs toward finer precision, and amplify the detail signal before rounding. A correction that used to vanish can now survive.",
        "test": "Ninety nine percent human indistinguishable is the target. To substantiate it, we'd need blinded tests with people, on unseen material, under stated viewing and listening conditions.",
        "tune": "Among settings that clear the quality target, choose the smallest files. Changing this dial needs no retraining, and the very same decoder reads every setting.",
    },
    5: {
        "models": "Let's separate three different costs. First, the weights. The image system is shared with video. The motion network is the extra part. You don't put these weights in every file.",
        "rates": "Next, the saved checkpoints. The image rate counts bits per pixel. Sound is measured per second in native forty eight kilohertz stereo. Video counts bits per frame across eight-frame chunks.",
        "files": "For whole files, add up the original sizes and divide by the total dot omni size. A ratio of two would mean keeping half the bytes.",
        "time": "Finally, how long does it take? These are median seconds per file. A clip can take longer to write than to read, or the other way around.",
        "return": "Back at the lighthouse, a patch of sky, a ringing note, and a moving stripe all give the reader clues.",
        "close": "Predict what you can. Spend the bits on the surprises that matter.",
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
                "-A", "OmniCodecExplainer/4.0 (github.com/evan1liu/omnicodec)",
                "https://upload.wikimedia.org/wikipedia/commons/" + path, "-o", tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected NPS source for {key}")
            tmp.replace(pic)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(WORK), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", MPLCONFIGDIR=str(WORK / "mpl"),
                      PATH="/Library/TeX/texbin:/opt/homebrew/bin:" + os.environ.get("PATH", ""))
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


def mathtex(s, x, y, size=48, color=IVORY, limit=12.4):
    return fit(m.MathTex(s, font_size=size, color=color), x, y, limit)


def box(x, y, w, h, color=RULE, fill=0, stroke=2):
    return m.Rectangle(width=w, height=h, color=color, stroke_width=stroke,
                       fill_color=color, fill_opacity=fill).move_to(pos(x, y))


def line(x, y, u, v, color=RULE, width=2):
    return m.Line(pos(x, y), pos(u, v), color=color, stroke_width=width)


def arrow(x, y, u, v, color=SKY):
    return m.Arrow(pos(x, y), pos(u, v), buff=0, color=color, stroke_width=3, tip_length=.13)


def dot(x, y, color=SKY, r=.067):
    return m.Dot(pos(x, y), radius=r, color=color)


def ruler(x, y, width, h=.5, probs=(.5, .25, .125, .125)):
    colors = (SKY, VIOLET, AMBER, CORAL)
    g = m.VGroup()
    left = x - width / 2
    for p, c in zip(probs, colors):
        if p == 0:
            continue
        w = width * p
        g.add(box(left + w / 2, y, w, h, c, .88, 0).set_stroke(BG, width=1.8))
        left += w
    return g


def chain(*items, lag=.18):
    return m.LaggedStart(*(m.FadeIn(obj, shift=.07 * m.UP) for obj in items), lag_ratio=lag)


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
    points = np.column_stack((np.linspace(x - w / 2, x + w / 2, len(values)),
                              y + amp * values, np.zeros(len(values))))
    return m.VMobject(stroke_color=color, stroke_width=2.8).set_points_as_corners(points)


def bell(t):
    """Original stereo bell. Shared fundamental cancels exactly in the difference."""
    low = np.sin(2 * np.pi * 330 * t) + .25 * np.sin(2 * np.pi * 662 * t)
    high = .54 * np.sin(2 * np.pi * 883 * t)
    env = (1 - np.exp(-t * 380)) * np.exp(-t * 1.85)
    return (low + high) * env, (low - .55 * high) * env


def soundtrack(key, voice):
    if key in ("listen", "solo"):
        t = np.arange(3 * SR) / SR
        left, right = bell(t % 1.5)
        if key == "solo":
            left = right = (left - right) / 2
        clip = np.column_stack([left, right])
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
        self.accent = TITLES[self.CH][1]
        self.header = m.VGroup(
            mono(f"0{self.CH}   /   {TITLES[self.CH][0].upper()}", 0, 3.22, 18, self.accent)
            .align_to(pos(-6.22, 0), m.LEFT),
            *(line(4.15 + i * .44, 3.22, 4.47 + i * .44, 3.22,
                   TITLES[i+1][1] if i < self.CH else RULE, 4) for i in range(5)),
        )

    @property
    def frame(self):
        return self.renderer.checked

    def go(self, *animations, sec=.78, **kwargs):
        self.play(*animations, run_time=sec, **kwargs)

    def show(self, *objects, sec=.68, lag=.18):
        self.go(chain(*objects, lag=lag), sec=sec)

    def until(self, frame):
        left = frame - self.frame
        if left > 0:
            self.wait((left + .01) / FPS, frozen_frame=True)

    def at(self, fraction):
        self.until(self.start + round(self.length * fraction))

    def wipe(self):
        old = [ob for ob in self.mobjects if ob is not self.header]
        if old:
            self.go(m.FadeOut(m.Group(*old)), sec=.36)
        self.clear()
        self.add(self.header)

    def cue(self, key, title=None):
        self.until(self.end)
        if title is not None:
            self.wipe()
        self.key = key
        self.start = self.frame
        self.length = math.ceil(len(soundtrack(key, self.voice)) * FPS / SR)
        self.end = self.start + self.length + 11
        self.track.append({"key": key, "frame": self.start, "speech_frames": self.length})
        if title:
            self.show(label(title, 0, 2.43, 41, font="Georgia"), sec=.55)

    def takeaway(self, text, color=IVORY, y=-2.96):
        self.show(label(text, 0, y, 29, color, 12.15))

    def finish(self, tail=1.0):
        self.until(self.end + round(tail * FPS))
        if [a["key"] for a in self.track] != list(NARRATION[self.CH]):
            raise ValueError(f"Missing or out of order narration in act {self.CH}")
        self.go(m.FadeOut(m.Group(*self.mobjects)), sec=.58)
        self.clear()

    def table(self, headings, rows, widths, colors):
        left = -sum(widths) / 2
        xs = [left + sum(widths[:i]) + w/2 for i, w in enumerate(widths)]
        self.show(*(mono(s, x, 1.4, 19, MUTED, w-.17) for s, x, w in zip(headings, xs, widths)))
        for i, (row, c) in enumerate(zip(rows, colors)):
            self.at(.12 + .17*i)
            y = .61 - i * 1.22
            self.go(m.Create(line(left, y+.53, -left, y+.53)),
                    chain(*(label(v, x, y, 26, c if j == 0 else IVORY, w-.18)
                            for j, (v, x, w) in enumerate(zip(row, xs, widths)))), sec=.6)


class Chapter1(Chapter):
    CH = 1

    def construct(self):
        self.cue("question", "")
        im = tower(-3.66, 0, 3.93)
        sample = photo().resize((480, 640), Image.Resampling.LANCZOS)
        self.show(im, label("What comes next?", 2.12, 1.55, 43, font="Georgia"),
                  mono("CAPE HATTERAS   /   NPS", -3.66, -2.98, 17), sec=1.1)
        rect = box(-3.66 + (159-240)*3.93/480, .245, .4, .10, AMBER, 0, 3)
        self.go(m.Create(rect))

        def tile(k):
            x = 139 + 8*k
            return picture(sample.crop((x-4, 286, x+4, 294)), -.32 + .94*k, .2, .87, True)

        self.go(chain(*(tile(i) for i in range(4)), box(3.44, .2, .87, .87, AMBER),
                      label("?", 3.44, .2, 35, AMBER)), sec=1.2)
        self.cue("stripe")
        # The question and the next samples occupy different rows.
        self.show(*(tile(i).shift(1.33*m.DOWN) for i in range(7)), sec=1.65, lag=.38)
        self.go(rect.animate.shift(.15*m.RIGHT), m.Create(box(5.32, -1.13, .93, .93, CORAL, 0, 3)))
        self.show(label("How many bits for that edge?", 2.42, -2.25, 29, AMBER, 6.85))
        self.cue("symbols", "Compression = Prediction")
        names = ("0", "−1", "+1", "other")
        cols = (SKY, VIOLET, AMBER, CORAL)
        ps = (.5, .25, .125, .125)
        xs = (-3.9, -1.3, 1.3, 3.9)
        bars = ruler(0, .12, 10.4, .62)
        hist = m.VGroup(*(box(x, -.9+2.35*p, 1.42, 4.7*p, c, .86, 0)
                          for x, p, c in zip(xs, ps, cols)))
        keys = m.VGroup(*(mono(n, x, -1.39, 25, c) for n, x, c in zip(names, xs, cols)))
        fractions = m.VGroup(*(mathtex(fr"\frac{{1}}{{{d}}}", x, 4.7*p-.47, 31)
                               for x, d, p in zip(xs, (2, 4, 8, 8), ps)))
        self.show(keys, mono("ILLUSTRATION   /   prediction error", 0, -2.38))
        self.at(.42)
        self.go(m.LaggedStart(*(m.GrowFromEdge(b, m.DOWN) for b in hist), lag_ratio=.28),
                m.FadeIn(fractions), sec=1.35)
        self.cue("ruler")
        self.go(m.FadeOut(fractions), m.FadeOut(keys))
        self.go(m.Transform(hist, bars), sec=1.36)
        self.show(mono("0", -5.2, -.65), mono("1", 5.2, -.65),
                  *(mono(n, b.get_x(), .94, 23, c) for n, b, c in zip(names, bars, cols)))
        self.at(.68)
        self.show(mathtex(r"p(0)=1/2", -2.6, -1.26, 38, SKY),
                  mathtex(r"p(+1)=1/8", 3.25, -1.26, 38, AMBER))
        self.cue("halve", "How many halvings?")
        for j in range(4):
            y = 1.38 - .82*j
            self.at(.16*j)
            self.go(chain(*(box(-4.9 + (k+.5)*8/(2**j), y, 8/(2**j)-.036, .48,
                                AMBER if k == 0 else RULE, .88, 0) for k in range(2**j))),
                    m.FadeIn(mono(("1", "1/2", "1/4", "1/8")[j], -5.69, y)),
                    m.FadeIn(mono(f"{j} bit" + ("" if j == 1 else "s"), 4.6, y, 24, AMBER)), sec=.73)
        self.at(.65)
        self.go(m.Write(mathtex(r"\text{ideal bits}=-\log_2 p", 0, -2.38, 52)), sec=1.26)
        self.cue("nest", "Two surprises, one interval")
        first = ruler(0, 1.27, 10.4)
        child = ruler(-2.6, -.06, 5.2)
        self.show(first, mono("0", -5.2, 1.8), mono("1", 5.2, 1.8))
        self.go(m.Create(box(-2.6, 1.27, 5.28, .59, IVORY)),
                m.FadeIn(mathtex(r"0\quad p=1/2", 3.55, .48, 35, SKY)))
        self.at(.43)
        self.go(m.TransformFromCopy(first, child), m.Create(line(-5.2, 1, -5.2, .24)),
                m.Create(line(0, 1, 0, .24)), sec=1.17)
        self.show(box(-.975, -.06, .7, .58, IVORY), mathtex(r"+1\quad p=1/8", 3.55, -.43, 35, AMBER))
        self.cue("prefix")
        self.go(m.Create(line(-1.3, -.35, -1.3, -1.26, AMBER)),
                m.Create(line(-.65, -.35, -.65, -1.26, AMBER)))
        self.show(*(box(-5.2 + (i+.5)*.65, -1.49, .614, .4, AMBER if i == 6 else RULE, .9, 0)
                    for i in range(16)), sec=1.1, lag=.1)
        self.at(.35)
        self.show(mono("0110", -.975, -2.07, 27, AMBER))
        self.at(.69)
        self.show(mathtex(r"\tfrac12\cdot\tfrac18=\tfrac1{16}\qquad 1+3=4\ \text{bits}",
                          0, -2.94, 38))
        self.cue("stack", "rANS   /   the ruler becomes a stack")
        slots = [(-4.55+1.3*i) for i in range(8)]
        palette = [SKY]*4 + [VIOLET]*2 + [AMBER, CORAL]
        self.show(ruler(0, 1.26, 10.4), sec=.86)
        self.at(.54)
        self.show(*(m.VGroup(box(x, .37, 1.23, .69, c, .16),
                             mono(str(i), x, .37, 25, c)) for i, (x, c) in enumerate(zip(slots, palette))),
                  sec=1.15)
        self.show(*(mono(n, b.get_x(), 1.8, 22, c) for b, n, c in zip(first, names, cols)))
        self.cue("push")
        self.show(mono("push", -5.33, -.97), mono("8", -3.55, -.97, 31, IVORY))
        mark = box(slots[6], .37, 1.3, .8, IVORY, 0, 3)
        self.go(m.Create(mark), m.GrowArrow(arrow(-3.03, -.97, -.86, -.97, AMBER)))
        self.show(mono("+1", -1.95, -.57, 20, AMBER), mono("70", 0, -.97, 31, AMBER))
        self.at(.56)
        self.show(mathtex(r"8\cdot8+6=70", -2.25, -2.04, 36, AMBER))
        self.cue("groups")
        self.go(m.Transform(mark, box(-2.6, .37, 5.19, .78, IVORY, 0, 3)))
        self.at(.28)
        self.show(mono("70 = 17 groups of four + 2", 0, -2.88, 21))
        self.at(.53)
        self.go(m.Transform(mark, box(slots[2], .37, 1.3, .8, IVORY, 0, 3)),
                m.GrowArrow(arrow(.83, -.97, 2.95, -.97)))
        self.show(mono("0", 1.9, -.57, 20, SKY), mono("138", 3.8, -.97, 31, SKY))
        self.show(mathtex(r"17\cdot8+2=138", 2.25, -2.04, 36, SKY))
        self.cue("pop", "Read the low three bits")
        self.show(*(m.VGroup(box(x, 1.16, 1.21, .65, c, .14),
                             mono(str(i), x, 1.16, 24, c)) for i, (x, c) in enumerate(zip(slots, palette))))
        mark = box(slots[2], 1.16, 1.28, .75, IVORY)
        self.go(m.Create(mark))
        self.show(mono("138   =   10001  010", -2.36, .05, 28, SKY),
                  mathtex(r"\longrightarrow\ 0\quad (17\cdot4+2=70)", 3.08, .05, 34))
        self.at(.41)
        self.go(mark.animate.set_x(slots[6]))
        self.show(mono(" 70   =    1000  110", -2.36, -1.06, 28, AMBER),
                  mathtex(r"\longrightarrow\ +1\quad (8\cdot1+0=8)", 3.08, -1.06, 34))
        self.takeaway("Read forward     0, +1         •         Write backward     +1, 0", SKY, -2.55)
        self.cue("spill", "How can a fixed-size state hold a whole file?")
        self.show(mono("integer state", -3.15, 1.42, 22, SKY), mono("file", 3.15, 1.42, 22, AMBER))
        word = [mono(c, -5.42+i*.42, .32, 25, SKY if i < 4 else AMBER)
                for i, c in enumerate("101110010110")]
        self.show(*word)
        self.go(*(g.animate.shift(5.42*m.RIGHT) for g in word[4:]), sec=1.16)
        self.at(.43)
        self.go(*(g.animate.shift(5.42*m.LEFT) for g in word[4:]), sec=1.16)
        self.at(.68)
        self.show(ruler(-3.1, -1.29, 5), ruler(3.1, -1.29, 5), mathtex("=", 0, -1.29, 40))
        self.takeaway("The encoder and decoder must agree on every slot.", SKY, -2.53)
        self.cue("exact", "One slot can change the message")
        self.show(ruler(0, 1.26, 10.4), ruler(0, .08, 10.4, probs=(.5, .375, 0, .125)),
                  box(3.25, .66, 1.28, 2.05, CORAL, 0, 3))
        self.at(.33)
        self.show(mono("slot 6", 3.25, -.73, 21, CORAL))
        self.at(.55)
        self.show(mono("CPU prior", -4.45, -1.57, 23, VIOLET), arrow(-3.1, -1.57, -2.2, -1.57),
                  mono("mean in 1/64 steps", 0, -1.57), arrow(2.2, -1.57, 3.1, -1.57),
                  mono("64 scales", 4.5, -1.57, 23, SKY))
        self.takeaway("0 ULP   ·   the probability tables must agree to the last bit", AMBER)
        self.cue("rust", "The same symbols and tables give the same bytes")
        self.show(mono("Mac    /    CPU", -3.19, 1.45, 24), mono("Linux    /    GPU", 3.19, 1.45, 24))
        for x in (-3.19, 3.19):
            self.show(ruler(x, .64, 4.74), mono("0   +1", x, -.15, 25, IVORY))
        self.at(.42)
        self.show(*(mono(self.hex_word, x, -1.12, 31, AMBER) for x in (-3.19, 3.19)),
                  mathtex("=", 0, -1.12, 38))
        self.show(mono("Rust  /  constriction    •    local example, 1 word including state", 0, -2.43, 20))
        self.cue("choice", "")
        self.show(tower(-3.73, 0, 4.1), label("Exact symbols.", 2.31, .77, 46, SKY, 6.8, "Georgia"))
        self.at(.45)
        self.show(label("Which details survive?", 2.31, -.42, 42, IVORY, 7.35, "Georgia"))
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
                          decoded_frames=n, passed=True, cues=scene.track)
            dump(folder / f"layout_ch{scene.CH}.json", report)
            print(f"PASS   Act {scene.CH}   {n:,} checked / {n:,} decoded   {w}×{h}", flush=True)
            return report


def assemble(folder, reports, voice, output):
    import tempfile

    samples = SR // FPS
    with tempfile.TemporaryDirectory(dir=WORK, prefix="mix-") as scratch:
        tmp = Path(scratch)
        concat = tmp / "concat.txt"
        concat.write_text("".join(f"file '{folder}/act{r['chapter']}.mp4'\n" for r in reports))
        with sf.SoundFile(tmp / "mix.flac", "w", SR, 2, subtype="PCM_16") as out:
            for report in reports:
                # Stream one phrase at a time. During the bell, nothing else is mixed in.
                cursor = 0
                for cue in report["cues"]:
                    gap = samples*cue["frame"] - cursor
                    out.write(np.zeros((gap, 2), dtype=np.float32))
                    clip = soundtrack(cue["key"], voice)
                    out.write(np.broadcast_to(clip, (len(clip), 2)).copy())
                    cursor += gap + len(clip)
                out.write(np.zeros((samples*report["decoded_frames"] - cursor, 2), dtype=np.float32))
        movie = tmp / "film.mp4"
        # Manim rounds the lengths of its many tiny MP4 fragments. Clock the
        # packets by frame number, preserving B-frame order without re-encoding.
        tick = f"(TB*{FPS})"
        clock = (f"setts=pts=STARTDTS+(N+round((PTS-DTS)*{tick}))/{tick}"
                 f":dts=STARTDTS+N/{tick}:duration=1/{tick}")
        run("ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", concat,
            "-i", tmp / "mix.flac", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-bsf:v", clock, "-c:a", "aac",
            "-b:a", "192k", "-movflags", "+faststart", movie)
        n, w, h = probe(movie)
        if n != sum(r["decoded_frames"] for r in reports):
            raise RuntimeError("Assembly changed frame count")
        streams = json.loads(run("ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration",
                                 "-of", "json", movie, capture_output=True, text=True).stdout)["streams"]
        durations = {s["codec_type"]: float(s["duration"]) for s in streams}
        if any(abs(durations[k] - n/FPS) >= 1/FPS for k in ("audio", "video")):
            raise RuntimeError(f"Expected {n/FPS} seconds, got {durations}")
        movie.replace(output)
        print(f"{output}  •  {w}×{h}, {n:,} frames, {n/FPS:.2f} s", flush=True)


def digit(x, y, pitch=.38):
    """Original 5 by 8 pixel teaching diagram, with the decisive stroke isolated."""
    cells, stroke = m.VGroup(), m.VGroup()
    for i in range(8):
        for j in range(5):
            middle = i == 3 and j in (1, 2, 3)
            ink = i in (0, 7) or j in (0, 4)
            c = AMBER if middle else (IVORY if ink else PANEL)
            (stroke if middle else cells).add(
                box(x+(j-2)*pitch, y+(3.5-i)*pitch, pitch*.94, pitch*.94, c, 1, 0))
    return cells, stroke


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


def tick_line(x, y, gain, color):
    return m.VGroup(line(x-3.5, y, x+3.5, y, MUTED),
                    *(line(x+1.9*i/gain, y-.15, x+1.9*i/gain, y+.15, color, 3)
                      for i in range(-math.floor(3.5*gain/1.9), math.floor(3.5*gain/1.9)+1)))


class Chapter2(Chapter):
    CH = 2

    def construct(self):
        self.cue("eight", "Three pixels can change the answer")
        sky = photo().crop((100, 650, 756, 1306))
        sky_im = picture(sky, -3.35, -.05, 3.78)
        glyph, bar = digit(2.95, -.05, .43)
        self.show(sky_im, glyph, bar, mono("sky", -3.35, -2.43), mono("8 pixels tall", 2.95, -2.43))
        self.at(.38)
        self.go(m.Indicate(bar, color=CORAL, scale_factor=1.08))
        self.go(m.FadeOut(bar))
        self.at(.8)
        self.show(bar)
        self.cue("uniform")
        sky_grid = m.VGroup(*(line(-5.24+.27*i, -1.94, -5.24+.27*i, 1.84, SKY, 1) for i in range(15)),
                            *(line(-5.24, -1.94+.27*i, -1.46, -1.94+.27*i, SKY, 1) for i in range(15)))
        self.go(m.Create(sky_grid), sec=1.35)
        self.show(mono("fine everywhere", -3.35, -3.08, 22, AMBER))
        self.at(.56)
        self.go(m.FadeOut(sky_grid), m.FadeOut(bar))
        self.show(mono("coarse everywhere", 2.95, -3.08, 22, CORAL))
        self.cue("planner", "Seeing the scene and acting on it")
        planner = network(-3.45, .26, (4, 6, 8, 6, 4))
        action = network(3.45, .26, (3, 4, 2), SKY)
        self.go(m.Create(planner), sec=1.45)
        self.show(label("System 2", -3.45, -1.6, 35, VIOLET), mono("scene context", -3.45, -2.2))
        self.at(.52)
        self.go(m.GrowArrow(arrow(-1.67, .25, 2.18, .25)), m.Create(action), sec=1.16)
        self.show(label("System 1", 3.45, -1.6, 35, SKY), mono("local decisions", 3.45, -2.2))
        self.takeaway("Inspired by vision–language–action models in robotics", MUTED, -3.02)
        self.cue("tower", "System 2 sees beyond the patch")
        im = tower(-4.18, -.32, 3.48)
        net = network(-.21, -.21, (4, 6, 7, 5), VIOLET)
        self.show(im, arrow(-2.26, -.24, -1.49, -.24), net, sec=1.45)
        self.show(label("Qwen4 Vision Tower", -.1, 1.52, 31, VIOLET, 4.3), mono("446.6M  /  frozen", -.18, -1.92, 20))
        features = m.VGroup(*(box(3.68+(j-3.5)*.39, -.16+(4.5-i)*.39, .35, .35, VIOLET,
                                  .22+.7*math.exp(-((j-3.3)/1.55)**2), 0)
                              for i in range(10) for j in range(8)))
        self.at(.58)
        self.go(m.GrowArrow(arrow(1.16, -.24, 1.88, -.24)), chain(*features, lag=.017), sec=1.4)
        self.show(mono("context grid", 3.68, -2.42, 20))
        self.takeaway("The vision tower runs only while encoding.", AMBER, -3.08)
        self.cue("controller", "SpatialImportanceController")
        inputs = ("Vision context", "Local contrast", "Base features")
        for j, (text, c) in enumerate(zip(inputs, (VIOLET, AMBER, SKY))):
            y = 1.21 - 1.05*j
            self.show(label(text, -4.41, y, 28, c, 3.35), arrow(-2.69, y, -1.5, .16+.33*(1-j), c), sec=.58)
        self.go(m.Create(network(-.29, .16, color=SKY)), sec=.93)
        self.show(arrow(1.07, .16, 2.02, .16), box(3.93, .16, 1.84, 1.84, SKY, .12),
                  mono("16 × 16", 3.93, .16, 22, IVORY))
        self.at(.57)
        self.show(*(m.VGroup(box(-4.9+1.4*i, -1.88, 1.28, .15+.45*g/3.6,
                                 AMBER if i == 2 else SKY, .75, 0),
                             mono(f"{g:.2f}×", -4.9+1.4*i, -2.65, 20, AMBER if i == 2 else IVORY))
                    for i, g in enumerate(GAINS)), sec=1.56, lag=.16)
        self.cue("step", "Gain changes the spacing of the ticks")
        # Residual 0.42 rounds to 0 at gain 1 and to 2/3.60 at gain 3.60.
        x0, v = -.52, .42
        for i, (g, c) in enumerate(((1., SKY), (3.6, AMBER))):
            y = 1.02 - 1.9*i
            self.at(i*.44)
            nearest = round(g*v)/g
            a, b = x0 + v*1.9, x0 + nearest*1.9
            marker = dot(a, y+.34, IVORY, .09)
            self.show(tick_line(x0, y, g, c), mono(f"{g:.2f}×", -5.24, y, 23, c),
                      marker, mono("0.42", a, y+.72, 19, IVORY))
            self.go(marker.animate.move_to(pos(b, y)), m.Create(line(a, y+.34, b, y, c)))
            self.show(mono(f"→ {nearest:.3f}", 4.6, y, 24, c))
        self.at(.78)
        self.show(mathtex(r"\widehat r=\frac{\operatorname{round}(g\,r)}g\qquad\text{step}=1/g", 0, -2.44, 43))
        self.cue("map", "The decisions fit on a map")
        self.show(picture(sky, -3.45, -.05, 3.42), *digit(3.45, -.05))
        self.at(.39)
        for x, ix, c in ((-3.45, 0, SKY), (3.45, 7, AMBER)):
            self.show(box(x, -.05, 3.55, 3.55, c), mono(f"index {ix}    →    {GAINS[ix]:.2f}×", x, -2.23, 24, c))
        self.takeaway("Illustrative choices   ·   the reader shares the eight gains", MUTED, -3.03)
        self.cue("parcel", "What actually crosses the wire?")
        guide = m.Group(network(-4.22, .54, (4, 6, 5, 3)), label("System 2", -4.22, 1.76, 28, VIOLET),
                        arrow(-4.22, -.35, -4.22, -.96, VIOLET))
        writer = m.Group(label("System 1", -4.22, -1.43, 30, SKY),
                         mono("encode", -4.22, -2.06), arrow(-3.08, -1.43, -1.69, -1.43))
        reader = m.Group(network(4.22, -.2, color=SKY), label("System 1", 4.22, -1.43, 30, SKY),
                         mono("decode", 4.22, -2.06), arrow(1.69, -1.43, 3.08, -1.43))
        self.show(guide, writer, reader, sec=1.35)
        self.at(.27)
        parts = [m.VGroup(box(0, 1.21-i*.74, 2.8, .64, c, .14), mono(n, 0, 1.21-i*.74, 20, c))
                 for i, (n, c) in enumerate(zip(("gains", "sketch", "base", "mask", "detail"),
                                                 (AMBER, SKY, SKY, CORAL, CORAL)))]
        parts.append(mono(".omni", 0, -2.4, 23, IVORY))
        self.show(*parts, sec=3.05, lag=.63)
        self.cue("gone")
        self.go(m.FadeOut(guide), m.FadeOut(writer), sec=1.18)
        self.go(*(part.animate.shift(3.65*m.LEFT) for part in parts), sec=1.1)
        self.show(label("0", .39, .76, 94, AMBER), mono("vision weights", .39, -.35, 19),
                  mono("loaded", .39, -.79, 19))
        self.at(.56)
        self.takeaway("The decoder never loads System 2.", SKY)
        self.finish()


def railings():
    # A transparent teaching model. Never substitute its pixels for a codec measurement.
    original = photo().crop((904, 104, 1384, 404))
    base = original.filter(ImageFilter.GaussianBlur(4.5))
    delta = np.asarray(original, float) - np.asarray(base, float)
    return original, base, delta


def magnitude(delta, gain=3):
    v = np.clip(np.abs(delta).mean(axis=2, keepdims=True)*gain/255, 0., 1.)
    return (np.array([10, 13, 20]) + v * np.array([235, 170, 59])).astype(np.uint8)


def movie_data():
    """Two windows on a real photo, with analytically known backward flow."""
    pano = np.array(photo().resize((1224, 1632), Image.Resampling.LANCZOS))[524:860, 226:950]
    a, b = pano[:, 84:], pano[:, :-84]
    pred = a[:, np.maximum(0, np.arange(a.shape[1])-84)]
    return pano, a, b, pred


def schedule(q, t):
    """Causal multi-depth token prediction order visualized across codebook layers."""
    if q == 0:
        return next(k for k, step in enumerate((16, 8, 4, 2, 1)) if t % step == 0)
    return (5 if q < 3 else 7 if q < 8 else 9) + t % 2


class Chapter3(Chapter):
    CH = 3

    def construct(self):
        self.images()
        self.audio()
        self.video()
        self.finish()

    def images(self):
        self.cue("image", "OmniImage-V4")
        self.show(tower(-4.57, -.17, 3.18))
        self.go(m.Create(network(-.4, -.07, (7, 6, 4, 3), SKY)), m.GrowArrow(arrow(-2.76, 0, -1.65, 0)))
        self.show(label("DCVC-UF-Intra", -.47, -1.89, 27, SKY), mono("CVPR 2026  ·  42.2M", -.47, -2.48, 19))
        self.at(.63)
        maps = m.Group()
        # Simple pedagogical feature views, explicitly identified on screen.
        luma = np.asarray(photo().resize((28, 38)).convert("L"), dtype=float)
        for j, v in enumerate((luma, abs(np.gradient(luma, axis=0))*3, abs(np.gradient(luma, axis=1))*3)):
            rgb = np.clip(np.array([15, 23, 40]) + v[..., None]*np.array([.24, .69, .82]), 0, 255)
            maps.add(picture(rgb, 3.32+j*.58, .25-.29*j, 2.27, True))
        self.show(arrow(1.1, 0, 1.91, 0), *maps, mono("feature illustration", 3.82, -2.37, 19), sec=1.28)
        self.cue("slices", "256 channels at each grid point")
        self.show(mono("16 × 16 pixels", -4.47, 1.42), box(-4.47, .24, 1.61, 1.61, SKY, .16),
                  arrow(-3.28, .24, -2.15, .24))
        counts = (64, 64, 64, 64)
        x, stacks = -1.77, []
        for i, n in enumerate(counts):
            w = n*.030
            stacks.append(m.VGroup(*(line(x+k*.030, -.58, x+k*.030, 1.08, SKY if i%2 else VIOLET, 1.9)
                                     for k in range(n)), mono(str(n), x+w/2, -1.1, 22, IVORY)))
            x += w+.18
        self.at(.32)
        self.go(chain(*stacks, lag=.42), sec=2.26)
        self.at(.7)
        self.takeaway("Four spatial passes   ·   each uses all earlier decoded anchors", SKY, -2.43)

        self.cue("checker", "What can the decoder already see?")
        cells, anchors, missing, near = m.VGroup(), m.VGroup(), m.VGroup(), m.VGroup()
        for i in range(7):
            for j in range(7):
                x, y = -3.37+(j-3)*.59, -.29+(3-i)*.59
                cells.add(box(x, y, .545, .545, RULE, .23, 1))
                c = IVORY if 5 <= i+j <= 7 else SKY
                square = box(x, y, .51, .51, c, .93 if c == IVORY else .33, 0)
                (anchors if (i+j)%2 == 0 else missing).add(square)
                if abs(i-3)+abs(j-2) == 1:
                    near.add(box(x, y, .56, .56, AMBER, 0, 3))
        self.show(cells, label("A   /   decode anchors", 2.87, 1.27, 30, SKY))
        self.at(.35)
        self.go(chain(*anchors, lag=.08), sec=1.8)
        self.show(mono("sketch + earlier groups", 2.89, .59, 21))
        self.cue("context")
        mark = box(-3.96, -.29, .53, .53, CORAL, .51, 3)
        self.go(m.Create(near), m.Create(mark), sec=1.02)
        self.show(label("B   /   use the neighbors", 2.87, -.37, 30, AMBER))
        prior = ruler(2.88, -1.27, 5.16, probs=(.4, .25, .125, .225))
        self.show(prior)
        self.at(.43)
        self.go(m.Transform(prior, ruler(2.88, -1.27, 5.16, probs=(.12, .1, .7, .08))),
                m.FadeOut(mark), chain(*missing, lag=.06), sec=1.47)
        self.show(mono("illustrative probabilities", 2.88, -1.93, 18))
        self.takeaway("A more likely symbol takes fewer bits.", AMBER)
        self.cue("prior", "4-pass checkerboard + zero-drift rANS")
        for j, n in enumerate(counts):
            x = (j-1.5)*2.85
            self.at(.14*j)
            even, odd = m.VGroup(), m.VGroup()
            for i in range(16):
                row, col = divmod(i, 4)
                anchor = (row+col)%2 == 0
                (even if anchor else odd).add(box(x+(col-1.5)*.42, .23+(1.5-row)*.42,
                                                   .39, .39, SKY if anchor else VIOLET, .85, 0))
            self.show(even, odd, mono(f"{n} ch", x, -1.25), sec=.9, lag=.55)
        self.takeaway("4-pass checkerboard   ·   Universal Zero-Drift Rust rANS", SKY, -2.47)

        original, base, delta = railings()
        self.cue("subtract", "What did the base leave out?")
        w = 480/135
        for j, (data, name) in enumerate(zip((original, base, magnitude(delta)),
                                             ("Original", "Illustrative base", "Absolute error ×3"))):
            x = (j-1)*4.35
            self.at(.25*j)
            if j:
                self.show(mathtex(("-", r"\to")[j-1], x-2.175, .17, 39), sec=.3)
            self.show(picture(data, x, .17, w), mono(name, x, -1.46, 21, AMBER if j == 2 else IVORY, 3.93))
        self.takeaway("Lighthouse crop   ·   1:1 at 1080p   ·   illustrative blur", MUTED, -2.53)
        self.cue("detail", "Sparse8xDetailResidual")
        error = picture(magnitude(delta[65:145, 176:304]), -3.29, -.03, 5.76, True)
        grid = m.VGroup(*(box(-3.29+(j-3.5)*.72, -.03+(2-i)*.72, .72, .72, MUTED, 0, 1)
                          for i in range(5) for j in range(8)))
        self.show(error, grid, box(-3.65, -.03, .72, .72, AMBER, 0, 4))
        self.at(.27)
        area = box(3.15, -.03, 2.82, 2.82, SKY, .07, 3)
        self.go(m.TransformFromCopy(grid[19], area), m.Create(line(-3.29, .33, 1.74, 1.38, AMBER)),
                m.Create(line(-3.29, -.39, 1.74, -1.44, AMBER)))
        self.at(.57)
        self.go(m.Create(line(3.15, -1.44, 3.15, 1.38, SKY)), m.Create(line(1.74, -.03, 4.56, -.03, SKY)))
        self.show(*(dot(3.15+u*.705, -.03+v*.705, AMBER, .104) for u in (-1, 1) for v in (-1, 1)))
        self.show(mono("16 px stride", -3.29, -2.35, 22), mono("8 px stride", 3.15, -2.35, 22, SKY))
        self.cue("skip", "Only active sites send values")
        for i, active in enumerate((False, True)):
            y = 1.09 - 1.53*i
            self.at(.29*i)
            self.show(*(box(-5.8+.236*k, y, .19, .53, AMBER if active and k in {3, 8, 21} else RULE,
                            .97, 0) for k in range(32)), sec=.89, lag=.03)
            self.show(arrow(1.94, y, 2.64, y), mono("1   send 32" if active else "0   skip", 4.33, y, 24,
                                                    AMBER if active else MUTED))
        self.at(.67)
        self.show(mono("all sites zero", -3.12, -2.07), arrow(-1.3, -2.07, -.41, -2.07),
                  label("1 mask byte  +  0 detail bytes", 2.64, -2.07, 29, SKY, 5.4))
        self.cue("add", "Reconstruction = base + correction")
        self.show(picture(base, -4.35, .05, w), mathtex("+", -2.18, .05),
                  picture(magnitude(delta), 0, .05, w), mathtex("=", 2.18, .05))
        corrected = picture(base, 4.35, .05, w)
        self.show(corrected, mono("base", -4.35, -1.64), mono("correction |Δ| ×3", 0, -1.64, 20, AMBER),
                  mono("sum", 4.35, -1.64, 22, SKY))
        self.at(.5)

        def reveal(obj, a):
            n = round(a*480)
            obj.pixel_array[:, :n, :3] = np.asarray(original)[:, :n]

        self.go(m.UpdateFromAlphaFunc(corrected, reveal), sec=1.78)
        self.takeaway("Illustration with the full error   ·   the codec learns a sparse approximation", MUTED, -2.65)
        self.cue("open", "Learning across the open world")
        self.show(label("≈ 81,000", 0, .98, 66, SKY), mono("planned image samples", 0, .02))
        self.at(.4)
        self.show(*(label(n, x, -1.21, 30, IVORY) for x, n in zip((-4.55, -1.51, 1.51, 4.55),
                                                                  ("DIV2K", "Flickr2K", "COCO", "FineVision"))),
                  sec=1.3)
        self.takeaway("Unseen scripts stay in the zero-shot evaluation.", AMBER, -2.55)

    def audio(self):
        self.cue("stereo", "OmniAudio-V4   /   native 48 kHz stereo")
        t = np.linspace(.009, .023, 512)
        left, right = bell(t)
        mid, side = (left+right)/2, (left-right)/2
        for i, (name, wave, c) in enumerate((("L", left, SKY), ("R", right, AMBER))):
            y = 1.01-1.93*i
            self.go(m.Create(signal(.41, y, 10.55, .46, wave, c)), m.FadeIn(mono(name, -5.6, y, 27, c)), sec=1.18)
        self.takeaway("Original stereo example   ·   330 Hz center   +   883 Hz off center", MUTED, -2.54)
        self.cue("listen", "")
        self.playhead()
        self.cue("cancel", "Mid / side stereo")
        traces = []
        for i, (expr, wave, c) in enumerate(((r"M=(L+R)/2", mid, IVORY), (r"S=(L-R)/2", side, AMBER))):
            y = 1.01-1.93*i
            self.at(.38*i)
            trace = signal(1.93, y, 7.72, .61, wave, c)
            traces.append(trace)
            self.go(m.Write(mathtex(expr, -4.06, y, 37, c)), m.Create(trace), sec=1.13)
        self.at(.68)
        self.takeaway("Shared sounds cancel in the side channel.", AMBER, -2.54)
        self.cue("solo", "")
        self.playhead(True)
        self.cue("recover", "Recovering the stereo pair")
        for i, (expr, a, b, c) in enumerate(((r"L=M+S", mid, left, SKY), (r"R=M-S", mid, right, AMBER))):
            y = 1.01-1.93*i
            self.at(.34*i)
            trace = signal(1.93, y, 7.72, .46, a, IVORY)
            self.show(mathtex(expr, -4.06, y, 45, c), trace)
            self.go(m.Transform(trace, signal(1.93, y, 7.72, .46, b, c)))
        self.takeaway("OmniAudio-V6.3   ·   native 48 kHz true stereo zero-noise psychoacoustic MDCT", MUTED, -2.54)
        self.cue("rlfq", "48 kHz Mid/Side MDCT   /   24 Human Bark Bands")
        point = pos(-2.35, 1.02)
        self.show(dot(*point[:2], IVORY, .1), mono("target", -2.35, 1.54, 21, IVORY))
        self.at(.3)
        origin = pos(-5.57, -1.74)
        candidates = [pos(-4.38, .95), pos(-3.37, .81), pos(-.64, 1.1), pos(-1.76, -.65), pos(-4.31, -1.2)]
        self.show(*(dot(*p[:2], VIOLET, .09) for p in candidates),
                  line(*origin[:2], *point[:2], MUTED), mono("one entry per book", 3.03, 1.15))
        self.at(.54)
        self.go(m.GrowArrow(arrow(*origin[:2], *candidates[1][:2])), m.FadeIn(label("1   coarse match", 3.03, .31, 30, SKY)))
        self.at(.76)
        self.go(m.GrowArrow(arrow(*candidates[1][:2], *point[:2], AMBER)),
                m.FadeIn(label("2   encode the error", 3.03, -.59, 30, AMBER)))
        self.takeaway("Exact phase 0–13.5 kHz   +   exact Bark residual air 13.5–24 kHz", VIOLET, -2.64)
        self.cue("tokens", "Encode-only Qwen3-Omni psychoacoustic masking")
        stages = [m.VGroup() for _ in range(11)]
        outlines = m.VGroup()
        for q in range(9):
            for t in range(17):
                x, y = -2.88+(t-8)*.37, -.19+(q-4)*.37
                outlines.add(box(x, y, .317, .317, RULE, .26, 1))
                s = schedule(q, t)
                stages[s].add(box(x, y, .308, .308, SKY if q == 0 else VIOLET if q < 3 else AMBER,
                                  .5 + .43*((q*17+t*7)%11)/10, 0))
        self.show(outlines, mono("time-frequency 4×4 blocks  →", -2.88, -2.41, 20), label("V6.2 design", 3.32, 1.35, 32, SKY),
                  mono("24 Bark bands · 48 kHz stereo", 3.32, .66))
        focus = box(-2.88, -.19, .4, 3.41, IVORY, 0, 2)
        self.go(m.Create(focus))
        self.at(.45)
        self.go(m.FadeOut(focus))
        self.show(*stages[:5], sec=2.38, lag=.65)
        self.cue("audio_prior")
        self.show(label("1.88M 2D ConvNeXt Restorer", 3.32, -.35, 29, VIOLET, 5.22),
                  mono("System 2: Qwen3-Omni (encode only)", 3.32, -1.03))
        self.at(.23)
        self.show(*stages[5:], sec=3.14, lag=.62)
        self.at(.67)
        self.show(ruler(3.32, -2.04, 4.9, .38), mathtex(r"-\log_2 p", 3.32, -2.84, 35, SKY))
        self.cue("joint", "Perceptual masking + neural restoration")
        for i, (text, c) in enumerate(zip(("MDCT+Bark", "Qwen3 S2", "2D U-Net"), (VIOLET, AMBER, SKY))):
            x = 3.95*(i-1)
            self.show(label(text, x, 1.22, 32, c), sec=.44)
            if i < 2:
                self.go(m.GrowArrow(arrow(x+1.39, 1.22, x+2.52, 1.22)), sec=.29)
        self.show(arrow(0, .8, 0, .25, AMBER), label("4×4 Block-Skip Rust rANS", 0, -.15, 30))
        self.at(.5)
        self.show(label("Native 48 kHz stereo   ·   ~25–45 kbps coded", 0, -1.53, 30, SKY))
        self.takeaway("SongEval   /   MusicEval   /   MUSDB18-HQ   /   Jamendo   /   LibriSpeech   /   AudioSet", MUTED, -2.58)

    def playhead(self, solo=False):
        # One column per 2.5 ms of actual PCM. Both strikes use the same envelope.
        pcm = soundtrack(self.key, self.voice)[:int(SR*1.5)]
        self.add(label("Side alone" if solo else "Stereo bell", 0, 2.43, 41, font="Georgia"))
        for i in range(1 if solo else 2):
            peaks = np.abs(pcm[:, i]).reshape(600, -1).max(axis=1)
            y = 0 if solo else .84-i*1.88
            c = AMBER if solo or i else SKY
            xs = np.linspace(-4.87, 5.68, len(peaks))
            points = [pos(x, y+sign*2.12*a) for sign in (1, -1)
                      for x, a in zip(xs[::sign], peaks[::sign])]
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


    def video(self):
        pano, before, after, warped = movie_data()
        self.cue("video", "OmniVideo-V4   /   DCVC-UF HT-L")
        moving = picture(before, 0, -.36, 8.64)
        self.show(moving, mono("Controlled pan   ·   84 pixels", 0, -3.03, 20))

        def pan(obj, alpha):
            offset = round(84*(1-alpha))
            obj.pixel_array[:, :, :3] = pano[:, offset:offset+640]

        self.go(m.UpdateFromAlphaFunc(moving, pan), sec=2.44)
        self.at(.47)
        self.wipe()
        self.show(label("Subtract the frames", 0, 2.43, 41, font="Georgia"))
        for k, (arr, name) in enumerate(((after, "New frame"), (before, "Previous"), (
                magnitude(after.astype(float)-before), "Difference ×3"))):
            x = (k-1)*4.28
            self.show(picture(arr, x, .01, 3.69), mono(name, x, -1.45, 21),
                      *([mathtex("-" if k == 1 else "=", x-2.14, .01, 38)] if k else []))
        self.takeaway("One moving edge leaves two traces.", AMBER, -2.59)
        self.cue("arrows", "Optical flow points back in time")
        self.show(picture(after, 0, -.3, 8.4))
        # A backward vector gives a source coordinate, not the direction of playback.
        dx = -84*8.4/640
        field = []
        for y in (1.21, .45, -.31, -1.07, -1.83):
            for x in (-2.82, -1.26, .3, 1.86, 3.42):
                field.append(m.VGroup(dot(x, y, AMBER, .045), arrow(x, y, x+dx, y, AMBER)))
        self.go(m.Create(field[12]))
        self.at(.47)
        self.go(chain(*(a for i, a in enumerate(field) if i != 12), lag=.1), sec=1.65)
        self.show(mono("Known motion in the pan    •    source x = current x − 84", 0, -3.04, 20))
        self.cue("warp", "Which pixels can motion explain?")
        a = picture(before, -3.12, .31, 5.84)
        b = picture(magnitude(after.astype(float)-before), 3.12, .31, 5.84)
        self.show(a, b, mono("Warped prediction", -3.12, -1.72, 21),
                  mono("Remaining error ×3", 3.12, -1.72, 21, AMBER))

        def align(_obj, alpha):
            shift = round(84*alpha)
            pred = before[:, np.maximum(0, np.arange(640)-shift)]
            a.pixel_array[:, :, :3] = pred
            b.pixel_array[:, :, :3] = magnitude(after.astype(float)-pred)

        # Updating the pair as one moving group keeps both outside Cairo's static cache.
        self.go(m.UpdateFromAlphaFunc(m.Group(a, b), align), sec=2.1)
        self.at(.5)
        self.go(m.Create(box(3.12-2.92+42*5.84/640, .31, 84*5.84/640, 5.84*336/640, CORAL, 0, 3)))
        self.takeaway("Newly revealed sky needs new information.", CORAL, -2.68)
        self.cue("features", "8-frame joint spatiotemporal chunks")
        self.show(label("DCVC-UF HT-L (CVPR 2026)", 0, 1.29, 32, VIOLET),
                  mono("120.5M weights   ·   Equal Paused-Frame Fix + Qwen4 3D", 0, .66, 20))
        thumb = picture(before, -4.47, -.71, 3.25)
        output = picture(warped, 4.47, -.71, 3.25)
        self.show(thumb, arrow(-2.62, -.71, -1.71, -.71), network(0, -.71, (4, 3, 2, 3, 4), SKY))
        self.at(.58)
        self.show(arrow(1.71, -.71, 2.62, -.71), output)
        self.show(*(mono(n, x, -2.12, 20, c) for n, x, c in
                    (("reference", -4.47, IVORY), ("coded flow", 0, SKY), ("warp", 4.47, AMBER))))
        self.takeaway("Both sides use the decoded motion.", IVORY, -2.99)
        self.cue("pyramid", "One prediction at several scales")
        # Edge energy at several resolutions illustrates context, not neural activations.
        gray = np.asarray(Image.fromarray(warped).convert("L"), float)
        feat = np.clip(np.abs(np.gradient(gray, axis=1))*7 + .24*gray, 0, 255)
        for j, scale in enumerate((1, 2, 4, 16)):
            x = -4.67 + 3.11*j
            small = Image.fromarray(feat.astype(np.uint8)).resize((640//scale, 336//scale))
            rgb = np.array([12, 17, 29]) + np.asarray(small)[..., None]*np.array([.23, .69, .82])
            self.at(j*.115)
            self.show(picture(rgb, x, .68, 2.86, True), mono(f"1 / {scale}" if j else "full", x, -.54, 20))
        self.at(.51)
        self.show(mono("Illustrative feature maps", 0, -1.18, 18, MUTED))
        self.go(m.GrowFromEdge(ruler(0, -2, 6.3, .41), m.LEFT))
        self.takeaway("Code the motion and the remaining surprise.", SKY, -2.92)
        self.cue("feedback", "When predictions drift apart")
        self.show(mono("encoder", -5.22, 1.26, 20, IVORY), mono("decoder", -5.22, -1.33, 20, SKY))
        # A simple biased predictor, illustrated in the positions of successive markers.
        for j in range(7):
            x = -3.72+j*1.51
            y = 1.26-.385*j
            self.at(.09*j)
            self.show(dot(x, 1.26, IVORY, .098), dot(x, y, SKY, .069),
                      *( [line(x-1.51, 1.26, x, 1.26, MUTED), line(x-1.51, y+.385, x, y, SKY)]
                         if j else [] ), sec=.52)
        self.go(m.Create(line(5.7, 1.26, 5.7, -1.05, CORAL, 4)))
        self.takeaway("Illustration   ·   a small mismatch can accumulate", CORAL, -2.47)
        self.cue("loop", "Start from the same reconstruction")
        self.show(picture(before, -4.31, .28, 3.5), mono("decoded reference", -4.31, -1.05, 19),
                  arrow(-2.26, .28, -1.46, .28), network(0, .28, color=SKY), mono("predict + correct", 0, -1.05, 19))
        self.at(.28)
        self.show(arrow(1.46, .28, 2.26, .28), picture(after, 4.31, .28, 3.5),
                  mono("reconstruction", 4.31, -1.05, 19))
        self.at(.52)
        self.go(m.Create(line(4.31, -1.46, 4.31, -2.04, AMBER)),
                m.GrowArrow(arrow(4.31, -2.04, -4.31, -2.04, AMBER)), sec=.95)
        self.go(m.GrowArrow(arrow(-4.31, -2.04, -4.31, -1.46, AMBER)))
        self.takeaway("Feed back pixels and learned features.", AMBER)
        self.cue("unroll", "Learning from a chain of predictions")
        for j, n in enumerate((3, 4, 7)):
            self.at(.19*j)
            y = 1.25-1.37*j
            self.show(mono(f"{n} frames", -5.13, y, 22, (SKY, AMBER, VIOLET)[j]),
                      *(picture(pano[:, 84-14*i:724-14*i], -3.24+i*1.46, y, 1.32) for i in range(n)),
                      sec=1.26, lag=.38)
        self.at(.72)
        self.go(m.GrowArrow(arrow(5.54, -2.26, -3.24, -2.26, CORAL)), sec=1.13)
        self.takeaway("Backpropagation through time", CORAL)
        self.cue("tracks", "The three streams meet")
        self.show(mono("Open-Sora Pexels   /   Pexels-Videos   /   Vimeo-90k", 0, 1.55, 22, VIOLET))
        self.at(.22)
        self.show(*(picture(pano[:, 84-14*i:724-14*i], -4.92+i*1.64, .29, 1.49) for i in range(7)), sec=1.1)
        self.show(box(-4.92, .29, 1.58, .89, SKY, 0, 3), mono("image", -4.92, -.67, 20, SKY),
                  mono("motion + corrections", .85, -.67, 20, VIOLET))
        self.at(.67)
        vals = np.sin(np.linspace(0, 138, 550))*np.exp(-(np.linspace(0, 9, 550)%3))
        self.go(m.Create(signal(0, -1.65, 11.25, .49, vals, AMBER)), sec=1.21)
        self.takeaway("Shared image keyframes   +   motion   +   audio", AMBER, -2.7)


class Chapter4(Chapter):
    CH = 4

    def construct(self):
        self.cue("target", "Would an average catch this?")
        self.show(*digit(-3.02, -.15), digit(3.02, -.15)[0])
        self.go(m.GrowArrow(arrow(-1.35, -.15, 1.35, -.15, CORAL)))
        self.at(.48)
        self.show(mathtex(r"\frac{3}{1920\,\times\,1080}\approx 0.000145\%", 0, -2.62, 40, AMBER))
        self.cue("loss", "What should training minimize?")
        self.go(m.Write(mathtex(r"\mathcal{L}=D+\lambda R", 0, 1.06, 68)), sec=1.34)
        self.show(ruler(3.05, -.36, 4.3), mono("R   /   estimated bits", 3.05, -1.27, 21, AMBER))
        self.at(.4)
        self.show(picture(magnitude(railings()[2]), -3.05, -.36, 2.58),
                  mono("D   /   perceptual damage", -3.05, -1.62, 21, CORAL))
        self.takeaway("A smaller file helps only if the damage stays hard to notice.", IVORY, -2.85)
        self.cue("zoom", "ColorVideoVDP   /   two viewing distances")
        original = railings()[0]
        normal = picture(original, -3.18, .15, 5.4)
        focus = box(-3.18, .15, 5.4/2.5, 3.375/2.5, AMBER, 0, 3)
        self.show(normal, mono("normal   ·   ≈60 px / degree", -3.18, -2.01, 20))
        self.go(m.Create(focus))
        self.at(.48)
        self.go(m.Create(line(-2.1, .825, .48, 1.8375, AMBER)),
                m.Create(line(-2.1, -.525, .48, -1.5375, AMBER)))
        self.show(picture(original.crop((144, 90, 336, 210)), 3.18, .15, 5.4, True),
                  mono("2.5×   ·   24 px / degree", 3.18, -2.01, 20, AMBER))
        self.takeaway("The same error occupies more of your field of view.", MUTED, -2.91)
        self.cue("ratings", "Would a person prefer this reconstruction?")
        original, base, delta = railings()
        self.show(picture(original, -3.11, .72, 3.22), picture(base, 3.11, .72, 3.22),
                  mono("reference", -3.11, -.65, 20), mono("illustrative blur", 3.11, -.65, 20))
        self.at(.33)
        self.go(m.GrowArrow(arrow(-2.81, -.99, -1.91, -1.53)),
                m.GrowArrow(arrow(2.81, -.99, 1.91, -1.53)))
        self.show(label("TOPIQ-FR-PIPAL  /  DeQA-Score  /  VisualQuality-R1", 0, -1.66, 27, SKY))
        self.takeaway("PIPAL (1.13M ratings)  ·  CVPR/NeurIPS 2025 human IQA", AMBER, -2.74)
        self.cue("gaze", "Where would you look first?")
        self.show(tower(-3.43, -.25, 3.42))
        rings = m.VGroup(*(m.Circle(radius=.16+.09*k, stroke_width=2, color=AMBER,
                                     fill_color=AMBER, fill_opacity=.074).move_to(pos(-3.54, 1.44))
                           for k in range(5)))
        self.go(m.Create(rings), sec=1.3)
        self.show(label("DeepGazeIIE", 2.35, 1.44, 36, AMBER), mono("human eye tracking", 2.35, .87, 21))
        self.at(.45)
        self.show(arrow(2.35, .53, 2.35, -.05, AMBER), label("Distilled fixation map", 2.35, -.5, 30, SKY))
        self.show(*(box(.11+j*.5, -1.43, .43, .43, SKY, .2+.8*math.exp(-((j-4)/1.4)**2), 0)
                    for j in range(10)), sec=1.14)
        self.show(mono("illustrative weights", 2.35, -2.16, 19))
        self.cue("worst", "Give the worst patches their own score")
        tiles = m.VGroup(*(box(-5.44+(i%5)*.87, 1.21-(i//5)*.87, .8, .8,
                               CORAL if i == 8 else SKY, .93 if i == 8 else .16+.08*(i%3), 0)
                           for i in range(20)))
        self.show(*tiles, sec=.94, lag=.05)
        self.go(m.TransformFromCopy(tiles[8], box(3.03, -.13, 2.71, 2.71, CORAL, .1, 3)))
        self.show(*digit(3.03, -.13, .285))
        self.at(.55)
        self.show(mono("20 patches", -3.7, -2.24, 22), mono("worst 1 of 20   /   5%", 3.03, -2.24, 22, CORAL))
        self.takeaway("Each training patch here covers 32 × 32 pixels.", MUTED, -3.03)
        self.cue("ears", "Can you hear the difference?")
        t = np.linspace(0, .055, 580)
        a = np.sin(2*np.pi*330*t)*np.exp(-46*t)
        b = a * np.minimum(1, t/.012)
        for i, (v, c) in enumerate(((a, SKY), (b, CORAL))):
            y = .83 - i*1.82
            self.go(m.Create(signal(-3.24, y, 5.38, .7, v, c)))
        self.show(label("Audiobox Aesthetics", 3.06, 1.26, 32, SKY),
                  mono("Meta 2025  ·  PQ / PC / CE / CU", 3.06, .59, 20, MUTED, 5.77))
        self.at(.48)
        self.show(label("Fraunhofer ODAQ", 3.06, -.66, 32, VIOLET), mono("lab MUSHRA human listening", 3.06, -1.32))
        self.at(.74)
        self.go(m.Create(box(-5.34, -.08, 1.18, 3.32, AMBER, 0, 3)))
        self.takeaway("Short windows expose the attack of a note.", AMBER, -2.42)
        self.cue("temporal", "Flicker lives between frames")
        night = photo("night").crop((454, 96, 1422, 826))
        self.show(picture(night, -3.42, -.09, 5.23))
        self.show(mono("lamp brightness over time", 3.01, 1.58, 20))
        t = np.linspace(0, 1, 281)
        self.go(m.Create(line(.36, -.14, 5.66, -.14, SKY, 3)),
                m.Create(signal(3.01, -.14, 5.3, .38, np.sin(2*np.pi*5*t), CORAL)), sec=1.98)
        self.show(mono("steady", 1.68, -1.34, 20, SKY), mono("flicker", 4.31, -1.34, 20, CORAL))
        self.at(.67)
        self.takeaway("ColorVideoVDP (30 fps + paused)  ·  FineVQ  ·  Qwen4 Critic", IVORY, -2.66)
        self.cue("judges", "Where do the judges go?")
        judges = m.VGroup(*(label(n, 0, 1.44-.68*i, 28, c) for i, (n, c) in enumerate(
            zip(("ColorVideoVDP", "DeQA / VisualQuality-R1", "DeepGazeIIE -> Qwen4", "Audiobox Aesthetics", "FineVQ"),
                (SKY, AMBER, VIOLET, CORAL, SKY)))))
        self.show(judges)
        self.at(.46)
        self.go(m.FadeOut(judges, scale=.55))
        self.show(label("0", 0, .49, 105, SKY), label("perceptual judges at decode time", 0, -.88, 34))
        self.cue("dial", "An image quality dial, like temperature")
        self.show(line(-4.72, 1.26, 4.72, 1.26, RULE, 5),
                  *(mono(str(q), -4.72+9.44*(q-1)/99, 1.78, 19) for q in (1, 15, 50, 85, 100)))
        handle = dot(-4.72+9.44*49/99, 1.26, AMBER, .14)
        self.show(handle, *(mono(f"{g:.2f}×", -4.9+1.4*i, -.27, 20, IVORY) for i, g in enumerate(GAINS)))
        active = box(-2.1, -.27, 1.29, .67, AMBER, .14, 2)
        status = mono("Q 50     gain shift 0     detail ×1.00", 0, -1.42, 22, AMBER)
        zero = mathtex(r"\operatorname{round}(0.36)=0", 0, -2.51, 42)
        self.show(active, status, zero)
        self.cue("shift")
        self.go(handle.animate.set_x(-4.72+9.44*84/99), m.FadeOut(status), sec=.96)
        self.go(active.animate.shift(2.8*m.RIGHT), m.FadeOut(zero))
        shift = round((85-50)/18)
        mult = 1+(85-50)/55
        self.show(mono(f"Q 85     gain shift +{shift}     detail ×{mult:.2f}", 0, -1.42, 22, AMBER))
        self.at(.58)
        self.show(mathtex(r"\operatorname{round}(0.36\times1.64)=1", 0, -2.51, 42, SKY))
        self.cue("test", "")
        self.show(label("99%", 0, 1.43, 100, AMBER, font="Georgia"),
                  label("human-indistinguishable", 0, .24, 37))
        self.show(mono("QUALITY TARGET", 0, -.61, 23, CORAL))
        self.at(.45)
        self.show(*(label(s, x, -1.86, 27, IVORY, 3.89) for x, s in zip(
            (-4.11, 0, 4.11), ("Blinded trials", "Unseen media", "Defined conditions"))), sec=1.48)
        self.takeaway("Only human testing can establish the detection rate.", MUTED, -2.99)
        self.cue("tune", "Choose the smallest file that clears the target")
        self.show(mono("quality passes", -4.76, .8, 21, SKY), mono("quality fails", -4.76, -.98, 21, CORAL))
        for i, (w, c) in enumerate(((1.37, CORAL), (3.33, SKY), (5.26, SKY))):
            y = (-.98, .33, 1.28)[i]
            self.go(m.GrowFromEdge(box(-2.27+w/2, y, w, .47, c, .8, 0), m.LEFT), sec=.61)
        self.go(m.Create(box(-.615, .33, 3.56, .72, AMBER)), m.FadeIn(mono("choose", 2.26, .33, 22, AMBER)))
        self.show(mono("Illustration   ·   file size →", .36, -1.88, 19))
        self.takeaway("No retraining. The decoder stays the same.", SKY)
        self.finish()


class Chapter5(Chapter):
    CH = 5

    def construct(self):
        models = list(self.stats["models"].values())
        colors = (SKY, AMBER, VIOLET)
        self.cue("models", "How large are the networks?")
        rows = []
        for net in models:
            # Exact file sizes and counts stay distinct from the design's rounded budgets.
            size = net["checkpoint_bytes"]
            rows.append((net["label"], f"≈{net['reference_m']:g}M", f"≈{net['reference_mb']} MB",
                         f"{size:,} B" if size is not None else "pending"))
        self.table(("Component", "Design weights", "Budget", "Saved checkpoint"),
                   rows, (2.4, 3.2, 2.38, 4.36), colors)
        counts = [f"{net['label']} {net['params_m']:g}M" for net in models if net["params_m"] is not None]
        self.takeaway(("Reported counts   ·   " + "   /   ".join(counts)) if counts else
                      "Design budgets   ·   saved files can come from smaller training runs", MUTED)
        self.cue("rates", "Validation at each saved checkpoint")
        rows = []
        for net in models:
            rate, quality = net["rate"], net["quality"]
            score = "—"
            if quality is not None:
                score = f"{quality:g} dB SI-SDR" if net["label"].startswith("Audio") else f"SSIM {quality:g}"
            rows.append((net["name"], str(net["epoch"] or "—"),
                         score,
                         f"{rate:g} {net['unit']}" if rate is not None else "pending"))
        self.table(("Metrics file", "Epoch", "Quality metric", "Measured rate"),
                   rows, (4.67, 1.38, 3.16, 3.45), colors)
        self.takeaway("Image on Kodak   ·   48 kHz native stereo audio   ·   8-frame HT-L video", MUTED)
        samples = list(self.stats["audit"].values())
        source = self.stats["source"]
        fallback = source == "live_snapshot"
        count = sum(rec["n"] for rec in samples)
        omitted = sum(rec["excluded"] for rec in samples)
        provenance = (f"live_snapshot   /   {count} stock files   /   separate from full benchmark results" if fallback
                      else f"stress_audit_1000   /   {count} valid files   /   {omitted} rows excluded")
        self.cue("files", "Ratio vs original file")
        rows = []
        for name, rec in zip(("Images", "Audio", "Video"), samples):
            rows.append((f"{name}  ({rec['n']})",
                         f"{rec['original_bytes']/1e6:.2f} MB" if rec["n"] else "—",
                         f"{rec['omni_bytes']/1e6:.2f} MB" if rec["n"] else "—",
                         f"{rec['ratio']:.2f}×" if rec["n"] else "unreported"))
        self.table(("Files", "Σ original", "Σ .omni", "Original / .omni"),
                   rows, (2.87, 3.05, 3.05, 3.58), colors)
        self.show(mono(provenance, 0, -2.96, 20, AMBER if fallback else MUTED))
        self.cue("time", "Median wall time per file")
        seconds = lambda t: f"{t:.2f} s" if t is not None else "unreported"
        rows = [(f"{name}  ({rec['n']})", seconds(rec["enc_s"]), seconds(rec["dec_s"]))
                for name, rec in zip(("Images", "Audio", "Video"), samples)]
        self.table(("Files", "Encode", "Decode"), rows, (3.94, 3.94, 3.94), colors)
        self.show(mono(provenance, 0, -2.96, 20, AMBER if fallback else MUTED))
        self.cue("return", "")
        self.show(tower(-4.39, .19, 3.43), sec=.92)
        self.at(.34)
        t = np.linspace(0, .03, 384)
        self.go(m.Create(signal(0, .21, 3.84, .82, bell(t)[0], AMBER)), sec=1.18)
        self.at(.54)
        self.show(tower(4.16, .19, 4.04, "night"), sec=1.01)
        self.show(mono("Cape Hatteras   /   U.S. National Park Service   /   public domain", 0, -2.78, 18))
        self.cue("close", "")
        r = ruler(0, 1.53, 6.5, .22)
        self.show(r)
        self.show(label("Compression = Prediction", 0, .43, 55, font="Georgia"))
        self.at(.49)
        self.show(label("Spend bits on what matters.", 0, -.65, 33, SKY))
        self.at(.83)
        self.show(mono("OmniCodec    /    .omni", 0, -2.42, 21))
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
    stats = STATS_LOADER()
    word = rust_example()
    dump(folder / "stats.json", stats)
    report = folder / "layout.json"
    report.unlink(missing_ok=True)
    reports = []
    for ch in args.chapters:
        reports.append(render_chapter(chapters[ch], folder, dims, voice, stats, word))
    total = sum(r["frame_checks"] for r in reports)
    dump(report, dict(passed=True, chapters=reports, frame_checks=total,
                      safe_x=SAFE_X, safe_y=SAFE_Y, overlaps=0, clips=0))
    print(f"PASS   {total:,} frames   0 text overlaps   0 border clips   {report}", flush=True)
    if args.stage == "all":
        suffix = "" if args.chapters == list(chapters) else "_acts_" + "_".join(map(str, args.chapters))
        output = folder / f"04_how_omnicodec_works_3b1b{suffix}.mp4"
        assemble(folder, reports, voice, output)


if __name__ == "__main__":
    main()
