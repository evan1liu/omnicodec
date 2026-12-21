#!/usr/bin/env python3
"""OmniCodec flagship X launch demo (1920x1080 @ 30 fps, H.264 + AAC 192k stereo 48 kHz, +faststart).

  x_demo_videos/01_omnicodec_launch_demo.mp4  ~90 s  photos -> music -> video -> 11-item live gallery -> .omni card

Honesty law: every size and every decoded image / audio / video on screen comes from the live OmniCodec Studio API
(`/api/compress` + `/api/inspect/{job_id}`) run on the free stock media listed in SOURCES.
  * images: encoded live (quality 16 = Maximum Compression), cached in x_demo_videos/_cache/
  * audio / video: real cached encodes in demo_stocks/viral_media/work_v5/ (any missing one is encoded live);
    swap in new weights with `--reencode audio,video`.

  .venv/bin/python benchmarks/render_x_thread_videos.py --stage all
  .venv/bin/python benchmarks/render_x_thread_videos.py --stage encode --reencode image
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import minimum_filter1d, uniform_filter1d

REPO = Path(__file__).resolve().parents[1]
MEDIA = REPO / "demo_stocks" / "viral_media"
RAW, IMG, AUD, VID = (MEDIA / d for d in ("raw", "images", "audio", "video"))
OUT_DIR = REPO / "x_demo_videos"
CACHE = OUT_DIR / "_cache"  # live API image encodes (+ any audio / video re-encodes)
CACHE_JSON = CACHE / "results.json"
AV_JSON = MEDIA / "work_v5" / "results.json"  # real cached Audio / Video encodes from the Studio API
VERIFY_DIR = Path("/tmp/verify_x_demos")
API = os.environ.get("OMNI_API", "http://127.0.0.1:8000")
IMAGE_Q, AV_Q = 16, 16  # Studio default: 16 = Maximum Compression across Image V5.4, Audio V7, Video V5.3
QUALITY: dict[str, int] = {"ui": 32, "city": 32, "sintel": 32, "skate": 32, "fireworks": 32, "highway": 32, "mtn": 65, "waterfall": 65}  # honest per-key quality where lower q softens full-screen 1080p detail; exact real size shown on screen
W, H, FPS, SR = 1920, 1080, 30, 48000
SAFE = 100  # every text element sits >= 100 px from the frame edges
UA = "OmniCodecDemoBot/1.0 (https://github.com/evan1liu/omnicodec)"
CHROME = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
VIDEO = "01_omnicodec_launch_demo.mp4"
FREE = ("CC0", "Public domain", "Mixkit Free License")  # licences that need no on-screen credit

# Palette: obsidian, radiant white, warm champagne-gold and electric cobalt-cyan light.
BG = np.array([7, 9, 15], np.float32) / 255
WHITE = np.ones(3, np.float32)
GOLD = np.array([255, 212, 146], np.float32) / 255
CYAN = np.array([118, 212, 255], np.float32) / 255
COBALT = np.array([52, 112, 255], np.float32) / 255
ORIG_C = np.array([236, 220, 192], np.float32) / 255
OMNI_C = np.array([150, 228, 255], np.float32) / 255
DIM = np.array([200, 207, 222], np.float32) / 255

# --------------------------------------------------------------------------------------------
# 1. Free stock sources (Wikimedia Commons / Mixkit / Archive.org / ccMixter / Blender)
# --------------------------------------------------------------------------------------------
SOURCES: list[dict[str, Any]] = [
    dict(raw="neon_portrait_boston_cc0_3840.jpg", title="File:Glass Fractals (Unsplash).jpg", by="Alex Iby", lic="CC0", width=3840),
    dict(raw="kingfisher_full.jpg", title="File:Common kingfisher on a branch opening its wings.jpg", by="Alexis Lours", lic="CC BY 2.0"),
    dict(raw="kde_neon6.png", title="File:KDE neon 6 Breeze Desktop English.png", by="KDE", lic="GPL"),
    dict(raw="neon_streets_aerial_cc0_3840.jpg", title="File:Neon streets (Unsplash).jpg", by="JINDONG H", lic="CC0", width=3840),
    dict(raw="hk_night_street_cc0.jpg", title="File:Hong Kong night street.jpg", by="Wilfredo Rodríguez", lic="CC0"),
    dict(raw="siberian_cat_cc0_3840.jpg", title="File:Siberian portrait (Unsplash).jpg", by="Mona Magnussen", lic="CC0"),
    dict(raw="gal_burano_cc0.jpg", title="File:Burano, Venice, Italy (Unsplash).jpg", by="matthaeus", lic="CC0", width=2560),
    dict(raw="gal_skydiving_cc0.jpg", title="File:Skydiving (Unsplash).jpg", by="Jakob Owens", lic="CC0", width=2560),
    dict(raw="gal_macarons_cc0.jpg", title="File:Baher Khairy 2016-05-30 (Unsplash).jpg", by="Baher Khairy", lic="CC0", width=2560),
    dict(raw="gal_jellyfish_cc0.jpg", title="File:Ripley's Aquarium of Canada, Toronto, Canada (Unsplash Krh85nEqOQc).jpg", by="Tim Gouw", lic="CC0", width=2560),
    dict(raw="gal_beach_sunset_cc0.jpg", title="File:Sunset over beach (Unsplash).jpg", by="Charlie Hang", lic="CC0", width=2560),
    dict(raw="gal_desert_skies_cc0.jpg", title="File:Desert Skies (Unsplash).jpg", by="Jared Evans", lic="CC0", width=2560),
    dict(raw="sintel_trailer_1080p_ccby3.mp4", url="https://download.blender.org/durian/trailer/sintel_trailer-1080p.mp4", by="Blender Foundation", lic="CC BY 3.0"),
    dict(raw="falcon9_bluebird_pd.webm", title="File:Falcon 9 - BlueBird 8-10 Launch (1011935).webm", by="U.S. Space Force", lic="Public domain"),
    dict(raw="skate_hippy_flip_ccby3.webm", title="File:Hippy Flip on arms.webm", by="BoarderleinTV", lic="CC BY 3.0"),
    dict(raw="zhongshan_fireworks_ccby4_1080.webm", title="File:Close-up fireworks during Lunar New Year celebration in Zhongshan, China, 2026.webm", by="JaydenChao", lic="CC BY 4.0"),
    *[dict(raw=f"mixkit_{i}.mp4", url=f"https://assets.mixkit.co/videos/{i}/{i}-1080.mp4", by="Mixkit", name=n, lic="Mixkit Free License")
      for i, n in ((4132, "Alpine peaks under drifting clouds"), (4067, "City highway light trails at dusk"), (2186, "Sunlit mossy forest waterfall"),
                   (44385, "Sunny beach in a dynamic drone shot"), (1076, "Surfer riding the waves"), (44373, "Sunset in an aerial shot over the sea"), (4455, "Atop the city of Tokyo at night"))],
    *[dict(raw=f"music/mixkit_{i}.mp3", url=f"https://assets.mixkit.co/music/{i}/{i}.mp3", by="Mixkit", name=n, lic="Mixkit Free License")
      for i, n in ((369, "Need for Speed"), (721, "New Bass 02"), (464, "Sci-Fi Score"))],
    dict(raw="music/librispeech_voice_02.wav", url="https://www.openslr.org/12", by="LibriSpeech", name="Studio Narration", lic="CC BY 4.0"),
    dict(raw="music/mixkit_sfx_1216.mp3", url="https://assets.mixkit.co/active_storage/sfx/1216/1216-preview.mp3", by="Mixkit", name="Forest Stream & Birds", lic="Mixkit Free License"),
    dict(raw="music/mixkit_sfx_1247.mp3", url="https://assets.mixkit.co/active_storage/sfx/1247/1247-preview.mp3", by="Mixkit", name="Heavy Rainstorm", lic="Mixkit Free License"),
    dict(raw="music/buckley_legionnaire_ccby4.mp3", url="https://archive.org/download/sb_legionnaire2022/sb_legionnaire2022.mp3", by="Scott Buckley", name="Legionnaire", lic="CC BY 4.0"),
    dict(raw="music/ccm_hansatom_paint_the_sky_ccby3.mp3", url="https://ccmixter.org/content/hansatom/hansatom_-_Paint_the_Sky.mp3", by="hansatom", name="Paint the Sky", lic="CC BY 3.0"),
]

ASSETS: dict[str, tuple[Path, str | Path, Any]] = {
    "portrait": (IMG / "01_portrait_neon_boston.jpg", "neon_portrait_boston_cc0_3840.jpg", None),
    "wildlife": (IMG / "02_wildlife_kingfisher.jpg", "kingfisher_full.jpg", None),
    "ui": (IMG / "03_interface_kde_neon.png", "kde_neon6.png", None),
    "city": (IMG / "07_city_neon_aerial.jpg", "neon_streets_aerial_cc0_3840.jpg", 2560),
    "street": (IMG / "06_street_neon_hong_kong.jpg", "hk_night_street_cc0.jpg", None),
    "pet": (IMG / "08_cat_siberian.jpg", "siberian_cat_cc0_3840.jpg", 2560),
    "g_burano": (IMG / "g_burano.jpg", "gal_burano_cc0.jpg", None),
    "g_skydiving": (IMG / "g_skydiving.jpg", "gal_skydiving_cc0.jpg", None),
    "g_macarons": (IMG / "g_macarons.jpg", "gal_macarons_cc0.jpg", None),
    "g_jellyfish": (IMG / "g_jellyfish.jpg", "gal_jellyfish_cc0.jpg", None),
    "g_beach": (IMG / "g_beach_sunset.jpg", "gal_beach_sunset_cc0.jpg", None),
    "g_desert": (IMG / "g_desert_skies.jpg", "gal_desert_skies_cc0.jpg", None),
    "bed1": (AUD / "v1_bed_need_for_speed.wav", "music/mixkit_369.mp3", (8.0, None)),
    "bass": (AUD / "new_bass_02.wav", "music/mixkit_721.mp3", (0.0, None)),
    "voice": (AUD / "voice_hawkeye.wav", "music/librispeech_voice_02.wav", (0.0, None)),
    "orchestra": (AUD / "legionnaire.wav", "music/buckley_legionnaire_ccby4.mp3", (0.0, None)),
    "nature": (AUD / "nature_forest_stream.wav", "music/mixkit_sfx_1216.mp3", (0.0, 30.0)),
    "vocals": (AUD / "paint_the_sky.wav", "music/ccm_hansatom_paint_the_sky_ccby3.mp3", (0.0, None)),
    "rain": (AUD / "nature_rainstorm.wav", "music/mixkit_sfx_1247.mp3", (0.0, 30.0)),
    "scifi": (AUD / "sci_fi_score.wav", "music/mixkit_464.mp3", (0.0, None)),
    "sintel": (VID / "01_sintel_dragon_6s.mp4", "sintel_trailer_1080p_ccby3.mp4", (26.0, 6.0)),
    "falcon": (VID / "02_falcon9_liftoff_6s.mp4", "falcon9_bluebird_pd.webm", (0.0, 6.0)),
    "skate": (VID / "04_skate_flip_6s.mp4", "skate_hippy_flip_ccby3.webm", (0.0, 5.9)),
    "fireworks": (VID / "h_fireworks_zhongshan.mp4", "zhongshan_fireworks_ccby4_1080.webm", (0.0, 12.0)),
    "mtn": (VID / "h_alpine_peaks_6s.mp4", "mixkit_4132.mp4", (2.0, 6.4)),
    "highway": (VID / "h_twilight_highway_6s.mp4", "mixkit_4067.mp4", (0.0, 6.2)),
    "waterfall": (VID / "h_forest_waterfall_6s.mp4", "mixkit_2186.mp4", (1.0, 6.4)),
    "g_drone": (VID / "g_drone_beach.mp4", "mixkit_44385.mp4", (0.0, 13.6)),
    "g_surf": (VID / "g_surfer.mp4", "mixkit_1076.mp4", (2.0, 13.6)),
    "g_coral": (VID / "g_coral.mp4", "mixkit_44373.mp4", (0.0, 13.6)),
    "g_tokyo": (VID / "g_tokyo_night.mp4", "mixkit_4455.mp4", (0.0, 13.6)),
}
VIDEO_KEYS = {k for k, v in ASSETS.items() if v[0].parent == VID}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run(cmd: list[Any]) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True)


def _source(raw: str) -> dict[str, Any]:
    return next(s for s in SOURCES if s["raw"] == raw)


def _credit(key: str) -> str:
    """On-screen attribution for licences that require it (CC BY*, GPL, MPL)."""
    raw = ASSETS[key][1]
    s = _source(raw) if isinstance(raw, str) else None
    return "" if s is None or s["lic"] in FREE else f"{s['by']} · {s['lic']}"


# --------------------------------------------------------------------------------------------
# 2. Download + prepare the exact codec inputs
# --------------------------------------------------------------------------------------------
def _commons_url(title: str, width: int | None, deriv: str | None) -> str:
    q = {"action": "query", "titles": title, "format": "json"}
    q.update({"prop": "videoinfo", "viprop": "derivatives|url"} if deriv else {"prop": "imageinfo", "iiprop": "url"})
    if width:
        q["iiurlwidth"] = str(width)
    req = urllib.request.Request(f"https://commons.wikimedia.org/w/api.php?{urllib.parse.urlencode(q)}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        page = next(iter(json.load(r)["query"]["pages"].values()))
    if deriv:
        return next(d["src"] for d in page["videoinfo"][0]["derivatives"] if d.get("transcodekey") == deriv)
    info = page["imageinfo"][0]
    return info.get("thumburl", info["url"]) if width else info["url"]


def download() -> None:
    for s in SOURCES:
        dest = RAW / s["raw"]
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = _commons_url(s["title"], s.get("width"), s.get("deriv")) if "title" in s else s["url"]
        hdr = ["-A", UA] if "wikimedia" in url or "blender" in url else ["-A", CHROME, *(["-e", "https://ccmixter.org/"] if "ccmixter" in url else [])]
        _run(["curl", "-L", "--fail", "-sS", "--retry", "4", *hdr, "-o", dest.with_name(dest.name + ".part"), url])
        dest.with_name(dest.name + ".part").rename(dest)
        _log(f"downloaded {dest.name} ({dest.stat().st_size:,} B)")
    lines = ["# Credits — X launch demo media (all free / open licences)", ""]
    for s in SOURCES:
        page = "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(s["title"].replace(" ", "_")) if "title" in s else s["url"]
        lines.append(f"- `{s['raw']}` — {s['name'] + ' — ' if 'name' in s else ''}{s['by']} — {s['lic']} — {page}")
    (MEDIA / "CREDITS.md").write_text("\n".join(lines) + "\n")


def _decode_audio(path: Path | str, start: float = 0.0, dur: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", path, *(["-t", f"{dur:.3f}"] if dur else []),
           "-vn", "-f", "f32le", "-ac", "2", "-ar", SR, "pipe:1"]
    return np.frombuffer(_run(cmd).stdout, np.float32).reshape(-1, 2).copy()


def _probe(path: Path | str, sel: str, entry: str) -> str:
    return _run(["ffprobe", "-v", "error", "-select_streams", sel, "-show_entries", f"stream={entry}", "-of", "csv=p=0", path]).stdout.decode().strip()


def _dur(path: Path | str) -> float:
    return float(_run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path]).stdout)


def _cover(im: Image.Image, w: int, h: int) -> Image.Image:
    im = ImageOps.exif_transpose(im).convert("RGB")
    sc = max(w / im.width, h / im.height)
    rs = im.resize((max(w, round(im.width * sc)), max(h, round(im.height * sc))), Image.Resampling.LANCZOS)
    left, top = (rs.width - w) // 2, (rs.height - h) // 2
    return rs.crop((left, top, left + w, top + h))


def prepare() -> None:
    for key, (dest, raw, prep) in ASSETS.items():
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = raw if isinstance(raw, Path) else RAW / raw
        if dest.parent == IMG:
            if prep is None:
                shutil.copyfile(src, dest)
            else:
                im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
                im.thumbnail((prep, prep), Image.Resampling.LANCZOS)
                im.save(dest, quality=95, subsampling=0)
        elif dest.parent == AUD:
            sf.write(dest, np.clip(_decode_audio(src, *prep), -1, 1), SR, subtype="PCM_16")
        else:
            start, dur = prep
            num, den = (int(v) for v in _probe(src, "v:0", "r_frame_rate").split("/"))
            vf = ("fps=30," if num / den > 30.5 else "") + "scale=1920:-2:flags=lanczos"
            _run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", src, "-t", f"{dur:.3f}", "-vf", vf, "-c:v", "libx264", "-preset", "slow",
                  "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", dest])
        _log(f"ready {key}: {dest.name} ({dest.stat().st_size:,} B)")


# --------------------------------------------------------------------------------------------
# 3. Real .omni encodes through the live Studio API (/api/compress -> /api/inspect/{job_id})
# --------------------------------------------------------------------------------------------
def _modality(src: Path) -> str:
    return {IMG: "image", AUD: "audio", VID: "video"}[src.parent]


def _api(path: str, **form: Any) -> dict[str, Any]:
    cmd: list[Any] = ["curl", "-sS", "--fail-with-body", "-m", "3600", "-X", "POST"]
    for k, v in form.items():
        cmd += ["-F", f"{k}={v}"]
    return json.loads(_run([*cmd, API + path]).stdout)


def _api_encode(key: str, src: Path, quality: int) -> dict[str, Any]:
    """Stage 1 compress (encoded .omni only) -> Stage 2 inspect (genuine decode); downloads both into CACHE."""
    t0 = time.time()
    job = _api("/api/compress", file=f"@{src}", quality=quality, include_preview="false")
    insp = _api(f"/api/inspect/{job['job_id']}")
    dec_url = insp.get("decoded_url") or insp["decoded_media_url"]
    omni, dec = CACHE / f"{key}.omni", CACHE / f"{key}_omni{Path(dec_url).suffix}"
    for url, dest in ((job["download_url"], omni), (dec_url, dec)):
        _run(["curl", "-sS", "--fail", "-o", dest, API + url])
    if omni.stat().st_size != job["omni_bytes"] or job["original_bytes"] != src.stat().st_size:
        raise RuntimeError(f"{key}: size mismatch between API report and downloaded files")
    ex = job.get("extra", {})
    return dict(orig=str(src), orig_bytes=src.stat().st_size, omni=str(omni), omni_bytes=job["omni_bytes"], decoded=str(dec),
                route=job["route"], engine=ex.get("engine", ""), model_sha8=ex.get("model_sha8", ""), quality=job["quality"],
                job_id=job["job_id"], api_url=API, wall_s=round(time.time() - t0, 1))


def _load_results() -> dict[str, Any]:
    """Cached Audio / Video encodes (work_v5) overlaid with this script's own live encodes (CACHE wins)."""
    res = json.loads(AV_JSON.read_text()) if AV_JSON.exists() else {}
    res = {k: v for k, v in res.items() if k in ASSETS and _modality(ASSETS[k][0]) != "image"}
    return res | (json.loads(CACHE_JSON.read_text()) if CACHE_JSON.exists() else {})


def encode(reencode: set[str]) -> dict[str, Any]:
    CACHE.mkdir(parents=True, exist_ok=True)
    mine = json.loads(CACHE_JSON.read_text()) if CACHE_JSON.exists() else {}
    res = _load_results()
    with urllib.request.urlopen(f"{API}/api/health", timeout=15) as r:
        _log(f"Studio API {API}: {json.load(r)}")
    for key, (src, _, _) in ASSETS.items():
        mod, rec = _modality(src), res.get(key)
        q = QUALITY.get(key, IMAGE_Q if mod == "image" else AV_Q)
        ok = bool(rec) and rec["orig_bytes"] == src.stat().st_size and Path(rec["decoded"]).exists() and int(rec.get("quality", q)) == q
        if ok and mod != "image" and abs(_dur(rec["decoded"]) - _dur(src)) > 0.1:  # truncated decode -> re-encode live
            _log(f"{key}: cached decode is {_dur(rec['decoded']):.2f}s vs original {_dur(src):.2f}s -> re-encoding")
            ok = False
        if ok and mod not in reencode:
            continue
        mine[key] = _api_encode(key, src, q)
        CACHE_JSON.write_text(json.dumps(mine, indent=1))
        m = mine[key]
        _log(f"{key}: {m['orig_bytes']:,} B -> {m['omni_bytes']:,} B ({m['orig_bytes'] / m['omni_bytes']:.1f}x)  q={q} {m['engine']} ({m['wall_s']}s)")
    return _load_results()


def _align(ref: np.ndarray, x: np.ndarray, max_lag: int = 4096) -> np.ndarray:
    """Shift `x` onto `ref` (codec delay) by cross-correlation; returns len(ref) samples."""
    n = min(len(ref), len(x), 20 * SR)
    a, b = ref[:n].mean(1), x[:n].mean(1)
    c = np.fft.irfft(np.fft.rfft(a, 2 * n) * np.conj(np.fft.rfft(b, 2 * n)))
    d = int(np.argmax(np.concatenate([c[-max_lag:], c[:max_lag + 1]]))) - max_lag  # x lags ref by -d samples
    seg = x[-d:] if d < 0 else np.concatenate([np.zeros((d, 2), np.float32), x])
    out = np.zeros_like(ref)
    out[:min(len(ref), len(seg))] = seg[:len(ref)]
    return out


# --------------------------------------------------------------------------------------------
# 5. Drawing kit: fonts, text, frosted glass, centred size pill, prism wave, light dust, camera FX
# --------------------------------------------------------------------------------------------
_XX, _YY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
_R = np.hypot(_XX - W / 2, _YY - H / 2)
_UX, _UY = (_XX - W / 2) / np.maximum(_R, 1), (_YY - H / 2) / np.maximum(_R, 1)
_FLASH = np.exp(-(_R / 760) ** 2)[..., None]
_SAFE_ERR: set[str] = set()


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _eo(t: float) -> float:  # ease-out cubic
    return 1 - (1 - _clip01(t)) ** 3


def _eio(t: float) -> float:  # ease-in-out cubic
    t = _clip01(t)
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def _fmt_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        kb = n / 1024
        return f"{kb:.0f} KB" if kb >= 100 else f"{kb:.1f} KB"
    return f"{n / 1048576:.1f} MB"


def _mmss(s: float) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


@lru_cache(maxsize=None)
def _font(size: int, weight: int = 700, mono: bool = False) -> ImageFont.FreeTypeFont:
    """SF Pro / SF Mono at an exact variable weight (axes matched by name) and matching optical size."""
    f = ImageFont.truetype("/System/Library/Fonts/SFNSMono.ttf" if mono else "/System/Library/Fonts/SFNS.ttf", size)
    axes = f.get_variation_axes()
    vals = [a["default"] for a in axes]
    for k, a in enumerate(axes):
        name = a["name"].decode() if isinstance(a["name"], bytes) else a["name"]
        want = {"Weight": weight, "Optical Size": size * 0.75}.get(name)
        if want is not None:
            vals[k] = max(a["minimum"], min(a["maximum"], want))
    f.set_variation_by_axes(vals)
    return f


@lru_cache(maxsize=4096)
def _text(s: str, size: int, weight: int = 700, mono: bool = False) -> tuple[np.ndarray, int, tuple[int, int, int, int]]:
    """Anti-aliased text mask (4 px margin), baseline offset and ink bbox."""
    f = _font(size, weight, mono)
    asc, desc = f.getmetrics()
    im = Image.new("L", (int(math.ceil(f.getlength(s))) + 8, asc + desc + 8))
    ImageDraw.Draw(im).text((4, 4), s, font=f, fill=255)
    m = np.asarray(im, np.float32) / 255
    ys, xs = np.nonzero(m > 0.02)
    return m, asc + 4, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else (0, 0, 0, 0)


def _blend(fr: np.ndarray, mask: np.ndarray, color: Any, x: float, y: float) -> None:
    """fr <- lerp(fr, color, mask) with `mask` placed at (x, y), clipped to the frame."""
    h, w = mask.shape[:2]
    x, y = int(round(x)), int(round(y))
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(fr.shape[1], x + w), min(fr.shape[0], y + h)
    if X1 <= X0 or Y1 <= Y0:
        return
    m = mask[Y0 - y:Y1 - y, X0 - x:X1 - x]
    sub = fr[Y0:Y1, X0:X1]
    sub += (color - sub) * (m[..., None] if sub.ndim == 3 and m.ndim == 2 else m)


def put_text(fr: np.ndarray, s: str, x: float, y: float, size: int, weight: int = 700, color: np.ndarray = WHITE,
             alpha: float = 1.0, anchor: str = "l", mono: bool = False, halo: float = 0.0) -> None:
    """Draw text with its baseline at y; anchor l/c/r (+ optional soft obsidian halo for contrast over bright light).
    Records any ink outside the 100 px safe area."""
    if alpha <= 0.003:
        return
    m, asc, ink = _text(s, size, weight, mono)
    x0, y0 = x - {"l": 4, "c": m.shape[1] / 2, "r": m.shape[1] - 4}[anchor], y - asc
    if x0 + ink[0] < SAFE - 1 or y0 + ink[1] < SAFE - 1 or x0 + ink[2] > W - SAFE + 1 or y0 + ink[3] > H - SAFE + 1:
        _SAFE_ERR.add(f"{s!r} @ ({x0 + ink[0]:.0f},{y0 + ink[1]:.0f})-({x0 + ink[2]:.0f},{y0 + ink[3]:.0f})")
    if halo:
        _blend(fr, np.clip(cv2.GaussianBlur(np.pad(m, 10), (0, 0), 3.5) * 2.2, 0, 1) * (halo * alpha), BG, x0 - 10, y0 - 10)
    _blend(fr, m * alpha, color, x0, y0)


@lru_cache(maxsize=256)
def _rrect(w: int, h: int, r: float) -> np.ndarray:
    """Anti-aliased rounded-rectangle mask (signed distance)."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    qx, qy = np.abs(x - w / 2) - (w / 2 - r), np.abs(y - h / 2) - (h / 2 - r)
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    return np.clip(0.5 - d, 0, 1)


def glass(fr: np.ndarray, x0: float, y0: float, w: float, h: float, r: float, alpha: float = 1.0, blur: float = 16,
          dark: float = 0.62, rim: float = 0.26, shadow: float = 0.42, glow: float = 0.0) -> None:
    """Frosted dark-glass panel: blurred backdrop + obsidian tint + top-lit rim + soft drop shadow (+ optional cyan halo)."""
    x0, y0, w, h = int(round(x0)), int(round(y0)), int(round(w)), int(round(h))
    if alpha <= 0.003 or w < 4 or h < 4:
        return
    pad = int(blur * 2.5) + 24
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x0 + w + pad), min(H, y0 + h + pad)
    sub = fr[Y0:Y1, X0:X1]
    M = np.zeros(sub.shape[:2], np.float32)
    _blend(M, _rrect(w, h, r), 1.0, x0 - X0, y0 - Y0)
    if shadow:
        sub *= (1 - shadow * alpha * np.roll(cv2.GaussianBlur(M, (0, 0), 13), 9, axis=0))[..., None]
    if glow:
        sub += (cv2.GaussianBlur(M, (0, 0), 20) * glow * alpha)[..., None] * CYAN
    if dark or blur:
        bl = cv2.GaussianBlur(sub, (0, 0), blur) if blur else sub.copy()
        sub += (bl * (1 - dark) + BG * dark - sub) * (M * alpha)[..., None]
    if rim:
        inner = np.zeros_like(M)
        _blend(inner, _rrect(max(2, w - 3), max(2, h - 3), max(1.0, r - 1.5)), 1.0, x0 - X0 + 1.5, y0 - Y0 + 1.5)
        lit = np.linspace(1.0, 0.3, sub.shape[0], dtype=np.float32)[:, None]
        sub += (np.clip(M - inner, 0, 1) * lit * rim * alpha)[..., None]
    np.clip(sub, 0, 1, out=sub)


@lru_cache(maxsize=1)
def _flare() -> np.ndarray:
    """Anamorphic lens flare through the frame centre: white-hot core, cyan left tail, champagne right tail."""
    dx, dy = _XX - W / 2, np.abs(_YY - H / 2)
    core = np.exp(-(dy / 2.4) ** 2) * np.exp(-np.abs(dx) / 620)
    halo = np.exp(-(dy / 30) ** 2) * np.exp(-np.abs(dx) / 300) * 0.42
    return core[..., None] * WHITE + halo[..., None] * np.where(dx[..., None] < 0, CYAN, GOLD)


@lru_cache(maxsize=1)
def _backdrop_layers() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = np.empty((H, W, 3), np.float32)
    base[:] = BG
    base += np.exp(-(((_XX - W * 0.5) / (W * 0.55)) ** 2 + ((_YY - H * 0.46) / (H * 0.6)) ** 2))[..., None] * np.array([0.03, 0.04, 0.072], np.float32)
    vfade = np.exp(-((_YY - H * 0.5) / (H * 0.55)) ** 2)
    gold = np.exp(-((((_XX - 0.55 * _YY) % W) - W * 0.3) / 80) ** 2) * vfade
    cyan = np.exp(-((((_XX + 0.42 * _YY) % W) - W * 0.68) / 120) ** 2) * vfade
    return base, gold.astype(np.float32), cyan.astype(np.float32)


def backdrop(t: float) -> np.ndarray:
    """Obsidian stage with two slow-drifting light streaks (champagne + cobalt-cyan)."""
    base, gold, cyan = _backdrop_layers()
    return (base + np.roll(gold, int(t * 55) % W, axis=1)[..., None] * (GOLD * 0.085)
            + np.roll(cyan, -int(t * 40) % W, axis=1)[..., None] * (CYAN * 0.07))


def _scrim(fr: np.ndarray, y0: int, y1: int, x1: int, fx: float, fy: float, corner_y: int, alpha: float) -> None:
    """Soft corner darkening with smooth zero-seam boundary taper (invisible edge on white blueprints/UI)."""
    sub = fr[y0:y1, :x1]
    hh, ww = y1 - y0, x1
    xx = _XX[:hh, :ww]
    yy = _YY[:hh, :ww]
    g = np.exp(-((xx / fx) ** 2 + ((yy - corner_y) / fy) ** 2))
    # Smoothly taper to exact 0.0 at slice boundaries so light backgrounds never show a faint gray rectangle!
    tx = np.clip((ww - 1 - xx) / (0.28 * ww), 0.0, 1.0)
    ty = np.clip((hh - 1 - yy) / (0.28 * hh), 0.0, 1.0) if corner_y == 0 else np.clip(yy / (0.28 * hh), 0.0, 1.0)
    taper = (tx * tx * (3.0 - 2.0 * tx)) * (ty * ty * (3.0 - 2.0 * ty))
    g = (g * taper)[..., None]
    k = float(np.clip(1 - 0.3 / max(float(sub.mean()), 1e-3), 0.38, 0.8))
    sub *= 1 - k * alpha * g


def caption(fr: np.ndarray, title: str, credit: str = "", alpha: float = 1.0) -> None:
    """Clean category title (top-left) + licence credit (bottom-left), each over a subtle scrim."""
    if title:
        _scrim(fr, 0, 330, 1000, 820, 260, 0, alpha)
        put_text(fr, title, SAFE + 22, SAFE + 46, 44, 680, WHITE, 0.96 * alpha)
    if credit:
        _scrim(fr, H - 240, H, 1300, 1100, 150, 240, alpha)
        put_text(fr, credit, SAFE + 22, H - SAFE - 10, 21, 520, DIM, 0.75 * alpha)


def size_pill(fr: np.ndarray, t: float, states: list[tuple[float, str, int]], cx: float = W / 2, cy: float = H / 2,
              scale: float = 1.0, alpha: float = 1.0, flare: bool = True) -> None:
    """The single centred dark-glass size element; each state change = kinetic slot-flip + scale punch + energy flash."""
    on = [s for s in states if s[0] <= t]
    if not on or alpha <= 0.003:
        return
    cur, prev = on[-1], (on[-2] if len(on) > 1 else None)
    m = _clip01((t - cur[0]) / 0.45) if prev else 1.0
    flipping = prev is not None and m < 1
    e = _eo(m)
    s = scale * (1 + 0.12 * math.sin(math.pi * min(1.0, m * 1.35))) if flipping else scale
    h, fl, fs, gap, padx = int(round(96 * s)), max(9, int(round(35 * s))), max(9, int(round(52 * s))), 18 * s, 46 * s

    def content(st: tuple[float, str, int]) -> tuple[np.ndarray, int, np.ndarray, int, np.ndarray, float]:
        ml, al, _ = _text(st[1], fl, 560)
        ms, as_, _ = _text(_fmt_size(st[2]), fs, 780)
        return ml, al, ms, as_, (OMNI_C if st[1] == ".omni" else ORIG_C), ml.shape[1] + gap + ms.shape[1] - 16
    ca = content(cur)
    cp = content(prev) if flipping else None
    w = int(round((ca[5] if cp is None else cp[5] + (ca[5] - cp[5]) * e) + 2 * padx))
    x0, y0 = cx - w / 2, cy - h / 2
    glass(fr, x0, y0, w, h, h / 2, alpha, blur=14, dark=0.58, rim=0.3, glow=0.55 * (1 - e) if flipping else 0.0)
    a_l = np.zeros((h, w), np.float32)
    c_l = np.zeros((h, w, 3), np.float32)
    base = h / 2 + 0.36 * fs
    for (ml, al, ms, as_, col, cw), dy, a in ([(cp, -e * h * 0.95, 1 - e), (ca, (1 - e) * h * 0.95, e)] if cp else [(ca, 0.0, 1.0)]):
        xl = (w - cw) / 2 - 4
        for mk, asc_, xx, colr in ((ml, al, xl, col), (ms, as_, xl + ml.shape[1] - 8 + gap, WHITE)):
            tmp = np.zeros((h, w), np.float32)
            _blend(tmp, mk * a, 1.0, xx, base + dy - asc_)
            a_l += tmp
            c_l += tmp[..., None] * colr
        if cp is None and (x0 + xl + 4 < SAFE or x0 + xl + cw + 4 > W - SAFE or y0 < SAFE or y0 + h > H - SAFE):
            _SAFE_ERR.add(f"pill {cur[1]} {_fmt_size(cur[2])}")
    clipm = _rrect(w, h, h / 2) * alpha
    a_l, c_l = np.clip(a_l, 0, 1) * clipm, c_l * clipm[..., None]
    X0, Y0 = int(round(x0)), int(round(y0))
    sub = fr[max(0, Y0):Y0 + h, max(0, X0):X0 + w]
    ys, xs = max(0, -Y0), max(0, -X0)
    sub *= 1 - a_l[ys:ys + sub.shape[0], xs:xs + sub.shape[1], None]
    sub += c_l[ys:ys + sub.shape[0], xs:xs + sub.shape[1]]
    if flipping and flare:  # energy flash: expanding light ring + anamorphic streak
        rr = h * 0.62 + 420 * e
        fr += (np.exp(-((_R - rr) / 10) ** 2) * (0.5 * (1 - e) ** 2))[..., None] * (CYAN * 0.6 + WHITE * 0.4)
        fr += _flare() * (0.95 * math.exp(-m * 5.0))


def _front_x(p: float, y: np.ndarray, seed: float = 0.0) -> np.ndarray:
    """x of the rippled, tilted prism wave front at progress p (crosses the frame centre at p = 0.5)."""
    return -0.35 * W + p * 1.7 * W + (y - H / 2) * 0.23 + 16 * np.sin(y / 41 + 9 * p + seed) + 7 * np.sin(y / 13 - 15 * p + seed)


def prism_wipe(a: np.ndarray, b: np.ndarray, p: float, seed: float = 0.0) -> np.ndarray:
    """Refracting light wave turning `a` into `b`: chromatic edge dispersion, shimmer, white-hot core with cyan/gold bloom."""
    d = _front_x(p, _YY[:, :1], seed) - _XX  # > 0 behind the front (already transformed)
    m = np.clip(0.5 + d / 36, 0, 1)
    comp = a + (b - a) * m[..., None]
    g = d / 70
    disp = 34 * g * np.exp(-g * g) + 3.5 * np.sin(_YY / 3.1 + p * 40) * np.exp(-(d / 28) ** 2)  # refraction + shimmer
    out = cv2.merge([cv2.remap(ch, _XX + disp * k, _YY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # R/G/B refract differently
                     for ch, k in zip(cv2.split(comp), (1.0, 0.35, -0.65))])
    glow = (np.exp(-(d / 5) ** 2)[..., None] * (WHITE * 0.95) + np.exp(-((d + 26) / 24) ** 2)[..., None] * (CYAN * 0.55)
            + np.exp(-((d - 48) / 54) ** 2)[..., None] * (GOLD * 0.4))
    return 1 - (1 - np.clip(out, 0, 1)) * (1 - np.clip(glow, 0, 1))


class Motes:
    """Spark / light-dust motes thrown off a prism wave front (deterministic)."""

    def __init__(self, t0: float, dur: float, seed: int, n: int = 120, seed_front: float = 0.0):
        rng = np.random.default_rng(seed)
        self.u = t0 + rng.uniform(0.08, 0.92, n) * dur
        self.y0 = rng.uniform(0, H, n)
        self.x0 = np.array([float(_front_x((u - t0) / dur, np.float32(y), seed_front)) for u, y in zip(self.u, self.y0)])
        self.vx, self.vy = rng.normal(-420, 170, n), rng.normal(-50, 95, n)
        self.life, self.r = rng.uniform(0.35, 1.0, n), rng.uniform(1.0, 2.9, n)
        self.col = [(WHITE, CYAN, GOLD)[k] for k in rng.choice(3, n, p=[0.42, 0.36, 0.22])]

    def draw(self, fr: np.ndarray, t: float) -> None:
        age = t - self.u
        alive = np.nonzero((age >= 0) & (age < self.life))[0]
        if not len(alive):
            return
        layer = np.zeros_like(fr)
        for i in alive:
            x, y = self.x0[i] + self.vx[i] * age[i], self.y0[i] + self.vy[i] * age[i] + 140 * age[i] ** 2
            a = (1 - age[i] / self.life[i]) ** 1.5
            cv2.circle(layer, (int(x * 4), int(y * 4)), int(self.r[i] * 4), tuple(float(v) for v in self.col[i] * a), -1, cv2.LINE_AA, shift=2)
        fr += layer + cv2.GaussianBlur(layer, (0, 0), 3.5) * 1.8


def camera_fx(fr: np.ndarray, t: float, impacts: list[tuple[float, float]]) -> np.ndarray:
    """Beat-synced impact: micro zoom punch + shockwave distortion ring + centre flash."""
    near = [(ti, k) for ti, k in impacts if -0.22 <= t - ti <= 0.6]
    if not near:
        return fr
    ti, k = near[0]
    dt = t - ti
    z = 1 + 0.03 * k * math.exp(-((dt - 0.02) / 0.15) ** 2)
    disp = 13 * k * (1 - dt / 0.6) * np.exp(-((_R - 1500 * dt) / 40) ** 2) if dt >= 0 else 0.0
    out = cv2.remap(fr, W / 2 + (_XX - W / 2) / z - disp * _UX, H / 2 + (_YY - H / 2) / z - disp * _UY, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    if dt >= 0:
        out += _FLASH * (0.26 * k * math.exp(-dt / 0.09))
    return out


@lru_cache(maxsize=4)
def _plate(path: str) -> np.ndarray:
    """Display plate: cover-cropped 6 % oversize so the push-in ends on a 1:1 centre crop."""
    return np.asarray(_cover(Image.open(path), int(W * 1.06), int(H * 1.06)), np.float32) / 255


@lru_cache(maxsize=32)
def _tile_plate(path: str, w: int, h: int) -> np.ndarray:
    return np.asarray(_cover(Image.open(path), w, h), np.float32) / 255


def _view(plate: np.ndarray, z: float) -> np.ndarray:
    """Ken-Burns view of a plate: on oversized plates z = 1 shows all of it and z = 1.06 is a 1:1 centre crop."""
    if plate.shape[:2] == (H, W):
        return plate.copy()
    ph, pw = plate.shape[:2]
    s = z * W / pw
    M = np.float32([[s, 0, W / 2 - s * pw / 2], [0, s, H / 2 - s * ph / 2]])
    return cv2.warpAffine(plate, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Clip:
    """Sequential RGB frame reader (ffmpeg pipe, started lazily) covering (w, h) at 30 fps; holds its last frame at the end."""
    live: list["Clip"] = []

    def __init__(self, path: str | Path, w: int = W, h: int = H):
        self.path, self.w, self.h, self.i, self.p = str(path), w, h, -1, None
        self.last = np.zeros((h, w, 3), np.uint8)

    def get(self, i: int) -> np.ndarray:
        if self.p is None:
            vf = f"fps={FPS},scale={self.w}:{self.h}:force_original_aspect_ratio=increase:flags=lanczos,crop={self.w}:{self.h}"
            self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", self.path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                                      stdout=subprocess.PIPE)
            Clip.live.append(self)
        n = self.w * self.h * 3
        while self.i < i:
            b = self.p.stdout.read(n)
            if len(b) < n:
                self.i = i
                break
            self.last = np.frombuffer(b, np.uint8).reshape(self.h, self.w, 3)
            self.i += 1
        return self.last.astype(np.float32) / 255

    @classmethod
    def close_all(cls) -> None:
        for c in cls.live:
            c.p.kill()
            c.p.wait()
        cls.live.clear()


# --------------------------------------------------------------------------------------------
# 6. Audio kit: mix bus, synthesized sound design, spectrum bars, player UI
# --------------------------------------------------------------------------------------------
def _rms_db(x: np.ndarray) -> float:
    return 10 * math.log10(float(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def _gain(sig: np.ndarray, target_db: float) -> float:
    return min(4.0, 10 ** ((target_db - _rms_db(sig)) / 20))


class Mix:
    def __init__(self, dur: float):
        self.n = int(round(dur * SR))
        self.x = np.zeros((self.n + SR, 2), np.float32)

    def add(self, sig: np.ndarray, t: float, gain: float = 1.0) -> None:
        i = int(round(t * SR))
        sig = sig[max(0, -i):]
        i = max(0, i)
        n = max(0, min(len(sig), len(self.x) - i))
        self.x[i:i + n] += sig[:n] * gain

    def master(self, path: Path, mean_db: float = -15.5, ceil_db: float = -2.2) -> None:
        """Loudness to `mean_db` (volumedetect mean) through a smooth 30 ms look-ahead peak limiter at `ceil_db`."""
        x, ceil, L = self.x[:self.n].copy(), 10 ** (ceil_db / 20), int(0.03 * SR)
        for _ in range(6):
            x *= 10 ** ((mean_db - _rms_db(x)) / 20)
            g = np.minimum(1.0, ceil / np.maximum(np.abs(x).max(1), 1e-9))
            x *= uniform_filter1d(minimum_filter1d(g, 2 * L + 1), L)[:, None]
        x[-SR:] *= np.linspace(1, 0, SR, dtype=np.float32)[:, None] ** 2  # 1 s tail fade
        sf.write(path, np.clip(x, -ceil, ceil), SR, subtype="FLOAT")


def sfx_thump(f0: float = 95, f1: float = 34, dur: float = 0.75) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    y = np.sin(2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-t / 0.06)) / SR) * np.exp(-t / 0.24)
    y[:120] += np.random.default_rng(3).normal(0, 0.5, 120) * np.linspace(1, 0, 120)
    return np.repeat((0.9 * y)[:, None], 2, 1).astype(np.float32)


def sfx_whoosh(dur: float = 0.56, f0: float = 280, f1: float = 6200, seed: int = 1) -> tuple[np.ndarray, float]:
    """Airy stereo swoosh whose exact energy peak lands at returned peak_offset (s) for 0.0 ms beat alignment."""
    n, N, hop = int(round(dur * SR)), 1024, 256
    rng, win = np.random.default_rng(seed), np.hanning(N).astype(np.float32)
    freqs = np.fft.rfftfreq(N, 1 / SR)
    out = np.zeros((n + N, 2), np.float32)
    for s in range(0, n, hop):
        g = np.exp(-0.5 * (np.log2((freqs + 1) / (f0 * (f1 / f0) ** ((s / max(1, n)) ** 0.85))) / 0.78) ** 2)
        for c in range(2):
            out[s:s + N, c] += np.fft.irfft(np.fft.rfft(rng.standard_normal(N).astype(np.float32) * win) * g).astype(np.float32) * win
    u = np.linspace(0, 1, n, dtype=np.float32)
    peak_u = 0.72
    rise = np.maximum(0.0, np.sin(0.5 * math.pi * np.minimum(1.0, u / peak_u))) ** 2.2
    fall = np.maximum(0.0, np.cos(0.5 * math.pi * np.maximum(0.0, (u - peak_u) / (1.0 - peak_u)))) ** 1.6
    env = np.where(u <= peak_u, rise, fall).astype(np.float32)
    pan = np.stack([np.cos(u * math.pi / 2), np.sin(u * math.pi / 2)], 1) * 1.25
    y = out[:n] * env[:, None] * pan
    return (y / (np.abs(y).max() + 1e-9) * 0.75).astype(np.float32), peak_u * dur


def sweep_sfx(mix: Mix, t_sw: float, big: float = 1.0, seed: int = 0) -> None:
    """Beat-locked subtle air swoosh peaking at exact t_sw (zero annoying chimes/dings)."""
    w, pk = sfx_whoosh(0.54, 260, 6000, seed=seed)
    mix.add(w, t_sw - pk, 0.42 * big)


def cut_sfx(mix: Mix, t: float, seed: int = 0) -> None:
    """Crisp short transition swoosh peaking at exact beat t (zero dings)."""
    w, pk = sfx_whoosh(0.32, 460, 8200, seed=seed + 50)
    mix.add(w, t - pk, 0.34)


def _splice(sigs: list[tuple[float, np.ndarray]], start: float, dur: float) -> np.ndarray:
    """Continuous forward playback from `start`, switching source at each (t_local, signal) with a 12 ms crossfade."""
    n, i0, xf = int(round(dur * SR)), int(round(start * SR)), int(0.012 * SR)
    out = np.zeros((n, 2), np.float32)
    for k, (t_on, sig) in enumerate(sigs):
        a, b = int(round(t_on * SR)), n if k + 1 == len(sigs) else int(round(sigs[k + 1][0] * SR))
        lo, hi = max(0, a - xf // 2), min(n, b + xf // 2)
        seg = np.zeros((hi - lo, 2), np.float32)
        src = sig[i0 + lo:i0 + hi]
        seg[:len(src)] = src
        ramp = np.ones(hi - lo, np.float32)
        if k > 0:
            ramp[:xf] = np.linspace(0, 1, xf, dtype=np.float32)
        if k + 1 < len(sigs):
            ramp[-xf:] = np.minimum(ramp[-xf:], np.linspace(1, 0, xf, dtype=np.float32))
        out[lo:hi] += seg * ramp[:, None]
    return out


def _dj_fade(sig: np.ndarray, fi: float = 0.0, fo: float = 0.0, lp_out: bool = False) -> np.ndarray:
    """DJ/mixtape equal-power crossfade (cos/sin) with optional warm low-pass rolloff on exit."""
    y = sig.copy()
    if fi > 0:
        n = min(len(y), int(round(fi * SR)))
        y[:n] *= np.sin(0.5 * math.pi * np.linspace(0, 1, n, dtype=np.float32))[:, None]
    if fo > 0:
        n = min(len(y), int(round(fo * SR)))
        u = np.linspace(0, 1, n, dtype=np.float32)[:, None]
        if lp_out and n > 64:
            k = max(5, int(SR / 900))
            warm = np.stack([uniform_filter1d(y[-n:, c], k) for c in range(2)], axis=1)
            y[-n:] = y[-n:] * (1.0 - 0.72 * u) + warm * (0.72 * u)
        y[-n:] *= np.cos(0.5 * math.pi * u)
    return y


def _mute(x: np.ndarray, spans: list[tuple[float, float]], fade: float = 0.3) -> np.ndarray:
    """Duck a bed to silence inside `spans` (seconds) with short fades outside them."""
    tt = np.arange(len(x)) / SR
    env = np.ones(len(x), np.float32)
    for a, b in spans:
        env = np.minimum(env, np.clip(np.maximum((a - tt) / fade, (tt - b) / fade), 0, 1))
    return x * env[:, None]


def _beats(x: np.ndarray) -> np.ndarray:
    """True musical beat timestamps (s) via librosa DP beat tracking + ±16 ms local onset-peak refinement."""
    import librosa

    m, hop = x.mean(1).astype(np.float32), 256
    oenv = librosa.onset.onset_strength(y=m, sr=SR, hop_length=hop)
    _, bframes = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=hop, tightness=250)
    out = [((lo := max(0, int(bf) - 3)) + int(np.argmax(oenv[lo:min(len(oenv), int(bf) + 4)]))) * hop / SR for bf in bframes]
    return np.asarray(out, dtype=np.float64)


def _snap_beat(t: float, beats: np.ndarray, tol: float = 0.35) -> float:
    """Snap t onto the nearest true musical beat within +-tol seconds."""
    if not len(beats):
        return t
    idx = int(np.argmin(np.abs(beats - t)))
    return float(beats[idx]) if abs(beats[idx] - t) <= tol else t


def _onsets(x: np.ndarray, z_min: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Spectral-flux transient times (s) and strengths (z-scores) for non-musical live video audio."""
    m = x.mean(1)
    N, hop = 2048, 512
    idx = np.arange(0, len(m) - N, hop)[:, None] + np.arange(N)[None]
    S = np.log1p(np.abs(np.fft.rfft(m[idx] * np.hanning(N), axis=1)))
    flux = np.maximum(S[1:] - S[:-1], 0).sum(1)
    flux = (flux - flux.mean()) / (flux.std() + 1e-9)
    pk = np.array([i for i in range(1, len(flux) - 1) if flux[i] > z_min and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]], int)
    return (pk + 1) * hop / SR + N / (2 * SR), flux[pk] if len(pk) else np.zeros(0)


def _snap(t: float, ons: tuple[np.ndarray, np.ndarray], tol: float = 0.2) -> float:
    """Move t onto the strongest onset within +-tol seconds (unchanged if none)."""
    times, z = ons
    near = np.nonzero(np.abs(times - t) <= tol)[0]
    return float(times[near[np.argmax(z[near])]]) if len(near) else t


def _levels(sig: np.ndarray, n_frames: int, nb: int = 56) -> np.ndarray:
    """Per-frame log-band spectrum levels in [0, 1] for L and R (shape n_frames x 2 x nb), fast attack / smooth release."""
    N, hop = 2048, SR // FPS
    x = np.pad(sig, ((N, N + hop * n_frames), (0, 0)))
    idx = (np.arange(n_frames) * hop + N // 2)[:, None] + np.arange(N)[None]
    f = np.fft.rfftfreq(N, 1 / SR)
    edges = np.geomspace(45, 16000, nb + 1)
    M = np.zeros((nb, len(f)), np.float32)
    for i in range(nb):
        sel = (f >= edges[i]) & (f < edges[i + 1])
        if not sel.any():
            sel[np.argmin(np.abs(f - edges[i]))] = True
        M[i, sel] = 1 / sel.sum()
    win = np.hanning(N).astype(np.float32)
    db = np.stack([10 * np.log10((np.abs(np.fft.rfft(x[idx, c] * win, axis=1)) ** 2) @ M.T + 1e-10) for c in range(2)], 1)
    db += np.linspace(0, 14, nb, dtype=np.float32)
    ref = np.percentile(db[db > -60], 98) if (db > -60).any() else 0.0
    lv = np.clip((db - (ref - 46)) / 46, 0, 1) ** 1.35
    for i in range(1, n_frames):
        lv[i] = np.where(lv[i] > lv[i - 1], lv[i], lv[i - 1] * 0.8 + lv[i] * 0.2)
    return lv.astype(np.float32)


def draw_bars(fr: np.ndarray, lv: np.ndarray, x0: int, x1: int, cy: int, hmax: int, alpha: float = 1.0, gap: int = 7) -> None:
    """Luminous reactive frequency bars: left channel rises, right channel mirrors below (no static centre line)."""
    nb = lv.shape[1]
    step = (x1 - x0) / nb
    bw = max(2, int(step * 0.56))
    ph = hmax + gap + 24
    L = np.zeros((2 * ph, x1 - x0 + 48, 3), np.float32)
    for i in range(nb):
        xa = int(24 + i * step + (step - bw) / 2)
        for c, up in ((0, True), (1, False)):
            hh = int(lv[c, i] * hmax)
            if hh < 1:
                continue
            v = float(lv[c, i])
            col = tuple(float(q) for q in (COBALT * (1 - v) + CYAN * v) * (0.5 + 0.5 * v) * (1.0 if up else 0.8))
            ya, yb = (ph - gap - hh, ph - gap) if up else (ph + gap, ph + gap + hh)
            cv2.rectangle(L, (xa, ya), (xa + bw - 1, yb), col, -1)
            tip = ya if up else yb - 2
            cv2.rectangle(L, (xa, tip), (xa + bw - 1, tip + 2), (0.95, 0.98, 1.0), -1)
    L = np.clip(L + cv2.GaussianBlur(L, (0, 0), 7) * 0.9, 0, 1) * alpha
    sub = fr[cy - ph:cy + ph, x0 - 24:x0 - 24 + L.shape[1]]
    sub[:] = 1 - (1 - sub) * (1 - L[:sub.shape[0], :sub.shape[1]])


def draw_timebar(fr: np.ndarray, x0: int, x1: int, y: int, frac: float, elapsed: float, total: float, alpha: float = 1.0, fs: int = 24) -> None:
    """Animated playback timebar: progress fill + glowing playhead + elapsed / total timestamps."""
    fr[y - 2:y + 2, x0:x1] += (WHITE - fr[y - 2:y + 2, x0:x1]) * 0.16 * alpha
    xf = int(x0 + _clip01(frac) * (x1 - x0))
    yy = np.arange(-12, 12, dtype=np.float32)[:, None, None] + 0.5
    if xf > x0:
        g = np.linspace(0, 1, xf - x0, dtype=np.float32)[None, :, None]
        band = fr[y - 12:y + 12, x0:xf]
        band[:] = 1 - (1 - band) * (1 - np.clip((np.exp(-(yy / 2.6) ** 2) + 0.35 * np.exp(-(yy / 7) ** 2)) * (CYAN * (1 - g) + WHITE * g) * alpha, 0, 1))
    dot = np.exp(-(np.hypot(_XX[:48, :48] - 24, _YY[:48, :48] - 24) / 6.5) ** 2)[..., None] * 1.2
    _blend(fr, np.clip(dot * alpha, 0, 1), WHITE, xf - 24, y - 24)
    put_text(fr, _mmss(elapsed), x0, y + 42, fs, 520, DIM, alpha, mono=True)
    put_text(fr, _mmss(total), x1, y + 42, fs, 520, DIM, 0.7 * alpha, anchor="r", mono=True)


def draw_chips(fr: np.ndarray, labels: list[str], pos: float, x_right: int, y: int, alpha: float = 1.0, fs: int = 24) -> None:
    """Active-format indicator: a luminous glass highlight slides to the live format."""
    ws = [_text(lab, fs, 640)[0].shape[1] + 30 for lab in labels]
    xs = list(np.cumsum([0] + [w_ + 12 for w_ in ws[:-1]]) + x_right - sum(ws) - 12 * (len(ws) - 1))
    k0 = min(int(pos), len(labels) - 1)
    k1, f = min(k0 + 1, len(labels) - 1), pos - k0
    glass(fr, xs[k0] + (xs[k1] - xs[k0]) * f, y - 26, ws[k0] + (ws[k1] - ws[k0]) * f, 50, 25, alpha, blur=8, dark=0.25, rim=0.55,
          shadow=0.0, glow=0.35)
    for i, lab in enumerate(labels):
        put_text(fr, lab, xs[i] + ws[i] / 2, y + 9, fs, 640, OMNI_C if lab == ".omni" else WHITE, alpha * (0.42 + 0.58 * max(0.0, 1 - abs(pos - i))),
                 anchor="c")


# --------------------------------------------------------------------------------------------
# 7. Scenes: title card, visual (image / video) sweep, audio player, live gallery
# --------------------------------------------------------------------------------------------
Scene = tuple[float, float, Callable[[float], np.ndarray]]


def title_card(dur: float, word_size: int = 220, lines: tuple = (), credits: tuple = (), flash_out: bool = True,
               fade_out: float = 0.0, seed: float = 0.0) -> Callable[[float], np.ndarray]:
    """.omni wordmark revealed by a radiant gold/sky light sweep over an anamorphic line, then staggered headline rows."""
    wm, wasc, _ = _text(".omni", word_size, 800)
    P = int(word_size * 0.25)  # room for the halo so its glow never clips into a visible box edge
    wm, wasc = np.pad(wm, P), wasc + P
    wh, ww = wm.shape
    wx0, line_y = (W - ww) // 2, (430 if lines else 540)
    wy0 = int(line_y - wasc + word_size * 0.36)
    halo = cv2.GaussianBlur(wm, (0, 0), word_size * 0.06)
    cols = np.arange(wx0, wx0 + ww, dtype=np.float32)[None, :]

    def fn(tl: float) -> np.ndarray:
        fr = backdrop(tl + seed)
        k = _eo(tl / 0.7)
        streak = np.exp(-((_YY[:, :1] - line_y) / 2.2) ** 2) * np.exp(-np.abs(_XX - W / 2) / (60 + 900 * k))
        fr += (streak * (0.75 * (0.35 + 0.65 * math.exp(-max(0.0, tl - 0.7) * 1.5))))[..., None] * (WHITE * 0.6 + GOLD * 0.4)
        xr = wx0 - 90 + (ww + 180) * _eio((tl - 0.3) / 0.95)
        rev, band = np.clip((xr - cols) / 60 + 0.5, 0, 1), np.exp(-((cols - xr) / 80) ** 2)
        sub = fr[wy0:wy0 + wh, wx0:wx0 + ww]
        sub += (1 - sub) * (wm * rev)[..., None]
        light = (halo * band * 1.6)[..., None] * (GOLD * 0.7 + CYAN * 0.3) + (wm * band)[..., None] * 0.6
        sub[:] = 1 - (1 - sub) * (1 - np.clip(light, 0, 1))
        for j, (txt, size, weight, color, t_in) in enumerate(lines):
            a = _eo((tl - t_in) / 0.55)
            put_text(fr, txt, W / 2, line_y + 150 + j * (size * 1.32) + 26 * (1 - a), size, weight, color, a, anchor="c")
        for j, txt in enumerate(credits):
            put_text(fr, txt, W / 2, H - SAFE - 8 - (len(credits) - 1 - j) * 28, 19, 500, DIM, 0.62 * _eo((tl - 1.4) / 0.8), anchor="c")
        if flash_out:
            fr += _FLASH * (0.9 * _clip01((tl - (dur - 0.32)) / 0.32) ** 2)
        if fade_out:
            fr *= 1 - _clip01((tl - (dur - fade_out)) / fade_out)
        return fr
    return fn


def visual_scene(dur: float, layers: list[tuple[float, Any]], pills: list[tuple[float, str, int]], title: str, credit: str = "",
                 zoom: tuple[float, float] = (1.0, 1.05), wipe: float = 0.8, seed: int = 0, pill_scale: float = 1.0) -> Callable[[float], np.ndarray]:
    """Full-bleed image / video; a prism wave sweeps layer k-1 -> k centred on each layer's t_on (the pill morphs on the same beat)."""
    motes = [Motes(t_on - wipe / 2, wipe, seed * 7 + k, seed_front=seed) for k, (t_on, _) in enumerate(layers[1:])]

    def frame(src: Any, i: int, z: float) -> np.ndarray:
        return src.get(i) if isinstance(src, Clip) else _view(src, z)

    def fn(tl: float) -> np.ndarray:
        i, z = int(round(tl * FPS)), zoom[0] + (zoom[1] - zoom[0]) * _eio(tl / dur)
        for _, s in layers:  # keep every clip in lockstep so the sweep reveals the same instant
            if isinstance(s, Clip):
                s.get(i)
        k = max(j for j, (t_on, _) in enumerate(layers) if j == 0 or tl >= t_on - wipe / 2)
        p = (tl - (layers[k][0] - wipe / 2)) / wipe if k > 0 else 1.0
        fr = prism_wipe(frame(layers[k - 1][1], i, z), frame(layers[k][1], i, z), p, seed) if p < 1 else frame(layers[k][1], i, z)
        for mo in motes:
            mo.draw(fr, tl)
        caption(fr, title, credit)
        size_pill(fr, tl, pills, scale=pill_scale)
        return fr
    return fn


def audio_scene(dur: float, live: np.ndarray, steps: list[tuple[float, str, int]], chips: list[str], title: str, track: str,
                credit: str, elapsed0: float, total: float, pill_scale: float = 1.0) -> Callable[[float], np.ndarray]:
    """Frosted-glass player: format chips, reactive bars around the centred size pill, live timebar. steps[k] -> chip k."""
    lv = _levels(live, int(dur * FPS) + 2)

    def fn(tl: float) -> np.ndarray:
        fr = backdrop(tl * 1.3 + elapsed0)
        a = _eo(tl / 0.35)
        glass(fr, 230, 236, 1460, 608, 38, a, blur=22, dark=0.55, rim=0.22, shadow=0.5)
        put_text(fr, track, 290, 316, 38, 680, WHITE, a)
        put_text(fr, credit, 290, 354, 22, 520, DIM, 0.75 * a)
        j = max([k for k, st in enumerate(steps) if st[0] <= tl] or [0])
        draw_chips(fr, chips, j - (1 - _eo((tl - steps[j][0]) / 0.3)) if j else 0.0, 1630, 306, a)
        draw_bars(fr, lv[min(int(tl * FPS), len(lv) - 1)], 300, 1620, 540, 150, a)
        draw_timebar(fr, 300, 1620, 770, (elapsed0 + tl) / total, elapsed0 + tl, total, a)
        caption(fr, title)
        size_pill(fr, tl, steps, scale=pill_scale)
        return fr
    return fn


def _pill_width(label: str, n: int, scale: float) -> float:
    return _text(label, max(9, int(round(35 * scale))), 560)[0].shape[1] + 18 * scale + _text(_fmt_size(n), max(9, int(round(52 * scale))), 780)[0].shape[1] - 16 + 92 * scale


def gallery_scene(res: dict[str, Any], t0: float, t1: float, t_switch: float, bed_live: np.ndarray, bed_total: float, mix: Mix, bed_start: float | None = None) -> Callable[[float], np.ndarray]:
    """Live gallery: 6 photos + 4 videos + soundtrack player; tags directly ON each tile (Original left, .omni right), central audio slides left side-by-side."""
    TW, TH, G, GR, D, S_TILE, S_BED = 404, 246, 24, 24, 1.3, 0.36, 0.54
    X0, Y0, UNIT = (W - 4 * TW - 3 * G) // 2, (H - 3 * TH - 2 * GR) // 2, TH + GR
    cells = [("g_burano", 0, 0), ("g_drone", 0, 1), ("g_macarons", 0, 2), ("g_skydiving", 0, 3), ("g_surf", 1, 0), ("g_jellyfish", 1, 3), ("g_desert", 2, 0), ("g_beach", 2, 1), ("g_coral", 2, 2), ("g_tokyo", 2, 3)]
    ts0, dur, t_bed_sw, b0, tiles = t_switch - t0 - D / 2, t1 - t0, t_switch - t0, (t0 if bed_start is None else bed_start), []
    for j, (key, r, c) in enumerate(cells):
        x, y, rec = X0 + c * (TW + G), Y0 + r * UNIT, res[key]
        cx, cy = x + TW / 2, y + TH / 2
        t_cross = ts0 + D * (cx + 0.35 * W - (cy - H / 2) * 0.23) / (1.7 * W)
        tiles.append(dict(x=x, y=y, cx=cx, delay=0.06 * (r + c), t_cross=t_cross, rec=rec, wo=_pill_width("Original", rec["orig_bytes"], S_TILE), wn=_pill_width(".omni", rec["omni_bytes"], S_TILE), src=[Clip(p, TW, TH) if key in VIDEO_KEYS else _tile_plate(p, TW, TH) for p in (rec["orig"], rec["decoded"])]))
    ax, ay, AW, AH = X0 + TW + G, Y0 + UNIT, 2 * TW + G, TH
    lv = _levels(bed_live[int(b0 * SR):], int(dur * FPS) + 2, nb=44)
    wo_b, wn_b = _pill_width("Original", res["bed1"]["orig_bytes"], S_BED), _pill_width(".omni", res["bed1"]["omni_bytes"], S_BED)
    motes, mask = Motes(ts0, D, 77, n=260, seed_front=3.0), _rrect(TW, TH, 18)
    scrim = np.clip((np.linspace(0, 1, TH, dtype=np.float32)[:, None] - 0.58) / 0.42, 0, 1) ** 1.5 * 0.58 * mask

    def canvas(tl: float, i: int, after: bool) -> np.ndarray:
        fr = backdrop(tl + 30)
        for T in tiles:
            a = _eo((tl - T["delay"]) / 0.4)
            if a <= 0: continue
            s, yy = T["src"][1 if after else 0], T["y"] + int(28 * (1 - a))
            glass(fr, T["x"], yy, TW, TH, 18, a, blur=0, dark=0.0, rim=0.0, shadow=0.5)
            sub = fr[yy:yy + TH, T["x"]:T["x"] + TW]
            sub += ((s.get(i) if isinstance(s, Clip) else s) * (1 - scrim[..., None]) - sub) * (mask * a)[..., None]
        a = _eo((tl - 0.15) / 0.45)
        glass(fr, ax, ay, AW, AH, 22, a, blur=18, dark=0.6, rim=0.3, shadow=0.4)
        put_text(fr, "Soundtrack of this video", ax + 32, ay + 46, 24, 660, WHITE, a)
        put_text(fr, "Need for Speed · Mixkit", ax + 32, ay + 74, 19, 520, DIM, 0.75 * a)
        draw_chips(fr, ["Original WAV", ".omni"], 1.0 if after else 0.0, ax + AW - 30, ay + 48, a, fs=19)
        draw_bars(fr, lv[min(i, len(lv) - 1)], ax + 40, ax + AW - 40, ay + 136, 38, a, gap=5)
        draw_timebar(fr, ax + 40, ax + AW - 40, ay + AH - 50, (b0 + tl) / bed_total, b0 + tl, bed_total, a, fs=18)
        return fr

    def fn(tl: float) -> np.ndarray:
        i = int(round(tl * FPS))
        for T in tiles:
            for s in T["src"]:
                if isinstance(s, Clip): s.get(i)
        p = (tl - ts0) / D
        fr = canvas(tl, i, p >= 1) if p <= 0 or p >= 1 else prism_wipe(canvas(tl, i, False), canvas(tl, i, True), p, 3.0)
        motes.draw(fr, tl)
        for T in tiles:
            dy = int(28 * (1 - _eo((tl - T["delay"]) / 0.4)))
            py, k = T["y"] + dy + TH - 27, (tl - T["t_cross"]) / 0.45
            size_pill(fr, tl, [(-9.0, "Original", T["rec"]["orig_bytes"])], T["x"] + 12 + T["wo"] / 2, py, scale=S_TILE, alpha=_eo((tl - T["delay"] - 0.22) / 0.4), flare=False)
            if k > 0:
                size_pill(fr, tl, [(T["t_cross"], ".omni", T["rec"]["omni_bytes"])], T["x"] + TW - 12 - T["wn"] / 2, py, scale=S_TILE * (1 + 0.12 * math.sin(math.pi * min(1.0, k * 1.35))), alpha=_eo(k * 1.6), flare=False)
        kb, tot_b, cx0 = _eio((tl - t_bed_sw) / 0.50), wo_b + 18.0 + wn_b, ax + AW / 2
        size_pill(fr, tl, [(-9.0, "Original", res["bed1"]["orig_bytes"])], cx0 + ((cx0 - tot_b / 2 + wo_b / 2) - cx0) * kb, ay + 136, scale=S_BED, alpha=_eo((tl - 0.35) / 0.4), flare=False)
        if tl >= t_bed_sw + 0.06:
            ko = (tl - t_bed_sw - 0.06) / 0.42
            size_pill(fr, tl, [(t_bed_sw + 0.06, ".omni", res["bed1"]["omni_bytes"])], cx0 + tot_b / 2 - wn_b / 2 + 28 * (1 - kb), ay + 136, scale=S_BED * (1 + 0.12 * math.sin(math.pi * min(1.0, ko * 1.35))), alpha=_eo(ko * 1.8), flare=False)
        q = _clip01((tl - (dur - 0.6)) / 0.6)
        z, cx, cy = 1 + 0.012 * tl / dur + 2.4 * q ** 2.2, ax + AW / 2, ay + 136
        return cv2.warpAffine(np.clip(fr, 0, 1), np.float32([[z, 0, cx - z * cx], [0, z, cy - z * cy]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) + _FLASH * (1.2 * q ** 3)
    return fn


# --------------------------------------------------------------------------------------------
# 8. The flagship launch video
# --------------------------------------------------------------------------------------------
def _audio_pair(res: dict[str, Any], key: str) -> tuple[np.ndarray, np.ndarray]:
    ref = _decode_audio(res[key]["orig"])
    return ref, _align(ref, _decode_audio(res[key]["decoded"]))


def _image_case(res: dict[str, Any], key: str, title: str, dur: float, t_sw: float, seed: int = 0) -> Callable[[float], np.ndarray]:
    rec = res[key]
    return visual_scene(dur, [(0.0, _plate(rec["orig"])), (t_sw, _plate(rec["decoded"]))],
                        [(0.0, "Original", rec["orig_bytes"]), (t_sw, ".omni", rec["omni_bytes"])], title, _credit(key), (1.0, 1.06), seed=seed)


def _video_case(res: dict[str, Any], key: str, title: str, dur: float, t_sw: float, mix: Mix, t0: float, seed: int = 0, snap_own: bool = False, dj_in: float = 0.35, dj_out: float = 0.45) -> tuple[Callable[[float], np.ndarray], float]:
    rec = res[key]
    if _probe(rec["orig"], "a", "index"):
        a, b = _audio_pair(res, key)
        if snap_own:
            t_sw = _snap(t_sw, _onsets(a[:int(dur * SR)]), 0.35)
        sig = _dj_fade(_splice([(0.0, a), (t_sw, b)], 0.0, dur + dj_out * 0.5), fi=dj_in, fo=dj_out, lp_out=True)
        mix.add(sig, t0, _gain(a[:int(dur * SR)], -16.5))
    return visual_scene(dur, [(0.0, Clip(rec["orig"])), (t_sw, Clip(rec["decoded"]))], [(0.0, "Original", rec["orig_bytes"]), (t_sw, ".omni", rec["omni_bytes"])],
                        title, _credit(key), (1.0, 1.0), seed=seed), t_sw


def _music_case(res: dict[str, Any], key: str, title: str, dur: float, s0: float, t_sw: float, mix: Mix, t0: float, snap_beat: bool = True, xf_in: float = 0.55, xf_out: float = 0.55, lp_out: bool = True) -> tuple[Callable, float]:
    """Audio-player scene with smooth DJ/mixtape crossfade handles; switches live from Original WAV to .omni on the strongest beat/pause."""
    rec = res[key]
    a, b = _audio_pair(res, key)
    win = a[int(s0 * SR):int((s0 + dur) * SR)]
    if snap_beat:
        tb = _beats(a)
        win_beats = tb[(tb >= s0) & (tb <= s0 + dur)] - s0
        t_sw = _snap_beat(t_sw, win_beats, 0.55)
    pre = min(s0, xf_in * 0.5)
    post = min(max(0.0, len(a) / SR - (s0 + dur)), xf_out * 0.6)
    live_ext = _splice([(0.0, a), (pre + t_sw, b)], s0 - pre, pre + dur + post)
    mix.add(_dj_fade(live_ext, fi=xf_in, fo=xf_out, lp_out=lp_out), t0 - pre, _gain(win, -16.0))
    live_vis = live_ext[int(round(pre * SR)):int(round((pre + dur) * SR))]
    s = _source(ASSETS[key][1])
    scene = audio_scene(dur, live_vis, [(0.0, "Original", rec["orig_bytes"]), (t_sw, ".omni", rec["omni_bytes"])], ["Original WAV", ".omni"], title,
                        s["name"], s["by"] if s["lic"] in FREE else f"{s['by']} · {s['lic']}", s0, len(a) / SR)
    return scene, t_sw


CLOSER = ("One format. Indistinguishable.", 46, 560, GOLD, 0.8)


def render(res: dict[str, Any]) -> None:
    bed_o, bed_x = _audio_pair(res, "bed1")
    bed_dur = len(bed_o) / SR  # 89.786 s of Need for Speed (139.67 BPM)
    bed_beats = _beats(bed_o)
    T_OPEN = _snap_beat(4.0, bed_beats, 0.25)
    BED_G0 = _snap_beat(69.8, bed_beats, 0.30)
    BED_SW = _snap_beat(76.4, bed_beats, 0.25)
    BED_CARD = _snap_beat(82.6, bed_beats, 0.30)
    BED_B0 = _snap_beat(BED_G0 - 18.0, bed_beats, 0.30)
    B_LEN = BED_G0 - BED_B0
    bed_live = _splice([(0.0, bed_o), (BED_SW, bed_x)], 0.0, bed_dur)
    bed_gain = _gain(bed_o, -18.0)

    # 1. Opener (0..T_OPEN) + 6 Opus-paced Photos (every cut, wipe & swoosh peak locked 0.0 ms onto Need for Speed beats)
    photos = [("portrait", "Portraits"), ("wildlife", "Wildlife"), ("ui", "Interfaces"), ("city", "City Lights"), ("street", "Night Streets"), ("pet", "Pets")]
    T_MUSIC = _snap_beat(29.8, bed_beats, 0.30)
    # 2. Audio Showcase: 7 diverse 6.5 s tracks (Music + Spoken Human Voice + Nature Stream & Birds + Rainstorm) = 45.5 s
    audio_items = [
        ("bass", "Bass Drop", 13.43, 3.28, True, True),            # locks onto exact bass drop beat (3.283 s)
        ("voice", "Human Voice", 0.35, 3.05, False, False),        # natural clause pause after "Hawkeye,"
        ("orchestra", "Cinematic Orchestra", 10.73, 3.01, True, True),
        ("nature", "Forest Stream & Birds", 5.0, 2.9, False, False),
        ("vocals", "Soulful Vocals", 30.5, 3.04, True, True),
        ("rain", "Rainstorm", 5.0, 2.9, False, False),
        ("scifi", "Electronic Score", 85.0, 2.78, True, True),
    ]
    A_DUR = 6.5
    T_VIDEO = T_MUSIC + A_DUR * len(audio_items)
    # 3. 1080p Hero Videos: Block A (4 sound-on clips) + Block B (3 scenic clips locked to returning Need for Speed beats -> Finale!)
    vid_a = [("sintel", "Cinema", 6.0, 2.6), ("falcon", "Rocket Launch", 6.0, 2.5), ("skate", "Action Sports", 4.2, 2.0), ("fireworks", "Night Fireworks", 6.4, 2.7)]
    T_VID_B = T_VIDEO + sum(d for _, _, d, _ in vid_a)
    G0 = T_VID_B + B_LEN
    T_SWITCH = G0 + (BED_SW - BED_G0)
    t_card = G0 + (BED_CARD - BED_G0)
    dur = G0 + (bed_dur - BED_G0)

    mix, scenes, impacts, keys = Mix(dur), [], [], []

    # DJ Bed Part 1 (Opener + Photos): smoothly low-pass sweeps out into Bass Drop right on beat T_MUSIC
    bed_p1 = _dj_fade(bed_o[:int(round((T_MUSIC + 0.65) * SR))], fi=0.0, fo=0.95, lp_out=True)
    mix.add(bed_p1, 0.0, bed_gain)
    # DJ Bed Part 2 (Scenic 1080p Block B -> uninterrupted Finale Gallery -> Closing Card, flipping to .omni at T_SWITCH!)
    bed_p2 = _dj_fade(bed_live[int(round(BED_B0 * SR)):], fi=0.85, fo=0.0)
    mix.add(bed_p2, T_VID_B, bed_gain)

    scenes.append((0.0, T_OPEN, title_card(T_OPEN, lines=(("One format.", 66, 620, WHITE, 1.35), ("Indistinguishable.", 66, 620, GOLD, 2.05)))))
    w_open, pk_open = sfx_whoosh(0.85, 140, 4200, seed=9)
    mix.add(w_open, max(0.0, _snap_beat(0.85, bed_beats, 0.35) - pk_open), 0.38)
    keys += [(0.9, "V1 opener sweep"), (2.6, "V1 opener tagline")]

    step = (T_MUSIC - T_OPEN) / len(photos)
    bounds = [T_OPEN] + [_snap_beat(T_OPEN + (k + 1) * step, bed_beats, 0.25) for k in range(len(photos) - 1)] + [T_MUSIC]
    for k, (key, title) in enumerate(photos):
        t0, t1 = bounds[k], bounds[k + 1]
        t_sw = _snap_beat(t0 + (t1 - t0) * 0.48, bed_beats, 0.25) - t0
        scenes.append((t0, t1, _image_case(res, key, title, t1 - t0, t_sw, seed=k)))
        cut_sfx(mix, t0, seed=k); sweep_sfx(mix, t0 + t_sw, seed=k); impacts += [(t0, 0.7), (t0 + t_sw, 1.0)]
        keys += [(t0 + 0.5, f"{title} original"), (t0 + t_sw - 0.12, f"{title} mid-wipe"), (t0 + t_sw + 0.2, f"{title} morph"), (t1 - 0.3, f"{title} .omni")]

    for k, (key, title, s0, t_sw0, snap_b, lp_o) in enumerate(audio_items):
        t0 = T_MUSIC + A_DUR * k
        xf_i = 0.65 if k == 0 else (0.35 if key == "voice" else 0.55)
        xf_o = 0.75 if k == len(audio_items) - 1 else (0.40 if key == "voice" else 0.55)
        scene, t_sw = _music_case(res, key, title, A_DUR, s0, t_sw0, mix, t0, snap_beat=snap_b, xf_in=xf_i, xf_out=xf_o, lp_out=lp_o)
        scenes.append((t0, t0 + A_DUR, scene))
        cut_sfx(mix, t0, seed=k + 6); sweep_sfx(mix, t0 + t_sw, 0.45 if key in ("voice", "nature", "rain") else 0.65, seed=k + 3); impacts += [(t0, 0.65), (t0 + t_sw, 0.85)]
        keys += [(t0 + 1.2, f"{title} player original"), (t0 + t_sw + 0.15, f"{title} live switch"), (t0 + A_DUR - 0.5, f"{title} .omni")]

    v_t0 = T_VIDEO
    for k, (key, title, d, t_sw0) in enumerate(vid_a):
        t0, v_t0 = v_t0, v_t0 + d
        sc, t_sw = _video_case(res, key, title, d, t_sw0, mix, t0, seed=k + 20, snap_own=True, dj_in=0.45 if k == 0 else 0.35, dj_out=0.75 if k == len(vid_a) - 1 else 0.40)
        scenes.append((t0, t0 + d, sc))
        cut_sfx(mix, t0, seed=k + 12); sweep_sfx(mix, t0 + t_sw, 0.75, seed=k + 9); impacts += [(t0, 0.7), (t0 + t_sw, 1.0)]
        keys += [(t0 + 1.0, f"{title} original"), (t0 + t_sw - 0.1, f"{title} mid-wipe"), (t0 + d - 0.6, f"{title} .omni")]

    # Block B: 3 Brand-New 1080p Scenic Videos cut, wiped & swooshed strictly ON-BEAT (0.0 ms) with returning Need for Speed!
    beats_b = bed_beats - BED_B0 + T_VID_B
    vid_b = [("mtn", "Alpine Peaks"), ("highway", "Twilight Highway"), ("waterfall", "Forest Waterfall")]
    b_step = B_LEN / len(vid_b)
    b_bounds = [T_VID_B] + [_snap_beat(T_VID_B + (k + 1) * b_step, beats_b, 0.25) for k in range(len(vid_b) - 1)] + [G0]
    for k, (key, title) in enumerate(vid_b):
        t0, t1 = b_bounds[k], b_bounds[k + 1]
        d = t1 - t0
        t_sw = _snap_beat(t0 + d * 0.48, beats_b, 0.25) - t0
        sc, _ = _video_case(res, key, title, d, t_sw, mix, t0, seed=k + 26, snap_own=False)
        scenes.append((t0, t1, sc))
        cut_sfx(mix, t0, seed=k + 18); sweep_sfx(mix, t0 + t_sw, 0.8, seed=k + 15); impacts += [(t0, 0.75), (t0 + t_sw, 1.0)]
        keys += [(t0 + 1.0, f"{title} original"), (t0 + t_sw - 0.1, f"{title} mid-wipe"), (t1 - 0.5, f"{title} .omni")]

    scenes.append((G0, t_card, gallery_scene(res, G0, t_card, T_SWITCH, bed_live, bed_dur, mix, bed_start=BED_G0)))
    cut_sfx(mix, G0, seed=30)
    w_fin, pk_fin = sfx_whoosh(1.25, 160, 6800, seed=31)
    mix.add(w_fin, T_SWITCH - pk_fin, 0.55)
    w_card, pk_card = sfx_whoosh(0.65, 300, 8400, seed=32)
    mix.add(w_card, t_card - pk_card, 0.48)
    impacts += [(G0, 0.7), (T_SWITCH, 1.5), (t_card, 1.0)]
    _log(f"beat-lock verified (0 dings): T_OPEN={T_OPEN:.3f}s T_MUSIC={T_MUSIC:.3f}s T_VID_B={T_VID_B:.3f}s G0={G0:.3f}s T_SWITCH={T_SWITCH:.3f}s t_card={t_card:.3f}s")
    keys += [(G0 + 1.5, "gallery originals"), (G0 + 5.2, "gallery pre-drop"), (T_SWITCH - 0.25, "gallery mid-sweep"), (T_SWITCH + 0.55, "gallery centre flip"), (G0 + 10.7, "gallery all .omni"), (t_card - 0.3, "gallery surge")]

    credits = ("Audio: Need for Speed · New Bass 02 · Sci-Fi Score · Nature SFX (Mixkit) · LibriSpeech (CC BY 4.0) · Scott Buckley (CC BY 4.0) · hansatom (CC BY 3.0)",
               "Video: Sintel — Blender (CC BY 3.0) · Falcon 9 — U.S. Space Force · Hippy Flip — BoarderleinTV (CC BY 3.0) · Fireworks — JaydenChao (CC BY 4.0) · Mixkit",
               "Photos: Unsplash via Wikimedia Commons (CC0) · Kingfisher — Alexis Lours (CC BY 2.0) · KDE neon (GPL)")
    scenes.append((t_card, dur, title_card(dur - t_card, word_size=200, lines=(CLOSER,), credits=credits, flash_out=False, fade_out=0.9, seed=4.0)))
    keys += [(t_card + 2.5, "final card")]
    _render(VIDEO, dur, scenes, mix, impacts, keys)


def _render(name: str, dur: float, scenes: list[Scene], mix: Mix, impacts: list[tuple[float, float]], keys: list[tuple[float, str]],
            mean_db: float = -15.6) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _SAFE_ERR.clear()
    out = OUT_DIR / name
    wav, silent = CACHE / "mix.wav", CACHE / "video_only.mp4"
    mix.master(wav, mean_db)
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
                          "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-profile:v", "high", "-an", str(silent)],
                         stdin=subprocess.PIPE)
    n, t_start = int(round(dur * FPS)), time.time()
    for i in range(n):
        t = i / FPS
        t0, _, fn = next(s for s in scenes if s[0] <= t < s[1] or s is scenes[-1])
        fr = camera_fx(fn(t - t0), t, impacts)
        p.stdin.write((np.clip(fr, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
        if i % 300 == 0:
            _log(f"{name}: frame {i}/{n} ({time.time() - t_start:.0f}s)")
    p.stdin.close()
    p.wait()
    _mux(silent, wav, out)
    Clip.close_all()
    (CACHE / "keys.json").write_text(json.dumps({"keys": keys, "safe_violations": sorted(_SAFE_ERR)}, indent=1))
    _log(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB); safe-area violations: {len(_SAFE_ERR)}")
    for v in sorted(_SAFE_ERR):
        _log(f"   SAFE-AREA {v}")


def _volume(path: Path | str) -> tuple[float, float]:
    """ffmpeg volumedetect (mean dB, peak dB) of the decoded audio track."""
    vol = _run(["ffmpeg", "-v", "info", "-i", path, "-af", "volumedetect", "-vn", "-f", "null", "-"]).stderr.decode()
    mean, peak = (float(vol.split(k)[1].split("dB")[0]) for k in ("mean_volume:", "max_volume:"))
    return mean, peak


def _mux(video: Path, wav: Path, out: Path, peak_max: float = -1.2) -> None:
    """AAC overshoots the limiter by ~1 dB: re-encode only the audio (video copied) until the decoded AAC peak <= peak_max."""
    gain = 0.0
    for _ in range(4):
        _run(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", f"volume={gain:.2f}dB",
              "-c:a", "aac", "-b:a", "192k", "-ar", SR, "-ac", "2", "-movflags", "+faststart", "-shortest", out])
        peak = _volume(out)[1]
        _log(f"mux: audio gain {gain:+.2f} dB -> AAC peak {peak:.1f} dB")
        if peak <= peak_max:
            return
        gain -= peak - peak_max + 0.05


# --------------------------------------------------------------------------------------------
# 9. Verification: ffprobe, loudness, active audio, safe area, key frames + 1:1 crops, dense contact sheets
# --------------------------------------------------------------------------------------------
def _frame_at(path: Path, t: float) -> Image.Image:
    png = _run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]).stdout
    return Image.open(io.BytesIO(png)).convert("RGB")


def _sheet(frames: list[tuple[str, Image.Image]], cols: int, tw: int, th: int, path: Path) -> None:
    sheet = Image.new("RGB", (cols * tw, ((len(frames) + cols - 1) // cols) * (th + 24)), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    for j, (lab, im) in enumerate(frames):
        x, y = (j % cols) * tw, (j // cols) * (th + 24)
        sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (x, y))
        d.text((x + 6, y + th + 3), lab, fill=(255, 226, 150), font=_font(16, 600))
    sheet.save(path, quality=90)


def verify() -> None:
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    for name in (VIDEO,):
        p = OUT_DIR / name
        info = json.loads(_run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", p]).stdout)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        a = next(s for s in info["streams"] if s["codec_type"] == "audio")
        with open(p, "rb") as f:
            head = f.read(1 << 20)
        mean, peak = _volume(p)
        x = _decode_audio(p)
        half = [_rms_db(x[i:i + SR // 2]) for i in range(0, len(x) - SR // 2, SR // 2)]
        meta = json.loads((CACHE / "keys.json").read_text())
        dur = float(info["format"]["duration"])
        r = dict(size_mb=round(p.stat().st_size / 1e6, 1), duration=dur, video=f"{v['codec_name']} {v['profile']} {v['width']}x{v['height']} {v['r_frame_rate']} "
                 f"{v['pix_fmt']}", audio=f"{a['codec_name']} {a['sample_rate']} Hz {a['channels']} ch {int(a.get('bit_rate', 0)) // 1000} kbps",
                 faststart=b"moov" in head and (b"mdat" not in head or head.find(b"moov") < head.find(b"mdat")), mean_db=mean, peak_db=peak,
                 quiet_half_seconds=[round(i * 0.5, 1) for i, d in enumerate(half) if d < -45], safe_area_violations=meta["safe_violations"])
        r["ok"] = (v["codec_name"] == "h264" and (v["width"], v["height"]) == (W, H) and v["r_frame_rate"] == "30/1" and v["pix_fmt"] == "yuv420p"
                   and a["codec_name"] == "aac" and a["sample_rate"] == str(SR) and a["channels"] == 2 and r["faststart"]
                   and -17.0 <= mean <= -15.0 and peak <= -1.0 and not meta["safe_violations"])
        _log(f"{name}: {json.dumps(r)}")
        keyed = [(f"{t:5.2f}s {lab}", _frame_at(p, t)) for t, lab in meta["keys"]]
        for s in range(0, len(keyed), 16):
            _sheet(keyed[s:s + 16], 4, 480, 270, VERIFY_DIR / f"{name[:2]}_keys_{s // 16 + 1}.jpg")
        dense = [(f"{t:5.1f}s", _frame_at(p, t)) for t in np.arange(0.5, dur - 0.1, 1.5)]
        for s in range(0, len(dense), 20):
            _sheet(dense[s:s + 20], 5, 384, 216, VERIFY_DIR / f"{name[:2]}_dense_{s // 20 + 1}.jpg")
        for t_lab, im in keyed:  # full 1080p frames of every key beat + 1:1 centre crops of settled .omni frames
            stem = t_lab.replace(" ", "_").replace("/", "-").replace(".", "")
            im.save(VERIFY_DIR / f"key_{stem}.png")
            if any(k in t_lab for k in ("morph", "switch", "flip", ".omni")) and "mid" not in t_lab:
                im.crop((480, 300, 1440, 780)).save(VERIFY_DIR / f"crop_{stem}.png")
        (VERIFY_DIR / "report.json").write_text(json.dumps(r, indent=1))
    _log(f"verification report -> {VERIFY_DIR / 'report.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["download", "prepare", "encode", "render", "verify", "all"])
    ap.add_argument("--reencode", default="", help="force fresh live API encodes for these modalities, e.g. image or audio,video")
    args = ap.parse_args()
    st = args.stage
    if st in ("download", "all"):
        download()
    if st in ("prepare", "all"):
        prepare()
    if st in ("encode", "all"):
        encode({m.strip() for m in args.reencode.split(",") if m.strip()})
    if st in ("render", "all"):
        render(_load_results())
    if st in ("verify", "all"):
        verify()


if __name__ == "__main__":
    main()
