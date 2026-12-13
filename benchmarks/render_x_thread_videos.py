#!/usr/bin/env python3
"""OmniCodec X-thread launch videos (1920x1080 @ 30 fps, H.264 + AAC 192k stereo 44.1 kHz).

  01_hero_omnicodec_showcase.mp4     ~90 s  photos -> music -> video -> live gallery finale
  02_edge_cases_stress_test.mp4      ~62 s  "Every Kind of Media. Zero Blind Spots."
  03_head_to_head_vs_all_codecs.mp4  ~55 s  quality-matched JPEG/WebP/AVIF, MP3/Opus, H.264/H.265

Honesty law: every size and every decoded image / audio / video on screen comes from actually running omnicodec
(newest V4 frontier weights, frozen in demo_stocks/viral_media/work/model_snapshot) and real Pillow / ffmpeg
(libmp3lame, libopus, libx264, libx265) on the free stock media listed in SOURCES.

  .venv/bin/python benchmarks/render_x_thread_videos.py --stage all
  .venv/bin/python benchmarks/render_x_thread_videos.py --stage render --only 2
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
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
RAW, IMG, AUD, VID, WORK = (MEDIA / d for d in ("raw", "images", "audio", "video", "work"))
SNAPSHOT = WORK / "model_snapshot"  # clone of models/ holding the newest trained V4 checkpoints
CALIB = WORK / "calib"
OUT_DIR = REPO / "x_demo_videos"
VERIFY_DIR = Path("/tmp/verify_x_demos")
RESULTS_JSON = WORK / "results.json"
W, H, FPS, SR = 1920, 1080, 30, 44100
SAFE = 100  # every text element sits >= 100 px from the frame edges
UA = "OmniCodecDemoBot/1.0 (https://github.com/evan1liu/omnicodec)"
CHROME = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
VIDEOS = ("01_hero_omnicodec_showcase.mp4", "02_edge_cases_stress_test.mp4", "03_head_to_head_vs_all_codecs.mp4")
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
    dict(raw="julia_set.jpg", title="File:Julia set (highres 01).jpg", by="Solkoll", lic="Public domain"),
    dict(raw="hk_night_street_cc0.jpg", title="File:Hong Kong night street.jpg", by="Wilfredo Rodríguez", lic="CC0"),
    dict(raw="siberian_cat_cc0_3840.jpg", title="File:Siberian portrait (Unsplash).jpg", by="Mona Magnussen", lic="CC0"),
    dict(raw="gal_burano_cc0.jpg", title="File:Burano, Venice, Italy (Unsplash).jpg", by="matthaeus", lic="CC0", width=2560),
    dict(raw="gal_skydiving_cc0.jpg", title="File:Skydiving (Unsplash).jpg", by="Jakob Owens", lic="CC0", width=2560),
    dict(raw="gal_macarons_cc0.jpg", title="File:Baher Khairy 2016-05-30 (Unsplash).jpg", by="Baher Khairy", lic="CC0", width=2560),
    dict(raw="gal_jellyfish_cc0.jpg", title="File:Ripley's Aquarium of Canada, Toronto, Canada (Unsplash Krh85nEqOQc).jpg", by="Tim Gouw",
         lic="CC0", width=2560),
    dict(raw="gal_beach_sunset_cc0.jpg", title="File:Sunset over beach (Unsplash).jpg", by="Charlie Hang", lic="CC0", width=2560),
    dict(raw="gal_desert_skies_cc0.jpg", title="File:Desert Skies (Unsplash).jpg", by="Jared Evans", lic="CC0", width=2560),
    dict(raw="qr_db_reiseplan_pd.jpg", title="File:SB Ihr Reiseplan EC 86 und EC 87 (2017).jpg", by="Mattes", lic="Public domain"),
    dict(raw="ui_libreoffice_suite_mpl2.png", title="File:LibreOffice 7.2.4.1 Writer Calc Impress and Draw screenshot.png",
         by="The Document Foundation", lic="MPL 2.0"),
    dict(raw="alpha_lens_sony_fe20_ccby4.png", title="File:Sony FE 20mm F1.8 G 20230506 HOF01543 RAW-Export.png", by="PantheraLeo1359531",
         lic="CC BY 4.0"),
    dict(raw="pixel_snowy_sunset_ccbysa4.png", title="File:SnowySunsetPixel9.png", by="MakerMan1", lic="CC BY-SA 4.0"),
    dict(raw="milky_way_eso_brunier_panorama_ccby4.jpg", title="File:ESO - Milky Way.jpg", by="ESO/S. Brunier", lic="CC BY 4.0"),
    dict(raw="blueprint_jf17_ccbysa4.png", title="File:JF-17 Thunder Blueprint (Updated).png", by="StickJockey786", lic="CC BY-SA 4.0"),
    dict(raw="bearded_man_cc0_2560.jpg", title="File:Bearded man smoking pipe-3013924.jpg", by="ThuyHaBich", lic="CC0", width=3840),
    dict(raw="neon_streets_aerial_cc0_3840.jpg", title="File:Neon streets (Unsplash).jpg", by="JINDONG H", lic="CC0", width=3840),
    dict(raw="sintel_trailer_1080p_ccby3.mp4", url="https://download.blender.org/durian/trailer/sintel_trailer-1080p.mp4",
         by="Blender Foundation", lic="CC BY 3.0"),
    dict(raw="falcon9_bluebird_pd.webm", title="File:Falcon 9 - BlueBird 8-10 Launch (1011935).webm", by="U.S. Space Force", lic="Public domain"),
    dict(raw="skate_hippy_flip_ccby3.webm", title="File:Hippy Flip on arms.webm", by="BoarderleinTV", lic="CC BY 3.0"),
    dict(raw="zhongshan_fireworks_ccby4_1080.webm", title="File:Close-up fireworks during Lunar New Year celebration in Zhongshan, China, 2026.webm",
         by="JaydenChao", lic="CC BY 4.0", deriv="1080p.vp9.webm"),
    dict(raw="screencast_categories_ccby4.webm", title="File:Add categories to your video.webm", by="Islahaddow", lic="CC BY 4.0"),
    *[dict(raw=f"mixkit_{i}.mp4", url=f"https://assets.mixkit.co/videos/{i}/{i}-1080.mp4", by="Mixkit", name=n, lic="Mixkit Free License")
      for i, n in ((44385, "Sunny beach in a dynamic drone shot"), (1076, "Surfer riding the waves"), (44373, "Sunset in an aerial shot over the sea"),
                   (4455, "Atop the city of Tokyo at night"), (4157, "Fireworks illuminating the beach sky"))],
    *[dict(raw=f"music/mixkit_{i}.mp3", url=f"https://assets.mixkit.co/music/{i}/{i}.mp3", by="Mixkit", name=n, lic="Mixkit Free License")
      for i, n in ((369, "Need for Speed"), (721, "New Bass 02"), (726, "Uplifting Bass"), (464, "Sci-Fi Score"), (318, "Thunder"))],
    dict(raw="music/mixkit_trap_electro_vibes_126.mp3", url="https://assets.mixkit.co/music/126/126.mp3", by="Mixkit", name="Trap Electro Vibes",
         lic="Mixkit Free License"),
    dict(raw="music/buckley_legionnaire_ccby4.mp3", url="https://archive.org/download/sb_legionnaire2022/sb_legionnaire2022.mp3",
         by="Scott Buckley", name="Legionnaire", lic="CC BY 4.0"),
    dict(raw="music/ccm_hansatom_paint_the_sky_ccby3.mp3", url="https://ccmixter.org/content/hansatom/hansatom_-_Paint_the_Sky.mp3",
         by="hansatom", name="Paint the Sky", lic="CC BY 3.0"),
    dict(raw="music/schlimbach_pride_and_glory_ccby4.wav", url="https://archive.org/download/pride-and-glory/Pride%20And%20Glory.wav",
         by="Frank Schlimbach", name="Pride and Glory", lic="CC BY 4.0"),
]

# key -> (codec input file, raw source, prep). The codec input IS the "Original" whose size is shown on screen.
#   image prep: None = exact stock file, int = max-side JPEG q95, "png1080" = 1920x1080 lossless PNG crop
#   audio prep: (start_s, dur_s | None) -> 44.1 kHz stereo PCM16 WAV, or "silence_floor"
#   video prep: (start_s, dur_s) -> 1920-wide H.264 CRF 16 master (<= 30 fps, + AAC 256k when the source has sound)
ASSETS: dict[str, tuple[Path, str | Path, Any]] = {
    "portrait": (IMG / "01_portrait_neon_boston.jpg", "neon_portrait_boston_cc0_3840.jpg", None),
    "wildlife": (IMG / "02_wildlife_kingfisher.jpg", "kingfisher_full.jpg", None),
    "ui": (IMG / "03_interface_kde_neon.png", "kde_neon6.png", None),
    "art": (IMG / "04_artwork_julia_set.jpg", "julia_set.jpg", None),
    "street": (IMG / "06_street_neon_hong_kong.jpg", "hk_night_street_cc0.jpg", None),
    "pet": (IMG / "08_cat_siberian.jpg", "siberian_cat_cc0_3840.jpg", 2560),
    "g_burano": (IMG / "g_burano.jpg", "gal_burano_cc0.jpg", None),
    "g_skydiving": (IMG / "g_skydiving.jpg", "gal_skydiving_cc0.jpg", None),
    "g_macarons": (IMG / "g_macarons.jpg", "gal_macarons_cc0.jpg", None),
    "g_jellyfish": (IMG / "g_jellyfish.jpg", "gal_jellyfish_cc0.jpg", None),
    "g_beach": (IMG / "g_beach_sunset.jpg", "gal_beach_sunset_cc0.jpg", None),
    "g_desert": (IMG / "g_desert_skies.jpg", "gal_desert_skies_cc0.jpg", None),
    "qr": (IMG / "e_qr_reiseplan.jpg", "qr_db_reiseplan_pd.jpg", None),
    "tinytext": (IMG / "e_ui_libreoffice.png", "ui_libreoffice_suite_mpl2.png", None),
    "alpha": (IMG / "e_alpha_lens.png", "alpha_lens_sony_fe20_ccby4.png", None),
    "pixel": (IMG / "e_pixel_snowy_sunset.png", "pixel_snowy_sunset_ccbysa4.png", None),
    "illusion": (IMG / "e_illusion_moire.png", REPO / "demo_stocks" / "adversarial" / "images" / "adv_05_optical_illusion_moire.png", None),
    "stars": (IMG / "e_milky_way.jpg", "milky_way_eso_brunier_panorama_ccby4.jpg", None),
    "blueprint": (IMG / "e_blueprint_jf17.png", "blueprint_jf17_ccbysa4.png", None),
    "h2h_portrait": (IMG / "h_portrait_1080.png", "bearded_man_cc0_2560.jpg", "png1080"),
    "h2h_city": (IMG / "h_city_1080.png", "neon_streets_aerial_cc0_3840.jpg", "png1080"),
    "bed1": (AUD / "v1_bed_need_for_speed.wav", "music/mixkit_369.mp3", (8.0, None)),
    "bass": (AUD / "new_bass_02.wav", "music/mixkit_721.mp3", (0.0, None)),
    "orchestra": (AUD / "legionnaire.wav", "music/buckley_legionnaire_ccby4.mp3", (0.0, None)),
    "vocals": (AUD / "paint_the_sky.wav", "music/ccm_hansatom_paint_the_sky_ccby3.mp3", (0.0, None)),
    "stereo": (AUD / "sci_fi_score.wav", "music/mixkit_464.mp3", (0.0, None)),
    "silence": (AUD / "silence_floor_hits.wav", "music/mixkit_318.mp3", "silence_floor"),
    "h2h_music": (AUD / "pride_and_glory.wav", "music/schlimbach_pride_and_glory_ccby4.wav", (0.0, None)),
    "sintel": (VID / "01_sintel_dragon_6s.mp4", "sintel_trailer_1080p_ccby3.mp4", (26.0, 6.0)),
    "falcon": (VID / "02_falcon9_liftoff_6s.mp4", "falcon9_bluebird_pd.webm", (9.5, 6.0)),
    "skate": (VID / "04_skate_flip_6s.mp4", "skate_hippy_flip_ccby3.webm", (0.0, 5.9)),
    "g_drone": (VID / "g_drone_beach.mp4", "mixkit_44385.mp4", (0.0, 13.6)),
    "g_surf": (VID / "g_surfer.mp4", "mixkit_1076.mp4", (2.0, 13.6)),
    "g_coral": (VID / "g_coral.mp4", "mixkit_44373.mp4", (0.0, 13.6)),
    "g_tokyo": (VID / "g_tokyo_night.mp4", "mixkit_4455.mp4", (0.0, 13.6)),
    "particles": (VID / "e_fireworks_beach.mp4", "mixkit_4157.mp4", (6.0, 4.6)),
    "screencast": (VID / "e_screencast.mp4", "screencast_categories_ccby4.webm", (20.0, 4.6)),
    "h2h_video": (VID / "h_fireworks_zhongshan.mp4", "zhongshan_fireworks_ccby4_1080.webm", (36.0, 12.0)),
}
VIDEO_KEYS = {k for k, v in ASSETS.items() if v[0].parent == VID}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run(cmd: list[Any]) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True)


def _load_results() -> dict[str, Any]:
    return json.loads(RESULTS_JSON.read_text()) if RESULTS_JSON.exists() else {}


def _save_results(res: dict[str, Any]) -> None:
    RESULTS_JSON.write_text(json.dumps(res, indent=1))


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
            elif prep == "png1080":
                _cover(Image.open(src), W, H).save(dest)
            else:
                im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
                im.thumbnail((prep, prep), Image.Resampling.LANCZOS)
                im.save(dest, quality=95, subsampling=0)
        elif dest.parent == AUD:
            if prep == "silence_floor":  # Thunder: hit phrase -> 1.5 s of true digital silence -> the track's own re-entry hit
                x = _decode_audio(src)
                a, b = x[int(55.23 * SR):int(58.10 * SR)].copy(), x[int(60.60 * SR):int(63.23 * SR)].copy()
                a[-int(0.18 * SR):] *= np.linspace(1, 0, int(0.18 * SR), dtype=np.float32)[:, None] ** 2
                for seg in (a, b):
                    seg[:int(0.005 * SR)] *= np.linspace(0, 1, int(0.005 * SR), dtype=np.float32)[:, None]
                y = np.concatenate([a, np.zeros((int(1.5 * SR), 2), np.float32), b])
            else:
                y = _decode_audio(src, *prep)
            sf.write(dest, np.clip(y, -1, 1), SR, subtype="PCM_16")
        else:
            start, dur = prep
            num, den = (int(v) for v in _probe(src, "v:0", "r_frame_rate").split("/"))
            vf = ("fps=30," if num / den > 30.5 else "") + "scale=1920:-2:flags=lanczos"
            _run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", src, "-t", f"{dur:.3f}", "-vf", vf, "-c:v", "libx264", "-preset", "slow",
                  "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", dest])
        _log(f"ready {key}: {dest.name} ({dest.stat().st_size:,} B)")


# --------------------------------------------------------------------------------------------
# 3. Real .omni encodes (frozen newest weights) + deterministic guard checks
# --------------------------------------------------------------------------------------------
def _qr_decode(img: np.ndarray) -> str:
    det = cv2.QRCodeDetector()
    for s in (1.0, 0.5, 0.35, 0.75, 1.5):
        txt, _, _ = det.detectAndDecode(img if s == 1 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
        if txt:
            return txt
    return ""


def _pixels(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))


def encode(force: bool = False) -> dict[str, Any]:
    res = _load_results()
    cwd = os.getcwd()
    sys.path.insert(0, str(REPO))
    if force:
        snap_m = SNAPSHOT / "models"
        snap_m.parent.mkdir(parents=True, exist_ok=True)
        if snap_m.is_symlink() or snap_m.exists():
            if snap_m.is_symlink():
                snap_m.unlink()
            else:
                shutil.rmtree(snap_m)
        snap_m.symlink_to(REPO / "models")
    os.chdir(SNAPSHOT)  # omnicodec resolves models/ relative to CWD -> the frozen newest checkpoints
    try:
        from omnicodec.engine import compress_file, decompress_file
        for key, (src, _, _) in ASSETS.items():
            ext = {IMG: "png", AUD: "wav", VID: "mp4"}[src.parent]
            omni, dec = WORK / f"{key}.omni", WORK / f"{key}_omni.{ext}"
            rec = res.get(key)
            if rec and not force and omni.exists() and dec.exists() and rec["orig_bytes"] == src.stat().st_size:
                continue
            t0 = time.time()
            cr = compress_file(src, omni)
            t1 = time.time()
            decompress_file(omni, dec)
            res[key] = dict(orig=str(src), orig_bytes=src.stat().st_size, omni=str(omni), omni_bytes=omni.stat().st_size, decoded=str(dec),
                            route=str(cr.route), reason=str(cr.router_reason), enc_s=round(t1 - t0, 1), dec_s=round(time.time() - t1, 1))
            _log(f"{key}: {res[key]['orig_bytes']:,} B -> {res[key]['omni_bytes']:,} B  route={cr.route}  ({res[key]['enc_s']}s/{res[key]['dec_s']}s)")
            _save_results(res)
    finally:
        os.chdir(cwd)
    res["qr"]["qr_text"] = [_qr_decode(cv2.imread(res["qr"][k])) for k in ("orig", "decoded")]
    for k in ("pixel", "illusion"):
        res[k]["bit_exact"] = bool(np.array_equal(_pixels(res[k]["orig"]), _pixels(res[k]["decoded"])))
    _log(f"QR original/.omni: {res['qr']['qr_text']}  bit-exact pixel={res['pixel']['bit_exact']} illusion={res['illusion']['bit_exact']}")
    _save_results(res)
    return res


# --------------------------------------------------------------------------------------------
# 4. Video 3 calibration: each competitor matched to .omni's measured quality, smallest passing file
# --------------------------------------------------------------------------------------------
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


def _mspec_l1(a: np.ndarray, b: np.ndarray) -> float:
    """Multi-scale log-magnitude STFT L1 distance (stereo); lower = closer to the original."""
    n, tot = min(len(a), len(b)), 0.0
    for N in (256, 512, 1024, 2048):
        idx = np.arange(0, n - N, N // 2)[:, None] + np.arange(N)[None]
        win = np.hanning(N).astype(np.float32)
        for c in range(2):
            A, B = (np.abs(np.fft.rfft(s[:n, c][idx] * win, axis=1)) for s in (a, b))
            tot += float(np.mean(np.abs(np.log10(A + 1e-4) - np.log10(B + 1e-4))))
    return tot / 8


def _ssim(test: Path | str, ref: Path | str) -> float:
    err = _run(["ffmpeg", "-v", "info", "-i", test, "-i", ref, "-lavfi", "[0:v]scale=1920:1080:flags=bicubic[a];[a][1:v]ssim", "-f", "null", "-"]).stderr
    return float(err.decode().rsplit("All:", 1)[1].split()[0])


def _search(n: int, ok: Callable[[int], bool], want_max: bool) -> int | None:
    """Binary search over a monotone knob 0..n-1: the smallest (or largest) index that still passes `ok`."""
    lo, hi, best = 0, n - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        if ok(mid):
            best = mid
            lo, hi = (mid + 1, hi) if want_max else (lo, mid - 1)
        else:
            lo, hi = (lo, mid - 1) if want_max else (mid + 1, hi)
    return best


def calibrate(force: bool = False) -> dict[str, Any]:
    sys.path.insert(0, str(REPO))
    from omnicodec.metrics import compute_lpips
    res = _load_results()
    cal = res.setdefault("calib", {})
    CALIB.mkdir(parents=True, exist_ok=True)
    for key in ("h2h_portrait", "h2h_city"):
        if key in cal and not force:
            continue
        rec, ref = res[key], Image.open(res[key]["orig"]).convert("RGB")
        target = compute_lpips(ref, Image.open(rec["decoded"]).convert("RGB"), max_side=2048)
        out = {"omni": dict(bytes=rec["omni_bytes"], lpips=target, path=rec["decoded"])}
        for fmt, ext, kw in (("JPEG", "jpg", dict(optimize=True)), ("WEBP", "webp", dict(method=6)), ("AVIF", "avif", dict(speed=4))):
            memo: dict[int, tuple[bytes, float]] = {}

            def enc(q: int) -> tuple[bytes, float]:
                if q not in memo:
                    buf = io.BytesIO()
                    ref.save(buf, fmt, quality=q, **kw)
                    memo[q] = (buf.getvalue(), compute_lpips(ref, Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), max_side=2048))
                return memo[q]
            i = _search(100, lambda i: enc(i + 1)[1] <= target, want_max=False)
            q = 100 if i is None else i + 1
            data, lp = enc(q)
            path = CALIB / f"{key}.{ext}"
            path.write_bytes(data)
            Image.open(io.BytesIO(data)).convert("RGB").save(path.with_suffix(f".{ext}.png"))
            out[fmt] = dict(q=q, bytes=len(data), lpips=lp, matched=lp <= target, path=str(path.with_suffix(f".{ext}.png")))
            _log(f"{key} {fmt}: q={q} {len(data):,} B lpips={lp:.4f} (.omni {rec['omni_bytes']:,} B lpips={target:.4f})")
        cal[key] = out
        _save_results(res)
    if "h2h_music" not in cal or force:
        rec = res["h2h_music"]
        ref = _decode_audio(rec["orig"])
        target = _mspec_l1(ref, _align(ref, _decode_audio(rec["decoded"])))
        out = {"omni": dict(bytes=rec["omni_bytes"], mspec=target, path=rec["decoded"])}
        for name, lib, ext, rates in (("MP3", "libmp3lame", "mp3", [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]),
                                      ("Opus", "libopus", "opus", list(range(6, 257)))):
            memo_a: dict[int, float] = {}

            def score(i: int) -> float:
                if i not in memo_a:
                    p = CALIB / f"h2h_music_{rates[i]}k.{ext}"
                    _run(["ffmpeg", "-y", "-v", "error", "-i", rec["orig"], "-c:a", lib, "-b:a", f"{rates[i]}k", p])
                    memo_a[i] = _mspec_l1(ref, _align(ref, _decode_audio(p)))
                return memo_a[i]
            i = _search(len(rates), lambda i: score(i) <= target, want_max=False)
            i = len(rates) - 1 if i is None else i
            p = CALIB / f"h2h_music_{rates[i]}k.{ext}"
            sf.write(p.with_suffix(".wav"), _align(ref, _decode_audio(p)), SR, subtype="FLOAT")
            out[name] = dict(kbps=rates[i], bytes=p.stat().st_size, mspec=score(i), matched=score(i) <= target, path=str(p.with_suffix(".wav")))
            _log(f"music {name}: {rates[i]} kbps {p.stat().st_size:,} B mspec={score(i):.4f} (.omni {rec['omni_bytes']:,} B mspec={target:.4f})")
        cal["h2h_music"] = out
        _save_results(res)
    if "h2h_video" not in cal or force:
        rec = res["h2h_video"]
        ssim_t = _ssim(rec["decoded"], rec["orig"])
        a_ref = _decode_audio(rec["orig"])
        a_t = _mspec_l1(a_ref, _align(a_ref, _decode_audio(rec["decoded"])))
        rates = [16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256]

        def aac(i: int) -> Path:
            p = CALIB / f"h2h_video_aac_{rates[i]}k.m4a"
            if not p.exists():
                _run(["ffmpeg", "-y", "-v", "error", "-i", rec["orig"], "-vn", "-c:a", "aac", "-b:a", f"{rates[i]}k", p])
            return p
        ai = _search(len(rates), lambda i: _mspec_l1(a_ref, _align(a_ref, _decode_audio(aac(i)))) <= a_t, want_max=False)
        audio = aac(len(rates) - 1 if ai is None else ai)
        out = {"omni": dict(bytes=rec["omni_bytes"], ssim=ssim_t, audio_mspec=a_t, path=rec["decoded"]), "audio": str(audio)}
        for name, lib, extra in (("H.264", "libx264", []), ("H.265", "libx265", ["-tag:v", "hvc1", "-x265-params", "log-level=error"])):
            memo_v: dict[int, tuple[Path, float]] = {}

            def enc_v(crf: int) -> tuple[Path, float]:
                if crf not in memo_v:
                    p = CALIB / f"h2h_video_{lib}_crf{crf}.mp4"
                    _run(["ffmpeg", "-y", "-v", "error", "-i", rec["orig"], "-i", audio, "-map", "0:v", "-map", "1:a", "-c:v", lib, "-preset", "medium",
                          "-crf", crf, "-pix_fmt", "yuv420p", *extra, "-c:a", "copy", "-movflags", "+faststart", p])
                    memo_v[crf] = (p, _ssim(p, rec["orig"]))
                return memo_v[crf]
            crf = _search(52, lambda c: enc_v(c)[1] >= ssim_t, want_max=True) or 0
            p, s = enc_v(crf)
            out[name] = dict(crf=crf, bytes=p.stat().st_size, ssim=s, matched=s >= ssim_t, path=str(p))
            _log(f"video {name}: crf={crf} {p.stat().st_size:,} B ssim={s:.4f} (.omni {rec['omni_bytes']:,} B ssim={ssim_t:.4f})")
            for c, (q, _) in memo_v.items():
                if c != crf:
                    q.unlink(missing_ok=True)
        cal["h2h_video"] = out
        _save_results(res)
    return res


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
             alpha: float = 1.0, anchor: str = "l", mono: bool = False) -> None:
    """Draw text with its baseline at y; anchor l/c/r. Records any ink outside the 100 px safe area."""
    if alpha <= 0.003:
        return
    m, asc, ink = _text(s, size, weight, mono)
    x0, y0 = x - {"l": 4, "c": m.shape[1] / 2, "r": m.shape[1] - 4}[anchor], y - asc
    if x0 + ink[0] < SAFE - 1 or y0 + ink[1] < SAFE - 1 or x0 + ink[2] > W - SAFE + 1 or y0 + ink[3] > H - SAFE + 1:
        _SAFE_ERR.add(f"{s!r} @ ({x0 + ink[0]:.0f},{y0 + ink[1]:.0f})-({x0 + ink[2]:.0f},{y0 + ink[3]:.0f})")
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
def _plate(path: str, mode: str) -> np.ndarray:
    """Display plate. cover: 6 % oversize for a push-in; xN: exact integer nearest-neighbour scale; contain; alpha."""
    im = ImageOps.exif_transpose(Image.open(path))
    if mode == "cover":
        return np.asarray(_cover(im, int(W * 1.06), int(H * 1.06)), np.float32) / 255
    fr = np.empty((H, W, 3), np.float32)
    fr[:] = BG
    if mode == "alpha":  # premultiplied resize, composited over a subtle slate checkerboard
        rgba = im.convert("RGBA")
        sc = 900 / rgba.height
        arr4 = np.asarray(rgba.convert("RGBa").resize((round(rgba.width * sc), round(rgba.height * sc)), Image.Resampling.LANCZOS), np.float32) / 255
        chk = ((_XX // 28 + _YY // 28) % 2)[..., None]
        fr[:] = np.array([0.15, 0.165, 0.205], np.float32) * (1 - chk) + np.array([0.205, 0.222, 0.27], np.float32) * chk
        arr, alpha = arr4[..., :3], arr4[..., 3:]
    else:
        rgb = im.convert("RGB")
        if mode == "contain":
            fr[:] = np.asarray(rgb.getpixel((3, 3)), np.float32) / 255
            sc = min(W / rgb.width, H / rgb.height)
            rgb = rgb.resize((round(rgb.width * sc), round(rgb.height * sc)), Image.Resampling.LANCZOS)
        else:
            k = int(mode[1:])
            rgb = rgb.resize((rgb.width * k, rgb.height * k), Image.Resampling.NEAREST)
        arr, alpha = np.asarray(rgb, np.float32) / 255, None
    hh, ww = arr.shape[:2]
    y0, x0 = (H - hh) // 2, (W - ww) // 2
    sl = (slice(max(0, y0), y0 + hh), slice(max(0, x0), x0 + ww))
    src = (slice(max(0, -y0), max(0, -y0) + min(H, hh)), slice(max(0, -x0), max(0, -x0) + min(W, ww)))
    fr[sl] = arr[src] if alpha is None else arr[src] + fr[sl] * (1 - alpha[src])
    return fr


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

    def master(self, path: Path, mean_db: float = -15.5, ceil_db: float = -1.8) -> None:
        """Loudness to `mean_db` (volumedetect mean) through a smooth 30 ms look-ahead peak limiter at `ceil_db`."""
        x, ceil, L = self.x[:self.n].copy(), 10 ** (ceil_db / 20), 1323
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


def sfx_whoosh(dur: float = 0.7, f0: float = 260, f1: float = 6500, seed: int = 1) -> np.ndarray:
    """Airy prism whoosh: band-passed noise whose centre sweeps up while it pans across the stereo field."""
    n, N, hop = int(dur * SR), 1024, 256
    rng, win = np.random.default_rng(seed), np.hanning(N).astype(np.float32)
    freqs = np.fft.rfftfreq(N, 1 / SR)
    out = np.zeros((n + N, 2), np.float32)
    for s in range(0, n, hop):
        g = np.exp(-0.5 * (np.log2((freqs + 1) / (f0 * (f1 / f0) ** ((s / n) ** 0.8))) / 0.8) ** 2)
        for c in range(2):
            out[s:s + N, c] += np.fft.irfft(np.fft.rfft(rng.standard_normal(N).astype(np.float32) * win) * g).astype(np.float32) * win
    u = np.linspace(0, 1, n, dtype=np.float32)
    env = np.sin(np.pi * np.minimum(1, u / 0.72) / 2) ** 2 * np.minimum(1, (1 - u) / 0.28)
    pan = np.stack([np.cos(u * np.pi / 2), np.sin(u * np.pi / 2)], 1) * 1.3
    y = out[:n] * env[:, None] * pan
    return (y / (np.abs(y).max() + 1e-9) * 0.8).astype(np.float32)


def sfx_chime(f0: float = 1318.5, dur: float = 1.5) -> np.ndarray:
    """Crystalline glass chime (inharmonic partials, slight L/R detune) for the size snapping to .omni."""
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros((len(t), 2), np.float32)
    for ratio, amp, dec in ((1.0, 1.0, 0.9), (2.756, 0.5, 0.55), (5.404, 0.28, 0.32), (8.933, 0.14, 0.2), (1.5, 0.45, 0.7)):
        for c, det in enumerate((0.9985, 1.0015)):
            y[:, c] += amp * np.sin(2 * np.pi * f0 * ratio * det * t) * np.exp(-t / dec)
    y *= (np.minimum(1, t / 0.002) * np.minimum(1, (dur - t) / (0.4 * dur)))[:, None]
    return (y / np.abs(y).max() * 0.55).astype(np.float32)


def sweep_sfx(mix: Mix, t_sw: float, big: float = 1.0, chime: bool = True, seed: int = 0) -> None:
    """Sound design for a prism sweep peaking at t_sw: airy whoosh -> sub-bass thump -> crystalline chime."""
    mix.add(sfx_whoosh(0.62, seed=seed), t_sw - 0.5, 0.55 * big)
    mix.add(sfx_thump(), t_sw - 0.01, 0.8 * big)
    if chime:
        mix.add(sfx_chime(1318.5 * (1.0, 1.122, 1.26, 0.891)[seed % 4]), t_sw, 0.4 * big)


def cut_sfx(mix: Mix, t: float, seed: int = 0) -> None:
    mix.add(sfx_whoosh(0.36, 500, 9000, seed=seed + 50), t - 0.3, 0.42)
    mix.add(sfx_thump(80, 40, 0.5), t, 0.55)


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


def _mute(x: np.ndarray, spans: list[tuple[float, float]], fade: float = 0.3) -> np.ndarray:
    """Duck a bed to silence inside `spans` (seconds) with short fades outside them."""
    tt = np.arange(len(x)) / SR
    env = np.ones(len(x), np.float32)
    for a, b in spans:
        env = np.minimum(env, np.clip(np.maximum((a - tt) / fade, (tt - b) / fade), 0, 1))
    return x * env[:, None]


def _onsets(x: np.ndarray, z_min: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Spectral-flux onset times (s) and strengths (z-scores)."""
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


def gallery_scene(res: dict[str, Any], t0: float, t1: float, t_switch: float, bed_live: np.ndarray, bed_total: float,
                  mix: Mix) -> Callable[[float], np.ndarray]:
    """Live gallery: 6 new photos + 4 live videos + the soundtrack player; one massive prism shockwave turns everything into .omni."""
    X0, Y0, TW, TH, G, D = 100, 112, 418, 270, 16, 1.3
    cells = [("g_burano", 0, 0), ("g_drone", 0, 1), ("g_macarons", 0, 2), ("g_skydiving", 0, 3), ("g_surf", 1, 0), ("g_jellyfish", 1, 3),
             ("g_desert", 2, 0), ("g_beach", 2, 1), ("g_coral", 2, 2), ("g_tokyo", 2, 3)]
    ts0, dur = t_switch - t0 - D / 2, t1 - t0
    tiles = []
    for j, (key, r, c) in enumerate(cells):
        x, y, rec = X0 + c * (TW + G), Y0 + r * (TH + G), res[key]
        cx, cy = x + TW / 2, y + TH / 2
        t_cross = ts0 + D * (cx + 0.35 * W - (cy - H / 2) * 0.23) / (1.7 * W)  # when the wave front reaches the tile centre
        tiles.append(dict(x=x, y=y, cx=cx, cy=cy, delay=0.06 * (r + c),
                          src=[Clip(p, TW, TH) if key in VIDEO_KEYS else _tile_plate(p, TW, TH) for p in (rec["orig"], rec["decoded"])],
                          pill=[(-9.0, "Original", rec["orig_bytes"]), (t_cross, ".omni", rec["omni_bytes"])]))
        mix.add(sfx_chime(2093.0 * (1.0, 1.189, 1.335, 1.498, 1.782)[j % 5], 0.9), t0 + t_cross, 0.11)
    ax, ay, AW = X0 + TW + G, Y0 + TH + G, 2 * TW + G
    lv = _levels(bed_live[int(t0 * SR):], int(dur * FPS) + 2, nb=44)
    bed_pill = [(-9.0, "Original WAV", res["bed1"]["orig_bytes"]), (t_switch - t0, ".omni", res["bed1"]["omni_bytes"])]
    motes, mask = Motes(ts0, D, 77, n=260, seed_front=3.0), _rrect(TW, TH, 18)

    def canvas(tl: float, i: int, after: bool) -> np.ndarray:
        fr = backdrop(tl + 30)
        for T in tiles:
            a = _eo((tl - T["delay"]) / 0.4)
            if a <= 0:
                continue
            s = T["src"][1 if after else 0]
            yy = T["y"] + int(28 * (1 - a))
            glass(fr, T["x"], yy, TW, TH, 18, a, blur=0, dark=0.0, rim=0.0, shadow=0.5)
            sub = fr[yy:yy + TH, T["x"]:T["x"] + TW]
            sub += ((s.get(i) if isinstance(s, Clip) else s) - sub) * (mask * a)[..., None]
        a = _eo((tl - 0.15) / 0.45)
        glass(fr, ax, ay, AW, TH, 20, a, blur=18, dark=0.6, rim=0.3, shadow=0.4)
        put_text(fr, "Soundtrack of this video", ax + 30, ay + 46, 24, 660, WHITE, a)
        put_text(fr, "Need for Speed · Mixkit", ax + 30, ay + 75, 19, 520, DIM, 0.75 * a)
        draw_chips(fr, ["Original WAV", ".omni"], 1.0 if after else 0.0, ax + AW - 28, ay + 48, a, fs=19)
        draw_bars(fr, lv[min(i, len(lv) - 1)], ax + 40, ax + AW - 40, ay + 141, 54, a, gap=5)
        draw_timebar(fr, ax + 40, ax + AW - 40, ay + TH - 50, (t0 + tl) / bed_total, t0 + tl, bed_total, a, fs=18)
        return fr

    def fn(tl: float) -> np.ndarray:
        i = int(round(tl * FPS))
        for T in tiles:
            for s in T["src"]:
                if isinstance(s, Clip):
                    s.get(i)
        p = (tl - ts0) / D
        fr = canvas(tl, i, p >= 1) if p <= 0 or p >= 1 else prism_wipe(canvas(tl, i, False), canvas(tl, i, True), p, 3.0)
        motes.draw(fr, tl)
        for T in tiles:
            a = _eo((tl - T["delay"] - 0.25) / 0.4)
            size_pill(fr, tl, T["pill"], T["cx"], T["cy"] + int(28 * (1 - a)), scale=0.5, alpha=a, flare=False)
        size_pill(fr, tl, bed_pill, ax + AW / 2, ay + 141, scale=0.62, alpha=_eo((tl - 0.4) / 0.4))
        q = _clip01((tl - (dur - 0.6)) / 0.6)
        z = 1 + 0.025 * tl / dur + 2.4 * q ** 2.2  # slow push, then surge into the final card through the soundtrack tile
        cx, cy = ax + AW / 2, ay + 141
        fr = cv2.warpAffine(np.clip(fr, 0, 1), np.float32([[z, 0, cx - z * cx], [0, z, cy - z * cy]]), (W, H), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        return fr + _FLASH * (1.2 * q ** 3)
    return fn


# --------------------------------------------------------------------------------------------
# 8. The three videos
# --------------------------------------------------------------------------------------------
def _audio_pair(res: dict[str, Any], key: str) -> tuple[np.ndarray, np.ndarray]:
    ref = _decode_audio(res[key]["orig"])
    return ref, _align(ref, _decode_audio(res[key]["decoded"]))


def _image_case(res: dict[str, Any], key: str, title: str, dur: float, t_sw: float, mode: str = "cover", zoom: tuple[float, float] | None = None,
                seed: int = 0) -> Callable[[float], np.ndarray]:
    rec = res[key]
    return visual_scene(dur, [(0.0, _plate(rec["orig"], mode)), (t_sw, _plate(rec["decoded"], mode))],
                        [(0.0, "Original", rec["orig_bytes"]), (t_sw, ".omni", rec["omni_bytes"])], title, _credit(key),
                        zoom or ((1.0, 1.06) if mode == "cover" else (1.0, 1.0)), seed=seed)


def _video_case(res: dict[str, Any], key: str, title: str, dur: float, t_sw: float, mix: Mix, t0: float, seed: int = 0) -> Callable[[float], np.ndarray]:
    rec = res[key]
    if _probe(rec["orig"], "a", "index"):
        a, b = _audio_pair(res, key)
        mix.add(_splice([(0.0, a), (t_sw, b)], 0.0, dur), t0, _gain(a[:int(dur * SR)], -16.5))
    return visual_scene(dur, [(0.0, Clip(rec["orig"])), (t_sw, Clip(rec["decoded"]))], [(0.0, "Original", rec["orig_bytes"]), (t_sw, ".omni", rec["omni_bytes"])],
                        title, _credit(key), (1.0, 1.0), seed=seed)


def _music_case(res: dict[str, Any], key: str, title: str, dur: float, s0: float, t_sw: float, mix: Mix, t0: float) -> tuple[Callable, float]:
    """Audio-player scene: the track plays forward from s0 and switches live from the original WAV to .omni on the nearest strong beat."""
    rec = res[key]
    a, b = _audio_pair(res, key)
    win = a[int(s0 * SR):int((s0 + dur) * SR)]
    t_sw = _snap(t_sw, _onsets(win))
    live = _splice([(0.0, a), (t_sw, b)], s0, dur)
    mix.add(live, t0, _gain(win, -16.0))
    s = _source(ASSETS[key][1])
    scene = audio_scene(dur, live, [(0.0, "Original", rec["orig_bytes"]), (t_sw, ".omni", rec["omni_bytes"])], ["Original WAV", ".omni"], title,
                        s["name"], s["by"] if s["lic"] in FREE else f"{s['by']} · {s['lic']}", s0, len(a) / SR)
    return scene, t_sw


CLOSER = ("One format. Indistinguishable.", 46, 560, GOLD, 0.8)


def render_video_1(res: dict[str, Any]) -> None:
    bed_o, bed_x = _audio_pair(res, "bed1")
    dur = len(bed_o) / SR  # Need for Speed from 8.0 s: drop on the opener cut, break -> re-entry hit on the gallery wave
    ons = _onsets(bed_o)
    T_SWITCH = 76.4  # = track 84.4 s, the hit after the bed's break: the gallery wave crosses the soundtrack tile here
    mix, scenes, impacts, keys = Mix(dur), [], [], []
    bed_live = _splice([(0.0, bed_o), (T_SWITCH, bed_x)], 0.0, dur)

    scenes.append((0.0, 4.0, title_card(4.0, lines=(("One format.", 66, 620, WHITE, 1.35), ("Indistinguishable.", 66, 620, GOLD, 2.05)))))
    mix.add(sfx_whoosh(0.9, 120, 4000, seed=9), 0.05, 0.5)
    mix.add(sfx_thump(110, 30, 1.2), 0.55, 0.9)
    keys += [(0.9, "V1 opener sweep"), (2.6, "V1 opener tagline")]

    photos = [("portrait", "Portraits"), ("wildlife", "Wildlife"), ("ui", "Interfaces"), ("art", "Digital Art"), ("street", "Night Streets"), ("pet", "Pets")]
    bounds = [4.0] + [_snap(4.0 + (k + 1) * 26.0 / 6, ons, 0.16) for k in range(5)] + [30.0]
    for k, (key, title) in enumerate(photos):
        t0, t1 = bounds[k], bounds[k + 1]
        t_sw = _snap(t0 + 2.05, ons, 0.16) - t0
        scenes.append((t0, t1, _image_case(res, key, title, t1 - t0, t_sw, seed=k)))
        cut_sfx(mix, t0, seed=k)
        sweep_sfx(mix, t0 + t_sw, seed=k)
        impacts += [(t0, 0.7), (t0 + t_sw, 1.0)]
        keys += [(t0 + 0.5, f"{title} original"), (t0 + t_sw - 0.12, f"{title} mid-wipe"), (t0 + t_sw + 0.2, f"{title} morph"), (t1 - 0.3, f"{title} .omni")]

    mutes = [(30.0, 51.0)]
    for k, (key, title, s0) in enumerate((("bass", "Bass Drop", 13.43), ("orchestra", "Cinematic Orchestra", 10.73), ("vocals", "Soulful Vocals", 30.5))):
        t0 = 30.0 + 7.0 * k
        scene, t_sw = _music_case(res, key, title, 7.0, s0, 3.0, mix, t0)
        scenes.append((t0, t0 + 7.0, scene))
        cut_sfx(mix, t0, seed=k + 6)
        sweep_sfx(mix, t0 + t_sw, 0.7, seed=k + 3)
        impacts += [(t0, 0.7), (t0 + t_sw, 0.9)]
        keys += [(t0 + 1.5, f"{title} player original"), (t0 + t_sw + 0.15, f"{title} live switch"), (t0 + 6.5, f"{title} .omni")]

    for k, (key, title) in enumerate((("sintel", "Cinema"), ("falcon", "Rocket Launch"), ("skate", "Action Sports"))):
        t0 = 51.0 + 6.0 * k
        scenes.append((t0, t0 + 6.0, _video_case(res, key, title, 6.0, 2.6, mix, t0, seed=k + 20)))
        if _probe(res[key]["orig"], "a", "index"):
            mutes.append((t0, t0 + 6.0))
        cut_sfx(mix, t0, seed=k + 12)
        sweep_sfx(mix, t0 + 2.6, 0.8, seed=k + 9)
        impacts += [(t0, 0.7), (t0 + 2.6, 1.0)]
        keys += [(t0 + 1.2, f"{title} original"), (t0 + 2.5, f"{title} mid-wipe"), (t0 + 5.2, f"{title} .omni")]
    mix.add(_mute(bed_live, mutes), 0.0, _gain(bed_o, -18.0))

    t_card = 82.6
    scenes.append((69.0, t_card, gallery_scene(res, 69.0, t_card, T_SWITCH, bed_live, dur, mix)))
    cut_sfx(mix, 69.0, seed=30)
    mix.add(sfx_whoosh(1.4, 150, 7000, seed=31), T_SWITCH - 1.25, 0.6)
    mix.add(sfx_thump(120, 28, 1.4), T_SWITCH - 0.01, 1.0)
    mix.add(sfx_chime(1567.98, 2.2), T_SWITCH, 0.45)
    mix.add(sfx_whoosh(0.7, 300, 9000, seed=32), t_card - 0.62, 0.55)
    impacts += [(69.0, 0.7), (T_SWITCH, 1.5), (t_card, 1.0)]
    keys += [(70.5, "gallery originals"), (75.0, "gallery pre-drop"), (T_SWITCH - 0.25, "gallery mid-sweep"), (T_SWITCH + 0.35, "gallery centre flip"),
             (80.5, "gallery all .omni"), (82.3, "gallery surge")]

    credits = ("Music: Need for Speed · New Bass 02 (Mixkit) · Legionnaire — Scott Buckley (CC BY 4.0) · Paint the Sky — hansatom (CC BY 3.0)",
               "Video: Sintel — Blender Foundation (CC BY 3.0) · Hippy Flip — BoarderleinTV (CC BY 3.0) · Falcon 9 — U.S. Space Force · Mixkit",
               "Photos: Unsplash via Wikimedia Commons (CC0) · Kingfisher — Alexis Lours (CC BY 2.0) · KDE neon (GPL) · Julia set — Solkoll")
    scenes.append((t_card, dur, title_card(dur - t_card, word_size=200, lines=(CLOSER,), credits=credits, flash_out=False, fade_out=0.9, seed=4.0)))
    keys += [(t_card + 2.5, "final card")]
    _render(VIDEOS[0], dur, scenes, mix, impacts, keys)


def render_video_2(res: dict[str, Any]) -> None:
    cases: list[tuple[str, str, str, float, Any]] = [
        ("qr", "Real-World QR Codes", "image", 4.6, ("cover", (1.0, 1.0))), ("tinytext", "Crisp UI & Tiny Text", "image", 4.6, ("x1", None)),
        ("alpha", "Alpha Transparency", "image", 4.6, ("alpha", None)), ("stereo", "True Wide Stereo", "audio", 5.5, (40.9, 1.98)),
        ("pixel", "Exact Pixel Art", "image", 4.6, ("x1", None)), ("illusion", "Optical Illusions", "image", 4.6, ("x2", None)),
        ("silence", "Dynamic Silence Floor", "audio", 7.0, (0.0, 0.98)), ("stars", "Night Sky & Starfields", "image", 4.6, ("cover", None)),
        ("blueprint", "Technical Blueprints", "image", 4.6, ("contain", None)), ("particles", "High-Motion Particle Chaos", "video", 4.6, 2.1),
        ("screencast", "Static-Camera Presentation", "video", 4.6, 2.1)]
    t, plan = 4.0, []
    for c in cases:
        plan.append((t, *c))
        t += c[3]
    dur = t + 4.2
    bed_path = RAW / "music" / "mixkit_726.mp3"  # Uplifting Bass from 10 s: its drop lands on the opener cut
    mutes = [(t0, t0 + d) for t0, key, _, kind, d, _ in plan if kind == "audio" or (kind == "video" and _probe(res[key]["orig"], "a", "index"))]
    mix, scenes, impacts, keys = Mix(dur), [], [], []
    mix.add(_mute(_decode_audio(bed_path, 10.0, dur), mutes), 0.0, _gain(_decode_audio(bed_path, 14.0, 40.0), -18.0))
    scenes.append((0.0, 4.0, title_card(4.0, word_size=120, lines=(("Every Kind of Media.", 82, 700, WHITE, 1.0), ("Zero Blind Spots.", 82, 700, GOLD, 1.7)),
                                        seed=2.0)))
    mix.add(sfx_whoosh(0.9, 120, 4000, seed=19), 0.05, 0.5)
    mix.add(sfx_thump(110, 30, 1.2), 0.55, 0.9)
    keys += [(2.8, "V2 opener")]
    for k, (t0, key, title, kind, d, arg) in enumerate(plan):
        if kind == "image":
            t_sw = 2.0
            scenes.append((t0, t0 + d, _image_case(res, key, title, d, t_sw, arg[0], arg[1], seed=k + 40)))
        elif kind == "video":
            t_sw = arg
            scenes.append((t0, t0 + d, _video_case(res, key, title, d, t_sw, mix, t0, seed=k + 40)))
        else:
            scene, t_sw = _music_case(res, key, title, d, arg[0], arg[1], mix, t0)
            scenes.append((t0, t0 + d, scene))
        cut_sfx(mix, t0, seed=k + 60)
        sweep_sfx(mix, t0 + t_sw, 0.8 if kind == "audio" else 1.0, seed=k)
        impacts += [(t0, 0.7), (t0 + t_sw, 1.0)]
        keys += [(t0 + 0.6, f"{title} original"), (t0 + t_sw - 0.1, f"{title} mid-wipe"), (t0 + t_sw + 0.25, f"{title} morph"),
                 (t0 + d - 0.3, f"{title} .omni")]
    credits = ("QR — Mattes (PD) · LibreOffice — The Document Foundation (MPL 2.0) · Lens — PantheraLeo1359531 (CC BY 4.0)",
               "Pixel art — MakerMan1 (CC BY-SA 4.0) · Milky Way — ESO/S. Brunier (CC BY 4.0) · JF-17 — StickJockey786 (CC BY-SA 4.0)",
               "Screencast — Islahaddow (CC BY 4.0) · Music: Uplifting Bass · Sci-Fi Score · Thunder (Mixkit) · Fireworks: Mixkit")
    scenes.append((t, dur, title_card(dur - t, word_size=200, lines=(CLOSER,), credits=credits, flash_out=False, fade_out=0.8, seed=6.0)))
    cut_sfx(mix, t, seed=99)
    impacts.append((t, 1.0))
    keys += [(t + 2.2, "V2 closer")]
    _render(VIDEOS[1], dur, scenes, mix, impacts, keys, mean_db=-15.3)


def render_video_3(res: dict[str, Any]) -> None:
    cal, dur = res["calib"], 55.0
    bed_path = RAW / "music" / "mixkit_trap_electro_vibes_126.mp3"
    mix, scenes, impacts, keys = Mix(dur), [], [], []
    mix.add(_mute(_decode_audio(bed_path, 8.0, dur), [(26.0, 50.0)]), 0.0, _gain(_decode_audio(bed_path, 12.0, 40.0), -18.0))
    scenes.append((0.0, 4.0, title_card(4.0, word_size=120, lines=(("Same Indistinguishable Quality.", 76, 700, WHITE, 1.0),
                                                                   ("Fraction of the Size.", 76, 700, GOLD, 1.75)), seed=8.0)))
    mix.add(sfx_whoosh(0.9, 120, 4000, seed=29), 0.05, 0.5)
    mix.add(sfx_thump(110, 30, 1.2), 0.55, 0.9)
    keys += [(2.8, "V3 opener")]

    def sequence(t0: float, n_steps: list[float], final_big: float = 1.0) -> None:
        for j, st in enumerate(n_steps[1:]):
            last = j == len(n_steps) - 2
            sweep_sfx(mix, t0 + st, final_big if last else 0.6, chime=last, seed=j)
            impacts.append((t0 + st, 1.0 if last else 0.55))
        cut_sfx(mix, t0, seed=int(t0))
        impacts.append((t0, 0.7))

    steps = [0.0, 2.2, 4.4, 6.6, 8.8]
    for k, (key, title) in enumerate((("h2h_portrait", "Photo · Portrait"), ("h2h_city", "Photo · City Lights"))):
        t0, c = 4.0 + 11.0 * k, cal[key]
        fmts = [("Original PNG", res[key]["orig"], res[key]["orig_bytes"]), ("JPEG", c["JPEG"]["path"], c["JPEG"]["bytes"]),
                ("WebP", c["WEBP"]["path"], c["WEBP"]["bytes"]), ("AVIF", c["AVIF"]["path"], c["AVIF"]["bytes"]), (".omni", c["omni"]["path"], c["omni"]["bytes"])]
        scenes.append((t0, t0 + 11.0, visual_scene(11.0, [(st, _plate(p, "x1")) for st, (_, p, _) in zip(steps, fmts)],
                                                    [(st, lab, nb) for st, (lab, _, nb) in zip(steps, fmts)], title, "", (1.0, 1.0), wipe=0.7,
                                                    seed=k + 70, pill_scale=1.45)))
        sequence(t0, steps)
        keys += [(t0 + 1.0, f"{title} PNG"), (t0 + 3.2, f"{title} JPEG"), (t0 + 5.4, f"{title} WebP"), (t0 + 7.6, f"{title} AVIF"),
                 (t0 + 8.7, f"{title} mid-wipe .omni"), (t0 + 10.3, f"{title} .omni")]

    t0, cm, s0 = 26.0, cal["h2h_music"], 138.45  # Pride and Glory: climax entry at 138.55 s, phrase hit at 145.47 s
    ref, dec = _audio_pair(res, "h2h_music")
    ons = _onsets(ref[int(s0 * SR):int((s0 + 12) * SR)])
    a_steps = [0.0] + [_snap(t, ons) for t in (2.3, 4.65, 7.02)]
    sigs = list(zip(a_steps, [ref, _decode_audio(cm["MP3"]["path"]), _decode_audio(cm["Opus"]["path"]), dec]))
    live = _splice(sigs, s0, 12.0)
    mix.add(live, t0, _gain(ref[int(s0 * SR):int((s0 + 12) * SR)], -16.0))
    sizes = [("Original WAV", res["h2h_music"]["orig_bytes"]), ("MP3", cm["MP3"]["bytes"]), ("Opus", cm["Opus"]["bytes"]), (".omni", cm["omni"]["bytes"])]
    scenes.append((t0, t0 + 12.0, audio_scene(12.0, live, [(st, lab, nb) for st, (lab, nb) in zip(a_steps, sizes)], ["Original WAV", "MP3", "Opus", ".omni"],
                                              "Music", "Pride and Glory", "Frank Schlimbach · CC BY 4.0", s0, len(ref) / SR, pill_scale=1.45)))
    sequence(t0, a_steps)
    keys += [(t0 + 1.5, "Music WAV"), (t0 + 3.6, "Music MP3"), (t0 + 6.0, "Music Opus"), (t0 + a_steps[3] + 0.2, "Music .omni morph"), (t0 + 11.0, "Music .omni")]

    t0, cv, rec = 38.0, cal["h2h_video"], res["h2h_video"]
    srcs = [("Original", rec["orig"], rec["orig_bytes"]), ("H.264", cv["H.264"]["path"], cv["H.264"]["bytes"]),
            ("H.265", cv["H.265"]["path"], cv["H.265"]["bytes"]), (".omni", rec["decoded"], rec["omni_bytes"])]
    a_ref = _decode_audio(rec["orig"])
    mix.add(_splice([(3.0 * j, a_ref if j == 0 else _align(a_ref, _decode_audio(p))) for j, (_, p, _) in enumerate(srcs)], 0.0, 12.0), t0,
            _gain(a_ref[:12 * SR], -16.5))
    scenes.append((t0, t0 + 12.0, visual_scene(12.0, [(3.0 * j, Clip(p)) for j, (_, p, _) in enumerate(srcs)],
                                               [(3.0 * j, lab, nb) for j, (lab, _, nb) in enumerate(srcs)], "Video · Fireworks", _credit("h2h_video"),
                                               (1.0, 1.0), wipe=0.7, seed=88, pill_scale=1.45)))
    sequence(t0, [0.0, 3.0, 6.0, 9.0])
    keys += [(t0 + 1.5, "Video original"), (t0 + 4.5, "Video H.264"), (t0 + 7.5, "Video H.265"), (t0 + 9.2, "Video .omni morph"), (t0 + 11.0, "Video .omni")]

    credits = ("Photos: Unsplash via Wikimedia Commons (CC0) · Fireworks — JaydenChao (CC BY 4.0)",
               "Music: Pride and Glory — Frank Schlimbach (CC BY 4.0) · Trap Electro Vibes (Mixkit)")
    scenes.append((50.0, dur, title_card(dur - 50.0, word_size=200, lines=(CLOSER,), credits=credits, flash_out=False, fade_out=0.8, seed=9.0)))
    cut_sfx(mix, 50.0, seed=92)
    impacts.append((50.0, 1.0))
    keys += [(52.2, "V3 closer")]
    _render(VIDEOS[2], dur, scenes, mix, impacts, keys)


def _render(name: str, dur: float, scenes: list[Scene], mix: Mix, impacts: list[tuple[float, float]], keys: list[tuple[float, str]],
            mean_db: float = -15.6) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _SAFE_ERR.clear()
    out = OUT_DIR / name
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "mix.wav"
        mix.master(wav, mean_db)
        p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
                              "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
                              "-profile:v", "high", "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2", "-movflags", "+faststart", "-shortest",
                              str(out)], stdin=subprocess.PIPE)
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
    Clip.close_all()
    (WORK / f"keys_{name[:2]}.json").write_text(json.dumps({"keys": keys, "safe_violations": sorted(_SAFE_ERR)}, indent=1))
    _log(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB); safe-area violations: {len(_SAFE_ERR)}")
    for v in sorted(_SAFE_ERR):
        _log(f"   SAFE-AREA {v}")


# --------------------------------------------------------------------------------------------
# 9. Verification: ffprobe, loudness, active audio, safe area, QR in rendered frames, dense contact sheets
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
    report: dict[str, Any] = {}
    for name in VIDEOS:
        p = OUT_DIR / name
        info = json.loads(_run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", p]).stdout)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        a = next(s for s in info["streams"] if s["codec_type"] == "audio")
        with open(p, "rb") as f:
            head = f.read(1 << 20)
        vol = _run(["ffmpeg", "-v", "info", "-i", p, "-af", "volumedetect", "-vn", "-f", "null", "-"]).stderr.decode()
        mean, peak = (float(vol.split(k)[1].split("dB")[0]) for k in ("mean_volume:", "max_volume:"))
        x = _decode_audio(p)
        half = [_rms_db(x[i:i + SR // 2]) for i in range(0, len(x) - SR // 2, SR // 2)]
        meta = json.loads((WORK / f"keys_{name[:2]}.json").read_text())
        dur = float(info["format"]["duration"])
        r = dict(size_mb=round(p.stat().st_size / 1e6, 1), duration=dur, video=f"{v['codec_name']} {v['profile']} {v['width']}x{v['height']} {v['r_frame_rate']} "
                 f"{v['pix_fmt']}", audio=f"{a['codec_name']} {a['sample_rate']} Hz {a['channels']} ch {int(a.get('bit_rate', 0)) // 1000} kbps",
                 faststart=b"moov" in head and (b"mdat" not in head or head.find(b"moov") < head.find(b"mdat")), mean_db=mean, peak_db=peak,
                 quiet_half_seconds=[round(i * 0.5, 1) for i, d in enumerate(half) if d < -45], safe_area_violations=meta["safe_violations"])
        r["ok"] = (v["codec_name"] == "h264" and (v["width"], v["height"]) == (W, H) and v["r_frame_rate"] == "30/1" and v["pix_fmt"] == "yuv420p"
                   and a["codec_name"] == "aac" and a["sample_rate"] == str(SR) and a["channels"] == 2 and r["faststart"]
                   and -17.0 <= mean <= -15.0 and peak <= -0.8 and not meta["safe_violations"])
        report[name] = r
        _log(f"{name}: {json.dumps(r)}")
        keyed = [(f"{t:5.2f}s {lab}", _frame_at(p, t)) for t, lab in meta["keys"]]
        for s in range(0, len(keyed), 16):
            _sheet(keyed[s:s + 16], 4, 480, 270, VERIFY_DIR / f"{name[:2]}_keys_{s // 16 + 1}.jpg")
        dense = [(f"{t:5.1f}s", _frame_at(p, t)) for t in np.arange(0.5, dur - 0.1, 1.5)]
        for s in range(0, len(dense), 20):
            _sheet(dense[s:s + 20], 5, 384, 216, VERIFY_DIR / f"{name[:2]}_dense_{s // 20 + 1}.jpg")
        for lab, im in keyed:  # 1:1 centre crops of every settled morph (pill readability, decoded detail)
            if any(k in lab for k in ("morph", "switch", "flip", ".omni")) and "mid" not in lab:
                im.crop((480, 300, 1440, 780)).save(VERIFY_DIR / f"{name[:2]}_crop_{lab.split('s')[0].strip()}.png")
        if name == VIDEOS[1]:
            r["qr_in_rendered_frames"] = {lab: _qr_decode(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)) for lab, im in keyed if "QR" in lab}
    (VERIFY_DIR / "report.json").write_text(json.dumps(report, indent=1))
    _log(f"verification report -> {VERIFY_DIR / 'report.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["download", "prepare", "encode", "calibrate", "render", "verify", "all"])
    ap.add_argument("--only", default="", help="render only these videos, e.g. 13")
    ap.add_argument("--force", action="store_true", help="re-run cached encodes / calibrations")
    args = ap.parse_args()
    st = args.stage
    if st in ("download", "all"):
        download()
    if st in ("prepare", "all"):
        prepare()
    if st in ("encode", "all"):
        encode(args.force)
    if st in ("calibrate", "all"):
        calibrate(args.force)
    if st in ("render", "all"):
        res = _load_results()
        for k, fn in (("1", render_video_1), ("2", render_video_2), ("3", render_video_3)):
            if not args.only or k in args.only:
                fn(res)
    if st in ("verify", "all"):
        verify()


if __name__ == "__main__":
    main()
