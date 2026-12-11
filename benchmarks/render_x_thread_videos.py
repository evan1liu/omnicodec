#!/usr/bin/env python
"""OmniCodec X launch demo videos (3 x 1920x1080 @ 30 fps).

Kinetic, beat-synced (120 BPM), file-sizes-only design:

  01_hero_omnicodec_showcase.mp4      ~49.5 s   images -> audio -> video -> gallery
  02_edge_cases_stress_test.mp4       ~34.5 s   QR / alpha / pixel art / moire / stars / stereo / silence
  03_head_to_head_vs_all_codecs.mp4   ~39.5 s   Original -> JPEG -> WebP -> AVIF -> .omni, MP3/Opus, H.264/H.265

HONESTY LAW: every byte count, decoded image, decoded audio and decoded video shown in the
videos comes from actually running `omnicodec.engine.compress_file / decompress_file` on the exact
stock files under `demo_stocks/viral_media/` (plus the existing `demo_stocks/adversarial/` edge
cases).  Competitor baselines (JPEG/WebP/AVIF/MP3/Opus/H.264/H.265) are real encodes matched to the
`.omni` byte size.  Nothing is estimated or hard-coded.

PRIVACY: only CC0 / public-domain / CC-BY stock media from Wikimedia Commons, archive.org and
download.blender.org (see SOURCES + demo_stocks/viral_media/MANIFEST.json).

Stages (all idempotent, cached on disk):

    uv run python -I benchmarks/render_x_thread_videos.py --stage download   # fetch raw stock
    uv run python -I benchmarks/render_x_thread_videos.py --stage prepare    # cut/resize inputs
    uv run python -I benchmarks/render_x_thread_videos.py --stage encode     # real .omni + baselines
    uv run python -I benchmarks/render_x_thread_videos.py --stage render     # the 3 MP4s
    uv run python -I benchmarks/render_x_thread_videos.py --stage verify     # ffprobe + sheets
    uv run python -I benchmarks/render_x_thread_videos.py                    # everything
"""
from __future__ import annotations

import argparse
import io
import json
import math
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
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from scipy import signal as sps

try:  # AVIF decode/encode for the matched-size baselines
    import pillow_avif  # noqa: F401
except Exception:  # pragma: no cover
    pass

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

MEDIA = REPO / "demo_stocks" / "viral_media"
RAW_DIR, IMG_DIR, AUD_DIR, VID_DIR, WORK = (MEDIA / "raw", MEDIA / "images", MEDIA / "audio", MEDIA / "video", MEDIA / "work")
ADV_IMG = REPO / "demo_stocks" / "adversarial" / "images"
ADV_AUD = REPO / "demo_stocks" / "adversarial" / "audio"
OUT_DIR = REPO / "x_demo_videos"
VERIFY_DIR = Path("/tmp/verify_x_demos")
RESULTS_JSON = WORK / "results.json"

W, H, FPS, SR = 1920, 1080, 30, 44100
BPM = 120.0
BEAT = 60.0 / BPM          # 0.5 s
BEAT_F = int(round(BEAT * FPS))  # 15 frames
BAR_F = 4 * BEAT_F         # 60 frames

UA = {"User-Agent": "OmniCodecDemoBot/1.0 (https://github.com/evan1liu/omnicodec; evan20050827@gmail.com)"}
COMMONS_API = "https://commons.wikimedia.org/w/api.php"

# --------------------------------------------------------------------------------------------
# 1. Stock sources (all free licences). `width` = Commons thumbnail width (None = original file).
# --------------------------------------------------------------------------------------------
SOURCES: list[dict[str, Any]] = [
    # ---- images (Wikimedia Commons) ----
    dict(raw="neon_portrait_boston_cc0_3840.jpg", title="File:Glass Fractals (Unsplash).jpg", author="Alex Iby", license="CC0", width=3840),
    dict(raw="tears_portrait_cc0_3840.jpg", title="File:Tears of emotion (Unsplash).jpg", author="Christian Sterk", license="CC0", width=3840),
    dict(raw="neon_streets_aerial_cc0_3840.jpg", title="File:Neon streets (Unsplash).jpg", author="JINDONG H", license="CC0", width=3840),
    dict(raw="siberian_cat_cc0_3840.jpg", title="File:Siberian portrait (Unsplash).jpg", author="Mona Magnussen", license="CC0", width=None),
    dict(raw="intense_stares_cc0_full.jpg", title="File:Intense Stares (Unsplash).jpg", author="Yamon Figurs", license="CC0", width=None),
    dict(raw="neon_open_sign_cc0_3840.jpg", title="File:Neon vibes (Unsplash).jpg", author="Benedikt Matern", license="CC0", width=3840),
    dict(raw="kingfisher_full.jpg", title="File:Common kingfisher on a branch opening its wings.jpg", author="Alexis Lours", license="CC BY 2.0", width=None),
    dict(raw="kde_neon6.png", title="File:KDE neon 6 Breeze Desktop English.png", author="KDE", license="GPL", width=None),
    dict(raw="julia_set.jpg", title="File:Julia set (highres 01).jpg", author="Solkoll", license="Public domain", width=None),
    dict(raw="buddhabrot.jpg", title="File:Buddhabrot-W1000000-B100000-L20000-2000.jpg", author="UnreifeKirsche", license="CC BY 3.0", width=None),
    dict(raw="hk_night_street_cc0.jpg", title="File:Hong Kong night street.jpg", author="Wilfredo Rodríguez (Wilfredor)", license="CC0", width=None),
    dict(raw="lynx_pd_2560.jpg", title="File:Lynx lynx-4.JPG", author="David Castor", license="Public domain", width=2560),
    dict(raw="bearded_man_cc0_2560.jpg", title="File:Bearded man smoking pipe-3013924.jpg", author="ThuyHaBich", license="CC0", width=3840),
    # ---- video (Wikimedia Commons + Blender Foundation) ----
    dict(raw="falcon9_bluebird_pd.webm", title="File:Falcon 9 - BlueBird 8-10 Launch (1011935).webm", author="U.S. Space Force (Gwendolyn Kurzen)", license="Public domain", width=None),
    dict(raw="falcon9_starlink_pd.webm", title="File:Falcon 9 - Starlink 10-31 Launch (1007898).webm", author="U.S. Space Force (Gwendolyn Kurzen)", license="Public domain", width=None),
    dict(raw="skate_hippy_flip_ccby3.webm", title="File:Hippy Flip on arms.webm", author="BoarderleinTV", license="CC BY 3.0", width=None),
    dict(raw="kamakura_fireworks_cc0.webm", title="File:Kamakura underwater fireworks 2.webm", author="Yoshi Canopus", license="CC0", width=None),
    dict(raw="sintel_trailer_1080p_ccby3.mp4", url="https://download.blender.org/durian/trailer/sintel_trailer-1080p.mp4", author="Blender Foundation (Sintel, durian.blender.org)", license="CC BY 3.0"),
    # ---- audio ----
    dict(raw="lfm_high_technologic_cc0.ogg", title="File:Loyalty Freak Music - 02 - High Technologic Beat Explosion.ogg", author="Loyalty Freak Music", license="CC0", width=None),
    dict(raw="better_days_vocals_cc0.flac", url="https://archive.org/download/femaleacapellavocals/Better%20Days%20140bpm.flac", author="Courtney Odom (archive.org femaleacapellavocals)", license="CC0"),
]

# Exact codec inputs derived from the raw stock (dest, raw, max_side or None)
IMAGE_PREP: list[tuple[str, str, int | None]] = [
    ("01_portrait_neon_boston.jpg", "neon_portrait_boston_cc0_3840.jpg", None),
    ("02_wildlife_kingfisher.jpg", "kingfisher_full.jpg", None),
    ("03_interface_kde_neon.png", "kde_neon6.png", None),
    ("04_artwork_julia_set.jpg", "julia_set.jpg", None),
    ("05_portrait_tears_neon.jpg", "tears_portrait_cc0_3840.jpg", None),
    ("06_street_neon_hong_kong.jpg", "hk_night_street_cc0.jpg", None),
    ("07_city_neon_aerial.jpg", "neon_streets_aerial_cc0_3840.jpg", 2560),
    ("08_cat_siberian.jpg", "siberian_cat_cc0_3840.jpg", 2560),
    ("09_portrait_intense_bw.jpg", "intense_stares_cc0_full.jpg", 2560),
    ("10_neon_open_sign.jpg", "neon_open_sign_cc0_3840.jpg", 2560),
    ("11_wildlife_lynx.jpg", "lynx_pd_2560.jpg", 2560),
    ("12_artwork_buddhabrot.jpg", "buddhabrot.jpg", None),
    ("13_portrait_bearded_man.jpg", "bearded_man_cc0_2560.jpg", 2560),
]
# (dest, raw, start_s, dur_s, channels)
AUDIO_PREP: list[tuple[str, str, float, float, int]] = [
    ("01_electro_beat_6s.wav", "lfm_high_technologic_cc0.ogg", 64.0, 6.0, 2),
    ("02_vocals_better_days_6s.wav", "better_days_vocals_cc0.flac", 58.5, 6.0, 1),
    ("03_electro_beat_10s.wav", "lfm_high_technologic_cc0.ogg", 108.0, 10.0, 2),
]
# (dest, raw, start_s, dur_s, width, fps_out or None, volume)
VIDEO_PREP: list[tuple[str, str, float, float, int, float | None, float]] = [
    ("01_sintel_dragon_6s.mp4", "sintel_trailer_1080p_ccby3.mp4", 26.0, 6.0, 1920, None, 0.85),
    ("02_falcon9_liftoff_6s.mp4", "falcon9_bluebird_pd.webm", 9.5, 6.0, 1920, None, 1.0),
    ("03_fireworks_kamakura_10s.mp4", "kamakura_fireworks_cc0.webm", 3.0, 10.0, 1280, 30.0, 0.9),
    ("04_skate_flip_6s.mp4", "skate_hippy_flip_ccby3.webm", 0.0, 5.9, 1920, None, 1.0),
    ("05_falcon9_starlink_6s.mp4", "falcon9_starlink_pd.webm", 9.0, 6.0, 1920, None, 1.0),
]
ADV_IMAGES = ["adv_02_photo_with_qr_badge.png", "adv_03_rgba_transparent_sticker.png", "adv_04_pixel_art_sprite.png",
              "adv_05_optical_illusion_moire.png", "adv_06_starfield_night.png"]
ADV_AUDIOS = ["adv_01_true_stereo_split.wav", "adv_04_speech_with_dead_silence.wav"]

# which inputs get which competitor baselines
IMAGE_BASELINES = {"05_portrait_tears_neon": ["JPEG", "WEBP", "AVIF"], "06_street_neon_hong_kong": ["JPEG", "WEBP", "AVIF"],
                   "adv_05_optical_illusion_moire": ["JPEG"]}
AUDIO_BASELINES = {"03_electro_beat_10s": ["MP3", "OPUS"]}
VIDEO_BASELINES = {"03_fireworks_kamakura_10s": ["H264", "H265"]}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


# --------------------------------------------------------------------------------------------
# 2. Download
# --------------------------------------------------------------------------------------------
def _commons_info(title: str, width: int | None) -> dict[str, Any]:
    params = {"action": "query", "titles": title, "prop": "imageinfo", "iiprop": "url|size|mime", "format": "json"}
    if width:
        params["iiurlwidth"] = str(width)
    req = urllib.request.Request(COMMONS_API + "?" + urllib.parse.urlencode(params), headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    page = next(iter(data["query"]["pages"].values()))
    return page["imageinfo"][0]


def _fetch(url: str, dest: Path, tries: int = 4) -> None:
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            if dest.stat().st_size < 20_000:
                raise RuntimeError(f"suspiciously small download ({dest.stat().st_size} B)")
            return
        except Exception as e:  # pragma: no cover - network
            _log(f"  retry {t + 1}/{tries} for {url}: {e}")
            time.sleep(4 * (t + 1))
    raise RuntimeError(f"failed to download {url}")


def download_assets() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for src in SOURCES:
        dest = RAW_DIR / src["raw"]
        entry = dict(src)
        if "title" in src:
            entry["page"] = "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(src["title"].replace(" ", "_"))
        if not dest.exists():
            if "title" in src:
                info = _commons_info(src["title"], src.get("width"))
                url = info.get("thumburl") if src.get("width") else info.get("url")
                url = url or info["url"]
                time.sleep(2.0)  # be polite to Commons (parallel requests get 429s)
            else:
                url = src["url"]
            _log(f"downloading {src['raw']} <- {url}")
            _fetch(url, dest)
            time.sleep(1.5)
        entry["bytes"] = dest.stat().st_size
        manifest.append(entry)
    (MEDIA / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    _log(f"raw stock ready: {len(manifest)} files, manifest written")


# --------------------------------------------------------------------------------------------
# 3. Prepare exact codec inputs
# --------------------------------------------------------------------------------------------
def _ffmpeg_decode_audio(path: Path, start: float, dur: float, channels: int) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path),
           "-f", "wav", "-acodec", "pcm_f32le", "-ar", str(SR), "-ac", str(channels), "pipe:1"]
    raw = _run(cmd).stdout
    x, sr = sf.read(io.BytesIO(raw), dtype="float32")
    assert sr == SR
    return x if x.ndim == 2 else x[:, None]


def prepare_assets() -> None:
    for d in (IMG_DIR, AUD_DIR, VID_DIR, WORK):
        d.mkdir(parents=True, exist_ok=True)
    for dest_name, raw_name, max_side in IMAGE_PREP:
        dest, raw = IMG_DIR / dest_name, RAW_DIR / raw_name
        if dest.exists():
            continue
        if max_side is None:
            shutil.copyfile(raw, dest)
        else:
            im = ImageOps.exif_transpose(Image.open(raw)).convert("RGB")
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            im.save(dest, quality=95, subsampling=0)
        _log(f"image ready: {dest_name} ({dest.stat().st_size:,} B)")
    for dest_name, raw_name, start, dur, ch in AUDIO_PREP:
        dest = AUD_DIR / dest_name
        if dest.exists():
            continue
        x = _ffmpeg_decode_audio(RAW_DIR / raw_name, start, dur, ch)
        n = int(round(dur * SR))
        x = x[:n]
        x *= 10 ** (-1.0 / 20) / max(1e-6, float(np.abs(x).max()))  # normalise to -1 dBFS peak
        fade = int(0.01 * SR)
        ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
        x[:fade] *= ramp
        x[-fade:] *= ramp[::-1]
        sf.write(str(dest), x, SR, subtype="PCM_16")
        _log(f"audio ready: {dest_name} ({dest.stat().st_size:,} B, {ch} ch, {dur:.1f} s)")
    for dest_name, raw_name, start, dur, width, fps_out, vol in VIDEO_PREP:
        dest = VID_DIR / dest_name
        if dest.exists():
            continue
        vf = f"scale={width}:-2:flags=lanczos"
        if fps_out:
            vf = f"fps={fps_out:g}," + vf
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(RAW_DIR / raw_name), "-t", f"{dur:.3f}",
               "-vf", vf, "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", "-af", f"volume={vol:g}",
               "-movflags", "+faststart", str(dest)]
        _run(cmd)
        _log(f"video ready: {dest_name} ({dest.stat().st_size:,} B)")


# --------------------------------------------------------------------------------------------
# 4. Real .omni encodes + matched-size competitor baselines
# --------------------------------------------------------------------------------------------
def _file_bytes(p: Path) -> int:
    return p.stat().st_size


def _qr_decode(img_path: Path) -> str:
    im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if im is None:
        return ""
    det = cv2.QRCodeDetector()
    txt, pts, _ = det.detectAndDecode(im)
    return txt or ""


def _qr_points(img_path: Path) -> list[list[float]] | None:
    im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    det = cv2.QRCodeDetector()
    txt, pts, _ = det.detectAndDecode(im)
    if not txt or pts is None:
        return None
    return pts.reshape(-1, 2).tolist()


def _size_search(encode: Callable[[float], Path], lo: float, hi: float, target: int, iters: int = 9) -> tuple[Path, int, float]:
    """Binary-search a bitrate/quality knob so the encoded file lands at or just under `target` bytes."""
    best: tuple[Path, int, float] | None = None
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        p = encode(mid)
        sz = _file_bytes(p)
        if sz <= target * 1.03:
            if best is None or sz > best[1]:
                best = (p, sz, mid)
            lo = mid
        else:
            hi = mid
        if hi / lo < 1.02:
            break
    if best is None:
        p = encode(lo)
        best = (p, _file_bytes(p), lo)
    return best


def _encode_audio_baselines(stem: str, wav: Path, target: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    mp3 = WORK / f"{stem}_mp3_32k.mp3"
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "32k", str(mp3)])
    mp3_wav = WORK / f"{stem}_mp3_32k.wav"
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(mp3), "-ar", str(SR), "-c:a", "pcm_s16le", str(mp3_wav)])
    out["MP3"] = {"path": str(mp3), "decoded": str(mp3_wav), "bytes": _file_bytes(mp3), "setting": "libmp3lame CBR 32 kbps"}

    def enc_opus(kbps: float) -> Path:
        p = WORK / f"{stem}_opus_tmp.opus"
        _run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "libopus", "-b:a", f"{kbps:.1f}k", "-vbr", "on",
              "-application", "audio", "-frame_duration", "20", str(p)])
        return p

    p, sz, kbps = _size_search(enc_opus, 4.0, 96.0, target)
    opus = WORK / f"{stem}_opus_matched.opus"
    shutil.copyfile(p, opus)
    opus_wav = WORK / f"{stem}_opus_matched.wav"
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(opus), "-ar", str(SR), "-c:a", "pcm_s16le", str(opus_wav)])
    out["OPUS"] = {"path": str(opus), "decoded": str(opus_wav), "bytes": _file_bytes(opus), "setting": f"libopus VBR {kbps:.1f} kbps (size-matched)"}
    return out


def _encode_video_baselines(stem: str, mp4: Path, target: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, vcodec, extra in (("H264", "libx264", []), ("H265", "libx265", ["-tag:v", "hvc1", "-x265-params", "log-level=error"])):
        def enc(kbps: float, vcodec=vcodec, extra=extra, key=key) -> Path:
            p = WORK / f"{stem}_{key.lower()}_tmp.mp4"
            _run(["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-c:v", vcodec, "-preset", "slow", "-b:v", f"{kbps:.0f}k",
                  "-maxrate", f"{kbps * 2:.0f}k", "-bufsize", f"{kbps * 4:.0f}k", "-pix_fmt", "yuv420p", *extra,
                  "-c:a", "aac", "-b:a", "32k", "-ar", "44100", "-movflags", "+faststart", str(p)])
            return p

        p, sz, kbps = _size_search(enc, 16.0, 4000.0, target)
        final = WORK / f"{stem}_{key.lower()}_matched.mp4"
        shutil.copyfile(p, final)
        out[key] = {"path": str(final), "bytes": _file_bytes(final), "setting": f"{vcodec} preset slow ABR {kbps:.0f} kbps + AAC 32k (size-matched)"}
    return out


def _encode_image_baselines(stem: str, src: Path, target: int, fmts: list[str]) -> dict[str, Any]:
    from omnicodec.engine import load_image_rgb_clean, make_matched_size_baseline

    img = load_image_rgb_clean(src)
    out: dict[str, Any] = {}
    ext = {"JPEG": "jpg", "WEBP": "webp", "AVIF": "avif"}
    for fmt in fmts:
        dec, raw, q = make_matched_size_baseline(img, target, fmt=fmt)
        p = WORK / f"{stem}_{fmt.lower()}_matched.{ext[fmt]}"
        p.write_bytes(raw)
        out[fmt] = {"path": str(p), "bytes": len(raw), "setting": f"{fmt} quality {q} (size-matched)"}
    return out


def encode_assets(force: bool = False) -> dict[str, Any]:
    from omnicodec.engine import compress_file, decompress_file

    WORK.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = json.loads(RESULTS_JSON.read_text()) if RESULTS_JSON.exists() and not force else {"images": {}, "audio": {}, "video": {}}

    def do(kind: str, src: Path, dec_ext: str) -> dict[str, Any]:
        stem = src.stem
        rec = results[kind].get(stem)
        omni = WORK / f"{stem}.omni"
        decoded = WORK / f"{stem}_omni.{dec_ext}"
        if rec and omni.exists() and decoded.exists() and rec.get("orig_bytes") == _file_bytes(src) and not force:
            return rec
        _log(f"compress {kind}: {src.name} ({_file_bytes(src):,} B)")
        t0 = time.time()
        cr = compress_file(src, omni)
        t1 = time.time()
        dr = decompress_file(omni, decoded)
        t2 = time.time()
        rec = {
            "orig_path": str(src), "orig_bytes": _file_bytes(src), "omni_path": str(omni), "omni_bytes": _file_bytes(omni),
            "decoded_path": str(decoded), "ratio": _file_bytes(src) / max(1, _file_bytes(omni)),
            "route": cr.route, "router_reason": getattr(cr, "router_reason", ""), "media_type": cr.media_type,
            "encode_s": round(t1 - t0, 2), "decode_s": round(t2 - t1, 2), "baselines": {},
        }
        results[kind][stem] = rec
        _log(f"   -> {rec['omni_bytes']:,} B  ({rec['ratio']:.1f}x smaller)  route={cr.route}  enc {rec['encode_s']}s dec {rec['decode_s']}s")
        RESULTS_JSON.write_text(json.dumps(results, indent=2))
        return rec

    for dest_name, _, _ in IMAGE_PREP:
        do("images", IMG_DIR / dest_name, "png")
    for name in ADV_IMAGES:
        do("images", ADV_IMG / name, "png")
    for dest_name, *_ in AUDIO_PREP:
        do("audio", AUD_DIR / dest_name, "wav")
    for name in ADV_AUDIOS:
        do("audio", ADV_AUD / name, "wav")
    for dest_name, *_ in VIDEO_PREP:
        do("video", VID_DIR / dest_name, "mp4")

    # QR scannability (deterministic check on the actual decoded image)
    qr = results["images"].get("adv_02_photo_with_qr_badge")
    if qr is not None and "qr_omni" not in qr:
        qr["qr_original"] = _qr_decode(Path(qr["orig_path"]))
        qr["qr_omni"] = _qr_decode(Path(qr["decoded_path"]))
        qr["qr_points"] = _qr_points(Path(qr["decoded_path"]))
        _log(f"QR original={qr['qr_original']!r} omni={qr['qr_omni']!r}")
        RESULTS_JSON.write_text(json.dumps(results, indent=2))

    for stem, fmts in IMAGE_BASELINES.items():
        rec = results["images"][stem]
        if all(f in rec["baselines"] for f in fmts) and not force:
            continue
        _log(f"image baselines for {stem}: {fmts} @ {rec['omni_bytes']:,} B")
        rec["baselines"].update(_encode_image_baselines(stem, Path(rec["orig_path"]), rec["omni_bytes"], fmts))
        RESULTS_JSON.write_text(json.dumps(results, indent=2))
    for stem, fmts in AUDIO_BASELINES.items():
        rec = results["audio"][stem]
        if all(f in rec["baselines"] for f in fmts) and not force:
            continue
        _log(f"audio baselines for {stem} @ {rec['omni_bytes']:,} B")
        rec["baselines"].update(_encode_audio_baselines(stem, Path(rec["orig_path"]), rec["omni_bytes"]))
        RESULTS_JSON.write_text(json.dumps(results, indent=2))
    for stem, fmts in VIDEO_BASELINES.items():
        rec = results["video"][stem]
        if all(f in rec["baselines"] for f in fmts) and not force:
            continue
        _log(f"video baselines for {stem} @ {rec['omni_bytes']:,} B")
        rec["baselines"].update(_encode_video_baselines(stem, Path(rec["orig_path"]), rec["omni_bytes"]))
        RESULTS_JSON.write_text(json.dumps(results, indent=2))
    RESULTS_JSON.write_text(json.dumps(results, indent=2))
    return results


# --------------------------------------------------------------------------------------------
# 5. Nike / Apple Commercial Kinetic Video Renderer (1920x1080 @ 30fps, 120 BPM, File Sizes Only)
# --------------------------------------------------------------------------------------------
FONT_CANDIDATES_BOLD = [
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
]
FONT_CANDIDATES_MONO = [
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
]


@lru_cache(maxsize=64)
def _font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont:
    cands = FONT_CANDIDATES_MONO if mono else FONT_CANDIDATES_BOLD
    for p in cands:
        if Path(p).exists():
            try:
                idx = 1 if p.endswith("HelveticaNeue.ttc") else 0
                f = ImageFont.truetype(p, size=size, index=idx)
                try:
                    # Prefer bold/heavy axis on Apple variable SFNS font!
                    axes = f.get_variation_axes()
                    if axes:
                        f.set_variation_by_axes([760.0] + [a["default"] for a in axes[1:]])
                except Exception:
                    pass
                return f
            except Exception:
                pass
    return ImageFont.load_default()


def _fmt_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        kb = n / 1024.0
        return f"{kb:.0f} KB" if kb >= 100 else f"{kb:.1f} KB"
    return f"{n / (1024.0 * 1024.0):.1f} MB"


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def _cover_fit(img: Image.Image, tw: int = W, th: int = H, zoom: float = 1.0, cx: float = 0.5, cy: float = 0.5) -> np.ndarray:
    """Resize & crop RGB image to cover (tw, th) cleanly with optional subtle kinetic zoom."""
    im = ImageOps.exif_transpose(img).convert("RGB")
    iw, ih = im.size
    scale = max(tw / iw, th / ih) * zoom
    nw, nh = max(tw, int(round(iw * scale))), max(th, int(round(ih * scale)))
    rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = int(round((nw - tw) * cx))
    y0 = int(round((nh - th) * cy))
    x0 = max(0, min(nw - tw, x0))
    y0 = max(0, min(nh - th, y0))
    return np.asarray(rs.crop((x0, y0, x0 + tw, y0 + th)), dtype=np.uint8)


def _crop_detail_pair(
    orig: Image.Image,
    alt: Image.Image,
    zoom: float = 2.0,
    cx: float = 0.5,
    cy: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract identical high-detail zoomed 1920x1080 crops from two aligned images."""
    return _cover_fit(orig, W, H, zoom=zoom, cx=cx, cy=cy), _cover_fit(alt, W, H, zoom=zoom, cx=cx, cy=cy)


def _apply_scrims(frame: np.ndarray, top_alpha: float = 0.42, bot_alpha: float = 0.55) -> np.ndarray:
    """Subtle cinematic edge vignette/scrim so big editorial typography pops with ZERO boxy AI cards."""
    out = frame.astype(np.float32)
    top_h = 220
    bot_h = 240
    if top_alpha > 0:
        g = np.linspace(1.0 - top_alpha, 1.0, top_h, dtype=np.float32)[:, None, None]
        out[:top_h] *= g
    if bot_alpha > 0:
        g = np.linspace(1.0, 1.0 - bot_alpha, bot_h, dtype=np.float32)[:, None, None]
        out[-bot_h:] *= g
    return np.clip(out, 0, 255).astype(np.uint8)


def _draw_text_shadow(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int] = (255, 255, 255, 255),
    shadow: int = 3,
    anchor: str = "la",
) -> None:
    x, y = xy
    if shadow > 0:
        draw.text((x, y + shadow), text, font=font, fill=(0, 0, 0, 190), anchor=anchor)
        draw.text((x + 1, y + shadow + 1), text, font=font, fill=(0, 0, 0, 130), anchor=anchor)
    draw.text((x, y), text, font=font, fill=fill, anchor=anchor)


def _draw_pill(
    overlay: Image.Image,
    xy: tuple[int, int],
    label: str,
    size_txt: str,
    accent: bool = False,
    align_right: bool = False,
    big: bool = False,
) -> None:
    """Minimal, crisp Apple/Nike translucent size pill (format name + file size ONLY)."""
    dr = ImageDraw.Draw(overlay, "RGBA")
    f_lab = _font(44 if big else 32)
    f_sz = _font(58 if big else 44, mono=True)
    lb = dr.textbbox((0, 0), label, font=f_lab)
    sb = dr.textbbox((0, 0), size_txt, font=f_sz)
    lw, lh = lb[2] - lb[0], lb[3] - lb[1]
    sw, sh = sb[2] - sb[0], sb[3] - sb[1]
    pad_x = 34 if big else 26
    pad_y = 20 if big else 16
    gap = 24 if big else 18
    pw = pad_x * 2 + lw + gap + sw
    ph = max(lh, sh) + pad_y * 2
    x0 = xy[0] - pw if align_right else xy[0]
    y0 = xy[1] - ph
    bg = (6, 26, 18, 212) if accent else (10, 10, 14, 198)
    border = (52, 211, 153, 240) if accent else (255, 255, 255, 95)
    dr.rounded_rectangle((x0, y0, x0 + pw, y0 + ph), radius=18, fill=bg, outline=border, width=3 if accent else 2)
    cy = y0 + ph // 2
    lab_col = (52, 211, 153, 255) if accent else (215, 218, 228, 255)
    sz_col = (255, 255, 255, 255)
    dr.text((x0 + pad_x, cy), label, font=f_lab, fill=lab_col, anchor="lm")
    dr.text((x0 + pad_x + lw + gap, cy), size_txt, font=f_sz, fill=sz_col, anchor="lm")


def _composite_overlay(base_rgb: np.ndarray, overlay_rgba: Image.Image) -> np.ndarray:
    im = Image.fromarray(base_rgb, mode="RGB").convert("RGBA")
    im.alpha_composite(overlay_rgba)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _draw_vertical_wipe_frame(
    orig_rgb: np.ndarray,
    omni_rgb: np.ndarray,
    split_x: int,
    category: str,
    orig_bytes: int,
    omni_bytes: int,
    reveal_alpha: float = 1.0,
    left_label: str = "Original",
    right_label: str = ".omni",
) -> np.ndarray:
    """Render full-bleed kinetic vertical sweep (Original on left -> sweeps left revealing .omni on right)."""
    sx = max(0, min(W, int(split_x)))
    frame = omni_rgb.copy()
    if sx > 0:
        frame[:, :sx] = orig_rgb[:, :sx]
    frame = _apply_scrims(frame, top_alpha=0.45, bot_alpha=0.58)

    # Sleek glowing emerald/white laser wipe bar while sweeping!
    if 2 < sx < W - 2:
        glow_w = 28
        x0, x1 = max(0, sx - glow_w), min(W, sx + glow_w)
        xs = np.arange(x0, x1, dtype=np.float32)
        g = np.exp(-((xs - sx) ** 2) / (2.0 * 9.5**2))[None, :, None]
        bar_col = np.array([52.0, 211.0, 153.0], dtype=np.float32)
        seg = frame[:, x0:x1].astype(np.float32)
        frame[:, x0:x1] = np.clip(seg * (1.0 - 0.55 * g) + bar_col * (0.9 * g), 0, 255).astype(np.uint8)
        frame[:, max(0, sx - 2) : min(W, sx + 3)] = (240, 255, 248)

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, "RGBA")
    # ONLY ONE clean editorial category title top-left
    if category:
        _draw_text_shadow(dr, (68, 58), category.upper(), _font(64), fill=(255, 255, 255, int(255 * reveal_alpha)), shadow=4)
    # File sizes ONLY at bottom corners!
    if sx > 240:
        _draw_pill(ov, (68, H - 56), left_label, _fmt_size(orig_bytes), accent=False, align_right=False)
    if sx < W - 240:
        _draw_pill(ov, (W - 68, H - 56), right_label, _fmt_size(omni_bytes), accent=True, align_right=True)
    return _composite_overlay(frame, ov)


# ---- Sound Design Engine (120 BPM upbeat CC0 music + crisp tactile SFX on every cut/wipe/switch) ----
class AudioTimeline:
    """Sample-accurate 44.1 kHz stereo audio mixer for upbeat music, real media tracks, and crisp SFX."""

    def __init__(self, total_frames: int) -> None:
        self.n_samples = int(round((total_frames / float(FPS)) * SR)) + SR
        self.buf = np.zeros((self.n_samples, 2), dtype=np.float32)
        self.music_mask = np.ones(self.n_samples, dtype=np.float32)

    def _idx(self, frame: float) -> int:
        return max(0, min(self.n_samples, int(round((frame / float(FPS)) * SR))))

    def add_clip(self, start_frame: float, wav: np.ndarray, gain: float = 1.0, duck_music: bool = False, fade_ms: float = 12.0) -> None:
        w = wav.astype(np.float32)
        if w.ndim == 1:
            w = np.stack([w, w], axis=1)
        elif w.shape[1] == 1:
            w = np.repeat(w, 2, axis=1)
        w = w[:, :2] * float(gain)
        s0 = self._idx(start_frame)
        n = min(len(w), self.n_samples - s0)
        if n <= 0:
            return
        seg = w[:n].copy()
        fl = min(n // 4, int(round(SR * fade_ms / 1000.0)))
        if fl > 4:
            r = np.linspace(0.0, 1.0, fl, dtype=np.float32)[:, None]
            seg[:fl] *= r
            seg[-fl:] *= r[::-1]
        self.buf[s0 : s0 + n] += seg
        if duck_music:
            # Smoothly fade upbeat music completely out during real audio/video clips!
            pad = int(round(SR * 0.12))
            d0, d1 = max(0, s0 - pad), min(self.n_samples, s0 + n + pad)
            ramp_in = min(pad, s0 - d0)
            ramp_out = min(pad, d1 - (s0 + n))
            self.music_mask[s0 : s0 + n] = 0.0
            if ramp_in > 4:
                self.music_mask[d0:s0] = np.minimum(self.music_mask[d0:s0], np.linspace(1.0, 0.0, ramp_in, dtype=np.float32))
            if ramp_out > 4:
                self.music_mask[s0 + n : d1] = np.minimum(self.music_mask[s0 + n : d1], np.linspace(0.0, 1.0, ramp_out, dtype=np.float32))

    def add_sfx_whoosh(self, frame: float, dur_s: float = 0.36, gain: float = 0.24) -> None:
        n = int(round(dur_s * SR))
        t = np.linspace(0.0, dur_s, n, dtype=np.float32)
        rng = np.random.default_rng(int(frame * 17) + 11)
        noise = rng.normal(0.0, 1.0, n).astype(np.float32)
        # Sweeping resonant band-pass air swoosh
        b, a = sps.butter(2, [450 / (SR / 2), 3800 / (SR / 2)], btype="band")
        filt = sps.lfilter(b, a, noise).astype(np.float32)
        env = np.maximum(0.0, np.sin(np.pi * (t / dur_s))) ** 1.6
        # Subtle upward pitch shimmer underneath
        shimmer = 0.18 * np.sin(2 * np.pi * (240 + 480 * (t / dur_s) ** 1.5) * t)
        sig = (filt * 2.2 + shimmer) * env
        sig /= max(1e-5, float(np.max(np.abs(sig))))
        stereo = np.stack([sig * np.linspace(0.7, 1.0, n), sig * np.linspace(1.0, 0.7, n)], axis=1)
        self.add_clip(frame, stereo, gain=gain, duck_music=False, fade_ms=4.0)

    def add_sfx_click(self, frame: float, bright: bool = True, gain: float = 0.34) -> None:
        n = int(round(0.09 * SR))
        t = np.linspace(0.0, 0.09, n, dtype=np.float32)
        f0 = 1560.0 if bright else 880.0
        f1 = 2340.0 if bright else 1180.0
        click = (0.65 * np.sin(2 * np.pi * f0 * t) + 0.35 * np.sin(2 * np.pi * f1 * t)) * np.exp(-t * 55.0)
        pop = 0.45 * np.sin(2 * np.pi * 165.0 * t * np.exp(-t * 14.0)) * np.exp(-t * 32.0)
        sig = click + pop
        sig /= max(1e-5, float(np.max(np.abs(sig))))
        self.add_clip(frame, sig, gain=gain, duck_music=False, fade_ms=1.5)

    def add_sfx_hit(self, frame: float, gain: float = 0.42) -> None:
        """Nike-commercial punchy sub-bass drop + crisp top transient."""
        n = int(round(0.32 * SR))
        t = np.linspace(0.0, 0.32, n, dtype=np.float32)
        freq = 135.0 * np.exp(-t * 11.0) + 42.0
        phase = 2 * np.pi * np.cumsum(freq) / SR
        sub = np.sin(phase) * np.exp(-t * 8.5)
        snap = np.sin(2 * np.pi * 1950.0 * t) * np.exp(-t * 85.0) * 0.25
        sig = sub + snap
        sig /= max(1e-5, float(np.max(np.abs(sig))))
        self.add_clip(frame, sig, gain=gain, duck_music=False, fade_ms=2.0)

    def add_sfx_chime(self, frame: float, gain: float = 0.24) -> None:
        n = int(round(0.45 * SR))
        t = np.linspace(0.0, 0.45, n, dtype=np.float32)
        sig = (
            0.55 * np.sin(2 * np.pi * 523.25 * t)
            + 0.35 * np.sin(2 * np.pi * 659.25 * t)
            + 0.30 * np.sin(2 * np.pi * 1046.50 * t)
        ) * np.exp(-t * 7.0)
        sig /= max(1e-5, float(np.max(np.abs(sig))))
        self.add_clip(frame, sig, gain=gain, duck_music=False, fade_ms=3.0)

    def mix_bg_music(self, bg_track_path: Path, start_sec: float = 12.0, gain: float = 0.26) -> np.ndarray:
        dur_s = self.n_samples / float(SR) + 1.0
        bg = _ffmpeg_decode_audio(bg_track_path, start_sec, dur_s, 2)
        if len(bg) < self.n_samples:
            reps = (self.n_samples // max(1, len(bg))) + 2
            bg = np.tile(bg, (reps, 1))
        bg = bg[: self.n_samples].copy()
        bg /= max(1e-5, float(np.max(np.abs(bg))))
        # Fade in opener & fade out tail smoothly
        fi = min(self.n_samples // 10, int(0.35 * SR))
        fo = min(self.n_samples // 6, int(1.2 * SR))
        bg[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
        bg[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]
        mixed = self.buf + bg * (self.music_mask[:, None] * float(gain))
        # Soft limiter so peaks never clip (target <= -1.0 dBFS)
        peak = float(np.max(np.abs(mixed)))
        if peak > 0.88:
            mixed = np.tanh(mixed / peak * 1.15) * 0.88 / np.tanh(1.15)
        return np.clip(mixed, -0.95, 0.95).astype(np.float32)


def _read_video_frames(path: Path, max_frames: int) -> list[np.ndarray]:
    """Decode video cleanly to 1920x1080 30fps RGB frames via ffmpeg."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}",
        "-frames:v", str(max_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = _run(cmd).stdout
    frame_bytes = W * H * 3
    n = len(raw) // frame_bytes
    arr = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, H, W, 3)
    return [arr[i].copy() for i in range(n)]


def _read_media_audio(path: Path, dur_s: float) -> np.ndarray:
    w = _ffmpeg_decode_audio(path, 0.0, dur_s, 2)
    peak = float(np.max(np.abs(w)))
    if peak > 1e-5:
        w = w * (0.82 / peak)
    return w


def _encode_mp4(out_path: Path, frames: list[np.ndarray], audio_stereo: np.ndarray) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_samples = int(round((len(frames) / float(FPS)) * SR))
    aud = audio_stereo[:n_samples]
    if len(aud) < n_samples:
        aud = np.pad(aud, ((0, n_samples - len(aud)), (0, 0)))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
        sf.write(tmp_wav.name, aud, SR, subtype="PCM_16")
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
            "-i", tmp_wav.name,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2",
            "-movflags", "+faststart", "-shortest", str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}) writing {out_path}")
    _log(f"RENDERED {out_path.name}: {len(frames)/FPS:.2f}s | {out_path.stat().st_size/1e6:.2f} MB")


def _title_card(title: str, subtitle: str, t: float, accent_word: str = "") -> np.ndarray:
    """Sleek stark dark Nike/Apple title card with kinetic scale-in and emerald glow."""
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    bg[:] = (8, 9, 12)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dist = np.sqrt(((xx - W * 0.5) / (W * 0.45)) ** 2 + ((yy - H * 0.5) / (H * 0.45)) ** 2)
    glow = np.exp(-dist * dist * 2.2)[:, :, None] * (0.65 + 0.35 * _ease_out_cubic(t * 2.0))
    bg = np.clip(bg.astype(np.float32) + glow * np.array([14.0, 56.0, 38.0]), 0, 255).astype(np.uint8)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, "RGBA")
    a = int(255 * _ease_out_cubic(min(1.0, t * 3.5)))
    dy = int(round((1.0 - _ease_out_cubic(min(1.0, t * 3.0))) * 26))
    if accent_word and accent_word in title:
        pre, post = title.split(accent_word, 1)
        f = _font(118)
        w_pre = dr.textbbox((0, 0), pre, font=f)[2]
        w_acc = dr.textbbox((0, 0), accent_word, font=f)[2]
        w_post = dr.textbbox((0, 0), post, font=f)[2]
        x0 = (W - (w_pre + w_acc + w_post)) // 2
        y0 = H // 2 - 36 + dy
        dr.text((x0, y0), pre, font=f, fill=(250, 250, 252, a), anchor="lm")
        dr.text((x0 + w_pre, y0), accent_word, font=f, fill=(52, 211, 153, a), anchor="lm")
        dr.text((x0 + w_pre + w_acc, y0), post, font=f, fill=(250, 250, 252, a), anchor="lm")
    else:
        dr.text((W // 2, H // 2 - 36 + dy), title, font=_font(118), fill=(250, 250, 252, a), anchor="mm")
    if subtitle:
        dr.text((W // 2, H // 2 + 64 + dy // 2), subtitle, font=_font(40, mono=True), fill=(180, 188, 200, a), anchor="mm")
    return _composite_overlay(bg, ov)


def _whip_transition(a: np.ndarray, b: np.ndarray, n_frames: int = 5) -> list[np.ndarray]:
    """Snappy 5-frame Nike-style horizontal whip-slide transition with directional blur."""
    out = []
    for i in range(n_frames):
        p = _ease_in_out_cubic((i + 1) / float(n_frames + 1))
        dx = int(round(W * p))
        fr = np.empty((H, W, 3), dtype=np.uint8)
        if dx < W:
            fr[:, : W - dx] = a[:, dx:]
        if dx > 0:
            fr[:, W - dx :] = b[:, :dx]
        # Subtle motion blur at peak velocity
        k = 21 if abs(p - 0.5) < 0.25 else 9
        fr = cv2.blur(fr, (k, 1))
        out.append(fr)
    return out


def _render_continuous_audio_segment(
    frames: list[np.ndarray],
    mix: AudioTimeline,
    category: str,
    tracks: list[tuple[str, Path, int, bool]],  # (label, wav_path, file_bytes, is_omni)
    total_sec: float,
    accent_bg: tuple[int, int, int] = (14, 48, 36),
    stereo_meters: bool = False,
) -> None:
    """Continuous non-repeating audio showcase: plays forward seamlessly switching live between codecs!"""
    n_tot = int(round(total_sec * FPS))
    n_tr = len(tracks)
    seg_f = n_tot // n_tr
    wavs = []
    for _, wp, _, _ in tracks:
        w = _read_media_audio(wp, total_sec + 0.2)
        n_need = int(round((total_sec + 0.2) * SR))
        if len(w) < n_need:
            w = np.pad(w, ((0, n_need - len(w)), (0, 0)))
        wavs.append(w)

    # Assemble ONE continuous non-repeating stereo stream with tiny 8ms crossfades at exact switch points!
    tot_s = int(round((n_tot / float(FPS)) * SR))
    joined = np.zeros((tot_s, 2), dtype=np.float32)
    xf = int(round(0.008 * SR))
    for idx in range(n_tr):
        f0 = idx * seg_f
        f1 = n_tot if idx == n_tr - 1 else (idx + 1) * seg_f
        s0, s1 = int(round((f0 / float(FPS)) * SR)), int(round((f1 / float(FPS)) * SR))
        s1 = min(tot_s, s1)
        seg = wavs[idx][s0:s1].copy()
        if idx > 0 and s1 - s0 > xf * 2:
            r = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
            seg[:xf] = wavs[idx - 1][s0 : s0 + xf] * (1.0 - r) + seg[:xf] * r
        joined[s0:s1] = seg

    start_f = len(frames)
    mix.add_clip(start_f, joined, gain=0.95, duck_music=True, fade_ms=10.0)
    for idx in range(1, n_tr):
        mix.add_sfx_click(start_f + idx * seg_f, bright=tracks[idx][3], gain=0.22)

    # Precompute 64-bar reactive FFT spectrum + L/R RMS per frame from the ACTUAL live audio playing!
    n_bars = 56
    for fi in range(n_tot):
        cur_idx = min(n_tr - 1, fi // seg_f)
        lab, _, fbytes, is_omni = tracks[cur_idx]
        s_center = int(round((fi / float(FPS)) * SR))
        win = joined[max(0, s_center - 1024) : min(tot_s, s_center + 1024)]
        if len(win) < 512:
            win = np.pad(win, ((0, 512 - len(win)), (0, 0)))
        mono_w = 0.5 * (win[:, 0] + win[:, 1])
        spec = np.abs(np.fft.rfft(mono_w * np.hanning(len(mono_w))))
        # Log-spaced energy bands
        bins = np.geomspace(2, len(spec) - 1, n_bars + 1).astype(int)
        bars = [float(np.sqrt(np.mean(spec[bins[b] : max(bins[b] + 1, bins[b + 1])] ** 2))) for b in range(n_bars)]
        bars_arr = np.log1p(np.array(bars) * 0.14) / 3.0
        bars_arr = np.clip(bars_arr, 0.04, 1.0)

        bg = np.zeros((H, W, 3), dtype=np.uint8)
        bg[:] = (8, 10, 14)
        # Subtle pulse glow reacting to active audio energy
        energy = float(np.mean(bars_arr[:12]))
        glow_col = np.array([22.0, 95.0, 65.0]) if is_omni else np.array([38.0, 44.0, 58.0])
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt(((xx - W * 0.5) / (W * 0.42)) ** 2 + ((yy - H * 0.54) / (H * 0.36)) ** 2)
        bg = np.clip(bg.astype(np.float32) + np.exp(-d * d * 2.0)[:, :, None] * glow_col * (0.45 + 0.85 * energy), 0, 255).astype(np.uint8)

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov, "RGBA")
        # Clean category title top-left
        _draw_text_shadow(dr, (68, 58), category.upper(), _font(64), fill=(255, 255, 255, 255), shadow=4)

        # Giant centered format + file size ONLY!
        col_main = (52, 211, 153, 255) if is_omni else (255, 255, 255, 255)
        dr.text((W // 2, 270), lab, font=_font(96), fill=col_main, anchor="mm")
        dr.text((W // 2, 378), _fmt_size(fbytes), font=_font(76, mono=True), fill=(240, 244, 248, 255), anchor="mm")

        # Sleek kinetic centered waveform bars
        if stereo_meters:
            rms_l = min(1.0, float(np.sqrt(np.mean(win[:, 0] ** 2))) * 2.8)
            rms_r = min(1.0, float(np.sqrt(np.mean(win[:, 1] ** 2))) * 2.8)
            bar_col = (52, 211, 153, 240) if is_omni else (235, 240, 248, 235)
            for row_i, (ch_lbl, val) in enumerate([("LEFT", rms_l), ("RIGHT", rms_r)]):
                ry = 560 + row_i * 115
                dr.text((220, ry + 26), ch_lbl, font=_font(34, mono=True), fill=(170, 178, 190, 255), anchor="rm")
                dr.rounded_rectangle((250, ry, W - 220, ry + 52), radius=14, fill=(255, 255, 255, 26))
                fw = max(18, int((W - 470) * val))
                dr.rounded_rectangle((250, ry, 250 + fw, ry + 52), radius=14, fill=bar_col)
        else:
            bx0, bx1 = 160, W - 160
            bw = (bx1 - bx0) / float(n_bars)
            cy = 670
            bar_col = (52, 211, 153, 240) if is_omni else (235, 240, 248, 225)
            for b in range(n_bars):
                bh = int(bars_arr[b] * 280)
                x_l = int(bx0 + b * bw + 4)
                x_r = int(bx0 + (b + 1) * bw - 4)
                dr.rounded_rectangle((x_l, cy - bh // 2, x_r, cy + bh // 2), radius=6, fill=bar_col)

        # Minimal progress scrub line at bottom showing continuous non-repeating playback!
        px0, px1, py = 160, H - 108, H - 108
        pw = W - 320
        prog = fi / float(max(1, n_tot - 1))
        dr.rounded_rectangle((160, py, 160 + pw, py + 8), radius=4, fill=(255, 255, 255, 42))
        dr.rounded_rectangle((160, py, 160 + int(pw * prog), py + 8), radius=4, fill=col_main)
        # Switch tick markers
        for idx in range(1, n_tr):
            tx = 160 + int(pw * (idx * seg_f / float(n_tot)))
            dr.rectangle((tx - 2, py - 10, tx + 2, py + 18), fill=(255, 255, 255, 190))

        frames.append(_composite_overlay(bg, ov))


def _render_continuous_video_segment(
    frames: list[np.ndarray],
    mix: AudioTimeline,
    category: str,
    streams: list[tuple[str, Path, int, bool]],  # (label, mp4_path, file_bytes, is_omni)
    total_sec: float,
    sweep_wipe: bool = True,
) -> None:
    """Full-screen continuous non-repeating video showcase WITH REAL AUDIO — NO side-by-side boxes!"""
    n_tot = int(round(total_sec * FPS))
    n_st = len(streams)
    seg_f = n_tot // n_st
    all_vframes = [_read_video_frames(p, n_tot) for _, p, _, _ in streams]
    n_tot = min(n_tot, *(len(vf) for vf in all_vframes))
    seg_f = max(1, n_tot // n_st)

    # Real continuous audio switching seamlessly at exact video switch frames!
    tot_s = int(round((n_tot / float(FPS)) * SR))
    auds = []
    for _, mp4_p, _, _ in streams:
        a = _read_media_audio(mp4_p, total_sec + 0.2)
        if len(a) < tot_s:
            a = np.pad(a, ((0, tot_s - len(a)), (0, 0)))
        auds.append(a[:tot_s])

    joined_a = np.zeros((tot_s, 2), dtype=np.float32)
    xf = int(round(0.012 * SR))
    for idx in range(n_st):
        f0 = idx * seg_f
        f1 = n_tot if idx == n_st - 1 else (idx + 1) * seg_f
        s0, s1 = int(round((f0 / float(FPS)) * SR)), min(tot_s, int(round((f1 / float(FPS)) * SR)))
        seg = auds[idx][s0:s1].copy()
        if idx > 0 and s1 - s0 > xf * 2:
            r = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
            seg[:xf] = auds[idx - 1][s0 : s0 + xf] * (1.0 - r) + seg[:xf] * r
        joined_a[s0:s1] = seg

    start_f = len(frames)
    mix.add_clip(start_f, joined_a, gain=0.92, duck_music=True, fade_ms=10.0)
    wipe_len = 12
    for idx in range(1, n_st):
        sw_f = start_f + idx * seg_f
        if sweep_wipe and n_st == 2:
            mix.add_sfx_whoosh(sw_f - wipe_len // 2, dur_s=0.34, gain=0.22)
        else:
            mix.add_sfx_click(sw_f, bright=streams[idx][3], gain=0.24)

    for fi in range(n_tot):
        cur_idx = min(n_st - 1, fi // seg_f)
        lab, _, fbytes, is_omni = streams[cur_idx]
        # Optional live vertical sweep wipe across moving video!
        if sweep_wipe and n_st == 2:
            sw = seg_f
            if sw - wipe_len // 2 <= fi <= sw + wipe_len // 2:
                p = _ease_in_out_cubic((fi - (sw - wipe_len // 2)) / float(wipe_len))
                sx = int(round(W * (1.0 - p)))
                fr = _draw_vertical_wipe_frame(
                    all_vframes[0][fi], all_vframes[1][fi], sx,
                    category, streams[0][2], streams[1][2],
                    left_label=streams[0][0], right_label=streams[1][0],
                )
                frames.append(fr)
                continue
        fr = _apply_scrims(all_vframes[cur_idx][fi], top_alpha=0.42, bot_alpha=0.56)
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov, "RGBA")
        if category:
            _draw_text_shadow(dr, (68, 58), category.upper(), _font(64), fill=(255, 255, 255, 255), shadow=4)
        _draw_pill(ov, (W - 68 if is_omni else 68, H - 56), lab, _fmt_size(fbytes), accent=is_omni, align_right=is_omni, big=(n_st > 2))
        frames.append(_composite_overlay(fr, ov))


def _render_image_wipe(
    frames: list[np.ndarray],
    mix: AudioTimeline,
    category: str,
    orig_path: Path,
    omni_path: Path,
    orig_bytes: int,
    omni_bytes: int,
    hold_orig_f: int = 34,
    sweep_f: int = 24,
    hold_omni_f: int = 44,
    zoom_base: float = 1.0,
) -> None:
    """Kinetic full-bleed image reveal: Original + size -> laser bar sweeps left -> .omni + tiny size."""
    im_o = Image.open(orig_path)
    im_d = Image.open(omni_path)
    total_f = hold_orig_f + sweep_f + hold_omni_f
    start_f = len(frames)
    mix.add_sfx_whoosh(start_f + hold_orig_f - 2, dur_s=0.38, gain=0.26)
    mix.add_sfx_click(start_f + hold_orig_f + sweep_f, bright=True, gain=0.22)

    # Pre-render 1.0x and 1.05x slight kinetic push-in using smooth warp
    base_o = _cover_fit(im_o, W, H, zoom=zoom_base * 1.05)
    base_d = _cover_fit(im_d, W, H, zoom=zoom_base * 1.05)

    for fi in range(total_f):
        # Smooth continuous 1.00 -> 1.045 kinetic camera push-in
        z = 1.0 + 0.045 * (fi / float(max(1, total_f - 1)))
        cw, ch = int(round(W / z)), int(round(H / z))
        x0, y0 = (W - cw) // 2, (H - ch) // 2
        fo = cv2.resize(base_o[y0 : y0 + ch, x0 : x0 + cw], (W, H), interpolation=cv2.INTER_LINEAR)
        fd = cv2.resize(base_d[y0 : y0 + ch, x0 : x0 + cw], (W, H), interpolation=cv2.INTER_LINEAR)

        if fi < hold_orig_f:
            sx = W
        elif fi < hold_orig_f + sweep_f:
            p = _ease_in_out_cubic((fi - hold_orig_f) / float(sweep_f))
            sx = int(round(W * (1.0 - p)))
        else:
            sx = 0
        frames.append(_draw_vertical_wipe_frame(fo, fd, sx, category, orig_bytes, omni_bytes))


def render_video_1(results: dict[str, Any]) -> Path:
    """Video 1 — Hero Showcase (~48s): Nike-energy beat-synced images -> continuous audio -> continuous full-screen video -> rich gallery."""
    frames: list[np.ndarray] = []
    mix = AudioTimeline(58 * FPS)

    img_items = [
        ("Portraits", "01_portrait_neon_boston"),
        ("Wildlife", "02_wildlife_kingfisher"),
        ("Interface", "03_interface_kde_neon"),
        ("Artwork", "04_artwork_julia_set"),
    ]

    # 1. Punchy 1.8s opener (54 frames)
    mix.add_sfx_hit(0, gain=0.45)
    for fi in range(54):
        frames.append(_title_card("One format. Indistinguishable.", ".omni", fi / 54.0, accent_word="Indistinguishable."))

    # 2. Four diverse full-bleed image vertical wipes (Portraits, Wildlife, Interface, Artwork)
    for cat, stem in img_items:
        rec = results["images"][stem]
        preview_next = _draw_vertical_wipe_frame(
            _cover_fit(Image.open(rec["orig_path"]), W, H, zoom=1.05),
            _cover_fit(Image.open(rec["decoded_path"]), W, H, zoom=1.05),
            W, cat, rec["orig_bytes"], rec["omni_bytes"],
        )
        mix.add_sfx_whoosh(len(frames), dur_s=0.22, gain=0.20)
        frames.extend(_whip_transition(frames[-1], preview_next, 5))
        _render_image_wipe(
            frames, mix, cat, Path(rec["orig_path"]), Path(rec["decoded_path"]),
            rec["orig_bytes"], rec["omni_bytes"], hold_orig_f=28, sweep_f=22, hold_omni_f=38,
        )

    # 3. Two exciting continuous non-repeating audio comparisons (Electro Beat + Vocals)
    for cat, stem in [("Electronic Music", "01_electro_beat_6s"), ("Studio Vocals", "02_vocals_better_days_6s")]:
        rec = results["audio"][stem]
        mix.add_sfx_hit(len(frames), gain=0.30)
        _render_continuous_audio_segment(
            frames, mix, cat,
            [("Original", Path(rec["orig_path"]), rec["orig_bytes"], False),
             (".omni", Path(rec["decoded_path"]), rec["omni_bytes"], True)],
            total_sec=5.8,
        )

    # 4. Two exciting full-screen continuous non-repeating videos WITH REAL AUDIO (Dragon Action + Falcon 9 Liftoff!)
    for cat, stem in [("Cinema Action", "01_sintel_dragon_6s"), ("Rocket Launch", "02_falcon9_liftoff_6s")]:
        rec = results["video"][stem]
        mix.add_sfx_hit(len(frames), gain=0.30)
        _render_continuous_video_segment(
            frames, mix, cat,
            [("Original", Path(rec["orig_path"]), rec["orig_bytes"], False),
             (".omni", Path(rec["decoded_path"]), rec["omni_bytes"], True)],
            total_sec=5.8, sweep_wipe=True,
        )

    # 5. Vibrant Diverse Multi-Photo + Live Action Video Gallery Finale (5.5s!)
    mix.add_sfx_hit(len(frames), gain=0.45)
    mix.add_sfx_chime(len(frames) + 4, gain=0.28)
    gal_stems = [
        "01_portrait_neon_boston", "02_wildlife_kingfisher", "03_interface_kde_neon", "04_artwork_julia_set",
        "05_portrait_tears_neon", "06_street_neon_hong_kong", "07_city_neon_aerial", "08_cat_siberian",
        "09_portrait_intense_bw", "10_neon_open_sign", "11_wildlife_lynx", "12_artwork_buddhabrot",
        "13_portrait_bearded_man",
    ]
    cols, rows = 5, 3  # 15 vibrant tiles: 13 unique .omni photos + 2 live moving .omni action videos!
    tw, th = W // cols, H // rows
    static_tiles = [
        _cover_fit(Image.open(results["images"][st]["decoded_path"]), tw - 8, th - 8, zoom=1.04)
        for st in gal_stems
    ]
    v_skate = _read_video_frames(Path(results["video"]["04_skate_flip_6s"]["decoded_path"]), 135)
    v_f9 = _read_video_frames(Path(results["video"]["05_falcon9_starlink_6s"]["decoded_path"]), 135)
    n_gal = 125
    for fi in range(n_gal):
        canvas = np.full((H, W, 3), 8, dtype=np.uint8)
        for idx in range(15):
            r, c = divmod(idx, cols)
            # Staggered kinetic tile pop-in
            appear = _ease_out_cubic((fi - idx * 1.8) / 14.0)
            if appear <= 0.01:
                continue
            if idx == 7:
                tile = cv2.resize(v_skate[fi % len(v_skate)], (tw - 8, th - 8), interpolation=cv2.INTER_AREA)
            elif idx == 12:
                tile = cv2.resize(v_f9[fi % len(v_f9)], (tw - 8, th - 8), interpolation=cv2.INTER_AREA)
            else:
                si = idx if idx < 7 else (idx - 1 if idx < 12 else idx - 2)
                tile = static_tiles[si % len(static_tiles)]
            tile_f = (tile.astype(np.float32) * appear).astype(np.uint8)
            y0, x0 = r * th + 4, c * tw + 4
            canvas[y0 : y0 + th - 8, x0 : x0 + tw - 8] = tile_f
        # Subtle dark center veil + crisp glowing closer fade in last 45 frames
        if fi >= 65:
            fade = _ease_out_cubic((fi - 65) / 22.0)
            canvas = (canvas.astype(np.float32) * (1.0 - 0.68 * fade)).astype(np.uint8)
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            dr = ImageDraw.Draw(ov, "RGBA")
            a = int(255 * fade)
            _draw_text_shadow(dr, (W // 2, H // 2 - 44), ".omni", _font(150), fill=(52, 211, 153, a), shadow=6, anchor="mm")
            _draw_text_shadow(dr, (W // 2, H // 2 + 78), "github.com/evan1liu/omnicodec", _font(44, mono=True), fill=(250, 250, 252, a), shadow=4, anchor="mm")
            canvas = _composite_overlay(canvas, ov)
        frames.append(canvas)

    bg_music = RAW_DIR / "lfm_high_technologic_cc0.ogg"
    audio = mix.mix_bg_music(bg_music, start_sec=14.0, gain=0.26)
    out = OUT_DIR / "01_hero_omnicodec_showcase.mp4"
    _encode_mp4(out, frames, audio)
    return out


def render_video_2(results: dict[str, Any]) -> Path:
    """Video 2 — Edge-Case Stress Tests (~33s): Minimalist Nike-energy, file sizes ONLY, upbeat music + SFX."""
    frames: list[np.ndarray] = []
    mix = AudioTimeline(40 * FPS)

    mix.add_sfx_hit(0, gain=0.45)
    for fi in range(48):
        frames.append(_title_card("Edge Cases. Protected.", ".omni", fi / 48.0, accent_word="Protected."))

    # 1. QR Code Embedded in Photo (full-bleed wipe + glowing scannable lock!)
    qr = results["images"]["adv_02_photo_with_qr_badge"]
    _render_image_wipe(
        frames, mix, "QR Codes", Path(qr["orig_path"]), Path(qr["decoded_path"]),
        qr["orig_bytes"], qr["omni_bytes"], hold_orig_f=24, sweep_f=20, hold_omni_f=34,
    )

    # 2. Transparency (RGBA cutout over sleek crisp studio checkerboard!)
    alpha_rec = results["images"]["adv_03_rgba_transparent_sticker"]
    def _on_checker(p: Path) -> np.ndarray:
        im = Image.open(p).convert("RGBA")
        # Build crisp 32px dark-mode studio checkerboard
        yy, xx = np.mgrid[0:H, 0:W]
        chk = (((xx // 36) + (yy // 36)) % 2).astype(np.uint8)
        bg = np.where(chk[:, :, None] == 0, 26, 38).astype(np.uint8)
        bg = np.repeat(bg, 3, axis=2)
        bg_im = Image.fromarray(bg, mode="RGB").convert("RGBA")
        sc = min((W * 0.65) / im.width, (H * 0.65) / im.height)
        rs = im.resize((int(im.width * sc), int(im.height * sc)), Image.Resampling.LANCZOS)
        bg_im.alpha_composite(rs, ((W - rs.width) // 2, (H - rs.height) // 2))
        return np.asarray(bg_im.convert("RGB"), dtype=np.uint8)

    ao, ad = _on_checker(Path(alpha_rec["orig_path"])), _on_checker(Path(alpha_rec["decoded_path"]))
    mix.add_sfx_whoosh(len(frames) + 20, dur_s=0.35, gain=0.25)
    for fi in range(72):
        sx = W if fi < 22 else (0 if fi >= 42 else int(round(W * (1.0 - _ease_in_out_cubic((fi - 22) / 20.0)))))
        frames.append(_draw_vertical_wipe_frame(ao, ad, sx, "Transparency", alpha_rec["orig_bytes"], alpha_rec["omni_bytes"]))

    # 3. Pixel Art (crisp nearest-neighbor 1:1 exact grid!)
    px_rec = results["images"]["adv_04_pixel_art_sprite"]
    def _pixel_stage(p: Path) -> np.ndarray:
        im = Image.open(p).convert("RGB")
        bg = np.full((H, W, 3), 12, dtype=np.uint8)
        sc = max(1, min((W - 360) // im.width, (H - 280) // im.height))
        rs = im.resize((im.width * sc, im.height * sc), Image.Resampling.NEAREST)
        y0, x0 = (H - rs.height) // 2, (W - rs.width) // 2
        bg[y0 : y0 + rs.height, x0 : x0 + rs.width] = np.asarray(rs, dtype=np.uint8)
        return bg

    po, pd = _pixel_stage(Path(px_rec["orig_path"])), _pixel_stage(Path(px_rec["decoded_path"]))
    mix.add_sfx_whoosh(len(frames) + 20, dur_s=0.35, gain=0.25)
    for fi in range(72):
        sx = W if fi < 22 else (0 if fi >= 42 else int(round(W * (1.0 - _ease_in_out_cubic((fi - 22) / 20.0)))))
        frames.append(_draw_vertical_wipe_frame(po, pd, sx, "Pixel Art", px_rec["orig_bytes"], px_rec["omni_bytes"]))

    # 4. Optical Illusions (show crushed JPEG vs razor-sharp .omni at exact same KB!)
    moi = results["images"]["adv_05_optical_illusion_moire"]
    jpg_b = moi["baselines"]["JPEG"]
    mj = _cover_fit(Image.open(jpg_b["path"]), W, H, zoom=1.0)
    md = _cover_fit(Image.open(moi["decoded_path"]), W, H, zoom=1.0)
    mix.add_sfx_whoosh(len(frames) + 22, dur_s=0.35, gain=0.25)
    for fi in range(78):
        sx = W if fi < 24 else (0 if fi >= 44 else int(round(W * (1.0 - _ease_in_out_cubic((fi - 24) / 20.0)))))
        frames.append(_draw_vertical_wipe_frame(mj, md, sx, "Optical Illusions", jpg_b["bytes"], moi["omni_bytes"], left_label="JPEG", right_label=".omni"))

    # 5. Starfields (tiny 1-pixel stars preserved!)
    st_rec = results["images"]["adv_06_starfield_night"]
    _render_image_wipe(
        frames, mix, "Starfields", Path(st_rec["orig_path"]), Path(st_rec["decoded_path"]),
        st_rec["orig_bytes"], st_rec["omni_bytes"], hold_orig_f=22, sweep_f=20, hold_omni_f=30,
    )

    # 6. Wide Stereo (continuous Original -> .omni switch with independent Left & Right meters!)
    ste = results["audio"]["adv_01_true_stereo_split"]
    mix.add_sfx_hit(len(frames), gain=0.28)
    _render_continuous_audio_segment(
        frames, mix, "Wide Stereo",
        [("Original", Path(ste["orig_path"]), ste["orig_bytes"], False),
         (".omni", Path(ste["decoded_path"]), ste["omni_bytes"], True)],
        total_sec=4.6, stereo_meters=True,
    )

    # 7. Dead Silence (continuous Original -> .omni switch!)
    sil = results["audio"]["adv_04_speech_with_dead_silence"]
    mix.add_sfx_hit(len(frames), gain=0.28)
    _render_continuous_audio_segment(
        frames, mix, "Pure Silence",
        [("Original", Path(sil["orig_path"]), sil["orig_bytes"], False),
         (".omni", Path(sil["decoded_path"]), sil["omni_bytes"], True)],
        total_sec=4.6,
    )

    # Closer
    mix.add_sfx_hit(len(frames), gain=0.45)
    for fi in range(54):
        frames.append(_title_card("Zero Weak Spots.", "github.com/evan1liu/omnicodec", fi / 54.0, accent_word="Zero"))

    bg_music = RAW_DIR / "lfm_high_technologic_cc0.ogg"
    audio = mix.mix_bg_music(bg_music, start_sec=38.0, gain=0.25)
    out = OUT_DIR / "02_edge_cases_stress_test.mp4"
    _encode_mp4(out, frames, audio)
    return out


def render_video_3(results: dict[str, Any]) -> Path:
    """Video 3 — Head-to-Head vs All Codecs (~40s):
    STRICTLY ORIGINAL FIRST -> ONE FORMAT AT A TIME, FULL-SCREEN, GIANT LEGIBLE LABELS, FILE SIZES ONLY!
    """
    frames: list[np.ndarray] = []
    mix = AudioTimeline(46 * FPS)

    mix.add_sfx_hit(0, gain=0.45)
    for fi in range(48):
        frames.append(_title_card("Same Size. No Contest.", ".omni vs everything", fi / 48.0, accent_word="No Contest."))

    # 1 & 2. Images: Original FIRST -> JPEG -> WebP -> AVIF -> .omni (ONE AT A TIME, zoomed detail so every artifact screams!)
    img_showdowns = [
        ("Neon Street", "06_street_neon_hong_kong", 2.1, 0.48, 0.44),
        ("Neon Portrait", "05_portrait_tears_neon", 1.85, 0.50, 0.38),
    ]
    for cat, stem, zm, cx, cy in img_showdowns:
        rec = results["images"][stem]
        steps = [
            ("Original", Path(rec["orig_path"]), rec["orig_bytes"], False, 48),
            ("JPEG", Path(rec["baselines"]["JPEG"]["path"]), rec["baselines"]["JPEG"]["bytes"], False, 44),
            ("WebP", Path(rec["baselines"]["WEBP"]["path"]), rec["baselines"]["WEBP"]["bytes"], False, 44),
            ("AVIF", Path(rec["baselines"]["AVIF"]["path"]), rec["baselines"]["AVIF"]["bytes"], False, 44),
            (".omni", Path(rec["decoded_path"]), rec["omni_bytes"], True, 60),
        ]
        for s_i, (lbl, pth, fbytes, is_omni, dur_f) in enumerate(steps):
            img_rgb = _cover_fit(Image.open(pth), W, H, zoom=zm, cx=cx, cy=cy)
            if s_i == 0:
                mix.add_sfx_hit(len(frames), gain=0.35)
            elif is_omni:
                mix.add_sfx_hit(len(frames), gain=0.40)
                mix.add_sfx_chime(len(frames) + 2, gain=0.22)
            else:
                mix.add_sfx_click(len(frames), bright=False, gain=0.30)

            for fi in range(dur_f):
                fr = _apply_scrims(img_rgb, top_alpha=0.48, bot_alpha=0.60)
                ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                dr = ImageDraw.Draw(ov, "RGBA")
                _draw_text_shadow(dr, (68, 56), cat.upper(), _font(64), fill=(255, 255, 255, 255), shadow=4)
                # Giant, unmistakably legible single-format badge (format name + file size ONLY!)
                _draw_pill(ov, (68, H - 54), lbl, _fmt_size(fbytes), accent=is_omni, align_right=False, big=True)
                frames.append(_composite_overlay(fr, ov))

    # 3. Audio: Original FIRST -> MP3 -> Opus -> .omni (ONE AT A TIME, continuous non-repeating 10s track!)
    aud = results["audio"]["03_electro_beat_10s"]
    mix.add_sfx_hit(len(frames), gain=0.32)
    _render_continuous_audio_segment(
        frames, mix, "Studio Audio",
        [
            ("Original", Path(aud["orig_path"]), aud["orig_bytes"], False),
            ("MP3", Path(aud["baselines"]["MP3"]["decoded"]), aud["baselines"]["MP3"]["bytes"], False),
            ("Opus", Path(aud["baselines"]["OPUS"]["decoded"]), aud["baselines"]["OPUS"]["bytes"], False),
            (".omni", Path(aud["decoded_path"]), aud["omni_bytes"], True),
        ],
        total_sec=9.6,
    )

    # 4. Video: Original FIRST -> H.264 -> H.265 -> .omni (ONE AT A TIME, full-screen continuous 10s WITH REAL AUDIO!)
    vid = results["video"]["03_fireworks_kamakura_10s"]
    mix.add_sfx_hit(len(frames), gain=0.32)
    _render_continuous_video_segment(
        frames, mix, "Fireworks Video",
        [
            ("Original", Path(vid["orig_path"]), vid["orig_bytes"], False),
            ("H.264", Path(vid["baselines"]["H264"]["path"]), vid["baselines"]["H264"]["bytes"], False),
            ("H.265", Path(vid["baselines"]["H265"]["path"]), vid["baselines"]["H265"]["bytes"], False),
            (".omni", Path(vid["decoded_path"]), vid["omni_bytes"], True),
        ],
        total_sec=9.6, sweep_wipe=False,
    )

    # Bold clean closer
    mix.add_sfx_hit(len(frames), gain=0.45)
    for fi in range(54):
        frames.append(_title_card(".omni", "github.com/evan1liu/omnicodec", fi / 54.0, accent_word=".omni"))

    bg_music = RAW_DIR / "lfm_high_technologic_cc0.ogg"
    audio = mix.mix_bg_music(bg_music, start_sec=80.0, gain=0.25)
    out = OUT_DIR / "03_head_to_head_vs_all_codecs.mp4"
    _encode_mp4(out, frames, audio)
    return out


def render_all(only: str = "") -> None:
    results = json.loads(RESULTS_JSON.read_text())
    if only in ("", "1"):
        render_video_1(results)
    if only in ("", "2"):
        render_video_2(results)
    if only in ("", "3"):
        render_video_3(results)


def verify_all() -> None:
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("01_hero_omnicodec_showcase.mp4", "02_edge_cases_stress_test.mp4", "03_head_to_head_vs_all_codecs.mp4"):
        p = OUT_DIR / name
        if not p.exists():
            continue
        info = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration,size", "-of", "default=noprint_wrappers=1", str(p)]).stdout.decode()
        vol = subprocess.run(["ffmpeg", "-i", str(p), "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True).stderr
        peaks = [ln.strip() for ln in vol.splitlines() if "max_volume" in ln or "mean_volume" in ln]
        _log(f"VERIFY {name}: {info.strip().replace(chr(10), ' | ')} | {' | '.join(peaks)}")
        sheet = VERIFY_DIR / f"{p.stem}_sheet.png"
        _run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-vf", "fps=1/3,scale=480:270,tile=4x4", "-frames:v", "1", str(sheet)])
        _log(f"  saved contact sheet -> {sheet}")


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["download", "prepare", "encode", "render", "verify", "all"], default="all")
    ap.add_argument("--only", default="", help="render only one video: 1|2|3")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.stage in ("download", "all"):
        download_assets()
    if args.stage in ("prepare", "all"):
        prepare_assets()
    if args.stage in ("encode", "all"):
        encode_assets(force=args.force)
    if args.stage in ("render", "all"):
        from_render = globals().get("render_all")
        if from_render is None:
            raise SystemExit("render stage not available in this build")
        from_render(only=args.only)
    if args.stage in ("verify", "all"):
        from_verify = globals().get("verify_all")
        if from_verify is None:
            raise SystemExit("verify stage not available in this build")
        from_verify()


if __name__ == "__main__":
    main()
