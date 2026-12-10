"""Automated X/Twitter Showcase Demo Video Renderer (1080p60).

Takes a directory of diverse samples (photos, logos, screenshots, audio, video),
compresses each through OmniCodec, and renders a crisp, animated side-by-side
wipe-curtain + X-Ray ROI showcase video ready to post directly to X!

Usage:
  uv run python benchmarks/render_demo_video.py --samples-dir ./demo_samples --out demo_showcase.mp4
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from omnicodec.codecs.audio import load_audio_file, save_audio_file
from omnicodec.engine import compress_file, decompress_file, make_matched_size_baseline
from omnicodec.router import AUDIO_EXTS, IMAGE_EXTS, VIDEO_EXTS

W, H = 1920, 1080
FPS = 30


def _fmt_size(b: int) -> str:
    if b < 1024:
        return f"{b} B"
    if b < 1024 * 1024:
        return f"{b / 1024:.1f} KB"
    return f"{b / (1024 * 1024):.2f} MB"


def _fit_letterbox(img: Image.Image, box_w: int, box_h: int) -> tuple[np.ndarray, int, int, float]:
    rgb = img.convert("RGB")
    scale = min(box_w / rgb.width, box_h / rgb.height)
    nw = max(2, int(round(rgb.width * scale)))
    nh = max(2, int(round(rgb.height * scale)))
    resized = np.asarray(rgb.resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.uint8)
    canvas = np.full((box_h, box_w, 3), (9, 12, 20), dtype=np.uint8)
    ox = (box_w - nw) // 2
    oy = (box_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas, ox, oy, scale


def _draw_banner(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    left_label: str,
    right_label: str,
    ratio_badge: str,
    split_x: int,
) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")

    # Top header bar
    draw.rectangle([(0, 0), (W, 92)], fill=(7, 10, 18, 235))
    try:
        font_lg = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
        font_md = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 19)
    except Exception:
        font_lg = ImageFont.load_default()
        font_md = font_lg
        font_sm = font_lg

    draw.text((34, 14), title, fill=(240, 245, 255, 255), font=font_lg)
    draw.text((34, 56), subtitle, fill=(148, 163, 194, 255), font=font_sm)

    # Big green size-reduction pill on top right
    badge_w = 340
    draw.rounded_rectangle([(W - badge_w - 30, 18), (W - 30, 74)], radius=14, fill=(16, 185, 129, 235))
    draw.text((W - badge_w - 10, 31), ratio_badge, fill=(4, 12, 10, 255), font=font_md)

    # Corner tags inside viewport
    draw.rounded_rectangle([(28, 114), (420, 156)], radius=10, fill=(10, 14, 24, 215), outline=(255, 255, 255, 70))
    draw.text((42, 124), left_label, fill=(235, 240, 250, 255), font=font_sm)

    draw.rounded_rectangle([(W - 430, 114), (W - 28, 156)], radius=10, fill=(10, 24, 20, 220), outline=(52, 211, 153, 180))
    draw.text((W - 414, 124), right_label, fill=(52, 211, 153, 255), font=font_sm)

    # White wipe divider line
    draw.line([(split_x, 92), (split_x, H)], fill=(255, 255, 255, 240), width=4)
    return np.asarray(img.convert("RGB"))


def _draw_xray_boxes(frame: np.ndarray, rois: list[dict], ox: int, oy: int, scale: float, alpha: float) -> np.ndarray:
    if alpha <= 0.01 or not rois:
        return frame
    overlay = frame.copy()
    for b in rois:
        x1 = ox + int(b["x1"] * scale)
        y1 = oy + int(b["y1"] * scale) + 92
        x2 = ox + int(b["x2"] * scale)
        y2 = oy + int(b["y2"] * scale) + 92
        kind = b.get("kind", "roi")
        color = (245, 158, 11) if kind == "face" else ((34, 211, 238) if kind == "text" else (236, 72, 153))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 3)
        label = f"{kind.upper()} ({_fmt_size(b.get('bytes', 0))})"
        cv2.putText(overlay, label, (x1, max(110, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)


def _render_audio_segment(audio_path: Path, tmp: Path, seg_mp4: Path, quality: int) -> None:
    """Render an animated A/B waveform clip playing Original (first half) -> .omni Decoded (second half)."""
    omni_path = tmp / f"{audio_path.stem}.omni"
    dec_wav = tmp / f"{audio_path.stem}_dec.wav"
    comp = compress_file(audio_path, omni_path, quality=quality)
    dec = decompress_file(omni_path, dec_wav)
    sr = int(dec.extra.get("sample_rate", 24000))
    orig_w, _ = load_audio_file(audio_path, target_sr=sr)
    dec_w, _ = load_audio_file(dec_wav, target_sr=sr)

    dur = min(6.0, len(orig_w) / float(sr), len(dec_w) / float(sr))
    n_samples = int(dur * sr)
    half = n_samples // 2
    # Seamlessly switch mid-clip from Original -> .omni so viewers hear indistinguishability!
    ab_wav = np.concatenate([orig_w[:half], dec_w[half:n_samples]])
    ab_wav_path = tmp / f"{audio_path.stem}_ab.wav"
    save_audio_file(ab_wav_path, ab_wav, sr)

    n_frames = max(1, int(dur * FPS))
    raw_vid = tmp / f"{audio_path.stem}_raw.mp4"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    # Downsample waveform to 180 bars for crisp visualizer
    bars = 160
    chunk = max(1, n_samples // bars)
    amps = [float(np.sqrt(np.mean(ab_wav[k * chunk : (k + 1) * chunk] ** 2))) for k in range(bars)]
    peak = max(amps) + 1e-6
    amps = [a / peak for a in amps]

    for i in range(n_frames):
        progress = i / float(max(1, n_frames - 1))
        is_omni = progress >= 0.5
        canvas = np.full((H, W, 3), (9, 9, 11), dtype=np.uint8)
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img, "RGBA")
        try:
            f_lg = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 42)
            f_md = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
        except Exception:
            f_lg = ImageFont.load_default()
            f_md = f_lg

        draw.text((80, 90), f"OmniCodec Audio — Auto-Routed: {comp.route.name}", fill=(244, 244, 245, 255), font=f_lg)
        draw.text((80, 152), f"{audio_path.name}  |  {_fmt_size(comp.original_bytes)} -> {_fmt_size(comp.omni_bytes)} ({comp.compression_ratio:.1f}x smaller)", fill=(161, 161, 170, 255), font=f_md)

        state_txt = f"NOW PLAYING: .OMNI DECODED ({_fmt_size(comp.omni_bytes)})" if is_omni else f"NOW PLAYING: ORIGINAL ({_fmt_size(comp.original_bytes)})"
        state_col = (16, 185, 129, 255) if is_omni else (228, 228, 231, 255)
        draw.rounded_rectangle([(80, 230), (880, 292)], radius=12, fill=(24, 24, 27, 255), outline=state_col, width=2)
        draw.text((104, 246), state_txt, fill=state_col, font=f_md)

        # Draw centered animated waveform bars
        bx0, bw_tot, mid_y = 80, W - 160, 620
        bar_w = max(4, bw_tot // bars - 3)
        cur_bar = int(progress * bars)
        for b_idx, amp in enumerate(amps):
            bh = max(8, int(amp * 240))
            x = bx0 + int(b_idx * (bw_tot / bars))
            col = (16, 185, 129, 255) if (b_idx >= bars // 2 and b_idx <= cur_bar) else ((244, 244, 245, 255) if b_idx <= cur_bar else (63, 63, 70, 255))
            draw.rounded_rectangle([(x, mid_y - bh), (x + bar_w, mid_y + bh)], radius=3, fill=col)

        writer.write(cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR))
    writer.release()

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(raw_vid), "-i", str(ab_wav_path),
            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(seg_mp4),
        ],
        check=True,
    )


def _render_video_segment(video_path: Path, tmp: Path, seg_mp4: Path, quality: int, engine: str) -> None:
    """Render side-by-side Original vs .omni Decoded video showcase clip."""
    omni_path = tmp / f"{video_path.stem}.omni"
    dec_mp4 = tmp / f"{video_path.stem}_dec.mp4"
    comp = compress_file(video_path, omni_path, quality=quality, photo_engine=engine)
    decompress_file(omni_path, dec_mp4)

    cap_o = cv2.VideoCapture(str(video_path))
    cap_d = cv2.VideoCapture(str(dec_mp4))
    raw_vid = tmp / f"{video_path.stem}_sbs.mp4"
    writer = cv2.VideoWriter(str(raw_vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    max_frames = int(FPS * 6.0)
    for _ in range(max_frames):
        ok1, bgr1 = cap_o.read()
        ok2, bgr2 = cap_d.read()
        if not ok1 or not ok2:
            break
        left_fit, _, _, _ = _fit_letterbox(Image.fromarray(cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB)), W // 2, H - 92)
        right_fit, _, _, _ = _fit_letterbox(Image.fromarray(cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB)), W // 2, H - 92)
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        canvas[92:, : W // 2] = left_fit
        canvas[92:, W // 2 :] = right_fit
        frame = _draw_banner(
            canvas,
            f"OmniCodec Video — Auto-Routed: {comp.route.name}",
            f"{video_path.name}  |  {_fmt_size(comp.original_bytes)} -> {_fmt_size(comp.omni_bytes)}",
            f"ORIGINAL MP4 ({_fmt_size(comp.original_bytes)})",
            f".OMNI DECODED ({_fmt_size(comp.omni_bytes)})",
            f"  {comp.compression_ratio:.1f}x SMALLER",
            W // 2,
        )
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    cap_o.release()
    cap_d.release()
    writer.release()

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(raw_vid),
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", str(seg_mp4),
        ],
        check=True,
    )


def render_demo_video(samples_dir: Path, out_mp4: Path, quality: int = 50, engine: str = "auto") -> None:
    images = [p for p in sorted(samples_dir.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
    audios = [p for p in sorted(samples_dir.iterdir()) if p.suffix.lower() in AUDIO_EXTS]
    videos = [p for p in sorted(samples_dir.iterdir()) if p.suffix.lower() in VIDEO_EXTS]
    if not (images or audios or videos):
        raise RuntimeError(f"Place sample images, audio, or videos in {samples_dir} to render a demo video.")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        segments: list[Path] = []

        if images:
            raw_mp4 = tmp / "images_raw.mp4"
            writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

            stage_h = H - 92
            for img_path in images:
                omni_path = tmp / f"{img_path.stem}.omni"
                dec_path = tmp / f"{img_path.stem}_dec.png"
                comp = compress_file(img_path, omni_path, quality=quality, photo_engine=engine)
                decompress_file(omni_path, dec_path)

                orig = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
                dec = Image.open(dec_path).convert("RGB")
                jpeg_matched, jpeg_bytes, _ = make_matched_size_baseline(orig, comp.omni_bytes, fmt="JPEG")

                orig_fit, ox, oy, sc = _fit_letterbox(orig, W, stage_h)
                dec_fit, _, _, _ = _fit_letterbox(dec, W, stage_h)
                jpeg_fit, _, _, _ = _fit_letterbox(jpeg_matched, W, stage_h)

                title = f"OmniCodec (.omni) — Auto-Routed: {comp.route.name}"
                subtitle = f"{img_path.name}  |  {_fmt_size(comp.original_bytes)} -> {_fmt_size(comp.omni_bytes)}"
                ratio_badge = f"  {comp.compression_ratio:.1f}x SMALLER"
                rois = comp.extra.get("roi_boxes", [])

                n1 = int(FPS * 2.8)
                for i in range(n1):
                    t = i / max(1, n1 - 1)
                    split_x = int(W * (0.12 + 0.76 * (0.5 - 0.5 * np.cos(np.pi * t))))
                    canvas = np.zeros((H, W, 3), dtype=np.uint8)
                    stage = dec_fit.copy()
                    stage[:, :split_x] = orig_fit[:, :split_x]
                    canvas[92:, :] = stage
                    frame = _draw_banner(
                        canvas,
                        title,
                        subtitle,
                        f"ORIGINAL ({_fmt_size(comp.original_bytes)})",
                        f".OMNI ({_fmt_size(comp.omni_bytes)})",
                        ratio_badge,
                        split_x,
                    )
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

                n2 = int(FPS * 2.8)
                for i in range(n2):
                    t = i / max(1, n2 - 1)
                    split_x = int(W * (0.88 - 0.76 * (0.5 - 0.5 * np.cos(np.pi * t))))
                    canvas = np.zeros((H, W, 3), dtype=np.uint8)
                    stage = dec_fit.copy()
                    stage[:, :split_x] = jpeg_fit[:, :split_x]
                    canvas[92:, :] = stage
                    frame = _draw_banner(
                        canvas,
                        title + "  [MATCHED FILE SIZE]",
                        subtitle,
                        f"JPEG AT SAME SIZE ({_fmt_size(len(jpeg_bytes))})",
                        f".OMNI ({_fmt_size(comp.omni_bytes)})",
                        ratio_badge,
                        split_x,
                    )
                    if rois and i > int(n2 * 0.65):
                        alpha = min(0.85, (i - n2 * 0.65) / (n2 * 0.2))
                        frame = _draw_xray_boxes(frame, rois, ox, oy, sc, alpha=alpha)
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

            writer.release()
            img_seg = tmp / "seg_images.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(raw_mp4),
                    "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                    "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", str(img_seg),
                ],
                check=True,
            )
            segments.append(img_seg)

        for idx, ap in enumerate(audios):
            seg = tmp / f"seg_audio_{idx}.mp4"
            _render_audio_segment(ap, tmp, seg, quality=quality)
            segments.append(seg)

        for idx, vp in enumerate(videos):
            seg = tmp / f"seg_video_{idx}.mp4"
            _render_video_segment(vp, tmp, seg, quality=quality, engine=engine)
            segments.append(seg)

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        if len(segments) == 1:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(segments[0]), "-c", "copy", "-movflags", "+faststart", str(out_mp4)],
                check=True,
            )
        else:
            concat_txt = tmp / "concat.txt"
            concat_txt.write_text("\n".join(f"file '{s}'" for s in segments), encoding="utf-8")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                    "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_mp4),
                ],
                check=True,
            )
    print(f"Rendered X/Twitter demo video -> {out_mp4}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("demo_showcase.mp4"))
    parser.add_argument("--quality", type=int, default=50)
    parser.add_argument("--engine", type=str, default="auto")
    args = parser.parse_args()
    render_demo_video(args.samples_dir, args.out, quality=args.quality, engine=args.engine)
