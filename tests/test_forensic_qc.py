"""Regression tests proving the 3-modality Forensic QC Gate catches every distortion class."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from benchmarks.forensic_qc_all_modalities import score_audio_forensic, score_image_forensic


def _clean_img() -> np.ndarray:
    y, x = np.linspace(0, 1, 256)[:, None], np.linspace(0, 1, 256)[None, :]
    arr = np.clip(np.stack([0.2 + 0.6 * y + 0.0 * x, 0.35 + 0.4 * x + 0.0 * y, 0.85 - 0.3 * y + 0.0 * x], -1) * 255, 0, 255).astype(np.uint8)
    arr[40:210, 60:62] = [20, 20, 20]
    arr[120:122, 30:220] = [245, 245, 245]
    return arr


def test_image_forensic_catches_color_brightness_and_blur() -> None:
    orig = _clean_img()
    assert score_image_forensic(orig, orig)["passed"]

    # 1. Subtle brightness shift (+4/255, like washed-out paper!) MUST fail
    bright = np.clip(orig.astype(np.int16) + 4, 0, 255).astype(np.uint8)
    r_b = score_image_forensic(orig, bright)
    assert not r_b["passed"] and any("luma" in f for f in r_b["fails"])

    # 2. Localized 64x64 sky color tint shift MUST fail even if global average is small!
    tinted = orig.copy()
    tinted[0:96, 0:96, 0] = np.clip(tinted[0:96, 0:96, 0].astype(np.int16) + 18, 0, 255).astype(np.uint8)
    r_c = score_image_forensic(orig, tinted)
    assert not r_c["passed"] and any("w64dE" in f for f in r_c["fails"])

    # 3. Soft/blurred sharp edges MUST fail
    blurred = np.array(Image.fromarray(orig).filter(ImageFilter.GaussianBlur(radius=1.8)))
    r_e = score_image_forensic(orig, blurred)
    assert not r_e["passed"] and any("edge" in f for f in r_e["fails"])


def test_audio_forensic_catches_short_glitch_missing_band_and_stereo_collapse() -> None:
    sr = 48000
    t = np.arange(sr * 3, dtype=np.float32) / sr
    # True stereo chord with bass (220 Hz), mid (880 Hz), presence (3500 Hz), and stereo Side (1320 Hz)!
    l = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.20 * np.sin(2 * np.pi * 880 * t) + 0.15 * np.sin(2 * np.pi * 3500 * t) + 0.12 * np.sin(2 * np.pi * 1320 * t)
    r = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.20 * np.sin(2 * np.pi * 880 * t) + 0.15 * np.sin(2 * np.pi * 3500 * t) - 0.12 * np.sin(2 * np.pi * 1320 * t)
    orig = np.stack([l, r], axis=0).astype(np.float32)
    assert score_audio_forensic(orig, orig, sr=sr)["passed"]

    # 1. Brief 250ms distortion burst at t=1.5s MUST fail w250 even when 92% of clip is identical!
    glitched = orig.copy()
    rng = np.random.default_rng(7)
    glitched[:, int(sr * 1.5) : int(sr * 1.75)] += 0.12 * rng.standard_normal((2, sr // 4)).astype(np.float32)
    r_g = score_audio_forensic(orig, glitched, sr=sr)
    assert not r_g["passed"] and any("w250" in f for f in r_g["fails"])

    # 2. Missing 3500 Hz chord harmonic MUST fail band check!
    no_chord = np.stack([l - 0.15 * np.sin(2 * np.pi * 3500 * t), r - 0.15 * np.sin(2 * np.pi * 3500 * t)], axis=0).astype(np.float32)
    r_b = score_audio_forensic(orig, no_chord, sr=sr)
    assert not r_b["passed"] and any("band" in f for f in r_b["fails"])

    # 3. Collapsed stereo to mono MUST fail side & width checks!
    mono = 0.5 * (orig[0] + orig[1])
    r_s = score_audio_forensic(orig, np.stack([mono, mono], axis=0), sr=sr)
    assert not r_s["passed"] and any("side" in f or "width" in f for f in r_s["fails"])

    # 4. High-frequency white-noise hiss injection (5.5-16 kHz) MUST fail hf_hiss_db check!
    hissy = orig.copy()
    hi_n = rng.standard_normal((2, len(t))).astype(np.float32)
    hi_n = hi_n - np.roll(hi_n, 1, axis=1)  # high-pass static hiss
    hissy += 0.03 * hi_n
    r_h = score_audio_forensic(orig, hissy, sr=sr)
    assert not r_h["passed"] and any("hiss" in f for f in r_h["fails"])


def test_video_decoder_ffmpeg_never_crushes_preview_bitrate() -> None:
    from omnicodec.codecs.video import _build_ffmpeg_video_out_args

    cm_sdr = {"is_hdr": False, "color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709", "color_range": "tv"}
    args_nv = _build_ffmpeg_video_out_args(cm_sdr, "h264_nvenc", direct_pix_fmt="nv12")
    assert int(args_nv[args_nv.index("-cq") + 1]) <= 20
    assert int(args_nv[args_nv.index("-maxrate") + 1].rstrip("M")) >= 10
    args_cpu = _build_ffmpeg_video_out_args(cm_sdr, "")
    assert int(args_cpu[args_cpu.index("-crf") + 1]) <= 18
    vf_cpu = args_cpu[args_cpu.index("-vf") + 1]
    assert ",format=" in vf_cpu and "accurate_rnd" in vf_cpu, f"Missing ,format= inside scale -vf (causes -1.94/255 range shift!): {vf_cpu}"

    import inspect
    from pathlib import Path
    from omnicodec.codecs.video import encode_video_dcvc_uf
    assert inspect.signature(encode_video_dcvc_uf).parameters["max_dim"].default >= 3840
    vsrc = (Path(__file__).resolve().parents[1] / "omnicodec" / "codecs" / "video.py").read_text(encoding="utf-8")
    assert '"-b:a", "128k"' not in vsrc and '"-b:a", "320k"' in vsrc

    # Verify Forensic QC catches silent downscaling immediately!
    orig = _clean_img()
    down = np.array(Image.fromarray(orig).resize((128, 128), Image.BILINEAR))
    r_res = score_image_forensic(orig, down)
    assert not r_res["passed"] and any("resMismatch" in f for f in r_res["fails"])


def test_video_gop_splitter_catches_fade_through_black_dissolves() -> None:
    from pathlib import Path
    from omnicodec.codecs.video import _iter_video_gops_stream, _probe_video_encode_dims
    vp = Path("demo_stocks/video/01_talking_head.mp4")
    if not vp.exists():
        return
    _, _, ew, eh, _, _ = _probe_video_encode_dims(vp, max_dim=4096)
    gops = list(_iter_video_gops_stream(vp, ew, eh, gop_frames=97, color_meta={}))
    assert len(gops) >= 2, f"Fade-through-black dissolve in 01_talking_head.mp4 must split into >=2 GOPs, got {len(gops)}"
    assert sum(len(g) for g in gops) == 90


def test_forensic_100plus_suite_336_criteria_and_defect_detection() -> None:
    """Verify >=100 real finite orthogonal measurements per modality (336 total) and real defect detection."""
    import math
    from benchmarks.forensic100 import score_audio_100plus, score_image_100plus, score_video_100plus

    # 1. Image (110 measurements): clean passes; sky shift + text blur fail
    img = _clean_img()
    ri_clean = score_image_100plus(img, img, compressed_bytes=2000, orig_bytes=10000, enc_ms=10, dec_ms=8, use_lpips=False)
    assert ri_clean["n_metrics"] >= 110 and ri_clean["passed"]
    assert all(math.isfinite(v) for v in ri_clean["metrics"].values())

    sky_bad = img.copy()
    sky_bad[:, :, 2] = np.clip(sky_bad[:, :, 2].astype(np.int32) - 25, 0, 255).astype(np.uint8)
    ri_sky = score_image_100plus(img, sky_bad, use_lpips=False)
    assert not ri_sky["passed"] and ri_sky["metrics"]["de2000_mean"] > 2.0

    # 2. Audio (116 measurements): clean passes; HF hiss + dropped chord/pan fail
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    ch_l = 0.25 * np.sin(2 * np.pi * 440 * t) + 0.18 * np.sin(2 * np.pi * 554.37 * t) + 0.12 * np.sin(2 * np.pi * 659.25 * t)
    ch_r = 0.22 * np.sin(2 * np.pi * 440 * t) + 0.15 * np.sin(2 * np.pi * 880 * t)
    aud = np.stack([ch_l, ch_r], axis=0)
    ra_clean = score_audio_100plus(aud, aud, sr=sr, compressed_bytes=4000, orig_bytes=32000, enc_ms=20, dec_ms=15)
    assert ra_clean["n_metrics"] >= 116 and ra_clean["passed"]
    assert all(math.isfinite(v) for v in ra_clean["metrics"].values())

    rng = np.random.default_rng(42)
    hiss = aud + rng.normal(0, 0.04, aud.shape).astype(np.float32)
    ra_hiss = score_audio_100plus(aud, hiss, sr=sr)
    assert not ra_hiss["passed"] and ra_hiss["metrics"]["hf_hiss_5p5k_max_db"] > 2.5

    # 3. Video (110 measurements): clean passes; static background boil fails
    frames = [img.copy() for _ in range(10)]
    rv_clean = score_video_100plus(frames, frames, fps=30.0, compressed_bytes=12000, orig_bytes=80000, enc_ms=50, dec_ms=40, use_lpips=False)
    assert rv_clean["n_metrics"] >= 110 and rv_clean["passed"]
    assert all(math.isfinite(v) for v in rv_clean["metrics"].values())

    boil_frames = [np.clip(img.astype(np.int32) + rng.integers(-12, 13, img.shape), 0, 255).astype(np.uint8) for _ in range(10)]
    rv_boil = score_video_100plus(frames, boil_frames, fps=30.0, use_lpips=False)
    assert not rv_boil["passed"] and rv_boil["metrics"]["static_bg_boil_255"] > 2.5


def test_human_judges_audio_uses_genuine_objective_metrics_not_fake_mushra() -> None:
    """Verify benchmarks/human_judges_2026 emits honest SI-SDR / M-S corr / MR-STFT and zero synthetic MUSHRA."""
    import benchmarks.human_judges_2026 as hj

    assert not hasattr(hj, "ODAQMushraCalibrator") and not hasattr(hj, "ODAQ_MUSHRA_BANDS")
    judge = hj.ObjectiveAudioMetricsJudge()
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    ch_l = 0.25 * np.sin(2 * np.pi * 440 * t) + 0.15 * np.sin(2 * np.pi * 1320 * t)
    ch_r = 0.25 * np.sin(2 * np.pi * 440 * t) - 0.15 * np.sin(2 * np.pi * 1320 * t)
    stereo = np.stack([ch_l, ch_r], axis=0)

    clean = judge.score_pair(stereo, stereo, sr)
    assert clean["si_sdr_db"] > 60.0 and clean["mr_stft_log_mag_l1"] == 0.0 and clean["ms_stereo_corr"] == 1.0
    assert all("mushra" not in k and "odaq" not in k for k in clean)

    mono = np.stack([0.5 * (ch_l + ch_r)] * 2, axis=0)
    collapsed = judge.score_pair(stereo, mono, sr)
    assert collapsed["stereo_side_corr"] == 0.0 and collapsed["mr_stft_log_mag_l1"] > 0.01

    noisy = stereo + np.random.default_rng(0).normal(0, 0.05, stereo.shape).astype(np.float32)
    degraded = judge.score_pair(stereo, noisy, sr)
    assert degraded["si_sdr_db"] < 15.0 and degraded["mr_stft_log_mag_l1"] > 0.05


