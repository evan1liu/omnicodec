"""Audio & Image builders for expanded unseen HD blind eval suites (:8080/eval)."""

from __future__ import annotations

import io
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf
import torch
from PIL import Image
from scipy.signal import resample_poly


def resolve_models_dir() -> Path:
    env_p = os.environ.get("OMNI_MODELS_DIR")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    for cand in (Path("/content/omnicodec/models"), Path(__file__).resolve().parents[1] / "models"):
        if cand.exists():
            return cand
    return Path("models")


def resample_stereo_48k(wav_tc: np.ndarray, sr: int) -> np.ndarray:
    w = wav_tc[:, None] if wav_tc.ndim == 1 else wav_tc
    w = np.repeat(w, 2, axis=1) if w.shape[1] == 1 else w[:, :2]
    if sr == 48000:
        return np.ascontiguousarray(w.T, dtype=np.float32)
    g = math.gcd(int(sr), 48000)
    return np.ascontiguousarray(resample_poly(w.astype(np.float32), 48000 // g, int(sr) // g, axis=0).T, dtype=np.float32)


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-9 else float(10.0 * np.log10((255.0 * 255.0) / mse))


def _encode_opus_wav(orig_wav: Path, out_wav: Path, n_samples: int, kbps: int = 96) -> None:
    tmp = out_wav.with_suffix(".opus")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(orig_wav), "-c:a", "libopus", "-b:a", f"{kbps}k", str(tmp)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(out_wav)], check=True)
    tmp.unlink(missing_ok=True)
    w, _ = sf.read(out_wav, always_2d=True, dtype="float32")
    w = w[:n_samples] if len(w) >= n_samples else np.pad(w, ((0, n_samples - len(w)), (0, 0)))
    sf.write(out_wav, np.clip(w, -1.0, 1.0), 48000, subtype="PCM_16")


def build_audio_suites(dev: torch.device, out_dir: Path) -> list[dict[str, Any]]:
    from datasets import Audio, load_dataset
    from omnicodec.neural.audio_v7_codec import OmniAudioV7Codec

    models_dir = resolve_models_dir()
    adir = out_dir / "audio"
    adir.mkdir(parents=True, exist_ok=True)
    codec = OmniAudioV7Codec(
        device=dev,
        prior_ckpt=models_dir / "omni_audio_v7_prior.pt",
        flow_ckpt=models_dir / "omni_audio_v7_flow.pt",
    )
    want_voice = int(os.environ.get("OMNI_EVAL_AUDIO_VOICE", "60"))
    want_music = int(os.environ.get("OMNI_EVAL_AUDIO_MUSIC", "120"))
    clips: list[tuple[str, str, np.ndarray]] = []
    seen_spk: set[str] = set()
    for split_name in ("test", "validation"):
        if len(clips) >= want_voice:
            break
        ds_sp = load_dataset("openslr/librispeech_asr", "clean", split=split_name, streaming=True).cast_column("audio", Audio(decode=False))
        for row in ds_sp:
            if len(clips) >= want_voice:
                break
            spk = str(row.get("speaker_id", ""))
            if spk and spk in seen_spk:
                continue
            w, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), always_2d=True, dtype="float32")
            if w.shape[0] / sr < 6.0:
                continue
            if spk:
                seen_spk.add(spk)
            w48 = resample_stereo_48k(w, sr)[:, : 48000 * 8]
            clips.append((f"voice_{len(clips)+1:03d}", f"Clean Voice · #{len(clips)+1:02d}", w48))

    ds_mu = load_dataset(
        "amaai-lab/JamendoMaxCaps",
        data_files=[f"data/train-{s:05d}-of-02272.parquet" for s in range(2254, 2272)],
        split="train",
        streaming=True,
    ).cast_column("audio", Audio(decode=False))
    m_idx = 0
    seen_tracks: set[str] = set()
    for row in ds_mu:
        if m_idx >= want_music:
            break
        raw_b = row["audio"].get("bytes")
        if not raw_b:
            continue
        tkey = str(row["audio"].get("path") or row.get("id") or row.get("track_id") or "").split("_")[0].split("-")[0]
        if tkey and tkey in seen_tracks:
            continue
        try:
            w, sr = sf.read(io.BytesIO(raw_b), always_2d=True, dtype="float32")
        except Exception:
            continue
        if w.shape[1] < 2 or w.shape[0] / sr < 12.0:
            continue
        w48 = resample_stereo_48k(w, sr)
        mid = max(0, w48.shape[1] // 3)
        seg = w48[:, mid : mid + 48000 * 8]
        if seg.shape[1] < 48000 * 8 or float(np.sqrt(np.mean(seg**2))) < 0.03:
            continue
        if tkey:
            seen_tracks.add(tkey)
        m_idx += 1
        clips.append((f"music_{m_idx:03d}", f"Stereo Music · #{m_idx:02d}", seg))

    abx_items, pref_items = [], []
    for cid, label, ref in clips:
        pk = float(np.max(np.abs(ref)))
        if pk > 0.95:
            ref = ref * (0.95 / pk)
        blob, meta = codec.encode(ref, sr=48000, quality=16, use_adaptive_ms=True, psycho_jnd=True, use_prior=True, use_flow=True)
        rec, _ = codec.decode(blob, flow_steps=2, force_no_flow=False)
        n = min(ref.shape[1], rec.shape[1])
        ref, rec = ref[:, :n], rec[:, :n]
        p_o, p_m, p_op = adir / f"{cid}_orig.wav", adir / f"{cid}_omni.wav", adir / f"{cid}_opus.wav"
        sf.write(p_o, np.clip(ref.T, -1.0, 1.0), 48000, subtype="PCM_16")
        sf.write(p_m, np.clip(rec.T, -1.0, 1.0), 48000, subtype="PCM_16")
        _encode_opus_wav(p_o, p_op, n, kbps=96)
        olbl = f"OmniAudio-V7 ({meta['kbps']:.1f} kbps)"
        abx_items.append({"label": label, "orig": f"/api/eval/media/audio/{p_o.name}", "omni": f"/api/eval/media/audio/{p_m.name}", "omni_label": olbl})
        pref_items.append({"label": label, "orig": f"/api/eval/media/audio/{p_o.name}", "treatment": f"/api/eval/media/audio/{p_m.name}", "control": f"/api/eval/media/audio/{p_op.name}", "treatment_label": olbl, "control_label": "Opus 96 kbps"})
        print(f"  [audio] {label:22s} | {meta['kbps']:5.2f} kbps", flush=True)
    return [
        {"id": "audio_abx", "title": "Audio · Spot", "modality": "audio", "mode": "abx", "batch_size": 10, "items": abx_items},
        {"id": "audio_pref", "title": "Audio · Better", "modality": "audio", "mode": "pref", "batch_size": 10, "items": pref_items},
    ]


def build_image_suites(dev: torch.device, out_dir: Path) -> list[dict[str, Any]]:
    from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
    from omnicodec.neural.image_v5_refiner import OmniImageRefinerV5

    ensure_pulse_importable()
    from codec.checkpoint import load_model

    models_dir = resolve_models_dir()
    cache_dir = Path(os.environ.get("OMNI_PHOTO_CACHE_DIR", "/content/omnicodec/train_cache_photo"))
    idir = out_dir / "images"
    idir.mkdir(parents=True, exist_ok=True)
    e2e_bundle = models_dir / "omni_image_v5_pulse"
    if (e2e_bundle / "model.pt").exists() and (e2e_bundle / "entropy_control_int.pt").exists():
        v5 = OmniImageV5PulseROI(load_model(e2e_bundle, device=dev, entropy=True), refiner=None).to(dev).eval()
        flag_txt = (e2e_bundle / "e2e_human.flag").read_text() if (e2e_bundle / "e2e_human.flag").exists() else ""
        v5_name = "OmniImage-V5.4 E2E" if "v54" in flag_txt.lower() else "OmniImage-V5.3 E2E"
    else:
        ck = torch.load(models_dir / "omni_image_v5_refiner.pt", map_location="cpu", weights_only=False)
        refiner = OmniImageRefinerV5(**ck.get("cfg", {"base_ch": 64})).to(dev).eval()
        refiner.load_state_dict(ck["state_dict"])
        v5 = OmniImageV5PulseROI(load_model(Path("/workspace/hf_models/pulse_repo/pulse-l-perceptual"), device=dev, entropy=True), refiner=refiner).to(dev).eval()
        v5_name = "OmniImage-V5"

    want_div2k = int(os.environ.get("OMNI_EVAL_IMG_DIV2K", "100"))
    want_kodak = int(os.environ.get("OMNI_EVAL_IMG_KODAK", "24"))
    want_coco = int(os.environ.get("OMNI_EVAL_IMG_COCO", "126"))
    src_list: list[tuple[str, str, Path]] = []
    for i, p in enumerate(sorted((cache_dir / "DIV2K_valid_HR").glob("*.png"))[:want_div2k], 1):
        src_list.append((f"div2k_{i:03d}", f"2K Photo · #{i:03d}", p))
    for i, p in enumerate(sorted((cache_dir / "kodak24").glob("kodim*.png"))[:want_kodak], 1):
        src_list.append((f"kodak_{i:02d}", f"Film Photo · #{i:02d}", p))
    coco_added = 0
    for p in sorted((cache_dir / "val2017").glob("*.jpg"))[50:]:
        if coco_added >= want_coco:
            break
        try:
            with Image.open(p) as probe_im:
                if min(probe_im.size) < 420:
                    continue
                if float(cv2.Laplacian(cv2.cvtColor(np.asarray(probe_im.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()) < 150.0:
                    continue
        except Exception:
            continue
        coco_added += 1
        src_list.append((f"scene_{coco_added:03d}", f"Real Scene · #{coco_added:03d}", p))

    v5_abx, pref_items = [], []
    from omnicodec.codecs.image_photo import _quality_to_pulse_qp
    for cid, label, path in src_list:
        im = Image.open(path).convert("RGB")
        if max(im.size) > 1280:
            im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        w2, h2 = max(64, (im.width // 16) * 16), max(64, (im.height // 16) * 16)
        im = im.crop((0, 0, w2, h2))
        orig_u8 = np.asarray(im, dtype=np.uint8)
        qp_use = _quality_to_pulse_qp(16, im.width, im.height) if v5.refiner is None else 0
        b5, m5 = v5.compress_rgb_u8(orig_u8, qp=qp_use, use_roi=False)
        r5 = v5.decompress_rgb_u8(b5, use_refiner=(v5.refiner is not None), y_scale=0.15)
        p_o, p_5 = idir / f"{cid}_orig.png", idir / f"{cid}_v5.png"
        im.save(p_o)
        Image.fromarray(r5).save(p_5)
        ps5 = psnr_u8(orig_u8, r5)
        lbl5 = f"{v5_name} ({len(b5)/1024:.1f} KB · {m5['bpp']:.2f} bpp · {ps5:.1f} dB)"
        v5_abx.append({"label": label, "orig": f"/api/eval/media/images/{p_o.name}", "omni": f"/api/eval/media/images/{p_5.name}", "omni_label": lbl5})
        if len(v5_abx) % 25 == 0 or len(v5_abx) == len(src_list):
            print(f"  [image] {len(v5_abx):3d}/{len(src_list)} | {label:18s} {im.width}x{im.height} | V5={len(b5)/1024:5.1f}KB {ps5:4.1f}dB", flush=True)
    return [
        {"id": "image_v5_abx", "title": "Images", "modality": "image", "mode": "abx", "batch_size": 10, "items": v5_abx},
    ]
