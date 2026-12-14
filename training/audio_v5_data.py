"""Real Human-Rated + Open-World 48 kHz Stereo Audio Corpus Cache for OmniAudio-V5.

Combines:
  - Real human-rated music datasets: `ASLP-lab/SongEval` (16 pro musicians' Clarity + Musicality ratings)
    and `BAAI/MusicEval` (expert human overall quality ratings)
  - Broad open-world real 48 kHz stereo speech, music, and everyday sound (Rule R188)
Pre-caches `(wav_int16, moss_codes_u16, qwen3_omni_s2_f16, human_weight)` once so all 30 training
epochs run at 100% Blackwell GPU utilization with zero frozen-encoder overhead!
"""

from __future__ import annotations

import io
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from omnicodec.neural.audio_moss_v4 import AUDIO_V4_DOWNSAMPLE, AUDIO_V4_SAMPLE_RATE, MOSS_V2_REPO_ID
from omnicodec.neural.audio_qwen3_omni import MAX_ACTIVE_NQ, System2Qwen3OmniAudio
from training.train_audio_v4_moss import _to_stereo_48k, _unpack_hf_audio

CACHE_DIR = Path("train_cache_audio_v5_hyper")
T_FRAMES = 50  # 50 frames @ 12.5 Hz = 4.00s @ 48 kHz stereo
SEG_SAMPLES = T_FRAMES * AUDIO_V4_DOWNSAMPLE


def _decode_bytes_48k(raw_bytes: bytes) -> np.ndarray | None:
    if not raw_bytes:
        return None
    try:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        return _to_stereo_48k(np.asarray(arr, dtype=np.float32), int(sr))
    except Exception:
        try:
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(AUDIO_V4_SAMPLE_RATE), "pipe:1"],
                input=raw_bytes, capture_output=True, timeout=20,
            )
            if proc.returncode == 0 and len(proc.stdout) >= 16:
                raw = np.frombuffer(proc.stdout, dtype=np.float32)
                n_fr = len(raw) // 2
                return _to_stereo_48k(raw[: n_fr * 2].reshape(n_fr, 2).copy(), AUDIO_V4_SAMPLE_RATE)
        except Exception:
            return None
    return None


def _human_weight(tag: str, ex: dict[str, Any]) -> float:
    try:
        if tag == "songeval" and isinstance(ex.get("annotation"), list) and ex["annotation"]:
            vals = [float(a.get("Clarity", 3.5)) * 0.6 + float(a.get("Musicality", 3.5)) * 0.4 for a in ex["annotation"] if isinstance(a, dict)]
            if vals:
                return float(np.clip(0.85 + 0.12 * float(np.mean(vals)), 0.90, 1.45))
        if tag == "musiceval" and ex.get("overall quality") is not None:
            return float(np.clip(0.85 + 0.12 * float(ex["overall quality"]), 0.90, 1.45))
    except Exception:
        pass
    return 1.0


def build_or_load_v5_cache(device: torch.device, target_clips: int = 8000, batch_sz: int = 8, skip_moss: bool = False) -> tuple[Path, list[Path]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    val_paths = sorted(p for p in Path("demo_stocks/audio").glob("*") if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"})
    meta_p = CACHE_DIR / f"cache_n{target_clips}_meta.json"
    if meta_p.exists() and int(json.loads(meta_p.read_text()).get("count", 0)) >= min(target_clips, 2000):
        cnt = json.loads(meta_p.read_text())["count"]
        print(f">>> Loaded cached OmniAudio-V5 human-rated corpus: N={cnt} clips ({CACHE_DIR})", flush=True)
        return CACHE_DIR, val_paths

    from datasets import Audio as HFAudio, load_dataset
    from huggingface_hub import HfFileSystem
    from transformers import AutoModel

    tok = None if skip_moss else AutoModel.from_pretrained(MOSS_V2_REPO_ID, trust_remote_code=True, low_cpu_mem_usage=True).eval().to(device)
    s2 = System2Qwen3OmniAudio().to(device).eval()
    hfs = HfFileSystem()

    wav_mm = np.lib.format.open_memmap(CACHE_DIR / "wavs.npy", mode="w+", dtype=np.int16, shape=(target_clips, 2, SEG_SAMPLES))
    code_mm = None if skip_moss else np.lib.format.open_memmap(CACHE_DIR / "codes.npy", mode="w+", dtype=np.uint16, shape=(target_clips, MAX_ACTIVE_NQ, T_FRAMES))
    s2_mm = np.lib.format.open_memmap(CACHE_DIR / "s2_feats.npy", mode="w+", dtype=np.float16, shape=(target_clips, 2048, T_FRAMES))
    hw_arr = np.ones((target_clips,), dtype=np.float32)

    sources = [
        ("songeval", "ASLP-lab/SongEval", None, "train", "audio", 0.16),
        ("musiceval", "BAAI/MusicEval", None, "train", "audio", 0.10),
        ("musdb18", "danjacobellis/musdb18HQ", None, "train", "audio", 0.12),
        ("jamendo", "amaai-lab/JamendoMaxCaps", None, "train", "audio", 0.12),
        ("librispeech_c", "openslr/librispeech_asr", "clean", "train.100", "audio", 0.12),
        ("librispeech_o", "openslr/librispeech_asr", "other", "train.500", "audio", 0.10),
        ("peoples_sp", "MLCommons/peoples_speech", "microset", "train", "audio", 0.08),
        ("ami_meet", "edinburghcstr/ami", "sdm", "train", "audio", 0.08),
        ("audioset", "agkphysics/AudioSet", "balanced", "train", "audio", 0.07),
        ("esc50", "ashraq/esc50", None, "train", "audio", 0.05),
    ]
    n_done, pend_w, pend_hw = 0, [], []

    @torch.no_grad()
    def _flush() -> None:
        nonlocal n_done, pend_w, pend_hw
        if not pend_w:
            return
        b_cur = min(len(pend_w), target_clips - n_done)
        segs, hws = pend_w[:b_cur], pend_hw[:b_cur]
        pend_w, pend_hw = [], []
        tw = torch.from_numpy(np.stack(segs, axis=0)).to(device)
        c_bkt = None
        if tok is not None:
            ac = tok.encode(tw, num_quantizers=MAX_ACTIVE_NQ, return_dict=True).audio_codes
            c_bkt = ac[:MAX_ACTIVE_NQ].permute(1, 0, 2) if ac.ndim == 3 else ac[:MAX_ACTIVE_NQ].unsqueeze(0)
        s2_b = s2.extract_aligned(tw, t_moss=T_FRAMES)
        for i in range(b_cur):
            wav_mm[n_done + i] = np.clip(np.round(segs[i] * 32767.0), -32768, 32767).astype(np.int16)
            if code_mm is not None and c_bkt is not None:
                code_mm[n_done + i] = c_bkt[i, :, :T_FRAMES].cpu().numpy().astype(np.uint16)
            s2_mm[n_done + i] = s2_b[i, :, :T_FRAMES].half().cpu().numpy()
            hw_arr[n_done + i] = hws[i]
        n_done += b_cur

    t0 = time.perf_counter()
    for tag, repo, cfg, split, col, frac in sources:
        if n_done >= target_clips:
            break
        goal, start_n = max(32, int(round(target_clips * frac))), n_done
        print(f"  >>> Caching {tag:14s} ({repo}) target=+{goal} clips...", flush=True)
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True) if cfg else load_dataset(repo, split=split, streaming=True)
            try:
                ds = ds.cast_column(col, HFAudio(decode=False))
            except Exception:
                pass
            for ex in ds:
                if n_done + len(pend_w) >= min(target_clips, start_n + goal):
                    break
                au = ex.get(col) or ex.get("audio")
                stereo = None
                if isinstance(au, dict) and (not au.get("bytes")) and str(au.get("path", "")).startswith("hf://"):
                    try:
                        with hfs.open(au["path"], "rb") as fh:
                            stereo = _decode_bytes_48k(fh.read())
                    except Exception:
                        stereo = None
                else:
                    got = _unpack_hf_audio(au)
                    if got is not None:
                        stereo = _to_stereo_48k(got[0], got[1])
                if stereo is None or stereo.shape[1] < AUDIO_V4_SAMPLE_RATE * 2 or float(np.max(np.abs(stereo))) < 2e-3:
                    continue
                hw, n_s = _human_weight(tag, ex), stereo.shape[1]
                if n_s < SEG_SAMPLES:
                    starts = [0]
                else:
                    n_segs = min(10, max(1, n_s // SEG_SAMPLES))
                    starts = [int(round(k * (n_s - SEG_SAMPLES) / max(1, n_segs - 1))) for k in range(n_segs)] if n_segs > 1 else [0]
                for st_i in starts:
                    if n_done + len(pend_w) >= min(target_clips, start_n + goal):
                        break
                    seg = stereo[:, st_i : st_i + SEG_SAMPLES]
                    if seg.shape[1] < SEG_SAMPLES:
                        seg = np.pad(seg, ((0, 0), (0, SEG_SAMPLES - seg.shape[1])), mode="constant")
                    pend_w.append(seg.astype(np.float32))
                    pend_hw.append(hw)
                    if len(pend_w) >= batch_sz:
                        _flush()
                        if n_done % 400 < batch_sz:
                            print(f"    [{tag}] cached {n_done}/{target_clips} ({time.perf_counter()-t0:.0f}s)", flush=True)
            _flush()
            print(f"  >>> {tag}: +{n_done - start_n} clips (total={n_done}/{target_clips})", flush=True)
        except Exception as exc:
            print(f"  [warn] {tag} skipped: {exc}", flush=True)
            _flush()

    wav_mm.flush()
    if code_mm is not None:
        code_mm.flush()
    s2_mm.flush()
    np.save(CACHE_DIR / "human_w.npy", hw_arr[:n_done])
    meta_p.write_text(json.dumps({"count": n_done, "t_frames": T_FRAMES, "seg_samples": SEG_SAMPLES}, indent=2))
    del tok, s2
    torch.cuda.empty_cache()
    return CACHE_DIR, val_paths


class AudioV5CachedDataset(Dataset):
    def __init__(self, cache_dir: Path, count: int) -> None:
        self.count = int(count)
        self.wavs = np.load(cache_dir / "wavs.npy", mmap_mode="r")
        self.codes = np.load(cache_dir / "codes.npy", mmap_mode="r")
        self.s2 = np.load(cache_dir / "s2_feats.npy", mmap_mode="r")
        self.hw = np.load(cache_dir / "human_w.npy")

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.wavs[idx].astype(np.float32) * (1.0 / 32767.0)),
            torch.from_numpy(self.codes[idx].astype(np.int64)),
            torch.from_numpy(self.s2[idx].astype(np.float32)),
            torch.tensor(float(self.hw[idx]), dtype=torch.float32),
        )
