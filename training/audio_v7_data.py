"""Broad Open-World + Real Human-Rated 48 kHz Stereo Audio Corpus Cache for OmniAudio-V7.

Pure open-world corpora (SongEval, MusicEval, MUSDB18HQ, Jamendo, FMA, GTZAN,
LibriSpeech, AMI, ESC50) — zero private clips, zero held-out eval files.
Pre-caches 3.0s 48 kHz stereo waveforms + MIT DAC-44k Mid/Side `[18, T]` RVQ codes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

from omnicodec.neural.audio_v7_codec import DAC_SR, EDGE_PAD_44K, OUT_SR
from omnicodec.neural.audio_v7_prior import CHUNK_FRAMES, TOTAL_BOOKS
from training.audio_v5_data import _decode_bytes_48k, _human_weight
from training.train_audio_v4_moss import _to_stereo_48k, _unpack_hf_audio

T_CACHE_FRAMES = CHUNK_FRAMES  # 256 frames @ 86.13 Hz = 2.972s
SEG_44K = T_CACHE_FRAMES * 512  # 131,072 samples
SEG_48K = int(round(SEG_44K * OUT_SR / DAC_SR))  # 142,664 samples
CACHE_DIR_V7 = Path("/workspace/data/audio_v7_cache")

OPEN_WORLD_SOURCES: list[tuple[str, str, str | None, str, str, float]] = [
    ("songeval", "ASLP-lab/SongEval", None, "train", "audio", 0.16),
    ("musiceval", "BAAI/MusicEval", None, "train", "audio", 0.10),
    ("musdb18", "danjacobellis/musdb18HQ", None, "train", "audio", 0.18),
    ("jamendo", "amaai-lab/JamendoMaxCaps", None, "train", "audio", 0.16),
    ("fma", "rpmon/fma-genre-classification", None, "train", "audio", 0.10),
    ("gtzan", "sanchit-gandhi/gtzan", None, "train", "audio", 0.05),
    ("librispeech_c", "openslr/librispeech_asr", "clean", "train.100", "audio", 0.08),
    ("librispeech_o", "openslr/librispeech_asr", "other", "train.500", "audio", 0.06),
    ("ami_meet", "edinburghcstr/ami", "sdm", "train", "audio", 0.05),
    ("esc50", "ashraq/esc50", None, "train", "audio", 0.06),
]


def build_or_load_v7_cache(
    device: torch.device, target_clips: int = 10000, batch_sz: int = 16, cache_dir: Path = CACHE_DIR_V7
) -> tuple[Path, int]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_p = cache_dir / f"meta_n{target_clips}.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        if int(meta.get("count", 0)) >= min(target_clips, 3000):
            print(f">>> Loaded OmniAudio-V7 cache: N={meta['count']} clips ({cache_dir})", flush=True)
            return cache_dir, int(meta["count"])

    import dac
    from datasets import Audio as HFAudio, load_dataset
    from huggingface_hub import HfFileSystem

    dac_model = dac.DAC.load(dac.utils.download(model_type="44khz")).to(device).eval()
    hfs = HfFileSystem()
    resampler = torchaudio.transforms.Resample(OUT_SR, DAC_SR).to(device)

    wav_mm = np.lib.format.open_memmap(cache_dir / "wav48.npy", mode="w+", dtype=np.int16, shape=(target_clips, 2, SEG_48K))
    code_mm = np.lib.format.open_memmap(cache_dir / "codes18.npy", mode="w+", dtype=np.uint16, shape=(target_clips, TOTAL_BOOKS, T_CACHE_FRAMES))
    hw_arr = np.ones((target_clips,), dtype=np.float32)

    n_done, pend_w, pend_hw = 0, [], []
    t0 = time.perf_counter()

    @torch.no_grad()
    def _flush() -> None:
        nonlocal n_done, pend_w, pend_hw
        if not pend_w:
            return
        b = min(len(pend_w), target_clips - n_done)
        segs, hws = pend_w[:b], pend_hw[:b]
        pend_w, pend_hw = [], []
        w48 = torch.from_numpy(np.stack(segs, axis=0)).to(device)
        w44 = resampler(w48)[..., :SEG_44K]
        if w44.shape[-1] < SEG_44K:
            w44 = F.pad(w44, (0, SEG_44K - w44.shape[-1]), mode="replicate")
        mid, side = 0.5 * (w44[:, 0:1] + w44[:, 1:2]), 0.5 * (w44[:, 0:1] - w44[:, 1:2])
        ms_p = F.pad(torch.cat([mid, side], dim=0), (EDGE_PAD_44K, EDGE_PAD_44K), mode="replicate")
        _, codes, _, _, _ = dac_model.encode(ms_p)
        st_f = EDGE_PAD_44K // 512
        codes = codes[:, :, st_f : st_f + T_CACHE_FRAMES]
        c18 = torch.cat([codes[:b], codes[b:]], dim=1).cpu().numpy().astype(np.uint16)
        for i in range(b):
            wav_mm[n_done + i] = np.clip(np.round(segs[i] * 32767.0), -32768, 32767).astype(np.int16)
            code_mm[n_done + i] = c18[i]
            hw_arr[n_done + i] = hws[i]
        n_done += b

    for tag, repo, cfg, split, col, frac in OPEN_WORLD_SOURCES:
        if n_done >= target_clips:
            break
        goal, start_n = max(64, int(round(target_clips * frac))), n_done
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
                if stereo is None or stereo.shape[1] < OUT_SR * 2 or float(np.max(np.abs(stereo))) < 3e-3:
                    continue
                hw, n_s = _human_weight(tag, ex), stereo.shape[1]
                n_segs = min(12, max(1, n_s // SEG_48K))
                starts = (
                    [int(round(k * (n_s - SEG_48K) / max(1, n_segs - 1))) for k in range(n_segs)]
                    if (n_s >= SEG_48K and n_segs > 1)
                    else [0]
                )
                for st_i in starts:
                    if n_done + len(pend_w) >= min(target_clips, start_n + goal):
                        break
                    seg = stereo[:, st_i : st_i + SEG_48K]
                    if seg.shape[1] < SEG_48K:
                        seg = np.pad(seg, ((0, 0), (0, SEG_48K - seg.shape[1])), mode="edge")
                    pend_w.append(seg.astype(np.float32))
                    pend_hw.append(hw)
                    if len(pend_w) >= batch_sz:
                        _flush()
                        if n_done % 500 < batch_sz:
                            print(f"    [{tag}] cached {n_done}/{target_clips} ({time.perf_counter()-t0:.0f}s)", flush=True)
            _flush()
            print(f"  >>> {tag}: +{n_done - start_n} clips (total={n_done}/{target_clips})", flush=True)
        except Exception as exc:
            print(f"  [warn] {tag} skipped: {exc}", flush=True)
            _flush()

    wav_mm.flush()
    code_mm.flush()
    np.save(cache_dir / "human_w.npy", hw_arr[:n_done])
    meta_p.write_text(json.dumps({"count": n_done, "t_frames": T_CACHE_FRAMES, "seg_48k": SEG_48K}, indent=2))
    del dac_model, resampler
    torch.cuda.empty_cache()
    print(f">>> OmniAudio-V7 cache READY: N={n_done} clips in {time.perf_counter()-t0:.0f}s", flush=True)
    return cache_dir, n_done


class AudioV7Dataset(Dataset):
    def __init__(self, cache_dir: Path, count: int) -> None:
        self.count = int(count)
        self.wavs = np.load(cache_dir / "wav48.npy", mmap_mode="r")
        self.codes = np.load(cache_dir / "codes18.npy", mmap_mode="r")
        self.hw = np.load(cache_dir / "human_w.npy")

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.wavs[idx].astype(np.float32) * (1.0 / 32767.0)),
            torch.from_numpy(self.codes[idx].astype(np.int64)),
            torch.tensor(float(self.hw[idx]), dtype=torch.float32),
        )
