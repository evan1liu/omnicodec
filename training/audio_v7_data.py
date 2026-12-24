"""Broad Open-World + Human-Rated 48 kHz Stereo Audio Corpus Cache for OmniAudio-V7."""

from __future__ import annotations
import io, json, subprocess, time
from pathlib import Path
from typing import Any
import numpy as np, soundfile as sf, torch, torch.nn.functional as F, torchaudio
from torch.utils.data import Dataset
from omnicodec.codecs.audio import _to_stereo_48k_channels_first
from omnicodec.neural.audio_v7_codec import DAC_SR, EDGE_PAD_44K, OUT_SR
from omnicodec.neural.audio_v7_prior import CHUNK_FRAMES, TOTAL_BOOKS


def _to_stereo_48k(wav: np.ndarray, sr: int) -> np.ndarray:
    st, _ = _to_stereo_48k_channels_first(wav, sr)
    pk = float(np.max(np.abs(st))) if st.size else 0.0
    return (st * (0.98 / pk) if pk > 0.98 else st).astype(np.float32, copy=False)


def _decode_bytes_48k(raw_bytes: bytes) -> np.ndarray | None:
    if not raw_bytes: return None
    try:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        return _to_stereo_48k(np.asarray(arr, dtype=np.float32), int(sr))
    except Exception:
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(OUT_SR), "pipe:1"], input=raw_bytes, capture_output=True, timeout=20)
        return _to_stereo_48k(np.frombuffer(p.stdout, dtype=np.float32)[: (len(p.stdout) // 8) * 2].reshape(-1, 2).copy(), OUT_SR) if p.returncode == 0 and len(p.stdout) >= 16 else None


def _unpack_hf_audio(au: Any) -> tuple[np.ndarray, int] | None:
    if isinstance(au, dict) and "array" in au:
        a = np.asarray(au["array"], dtype=np.float32)
        return (a.T if a.ndim == 2 and a.shape[0] <= 2 and a.shape[1] > 512 else a), int(au.get("sampling_rate", OUT_SR))
    if isinstance(au, dict) and au.get("bytes"):
        st = _decode_bytes_48k(au["bytes"])
        return (st.T, OUT_SR) if st is not None else None
    if au is not None and hasattr(au, "get_all_samples"):
        sm = au.get_all_samples(); a = sm.data.cpu().numpy()
        return (a.T if a.ndim == 2 else a).astype(np.float32), int(sm.sample_rate)
    return None


def _human_weight(tag: str, ex: dict[str, Any]) -> float:
    if tag == "songeval" and isinstance(ex.get("annotation"), list) and ex["annotation"]:
        v = [float(a.get("Clarity", 3.5)) * 0.6 + float(a.get("Musicality", 3.5)) * 0.4 for a in ex["annotation"] if isinstance(a, dict)]
        if v: return float(np.clip(0.85 + 0.12 * float(np.mean(v)), 0.90, 1.45))
    if tag == "musiceval" and ex.get("overall quality") is not None:
        return float(np.clip(0.85 + 0.12 * float(ex["overall quality"]), 0.90, 1.45))
    return 1.0

T_CACHE_FRAMES, SEG_44K, SEG_48K = CHUNK_FRAMES, CHUNK_FRAMES * 512, int(round(CHUNK_FRAMES * 512 * OUT_SR / DAC_SR))
CACHE_DIR_V7 = Path("/workspace/data/audio_v7_cache")
OPEN_WORLD_SOURCES: list[tuple[str, str, str | None, str, str, float]] = [
    ("songeval", "ASLP-lab/SongEval", None, "train", "audio", 0.16), ("musiceval", "BAAI/MusicEval", None, "train", "audio", 0.10),
    ("musdb18", "danjacobellis/musdb18HQ", None, "train", "audio", 0.18), ("jamendo", "amaai-lab/JamendoMaxCaps", None, "train", "audio", 0.16),
    ("fma", "rpmon/fma-genre-classification", None, "train", "audio", 0.10), ("gtzan", "sanchit-gandhi/gtzan", None, "train", "audio", 0.05),
    ("librispeech_c", "openslr/librispeech_asr", "clean", "train.100", "audio", 0.08), ("librispeech_o", "openslr/librispeech_asr", "other", "train.500", "audio", 0.06),
    ("ami_meet", "edinburghcstr/ami", "sdm", "train", "audio", 0.05), ("esc50", "ashraq/esc50", None, "train", "audio", 0.06),
]


def build_or_load_v7_cache(device: torch.device, target_clips: int = 10000, batch_sz: int = 16, cache_dir: Path = CACHE_DIR_V7) -> tuple[Path, int]:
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
    hfs, resampler = HfFileSystem(), torchaudio.transforms.Resample(OUT_SR, DAC_SR).to(device)
    wav_mm = np.lib.format.open_memmap(cache_dir / "wav48.npy", mode="w+", dtype=np.int16, shape=(target_clips, 2, SEG_48K))
    code_mm = np.lib.format.open_memmap(cache_dir / "codes18.npy", mode="w+", dtype=np.uint16, shape=(target_clips, TOTAL_BOOKS, T_CACHE_FRAMES))
    hw_arr, n_done, pend_w, pend_hw, t0 = np.ones((target_clips,), dtype=np.float32), 0, [], [], time.perf_counter()

    @torch.no_grad()
    def _flush() -> None:
        nonlocal n_done, pend_w, pend_hw
        if not pend_w: return
        b = min(len(pend_w), target_clips - n_done)
        segs, hws, pend_w, pend_hw = pend_w[:b], pend_hw[:b], [], []
        w44 = resampler(torch.from_numpy(np.stack(segs, axis=0)).to(device))[..., :SEG_44K]
        if w44.shape[-1] < SEG_44K: w44 = F.pad(w44, (0, SEG_44K - w44.shape[-1]), mode="replicate")
        ms_p = F.pad(torch.cat([0.5 * (w44[:, 0:1] + w44[:, 1:2]), 0.5 * (w44[:, 0:1] - w44[:, 1:2])], dim=0), (EDGE_PAD_44K, EDGE_PAD_44K), mode="replicate")
        _, codes, _, _, _ = dac_model.encode(ms_p)
        st_f = EDGE_PAD_44K // 512
        c18 = torch.cat([codes[:b, :, st_f : st_f + T_CACHE_FRAMES], codes[b:, :, st_f : st_f + T_CACHE_FRAMES]], dim=1).cpu().numpy().astype(np.uint16)
        for i in range(b):
            wav_mm[n_done + i], code_mm[n_done + i], hw_arr[n_done + i] = np.clip(np.round(segs[i] * 32767.0), -32768, 32767).astype(np.int16), c18[i], hws[i]
        n_done += b

    for tag, repo, cfg, split, col, frac in OPEN_WORLD_SOURCES:
        if n_done >= target_clips: break
        goal, start_n = max(64, int(round(target_clips * frac))), n_done
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True) if cfg else load_dataset(repo, split=split, streaming=True)
            try: ds = ds.cast_column(col, HFAudio(decode=False))
            except Exception: pass
            for ex in ds:
                if n_done + len(pend_w) >= min(target_clips, start_n + goal): break
                if tag == "esc50" and int(ex.get("fold", 0)) == 5: continue
                au, stereo = ex.get(col) or ex.get("audio"), None
                if isinstance(au, dict) and (not au.get("bytes")) and str(au.get("path", "")).startswith("hf://"):
                    try:
                        with hfs.open(au["path"], "rb") as fh: stereo = _decode_bytes_48k(fh.read())
                    except Exception: stereo = None
                else:
                    got = _unpack_hf_audio(au)
                    if got is not None: stereo = _to_stereo_48k(got[0], got[1])
                if stereo is None or stereo.shape[1] < OUT_SR * 2 or float(np.max(np.abs(stereo))) < 3e-3: continue
                hw, n_s = _human_weight(tag, ex), stereo.shape[1]
                n_segs = min(12, max(1, n_s // SEG_48K))
                starts = [int(round(k * (n_s - SEG_48K) / max(1, n_segs - 1))) for k in range(n_segs)] if (n_s >= SEG_48K and n_segs > 1) else [0]
                for st_i in starts:
                    if n_done + len(pend_w) >= min(target_clips, start_n + goal): break
                    seg = stereo[:, st_i : st_i + SEG_48K]
                    if seg.shape[1] < SEG_48K: seg = np.pad(seg, ((0, 0), (0, SEG_48K - seg.shape[1])), mode="edge")
                    pend_w.append(seg.astype(np.float32)); pend_hw.append(hw)
                    if len(pend_w) >= batch_sz: _flush()
            _flush()
        except Exception as exc:
            print(f"  [warn] {tag} skipped: {exc}", flush=True); _flush()
    wav_mm.flush(); code_mm.flush()
    np.save(cache_dir / "human_w.npy", hw_arr[:n_done])
    meta_p.write_text(json.dumps({"count": n_done, "t_frames": T_CACHE_FRAMES, "seg_48k": SEG_48K}, indent=2))
    del dac_model, resampler; torch.cuda.empty_cache()
    return cache_dir, n_done


class AudioV7Dataset(Dataset):
    def __init__(self, cache_dir: Path, count: int) -> None:
        self.count, self.wavs, self.codes, self.hw = int(count), np.load(cache_dir / "wav48.npy", mmap_mode="r"), np.load(cache_dir / "codes18.npy", mmap_mode="r"), np.load(cache_dir / "human_w.npy")

    def __len__(self) -> int: return self.count

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.wavs[idx].astype(np.float32) * (1.0 / 32767.0)), torch.from_numpy(self.codes[idx].astype(np.int64)), torch.tensor(float(self.hw[idx]), dtype=torch.float32)
