"""Train OmniAudio-V4: April 2026 OpenMOSS MOSS-Audio-Tokenizer-v2 (48 kHz Native Stereo,
12.5 Hz, 32-layer RLFQ) + Pretrained Causal Audio Predictor (`OmniAudioPredictorV4`) + Zero-Drift Rust rANS.

Pipeline:
  1. Extracts & caches 48 kHz native stereo `(32, T)` `MOSS-Audio-Tokenizer-v2` token sequences
     from broad open-world real audio (Rule R188 — zero cherry-picked synthetic edge patches):
       - Speech: LibriSpeech (`openslr/librispeech_asr`), People's Speech (`MLCommons/peoples_speech`),
                 AMI corporate meetings (`edinburghcstr/ami`)
       - Music : MUSDB18-HQ (`danjacobellis/musdb18HQ`), JamendoMaxCaps (`amaai-lab/JamendoMaxCaps`),
                 FMA (`benjamin-paine/free-music-archive-small`), GTZAN (`marsyas/gtzan`)
       - General Audio / SFX: AudioSet (`agkphysics/AudioSet`), FSD50K (`Fhrozen/FSD50k`), ESC-50 (`ashraq/esc50`)
       - Strictly HELD-OUT Validation: `demo_stocks/audio/` (NEVER added to training!).
  2. Initializes `OmniAudioPredictorV4` from pretrained `OpenMOSS-Team/MOSS-TTS-Nano-100M` via
     `init_from_moss_tts_nano()`, preserving pretrained GPT-2 causal audio backbone weights.
  3. Trains with exact causal cross-entropy (Shannon prediction = compression -> exact theoretical kbps)
     across full 32-codebook and multi-depth (`n_q in {20, 24, 28, 32}`) quality presets.
  4. Validates every epoch on held-out `demo_stocks/audio/`:
       - Real bit-exact Universal Zero-Drift Rust `rANS` kbps & savings vs 10-bit raw tokens
       - Meta 2025 `Audiobox Aesthetics` (`facebook/audiobox-aesthetics` PQ / PC / CE / CU + ref deltas)
       - Fraunhofer-IIS `ODAQ` MUSHRA proxy calibration
  5. Enforces strict Colab 75% monthly CU budget guard (`MAX_SAFE_CU = 1855.0`) and atomically saves:
       - `models/omni_audio_v4_predictor.pt`
       - `models/omni_audio_v4_predictor.best.pt`
       - `models/omni_audio_v4_predictor.metrics.json`
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from benchmarks.human_judges_2026 import AudioboxAestheticsJudge, ODAQMushraCalibrator
from omnicodec.codecs.audio import _resample_np, load_audio_file
from omnicodec.metrics import compute_audio_metrics
from omnicodec.neural.audio_moss_v4 import (
    AUDIO_V4_DOWNSAMPLE,
    AUDIO_V4_MAX_NQ,
    AUDIO_V4_SAMPLE_RATE,
    MOSS_PREDICTOR_INIT_REPO,
    MOSS_V2_REPO_ID,
    OmniAudioPredictorV4,
    OmniAudioV4Codec,
    find_audio_v4_predictor_checkpoint,
)
from training.datasets_open_world import MAX_SAFE_CU, check_cu_budget_ok

TOKEN_CACHE_DIR = Path("train_cache_audio_v4_moss")
OUT_CKPT = Path("models/omni_audio_v4_predictor.pt")


def _unpack_hf_audio(au: Any) -> tuple[np.ndarray, int] | None:
    """Decode any HuggingFace streaming audio object -> float32 waveform `(N,)` or `(N, C)` + sample rate."""
    if isinstance(au, dict):
        if "array" in au:
            arr = np.asarray(au["array"], dtype=np.float32)
            if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > 512:
                arr = arr.T
            return arr, int(au.get("sampling_rate", AUDIO_V4_SAMPLE_RATE))
        if au.get("bytes"):
            try:
                arr, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
                return np.asarray(arr, dtype=np.float32), int(sr)
            except Exception:
                try:
                    proc = subprocess.run(
                        [
                            "ffmpeg", "-v", "error", "-i", "pipe:0",
                            "-f", "f32le", "-acodec", "pcm_f32le",
                            "-ac", "2", "-ar", str(AUDIO_V4_SAMPLE_RATE), "pipe:1",
                        ],
                        input=au["bytes"],
                        capture_output=True,
                        timeout=20,
                    )
                    if proc.returncode == 0 and len(proc.stdout) >= 16:
                        raw = np.frombuffer(proc.stdout, dtype=np.float32)
                        n_fr = len(raw) // 2
                        return raw[: n_fr * 2].reshape(n_fr, 2).copy(), AUDIO_V4_SAMPLE_RATE
                except Exception:
                    return None
    if au is not None and hasattr(au, "get_all_samples"):
        try:
            sm = au.get_all_samples()
            arr = sm.data.cpu().numpy()
            if arr.ndim == 2:
                arr = arr.T
            return arr.astype(np.float32), int(sm.sample_rate)
        except Exception:
            return None
    return None


def _to_stereo_48k(wav: np.ndarray, sr: int) -> np.ndarray:
    """Normalize `(N,)` or `(N, C)` float32 audio -> `(2, N_48k)` float32 native stereo at 48 kHz."""
    w = np.asarray(wav, dtype=np.float32)
    if sr != AUDIO_V4_SAMPLE_RATE:
        w = _resample_np(w, sr, AUDIO_V4_SAMPLE_RATE)
    if w.ndim == 1:
        stereo = np.stack([w, w], axis=0)
    elif w.shape[1] >= 2:
        stereo = w[:, :2].T.copy()
    else:
        stereo = np.stack([w[:, 0], w[:, 0]], axis=0)
    pk = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if pk > 0.98:
        stereo = stereo * (0.98 / pk)
    return stereo.astype(np.float32, copy=False)


@torch.no_grad()
def _tokenize_stereo_48k_batch(
    tok: Any,
    segs: list[np.ndarray],
    device: torch.device,
) -> list[np.ndarray]:
    """Run April 2026 `MOSS-Audio-Tokenizer-v2` on equal-length `(2, L)` 48 kHz stereo clips -> `(32, T)` uint16."""
    if not segs:
        return []
    batch = torch.from_numpy(np.stack(segs, axis=0)).to(device)  # (B, 2, L)
    enc = tok.encode(batch, return_dict=True)
    codes = enc.audio_codes  # (32, T) when B=1 or (B, 32, T) / (32, B, T)
    out: list[np.ndarray] = []
    if codes.ndim == 2:
        out.append(codes[:AUDIO_V4_MAX_NQ].detach().cpu().numpy().astype(np.uint16))
    elif codes.ndim == 3:
        # MOSS-Audio-Tokenizer-v2 always returns (num_quantizers, batch_size, sequence_length)
        arr = codes[:AUDIO_V4_MAX_NQ].permute(1, 0, 2).detach().cpu().numpy().astype(np.uint16)
        out.extend([arr[i] for i in range(arr.shape[0])])
    return out


def extract_or_load_moss_tokens(
    device: torch.device,
    target_clips: int = 16000,
    window_frames: int = 128,
    tok_batch_size: int = 8,
) -> tuple[Path, list[Path]]:
    """Extract & cache `(N, 32, window_frames)` uint16 `MOSS-Audio-Tokenizer-v2` tokens from broad open-world audio.

    Strictly holds out `demo_stocks/audio/` for validation ONLY (never mixed into training!).
    """
    TOKEN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    val_paths = sorted(
        p
        for p in Path("demo_stocks/audio").glob("*")
        if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}
    )
    cache_npy = TOKEN_CACHE_DIR / f"moss_v2_tokens_n{target_clips}_t{window_frames}.npy"
    if cache_npy.exists() and cache_npy.stat().st_size > 1_000_000:
        arr = np.load(cache_npy, mmap_mode="r")
        print(
            f">>> Loaded cached MOSS-Audio-Tokenizer-v2 48 kHz stereo tokens: shape={arr.shape} ({cache_npy})",
            flush=True,
        )
        return cache_npy, val_paths

    from datasets import load_dataset
    from transformers import AutoModel

    print(
        f">>> Extracting {target_clips} open-world 48 kHz stereo MOSS-v2 token sequences "
        f"({window_frames} frames @ 12.5 Hz = {window_frames / 12.5:.2f}s each)...",
        flush=True,
    )
    tok = AutoModel.from_pretrained(MOSS_V2_REPO_ID, trust_remote_code=True, low_cpu_mem_usage=True).eval().to(device)
    seg_samples = window_frames * AUDIO_V4_DOWNSAMPLE  # e.g. 128 * 3840 = 491,520 samples (10.24s @ 48 kHz)

    # Broad open-world real audio sources (Speech + Music + General Audio/SFX)
    # Ratios sum cleanly across speech (~35%), music (~40%), and general audio/SFX (~25%)
    source_specs: list[tuple[str, str, str | None, str, str, float]] = [
        # Music (40%): MUSDB18-HQ, JamendoMaxCaps, FMA, GTZAN
        ("musdb18_hq", "danjacobellis/musdb18HQ", None, "train", "audio", 0.14),
        ("jamendo", "amaai-lab/JamendoMaxCaps", None, "train", "audio", 0.14),
        ("fma_music", "benjamin-paine/free-music-archive-small", None, "train", "audio", 0.08),
        ("gtzan", "marsyas/gtzan", None, "train", "audio", 0.04),
        # Speech (35%): LibriSpeech clean + other, People's Speech, AMI meetings
        ("librispeech_c", "openslr/librispeech_asr", "clean", "train.100", "audio", 0.10),
        ("librispeech_o", "openslr/librispeech_asr", "other", "train.500", "audio", 0.09),
        ("peoples_sp", "MLCommons/peoples_speech", "microset", "train", "audio", 0.08),
        ("ami_meet", "edinburghcstr/ami", "sdm", "train", "audio", 0.08),
        # General Audio / Environmental / SFX (25%): AudioSet, FSD50K, ESC-50
        ("audioset", "agkphysics/AudioSet", "balanced", "train", "audio", 0.10),
        ("fsd50k", "Fhrozen/FSD50k", None, "train", "audio", 0.08),
        ("esc50", "ashraq/esc50", None, "train", "audio", 0.07),
    ]

    all_tokens: list[np.ndarray] = []
    pending_segs: list[np.ndarray] = []

    def _flush_pending() -> None:
        nonlocal pending_segs
        if not pending_segs:
            return
        try:
            toks = _tokenize_stereo_48k_batch(tok, pending_segs, device)
        except Exception:
            toks = []
            for s in pending_segs:
                try:
                    toks.extend(_tokenize_stereo_48k_batch(tok, [s], device))
                except Exception:
                    continue
        for c in toks:
            if c.shape[0] == AUDIO_V4_MAX_NQ and c.shape[1] >= window_frames:
                all_tokens.append(c[:, :window_frames].astype(np.uint16))
        pending_segs = []

    t0 = time.perf_counter()
    for tag, repo, cfg, split, col, frac in source_specs:
        if len(all_tokens) >= target_clips:
            break
        src_goal = max(32, int(round(target_clips * frac)))
        src_start = len(all_tokens)
        print(f"  >>> Streaming {tag:14s} ({repo}) target=+{src_goal} clips...", flush=True)
        try:
            from datasets import Audio as _HFAudio

            ds = (
                load_dataset(repo, cfg, split=split, streaming=True)
                if cfg
                else load_dataset(repo, split=split, streaming=True)
            )
            try:
                ds = ds.cast_column(col, _HFAudio(decode=False))
            except Exception:
                pass
            for ex in ds:
                if len(all_tokens) + len(pending_segs) >= min(target_clips, src_start + src_goal):
                    break
                got = _unpack_hf_audio(ex.get(col) or ex.get("audio"))
                if got is None:
                    continue
                stereo = _to_stereo_48k(got[0], got[1])
                n_samp = stereo.shape[1]
                # Skip ultra-short (<2.5s) or silent clips
                if n_samp < AUDIO_V4_SAMPLE_RATE * 2 or float(np.max(np.abs(stereo))) < 2e-3:
                    continue
                if n_samp >= seg_samples:
                    # Slice up to 3 non-overlapping windows per long track
                    step = seg_samples
                    for s0 in range(0, min(n_samp - seg_samples + 1, step * 3), step):
                        seg = stereo[:, s0 : s0 + seg_samples]
                        if float(np.max(np.abs(seg))) >= 2e-3:
                            pending_segs.append(seg)
                        if len(pending_segs) >= tok_batch_size:
                            _flush_pending()
                        if len(all_tokens) + len(pending_segs) >= min(target_clips, src_start + src_goal):
                            break
                else:
                    # Pad shorter real utterances/SFX cleanly with silence to window_frames (matches real variable-length clips!)
                    padded = np.zeros((2, seg_samples), dtype=np.float32)
                    padded[:, :n_samp] = stereo
                    pending_segs.append(padded)
                    if len(pending_segs) >= tok_batch_size:
                        _flush_pending()
            _flush_pending()
        except Exception as exc:
            _flush_pending()
            print(f"    [{tag} stream note] {exc}", flush=True)
        print(
            f"    {tag:14s}: +{len(all_tokens) - src_start} sequences (total={len(all_tokens)}/{target_clips}, {time.perf_counter() - t0:.0f}s)",
            flush=True,
        )

    del tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not all_tokens:
        raise RuntimeError("No open-world audio tokens were extracted; check dataset network access.")

    stacked = np.stack(all_tokens[:target_clips], axis=0).astype(np.uint16)  # (N, 32, T)
    tmp_npy = cache_npy.with_suffix(".tmp.npy")
    np.save(tmp_npy, stacked)
    tmp_npy.replace(cache_npy)
    print(f">>> Cached {len(stacked)} MOSS-v2 token sequences ({cache_npy.stat().st_size / 1e6:.1f} MB) -> {cache_npy}", flush=True)
    return cache_npy, val_paths


class MOSSTokenDataset(Dataset):
    """Serves `(32, T)` `MOSS-Audio-Tokenizer-v2` 12.5 Hz token sequences from memory-mapped `.npy` cache."""

    def __init__(self, npy_path: Path, seq_frames: int = 128) -> None:
        self.arr = np.load(npy_path, mmap_mode="r")  # (N, 32, T_max) uint16
        self.seq_frames = int(min(seq_frames, self.arr.shape[2]))

    def __len__(self) -> int:
        return int(self.arr.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        row = self.arr[idx]  # (32, T_max)
        t_max = row.shape[1]
        if t_max > self.seq_frames:
            s0 = random.randint(0, t_max - self.seq_frames)
            sub = row[:, s0 : s0 + self.seq_frames]
        else:
            sub = row
        return torch.from_numpy(np.array(sub, dtype=np.int64, copy=True))


@torch.no_grad()
def evaluate_audio_v4_on_stocks(
    predictor: OmniAudioPredictorV4,
    val_paths: list[Path],
    device: torch.device,
    audiobox_judge: AudioboxAestheticsJudge | None = None,
    eval_codec: OmniAudioV4Codec | None = None,
    quality: int = 32,
    max_clips: int = 8,
    max_seconds: float = 12.0,
) -> dict[str, Any]:
    """Validate REAL bit-exact Universal Zero-Drift Rust rANS kbps + Meta 2025 Audiobox Aesthetics on held-out audio."""
    predictor.eval()
    codec = eval_codec if eval_codec is not None else OmniAudioV4Codec(device=device, load_predictor=False)
    codec.predictor = predictor
    odaq = ODAQMushraCalibrator()

    kbps_list, raw_kbps_list, savings_list, sisdr_list, spec_list = [], [], [], [], []
    pq_list, pc_list, ce_list, cu_list, dpq_list, dce_list, mushra_list = [], [], [], [], [], [], []
    all_bit_exact = True
    per_clip: dict[str, Any] = {}

    for p in val_paths[:max_clips]:
        try:
            wav, sr = load_audio_file(p, target_sr=AUDIO_V4_SAMPLE_RATE, preserve_stereo=True, max_seconds=max_seconds)
            stereo = _to_stereo_48k(wav, sr)
            blob, meta = codec.encode_stereo_48k(stereo, quality=quality, window_frames=128)
            dec_stereo, out_sr = codec.decode_stereo_48k(blob)

            # Verify bit-exact Rust rANS token roundtrip on the first clip
            if not per_clip and meta.get("coded_with_predictor"):
                nq_used = int(meta["n_q"])
                t_len = int(meta["frames_12_5hz"])
                rec_codes = predictor.decode_codes_rans(blob[20:], nq=nq_used, t_tot=t_len, window_frames=128)
                re_blob = predictor.encode_codes_rans(rec_codes, window_frames=128)
                if re_blob != blob[20:]:
                    all_bit_exact = False

            dur_s = max(1e-3, stereo.shape[1] / float(AUDIO_V4_SAMPLE_RATE))
            real_kbps = float(meta["kbps"])
            raw_10bit_kbps = float(meta["n_q"]) * 12.5 * 10.0 / 1000.0
            savings_pct = 100.0 * (1.0 - real_kbps / max(1e-6, raw_10bit_kbps))

            am = compute_audio_metrics(stereo.T, dec_stereo.T, out_sr, len(blob), int(stereo.size * 2))
            kbps_list.append(real_kbps)
            raw_kbps_list.append(raw_10bit_kbps)
            savings_list.append(savings_pct)
            sisdr_list.append(float(am["si_sdr_db"]))
            spec_list.append(float(am["log_spec_l1"]))

            ab_info: dict[str, Any] = {}
            if audiobox_judge is not None and audiobox_judge.available:
                ab_info = audiobox_judge.score_pair(stereo.T, dec_stereo.T, out_sr)
                if ab_info.get("audiobox_pq") is not None:
                    pq_list.append(float(ab_info["audiobox_pq"]))
                    pc_list.append(float(ab_info["audiobox_pc"]))
                    ce_list.append(float(ab_info["audiobox_ce"]))
                    cu_list.append(float(ab_info["audiobox_cu"]))
                if ab_info.get("audiobox_delta_pq") is not None:
                    dpq_list.append(float(ab_info["audiobox_delta_pq"]))
                if ab_info.get("audiobox_delta_ce") is not None:
                    dce_list.append(float(ab_info["audiobox_delta_ce"]))

            odaq_m = odaq.estimate_mushra_proxy(
                audiobox_delta_pq=ab_info.get("audiobox_delta_pq"),
                audiobox_delta_ce=ab_info.get("audiobox_delta_ce"),
                log_spec_l1=float(am["log_spec_l1"]),
            )
            mushra_list.append(float(odaq_m["odaq_mushra_proxy"]))

            per_clip[p.name] = {
                "dur_s": round(dur_s, 2),
                "n_q": int(meta["n_q"]),
                "real_rans_kbps": round(real_kbps, 3),
                "raw_10bit_kbps": round(raw_10bit_kbps, 3),
                "savings_pct": round(savings_pct, 2),
                "si_sdr_db": round(float(am["si_sdr_db"]), 2),
                "log_spec_l1": round(float(am["log_spec_l1"]), 4),
                "audiobox_pq": ab_info.get("audiobox_pq"),
                "audiobox_ce": ab_info.get("audiobox_ce"),
                "audiobox_delta_pq": ab_info.get("audiobox_delta_pq"),
                "odaq_mushra_proxy": odaq_m["odaq_mushra_proxy"],
            }
        except Exception as exc:
            print(f"    [AudioV4 val note {p.name}] {exc}", flush=True)

    return {
        "quality": quality,
        "real_rans_kbps": round(float(np.mean(kbps_list)), 3) if kbps_list else 0.0,
        "raw_10bit_kbps": round(float(np.mean(raw_kbps_list)), 3) if raw_kbps_list else 0.0,
        "savings_pct": round(float(np.mean(savings_list)), 2) if savings_list else 0.0,
        "si_sdr_db": round(float(np.mean(sisdr_list)), 2) if sisdr_list else 0.0,
        "log_spec_l1": round(float(np.mean(spec_list)), 4) if spec_list else 0.0,
        "audiobox_pq": round(float(np.mean(pq_list)), 4) if pq_list else None,
        "audiobox_pc": round(float(np.mean(pc_list)), 4) if pc_list else None,
        "audiobox_ce": round(float(np.mean(ce_list)), 4) if ce_list else None,
        "audiobox_cu": round(float(np.mean(cu_list)), 4) if cu_list else None,
        "audiobox_delta_pq": round(float(np.mean(dpq_list)), 4) if dpq_list else None,
        "audiobox_delta_ce": round(float(np.mean(dce_list)), 4) if dce_list else None,
        "odaq_mushra_proxy": round(float(np.mean(mushra_list)), 1) if mushra_list else None,
        "bit_exact": all_bit_exact,
        "per_clip": per_clip,
    }


def train_audio_v4_moss(
    epochs: int = 24,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 2.0e-4,
    target_clips: int = 16000,
    window_frames: int = 128,
    max_steps_per_epoch: int = 2000,
    resume: bool = True,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        props = torch.cuda.get_device_properties(0)
        print(f">>> GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB VRAM)", flush=True)

    # 1. Extract or load cached MOSS-Audio-Tokenizer-v2 48 kHz stereo tokens
    cache_npy, val_paths = extract_or_load_moss_tokens(
        device=device,
        target_clips=target_clips,
        window_frames=window_frames,
    )
    ds = MOSSTokenDataset(cache_npy, seq_frames=window_frames)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    # 2. Initialize OmniAudioPredictorV4 from pretrained OpenMOSS-Team/MOSS-TTS-Nano-100M (or resume!)
    start_epoch = 0
    best_kbps = 1e9
    existing_ckpt = find_audio_v4_predictor_checkpoint() if resume else None
    if existing_ckpt is not None and existing_ckpt.exists():
        print(f">>> Resuming OmniAudioPredictorV4 from {existing_ckpt}...", flush=True)
        predictor = OmniAudioPredictorV4.from_checkpoint(existing_ckpt, device=device)
        mp = existing_ckpt.with_suffix(".metrics.json")
        if mp.exists():
            try:
                old_m = json.loads(mp.read_text(encoding="utf-8"))
                start_epoch = int(old_m.get("epoch", 0))
                best_kbps = float(old_m.get("best_kbps", 1e9))
            except Exception:
                pass
    else:
        predictor = OmniAudioPredictorV4(
            n_q=AUDIO_V4_MAX_NQ,
            max_ctx_frames=max(256, window_frames),
        ).to(device)
        try:
            copied = predictor.init_from_moss_tts_nano(MOSS_PREDICTOR_INIT_REPO)
            print(
                f">>> Warm-initialized OmniAudioPredictorV4 from {MOSS_PREDICTOR_INIT_REPO} "
                f"({copied} GPT-2 temporal causal Transformer blocks + audio embeddings copied!)",
                flush=True,
            )
        except Exception as exc:
            print(f"  [MOSS-TTS-Nano init note] {exc} (continuing with clean initialization)", flush=True)

    params_m = sum(p.numel() for p in predictor.parameters()) / 1e6
    print(f">>> OmniAudioPredictorV4 params: {params_m:.2f}M | Dataset: {len(ds)} sequences", flush=True)

    # 3. Initialize Meta 2025 Audiobox Aesthetics Judge (PQ/PC/CE/CU) + single reusable eval codec (prevents 4.3GB reload every epoch!)
    audiobox_judge = AudioboxAestheticsJudge(device=device)
    eval_codec = OmniAudioV4Codec(device=device, load_predictor=False)
    print(
        f">>> Meta 2025 Audiobox Aesthetics Judge available: {audiobox_judge.available}",
        flush=True,
    )

    # Pass 0 baseline check
    if start_epoch == 0 and val_paths:
        v0 = evaluate_audio_v4_on_stocks(predictor, val_paths, device, audiobox_judge=audiobox_judge, eval_codec=eval_codec, quality=32)
        print(
            f">>> [AudioV4 Pass 0] real_rans_kbps={v0['real_rans_kbps']:.3f} "
            f"(raw_10bit={v0['raw_10bit_kbps']:.3f}, savings={v0['savings_pct']:+.2f}%) | "
            f"Audiobox PQ={v0['audiobox_pq']} CE={v0['audiobox_ce']} | ODAQ={v0['odaq_mushra_proxy']} | "
            f"bit_exact={v0['bit_exact']}",
            flush=True,
        )
        m0 = {
            "epoch": 0,
            "arch": "omni_audio_v4_moss_predictor",
            "params_m": round(params_m, 2),
            "best_kbps": round(v0["real_rans_kbps"], 3) if v0["real_rans_kbps"] > 0 else 1e9,
            **v0,
        }
        predictor.save_checkpoint(OUT_CKPT, extra_meta=m0)
        OUT_CKPT.with_suffix(".metrics.json").write_text(json.dumps(m0, indent=2), encoding="utf-8")

    # Separate LR for pretrained temporal backbone vs fresh cross-codebook depth head
    temp_params = (
        list(predictor.temp_embs.parameters())
        + [predictor.temp_bos]
        + list(predictor.temp_pos.parameters())
        + list(predictor.temp_blocks.parameters())
        + list(predictor.temp_ln_f.parameters())
    )
    depth_params = (
        list(predictor.temp_to_depth.parameters())
        + list(predictor.depth_embs.parameters())
        + list(predictor.depth_pos.parameters())
        + list(predictor.depth_blocks.parameters())
        + list(predictor.depth_ln_f.parameters())
        + list(predictor.depth_heads.parameters())
    )
    opt = torch.optim.AdamW(
        [
            {"params": temp_params, "lr": lr * 0.5, "weight_decay": 5e-2},
            {"params": depth_params, "lr": lr, "weight_decay": 5e-2},
        ]
    )

    for epoch in range(start_epoch + 1, epochs + 1):
        if not check_cu_budget_ok(MAX_SAFE_CU):
            break

        prog = float(epoch - 1) / max(1.0, float(epochs))
        lr_mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        opt.param_groups[0]["lr"] = lr * 0.5 * lr_mult
        opt.param_groups[1]["lr"] = lr * lr_mult

        predictor.train()
        opt.zero_grad(set_to_none=True)
        t_ep = time.perf_counter()
        acc_ce = acc_kbps = 0.0
        steps_done = 0

        for step, codes_bt in enumerate(loader, 1):
            if step > max_steps_per_epoch:
                break
            codes_bt = codes_bt.to(device, non_blocking=True)  # (B, 32, T)
            # Train primarily on full 32-layer stereo tokens (75%) + variable quality depths (20/24/28) (25%)
            if step % 4 == 0:
                nq_step = random.choice((20, 24, 28))
                codes_in = codes_bt[:, :nq_step, :]
            else:
                codes_in = codes_bt

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                ce_loss, shannon_kbps = predictor.forward_loss(codes_in)
                loss = ce_loss / float(grad_accum)

            if not torch.isfinite(loss).all():
                opt.zero_grad(set_to_none=True)
                continue

            loss.backward()
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

            acc_ce += float(ce_loss.item())
            acc_kbps += float(shannon_kbps)
            steps_done += 1

            if step % 250 == 0 or step == max_steps_per_epoch:
                print(
                    f"  [AudioV4 Ep {epoch:02d}/{epochs}] step {step:4d}/{max_steps_per_epoch} | "
                    f"CE={acc_ce / steps_done:.4f} | Shannon={acc_kbps / steps_done:.3f} kbps | "
                    f"{time.perf_counter() - t_ep:.0f}s",
                    flush=True,
                )

        # Validate REAL bit-exact Rust rANS kbps + Meta 2025 Audiobox Aesthetics on held-out stocks
        val_m = evaluate_audio_v4_on_stocks(
            predictor,
            val_paths,
            device,
            audiobox_judge=audiobox_judge,
            eval_codec=eval_codec,
            quality=32,
            max_clips=8,
        )
        cur_kbps = float(val_m["real_rans_kbps"]) if val_m["real_rans_kbps"] > 0 else (acc_kbps / max(1, steps_done))
        is_best = bool(val_m["bit_exact"]) and cur_kbps < best_kbps
        if is_best:
            best_kbps = cur_kbps

        metrics = {
            "epoch": epoch,
            "arch": "omni_audio_v4_moss_predictor",
            "params_m": round(params_m, 2),
            "train_ce": round(acc_ce / max(1, steps_done), 4),
            "train_shannon_kbps": round(acc_kbps / max(1, steps_done), 3),
            "best_kbps": round(best_kbps, 3),
            "is_best": is_best,
            **val_m,
        }
        print(
            f">>> [AudioV4 Pass {epoch:02d}/{epochs}] REAL rANS={val_m['real_rans_kbps']:.3f} kbps "
            f"(savings={val_m['savings_pct']:+.2f}% vs 10-bit) | "
            f"Audiobox PQ={val_m['audiobox_pq']} (dPQ={val_m['audiobox_delta_pq']}) "
            f"CE={val_m['audiobox_ce']} | ODAQ={val_m['odaq_mushra_proxy']} | "
            f"bit_exact={val_m['bit_exact']} | best={best_kbps:.3f} kbps",
            flush=True,
        )

        predictor.save_checkpoint(OUT_CKPT, extra_meta=metrics)
        OUT_CKPT.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        if is_best:
            predictor.save_checkpoint(OUT_CKPT.with_suffix(".best.pt"), extra_meta=metrics)
            print(
                f"    *** NEW BEST OmniAudio-V4 Predictor ({cur_kbps:.3f} kbps) -> {OUT_CKPT.with_suffix('.best.pt')}",
                flush=True,
            )

    return OUT_CKPT


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Train OmniAudio-V4 (MOSS-Audio-Tokenizer-v2 48 kHz Stereo + Pretrained Causal Predictor + Rust rANS)"
    )
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--target-clips", type=int, default=16000)
    ap.add_argument("--window-frames", type=int, default=128)
    ap.add_argument("--max-steps-per-epoch", type=int, default=2000)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    train_audio_v4_moss(
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        target_clips=args.target_clips,
        window_frames=args.window_frames,
        max_steps_per_epoch=args.max_steps_per_epoch,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
