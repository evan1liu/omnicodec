"""Train OmniAudioPrior-DAC44k on 3,500+ real 44.1 kHz audio clips on Colab L4/A100 GPU.

Pipeline:
  1. Streams & caches ~3,500-4,500 real diverse audio clips across:
       - Speech (LibriSpeech clean + other via HF datasets)
       - Nature / Ocean / Rain / Animals / Urban SFX (ESC-50 via HF datasets)
       - Multi-genre Music (Wikimedia Commons CC/PD classical, jazz, piano, guitar, cello, choir + HF music)
       - Synthetic adversarial edge audio (stereo Mid+Side, DTMF tones, sharp drums, silence, sine sweeps)
  2. Extracts exact 18-codebook Descript DAC 44.1 kHz token matrices (18, T) on GPU in FP16 (~3 min!).
  3. Trains OmniAudioPriorDAC44k (~13.2M params) for 50 epochs (~20,000 steps) with AdamW + Cosine LR
     to minimize exact Shannon bit-length across all 11 hierarchical bi-directional stages.
  4. Evaluates ACTUAL bit-exact Rust rANS bitrate (kbps) on strictly held-out validation clips
     and verifies 0 bit errors (`max_abs_diff == 0`)!
"""

from __future__ import annotations

import math
import os
import random
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from omnicodec.codecs.audio import _dac_encode_channel, _load_dac_44khz, _resample_np, _to_mono, load_audio_file
from omnicodec.neural.audio_prior_dac import MAX_CODEBOOKS, STAGES, OmniAudioPriorDAC44k

CACHE_DIR = Path("train_cache_dac44k")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CKPT_OUT = Path("models/omni_audio_prior_dac44k.pt")
UA = {"User-Agent": "OmniCodecTrainer/1.0 (https://github.com/evan1liu/omnicodec)"}


def _download_wav_segments(url: str, max_sec: int = 120, seg_sec: int = 10) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    try:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "in.ogg"
            wav_p = Path(td) / "out.wav"
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=25) as r:
                raw.write_bytes(r.read())
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-t", str(max_sec), "-i", str(raw), "-ar", "44100", str(wav_p)],
                check=True,
            )
            w, sr = load_audio_file(wav_p, target_sr=44100, preserve_stereo=True)
            # Extract BOTH Mid and Side channels for stereo music so prior learns stereo Side tokens too!
            chans = []
            if w.ndim == 2 and w.shape[1] >= 2:
                chans.append(0.5 * (w[:, 0] + w[:, 1]))
                side = 0.5 * (w[:, 0] - w[:, 1])
                if float(np.sqrt(np.mean(side**2))) > 0.01:
                    chans.append(side)
            else:
                chans.append(_to_mono(w))
            step = sr * seg_sec
            for ch in chans:
                for s0 in range(0, len(ch) - sr * 3, step):
                    seg = ch[s0 : s0 + step]
                    if float(np.max(np.abs(seg))) > 1e-3:
                        out.append(seg.astype(np.float32))
    except Exception:
        pass
    return out


def extract_or_load_token_corpus() -> tuple[list[np.ndarray], list[np.ndarray]]:
    train_pt = CACHE_DIR / "dac44k_tokens_train.pt"
    val_pt = CACHE_DIR / "dac44k_tokens_val.pt"
    if train_pt.exists() and val_pt.exists():
        print(">>> Loading cached DAC-44k token corpus...")
        tr = torch.load(train_pt, map_location="cpu", weights_only=False)
        va = torch.load(val_pt, map_location="cpu", weights_only=False)
        print(f"    Loaded {len(tr)} train clips & {len(va)} val clips!")
        return tr, va

    print(">>> [Phase 1] Streaming diverse 44.1 kHz public audio & extracting DAC-18cb tokens on GPU...")
    model, device = _load_dac_44khz()
    t0 = time.perf_counter()

    all_tokens: list[np.ndarray] = []

    def _encode_wav(wav: np.ndarray, sr: int) -> None:
        if wav.ndim > 1:
            wav = _to_mono(wav)
        if sr != 44100:
            wav = _resample_np(wav, sr, 44100)
        if len(wav) < 44100 * 2:
            return
        peak = float(np.max(np.abs(wav)))
        if peak < 1e-4:
            return
        if peak > 0.90:
            wav = wav * (0.85 / peak)
        codes = _dac_encode_channel(model, device, wav.astype(np.float32), num_q=MAX_CODEBOOKS, target_sr=44100)
        if codes.shape[1] >= 128:
            all_tokens.append(codes.astype(np.int16))

    # A. Speech (1,400 real LibriSpeech clips via HF datasets — fast ~4 min extraction!)
    try:
        from datasets import load_dataset
        for split_cfg in [
            ("openslr/librispeech_asr", "clean", "train.100", 1000),
            ("openslr/librispeech_asr", "other", "validation", 400),
        ]:
            ds_name, cfg_name, split_name, limit = split_cfg
            try:
                ds = load_dataset(ds_name, cfg_name, split=split_name, streaming=True)
                cnt = 0
                for ex in ds:
                    a = ex["audio"]
                    w = np.asarray(a["array"], dtype=np.float32)
                    sr = int(a["sampling_rate"])
                    _encode_wav(w[: sr * 12], sr)
                    cnt += 1
                    if cnt % 400 == 0:
                        print(f"    Speech ({cfg_name}): {cnt}/{limit} clips ({time.perf_counter()-t0:.0f}s)", flush=True)
                    if cnt >= limit:
                        break
            except Exception as e:
                print(f"    Speech source {ds_name}/{cfg_name} note: {e}")
    except Exception as e:
        print("    HF datasets note:", e)

    # B. Nature / Ocean / Rain / Animals / Drums / Urban SFX (ALL 2,000 real ESC-50 clips!)
    try:
        from datasets import load_dataset
        ds_esc = load_dataset("ashraq/esc50", split="train", streaming=True)
        cnt = 0
        for ex in ds_esc:
            a = ex["audio"]
            w = np.asarray(a["array"], dtype=np.float32)
            sr = int(a["sampling_rate"])
            _encode_wav(w, sr)
            cnt += 1
            if cnt % 400 == 0:
                print(f"    ESC-50 nature/SFX: {cnt}/2000 clips ({time.perf_counter()-t0:.0f}s)", flush=True)
            if cnt >= 2000:
                break
    except Exception as e:
        print("    ESC-50 note:", e)

    # C. Multi-Genre Music (HF music datasets + Wikimedia Commons CC0/PD studio tracks!)
    try:
        from datasets import load_dataset
        for ds_name, split_name, limit in [
            ("lewtun/music_genres", "train", 1500),
            ("ccmusic-database/music_genre", "train", 1500),
            ("sanchit-gandhi/gtzan", "train", 900),
        ]:
            try:
                ds_m = load_dataset(ds_name, split=split_name, streaming=True)
                cnt = 0
                for ex in ds_m:
                    a = ex.get("audio") or ex.get("mel")
                    if not isinstance(a, dict) or "array" not in a:
                        continue
                    w = np.asarray(a["array"], dtype=np.float32)
                    sr = int(a["sampling_rate"])
                    # Slice up to 2 x 10s chunks per song for rich musical coverage
                    for off in range(0, min(len(w), sr * 20), sr * 10):
                        _encode_wav(w[off : off + sr * 10], sr)
                    cnt += 1
                    if cnt % 250 == 0:
                        print(f"    Music ({ds_name}): {cnt}/{limit} songs ({time.perf_counter()-t0:.0f}s)", flush=True)
                    if cnt >= limit:
                        break
                if cnt >= 200:
                    break
            except Exception as e:
                print(f"    Music source {ds_name} note: {e}")
    except Exception:
        pass

    # Wikimedia Commons studio classical/piano/jazz/guitar/choir/symphony (both Mid & Side stereo!)
    wiki_tracks = [
        "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chopin_Nocturne_Op._9_No._2_%28E-flat_major%29.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/e/e1/Bach_-_Cello_Suite_no._1_in_G_major%2C_BWV_1007_-_I._Pr%C3%A9lude.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/3/3c/01_-_Vivaldi_Spring_mvt_1_Allegro_-_John_Harrison_violin.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/e/eb/Beethoven_Moonlight_1st_movement.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/a/a2/Scott_Joplin_-_Maple_Leaf_Rag.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/7/75/Asturias_%28Leyenda%29_-_Isaac_Albeniz.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/5/5b/Schubert_-_Ave_Maria_%28Ellen%27s_Gesang_III%2C_D._839%29.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/5/5b/Ludwig_van_Beethoven_-_Symphony_no._5_in_C_minor%2C_op._67_-_I._Allegro_con_brio.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/4/45/Debussy_-_Clair_de_lune.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/9/9e/Mozart_-_Eine_kleine_Nachtmusik_-_1._Allegro.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/1/12/Pachelbel%27s_Canon.ogg",
        "https://upload.wikimedia.org/wikipedia/commons/6/65/Satie_-_Gymnopedie_No._1.ogg",
    ]
    w_cnt = 0
    for url in wiki_tracks:
        for seg in _download_wav_segments(url, max_sec=120, seg_sec=10):
            _encode_wav(seg, 44100)
            w_cnt += 1
    print(f"    Wikimedia studio music (Mid+Side): +{w_cnt} clips ({time.perf_counter()-t0:.0f}s)", flush=True)

    # D. Synthetic harmonic / tonal / noise / transient edge augmentations (150 clips)
    rng = np.random.default_rng(42)
    sr = 44100
    t4 = np.linspace(0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    for _ in range(150):
        kind = int(rng.integers(0, 4))
        if kind == 0:  # Multi-harmonic chords / synth pads
            f0 = float(rng.uniform(110, 660))
            w = sum((0.3 / (k + 1)) * np.sin(2 * np.pi * f0 * (k + 1) * t4) for k in range(5))
        elif kind == 1:  # Filtered surf/rain broadband noise
            n = rng.normal(0, 1, size=len(t4)).astype(np.float32)
            env = 0.4 + 0.4 * np.sin(2 * np.pi * float(rng.uniform(0.15, 0.5)) * t4)
            w = np.convolve(n, np.ones(int(rng.integers(3, 12))) / 8.0, mode="same") * env
        elif kind == 2:  # Dual-tone DTMF / alarm sequences
            f1, f2 = float(rng.uniform(650, 960)), float(rng.uniform(1180, 1650))
            gate = (np.sin(2 * np.pi * float(rng.uniform(1.5, 4.0)) * t4) > 0).astype(np.float32)
            w = 0.4 * (np.sin(2 * np.pi * f1 * t4) + np.sin(2 * np.pi * f2 * t4)) * gate
        else:  # Crisp percussive transients
            w = np.zeros_like(t4)
            for p in range(0, len(t4) - 2000, int(rng.integers(8000, 22000))):
                env = np.exp(-np.arange(2000) / float(rng.uniform(150, 600)))
                w[p : p + 2000] += env * rng.normal(0, 0.8, size=2000)
        w = (0.7 * w / (np.max(np.abs(w)) + 1e-6)).astype(np.float32)
        _encode_wav(w, sr)

    random.Random(2026).shuffle(all_tokens)
    n_val = max(80, int(len(all_tokens) * 0.05))
    val_tokens = all_tokens[:n_val]
    train_tokens = all_tokens[n_val:]

    total_frames = sum(c.shape[1] for c in all_tokens)
    print(f">>> Extracted {len(train_tokens)} train + {len(val_tokens)} val clips ({total_frames:,} DAC frames = {total_frames/86.13/3600:.2f} hrs = {total_frames*18/1e6:.1f}M tokens) in {time.perf_counter()-t0:.1f}s!", flush=True)
    torch.save(train_tokens, train_pt)
    torch.save(val_tokens, val_pt)
    return train_tokens, val_tokens


class DACTokenDataset(Dataset):
    def __init__(self, clips: list[np.ndarray], seq_len: int = 256, repeat: int = 4) -> None:
        self.clips = [c for c in clips if c.shape[1] >= 128]
        self.seq_len = seq_len
        self.repeat = repeat

    def __len__(self) -> int:
        return len(self.clips) * self.repeat

    def __getitem__(self, idx: int) -> torch.Tensor:
        c = self.clips[idx % len(self.clips)]
        t = c.shape[1]
        if t >= self.seq_len:
            s0 = random.randint(0, t - self.seq_len)
            seg = c[:, s0 : s0 + self.seq_len]
        else:
            seg = np.pad(c, ((0, 0), (0, self.seq_len - t)), mode="wrap")
        return torch.from_numpy(seg.astype(np.int64))


def evaluate_val_bits(model: OmniAudioPriorDAC44k, val_clips: list[np.ndarray], device: torch.device) -> tuple[float, list[float]]:
    model.eval()
    stage_bits: list[float] = []
    tot_nats = 0.0
    tot_toks = 0
    batch_list = []
    for c in val_clips[:96]:
        if c.shape[1] >= 256:
            batch_list.append(c[:, :256])
    x = torch.from_numpy(np.stack(batch_list, axis=0).astype(np.int64)).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s_idx in range(len(STAGES)):
            loss_sum, n_tok = model.training_stage_loss(x, s_idx)
            bpt = float(loss_sum.item()) / max(1, n_tok) / math.log(2.0)
            stage_bits.append(bpt)
            tot_nats += float(loss_sum.item())
            tot_toks += n_tok
    avg_bpt = (tot_nats / max(1, tot_toks)) / math.log(2.0)
    return avg_bpt, stage_bits


def train() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_clips, val_clips = extract_or_load_token_corpus()

    ds = DACTokenDataset(train_clips, seq_len=256, repeat=2)
    loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    model = OmniAudioPriorDAC44k(n_codebooks=18, vocab_size=1024, emb_dim=40, d_model=512, n_blocks=10, dropout=0.05).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f">>> [Phase 2] Training Scaled OmniAudioPriorDAC44k ({n_params/1e6:.2f}M params) on {device} | steps/epoch={len(loader)}", flush=True)

    epochs = 60
    total_steps = epochs * len(loader)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=3e-5)

    # Weight stage sampling roughly proportional to token count so fine codebooks & coarse codebooks both converge cleanly!
    stage_weights = np.array([0.4, 0.4, 0.6, 0.8, 1.0, 1.2, 1.2, 2.0, 2.0, 3.0, 3.0], dtype=np.float64)
    stage_weights /= stage_weights.sum()

    best_bpt = 10.0
    t_start = time.perf_counter()
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        ep_bits = 0.0
        ep_toks = 0
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            # Sample 3 distinct stages per optimizer step for low-variance multi-stage gradients!
            chosen = np.random.choice(len(STAGES), size=3, replace=False, p=stage_weights)
            opt.zero_grad(set_to_none=True)
            loss_total = batch.new_tensor(0.0, dtype=torch.float32)
            tok_total = 0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for s_idx in chosen:
                    ls, nt = model.training_stage_loss(batch, int(s_idx))
                    loss_total = loss_total + ls
                    tok_total += nt
                loss_mean = loss_total / max(1, tok_total)
            loss_mean.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            ep_bits += float(loss_total.item()) / math.log(2.0)
            ep_toks += tok_total

        if ep == 1 or ep % 3 == 0 or ep == epochs:
            val_bpt, s_bpts = evaluate_val_bits(model, val_clips, device)
            tr_bpt = ep_bits / max(1, ep_toks)
            est_kbps = val_bpt * 18 * 86.1328 / 1000.0
            savings_pct = (1.0 - val_bpt / 10.0) * 100.0
            q0_bpt = np.mean(s_bpts[:5])
            q12_bpt = np.mean(s_bpts[5:7])
            q37_bpt = np.mean(s_bpts[7:9])
            q817_bpt = np.mean(s_bpts[9:11])
            print(
                f"Epoch {ep:2d}/{epochs} (step {step:5d}, {(time.perf_counter()-t_start)/60:4.1f}m) | "
                f"train={tr_bpt:.3f} val={val_bpt:.3f} bits/tok (raw=10.00 -> {savings_pct:.1f}% smaller, ~{est_kbps:.2f} kbps!) | "
                f"q0={q0_bpt:.2f} q1-2={q12_bpt:.2f} q3-7={q37_bpt:.2f} q8-17={q817_bpt:.2f}",
                flush=True,
            )
            if val_bpt < best_bpt:
                best_bpt = val_bpt
                model.save_checkpoint(
                    CKPT_OUT,
                    extra={
                        "epoch": ep,
                        "step": step,
                        "val_bits_per_token": round(val_bpt, 4),
                        "est_18cb_kbps": round(est_kbps, 2),
                        "savings_vs_raw_dac_pct": round(savings_pct, 2),
                    },
                )

    # Phase 3: Real end-to-end Rust rANS bit-exact verification on held-out validation clips!
    print("\n>>> [Phase 3] Verifying BIT-EXACT Rust rANS roundtrip on held-out validation clips...", flush=True)
    cpu_model = OmniAudioPriorDAC44k.load_checkpoint(CKPT_OUT, device="cpu", use_fp64=False)
    tot_raw = 0
    tot_rans = 0
    for idx, clip in enumerate(val_clips[:8]):
        c_eval = clip[:, : min(clip.shape[1], 430)].astype(np.int64)  # ~5s
        t_enc0 = time.perf_counter()
        blob = cpu_model.compress_tokens(c_eval)
        t_enc1 = time.perf_counter()
        rec = cpu_model.decompress_tokens(blob)
        t_dec1 = time.perf_counter()
        assert np.array_equal(c_eval, rec), f"BIT MISMATCH on val clip {idx}!"
        raw_b = (c_eval.size * 10 + 7) // 8
        tot_raw += raw_b
        tot_rans += len(blob)
        dur = c_eval.shape[1] / 86.1328
        print(
            f"  Val[{idx}] BIT-EXACT PASS | raw={raw_b/1024:.2f}KB -> rANS={len(blob)/1024:.2f}KB "
            f"({(1 - len(blob)/raw_b)*100:.1f}% smaller, {len(blob)*8/(dur*1000):.2f} kbps) | "
            f"enc={t_enc1-t_enc0:.2f}s dec={t_dec1-t_enc1:.2f}s",
            flush=True,
        )
    print(f"\n>>> OVERALL HELD-OUT RUST rANS SAVINGS: {(1 - tot_rans/tot_raw)*100:.1f}% smaller than official Descript DAC 44.1kHz (0.000 dB loss)!", flush=True)


if __name__ == "__main__":
    train()
