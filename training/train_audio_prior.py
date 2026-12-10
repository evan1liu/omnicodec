"""Train OmniAudioPrior (Causal Transformer Future-Predictor + Rust rANS)
on real Kyutai Mimi 12.5 Hz discrete audio tokens.

Usage (runs in ~8 minutes on a single Colab L4 GPU):
  python training/train_audio_prior.py \
      --train-dir /content/audio_data/train_flac \
      --val-dir /content/audio_data/val_flac \
      --out-dir /content/audio_prior_release
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from transformers import MimiModel

from omnicodec.neural.audio_prior import AudioPriorConfig, OmniAudioPrior


def _load_mono_24k(path: Path, target_sr: int = 24000) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32)
    if sr != target_sr and len(wav) > 0:
        g = math.gcd(sr, target_sr)
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    return wav


@torch.no_grad()
def tokenize_corpus_with_mimi(
    audio_files: list[Path],
    cache_path: Path,
    device: torch.device,
    num_quantizers: int = 16,
    max_clips: int = 3000,
) -> list[torch.Tensor]:
    """Encode audio clips to Mimi (Q, T) int16 token grids and cache on disk."""
    if cache_path.exists():
        print(f"Loading cached Mimi tokens from {cache_path}...", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print(f"Tokenizing up to {min(len(audio_files), max_clips)} clips with kyutai/mimi (Q={num_quantizers})...", flush=True)
    mimi = MimiModel.from_pretrained("kyutai/mimi").to(device)
    mimi.eval()
    target_sr = int(mimi.config.sampling_rate)

    rng = random.Random(42)
    files = list(audio_files)
    rng.shuffle(files)
    files = files[:max_clips]

    token_seqs: list[torch.Tensor] = []
    total_frames = 0
    t0 = time.perf_counter()

    for i, fp in enumerate(files):
        try:
            wav = _load_mono_24k(fp, target_sr=target_sr)
            if len(wav) < target_sr * 1.2:
                continue
            # Cap single clip to 30s (375 frames) cleanly
            wav = wav[: target_sr * 30]
            inp = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(device)
            enc = mimi.encode(inp, num_quantizers=num_quantizers)
            codes = enc.audio_codes[0].cpu().to(torch.int16)  # (Q, T)
            if codes.shape[1] >= 16:
                token_seqs.append(codes)
                total_frames += int(codes.shape[1])
        except Exception:
            continue
        if (i + 1) % 300 == 0:
            hrs = total_frames / 12.5 / 3600.0
            print(f"  tokenized {i + 1}/{len(files)} clips | {total_frames:,} frames ({hrs:.2f} hrs) in {time.perf_counter() - t0:.1f}s", flush=True)

    del mimi
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(token_seqs, cache_path)
    hrs = total_frames / 12.5 / 3600.0
    print(f"Cached {len(token_seqs)} clips ({total_frames:,} frames = {hrs:.2f} hrs) -> {cache_path}", flush=True)
    return token_seqs


def sample_batch(
    seqs: list[torch.Tensor],
    batch_size: int,
    seq_len: int,
    q_cnt: int,
) -> torch.Tensor:
    """Sample a random (B, q_cnt, seq_len) LongTensor batch from cached token clips."""
    out = torch.zeros((batch_size, q_cnt, seq_len), dtype=torch.long)
    n = len(seqs)
    for b in range(batch_size):
        # Concatenate clips if needed so every batch element is full length
        collected: list[torch.Tensor] = []
        length = 0
        while length < seq_len:
            clip = seqs[random.randrange(n)][:q_cnt]  # (q_cnt, T)
            if clip.shape[1] > seq_len and length == 0:
                start = random.randint(0, clip.shape[1] - seq_len)
                collected.append(clip[:, start : start + seq_len])
                length = seq_len
            else:
                collected.append(clip)
                length += clip.shape[1]
        cat = torch.cat(collected, dim=1)[:, :seq_len]
        out[b] = cat.long()
    return out


def evaluate_bits_per_token(
    model: OmniAudioPrior,
    val_seqs: list[torch.Tensor],
    device: torch.device,
    q_cnt: int = 8,
) -> dict[str, float]:
    model.eval()
    total_nats = 0.0
    sem_nats = 0.0
    total_tokens = 0
    sem_tokens = 0
    with torch.no_grad():
        for clip in val_seqs[:120]:
            sub = clip[:q_cnt, :375].unsqueeze(0).long().to(device)
            logits = model.forward_logits(sub)  # (1, Q, T, V)
            v = logits.shape[-1]
            for q in range(q_cnt):
                ce = F.cross_entropy(logits[:, q].reshape(-1, v), sub[:, q].reshape(-1), reduction="sum")
                total_nats += float(ce.item())
                total_tokens += int(sub.shape[2])
                if q == 0:
                    sem_nats += float(ce.item())
                    sem_tokens += int(sub.shape[2])
    bpt = (total_nats / max(1, total_tokens)) / math.log(2.0)
    sem_bpt = (sem_nats / max(1, sem_tokens)) / math.log(2.0)
    kbps = bpt * q_cnt * 12.5 / 1000.0
    raw_kbps = 11.0 * q_cnt * 12.5 / 1000.0
    return {
        "q": q_cnt,
        "bits_per_tok": round(bpt, 3),
        "sem_bits_per_tok": round(sem_bpt, 3),
        "prior_kbps": round(kbps, 3),
        "raw_mimi_kbps": round(raw_kbps, 3),
        "savings_pct": round((1.0 - kbps / raw_kbps) * 100.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--val-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--lr", type=float, default=6e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_files = sorted(
        list(args.train_dir.rglob("*.flac")) + list(args.train_dir.rglob("*.wav"))
    )
    val_files = sorted(
        list(args.val_dir.rglob("*.flac")) + list(args.val_dir.rglob("*.wav"))
    )
    print(f"Found {len(train_files)} train audio files, {len(val_files)} val audio files", flush=True)

    train_seqs = tokenize_corpus_with_mimi(
        train_files, args.out_dir / "mimi_train_tokens.pt", device=device, num_quantizers=16, max_clips=4500
    )
    val_seqs = tokenize_corpus_with_mimi(
        val_files, args.out_dir / "mimi_val_tokens.pt", device=device, num_quantizers=16, max_clips=300
    )

    cfg = AudioPriorConfig(
        max_codebooks=16,
        vocab_size=2048,
        d_model=256,
        d_emb=64,
        n_heads=4,
        n_layers=4,
        ffn_dim=768,
        max_seq_len=512,
        dropout=0.08,
    )
    model = OmniAudioPrior(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"OmniAudioPrior params: {n_params / 1e6:.2f}M ({n_params * 2 / 1e6:.1f} MB fp16)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # Sample variable active codebook counts so ONE model compresses Q=4, 8, 12, 16!
    q_choices = [4, 8, 8, 8, 12, 16]
    best_bpt = 99.0
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        model.train()
        # Cosine LR with 200-step warmup
        if step <= 200:
            lr_now = args.lr * (step / 200.0)
        else:
            prog = (step - 200) / max(1, args.steps - 200)
            lr_now = args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        q_cnt = random.choice(q_choices)
        batch = sample_batch(train_seqs, args.batch_size, args.seq_len, q_cnt).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss, stats = model.loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == 1:
            elapsed = time.perf_counter() - t0
            print(
                f"step {step:4d}/{args.steps} | Q={q_cnt:2d} | bits/tok={stats['bits_per_tok']:.3f} "
                f"(sem={stats['sem_bits_per_tok']:.3f}) | savings={stats['savings_pct']:+.1f}% "
                f"| lr={lr_now:.2e} | {elapsed:.1f}s",
                flush=True,
            )

        if step % 1000 == 0 or step == args.steps:
            val_q8 = evaluate_bits_per_token(model, val_seqs, device=device, q_cnt=8)
            print(f"  [VAL Q=8] {val_q8}", flush=True)
            if val_q8["bits_per_tok"] < best_bpt:
                best_bpt = val_q8["bits_per_tok"]
                model.save_checkpoint(
                    args.out_dir / "omni_audio_prior_mimi.pt",
                    extra_meta={"step": step, "val_q8": val_q8},
                )

    # Load best checkpoint & run REAL bit-exact Rust rANS verification on held-out val clips!
    print("\n>>> Running REAL Bit-Exact Rust rANS Validation on Held-Out LibriSpeech Clips...", flush=True)
    best_model = OmniAudioPrior.load_checkpoint(args.out_dir / "omni_audio_prior_mimi.pt", device="cpu")
    import zstandard as zstd
    from omnicodec.codecs.audio import _pack_kbit_tokens

    zcomp = zstd.ZstdCompressor(level=6)
    eval_summary = []
    for q_eval in [4, 8, 12, 16]:
        val_theo = evaluate_bits_per_token(best_model.to(device), val_seqs, device=device, q_cnt=q_eval)
        best_model.to("cpu")

        raw_bytes_sum = 0
        zstd_bytes_sum = 0
        rans_bytes_sum = 0
        dur_sum = 0.0
        enc_ms_sum = 0.0
        dec_ms_sum = 0.0
        exact_ok = True

        for clip in val_seqs[:12]:
            codes_np = clip[:q_eval, :250].numpy().astype(np.int64)
            dur_s = codes_np.shape[1] / 12.5
            packed = _pack_kbit_tokens(codes_np, bits=11)
            z_blob = zcomp.compress(packed)

            ta = time.perf_counter()
            r_blob = best_model.compress_tokens(codes_np)
            enc_ms_sum += (time.perf_counter() - ta) * 1000.0

            tb = time.perf_counter()
            dec_np = best_model.decompress_tokens(r_blob)
            dec_ms_sum += (time.perf_counter() - tb) * 1000.0

            if not np.array_equal(codes_np, dec_np):
                exact_ok = False
                raise RuntimeError(f"rANS roundtrip mismatch at Q={q_eval}!")

            raw_bytes_sum += len(packed)
            zstd_bytes_sum += len(z_blob)
            rans_bytes_sum += len(r_blob)
            dur_sum += dur_s

        row = {
            "q": q_eval,
            "bit_exact": exact_ok,
            "duration_s": round(dur_sum, 2),
            "raw_mimi_kbps": round((raw_bytes_sum * 8 / dur_sum) / 1000.0, 3),
            "mimi_zstd_kbps": round((zstd_bytes_sum * 8 / dur_sum) / 1000.0, 3),
            "mimi_prior_rans_kbps": round((rans_bytes_sum * 8 / dur_sum) / 1000.0, 3),
            "lossless_savings_vs_zstd_pct": round((1.0 - rans_bytes_sum / max(1, zstd_bytes_sum)) * 100.0, 2),
            "lossless_savings_vs_raw_pct": round((1.0 - rans_bytes_sum / max(1, raw_bytes_sum)) * 100.0, 2),
            "ratio_vs_128k_mp3": round(128.0 / ((rans_bytes_sum * 8 / dur_sum) / 1000.0), 1),
            "ratio_vs_wav_24k": round(384.0 / ((rans_bytes_sum * 8 / dur_sum) / 1000.0), 1),
            "realtime_encode_x": round(dur_sum / max(1e-6, enc_ms_sum / 1000.0), 1),
            "realtime_decode_x": round(dur_sum / max(1e-6, dec_ms_sum / 1000.0), 1),
            "theoretical_val": val_theo,
        }
        eval_summary.append(row)
        print(
            f"  Q={q_eval:2d} | EXACT={exact_ok} | raw={row['raw_mimi_kbps']:.2f} kbps | "
            f"zstd={row['mimi_zstd_kbps']:.2f} kbps | Prior+rANS={row['mimi_prior_rans_kbps']:.2f} kbps "
            f"({row['lossless_savings_vs_zstd_pct']:+.1f}% vs Zstd, {row['ratio_vs_128k_mp3']:.0f}x vs MP3, "
            f"{row['ratio_vs_wav_24k']:.0f}x vs WAV) | speed={row['realtime_encode_x']:.0f}x RT enc / "
            f"{row['realtime_decode_x']:.0f}x RT dec",
            flush=True,
        )

    (args.out_dir / "eval_audio_prior.json").write_text(json.dumps(eval_summary, indent=2))
    print(f"\n=== Saved OmniAudioPrior checkpoint + real rANS eval to {args.out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
