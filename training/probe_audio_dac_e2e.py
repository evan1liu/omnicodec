"""30-Minute Controlled Probe: Unfrozen DAC Encoder + Decoder (Codebooks Locked) vs Frozen DAC.

Tests whether gently unfreezing Descript DAC's continuous encoder & decoder under variable-depth
Mid/Side RVQ dropout + multi-scale perceptual stereo loss improves UNSEEN Meta Audiobox Aesthetics
(PQ) and real BiHierAudioPriorV7 `.omni` kbps without RVQ codebook collapse.
"""

from __future__ import annotations

import argparse, json, time
from pathlib import Path

import dac, numpy as np, soundfile as sf, torch, torch.nn.functional as F, torchaudio
from torch.utils.data import DataLoader

from omnicodec.neural.audio_v7_codec import DAC_SR, EDGE_PAD_44K, OUT_SR, OmniAudioV7Codec
from omnicodec.neural.audio_v7_prior import N_BOOKS_CH
from training.audio_v7_data import SEG_44K, AudioV7Dataset, build_or_load_v7_cache
from training.cu_watchdog import BudgetGuard
from training.train_audio_v7 import _PerceptualAudioLoss, _sample_depth_mask
from training.train_image_v5_pulse import _sync_hf_checkpoint

OUT_CKPT = Path("/content/omnicodec/models/omni_audio_v7_dac_e2e.pt")
REPORT_JSON = Path("/workspace/probe_audio_dac_e2e.json")
EVAL_DIR = Path("/workspace/eval_blind_suites_v2/audio")


@torch.no_grad()
def eval_unseen_audiobox(codec: OmniAudioV7Codec, device: torch.device, tag: str) -> dict[str, float]:
    from audiobox_aesthetics.infer import initialize_predictor

    pred = initialize_predictor()
    origs = sorted(EVAL_DIR.glob("*_orig.wav"))
    m_pqs, v_pqs, m_kbps, v_kbps = [], [], [], []
    tmp_p = Path("/tmp/dac_probe_rec.wav")
    for p in origs:
        wav, sr = sf.read(p, always_2d=True)
        wav = wav.T.astype(np.float32)
        blob, meta = codec.encode(wav, sr=sr, quality=16, use_adaptive_ms=True, psycho_jnd=True, use_prior=True, use_flow=False)
        rec, rsr = codec.decode(blob, force_no_flow=True)
        sf.write(tmp_p, np.clip(rec.T, -1.0, 1.0), rsr, subtype="PCM_16")
        pq = float(pred.forward([{"path": str(tmp_p)}])[0]["PQ"])
        if p.name.startswith("music_"):
            m_pqs.append(pq); m_kbps.append(float(meta["kbps"]))
        else:
            v_pqs.append(pq); v_kbps.append(float(meta["kbps"]))
    res = {
        "music_pq": round(float(np.mean(m_pqs)), 4), "music_kbps": round(float(np.mean(m_kbps)), 2),
        "voice_pq": round(float(np.mean(v_pqs)), 4), "voice_kbps": round(float(np.mean(v_kbps)), 2),
        "all_pq": round(float(np.mean(m_pqs + v_pqs)), 4), "all_kbps": round(float(np.mean(m_kbps + v_kbps)), 2),
    }
    print(f"  [{tag}] Music PQ={res['music_pq']:.4f} ({res['music_kbps']:.2f} kbps) | Voice PQ={res['voice_pq']:.4f} ({res['voice_kbps']:.2f} kbps) | All PQ={res['all_pq']:.4f}", flush=True)
    return res


def _forward_dac_var_depth(dac_m: dac.DAC, mono_44k: torch.Tensor, mask_9xT: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward through unfrozen encoder -> locked RVQ (STE) -> variable-depth mask -> unfrozen decoder."""
    z_e = dac_m.encoder(mono_44k)  # [B, 1024, T]
    z_sum = torch.zeros_like(z_e)
    rem = z_e
    commit = mono_44k.new_tensor(0.0)
    t_len = min(z_e.shape[-1], mask_9xT.shape[-1])
    z_e, rem, z_sum, mask_9xT = z_e[..., :t_len], rem[..., :t_len], z_sum[..., :t_len], mask_9xT[..., :t_len]
    for q in range(N_BOOKS_CH):
        qv = dac_m.quantizer.quantizers[q]
        z_q, commit_q, _, _, _ = qv(rem)
        # Straight-through keeps locked codebook exact while sending gradient to encoder!
        z_q_ste = rem + (z_q - rem).detach()
        m_q = mask_9xT[:, q : q + 1, :].float()
        z_sum = z_sum + z_q_ste * m_q
        rem = rem - z_q.detach()
        commit = commit + commit_q.mean()
    wav_rec = dac_m.decoder(z_sum)[..., : mono_44k.shape[-1]]
    return wav_rec, commit / float(N_BOOKS_CH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--max-hours", type=float, default=0.55)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    codec = OmniAudioV7Codec(
        device=device,
        prior_ckpt="/content/omnicodec/models/omni_audio_v7_prior.pt",
        flow_ckpt="/content/omnicodec/models/omni_audio_v7_flow.pt",
    )
    print("\n=== BASELINE: Frozen Stock Descript DAC + BiHierAudioPriorV7 ===", flush=True)
    base_res = eval_unseen_audiobox(codec, device, "frozen_dac")

    # Unfreeze continuous encoder + decoder; lock RVQ quantizer codebooks (zero collapse!)
    dac_m = codec.dac
    for p in dac_m.parameters():
        p.requires_grad_(False)
    train_params = list(dac_m.encoder.parameters()) + list(dac_m.decoder.parameters())
    for p in train_params:
        p.requires_grad_(True)
    print(f">>> Unfrozen DAC encoder+decoder: {sum(p.numel() for p in train_params)/1e6:.2f}M params (RVQ codebooks locked)", flush=True)

    cache_dir, count = build_or_load_v7_cache(device, target_clips=10000)
    ds = AudioV7Dataset(cache_dir, count)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    down_44 = torchaudio.transforms.Resample(OUT_SR, DAC_SR).to(device)
    up_48 = torchaudio.transforms.Resample(DAC_SR, OUT_SR).to(device)
    ploss = _PerceptualAudioLoss(device)
    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    guard = BudgetGuard(max_hours=args.max_hours, name="audio_dac_e2e_probe")

    dac_m.train()
    step, t0, acc = 0, time.perf_counter(), [0.0, 0.0, 0]
    while step < args.steps and not guard.should_stop()[0]:
        for wav48, codes, hw in dl:
            stop_now, reason = guard.should_stop()
            if step >= args.steps or stop_now:
                if stop_now: print(f"  [DAC Probe] stopped cleanly: {reason}", flush=True)
                break
            step += 1
            wav48, hw = wav48.to(device, non_blocking=True), hw.to(device, non_blocking=True)
            w44 = down_44(wav48)[..., :SEG_44K]
            mid, side = 0.5 * (w44[:, 0:1] + w44[:, 1:2]), 0.5 * (w44[:, 0:1] - w44[:, 1:2])
            mask = _sample_depth_mask(w44.shape[0], codes.shape[2], device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                rm, cm = _forward_dac_var_depth(dac_m, mid, mask[:, :N_BOOKS_CH])
                rs, cs = _forward_dac_var_depth(dac_m, side, mask[:, N_BOOKS_CH:])
                lr44 = torch.cat([rm + rs, rm - rs], dim=1).float()
                lr48 = up_48(lr44)[..., : wav48.shape[-1]]
                pl = ploss(lr48, wav48.float(), hw.float())
                loss = pl + 0.35 * (cm + cs)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True); continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(train_params, 1.0); opt.step()
            acc[0] += float(pl.item()); acc[1] += float((cm + cs).item()); acc[2] += 1
            if step % 150 == 0 or step == args.steps:
                print(f"  [DAC Probe {step:4d}/{args.steps}] perc={acc[0]/acc[2]:.4f} commit={acc[1]/acc[2]:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
                acc = [0.0, 0.0, 0]

    dac_m.eval()
    print("\n=== PROBE RESULT: Unfrozen DAC Encoder+Decoder + BiHierAudioPriorV7 ===", flush=True)
    probe_res = eval_unseen_audiobox(codec, device, "unfrozen_dac_probe")
    improved = (probe_res["all_pq"] > base_res["all_pq"] + 0.005) and (probe_res["all_kbps"] <= base_res["all_kbps"] + 0.3)
    if improved:
        torch.save({"steps": step, "base": base_res, "probe": probe_res, "state_dict": dac_m.state_dict()}, OUT_CKPT)
        _sync_hf_checkpoint(OUT_CKPT)
        print(f">>> PROMOTE CANDIDATE SAVED: {OUT_CKPT} (all_pq {base_res['all_pq']} -> {probe_res['all_pq']})", flush=True)
    else:
        print(f">>> PROBE REJECTED (did not strictly beat frozen DAC): base={base_res} vs probe={probe_res}", flush=True)
    REPORT_JSON.write_text(json.dumps({"steps": step, "improved": improved, "base": base_res, "probe": probe_res}, indent=2))


if __name__ == "__main__":
    main()
