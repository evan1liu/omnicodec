"""Blackwell Trainer for OmniAudio-V7 (Stage A: BiHierAudioPriorV7 + Stage B: OmniStereoFlowV7)."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from omnicodec.neural.audio_v7_flow import N_BINS, SR_OUT

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader

from omnicodec.neural.audio_v7_codec import DAC_SR, OUT_SR
from omnicodec.neural.audio_v7_flow import OmniStereoFlowV7
from omnicodec.neural.audio_v7_prior import N_BOOKS_CH, VOCAB_SIZE, BiHierAudioPriorV7
from training.audio_v7_data import SEG_44K, SEG_48K, AudioV7Dataset, build_or_load_v7_cache
from training.cu_watchdog import BudgetGuard

OUT_DIR = Path("/content/omnicodec/models")
STATUS_JSON = Path("/workspace/train_audio_v7_status.json")


def _sample_depth_mask(bsz: int, t_len: int, device: torch.device) -> torch.Tensor:
    m_c = torch.tensor([2, 3, 4, 6, 9, 9], device=device)
    s_c = torch.tensor([0, 1, 2, 4, 6, 9], device=device)
    nq_m = m_c[torch.randint(0, len(m_c), (bsz, 1), device=device)].expand(bsz, t_len)
    nq_s = s_c[torch.randint(0, len(s_c), (bsz, 1), device=device)].expand(bsz, t_len)
    q = torch.arange(N_BOOKS_CH, device=device).view(1, N_BOOKS_CH, 1)
    return torch.cat([q < nq_m.unsqueeze(1), q < nq_s.unsqueeze(1)], dim=1)


def _write_status(stage: str, ep: int, total: int, metrics: dict) -> None:
    STATUS_JSON.write_text(json.dumps({"stage": stage, "epoch": ep, "total_epochs": total, "ts": time.time(), **metrics}, indent=2))


def train_stage_a_prior(ds: AudioV7Dataset, device: torch.device, epochs: int = 55, batch_size: int = 64, max_hours: float = 3.5) -> Path:
    print(f"\n=== STAGE A: BiHierAudioPriorV7 (N={len(ds)}, epochs={epochs}, bs={batch_size}) ===", flush=True)
    cfg = {"d_model": 384, "n_layers": 6, "n_heads": 6}
    model = BiHierAudioPriorV7(**cfg).to(device)
    ckpt_p = OUT_DIR / "omni_audio_v7_prior.pt"
    start_ep, best_bits = 0, 10.0
    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        start_ep, best_bits = int(ck.get("epoch", 0)), float(ck.get("best_bits", 10.0))

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - start_ep), eta_min=2e-5)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    guard = BudgetGuard(max_hours=max_hours, name="audio_v7_prior")

    for ep in range(start_ep + 1, epochs + 1):
        stop, reason = guard.should_stop()
        if stop:
            print(f">>> Stage A stopped cleanly: {reason}", flush=True)
            break
        model.train()
        t0, tot_bits, n_it = time.perf_counter(), 0.0, 0
        for _, codes, _ in dl:
            codes = codes.to(device, non_blocking=True)
            mask = _sample_depth_mask(codes.shape[0], codes.shape[2], device)
            codes_in = torch.where(mask, codes, torch.full_like(codes, VOCAB_SIZE))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, bits = model.training_loss(codes_in, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_bits += bits
            n_it += 1
        sched.step()
        ab = tot_bits / max(n_it, 1)
        k95, k99 = ab * 14.0 * 86.1328 / 1000.0, ab * 18.0 * 86.1328 / 1000.0
        print(f"  [Prior Ep {ep:02d}/{epochs}] bits/sym={ab:.3f}/10.0 | M9S5={k95:.2f}kbps | M9S9={k99:.2f}kbps | {time.perf_counter()-t0:.1f}s", flush=True)
        _write_status("prior", ep, epochs, {"bits_per_sym": ab, "est_kbps_9_5": k95, "est_kbps_9_9": k99})
        if ab < best_bits or ep % 5 == 0 or ep == epochs:
            best_bits = min(best_bits, ab)
            torch.save({"cfg": cfg, "state_dict": model.state_dict(), "epoch": ep, "best_bits": best_bits}, ckpt_p)
    return ckpt_p


class _PerceptualAudioLoss(torch.nn.Module):
    """Multi-res STFT + Mel-128 + Vocal (200-4k) + Air (12-22k) + Stereo Pan + Click-Suppression loss."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(OUT_SR, n_fft=2048, hop_length=512, n_mels=128).to(device)
        self.wins = {n: torch.hann_window(n, device=device) for n in (512, 1024, 2048)}

    def forward(self, pred: torch.Tensor, tgt: torch.Tensor, hw: torch.Tensor) -> torch.Tensor:
        loss = pred.new_tensor(0.0)
        p_ms = torch.stack([0.5 * (pred[:, 0] + pred[:, 1]), 0.5 * (pred[:, 0] - pred[:, 1])], dim=1)
        t_ms = torch.stack([0.5 * (tgt[:, 0] + tgt[:, 1]), 0.5 * (tgt[:, 0] - tgt[:, 1])], dim=1)
        for n_fft, win in self.wins.items():
            ps = torch.stft(p_ms.reshape(-1, pred.shape[-1]), n_fft, n_fft // 4, window=win, return_complex=True).abs()
            ts = torch.stft(t_ms.reshape(-1, tgt.shape[-1]), n_fft, n_fft // 4, window=win, return_complex=True).abs()
            loss = loss + 0.35 * ((ps - ts).abs().mean() / (ts.mean() + 1e-4) + (torch.log(ps + 1e-5) - torch.log(ts + 1e-5)).abs().mean())
            if n_fft == 2048:
                loss = loss + 0.45 * (torch.log(ps[:, 9:172] + 1e-5) - torch.log(ts[:, 9:172] + 1e-5)).abs().mean()
                loss = loss + 0.65 * (torch.log(ps[:, 340:940] + 1e-5) - torch.log(ts[:, 340:940] + 1e-5)).abs().mean()
                # Anti-hiss ceiling: strongly penalize excess >8kHz energy above ground truth (kills +5..12dB hiss!)
                loss = loss + 0.80 * F.relu(torch.log(ps[:, 340:940] + 1e-5) - torch.log(ts[:, 340:940] + 1e-5) - 0.15).mean()
        mp, mt = torch.log(self.mel(pred.float()).clamp(min=1e-6)), torch.log(self.mel(tgt.float()).clamp(min=1e-6))
        loss = loss + 0.85 * ((mp - mt).abs().mean(dim=(1, 2, 3)) * hw).mean()
        # Symmetric anti-click ceiling: penalize any sample-to-sample jump taller than ground truth
        dp, dt = (pred[:, :, 1:] - pred[:, :, :-1]).abs(), (tgt[:, :, 1:] - tgt[:, :, :-1]).abs()
        loss = loss + 3.0 * F.relu(dp - dt * 1.05 - 0.004).mean() + 0.8 * (dp.amax(dim=-1) - dt.amax(dim=-1)).abs().mean()
        return loss + 0.5 * (pred.pow(2).mean(dim=2).sqrt() - tgt.pow(2).mean(dim=2).sqrt()).abs().mean()


@torch.no_grad()
def _dac_decode_batch_48k(dac_m, up_48, codes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    b = codes.shape[0]
    c_ms = torch.cat([codes[:, :N_BOOKS_CH], codes[:, N_BOOKS_CH:]], dim=0)
    m_ms = torch.cat([mask[:, :N_BOOKS_CH], mask[:, N_BOOKS_CH:]], dim=0)
    z_sum = None
    for q in range(N_BOOKS_CH):
        zq = dac_m.quantizer.quantizers[q].out_proj(dac_m.quantizer.quantizers[q].decode_code(c_ms[:, q].clamp(0, VOCAB_SIZE - 1)))
        zq = zq * m_ms[:, q : q + 1].float()
        z_sum = zq if z_sum is None else (z_sum + zq)
    w44 = dac_m.decode(z_sum)[:, 0, :SEG_44K]
    # Zero-mute any nq==0 frames so DAC's non-zero biases never leak +46dB noise into mono/silent channels!
    act_f = m_ms[:, 0:1, :].float()
    gate44 = F.interpolate(act_f, size=SEG_44K, mode="linear", align_corners=False)[:, 0]
    w44 = w44 * gate44
    lr48 = up_48(torch.stack([w44[:b] + w44[b:], w44[:b] - w44[b:]], dim=1))
    return F.pad(lr48, (0, max(0, SEG_48K - lr48.shape[-1])), mode="replicate")[..., :SEG_48K]


def _sync_hf(path: Path, repo_id: str = "evan1liu/omnicodec-weights") -> None:
    try:
        tok = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
        if not tok or not path.exists():
            return
        from huggingface_hub import HfApi

        HfApi(token=tok).upload_file(path_or_fileobj=str(path), path_in_repo=path.name, repo_id=repo_id, repo_type="model", commit_message=f"Auto-backup {path.name}")
        print(f"    >>> Backed up {path.name} ({path.stat().st_size/1e6:.1f} MB) -> HF {repo_id}", flush=True)
    except Exception as exc:
        print(f"    >>> HF backup skipped ({exc})", flush=True)


def train_stage_b_flow(
    ds: AudioV7Dataset,
    device: torch.device,
    epochs: int = 65,
    batch_size: int = 16,
    max_hours: float = 8.5,
    lr: float = 2.5e-4,
    init_ckpt: Path | None = None,
    out_ckpt: Path | None = None,
    rollout_w: float = 0.0,
) -> Path:
    import dac

    print(f"\n=== STAGE B: OmniStereoFlowV7 (N={len(ds)}, epochs={epochs}, bs={batch_size}, lr={lr}, rollout_w={rollout_w}) ===", flush=True)
    dac_m = dac.DAC.load(dac.utils.download(model_type="44khz")).to(device).eval()
    for p in dac_m.parameters():
        p.requires_grad_(False)
    up_48 = torchaudio.transforms.Resample(DAC_SR, OUT_SR).to(device)

    cfg = {"base_ch": 64, "sigma_max": 0.045}
    model = OmniStereoFlowV7(**cfg).to(device)
    ckpt_p = out_ckpt or (OUT_DIR / "omni_audio_v7_flow.pt")
    start_ep, best_l = 0, 1e9
    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        start_ep, best_l = int(ck.get("epoch", 0)), float(ck.get("best_loss", 1e9))
        print(f">>> Resuming Stage B Flow cleanly from epoch {start_ep}", flush=True)
    elif init_ckpt is not None and init_ckpt.exists():
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print(f">>> Initialized Stage-2B Flow from {init_ckpt} (ep={ck.get('epoch')})", flush=True)

    ploss = _PerceptualAudioLoss(device)
    freqs = torch.linspace(0.0, SR_OUT * 0.5, N_BINS, device=device)
    taper = (0.5 * (1.0 + torch.cos(math.pi * ((freqs - 5500.0) / 1000.0).clamp(0.0, 1.0)))).view(1, 1, N_BINS, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - start_ep), eta_min=1e-5)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    guard = BudgetGuard(max_hours=max_hours, name="audio_v7_flow")

    for ep in range(start_ep + 1, epochs + 1):
        stop, reason = guard.should_stop()
        if stop:
            print(f">>> Stage B stopped cleanly: {reason}", flush=True)
            break
        model.train()
        t0, tl, trf, tp, ni = time.perf_counter(), 0.0, 0.0, 0.0, 0
        for wav48, codes, hw in dl:
            wav48, codes, hw = wav48.to(device, non_blocking=True), codes.to(device, non_blocking=True), hw.to(device, non_blocking=True)
            mask = _sample_depth_mask(codes.shape[0], codes.shape[2], device)
            y_wav = _dac_decode_batch_48k(dac_m, up_48, codes, mask)
            x1, y_sp = model.wav_to_ms_spec(wav48), model.wav_to_ms_spec(y_wav)
            gate = model.silence_gate(y_sp)
            bsz = x1.shape[0]
            x0 = y_sp + (model.sigma_max * gate * (torch.rand(bsz, 1, 1, 1, device=device) < 0.5).float()) * torch.randn_like(y_sp)
            t = torch.rand(bsz, device=device) * 0.95
            tv = t.view(bsz, 1, 1, 1)
            x_t, v_tgt = (1.0 - tv) * x0 + tv * x1, x1 - x0

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = model.predict_velocity(x_t, y_sp, t) * gate
                # Phase-coherent 0-6 kHz flow loss + symmetric magnitude matching on 6-24 kHz (zero bias, zero hiss!)
                x_hat = x_t.float() + (1.0 - tv) * v_pred.float()
                rf_lo = F.l1_loss(v_pred[:, :, :256].float(), v_tgt[:, :, :256].float())
                mag_p = torch.sqrt(x_hat[:, 0::2, 256:] ** 2 + x_hat[:, 1::2, 256:] ** 2 + 1e-8)
                mag_t = torch.sqrt(x1.float()[:, 0::2, 256:] ** 2 + x1.float()[:, 1::2, 256:] ** 2 + 1e-8)
                rf_hi = F.l1_loss(mag_p, mag_t) + 1.0 * F.relu(mag_p - mag_t * 1.10).mean()
                rf_l = rf_lo + rf_hi
                pred_w = model.ms_spec_to_wav(x_hat, SEG_48K)
                perc_l = ploss(pred_w, wav48.float(), hw.float())
                loss = rf_lo * 3.0 + rf_hi * 2.5 + perc_l
                if rollout_w > 0.0:
                    # Exact inference-matched 2-step band-limited (0-6 kHz) rollout loss!
                    xr = y_sp.float()
                    for st in (0.0, 0.5):
                        vr = model.predict_velocity(xr, y_sp, torch.full((bsz,), st, device=device))
                        xr = xr + 0.175 * vr.float() * gate * taper
                    roll_w = model.ms_spec_to_wav(xr, SEG_48K)
                    loss = loss + rollout_w * ploss(roll_w, wav48.float(), hw.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += float(loss.item())
            trf += float(rf_l.item())
            tp += float(perc_l.item())
            ni += 1
        sched.step()
        al, arf, ap = tl / max(ni, 1), trf / max(ni, 1), tp / max(ni, 1)
        print(f"  [Flow Ep {ep:02d}/{epochs}] total={al:.4f} rf={arf:.4f} perc={ap:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
        _write_status("flow", ep, epochs, {"total": al, "rf": arf, "perc": ap})
        if al < best_l or ep % 2 == 0 or ep == epochs:
            is_best = al < best_l
            best_l = min(best_l, al)
            payload = {"cfg": cfg, "state_dict": model.state_dict(), "epoch": ep, "best_loss": best_l}
            torch.save(payload, ckpt_p)
            if is_best:
                torch.save(payload, ckpt_p.with_suffix(".best.pt"))
            if is_best or ep % 5 == 0 or ep == epochs:
                _sync_hf(ckpt_p)
    return ckpt_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=10000)
    ap.add_argument("--prior-epochs", type=int, default=55)
    ap.add_argument("--flow-epochs", type=int, default=65)
    ap.add_argument("--flow-batch-size", type=int, default=32)
    ap.add_argument("--flow-lr", type=float, default=2.5e-4)
    ap.add_argument("--flow-rollout-w", type=float, default=0.0)
    ap.add_argument("--init-flow", type=Path, default=None)
    ap.add_argument("--out-flow", type=Path, default=None)
    ap.add_argument("--max-hours", type=float, default=8.5)
    ap.add_argument("--stage", choices=["all", "cache", "prior", "flow"], default="all")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cache_dir, count = build_or_load_v7_cache(device, target_clips=args.clips)
    if args.stage == "cache":
        return
    ds = AudioV7Dataset(cache_dir, count)
    if args.stage in ("all", "prior"):
        train_stage_a_prior(ds, device, epochs=args.prior_epochs)
    if args.stage in ("all", "flow"):
        train_stage_b_flow(
            ds, device, epochs=args.flow_epochs, batch_size=args.flow_batch_size, max_hours=args.max_hours,
            lr=args.flow_lr, init_ckpt=args.init_flow, out_ckpt=args.out_flow, rollout_w=args.flow_rollout_w,
        )
    print("\n>>> OmniAudio-V7 TRAINING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
