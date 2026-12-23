"""Bet A: VRVQ-Style Learned Frame-Adaptive M/S VBR Router (`OmniAudioV7VBRRouter`) + GPU Audio Bench."""

from __future__ import annotations
import argparse, gc, json, math, shutil, struct, subprocess, tempfile
from pathlib import Path
from typing import Any
import numpy as np, soundfile as sf, torch, torch.nn as nn, torch.nn.functional as F, torchaudio
from torch.utils.data import DataLoader, Dataset
from benchmarks.human_judges_2026 import AudioboxAestheticsJudge
from benchmarks.standard_rd_benchmarks import bd_rate_pchip, compute_audio_pair_metrics, compute_frechet_distance, encode_decode_opus, encode_decode_raw_dac_stereo, to_stereo_48k
from omnicodec.neural.audio_v7_codec import DAC_HOP, DAC_SR, EDGE_PAD_44K, MAGIC_V7, OUT_SR, OmniAudioV7Codec, _resample_audio
from omnicodec.neural.audio_v7_prior import N_BOOKS_CH
from training.audio_v7_data import SEG_44K, SEG_48K, _decode_bytes_48k, _unpack_hf_audio
from training.cu_watchdog import _seed_all

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks" / "results_standard_2026" / "audio_v7_vbr_flowdec.json"
OUT_CKPT = REPO_ROOT / "models" / "omni_audio_v7_vbr_router.pt"
EVAL_CACHE, TRAIN_CACHE = Path("/workspace/data/audio_eval30_stereo"), Path("/workspace/data/audio_vbr_train_cache")


class _ConvNeXt1DFiLM(nn.Module):
    def __init__(self, dim: int = 128, cdim: int = 64) -> None:
        super().__init__()
        self.dw, self.norm, self.film = nn.Conv1d(dim, dim, 7, padding=3, groups=dim), nn.LayerNorm(dim), nn.Linear(cdim, dim * 2)
        self.pw1, self.pw2 = nn.Linear(dim, dim * 2), nn.Linear(dim * 2, dim)
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x).transpose(1, 2)); sc, sh = self.film(cond).chunk(2, dim=-1)
        return x + self.pw2(F.gelu(self.pw1(h * (1.0 + sc.unsqueeze(1)) + sh.unsqueeze(1)))).transpose(1, 2)


class OmniAudioV7VBRRouter(nn.Module):
    """~0.52M-param VRVQ-style frame-adaptive Mid/Side RVQ depth router over frozen DAC latents."""
    def __init__(self, latent_dim: int = 1024, hidden_dim: int = 128, n_blocks: int = 3) -> None:
        super().__init__()
        self.proj_m, self.proj_s = nn.Conv1d(latent_dim, hidden_dim // 2, 1), nn.Conv1d(latent_dim, hidden_dim // 2, 1)
        self.proj_ac, self.in_fuse = nn.Conv1d(6, hidden_dim, 3, padding=1), nn.Conv1d(hidden_dim * 2, hidden_dim, 1)
        self.rate_mlp = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.blocks = nn.ModuleList([_ConvNeXt1DFiLM(hidden_dim, 64) for _ in range(n_blocks)])
        self.out_norm, self.head = nn.GroupNorm(8, hidden_dim), nn.Conv1d(hidden_dim, 2, 1)
        nn.init.zeros_(self.head.weight)
        with torch.no_grad(): self.head.bias.copy_(torch.tensor([0.35, -0.55]))

    @staticmethod
    def acoustic_features(m44: torch.Tensor, s44: torch.Tensor, t_f: int) -> torch.Tensor:
        pl = t_f * DAC_HOP
        if m44.shape[-1] < pl: m44, s44 = F.pad(m44, (0, pl - m44.shape[-1])), F.pad(s44, (0, pl - s44.shape[-1]))
        mf, sfw = m44[:, :pl].reshape(m44.shape[0], t_f, DAC_HOP), s44[:, :pl].reshape(s44.shape[0], t_f, DAC_HOP)
        mr, sr = torch.sqrt(mf.pow(2).mean(-1) + 1e-10), torch.sqrt(sfw.pow(2).mean(-1) + 1e-10)
        mdb, sdb = (20.0 * torch.log10(mr) + 60.0) / 60.0, (20.0 * torch.log10(sr) + 60.0) / 60.0
        rel = ((20.0 * torch.log10(sr + 1e-9) - 20.0 * torch.log10(mr + 1e-9)) + 30.0) / 30.0
        mhf = torch.sqrt((mf[:, :, 1:] - mf[:, :, :-1]).pow(2).mean(-1) + 1e-10) / (mr + 1e-5)
        return torch.stack([mdb, sdb, rel.clamp(-1.5, 1.5), mhf.clamp(0.0, 2.0), F.pad((mdb[:, 1:] - mdb[:, :-1]).abs(), (1, 0)).clamp(0.0, 1.5), sfw.abs().amax(-1)], 1)

    def forward(self, zm: torch.Tensor, zs: torch.Tensor, ac: torch.Tensor, rl: torch.Tensor, temp: float = 3.2) -> dict[str, torch.Tensor]:
        h = self.in_fuse(torch.cat([F.gelu(self.proj_m(zm)), F.gelu(self.proj_s(zs)), F.gelu(self.proj_ac(ac))], 1)); cond = self.rate_mlp(rl.view(-1, 1).float())
        for blk in self.blocks: h = blk(h, cond)
        raw, rb = self.head(F.silu(self.out_norm(h))), (rl.view(-1, 1, 1).float() - 0.5) * 3.0
        mid_act, side_ok = (ac[:, 0:1] > 0.10).float(), ((ac[:, 1:2] >= 0.30) & (ac[:, 2:3] >= 0.133)).float()
        dm = torch.where(mid_act > 0.5, 2.0 + 7.0 * torch.sigmoid(raw[:, 0:1] + rb), 9.0 * torch.sigmoid(raw[:, 0:1] + rb))
        ds = 9.0 * torch.sigmoid(raw[:, 1:2] + rb) * side_ok
        qi = torch.arange(N_BOOKS_CH, device=zm.device, dtype=zm.dtype).view(1, N_BOOKS_CH, 1)
        sm, ss = torch.sigmoid(temp * (dm - (qi + 0.5))), torch.sigmoid(temp * (ds - (qi + 0.5)))
        nm, ns = torch.round(dm).clamp(0, N_BOOKS_CH), torch.round(ds).clamp(0, N_BOOKS_CH)
        return {"d_m": dm[:, 0], "d_s": ds[:, 0], "nq_m": nm[:, 0].long(), "nq_s": ns[:, 0].long(), "soft_mask": torch.cat([sm, ss], 1), "ste_mask": torch.cat([(nm > qi).float() + sm - sm.detach(), (ns > qi).float() + ss - ss.detach()], 1)}

    @torch.no_grad()
    def predict_depths(self, codec: OmniAudioV7Codec, mid44: torch.Tensor, side44: torch.Tensor, rl: float) -> tuple[np.ndarray, np.ndarray]:
        self.eval(); dev = next(self.parameters()).device
        def _ez(x: torch.Tensor) -> torch.Tensor:
            xp = F.pad(x.unsqueeze(0).cpu().float(), (EDGE_PAD_44K, EDGE_PAD_44K), mode="replicate")
            if (rem := xp.shape[-1] % DAC_HOP): xp = F.pad(xp, (0, DAC_HOP - rem), mode="replicate")
            return codec.dac.encoder(xp.to(dev))
        zm, zs = _ez(mid44), _ez(side44)
        mp, sp = F.pad(mid44.unsqueeze(0).float(), (EDGE_PAD_44K, EDGE_PAD_44K), mode="replicate")[0, 0].unsqueeze(0).to(dev), F.pad(side44.unsqueeze(0).float(), (EDGE_PAD_44K, EDGE_PAD_44K), mode="replicate")[0, 0].unsqueeze(0).to(dev)
        ac = self.acoustic_features(mp, sp, int(zm.shape[-1])); o = self.forward(zm, zs, ac, torch.tensor([float(rl)], device=dev), temp=5.0)
        nqm, nqs = o["nq_m"][0].cpu().numpy().astype(np.uint8), o["nq_s"][0].cpu().numpy().astype(np.uint8)
        a_np = ac[0].cpu().numpy()
        nqm = np.where(a_np[0] > 0.10, np.maximum(nqm, 2), nqm).astype(np.uint8)
        nqs = np.where((a_np[1] >= 0.30) & (a_np[2] >= 0.133), nqs, 0).astype(np.uint8)
        return nqm, nqs


def _load_or_build_eval30() -> list[dict[str, Any]]:
    from datasets import Audio as HFAudio, load_dataset
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
    EVAL_CACHE.mkdir(parents=True, exist_ok=True); mp = EVAL_CACHE / "manifest_30.json"
    if mp.exists() and len(m := json.loads(mp.read_text())) == 30: return [{**x, "wav": to_stereo_48k(*sf.read(EVAL_CACHE / x["file"], dtype="float32"))} for x in m]
    hfs, items = HfFileSystem(), []
    try:
        ds = load_dataset("danjacobellis/musdb18HQ", split="validation", streaming=True)
        try: ds = ds.cast_column("audio", HFAudio(decode=False))
        except Exception: pass
        for ex in ds:
            if len(items) >= 12: break
            au = ex.get("audio")
            st = _decode_bytes_48k(hfs.open(au["path"], "rb").read()) if (isinstance(au, dict) and str(au.get("path", "")).startswith("hf://") and not au.get("bytes")) else (to_stereo_48k(*u, max_sec=40.0) if (u := _unpack_hf_audio(au)) else None)
            if st is None or st.shape[1] < 480000: continue
            s0 = min(480000, st.shape[1] - 384000); seg = st[:, s0 : s0 + 384000]
            if float(np.sqrt(np.mean((0.5 * (seg[0] - seg[1])) ** 2))) < 5e-3: continue
            fn = f"music_{len(items)+1:02d}.wav"; sf.write(EVAL_CACHE / fn, seg.T, 48000, subtype="PCM_16"); items.append({"id": fn[:-4], "category": "music", "file": fn})
    except Exception as exc: print(f"  [musdb warn] {exc}", flush=True)
    evs = sorted(f for f in HfApi().list_repo_files("evan1liu/omnicodec-datasets", repo_type="dataset") if f.startswith("eval_stocks/audio/"))
    for rf in [f for f in evs if "music_genres_eval" in f]:
        if len([x for x in items if x["category"] == "music"]) >= 12: break
        seg = to_stereo_48k(*sf.read(hf_hub_download("evan1liu/omnicodec-datasets", rf, repo_type="dataset"), dtype="float32"))
        fn = f"music_{len([x for x in items if x['category']=='music'])+1:02d}.wav"; sf.write(EVAL_CACHE / fn, seg.T, 48000, subtype="PCM_16"); items.append({"id": fn[:-4], "category": "music", "file": fn})
    for cat, pat, lim in [("speech", "librispeech_test_clean", 10), ("ambient", "esc50_fold5_sfx", 8)]:
        for i, rf in enumerate([f for f in evs if pat in f][:lim], 1):
            seg = to_stereo_48k(*sf.read(hf_hub_download("evan1liu/omnicodec-datasets", rf, repo_type="dataset"), dtype="float32"))
            fn = f"{cat}_{i:02d}.wav"; sf.write(EVAL_CACHE / fn, seg.T, 48000, subtype="PCM_16"); items.append({"id": fn[:-4], "category": cat, "file": fn})
    mp.write_text(json.dumps(items, indent=2)); return [{**x, "wav": to_stereo_48k(*sf.read(EVAL_CACHE / x["file"], dtype="float32"))} for x in items]


def _load_or_build_train(target: int = 1200) -> np.ndarray:
    from datasets import Audio as HFAudio, load_dataset
    from huggingface_hub import HfFileSystem
    TRAIN_CACHE.mkdir(parents=True, exist_ok=True); np_p = TRAIN_CACHE / f"wav48_n{target}.npy"
    if np_p.exists() and len(a := np.load(np_p)) >= min(target, 600): return a
    hfs, buf = HfFileSystem(), []
    for tag, repo, cfg, sp, frac in [("musdb18", "danjacobellis/musdb18HQ", None, "train", 0.40), ("jamendo", "amaai-lab/JamendoMaxCaps", None, "train", 0.25), ("libri", "openslr/librispeech_asr", "clean", "train.100", 0.20), ("esc50", "ashraq/esc50", None, "train", 0.15)]:
        goal, got = max(64, int(round(target * frac))), 0
        try:
            ds = load_dataset(repo, cfg, split=sp, streaming=True) if cfg else load_dataset(repo, split=sp, streaming=True)
            try: ds = ds.cast_column("audio", HFAudio(decode=False))
            except Exception: pass
            for ex in ds:
                if got >= goal or len(buf) >= target: break
                if tag == "esc50" and int(ex.get("fold", 0)) == 5: continue
                au = ex.get("audio")
                st = _decode_bytes_48k(hfs.open(au["path"], "rb").read()) if (isinstance(au, dict) and str(au.get("path", "")).startswith("hf://") and not au.get("bytes")) else (to_stereo_48k(*u, max_sec=60.0) if (u := _unpack_hf_audio(au)) else None)
                if st is None or st.shape[1] < OUT_SR * 2: continue
                ns = min(8, max(1, st.shape[1] // SEG_48K))
                for k in range(ns):
                    if got >= goal or len(buf) >= target: break
                    s0 = int(round(k * max(0, st.shape[1] - SEG_48K) / max(1, ns - 1))) if ns > 1 else 0; seg = st[:, s0 : s0 + SEG_48K]
                    if seg.shape[1] < SEG_48K: seg = np.pad(seg, ((0, 0), (0, SEG_48K - seg.shape[1])), mode="edge")
                    buf.append(np.clip(np.round(seg * 32767.0), -32768, 32767).astype(np.int16)); got += 1
        except Exception as exc: print(f"  [train warn] {tag}: {exc}", flush=True)
    arr = np.stack(buf, 0); np.save(np_p, arr); return arr


def train_router(codec: OmniAudioV7Codec, wavs: np.ndarray, dev: torch.device, epochs: int = 12, bs: int = 8, lr: float = 5e-4) -> OmniAudioV7VBRRouter:
    _seed_all(42); router = OmniAudioV7VBRRouter().to(dev)
    vram_gb = (torch.cuda.get_device_properties(dev).total_memory / (1 << 30)) if dev.type == "cuda" else 24.0
    amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8) else torch.float16
    ga = 4 if vram_gb < 20.0 else 1; bs_m = max(1, bs // ga); seg_tr = (DAC_SR // DAC_HOP) * DAC_HOP if vram_gb < 20.0 else SEG_44K
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dt == torch.float16))
    bb = torch.tensor([5.2, 6.2, 7.0, 7.6, 8.0, 8.3, 8.6, 8.9, 9.1, 4.8, 5.8, 6.6, 7.3, 7.8, 8.2, 8.5, 8.8, 9.0], device=dev).view(1, 18, 1)
    d44, mel, wins = torchaudio.transforms.Resample(OUT_SR, DAC_SR).to(dev), torchaudio.transforms.MelSpectrogram(DAC_SR, n_fft=2048, hop_length=512, n_mels=128).to(dev), {n: torch.hann_window(n, device=dev) for n in (512, 1024, 2048)}
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-4)
    class _DS(Dataset):
        def __len__(self): return len(wavs)
        def __getitem__(self, i): return torch.from_numpy(wavs[i].astype(np.float32) * (1.0 / 32767.0))
    dl = DataLoader(_DS(), batch_size=bs_m, shuffle=True, num_workers=2, drop_last=True); sched, dac_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * (len(dl) // ga)), eta_min=2e-5), codec.dac.eval()
    for ep in range(1, epochs + 1):
        router.train(); tl = td = tr = 0.0; ni = 0; opt.zero_grad(set_to_none=True)
        for step_i, w48 in enumerate(dl, 1):
            w48 = w48.to(dev, non_blocking=True); b = w48.shape[0]
            with torch.no_grad():
                w44 = d44(w48)[..., :SEG_44K]; w44 = F.pad(w44, (0, SEG_44K - w44.shape[-1]), mode="replicate") if w44.shape[-1] < SEG_44K else w44
                if seg_tr < w44.shape[-1]: s0 = int(torch.randint(0, w44.shape[-1] - seg_tr + 1, (1,)).item()); w44 = w44[..., s0 : s0 + seg_tr]
                m44, s44 = 0.5 * (w44[:, 0] + w44[:, 1]), 0.5 * (w44[:, 0] - w44[:, 1])
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(dev.type == "cuda")):
                    ze = dac_m.encoder(torch.cat([m44.unsqueeze(1), s44.unsqueeze(1)], 0)); _, codes, _, _, _ = dac_m.quantizer(ze)
                    zqs = torch.stack([dac_m.quantizer.quantizers[q].out_proj(dac_m.quantizer.quantizers[q].decode_code(codes[:, q])) for q in range(N_BOOKS_CH)], 1)
                ac = router.acoustic_features(m44, s44, ze.shape[-1])
            rl = torch.rand(b, device=dev) * 0.93 + 0.05; lam = torch.exp(math.log(0.11) * (1.0 - rl) + math.log(0.005) * rl); t_ep = 2.5 + 2.5 * (ep - 1) / max(1, epochs - 1)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(dev.type == "cuda")):
                o = router(ze[:b].float(), ze[b:].float(), ac, rl, temp=t_ep); sm_ms = torch.cat([o["ste_mask"][:, :9], o["ste_mask"][:, 9:]], 0).unsqueeze(2)
                dec = dac_m.decode((zqs * sm_ms).sum(1))[:, 0, :seg_tr] * F.interpolate(sm_ms[:, 0], size=seg_tr, mode="linear", align_corners=False)[:, 0]
                dlr = torch.stack([dec[:b] + dec[b:], dec[:b] - dec[b:]], 1)
            with torch.amp.autocast("cuda", enabled=False):
                pms, tms = torch.stack([0.5 * (dlr[:, 0] + dlr[:, 1]), 0.5 * (dlr[:, 0] - dlr[:, 1])], 1).float(), torch.stack([m44, s44], 1).float()
                dl_v = 0.65 * (torch.log(mel(dlr.float()).clamp(1e-6)) - torch.log(mel(w44.float()).clamp(1e-6))).abs().mean() + 0.30 * (dlr.float() - w44.float()).abs().mean() + 0.35 * (pms[:, 1] - tms[:, 1]).abs().mean()
                for nf, win in wins.items():
                    ps, ts = torch.stft(pms.reshape(-1, seg_tr), nf, nf // 4, window=win, return_complex=True).abs(), torch.stft(tms.reshape(-1, seg_tr), nf, nf // 4, window=win, return_complex=True).abs()
                    pl, tl_s = torch.stft(dlr.float().reshape(-1, seg_tr), nf, nf // 4, window=win, return_complex=True).abs(), torch.stft(w44.float().reshape(-1, seg_tr), nf, nf // 4, window=win, return_complex=True).abs()
                    dl_v = dl_v + 0.25 * ((ps - ts).abs().mean() / (ts.mean() + 1e-4)) + 0.35 * (torch.log(ps + 1e-5) - torch.log(ts + 1e-5)).abs().mean() + 0.60 * (torch.log(pl + 1e-5) - torch.log(tl_s + 1e-5)).abs().mean()
                ekbps = (o["soft_mask"].float() * bb).sum(1).mean(1) * (DAC_SR / DAC_HOP / 1000.0); loss = (dl_v + (lam * ekbps).mean()) / float(ga)
            scaler.scale(loss).backward(); tl += float(loss.item()) * ga; td += float(dl_v.item()); tr += float(ekbps.mean().item()); ni += 1
            if step_i % ga == 0: scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        print(f"  [VBR Ep {ep:02d}/{epochs}] loss={tl/ni:.4f} dist={td/ni:.4f} est_kbps={tr/ni:.2f}", flush=True)
    return router.eval()


def _enc_v7_depths(codec: OmniAudioV7Codec, w: np.ndarray, nqm: np.ndarray, nqs: np.ndarray) -> tuple[bytes, np.ndarray]:
    x44 = _resample_audio(torch.from_numpy(w), OUT_SR, DAC_SR)
    c18 = torch.cat([codec._encode_mono_padded(0.5 * (x44[0:1] + x44[1:2])), codec._encode_mono_padded(0.5 * (x44[0:1] - x44[1:2]))], 0).numpy().astype(np.int64)
    body = codec.prior.compress_codes(c18, nqm[: c18.shape[1]].astype(np.uint8), nqs[: c18.shape[1]].astype(np.uint8), codec.device)
    pl = struct.pack("<4sBIII", MAGIC_V7, 3, w.shape[1], x44.shape[1], len(body)) + body; return pl, codec.decode(pl)[0]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--train-clips", type=int, default=1200); ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--resume-router", type=str, default=""); a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    md = REPO_ROOT / "models"; md.mkdir(parents=True, exist_ok=True); from huggingface_hub import hf_hub_download
    for fn in ("omni_audio_v7_prior.pt", "omni_audio_v7_flow.pt"):
        if not (md / fn).exists(): hf_hub_download("evan1liu/omnicodec-weights", fn, repo_type="model", local_dir=str(md))
    codec = OmniAudioV7Codec(device=dev, prior_ckpt=md / "omni_audio_v7_prior.pt", flow_ckpt=md / "omni_audio_v7_flow.pt")
    if a.resume_router and Path(a.resume_router).exists():
        router = OmniAudioV7VBRRouter().to(dev); router.load_state_dict(torch.load(a.resume_router, map_location=dev, weights_only=True)); router.eval()
    else:
        wavs_tr = _load_or_build_train(a.train_clips); router = train_router(codec, wavs_tr, dev, epochs=a.epochs); del wavs_tr; gc.collect(); torch.cuda.empty_cache()
        torch.save({k: v.cpu() for k, v in router.state_dict().items()}, "/tmp/vbr_router_raw.pt")
    clips, ab = _load_or_build_eval30(), AudioboxAestheticsJudge(device=dev); clap_m = clap_p = None
    for repo in ("laion/larger_clap_music_and_speech", "laion/clap-htsat-unfused"):
        try:
            from transformers import ClapModel, ClapProcessor
            clap_p, clap_m = ClapProcessor.from_pretrained(repo), ClapModel.from_pretrained(repo).to(dev).eval(); break
        except Exception: pass
    def _clap_embs(ws: list[np.ndarray]) -> np.ndarray | None:
        if clap_m is None or clap_p is None: return None
        embs = []
        with torch.no_grad():
            for w in ws:
                mono = 0.5 * (w[0] + w[1])
                try: inp = clap_p(audio=mono, sampling_rate=48000, return_tensors="pt")
                except TypeError: inp = clap_p(audios=mono, sampling_rate=48000, return_tensors="pt")
                f = clap_m.get_audio_features(**{k: v.to(dev) for k, v in inp.items()})
                t = f.pooler_output if hasattr(f, "pooler_output") else (f if isinstance(f, torch.Tensor) else f[0])
                embs.append(t[0].float().cpu().numpy())
        return np.stack(embs, 0).astype(np.float64)
    rab, rclap = ([ab.score_waveform(c["wav"], 48000) for c in clips] if ab.available else [None] * len(clips)), _clap_embs([c["wav"] for c in clips])
    xhe_note = "Skipped on Linux: standard FFmpeg lacks ISO/IEC 23003-3 USAC decoder and Ubuntu gstreamer1.0-fdkaac segfaults on exhale USAC streams; Apple CoreAudio HE-AAC v2 is reported in audio_matched_rate.json"
    def _eval(tag: str, fn) -> dict[str, Any]:
        rows, dws, abs_l, dpqs = [], [], [], []
        for c, ra in zip(clips, rab):
            dec, nb = fn(c["wav"]); rows.append({**compute_audio_pair_metrics(c["wav"], dec, nb), "category": c["category"]}); dws.append(dec)
            if ab.available and (da := ab.score_waveform(dec, 48000)) is not None: abs_l.append(da); (dpqs.append(da["PQ"] - ra["PQ"]) if ra is not None else None)
        st, d_clap = [x for x in rows if x["has_stereo"] and x["ms_side_corr"] is not None], _clap_embs(dws)
        pt = {"tag": tag, "measured_kbps": round(float(np.mean([x["kbps"] for x in rows])), 3), "audiobox_pq": round(float(np.mean([x["PQ"] for x in abs_l])), 4) if abs_l else None,
              "audiobox_pc": round(float(np.mean([x["PC"] for x in abs_l])), 4) if abs_l else None, "audiobox_ce": round(float(np.mean([x["CE"] for x in abs_l])), 4) if abs_l else None,
              "audiobox_cu": round(float(np.mean([x["CU"] for x in abs_l])), 4) if abs_l else None, "audiobox_delta_pq": round(float(np.mean(dpqs)), 4) if dpqs else None,
              "clap_fad": round(compute_frechet_distance(rclap, d_clap), 4) if (rclap is not None and d_clap is not None) else None,
              "si_sdr_lr_db": round(float(np.mean([x["si_sdr_lr_db"] for x in rows])), 3), "ms_side_corr": round(float(np.mean([x["ms_side_corr"] for x in st])), 4) if st else None, "mr_stft_log_l1": round(float(np.mean([x["mr_stft_log_l1"] for x in rows])), 4)}
        print(f"  [{tag:18s}] {pt['measured_kbps']:5.2f}kbps | PQ={pt['audiobox_pq']} (d={pt['audiobox_delta_pq']}) | FAD={pt['clap_fad']} | SDR={pt['si_sdr_lr_db']:5.2f} | STFT={pt['mr_stft_log_l1']:.4f}", flush=True)
        return pt
    curves: dict[str, list[dict[str, Any]]] = {
        "opus": [_eval(f"opus_{b}k", lambda w, br=b: encode_decode_opus(w, br)) for b in (10, 12, 16, 24)],
        "raw_dac_44k": [_eval(f"raw_dac_2x{n}", lambda w, nb=n: encode_decode_raw_dac_stereo(codec, w, nb)) for n in (6, 7, 9)],
        "omni_v7_cbr": [_eval(f"cbr_m{m}s{s}", lambda w, nm=m, ns=s: (lambda pl, dec: (dec, len(pl)))(*_enc_v7_depths(codec, w, np.full(2048, nm, np.uint8), np.full(2048, ns, np.uint8)))) for m, s in ((4, 2), (6, 3), (8, 4), (9, 6), (9, 9))],
        "omni_v7_heuristic": [_eval(f"heur_q{q}", lambda w, qv=q: (lambda bl: (codec.decode(bl)[0], len(bl)))(codec.encode(w, sr=OUT_SR, quality=qv)[0])) for q in (12, 16, 32, 55)],
        "omni_v7_learned_vbr": [_eval(f"vbr_r{int(r*100):02d}", lambda w, rl=r: (lambda x44: (lambda nqm, nqs: (lambda pl, dec: (dec, len(pl)))(*_enc_v7_depths(codec, w, nqm, nqs)))(*router.predict_depths(codec, 0.5 * (x44[0:1] + x44[1:2]), 0.5 * (x44[0:1] - x44[1:2]), rl)))(_resample_audio(torch.from_numpy(w), OUT_SR, DAC_SR))) for r in (0.12, 0.32, 0.52, 0.72, 0.92)],
    }
    _pbd = lambda rc, tc: {m: bd_rate_pchip([x["measured_kbps"] for x in rc], [x[m] for x in rc], [x["measured_kbps"] for x in tc], [x[m] for x in tc], lower_is_better=lib) for m, lib in [("audiobox_pq", False), ("clap_fad", True), ("si_sdr_lr_db", False), ("mr_stft_log_l1", True)] if rc[0].get(m) is not None and tc[0].get(m) is not None}
    bdr = {"learned_vbr_vs_cbr": _pbd(curves["omni_v7_cbr"], curves["omni_v7_learned_vbr"]), "learned_vbr_vs_heuristic": _pbd(curves["omni_v7_heuristic"], curves["omni_v7_learned_vbr"]), "learned_vbr_vs_opus": _pbd(curves["opus"], curves["omni_v7_learned_vbr"]), "heuristic_vs_cbr": _pbd(curves["omni_v7_cbr"], curves["omni_v7_heuristic"]), "heuristic_vs_opus": _pbd(curves["opus"], curves["omni_v7_heuristic"]), "heuristic_vs_raw_dac": _pbd(curves["raw_dac_44k"], curves["omni_v7_heuristic"])}
    vc = bdr["learned_vbr_vs_cbr"]; dom = bool(((vc.get("audiobox_pq") or 0) < -2.0) or ((vc.get("si_sdr_lr_db") or 0) < -2.0))
    if dom: torch.save({"cfg": {"latent_dim": 1024, "hidden_dim": 128, "n_blocks": 3}, "state_dict": {k: v.cpu() for k, v in router.state_dict().items()}, "bd_rate": bdr}, OUT_CKPT); print(f">>> SAVED VERIFIED VBR CHECKPOINT -> {OUT_CKPT}", flush=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True); OUT_JSON.write_text(json.dumps({"benchmark": "bet_a_audio_v7_vbr_flowdec", "n_clips": len(clips), "vbr_params": sum(p.numel() for p in router.parameters()), "vbr_dominates_cbr": dom, "xhe_aac_note": xhe_note, "curves": curves, "bd_rate_pct": bdr}, separators=(",", ":")))
    print(f">>> SAVED {OUT_JSON}\n{json.dumps(bdr, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
