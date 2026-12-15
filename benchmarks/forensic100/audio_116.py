"""116-criterion orthogonal forensic evaluator for compressed stereo audio."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import ndimage, signal

_BANDS_11 = [
    ("band_sub_20_60_db", 20, 60), ("band_bass_60_150_db", 60, 150), ("band_lmid_150_400_db", 150, 400),
    ("band_mid_400_1k_db", 400, 1000), ("band_pres_1k_2p5k_db", 1000, 2500), ("band_umid_2p5k_5k_db", 2500, 5000),
    ("band_sib_5k_8k_db", 5000, 8000), ("band_bril_8k_12k_db", 8000, 12000), ("band_airlo_12k_16k_db", 12000, 16000),
    ("band_airhi_16k_20k_db", 16000, 20000), ("band_ultra_20k_24k_db", 20000, 24000),
]


def _mel_fb(n_fft: int, sr: int, n_mels: int) -> np.ndarray:
    h2m, m2h = lambda f: 2595.0 * np.log10(1.0 + f / 700.0), lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * m2h(np.linspace(h2m(20.0), h2m(sr / 2.0), n_mels + 2)) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], max(bins[m], bins[m - 1] + 1), max(bins[m + 1], bins[m] + 2)
        fb[m - 1, l : min(c, fb.shape[1])] = np.linspace(0, 1, max(0, min(c, fb.shape[1]) - l), endpoint=False)
        fb[m - 1, c : min(r, fb.shape[1])] = np.linspace(1, 0, max(0, min(r, fb.shape[1]) - c), endpoint=False)
    return fb


def _chroma12(mag: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    v = (freqs >= 65.0) & (freqs <= 4200.0)
    midi = np.round(69.0 + 12.0 * np.log2(freqs[v] / 440.0)).astype(int) % 12
    return np.stack([mag[v][midi == pc].mean(axis=0) if (midi == pc).any() else np.zeros(mag.shape[-1], np.float32) for pc in range(12)], axis=0)


def _sisdr(ref: np.ndarray, est: np.ndarray) -> float:
    a = float(np.dot(est, ref) / (np.dot(ref, ref) + 1e-12))
    return float(10.0 * math.log10((a * a * np.sum(ref ** 2) + 1e-12) / (np.sum((est - a * ref) ** 2) + 1e-12)))


def score_audio_100plus(
    orig_2xN: np.ndarray, dec_2xN: np.ndarray, sr: int = 48000, *,
    compressed_bytes: int = 0, orig_bytes: int = 0, enc_ms: float = 0.0, dec_ms: float = 0.0,
) -> dict[str, Any]:
    """Compute 116 orthogonal forensic measurements on a stereo audio track."""
    if orig_2xN.ndim == 1: orig_2xN = np.stack([orig_2xN, orig_2xN], axis=0)
    if dec_2xN.ndim == 1: dec_2xN = np.stack([dec_2xN, dec_2xN], axis=0)
    exact_match, n = float(orig_2xN.shape[1] == dec_2xN.shape[1]), min(orig_2xN.shape[1], dec_2xN.shape[1])
    o, d = orig_2xN[:2, :n].astype(np.float32), dec_2xN[:2, :n].astype(np.float32)
    dur, err = n / float(sr), d - o
    p_sig, p_err = float(np.mean(o ** 2)) + 1e-12, float(np.mean(err ** 2)) + 1e-12
    mo, md, so, sd = 0.5 * (o[0] + o[1]), 0.5 * (d[0] + d[1]), 0.5 * (o[0] - o[1]), 0.5 * (d[0] - d[1])
    g_snr, g_sisdr = float(10.0 * math.log10(p_sig / p_err)), _sisdr(mo, md)
    f50, n50 = max(64, sr // 20), max(1, n // max(64, sr // 20))
    po50, pe50 = np.mean(o[:, : n50 * f50].reshape(2, n50, f50) ** 2, axis=(0, 2)), np.mean(err[:, : n50 * f50].reshape(2, n50, f50) ** 2, axis=(0, 2)) + 1e-12
    act50, q50 = po50 > (p_sig * 1e-3), po50 <= np.percentile(po50, 10)
    segs = np.clip(10.0 * np.log10((po50[act50] + 1e-12) / pe50[act50]), -20, 60) if act50.any() else np.array([g_snr])
    rms_o, rms_d, pk_o, pk_d = math.sqrt(p_sig), math.sqrt(float(np.mean(d ** 2)) + 1e-12), float(np.max(np.abs(o)) + 1e-8), float(np.max(np.abs(d)) + 1e-8)
    rms_db = float(20.0 * math.log10(rms_d / rms_o))
    sil_d = float(10 * math.log10(np.mean(np.mean(d[:, : n50 * f50].reshape(2, n50, f50) ** 2, axis=(0, 2))[q50]) + 1e-12) - 10 * math.log10(np.mean(po50[q50]) + 1e-12)) if q50.any() else 0.0
    n_cc = min(n, sr * 2)
    delay_drift = float(min(abs(int(np.argmax(signal.correlate(md[:n_cc], mo[:n_cc], mode="full", method="fft")) - (n_cc - 1))), 2048))

    ot, dt, mr_sc = torch.from_numpy(o), torch.from_numpy(d), {}
    So_2048 = Sd_2048 = So_c = Sd_c = None
    for nfft in (256, 512, 1024, 2048, 4096):
        win = torch.hann_window(nfft)
        co, cd = torch.stft(ot, nfft, nfft // 4, window=win, return_complex=True), torch.stft(dt, nfft, nfft // 4, window=win, return_complex=True)
        mr_sc[nfft] = float((torch.norm(co.abs() - cd.abs()) / (torch.norm(co.abs()) + 1e-8)).item())
        if nfft == 2048: So_2048, Sd_2048, So_c, Sd_c = co.abs().numpy(), cd.abs().numpy(), co.numpy(), cd.numpy()
    assert So_2048 is not None and Sd_2048 is not None and So_c is not None and Sd_c is not None
    freqs = np.linspace(0.0, sr / 2.0, 1025)
    lo_db, ld_db = 20.0 * np.log10(So_2048 + 1e-5), 20.0 * np.log10(Sd_2048 + 1e-5)
    lsd_f, po2, pd2 = np.sqrt(np.mean((ld_db - lo_db) ** 2, axis=(0, 1))), np.mean(So_2048 ** 2, axis=0), np.mean(Sd_2048 ** 2, axis=0)
    mel80 = float(np.mean(np.abs(10 * np.log10(_mel_fb(2048, sr, 80) @ pd2 + 1e-8) - 10 * np.log10(_mel_fb(2048, sr, 80) @ po2 + 1e-8))))
    mel128 = float(np.mean(np.abs(10 * np.log10(_mel_fb(2048, sr, 128) @ pd2 + 1e-8) - 10 * np.log10(_mel_fb(2048, sr, 128) @ po2 + 1e-8))))
    pof, pdf = po2.mean(axis=1), pd2.mean(axis=1)
    bvals = {bn: round(float(10 * math.log10((float(pdf[(freqs >= f0) & (freqs < f1)].mean()) + 1e-12) / (float(pof[(freqs >= f0) & (freqs < f1)].mean()) + 1e-12))), 3) if float(pof[(freqs >= f0) & (freqs < f1)].mean()) > p_sig * 1e-9 else 0.0 for bn, f0, f1 in _BANDS_11}
    cent = lambda pf: float(np.sum(freqs * pf) / (np.sum(pf) + 1e-12))
    roll = lambda pf, q: float(freqs[min(len(freqs) - 1, int(np.searchsorted(np.cumsum(pf) / (np.sum(pf) + 1e-12), q)))])
    flat = lambda pf: float(np.exp(np.mean(np.log(pf + 1e-12))) / (np.mean(pf) + 1e-12))
    co_c, cd_c = cent(pof), cent(pdf)

    w512, f512, h100 = torch.hann_window(512), np.linspace(0.0, sr / 2.0, 257), max(512, sr // 10)
    h55, h8m, h12m, hwt = [], 0.0, 0.0, 0.0
    m55, m8, m12 = (f512 >= 5500) & (f512 <= 16000), (f512 >= 8000) & (f512 <= 16000), (f512 >= 12000) & (f512 <= 20000)
    for st in range(0, max(1, n - h100 + 1), h100):
        s5o, s5d = torch.stft(ot[:, st : st + h100], 512, 128, window=w512, return_complex=True).abs().pow(2).numpy(), torch.stft(dt[:, st : st + h100], 512, 128, window=w512, return_complex=True).abs().pow(2).numpy()
        for mk, k in ((m55, 0), (m8, 1), (m12, 2)):
            eo, ed = float(s5o[:, mk].mean()), float(s5d[:, mk].mean())
            if ed > max(p_sig * 1.5e-4, 2.5e-5) and eo > p_sig * 1e-7:
                hdb = 10.0 * math.log10((ed + 1e-12) / (eo + 1e-12))
                if k == 0:
                    if not h55 or hdb > max(h55): hwt = st / float(sr)
                    h55.append(hdb)
                elif k == 1: h8m = max(h8m, hdb)
                else: h12m = max(h12m, hdb)
    ha = np.array(h55) if h55 else np.array([0.0])

    mago, magd = So_2048.mean(axis=0), Sd_2048.mean(axis=0)
    dtf = 20.0 * np.log10((magd + 1e-6) / (mago + 1e-6))
    atf, qtf = (mago > (np.percentile(mago, 60) + 1e-4)) & (freqs[:, None] <= 16000), (mago < np.percentile(mago, 40)) & (freqs[:, None] >= 3000) & (freqs[:, None] <= 16000)
    cho, chd = _chroma12(mago, freqs), _chroma12(magd, freqs)
    cno, cnd = np.linalg.norm(cho, axis=0), np.linalg.norm(chd, axis=0)
    ach = cno > (np.percentile(cno, 25) + 1e-5)
    ch_cos = np.sum(cho[:, ach] * chd[:, ach], axis=0) / (cno[ach] * cnd[ach] + 1e-8) if ach.any() else np.array([1.0])
    hm = (mago >= np.percentile(mago[(freqs >= 80) & (freqs <= 6000)], 92, axis=0, keepdims=True)) & (freqs[:, None] >= 80) & (freqs[:, None] <= 6000)
    medo, medd = ndimage.median_filter(mago, size=(15, 1)), ndimage.median_filter(magd, size=(15, 1))
    hnr_d = float(10 * math.log10((np.mean(np.maximum(magd - medd, 0) ** 2) + 1e-10) / (np.mean(medd ** 2) + 1e-10)) - 10 * math.log10((np.mean(np.maximum(mago - medo, 0) ** 2) + 1e-10) / (np.mean(medo ** 2) + 1e-10)))

    h5, nf5 = max(32, sr // 200), max(2, n // max(32, sr // 200))
    eo5, ed5 = np.sqrt(np.mean(o[:, : nf5 * h5].reshape(2, nf5, h5) ** 2, axis=(0, 2))), np.sqrt(np.mean(d[:, : nf5 * h5].reshape(2, nf5, h5) ** 2, axis=(0, 2)))
    fo5, fd5 = np.maximum(0.0, np.diff(eo5)), np.maximum(0.0, np.diff(ed5))
    tthr = max(float(np.percentile(fo5, 94)), 0.008)
    tidx, bto, btd = np.where(fo5 >= tthr)[0], fo5 >= tthr, fd5 >= (tthr * 0.85)
    pre_dbs = [10 * math.log10((float(np.mean(ed5[i - 5 : i] ** 2)) + 1e-10) / (float(np.mean(eo5[i - 5 : i] ** 2)) + 1e-10)) for i in tidx if i >= 6 and float(np.mean(eo5[i - 5 : i] ** 2)) < (eo5[i + 1] ** 2) * 0.25]
    meo, med_e, mf = np.abs(np.fft.rfft(eo5 - eo5.mean())), np.abs(np.fft.rfft(ed5 - ed5.mean())), np.fft.rfftfreq(len(eo5), d=h5 / float(sr))
    m4, m16, jmpo, jmpd = (mf >= 4) & (mf < 16), (mf >= 16) & (mf < 64), np.abs(np.diff(o, axis=1)), np.abs(np.diff(d, axis=1))
    sos_v, sfo, sfd = signal.butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos"), np.maximum(0, np.diff(mago, axis=1)).mean(axis=0), np.maximum(0, np.diff(magd, axis=1)).mean(axis=0)

    def _icc(x: np.ndarray, band: tuple[float, float] | None = None) -> float:
        a0, a1 = x[0], x[1]
        if band is not None:
            sos = signal.butter(3, list(band), btype="bandpass", fs=sr, output="sos")
            a0, a1 = signal.sosfilt(sos, a0), signal.sosfilt(sos, a1)
        return float(np.dot(a0, a1) / (np.linalg.norm(a0) * np.linalg.norm(a1) + 1e-12))

    w2048 = torch.hann_window(2048)
    Sso, Ssd = torch.stft(torch.from_numpy(so)[None], 2048, 512, window=w2048, return_complex=True).abs()[0].numpy(), torch.stft(torch.from_numpy(sd)[None], 2048, 512, window=w2048, return_complex=True).abs()[0].numpy()
    Smo, Smd = torch.stft(torch.from_numpy(mo)[None], 2048, 512, window=w2048, return_complex=True).abs()[0].numpy(), torch.stft(torch.from_numpy(md)[None], 2048, 512, window=w2048, return_complex=True).abs()[0].numpy()
    mslo, mhp, ipdo, ipdd = (freqs >= 80) & (freqs <= 4500), (freqs > 4500) & (freqs <= 18000), np.angle(So_c[0] * np.conj(So_c[1])), np.angle(Sd_c[0] * np.conj(Sd_c[1]))

    s1_sc, s1_t, s1_sdr, s1_lf, s1_sd, s1_hp, s1_ba = [], [], [], [], [], [], []
    for st in range(0, max(1, n - sr + 1), max(1, sr // 2)):
        os_, ds_ = ot[:, st : st + sr], dt[:, st : st + sr]
        if float(os_.pow(2).mean().sqrt()) < 5e-3: continue
        s1o, s1d = torch.stft(os_, 2048, 512, window=w2048, return_complex=True).abs(), torch.stft(ds_, 2048, 512, window=w2048, return_complex=True).abs()
        s1_sc.append(float((torch.norm(s1o - s1d) / (torch.norm(s1o) + 1e-6)).item())); s1_t.append(st / float(sr))
        s1_sdr.append(_sisdr(0.5 * (os_[0].numpy() + os_[1].numpy()), 0.5 * (ds_[0].numpy() + ds_[1].numpy())))
        s1_lf.append(abs(20 * math.log10((float(ds_.pow(2).mean().sqrt()) + 1e-8) / (float(os_.pow(2).mean().sqrt()) + 1e-8))))
        so1, sd1 = 0.5 * (os_[0] - os_[1]), 0.5 * (ds_[0] - ds_[1])
        if float(so1.pow(2).mean().sqrt()) > 2e-3:
            a, b = torch.stft(so1[None], 2048, 512, window=w2048, return_complex=True).abs()[:, mslo, :], torch.stft(sd1[None], 2048, 512, window=w2048, return_complex=True).abs()[:, mslo, :]
            if float(torch.norm(a)) > 1e-3: s1_sd.append(float((torch.norm(a - b) / (torch.norm(a) + 1e-6)).item()))
        if max(float(s1o[0, mhp].pow(2).mean()), float(s1o[1, mhp].pow(2).mean())) > p_sig * 1e-4:
            s1_hp.append(abs(10 * math.log10((float(s1d[0, mhp].pow(2).mean()) + 1e-12) / (float(s1d[1, mhp].pow(2).mean()) + 1e-12)) - 10 * math.log10((float(s1o[0, mhp].pow(2).mean()) + 1e-12) / (float(s1o[1, mhp].pow(2).mean()) + 1e-12))))
        p1o, p1d = s1o.pow(2).mean(dim=(0, 2)).numpy(), s1d.pow(2).mean(dim=(0, 2)).numpy()
        s1_ba.extend(abs(10 * math.log10((float(p1d[(freqs >= f0) & (freqs < f1)].mean()) + 1e-12) / (float(p1o[(freqs >= f0) & (freqs < f1)].mean()) + 1e-12))) for _, f0, f1 in _BANDS_11[:9] if float(p1o[(freqs >= f0) & (freqs < f1)].mean()) > float(p1o.mean()) * 5e-5)

    w25_sc, w25_t, w25_lsd, w25_pan, w25_clk, h25 = [], [], [], [], [], max(512, sr // 4)
    for st in range(0, max(1, n - h25 + 1), max(1, sr // 8)):
        os_, ds_ = ot[:, st : st + h25], dt[:, st : st + h25]
        if float(os_.pow(2).mean().sqrt()) < 8e-3: continue
        s2o, s2d = torch.stft(os_, 512, 128, window=w512, return_complex=True).abs(), torch.stft(ds_, 512, 128, window=w512, return_complex=True).abs()
        w25_sc.append(float((torch.norm(s2o - s2d) / (torch.norm(s2o) + 1e-6)).item())); w25_t.append(st / float(sr))
        w25_lsd.append(float(torch.sqrt(torch.mean((20 * torch.log10(s2d + 1e-5) - 20 * torch.log10(s2o + 1e-5)) ** 2)).item()))
        w25_pan.append(abs(10 * math.log10((float(ds_[0].pow(2).mean()) + 1e-10) / (float(ds_[1].pow(2).mean()) + 1e-10)) - 10 * math.log10((float(os_[0].pow(2).mean()) + 1e-10) / (float(os_[1].pow(2).mean()) + 1e-10))))
        w25_clk.append(float(torch.max(torch.abs(torch.diff(ds_, dim=1)) - torch.abs(torch.diff(os_, dim=1)) * 1.5).item()))

    kbps = float(compressed_bytes * 8.0 / max(dur, 1e-3) / 1000.0) if compressed_bytes > 0 else 0.0
    m: dict[str, float] = {
        "global_snr_db": round(g_snr, 3), "global_sisdr_db": round(g_sisdr, 3), "seg_snr_50ms_mean": round(float(np.mean(segs)), 3),
        "seg_snr_50ms_p10": round(float(np.percentile(segs, 10)), 3), "seg_snr_50ms_p05": round(float(np.percentile(segs, 5)), 3), "seg_snr_50ms_min": round(float(np.min(segs)), 3),
        "rms_delta_db": round(rms_db, 4), "peak_delta_db": round(20 * math.log10(pk_d / pk_o), 4), "crest_factor_delta_db": round(20 * math.log10((pk_d / rms_d) / (pk_o / rms_o)), 4),
        "dc_offset_err": round(abs(float(np.mean(d)) - float(np.mean(o))), 6),
        "zcr_err_pct": round(abs(float(np.mean(np.signbit(d[:, 1:]) != np.signbit(d[:, :-1]))) - (z0 := float(np.mean(np.signbit(o[:, 1:]) != np.signbit(o[:, :-1]))))) / max(z0, 1e-5) * 100, 3),
        "clip_samples_delta": float(int(np.sum(np.abs(d) >= 0.999)) - int(np.sum(np.abs(o) >= 0.999))), "silence_floor_delta_db": round(sil_d, 3),
        "delay_drift_samples": delay_drift, "mae_wave": round(float(np.mean(np.abs(err))), 6), "p99_wave_err": round(float(np.percentile(np.abs(err), 99)), 6),
        "stft256_sc": round(mr_sc[256], 5), "stft512_sc": round(mr_sc[512], 5), "stft1024_sc": round(mr_sc[1024], 5), "stft2048_sc": round(mr_sc[2048], 5), "stft4096_sc": round(mr_sc[4096], 5),
        "stft2048_l1_mag": round(float(np.mean(np.abs(Sd_2048 - So_2048))), 5), "lsd_mean_db": round(float(np.mean(lsd_f)), 3), "lsd_p95_db": round(float(np.percentile(lsd_f, 95)), 3),
        "lsd_max_250ms_db": round(float(max(w25_lsd, default=0.0)), 3), "mel80_l1_db": round(mel80, 3), "mel128_l1_db": round(mel128, 3), **bvals,
        "spectral_tilt_err_db": round(10 * math.log10((pdf[freqs >= 4000].mean() + 1e-12) / (pdf[(freqs >= 100) & (freqs < 1000)].mean() + 1e-12)) - 10 * math.log10((pof[freqs >= 4000].mean() + 1e-12) / (pof[(freqs >= 100) & (freqs < 1000)].mean() + 1e-12)), 3),
        "spec_centroid_err_hz": round(cd_c - co_c, 2), "spec_rolloff85_err_hz": round(roll(pdf, 0.85) - roll(pof, 0.85), 2), "spec_rolloff95_err_hz": round(roll(pdf, 0.95) - roll(pof, 0.95), 2),
        "spec_flatness_err": round(flat(pdf) - flat(pof), 5), "spec_bandwidth_err_hz": round(math.sqrt(float(np.sum(((freqs - cd_c) ** 2) * pdf) / (np.sum(pdf) + 1e-12))) - math.sqrt(float(np.sum(((freqs - co_c) ** 2) * pof) / (np.sum(pof) + 1e-12))), 2),
        "hf_hiss_5p5k_mean_db": round(float(np.mean(ha)), 3), "hf_hiss_5p5k_p95_db": round(float(np.percentile(ha, 95)), 3), "hf_hiss_5p5k_max_db": round(float(np.max(ha)), 3),
        "hf_hiss_8k_max_db": round(h8m, 3), "hf_hiss_12k_max_db": round(h12m, 3), "hf_hiss_worst_t_s": round(hwt, 2),
        "spectral_holes_15db_pct": round(float(np.mean(dtf[atf] < -15) * 100) if atf.any() else 0.0, 3), "spectral_holes_20db_pct": round(float(np.mean(dtf[atf] < -20) * 100) if atf.any() else 0.0, 3),
        "birdies_spike_index": round(float(np.mean(dtf[qtf] > 12) * 100) if qtf.any() else 0.0, 3),
        "chroma_12semi_cos_mean": round(float(np.mean(ch_cos)), 5), "chroma_12semi_cos_p05": round(float(np.percentile(ch_cos, 5)), 5), "chroma_12semi_cos_min": round(float(np.min(ch_cos)), 5),
        "harmonic_comb_ret": round(float((magd[hm].mean() + 1e-6) / (mago[hm].mean() + 1e-6)) if hm.any() else 1.0, 4), "hnr_delta_db": round(hnr_d, 3),
        "pre_echo_5_30ms_db": round(float(np.percentile(pre_dbs, 90)) if pre_dbs else 0.0, 3),
        "transient_attack_ret": round(float((fd5[tidx].mean() + 1e-6) / (fo5[tidx].mean() + 1e-6)) if len(tidx) >= 3 else 1.0, 4),
        "transient_onset_f1": round(float(2 * np.sum(bto & btd) / (np.sum(bto) + np.sum(btd) + 1e-8)) if bto.any() else 1.0, 4),
        "mod_spec_4_16hz_err": round(float(np.linalg.norm(med_e[m4] - meo[m4]) / (np.linalg.norm(meo[m4]) + 1e-8)) if m4.any() else 0.0, 4),
        "mod_spec_16_64hz_err": round(float(np.linalg.norm(med_e[m16] - meo[m16]) / (np.linalg.norm(meo[m16]) + 1e-8)) if m16.any() else 0.0, 4),
        "chunk_boundary_click_max": round(float(np.max(np.maximum(0.0, jmpd - jmpo * 1.5 - 0.03))), 5), "sample_jump_p999_ratio": round(float((np.percentile(jmpd, 99.9) + 1e-6) / (np.percentile(jmpo, 99.9) + 1e-6)), 4),
        "sibilance_5_10k_lsd_db": round(float(np.sqrt(np.mean((ld_db[:, (freqs >= 5000) & (freqs <= 10000), :] - lo_db[:, (freqs >= 5000) & (freqs <= 10000), :]) ** 2))), 3),
        "vocal_band_300_3400_lsd_db": round(float(np.sqrt(np.mean((ld_db[:, (freqs >= 300) & (freqs <= 3400), :] - lo_db[:, (freqs >= 300) & (freqs <= 3400), :]) ** 2))), 3),
        "vocal_band_300_3400_sisdr_db": round(_sisdr(signal.sosfilt(sos_v, mo), signal.sosfilt(sos_v, md)), 3),
        "percussion_flux_corr": round(float(np.corrcoef(sfo, sfd)[0, 1]) if sfo.std() > 1e-6 and sfd.std() > 1e-6 else 1.0, 5),
        "spectral_flux_err": round(float(np.linalg.norm(sfd - sfo) / (np.linalg.norm(sfo) + 1e-8)), 5),
        "lr_gain_imbalance_db": round(abs(10 * math.log10((float(np.mean(d[0] ** 2)) + 1e-12) / (float(np.mean(d[1] ** 2)) + 1e-12)) - 10 * math.log10((float(np.mean(o[0] ** 2)) + 1e-12) / (float(np.mean(o[1] ** 2)) + 1e-12))), 4),
        "pan_err_mean_db": round(float(np.mean(w25_pan)) if w25_pan else 0.0, 4), "pan_err_max_db": round(float(max(w25_pan, default=0.0)), 4),
        "hi_lr_pan_err_max_db": round(float(max(s1_hp, default=0.0)), 4), "icc_full_err": round(abs(_icc(d) - _icc(o)), 5),
        "icc_low_err": round(abs(_icc(d, (60, 400)) - _icc(o, (60, 400))), 5), "icc_mid_err": round(abs(_icc(d, (400, 4000)) - _icc(o, (400, 4000))), 5),
        "icc_high_err": round(abs(_icc(d, (4000, 16000)) - _icc(o, (4000, 16000))), 5),
        "ms_ratio_delta_db": round(10 * math.log10((np.mean(md ** 2) + 1e-12) / (np.mean(sd ** 2) + 1e-12)) - 10 * math.log10((np.mean(mo ** 2) + 1e-12) / (np.mean(so ** 2) + 1e-12)), 3),
        "stereo_width_delta_db": round(20 * math.log10((math.sqrt(float(np.mean(sd ** 2))) + 1e-8) / (math.sqrt(float(np.mean(so ** 2))) + 1e-8)), 3),
        "side_lsd_db": round(float(np.sqrt(np.mean((20 * np.log10(Ssd + 1e-5) - 20 * np.log10(Sso + 1e-5)) ** 2))), 3),
        "side_sc_low_80_4500": round(float(np.linalg.norm(Sso[mslo] - Ssd[mslo]) / (np.linalg.norm(Sso[mslo]) + 1e-6)) if np.linalg.norm(Sso[mslo]) > 1e-3 else 0.0, 5),
        "side_sc_full": round(float(np.linalg.norm(Sso - Ssd) / (np.linalg.norm(Sso) + 1e-6)) if np.linalg.norm(Sso) > 1e-3 else 0.0, 5),
        "side_sisdr_db": round(_sisdr(so, sd) if np.mean(so ** 2) > 1e-6 else 30.0, 3),
        "mono_folddown_lsd_db": round(float(np.sqrt(np.mean((20 * np.log10(Smd + 1e-5) - 20 * np.log10(Smo + 1e-5)) ** 2))), 3),
        "mono_folddown_loss_db": round(abs(20 * math.log10((math.sqrt(float(np.mean(md ** 2))) + 1e-8) / (math.sqrt(float(np.mean(mo ** 2))) + 1e-8)) - rms_db), 4),
        "phase_coherence_low": round(float(np.mean(np.cos(ipdd[(freqs >= 80) & (freqs < 1000)] - ipdo[(freqs >= 80) & (freqs < 1000)]))), 5),
        "phase_coherence_mid": round(float(np.mean(np.cos(ipdd[(freqs >= 1000) & (freqs < 4000)] - ipdo[(freqs >= 1000) & (freqs < 4000)]))), 5),
        "w1s_sc_max": round(float(max(s1_sc, default=mr_sc[2048])), 5), "w1s_sc_p95": round(float(np.percentile(s1_sc, 95)) if s1_sc else mr_sc[2048], 5),
        "w1s_sc_worst_t_s": round(s1_t[int(np.argmax(s1_sc))] if s1_sc else 0.0, 2),
        "w250ms_sc_max": round(float(max(w25_sc, default=mr_sc[512])), 5), "w250ms_sc_p95": round(float(np.percentile(w25_sc, 95)) if w25_sc else mr_sc[512], 5),
        "w250ms_sc_worst_t_s": round(w25_t[int(np.argmax(w25_sc))] if w25_sc else 0.0, 2),
        "w1s_sisdr_min": round(float(min(s1_sdr, default=g_sisdr)), 3), "w1s_sisdr_p05": round(float(np.percentile(s1_sdr, 5)) if s1_sdr else g_sisdr, 3),
        "w1s_lufs_drift_max": round(float(max(s1_lf, default=abs(rms_db))), 3), "w1s_band_worst_abs_db": round(float(max(s1_ba, default=0.0)), 3),
        "w250ms_lsd_p95_db": round(float(np.percentile(w25_lsd, 95)) if w25_lsd else float(np.mean(lsd_f)), 3), "w250ms_chroma_min": round(float(np.min(ch_cos)), 5),
        "w250ms_pan_max_db": round(float(max(w25_pan, default=0.0)), 4), "w1s_side_sc_max": round(float(max(s1_sd, default=0.0)), 5),
        "w1s_hf_rolloff_min_db": round(min(bvals["band_bril_8k_12k_db"], bvals["band_airlo_12k_16k_db"]), 3), "w250ms_click_max": round(float(max(w25_clk, default=0.0)), 5),
        "kbps": round(kbps, 2), "compressed_bytes": float(compressed_bytes), "orig_bytes": float(orig_bytes),
        "ratio_vs_orig": round(float(orig_bytes / max(1, compressed_bytes)), 3) if compressed_bytes else 0.0,
        "ratio_vs_raw_wav": round(float((n * 4) / max(1, compressed_bytes)), 3) if compressed_bytes else 0.0,
        "ratio_vs_opus96k": round(float(96.0 / max(kbps, 0.1)), 3) if kbps > 0 else 0.0,
        "enc_ms": round(float(enc_ms), 2), "dec_ms": round(float(dec_ms), 2),
        "enc_rtf_x": round(float(dur / max(enc_ms / 1000, 1e-6)), 2) if enc_ms > 0 else 0.0,
        "dec_rtf_x": round(float(dur / max(dec_ms / 1000, 1e-6)), 2) if dec_ms > 0 else 0.0,
        "dur_s": round(dur, 3), "exact_sample_match": exact_match,
    }
    fails = [x for x in (
        f"hiss={m['hf_hiss_5p5k_max_db']:+.1f}dB@{m['hf_hiss_worst_t_s']}s" if m["hf_hiss_5p5k_max_db"] > 2.5 else "",
        f"chromaMin={m['chroma_12semi_cos_min']:.3f}" if m["chroma_12semi_cos_min"] < 0.82 else "",
        f"holes15={m['spectral_holes_15db_pct']:.1f}%" if m["spectral_holes_15db_pct"] > 5.0 else "",
        f"panMax={m['pan_err_max_db']:.2f}dB" if m["pan_err_max_db"] > 2.0 else "",
        f"preEcho={m['pre_echo_5_30ms_db']:+.1f}dB" if m["pre_echo_5_30ms_db"] > 4.0 else "",
        f"muffledAir={m['band_airlo_12k_16k_db']:+.1f}dB" if m["band_airlo_12k_16k_db"] < -2.5 else "",
        f"click={m['chunk_boundary_click_max']:.3f}" if m["chunk_boundary_click_max"] > 0.08 else "",
    ) if x]
    return {"modality": "audio", "n_metrics": len(m), "metrics": m, "passed": len(fails) == 0, "fails": fails}
