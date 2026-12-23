"""Track 5 Full-Rigor Video Baselines: BT.709, Full-96f CVVDP, Native SSIM/LPIPS/TOPIQ, VVC medium, Expanded MCL-JCV, DCVC-UF/RT/FM, + Part C Quantized-Scale Gaussian rANS Audit."""
from __future__ import annotations

import argparse, concurrent.futures, gc, json, math, os, platform, shutil, struct, subprocess, sys, tempfile, time
from pathlib import Path
from typing import Any
import constriction, numpy as np, torch, torch.nn.functional as F, zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))
import benchmarks.eval_video_uvg_mcl as _uvm
from benchmarks.standard_rd_benchmarks import bd_rate_pchip_checked, ensure_omni_v54_bundle_dir
from omnicodec.neural.image_v5_pulse_roi import OmniImageV5PulseROI, ensure_pulse_importable
from omnicodec.neural.video_dcvc_uf import (
    DCVC_MAX_Y_SYM, DCVC_MAX_Z_SYM, DCVC_SCALE_MAX, DCVC_SCALE_MIN, DCVC_SCALE_TABLE, HT_CH_Y, HT_FRAME_DELAY,
    OmniVideoDCVCUF, _bit_estimator_z_prob, pad_to_multiple_replicate, quantize_dcvc_scales_indices_gpu, rgb_to_ycbcr, ycbcr_to_rgb,
)
from omnicodec.neural.video_rans import decode_zd_video_y, encode_zd_video_y_v4
from training.train_video_dcvc_uf import ensure_pretrained_dcvc_uf

OUT_PATH = REPO_ROOT / "benchmarks/results_standard_2026/video_fullrigor_vvc_medium_neural.json"
W, H = 1920, 1080
QPS_5, VVC_LD_QPS, VVC_RA_QPS, SVT_CRFS, X265_CRFS = (12, 24, 36, 48, 60), (44, 39, 34, 29, 24), (42, 37, 32, 27, 22), (62, 55, 48, 41, 34), (40, 35, 30, 25, 20)
MSPECS = (("psnr_db", False), ("ssim", False), ("lpips", True), ("topiq_fr_pipal", False), ("cvvdp_video_jod_30fps", False), ("cvvdp_paused_jod_mean", False))
SKEYS = ("bpp", "mbps_30fps", "psnr_db", "psnr_worst_db", "ssim", "lpips", "topiq_fr_pipal", "cvvdp_video_jod_30fps", "cvvdp_paused_jod_mean", "cvvdp_paused_jod_min")
BT709_VF = "scale=in_color_matrix=bt709:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int"


def _cmd_line(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15); t = (r.stdout or r.stderr or "").strip()
        return t.splitlines()[0] if t else ""
    except Exception: return ""


def read_yuv_bt709_rgb_u8(p: Path, w: int = W, h: int = H, n: int = 96, is_bs: bool = False) -> np.ndarray:
    if is_bs: cmd = ["ffmpeg", "-v", "error", "-i", str(p), "-frames:v", str(n), "-vf", BT709_VF, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    else:
        fb = w * h * 3 // 2; pf = "yuv420p10le" if (p.stat().st_size >= n * fb * 2 and p.stat().st_size % (fb * 2) == 0) else "yuv420p"
        cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", pf, "-s", f"{w}x{h}", "-r", "30", "-i", str(p), "-frames:v", str(n), "-vf", BT709_VF, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    raw = subprocess.check_output(cmd)
    if len(raw) != n * h * w * 3: raise RuntimeError(f"BT.709 decode {p}: {len(raw)} != {n*h*w*3}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(n, h, w, 3).copy()


class FullRigorVideoScorer:
    def __init__(self, dev: torch.device, paused_n: int = 12, topiq_n: int = 12, dense_n: int = 24) -> None:
        import lpips, pycvvdp, pyiqa
        self.dev, self.paused_n, self.topiq_n, self.dense_n, self._ref_id, self._rc = dev, paused_n, topiq_n, dense_n, -1, None
        self.cv_std, self.cv_zoom = pycvvdp.cvvdp(display_name="standard_4k", device=dev, quiet=True), pycvvdp.cvvdp(display_name="standard_4k", display_geometry=pycvvdp.vvdp_display_geometry([3840, 2160], ppd=24.0), device=dev, quiet=True)
        self.lpips_m, self.ssim_m, self.topiq_m, self.topiq_mode = lpips.LPIPS(net="alex", verbose=False).to(dev).eval().requires_grad_(False), pyiqa.create_metric("ssim", device=dev, as_loss=False), pyiqa.create_metric("topiq_fr-pipal", device=dev, as_loss=False), "native_1920x1080"
        self.amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8) else torch.float16
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=self.amp_dt, enabled=(dev.type == "cuda")): _ = self.topiq_m(torch.zeros((1, 3, H, W), device=dev), torch.zeros((1, 3, H, W), device=dev))
        except Exception: self.topiq_mode = "native_1to1_tiles_384"
        if dev.type == "cuda": torch.cuda.empty_cache()
        print(f">>> FullRigorVideoScorer on {dev} (TOPIQ={self.topiq_mode}, amp={self.amp_dt}, dense={dense_n}f, p={paused_n}f, tq={topiq_n}f)", flush=True)
    @torch.no_grad()
    def _cvvdp_stream4(self, u8: np.ndarray, vs: Any, wt: torch.Tensor, fl: int, bn: int = 16):
        nf, hh, ww, _ = u8.shape; sw = torch.empty((3, fl - 1 + bn, hh, ww), device=self.dev, dtype=torch.float32)
        for ff in range(0, nf, bn):
            cbn = min(bn, nf - ff); x = torch.from_numpy(u8[ff : ff + cbn]).to(self.dev, non_blocking=True, dtype=torch.float32).permute(3, 0, 1, 2).unsqueeze(0) / 255.0
            d = vs.apply_dm_and_color_transform(x, "DKLd65")[0]; sw[:, : fl - 1] = d[:, 0:1] if ff == 0 else sw[:, bn : bn + fl - 1].clone(); sw[:, fl - 1 : fl - 1 + cbn] = d
            uf = sw[:, : fl - 1 + cbn].unfold(1, fl, 1); out = torch.empty((1, 4, cbn, hh, ww), device=self.dev, dtype=torch.float32)
            for cc in range(4): out[0, cc] = (uf[0 if cc == 3 else cc] * wt[cc]).sum(-1)
            yield ff, cbn, out
    @torch.no_grad()
    def _cvvdp_decomp4(self, lp: Any, r4: torch.Tensor):
        lv, ka = lp.height + 1, 0.4; gp = lp.gaussian_pyramid_dec(r4, lv, ka); bs, lbs = [], []
        for i in range(lv):
            ly, lb = (gp[i], torch.mean(torch.clamp(gp[i][:, 0:1], min=0.01), dim=[-1, -2], keepdim=True)) if i == lv - 1 else ((lambda ge: (gp[i] - ge, torch.clamp(ge[:, 0:1], min=0.01)))(lp.gausspyr_expand(gp[i + 1], [gp[i].shape[-2], gp[i].shape[-1]], ka)))
            bs.append(torch.clamp(ly / lb, max=1000.0)); lbs.append(torch.log10(lb))
        return bs, lbs
    @torch.no_grad()
    def _cvvdp_30fps_cached(self, ref: np.ndarray, dec: np.ndarray) -> float:
        if self.dev.type != "cuda" or self.cv_std.contrast != "weber_g1" or self.cv_std.temp_padding != "replicate" or self.cv_std.temp_resample:
            return float(self.cv_std.predict(dec, ref, dim_order="FHWC", frames_per_second=30.0)[0].item())
        from pycvvdp.cvvdp_metric import video_source_array
        if self._ref_id != id(ref) or self._rc is None:
            self._rc = None; gc.collect()
            if self.cv_std.lpyr is None or self.cv_std.lpyr.W != ref.shape[2] or self.cv_std.lpyr.H != ref.shape[1]: _ = self.cv_std.predict(dec[:2], ref[:2], dim_order="FHWC", frames_per_second=30.0)
            vs = video_source_array(ref[:1], ref[:1], 30.0, dim_order="FHWC", display_photometry=self.cv_std.display_photometry)
            ff_, _ = self.cv_std.get_temporal_filters(30.0); fl, wt, lp = ff_[0].numel(), torch.stack([ff_[c].flip(0) for c in range(4)], 0).to(self.dev), self.cv_std.lpyr; nb = lp.get_band_count(); rb_f = lp.get_freqs(); rb_f[-1] = 0.1; blks = []
            for ff, cbn, r4 in self._cvvdp_stream4(ref, vs, wt, fl):
                rb, lb = self._cvvdp_decomp4(lp, r4); ss = []
                for bb in range(nb):
                    s_ = torch.empty((1, 4, cbn, lb[bb].shape[-2], lb[bb].shape[-1]), device=self.dev)
                    for cc in range(4): s_[:, cc : cc + 1] = self.cv_std.csf.sensitivity(rb_f[bb], self.cv_std.omega[0 if cc < 3 else 1], lb[bb], cc if cc < 3 else 0, self.cv_std.csf_sigma) * 10.0 ** (self.cv_std.sensitivity_correction / 20.0)
                    ss.append(s_.half().cpu().pin_memory())
                blks.append((ff, cbn, [b.half().cpu().pin_memory() for b in rb], ss))
            self._ref_id, self._rc = id(ref), (vs, wt, fl, nb, blks)
        vs, wt, fl, nb, blks = self._rc; lp = self.cv_std.lpyr; qpc = torch.zeros((1, 4, ref.shape[0], nb), device=self.dev); it = self._cvvdp_stream4(dec, vs, wt, fl)
        for ff, cbn, rbc, ssc in blks:
            _, _, t4 = next(it); tb, _ = self._cvvdp_decomp4(lp, t4)
            for bb in range(nb):
                tf, rf, sf = tb[bb], rbc[bb].to(self.dev, non_blocking=True, dtype=torch.float32), ssc[bb].to(self.dev, non_blocking=True, dtype=torch.float32)
                qpc[:, :, ff : ff + cbn, bb] = self.cv_std.lp_norm((torch.abs(tf - rf) * sf) if (bb == nb - 1) else self.cv_std.apply_masking_model(tf, rf, sf), self.cv_std.beta, dim=(-2, -1), normalize=True, keepdim=False)
        return float(self.cv_std.do_pooling_and_jods(qpc).item())
    @torch.no_grad()
    def _topiq_batch(self, d: torch.Tensor, r: torch.Tensor) -> list[float]:
        with torch.amp.autocast("cuda", dtype=self.amp_dt, enabled=(self.dev.type == "cuda")):
            if self.topiq_mode == "native_1920x1080": return self.topiq_m(d, r).detach().float().view(-1).cpu().tolist()
            _, _, hh, ww = r.shape; ts = 384; ys, xs = [0, (hh - ts) // 2, hh - ts], [int(round(i * (ww - ts) / 4.0)) for i in range(5)]
            return [float(np.mean([float(self.topiq_m(dt[s : s + 5], rt[s : s + 5]).float().mean().item()) for s in range(0, dt.shape[0], 5)]))
                    for bi in range(d.shape[0]) for dt, rt in [(torch.cat([d[bi : bi + 1, :, y : y + ts, x : x + ts] for y in ys for x in xs], 0), torch.cat([r[bi : bi + 1, :, y : y + ts, x : x + ts] for y in ys for x in xs], 0))]]
    @torch.no_grad()
    def score_video(self, ref: np.ndarray, dec: np.ndarray, nb: int) -> dict[str, float]:
        n, hh, ww, _ = ref.shape; use_amp = self.dev.type == "cuda"; psnrs: list[float] = []; ssims: list[float] = []; lps: list[float] = []; tqs: list[float] = []
        for s in range(0, n, 16):
            mses = (torch.from_numpy(ref[s : s + 16]).to(self.dev, dtype=torch.float32) - torch.from_numpy(dec[s : s + 16]).to(self.dev, dtype=torch.float32)).pow(2).mean(dim=(1, 2, 3)).cpu().tolist()
            psnrs.extend(99.0 if m < 1e-6 else float(10.0 * math.log10((255.0**2) / m)) for m in mses)
        j30 = self._cvvdp_30fps_cached(ref, dec)
        pi = np.linspace(0, n - 1, min(n, self.paused_n), dtype=int)
        p_jods = self.cv_zoom.predict(torch.from_numpy(dec[pi]).to(self.dev, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0, torch.from_numpy(ref[pi]).to(self.dev, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0, dim_order="BCHW")[0].detach().float().view(-1).cpu().tolist()
        di, ti = np.linspace(0, n - 1, min(n, self.dense_n), dtype=int), np.linspace(0, n - 1, min(n, self.topiq_n), dtype=int)
        for s in range(0, len(di), 4):
            sl = di[s : s + 4]; rb, db = torch.from_numpy(ref[sl]).to(self.dev, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0, torch.from_numpy(dec[sl]).to(self.dev, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            ssims.extend(self.ssim_m(db, rb).detach().float().view(-1).cpu().tolist())
            with torch.amp.autocast("cuda", dtype=self.amp_dt, enabled=use_amp): lps.extend(self.lpips_m(db * 2.0 - 1.0, rb * 2.0 - 1.0).detach().float().view(-1).cpu().tolist())
        for s in range(0, len(ti), 2):
            sl = ti[s : s + 2]; tqs.extend(self._topiq_batch(torch.from_numpy(dec[sl]).to(self.dev, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0, torch.from_numpy(ref[sl]).to(self.dev, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0))
        if self.dev.type == "cuda": torch.cuda.empty_cache()
        return {"bpp": float(nb * 8.0 / float(n * hh * ww)), "mbps_30fps": float(nb * 8.0 / (n / 30.0) / 1e6), "psnr_db": float(np.mean(psnrs)), "psnr_worst_db": float(np.min(psnrs)),
                "ssim": float(np.mean(ssims)), "lpips": float(np.mean(lps)), "topiq_fr_pipal": float(np.mean(tqs)), "cvvdp_video_jod_30fps": j30, "cvvdp_paused_jod_mean": float(np.mean(p_jods)), "cvvdp_paused_jod_min": float(np.min(p_jods))}


def _log_tbl(L: int) -> np.ndarray: return np.exp(np.linspace(math.log(DCVC_SCALE_MIN), math.log(DCVC_SCALE_MAX), L)).astype(np.float64)
def _to_u(s: np.ndarray, L: int) -> np.ndarray: lm = math.log(DCVC_SCALE_MIN); return ((np.log(np.clip(s.astype(np.float64), DCVC_SCALE_MIN, DCVC_SCALE_MAX)) - lm) / (math.log(DCVC_SCALE_MAX) - lm)) * (L - 1.0)
def pg01_enc(u: np.ndarray, L: int, gs: int = 256, margin: float = 0.002) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    uf = u.ravel(); n, ng = uf.size, (uf.size + gs - 1) // gs; pad = ng * gs - n
    u2 = (np.pad(uf, (0, pad)) if pad else uf).reshape(ng, gs); act2 = u2 > margin; ph = np.zeros(ng, np.uint8); rem = act2.any(axis=1)
    for k in range(256):
        if not bool(rem.any()): break
        ids = np.flatnonzero(rem); v = u2[ids] + (k / 256.0)
        ok = ids[~(act2[ids] & (np.abs((v - np.floor(v)) - 0.5) < margin)).any(axis=1)]; ph[ok] = k; rem[ok] = False
    fb = int(rem.sum()); q = np.where(uf <= margin, 0, np.clip(np.floor(uf + np.repeat(ph.astype(np.float64) / 256.0, gs)[:n] + 0.5).astype(np.int32), 0, L - 1)).astype(np.uint8)
    oi = np.flatnonzero(np.repeat(rem, gs)[:n] & (uf > margin) & (np.abs((uf - np.floor(uf)) - 0.5) < margin)).astype(np.uint32) if fb else np.empty(0, np.uint32)
    zc = zstd.ZstdCompressor(level=6); phz = zc.compress(ph.tobytes())
    ovz = zc.compress(np.concatenate([oi[:1], oi[1:] - oi[:-1]]).tobytes() + q[oi].tobytes()) if oi.size else b""
    tr = struct.pack(">4sHHIII", b"PGV5", L, gs, len(phz), int(oi.size), len(ovz)) + phz + ovz
    return q, tr, {"zero_phase_pct": round(float((ph == 0).mean() * 100.0), 2), "fallback_groups": fb, "overrides": int(oi.size), "trailer_bytes": len(tr)}
def pg01_dec(u: np.ndarray, tr: bytes, margin: float) -> np.ndarray:
    mg, L, gs, pl, oc, ol = struct.unpack(">4sHHIII", tr[:20]); assert mg == b"PGV5"; zd = zstd.ZstdDecompressor()
    ph, uf = np.frombuffer(zd.decompress(tr[20 : 20 + pl]), np.uint8), u.ravel()
    q = np.where(uf <= margin, 0, np.clip(np.floor(uf + np.repeat(ph.astype(np.float64) / 256.0, gs)[: uf.size] + 0.5).astype(np.int32), 0, L - 1)).astype(np.uint8)
    if oc > 0: ov = zd.decompress(tr[20 + pl : 20 + pl + ol]); q[np.cumsum(np.frombuffer(ov[: oc * 4], np.uint32), dtype=np.uint64)] = np.frombuffer(ov[oc * 4 : oc * 5], np.uint8)
    return q
def _gauss_rans(syms: np.ndarray, idx: np.ndarray, tbl: np.ndarray, qg: Any, check: bool = False) -> bytes:
    st = tbl[idx]; c = constriction.stream.stack.AnsCoder(); c.encode_reverse(syms.astype(np.int32, copy=False), qg, np.zeros_like(st), st); b = c.get_compressed().tobytes()
    if check: assert np.array_equal(constriction.stream.stack.AnsCoder(np.frombuffer(b, np.uint32).copy()).decode(qg, np.zeros_like(st), st).astype(np.int8), syms)
    return b
def _shannon_y_bytes(syms: np.ndarray, stds: np.ndarray) -> float:
    from scipy.special import erfc; v, s, c = np.abs(syms.astype(np.float64)), np.maximum(stds.astype(np.float64), DCVC_SCALE_MIN), -(2.0**-0.5)
    return float(-np.sum(np.log2(np.maximum(0.5 * (erfc(c * ((0.5 - v) / s)) - erfc(c * ((-0.5 - v) / s))), 1e-12))) / 8.0)


@torch.no_grad()
def load_native_uf_intra(repo: Path, dev: torch.device) -> tuple[Any, dict[int, list[Any]]]:
    from huggingface_hub import hf_hub_download
    ckp = next((p for p in (REPO_ROOT / "models/base_weights/cvpr2026_image.pth.tar", Path.home() / ".cache/omnicodec/cvpr2026_image.pth.tar") if p.exists() and p.stat().st_size > 1e8), None) or Path(hf_hub_download("evan1liu/omnicodec-weights", "base_weights/cvpr2026_image.pth.tar"))
    sys.path.insert(0, str(repo)); from src.models.image_model import DMCI
    dmci = DMCI().to(dev).eval(); ck = torch.load(str(ckp), map_location="cpu", weights_only=False); sd = ck.get("state_dict", ck.get("net", ck)) if isinstance(ck, dict) else ck
    dmci.load_state_dict({k.removeprefix("module."): v.float() for k, v in sd.items() if isinstance(v, torch.Tensor)}, strict=True); sys.path.remove(str(repo)); return dmci, {}


@torch.no_grad()
def compress_native_uf_intra(dmci: Any, cat_cache: dict[int, list[Any]], rgb_u8: np.ndarray, qp: int, dev: torch.device) -> tuple[np.ndarray, torch.Tensor, int]:
    rp, oh, ow = pad_to_multiple_replicate(torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev), 64); x, qpt = rgb_to_ycbcr(rp) - 0.5, torch.tensor([qp], dtype=torch.long, device=dev)
    y = dmci.enc(x, dmci.index_select_dim0(dmci.q_scale_enc, qpt)); zh = torch.round(dmci.hyper_enc(y).float()).clamp(-DCVC_MAX_Z_SYM, DCVC_MAX_Z_SYM); ps = dmci.y_prior_fusion(dmci.hyper_dec(zh))[:, :, : y.shape[2], : y.shape[3]]
    _, yq, yh, sh = dmci.forward_prior_4x(y.float(), dmci.index_select_dim0(dmci.q_scale_y_enc, qpt).float(), dmci.index_select_dim0(dmci.q_scale_y_dec, qpt).float(), ps.float(), dmci.y_spatial_prior_reduction, dmci.y_spatial_prior_adaptor_1, dmci.y_spatial_prior_adaptor_2, dmci.y_spatial_prior_adaptor_3, dmci.y_spatial_prior)
    xh = dmci.dec(yh, dmci.index_select_dim0(dmci.q_scale_dec, qpt)); rec = (ycbcr_to_rgb(xh.float() + 0.5, clamp=True)[0, :, :oh, :ow].cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    if qp not in cat_cache:
        be = dmci.bit_estimator_z; g = torch.arange(-DCVC_MAX_Z_SYM, DCVC_MAX_Z_SYM + 1, dtype=torch.float64).view(1, 1, 1, -1).expand(1, be.channel, 1, -1)
        h_, b_, a_ = be.h[qp : qp + 1].detach().cpu().double(), be.b[qp : qp + 1].detach().cpu().double(), be.a[qp : qp + 1].detach().cpu().double()
        pmf = np.maximum((_bit_estimator_z_prob(g + 0.5, h_, b_, a_) - _bit_estimator_z_prob(g - 0.5, h_, b_, a_))[0, :, 0, :].numpy(), 1e-7)
        cat_cache[qp] = [constriction.stream.model.Categorical((pmf / pmf.sum(-1, keepdims=True)).astype(np.float32)[c], perfect=False) for c in range(pmf.shape[0])]
    zn = zh[0].to(torch.int8).cpu().numpy().astype(np.int32) + DCVC_MAX_Z_SYM; cz = constriction.stream.stack.AnsCoder()
    for c in range(zn.shape[0] - 1, -1, -1): cz.encode_reverse(zn[c].ravel(), cat_cache[qp][c])
    yb = _gauss_rans(yq.clamp(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM).to(torch.int8).cpu().numpy().ravel(), quantize_dcvc_scales_indices_gpu(sh).cpu().numpy().ravel(), DCVC_SCALE_TABLE, constriction.stream.model.QuantizedGaussian(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM))
    return rec, xh, 13 + len(cz.get_compressed().tobytes()) + len(yb)
@torch.no_grad()
def eval_dcvc_uf_seq(m: OmniVideoDCVCUF, fr: np.ndarray, qp: int, dev: torch.device, *, kf_mode: str, omni_kf: Any = None, dmci: Any = None, dmci_cat: Any = None, rint: int = 80, part_c: bool = False) -> dict[str, Any]:
    n = fr.shape[0]
    if kf_mode == "omni_v54":
        kfb, _ = omni_kf.compress_rgb_u8(fr[0], qp=max(0, min(7, int(round(qp / 63.0 * 6.0)) + 1)), use_roi=False); kfr, kfb_len = omni_kf.decompress_rgb_u8(kfb, use_refiner=False), len(kfb)
        m.set_keyframe_rgb(torch.from_numpy(kfr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev))
    else: kfr, xh_m05, kfb_len = compress_native_uf_intra(dmci, dmci_cat, fr[0], qp, dev); m.clear_dpb(); m.ref_feature = F.pixel_unshuffle(xh_m05.float().to(dev), 8)
    dec, tv4, tg, tz, ty4, tyg, pcs = [kfr], kfb_len, kfb_len, 0, 0, 0, []; nc, t64, t32 = (n - 1 + HT_FRAME_DELAY - 1) // HT_FRAME_DELAY, _log_tbl(64), _log_tbl(32)
    for ci in range(nc):
        f0, f1 = 1 + ci * HT_FRAME_DELAY, min(n, 1 + (ci + 1) * HT_FRAME_DELAY)
        ct = [torch.from_numpy(fr[f0 + i].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) for i in range(f1 - f0)]
        while len(ct) < HT_FRAME_DELAY: ct.append(ct[-1])
        do_rst = ((f0 + HT_FRAME_DELAY) % 32 == 1 if rint == 32 else (ci + 1) % 10 == 0) and (ci + 1 < nc); oh, ow = ct[0].shape[-2:]; x = torch.cat([rgb_to_ycbcr(pad_to_multiple_replicate(f.to(dev).float(), 64)[0]) - 0.5 for f in ct], 1)
        with m._deterministic_fp32_ctx():
            m._apply_feature_adaptor(); y = m.encoder(x, m.ctx, m._idx_qp(m.q_encoder, qp)); zh = torch.round(m.hyper_encoder(y).float()).clamp(-DCVC_MAX_Z_SYM, DCVC_MAX_Z_SYM)
            cp = m._res_prior_params(zh, m._idx_qp(m.q_feature, qp)); qe, qd, sc, mn = m._separate_prior_video(cp); cpr = m.y_spatial_prior_reduction(cp)
            ys, scf, mnf = y.float() * qe.float(), sc.float(), mn.float(); masks = m._get_masks_4x(1, ys.shape[1], ys.shape[2], ys.shape[3], dev)
            r0 = torch.round((ys - mnf) * masks[0]).clamp(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM) * masks[0]; ysf, rtot = (r0 + mnf) * masks[0], r0
            sp, scl, si128 = [r0[masks[0]].to(torch.int8).cpu().numpy()], [scf[masks[0]].cpu().numpy()], [quantize_dcvc_scales_indices_gpu(scf[masks[0]]).cpu().numpy()]
            for si, ad in enumerate((m.y_spatial_prior_adaptor_1, m.y_spatial_prior_adaptor_2, m.y_spatial_prior_adaptor_3), 1):
                mk = masks[si]; sk, mkt = m.y_spatial_prior(ad(torch.cat((ysf, cpr), 1))).chunk(2, 1); skf, mkf = sk.float(), mkt.float()
                rk = torch.round((ys - mkf) * mk).clamp(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM) * mk; ysf, rtot = ysf + (rk + mkf) * mk, rtot + rk
                sp.append(rk[mk].to(torch.int8).cpu().numpy()); scl.append(skf[mk].cpu().numpy()); si128.append(quantize_dcvc_scales_indices_gpu(skf[mk]).cpu().numpy())
            feat = m.decoder(ysf * qd.float(), m.ctx, m._idx_qp(m.q_decoder, qp)); xhs = m.recon_head(feat); m._set_ref_feature(feat, do_rst)
        zn = zh[0].to(torch.int8).cpu().numpy().astype(np.int32) + DCVC_MAX_Z_SYM; cz, cm = constriction.stream.stack.AnsCoder(), m._get_cat_models(qp)
        for c in range(zn.shape[0] - 1, -1, -1): cz.encode_reverse(zn[c].ravel(), cm[c])
        zb, r8 = len(cz.get_compressed().tobytes()), rtot[0].to(torch.int8).cpu().numpy(); y4b = encode_zd_video_y_v4(r8); syms, idx128 = np.concatenate(sp), np.concatenate(si128); ygb = _gauss_rans(syms, idx128, DCVC_SCALE_TABLE, m._qg_model, check=(ci == 0))
        if ci == 0: assert np.array_equal(decode_zd_video_y(y4b, r8.shape[1], r8.shape[2], m._qg_model).astype(np.int8), r8)
        tz += zb; ty4 += len(y4b); tyg += len(ygb); tv4 += 13 + zb + len(y4b); tg += 13 + zb + len(ygb)
        if part_c:
            sa = np.concatenate(scl); u64, u32 = _to_u(sa, 64), _to_u(sa, 32)
            i64a, tr64a, st64a = pg01_enc(u64, 64, 256, 0.002); b64a = len(_gauss_rans(syms, i64a, t64, m._qg_model, check=(ci == 0))) + len(tr64a)
            i64b, tr64b, st64b = pg01_enc(u64, 64, 128, 0.025); b64b = len(_gauss_rans(syms, i64b, t64, m._qg_model, check=(ci == 0))) + len(tr64b)
            i32b, tr32b, st32b = pg01_enc(u32, 32, 256, 0.015); b32b = len(_gauss_rans(syms, i32b, t32, m._qg_model, check=(ci == 0))) + len(tr32b)
            pcs.append({"sh_y": _shannon_y_bytes(syms, DCVC_SCALE_TABLE[idx128]), "t64a": 13 + zb + b64a, "tr64a": st64a["trailer_bytes"], "zp64a": st64a["zero_phase_pct"], "ov64a": st64a["overrides"],
                        "t64b": 13 + zb + b64b, "tr64b": st64b["trailer_bytes"], "t32b": 13 + zb + b32b, "tr32b": st32b["trailer_bytes"], "clamped_pct": float((sa <= DCVC_SCALE_MIN + 1e-4).mean() * 100.0), "nz_pct": float((syms != 0).mean() * 100.0)})
        for i in range(f1 - f0): dec.append((ycbcr_to_rgb(xhs[i].float() + 0.5, clamp=True)[0, :, :oh, :ow].cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
    m.clear_dpb(); return {"dec": np.stack(dec[:n], 0), "kf": kfb_len, "z": tz, "y4": ty4, "yg": tyg, "tv4": tv4, "tg": tg, "pcs": pcs}
@torch.no_grad()
def run_drift_probe(m: OmniVideoDCVCUF, fr: np.ndarray, dev: torch.device) -> dict[str, Any]:
    qp, kft = 36, torch.from_numpy(fr[0].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0); ch = [torch.from_numpy(fr[1 + i].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) for i in range(HT_FRAME_DELAY)]
    m.to(dev).eval(); m.set_keyframe_rgb(kft.to(dev)); x = torch.cat([rgb_to_ycbcr(pad_to_multiple_replicate(f.to(dev).float(), 64)[0]) - 0.5 for f in ch], 1)
    with m._deterministic_fp32_ctx():
        m._apply_feature_adaptor(); y = m.encoder(x, m.ctx, m._idx_qp(m.q_encoder, qp)); zh = torch.round(m.hyper_encoder(y).float()).clamp(-DCVC_MAX_Z_SYM, DCVC_MAX_Z_SYM).cpu()
        cp = m._res_prior_params(zh.to(dev), m._idx_qp(m.q_feature, qp)); qe, _, _, mn = m._separate_prior_video(cp); cpr = m.y_spatial_prior_reduction(cp); ys, mnf = y.float() * qe.float(), mn.float(); ms = m._get_masks_4x(1, ys.shape[1], ys.shape[2], ys.shape[3], dev)
        r0 = torch.round((ys - mnf) * ms[0]).clamp(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM) * ms[0]; ysf, rf = (r0 + mnf) * ms[0], r0.clone()
        for si, ad in enumerate((m.y_spatial_prior_adaptor_1, m.y_spatial_prior_adaptor_2, m.y_spatial_prior_adaptor_3), 1):
            mk = ms[si]; _, mkt = m.y_spatial_prior(ad(torch.cat((ysf, cpr), 1))).chunk(2, 1); rk = torch.round((ys - mkt.float()) * mk).clamp(-DCVC_MAX_Y_SYM, DCVC_MAX_Y_SYM) * mk; ysf, rf = ysf + (rk + mkt.float()) * mk, rf + rk
        rf = rf.cpu()
    m.clear_dpb()
    def _ds(rd: torch.device, dt: torch.dtype | None) -> np.ndarray:
        m.to(rd).eval(); m.set_keyframe_rgb(kft.to(rd)); ctx = torch.amp.autocast("cuda", dtype=dt, enabled=True) if (dt is not None and rd.type == "cuda") else m._deterministic_fp32_ctx()
        with ctx:
            m._apply_feature_adaptor(); cp = m._res_prior_params(zh.to(rd), m._idx_qp(m.q_feature, qp)); _, _, sc, mn = m._separate_prior_video(cp); cpr = m.y_spatial_prior_reduction(cp)
            rfd, scf, mnf = rf.to(rd), sc.float(), mn.float(); ms = m._get_masks_4x(1, HT_CH_Y, rf.shape[2], rf.shape[3], rd); ysf = (rfd * ms[0] + mnf) * ms[0]; out = [scf[ms[0]].cpu().numpy()]
            for si, ad in enumerate((m.y_spatial_prior_adaptor_1, m.y_spatial_prior_adaptor_2, m.y_spatial_prior_adaptor_3), 1):
                mk = ms[si]; sk, mkt = m.y_spatial_prior(ad(torch.cat((ysf, cpr), 1))).chunk(2, 1); ysf = ysf + (rfd * mk + mkt.float()) * mk; out.append(sk.float()[mk].cpu().numpy())
        m.clear_dpb(); return np.concatenate(out)
    s0 = _ds(dev, None); others = {"cpu_fp32": _ds(torch.device("cpu"), None), **({"cuda_fp16": _ds(dev, torch.float16)} if dev.type == "cuda" else {}), **({"cuda_bf16": _ds(dev, torch.bfloat16)} if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else {})}
    m.to(dev).eval(); u128, u64, u32 = _to_u(s0, 128), _to_u(s0, 64), _to_u(s0, 32); i64a, tr64a, st64a = pg01_enc(u64, 64, 256, 0.002); i64b, tr64b, st64b = pg01_enc(u64, 64, 128, 0.025); i32b, tr32b, st32b = pg01_enc(u32, 32, 256, 0.015)
    cmp = {nm: {"max_du64": round(float(np.abs(u64 - _to_u(so, 64)).max()), 6), "p999_du64": round(float(np.percentile(np.abs(u64 - _to_u(so, 64)), 99.9)), 6), "max_du32": round(float(np.abs(u32 - _to_u(so, 32)).max()), 6),
                "raw128_mis": int((np.round(u128) != np.round(_to_u(so, 128))).sum()), "raw64_mis": int((np.round(u64) != np.round(_to_u(so, 64))).sum()),
                "pg64_fp32_mis": int((i64a != pg01_dec(_to_u(so, 64), tr64a, 0.002)).sum()), "pg64_fp16_mis": int((i64b != pg01_dec(_to_u(so, 64), tr64b, 0.025)).sum()), "pg32_fp16_mis": int((i32b != pg01_dec(_to_u(so, 32), tr32b, 0.015)).sum())} for nm, so in others.items()}
    return {"n_elements": int(s0.size), "pg64_fp32_trailer": st64a, "pg64_fp16_trailer": st64b, "pg32_fp16_trailer": st32b, "vs_cuda_fp32": cmp}
def encode_classical(yp: Path, codec: str, par: int, nf: int, bs: Path, *, vvenc: str, svt: str, th: int) -> float:
    t0, tmp = time.perf_counter(), bs.with_name(bs.stem + ".tmp" + bs.suffix)
    if codec == "vvc_medium_low_delay": cmd = [vvenc, "--preset", "medium", "-i", str(yp), "-s", f"{W}x{H}", "-c", "yuv420", "--internal-bitdepth", "10", "-r", "30", "-f", str(nf), "-q", str(par), "-t", str(th), "-v", "1", "-rt", "none", "-ip", str(nf), "--additional", "PicReordering=0:LookAhead=0:POC0IDR=1:GOPSize=8", "-o", str(tmp)]
    elif codec == "vvc_medium_random_access": cmd = [vvenc, "--preset", "medium", "-i", str(yp), "-s", f"{W}x{H}", "-c", "yuv420", "--internal-bitdepth", "10", "-r", "30", "-f", str(nf), "-q", str(par), "-t", str(th), "-v", "1", "-rt", "cra", "-ip", str(nf), "-o", str(tmp)]
    elif codec in ("svt_av1_ld", "svt_av1_ra"):
        if shutil.which(svt): cmd = [svt, "-i", str(yp), "-w", str(W), "-h", str(H), "--fps-num", "30", "--fps-denom", "1", "--input-depth", "8", "-n", str(nf), "--preset", "6", "--crf", str(par), "--keyint", str(nf), "--lp", str(max(2, th)), "-b", str(tmp)] + (["--pred-struct", "1", "--lookahead", "0"] if codec == "svt_av1_ld" else [])
        else: cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "30", "-i", str(yp), "-frames:v", str(nf), "-c:v", "libsvtav1", "-preset", "6", "-crf", str(par), "-g", str(nf)] + (["-svtav1-params", "pred-struct=1:lookahead=0"] if codec == "svt_av1_ld" else []) + [str(tmp)]
    else: cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "30", "-i", str(yp), "-frames:v", str(nf), "-c:v", "libx265", "-preset", "medium", "-crf", str(par), "-x265-params", f"keyint={nf}:min-keyint={nf}:scenecut=0:log-level=error:pools={max(1, th)}", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0: raise RuntimeError(f"{codec} p={par}: {(r.stderr or r.stdout)[-300:]}")
    tmp.replace(bs); return time.perf_counter() - t0
def decode_classical(bs: Path, codec: str, nf: int, vvdec: str) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    if codec.startswith("vvc_") and shutil.which(vvdec):
        with tempfile.TemporaryDirectory() as td:
            dy = Path(td) / "d.yuv"; r = subprocess.run([vvdec, "-b", str(bs), "-o", str(dy), "-v", "1"], capture_output=True, text=True)
            if r.returncode != 0 or not dy.exists(): raise RuntimeError(f"vvdec: {r.stderr[-250:]}")
            dt = time.perf_counter() - t0; return read_yuv_bt709_rgb_u8(dy, W, H, nf), dt
    rgb = read_yuv_bt709_rgb_u8(bs, W, H, nf, is_bs=True); return rgb, time.perf_counter() - t0
def run_ext_dcvc(kind: str, repo: Path, ck_i: Path, ck_p: Path, seqs: list[tuple[str, Path]], nf: int, wd: Path) -> Path:
    wd.mkdir(parents=True, exist_ok=True); (wd / "seqs.json").write_text(json.dumps([[s, str(p)] for s, p in seqs])); oj, hp = wd / f"{kind}_out.json", wd / f"run_{kind}.py"
    if kind == "dcvc_rt":
        code = f"""import gc,io,json,sys;from pathlib import Path;import numpy as np,torch,torch.nn.functional as F
sys.path[:0]=[{str(repo/'DCVC-family/DCVC-RT')!r},{str(REPO_ROOT)!r}]
from src.models.image_model import DMCI;from src.models.video_model import DMC;from src.utils.common import get_state_dict;from src.utils.stream_helper import SPSHelper,write_sps,write_ip;from src.utils.transforms import rgb2ycbcr,ycbcr2rgb
from benchmarks.eval_video_fullrigor_baselines import FullRigorVideoScorer,read_yuv_bt709_rgb_u8
dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");inet,pnet=DMCI().to(dev).eval(),DMC().to(dev).eval()
inet.load_state_dict(get_state_dict({str(ck_i)!r}));inet.update();pnet.load_state_dict(get_state_dict({str(ck_p)!r}));pnet.update(force_zero_thres=0.12)
if dev.type=="cuda":inet.half();pnet.half()
inet.set_use_two_entropy_coders(True);pnet.set_use_two_entropy_coders(True);sc=FullRigorVideoScorer(dev,12,8,16);pr,pb=DMCI.get_padding_size(1080,1920,16);imap=[0,1,0,2,0,2,0,2];cd=Path({str(wd/'c')!r});cd.mkdir(exist_ok=True);res={{str(q):[] for q in {list(QPS_5)!r}}}
for sn,yp in json.loads(Path({str(wd/'seqs.json')!r}).read_text()):
    ref=None
    for q in {list(QPS_5)!r}:
        cf=cd/f"{{sn}}_{{q}}.json"
        if cf.exists():res[str(q)].append(json.loads(cf.read_text()));continue
        if ref is None:ref=read_yuv_bt709_rgb_u8(Path(yp),1920,1080,{nf})
        ob,sh,decs,lq=io.BytesIO(),SPSHelper(),[],0;pnet.set_curr_poc(0)
        with torch.no_grad():
            for fi in range({nf}):
                x=rgb2ycbcr(torch.from_numpy(ref[fi].astype(np.float32)/255.0).permute(2,0,1).unsqueeze(0).to(dev));x=x.half() if dev.type=="cuda" else x;xp=F.pad(x,(0,pr,0,pb),mode="replicate")
                if fi==0:cq,sps,enc,isi=q,{{"sps_id":-1,"height":1080,"width":1920,"ec_part":1,"use_ada_i":0}},inet.compress(xp,q),True;pnet.clear_dpb();pnet.add_ref_frame(None,enc["x_hat"]);xh=enc["x_hat"]
                else:
                    uai=1 if(fi%64==1)else 0
                    if uai:pnet.prepare_feature_adaptor_i(lq)
                    cq=pnet.shift_qp(q,imap[fi%8]);sps={{"sps_id":-1,"height":1080,"width":1920,"ec_part":1,"use_ada_i":uai}};enc=pnet.compress(xp,cq);lq,isi=cq,False;xh=pnet.dpb[0].frame
                    if xh is None:xh=pnet.recon_generation_net(pnet.dpb[0].feature,pnet.q_recon[cq:cq+1]);pnet.dpb[0].frame=xh
                sid,nw=sh.get_sps_id(sps);sps["sps_id"]=sid
                if nw:write_sps(ob,sps)
                write_ip(ob,isi,sid,cq,enc["bit_stream"]);decs.append((ycbcr2rgb(xh[:,:,:1080,:1920].float(),clamp=True)[0].cpu().permute(1,2,0).numpy()*255.0).round().clip(0,255).astype(np.uint8))
        r=sc.score_video(ref,np.stack(decs,0),ob.getbuffer().nbytes);r["seq"]=sn;cf.write_text(json.dumps(r,separators=(",",":")));res[str(q)].append(r);del decs;print(f"  [DCVC-RT {{sn:22s}} q={{q:2d}}] bpp={{r['bpp']:.4f}} PSNR={{r['psnr_db']:.2f}} TOPIQ={{r['topiq_fr_pipal']:.4f}} JOD30={{r['cvvdp_video_jod_30fps']:.3f}}",flush=True)
    del ref;gc.collect()
Path({str(oj)!r}).write_text(json.dumps({{"meta":{{"real_bitstream":True}},"results":res}},separators=(",",":")))"""
    else: raise ValueError(f"Unsupported external DCVC kind: {kind}")
    hp.write_text(code); subprocess.run([sys.executable, str(hp)], check=True); return oj


def _flush_payload(payload: dict[str, Any], datasets: list[tuple[str, list[tuple[str, Path]]]], sc_dir: Path, out_p: Path, t0: float) -> None:
    all_specs = [("omni_video_v54", "qp", QPS_5), ("omni_video_v54_gauss_rans", "qp", QPS_5), ("stock_dcvc_uf_htl_native_intra", "qp", QPS_5), ("stock_dcvc_uf_htl_native_intra_v4rans", "qp", QPS_5),
                 ("stock_dcvc_uf_htl_omni_kf", "qp", QPS_5), ("stock_dcvc_uf_htl_omni_kf_gauss_rans", "qp", QPS_5), ("dcvc_rt_cvpr2025", "qp", QPS_5), ("dcvc_fm_cvpr2024", "qp", QPS_5),
                 ("vvc_medium_low_delay", "qp", VVC_LD_QPS), ("vvc_medium_random_access", "qp", VVC_RA_QPS), ("svt_av1_ld", "crf", SVT_CRFS), ("svt_av1_ra", "crf", SVT_CRFS), ("x265_medium", "crf", X265_CRFS)]
    for dn, seqs in datasets:
        curves: dict[str, list[dict]] = {}
        for cn, pn, pars in all_specs:
            c = []
            for p in pars:
                rs = [json.loads((sc_dir / dn / cn / f"{sn}_{p}.json").read_text()) for sn, _ in seqs if (sc_dir / dn / cn / f"{sn}_{p}.json").exists()]
                if rs:
                    pt = {pn: int(p), "n_seqs": len(rs), **{k: round(float(np.mean([r[k] for r in rs])), 4) for k in SKEYS if k in rs[0]}}
                    for ek in ("enc_s", "dec_s"):
                        if ek in rs[0]: pt[f"mean_{ek}_96f"] = round(float(np.mean([r[ek] for r in rs])), 2)
                    c.append(pt)
            if len(c) >= 3: curves[cn] = c
        bdr, bdr_d = {}, {}
        pairs = [(t, r) for t in ("omni_video_v54", "omni_video_v54_gauss_rans", "stock_dcvc_uf_htl_native_intra") for r in curves if t in curves and t != r] + [
            (t, r) for t, r in (("vvc_medium_random_access", "vvc_medium_low_delay"), ("dcvc_rt_cvpr2025", "vvc_medium_low_delay"), ("dcvc_fm_cvpr2024", "vvc_medium_low_delay"), ("stock_dcvc_uf_htl_native_intra", "dcvc_rt_cvpr2025")) if t in curves and r in curves]
        for t, r in pairs:
            k = f"{t}_vs_{r}"
            if k in bdr: continue
            fl, dt = {}, {}
            for mk, lib in MSPECS:
                bv, os_, of_ = bd_rate_pchip_checked([x["bpp"] for x in curves[r]], [x[mk] for x in curves[r]], [x["bpp"] for x in curves[t]], [x[mk] for x in curves[t]], lower_is_better=lib, min_overlap_frac=0.05)
                fl[mk], dt[mk] = bv, {"bd_rate_pct": bv, "overlap_span": os_, "overlap_frac": of_}
            bdr[k], bdr_d[k] = fl, dt
        payload["datasets"][dn] = {"n_sequences": len(seqs), "sequences": [s for s, _ in seqs], "curves": curves, "bd_rate_pct": bdr, "bd_rate_detailed": bdr_d}
    payload["total_elapsed_s"] = round(time.perf_counter() - t0, 1); out_p.parent.mkdir(parents=True, exist_ok=True); out_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f">>> FLUSHED {out_p} ({out_p.stat().st_size} bytes, {payload['total_elapsed_s']}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    for f, d, t in (("--data-root", "/workspace/data/video_fullrigor", str), ("--cache-dir", "/workspace/cache_video_fullrigor", str), ("--dcvc-repo", "/workspace/microsoft_dcvc", str), ("--dcvc-ckpt-dir", "/workspace/dcvc_baselines", str),
                    ("--out-json", str(OUT_PATH), str), ("--n-frames", 96, int), ("--mcl-seqs", 15, int), ("--paused-count", 12, int), ("--topiq-frames", 12, int), ("--dense-frames", 24, int),
                    ("--vvenc", "vvencapp", str), ("--vvdec", "vvdecapp", str), ("--svt-bin", "SvtAv1EncApp", str), ("--cpu-workers", max(2, (os.cpu_count() or 8) // 2), int), ("--threads-per-worker", 2, int)): ap.add_argument(f, type=t, default=d)
    for f in ("--skip-dcvc-uf", "--skip-external-neural", "--skip-classical", "--skip-dcvc-fm", "--no-uvg"): ap.add_argument(f, action="store_true")
    a = ap.parse_args(); t0 = time.perf_counter(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root, cdir, nf, out_p = Path(a.data_root), Path(a.cache_dir), int(a.n_frames), Path(a.out_json); sc_dir, bs_dir = cdir / "scores", cdir / "bitstreams"; sc_dir.mkdir(parents=True, exist_ok=True); bs_dir.mkdir(parents=True, exist_ok=True)
    _uvm.DATA_ROOT = root; uvg = [] if a.no_uvg else [(s, p) for s, p in _uvm.ensure_uvg(nf)]
    mcl = sorted(((s.removesuffix(f"_{nf}f"), p) for s, p in _uvm.ensure_mcl_jcv(a.mcl_seqs, nf)), key=lambda x: x[0]) if a.mcl_seqs > 0 else []
    datasets = ([("uvg_7x1080p", uvg)] if uvg else []) + ([(f"mcl_jcv_{len(mcl)}x1080p", mcl)] if mcl else [])
    payload: dict[str, Any] = {
        "benchmark": "track5_video_fullrigor_vvc_medium_neural_2026",
        "protocol": {"color_matrix": "ITU-R BT.709 (ffmpeg accurate_rnd+full_chroma_int)", "n_frames": nf, "cvvdp_30fps": f"full {nf}f (0..{nf-1})", "cvvdp_paused": f"{a.paused_count}f across 0..{nf-1} (ppd=24)",
                     "ssim_lpips": f"native {W}x{H} {a.dense_frames}f evenly across 0..{nf-1}", "topiq_frames": f"{a.topiq_frames}f across 0..{nf-1}", "bd_rate": "Pareto-pruned PCHIP min_overlap_frac=0.05",
                     "qp_neural": list(QPS_5), "vvc_preset": "medium", "vvc_ld_qps": list(VVC_LD_QPS), "vvc_ra_qps": list(VVC_RA_QPS), "svt_crfs": list(SVT_CRFS), "x265_crfs": list(X265_CRFS)},
        "environment": {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(dev), "platform": f"{platform.system()}-{platform.machine()}", "cpus": os.cpu_count(),
                        "vvenc": _cmd_line([a.vvenc, "--version"]), "vvdec": _cmd_line([a.vvdec, "--version"]), "svt_av1": _cmd_line([a.svt_bin, "--version"]) or _cmd_line(["ffmpeg", "-version"]), "x265": _cmd_line(["x265", "--version"]) or "ffmpeg-libx265"},
        "datasets": {}, "part_c_quantized_scale_gauss_rans_audit": {}, "external_neural_meta": {},
    }
    scorer = FullRigorVideoScorer(dev, a.paused_count, a.topiq_frames, a.dense_frames); payload["protocol"]["topiq_mode"] = scorer.topiq_mode
    cls_specs = [("vvc_medium_low_delay", "qp", VVC_LD_QPS, ".266"), ("vvc_medium_random_access", "qp", VVC_RA_QPS, ".266"), ("svt_av1_ld", "crf", SVT_CRFS, ".ivf"), ("svt_av1_ra", "crf", SVT_CRFS, ".ivf"), ("x265_medium", "crf", X265_CRFS, ".hevc")]
    pool, futs = (None, {})
    if not a.skip_classical:
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.cpu_workers))
        for dn, seqs in datasets:
            for cn, _, pars, ext in cls_specs:
                for sn, yp in seqs:
                    for p in pars:
                        if (sc_dir / dn / cn / f"{sn}_{p}.json").exists(): continue
                        bp = bs_dir / dn / cn / f"{sn}_{p}{ext}"; bp.parent.mkdir(parents=True, exist_ok=True)
                        if not (bp.exists() and bp.stat().st_size > 0): futs[(dn, cn, sn, p)] = pool.submit(encode_classical, yp, cn, p, nf, bp, vvenc=a.vvenc, svt=a.svt_bin, th=max(1, a.threads_per_worker))
    if not a.skip_dcvc_uf:
        ensure_pulse_importable(); from codec.checkpoint import load_model; from huggingface_hub import hf_hub_download
        okf, (dmci, dmci_cat) = OmniImageV5PulseROI(load_model(ensure_omni_v54_bundle_dir(), device=dev, entropy=True)).to(dev).eval(), load_native_uf_intra(Path(a.dcvc_repo), dev)
        v54_p = REPO_ROOT / "models/omni_video_dcvc_uf.pt"
        if not v54_p.exists(): v54_p.parent.mkdir(parents=True, exist_ok=True); hf_hub_download("evan1liu/omnicodec-weights", "omni_video_dcvc_uf.pt", repo_type="model", local_dir=str(v54_p.parent))
        v54_m, st_m = OmniVideoDCVCUF.load_checkpoint(v54_p, device=dev), OmniVideoDCVCUF("htl").to(dev).eval(); st_m.load_pretrained_microsoft(ensure_pretrained_dcvc_uf("htl"))
        dp = cdir / "drift_probe.json"; dr = json.loads(dp.read_text()) if dp.exists() else run_drift_probe(v54_m, read_yuv_bt709_rgb_u8((uvg or mcl)[0][1], W, H, nf), dev)
        if not dp.exists(): dp.write_text(json.dumps(dr, separators=(",", ":")))
        payload["part_c_quantized_scale_gauss_rans_audit"]["cross_precision_drift_probe"] = dr; print(f"  [DriftProbe] {dr['vs_cuda_fp32']}", flush=True)
        for dn, seqs in datasets:
            runs = [("omni_video_v54", "omni_video_v54_gauss_rans", v54_m, "omni_v54", 80, True), ("stock_dcvc_uf_htl_native_intra_v4rans", "stock_dcvc_uf_htl_native_intra", st_m, "native_intra", 32, False)] + ([("stock_dcvc_uf_htl_omni_kf", "stock_dcvc_uf_htl_omni_kf_gauss_rans", st_m, "omni_v54", 80, False)] if dn == "uvg_7x1080p" else [])
            pc_by_q: dict[int, list[dict]] = {q: [] for q in QPS_5}
            for sn, yp in seqs:
                need = any(not (sc_dir / dn / b / f"{sn}_{q}.json").exists() or not (sc_dir / dn / g / f"{sn}_{q}.json").exists() or (pc and not (sc_dir / dn / "part_c" / f"{sn}_{q}.json").exists()) for b, g, _, _, _, pc in runs for q in QPS_5)
                ref = read_yuv_bt709_rgb_u8(yp, W, H, nf) if need else None
                for bt, gt, mod, km, ri, do_pc in runs:
                    for sub in (bt, gt) + (("part_c",) if do_pc else ()): (sc_dir / dn / sub).mkdir(parents=True, exist_ok=True)
                    for q in QPS_5:
                        bf, gf, pf = sc_dir / dn / bt / f"{sn}_{q}.json", sc_dir / dn / gt / f"{sn}_{q}.json", sc_dir / dn / "part_c" / f"{sn}_{q}.json"
                        if bf.exists() and gf.exists() and (not do_pc or pf.exists()):
                            if do_pc: pc_by_q[q].append(json.loads(pf.read_text()))
                            continue
                        ev = eval_dcvc_uf_seq(mod, ref, q, dev, kf_mode=km, omni_kf=okf, dmci=dmci, dmci_cat=dmci_cat, rint=ri, part_c=(do_pc and dn == "uvg_7x1080p"))
                        sv4 = scorer.score_video(ref, ev["dec"], ev["tv4"]); sg = {**sv4, "bpp": float(ev["tg"] * 8.0 / float(nf * H * W)), "mbps_30fps": float(ev["tg"] * 8.0 / (nf / 30.0) / 1e6)}
                        bf.write_text(json.dumps(sv4, separators=(",", ":"))); gf.write_text(json.dumps(sg, separators=(",", ":")))
                        if do_pc:
                            pr = {"seq": sn, "qp": q, "kf": ev["kf"], "z": ev["z"], "y4": ev["y4"], "yg": ev["yg"], "tv4": ev["tv4"], "tg": ev["tg"]}
                            if ev["pcs"]:
                                cs = ev["pcs"]; pr.update({"sh_y": sum(x["sh_y"] for x in cs), "t64a": ev["kf"] + sum(x["t64a"] for x in cs), "tr64a": sum(x["tr64a"] for x in cs), "zp64a": float(np.mean([x["zp64a"] for x in cs])),
                                                           "ov64a": sum(x["ov64a"] for x in cs), "t64b": ev["kf"] + sum(x["t64b"] for x in cs), "tr64b": sum(x["tr64b"] for x in cs), "t32b": ev["kf"] + sum(x["t32b"] for x in cs), "tr32b": sum(x["tr32b"] for x in cs), "clamped_pct": float(np.mean([x["clamped_pct"] for x in cs])), "nz_pct": float(np.mean([x["nz_pct"] for x in cs]))})
                            pf.write_text(json.dumps(pr, separators=(",", ":"))); pc_by_q[q].append(pr)
                        print(f"  [{dn} {bt:36s} {sn:20s} q={q:2d}] v4={sv4['bpp']:.4f} g128={sg['bpp']:.4f} PSNR={sv4['psnr_db']:.2f} TOPIQ={sv4['topiq_fr_pipal']:.4f} JOD30={sv4['cvvdp_video_jod_30fps']:.3f}", flush=True)
                        del ev
                del ref; gc.collect()
            srows = []
            for q in QPS_5:
                rs = pc_by_q[q]
                if not rs: continue
                m_tv4, m_tg, m_z, m_y4, m_yg, m_kf = [float(np.mean([r[k] for r in rs])) for k in ("tv4", "tg", "z", "y4", "yg", "kf")]
                row = {"qp": q, "n_seqs": len(rs), "v4_bpp": round(m_tv4 * 8 / (nf * H * W), 5), "g128_bpp": round(m_tg * 8 / (nf * H * W), 5), "kf_b": round(m_kf, 1), "z_b": round(m_z, 1), "y4_b": round(m_y4, 1), "yg_b": round(m_yg, 1),
                       "y_only_save_pct": round((1 - m_yg / max(m_y4, 1)) * 100, 2), "p_chunk_save_pct": round((1 - (m_z + m_yg) / max(m_z + m_y4, 1)) * 100, 2), "total_save_pct": round((1 - m_tg / max(m_tv4, 1)) * 100, 2)}
                if "t64a" in rs[0]:
                    m64a, m64b, m32b, msh = [float(np.mean([r[k] for r in rs])) for k in ("t64a", "t64b", "t32b", "sh_y")]
                    row.update({"rans_vs_shannon_pct": round((m_yg / max(msh, 1) - 1) * 100, 2), "pg64_fp32_save_pct": round((1 - m64a / max(m_tv4, 1)) * 100, 2), "pg64_fp32_tr_pct": round(float(np.mean([r["tr64a"] for r in rs])) / max(m64a, 1) * 100, 3),
                                "pg64_fp32_zero_ph_pct": round(float(np.mean([r["zp64a"] for r in rs])), 2), "pg64_fp16_save_pct": round((1 - m64b / max(m_tv4, 1)) * 100, 2), "pg64_fp16_tr_pct": round(float(np.mean([r["tr64b"] for r in rs])) / max(m64b, 1) * 100, 3),
                                "pg32_fp16_save_pct": round((1 - m32b / max(m_tv4, 1)) * 100, 2), "pg32_fp16_tr_pct": round(float(np.mean([r["tr32b"] for r in rs])) / max(m32b, 1) * 100, 3), "clamped_floor_pct": round(float(np.mean([r["clamped_pct"] for r in rs])), 2), "nz_r_pct": round(float(np.mean([r["nz_pct"] for r in rs])), 3)})
                srows.append(row)
            payload["part_c_quantized_scale_gauss_rans_audit"][dn] = {"by_qp": srows, "mean_total_save_g128_pct": round(float(np.mean([x["total_save_pct"] for x in srows])), 2) if srows else None,
                                                                      "mean_p_chunk_save_g128_pct": round(float(np.mean([x["p_chunk_save_pct"] for x in srows])), 2) if srows else None,
                                                                      "mean_pg64_fp32_save_pct": round(float(np.mean([x["pg64_fp32_save_pct"] for x in srows])), 2) if (srows and "pg64_fp32_save_pct" in srows[0]) else None,
                                                                      "mean_pg64_fp16_save_pct": round(float(np.mean([x["pg64_fp16_save_pct"] for x in srows])), 2) if (srows and "pg64_fp16_save_pct" in srows[0]) else None,
                                                                      "mean_pg32_fp16_save_pct": round(float(np.mean([x["pg32_fp16_save_pct"] for x in srows])), 2) if (srows and "pg32_fp16_save_pct" in srows[0]) else None}
            _flush_payload(payload, datasets, sc_dir, out_p, t0)
        del okf, dmci, v54_m, st_m; gc.collect()
        if dev.type == "cuda": torch.cuda.empty_cache()
    if not a.skip_external_neural and Path(a.dcvc_repo).exists():
        payload["external_neural_meta"]["dcvc_commit"] = _cmd_line(["git", "-C", a.dcvc_repo, "rev-parse", "--short", "HEAD"])
        del scorer; gc.collect()
        if dev.type == "cuda": torch.cuda.empty_cache()
        for kind, cn, f1, f2 in (("dcvc_rt", "dcvc_rt_cvpr2025", "cvpr2025_image.pth.tar", "cvpr2025_video.pth.tar"),) + (() if a.skip_dcvc_fm else (("dcvc_fm", "dcvc_fm_cvpr2024", "cvpr2024_image.pth.tar", "cvpr2024_video.pth.tar"),)):
            p1, p2 = Path(a.dcvc_ckpt_dir) / f1, Path(a.dcvc_ckpt_dir) / f2
            if not (p1.exists() and p2.exists()): payload["external_neural_meta"][kind] = "missing checkpoints"; continue
            for dn, seqs in datasets:
                try:
                    oj = run_ext_dcvc(kind, Path(a.dcvc_repo), p1, p2, seqs, nf, cdir / f"ext_{kind}" / dn); d_ext = json.loads(oj.read_text()); (sc_dir / dn / cn).mkdir(parents=True, exist_ok=True)
                    for qs, rs in d_ext["results"].items():
                        for r in rs: (sc_dir / dn / cn / f"{r['seq']}_{qs}.json").write_text(json.dumps(r, separators=(",", ":")))
                    payload["external_neural_meta"][f"{kind}_{dn}"] = f"ok ({d_ext['meta']})"
                except Exception as exc: payload["external_neural_meta"][f"{kind}_{dn}"] = f"err: {exc}"; print(f"  [{kind} {dn} ERR] {exc}", flush=True)
                _flush_payload(payload, datasets, sc_dir, out_p, t0)
        scorer = FullRigorVideoScorer(dev, a.paused_count, a.topiq_frames, a.dense_frames)
    if not a.skip_classical:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as dpool:
            for dn, seqs in datasets:
                for sn, yp in seqs:
                    todo = [(cn, p, bs_dir / dn / cn / f"{sn}_{p}{ext}", sc_dir / dn / cn / f"{sn}_{p}.json") for cn, _, pars, ext in cls_specs for p in pars if not (sc_dir / dn / cn / f"{sn}_{p}.json").exists()]
                    if not todo: continue
                    ref = read_yuv_bt709_rgb_u8(yp, W, H, nf)
                    def _prep(it):
                        cn_, p_, bp_, _ = it
                        es_ = futs[(dn, cn_, sn, p_)].result() if (dn, cn_, sn, p_) in futs else (float(bp_.with_suffix(".enc_s").read_text()) if bp_.with_suffix(".enc_s").exists() else (0.0 if (bp_.exists() and bp_.stat().st_size > 0) else encode_classical(yp, cn_, p_, nf, bp_, vvenc=a.vvenc, svt=a.svt_bin, th=max(1, a.threads_per_worker))))
                        return (es_, *decode_classical(bp_, cn_, nf, a.vvdec))
                    pfut = dpool.submit(_prep, todo[0])
                    for idx, it in enumerate(todo):
                        cn, p, bp, sf = it; sf.parent.mkdir(parents=True, exist_ok=True); es, du, ds = pfut.result()
                        if idx + 1 < len(todo): pfut = dpool.submit(_prep, todo[idx + 1])
                        r = scorer.score_video(ref, du, int(bp.stat().st_size)); r["enc_s"], r["dec_s"] = round(es, 2), round(ds, 2); sf.write_text(json.dumps(r, separators=(",", ":"))); del du
                        print(f"  [{dn} {cn:24s} {sn:20s} p={p:2d}] bpp={r['bpp']:.4f} PSNR={r['psnr_db']:.2f} TOPIQ={r['topiq_fr_pipal']:.4f} JOD30={r['cvvdp_video_jod_30fps']:.3f}", flush=True)
                    del ref; gc.collect()
                _flush_payload(payload, datasets, sc_dir, out_p, t0)
        if pool is not None: pool.shutdown(wait=True)
    _flush_payload(payload, datasets, sc_dir, out_p, t0)


if __name__ == "__main__":
    main()
