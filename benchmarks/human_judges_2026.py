"""Unified 2025-2026 Perceptual & Objective Evaluation Toolkit for OmniCodec (ColorVideoVDP, TOPIQ-FR-PIPAL, Audiobox Aesthetics, Objective Audio Metrics)."""

from __future__ import annotations

import importlib.util
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image

AUDIOBOX_MODEL_ID = "facebook/audiobox-aesthetics"


def _pil_to_bchw(img: Image.Image, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)


# ---------------------------------------------------------------------------
# 1. Image Judges: ColorVideoVDP (std + zoom 1:1), TOPIQ-FR-PIPAL, DeQA-Score, VisualQuality-R1
# ---------------------------------------------------------------------------


class ColorVideoVDPJudge:
    """Human psychophysics JOD/JND judge at both standard 4K (ppd=60) and 1:1 zoom (ppd=24, JPEG AIC2026 proxy)."""

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self._cv_std: Any | None = None
        self._cv_zoom: Any | None = None
        self._init_error: str | None = None

    def _ensure_loaded(self) -> bool:
        if self._cv_std is not None:
            return True
        if self._init_error is not None:
            return False
        try:
            import pycvvdp

            self._cv_std = pycvvdp.cvvdp(display_name="standard_4k", device=self.device)
            try:
                disp_z = pycvvdp.vvdp_display_geometry([3840, 2160], ppd=24.0)
                self._cv_zoom = pycvvdp.cvvdp(display_name="standard_4k", display_geometry=disp_z, device=self.device)
            except Exception:
                self._cv_zoom = pycvvdp.cvvdp(display_name="standard_4k", device=self.device)
                try:
                    self._cv_zoom.display_geometry.ppd = 24.0
                except Exception:
                    pass
            return True
        except Exception as exc:
            self._init_error = str(exc)
            return False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    @torch.no_grad()
    def score_image(self, ref_img: Image.Image, dec_img: Image.Image) -> dict[str, float | None]:
        if not self._ensure_loaded():
            return {"cvvdp_jod_std": None, "cvvdp_jod_zoom": None}
        if dec_img.size != ref_img.size:
            dec_img = dec_img.resize(ref_img.size, Image.Resampling.LANCZOS)
        t_ref = _pil_to_bchw(ref_img, self.device)
        t_dec = _pil_to_bchw(dec_img, self.device)
        j_std, _ = self._cv_std.predict(t_dec, t_ref, dim_order="BCHW")
        j_zoom, _ = self._cv_zoom.predict(t_dec, t_ref, dim_order="BCHW")
        return {
            "cvvdp_jod_std": round(float(j_std.item()), 3),
            "cvvdp_jod_zoom": round(float(j_zoom.item()), 3),
        }

    @torch.no_grad()
    def score_video(
        self,
        ref_frames: list[Image.Image] | list[np.ndarray],
        dec_frames: list[Image.Image] | list[np.ndarray],
        fps: float = 30.0,
        paused_sample_count: int = 8,
    ) -> dict[str, float | None]:
        """Compute 30 fps spatiotemporal ColorVideoVDP JOD AND worst/mean paused-frame 1:1 JOD."""
        if not self._ensure_loaded() or not ref_frames or not dec_frames:
            return {
                "cvvdp_video_jod_30fps": None,
                "cvvdp_paused_jod_mean": None,
                "cvvdp_paused_jod_min": None,
            }
        n = min(len(ref_frames), len(dec_frames))
        ref_np = [
            np.asarray(f.convert("RGB") if isinstance(f, Image.Image) else f, dtype=np.float32) / 255.0
            for f in ref_frames[:n]
        ]
        dec_np = [
            np.asarray(f.convert("RGB") if isinstance(f, Image.Image) else f, dtype=np.float32) / 255.0
            for f in dec_frames[:n]
        ]
        # Stack (1, 3, T, H, W) for spatiotemporal 30fps evaluation (cap T <= 24 frames for VRAM safety)
        t_vid = min(n, 24)
        o_vid = torch.from_numpy(np.stack(ref_np[:t_vid], axis=0)).permute(3, 0, 1, 2).unsqueeze(0).to(self.device)
        r_vid = torch.from_numpy(np.stack(dec_np[:t_vid], axis=0)).permute(3, 0, 1, 2).unsqueeze(0).to(self.device)
        if r_vid.shape[-2:] != o_vid.shape[-2:]:
            r_vid = F.interpolate(
                r_vid.permute(0, 2, 1, 3, 4).reshape(-1, 3, *r_vid.shape[-2:]),
                size=o_vid.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).reshape(1, t_vid, 3, *o_vid.shape[-2:]).permute(0, 2, 1, 3, 4)

        vid_jod, _ = self._cv_std.predict(r_vid, o_vid, dim_order="BCFHW", frames_per_second=float(fps))

        # Paused-frame inspection across evenly spaced frames (directly catches Issue #167 frame dips!)
        idxs = np.linspace(0, n - 1, min(n, max(1, paused_sample_count)), dtype=int)
        paused_jods: list[float] = []
        for fi in idxs:
            o_f = torch.from_numpy(ref_np[fi]).permute(2, 0, 1).unsqueeze(0).to(self.device)
            r_f = torch.from_numpy(dec_np[fi]).permute(2, 0, 1).unsqueeze(0).to(self.device)
            if r_f.shape[-2:] != o_f.shape[-2:]:
                r_f = F.interpolate(r_f, size=o_f.shape[-2:], mode="bilinear", align_corners=False)
            pj, _ = self._cv_zoom.predict(r_f, o_f, dim_order="BCHW")
            paused_jods.append(float(pj.item()))

        return {
            "cvvdp_video_jod_30fps": round(float(vid_jod.item()), 3),
            "cvvdp_paused_jod_mean": round(float(np.mean(paused_jods)), 3) if paused_jods else None,
            "cvvdp_paused_jod_min": round(float(np.min(paused_jods)), 3) if paused_jods else None,
        }


class TOPIQPIPALJudge:
    """TOPIQ-FR-PIPAL full-reference human artifact judge (1.13M human pairwise ratings) + optional A-FINE/DiffIQA."""

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self._metric: Any | None = None
        self._afine_metric: Any | None = None
        self._init_error: str | None = None

    def _ensure_loaded(self) -> bool:
        if self._metric is not None:
            return True
        if self._init_error is not None:
            return False
        try:
            import pyiqa

            self._metric = pyiqa.create_metric("topiq_fr-pipal", device=self.device, as_loss=False)
            for cand in ("afine", "a_fine", "diffiqa"):
                try:
                    self._afine_metric = pyiqa.create_metric(cand, device=self.device, as_loss=False)
                    break
                except Exception:
                    continue
            return True
        except Exception as exc:
            self._init_error = str(exc)
            return False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    @torch.no_grad()
    def score_image(self, ref_img: Image.Image, dec_img: Image.Image) -> dict[str, float | None]:
        if not self._ensure_loaded():
            return {"topiq_pipal": None, "afine_diffiqa": None}
        if dec_img.size != ref_img.size:
            dec_img = dec_img.resize(ref_img.size, Image.Resampling.LANCZOS)
        t_ref = _pil_to_bchw(ref_img, self.device)
        t_dec = _pil_to_bchw(dec_img, self.device)
        if max(t_ref.shape[-2:]) > 512:
            t_ref = F.interpolate(t_ref, size=(384, 384), mode="bilinear", align_corners=False)
            t_dec = F.interpolate(t_dec, size=(384, 384), mode="bilinear", align_corners=False)
        pipal = round(float(self._metric(t_dec, t_ref).mean().item()), 4)
        afine_val: float | None = None
        if self._afine_metric is not None:
            try:
                afine_val = round(float(self._afine_metric(t_dec, t_ref).mean().item()), 4)
            except Exception:
                afine_val = None
        return {"topiq_pipal": pipal, "afine_diffiqa": afine_val}


# ---------------------------------------------------------------------------
# 2. Audio Judges: Meta 2025 Audiobox Aesthetics + Standard Objective Metrics
#    (+ Optional ViSQOL / CLAP-FAD if installed; NEVER synthetic MUSHRA scores)
# ---------------------------------------------------------------------------


class AudioboxAestheticsJudge:
    """Meta 2025 Audiobox Aesthetics (`facebook/audiobox-aesthetics`): PQ, PC, CE, CU human aesthetic scores."""

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self._predictor: Any | None = None
        self._init_error: str | None = None

    def _ensure_loaded(self) -> bool:
        if self._predictor is not None:
            return True
        if self._init_error is not None:
            return False
        try:
            from audiobox_aesthetics.infer import initialize_predictor

            self._predictor = initialize_predictor()
            return True
        except Exception as exc:
            self._init_error = str(exc)
            return False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    @torch.no_grad()
    def score_file(self, wav_path: str | Path) -> dict[str, float] | None:
        if not self._ensure_loaded() or self._predictor is None:
            return None
        try:
            res = self._predictor.forward([{"path": str(wav_path)}])
            row = res[0] if isinstance(res, list) and res else res
            if isinstance(row, dict):
                return {
                    "PQ": round(float(row.get("PQ", 0.0)), 4),
                    "PC": round(float(row.get("PC", 0.0)), 4),
                    "CE": round(float(row.get("CE", 0.0)), 4),
                    "CU": round(float(row.get("CU", 0.0)), 4),
                }
        except Exception:
            pass
        return None

    @torch.no_grad()
    def score_waveform(self, wav: np.ndarray, sample_rate: int) -> dict[str, float] | None:
        if not self._ensure_loaded():
            return None
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] in (1, 2) and arr.shape[1] > 32:
            arr = arr.T
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            sf.write(tmp.name, np.clip(arr, -1.0, 1.0), int(sample_rate), subtype="PCM_16")
            return self.score_file(tmp.name)

    def score_pair(self, ref_wav: np.ndarray, dec_wav: np.ndarray, sample_rate: int) -> dict[str, Any]:
        dec_s, ref_s = self.score_waveform(dec_wav, sample_rate), self.score_waveform(ref_wav, sample_rate)
        if dec_s is None:
            return {"audiobox_available": False, "audiobox_pq": None, "audiobox_pc": None, "audiobox_ce": None, "audiobox_cu": None, "audiobox_delta_pq": None, "audiobox_delta_ce": None}
        out: dict[str, Any] = {"audiobox_available": True, "audiobox_pq": dec_s["PQ"], "audiobox_pc": dec_s["PC"], "audiobox_ce": dec_s["CE"], "audiobox_cu": dec_s["CU"], "audiobox_ref": ref_s}
        if ref_s is not None:
            for k in ("PQ", "PC", "CE", "CU"):
                out[f"audiobox_delta_{k.lower()}"] = round(dec_s[k] - ref_s[k], 4)
        return out


def _to_channels_first_stereo(wav: np.ndarray) -> np.ndarray:
    """Normalize `(N,)`, `(N, C)`, or `(C, N)` audio arrays -> `(2, N)` float64 stereo."""
    arr = np.asarray(wav, dtype=np.float64)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    ch_first = arr if (arr.shape[0] in (1, 2) and arr.shape[1] > arr.shape[0]) else (arr.T if arr.shape[1] in (1, 2) else arr[:2])
    return np.concatenate([ch_first, ch_first], axis=0) if ch_first.shape[0] == 1 else ch_first[:2]


class ObjectiveAudioMetricsJudge:
    """Standard objective full-reference audio metrics: SI-SDR, M/S stereo correlation, multi-res STFT log-mag L1."""

    def __init__(self, fft_sizes: tuple[int, ...] = (512, 1024, 2048), max_eval_seconds: float = 60.0) -> None:
        self.fft_sizes, self.max_eval_seconds = fft_sizes, max_eval_seconds

    @staticmethod
    def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
        ea, eb = float(np.sqrt(np.mean(a * a))), float(np.sqrt(np.mean(b * b)))
        if ea < 1e-6 and eb < 1e-6:
            return 1.0
        if ea < 1e-6 or eb < 1e-6:
            return 0.0
        az, bz = a - float(np.mean(a)), b - float(np.mean(b))
        denom = float(np.linalg.norm(az) * np.linalg.norm(bz))
        return (1.0 if np.allclose(a, b, atol=1e-6) else 0.0) if denom < 1e-12 else float(np.clip(np.dot(az, bz) / denom, -1.0, 1.0))

    def score_pair(self, ref_wav: np.ndarray, dec_wav: np.ndarray, sample_rate: int) -> dict[str, float]:
        r2, d2 = _to_channels_first_stereo(ref_wav), _to_channels_first_stereo(dec_wav)
        n = min(r2.shape[1], d2.shape[1], max(64, int(round(self.max_eval_seconds * max(1, int(sample_rate))))))
        if n <= 0:
            return {"si_sdr_db": 0.0, "mr_stft_log_mag_l1": 0.0, "log_spec_l1": 0.0, "stereo_mid_corr": 0.0, "stereo_side_corr": 0.0, "ms_stereo_corr": 0.0}
        r_m, d_m = 0.5 * (r2[0, :n] + r2[1, :n]), 0.5 * (d2[0, :n] + d2[1, :n])
        r_s, d_s = 0.5 * (r2[0, :n] - r2[1, :n]), 0.5 * (d2[0, :n] - d2[1, :n])

        rz, dz = r_m - float(np.mean(r_m)), d_m - float(np.mean(d_m))
        proj = (float(np.dot(dz, rz)) / (float(np.dot(rz, rz)) + 1e-12)) * rz
        si_sdr = float(10.0 * math.log10((float(np.sum(proj * proj)) + 1e-12) / (float(np.sum((dz - proj) ** 2)) + 1e-12)))

        res_dists, l1_1024 = [], None
        for n_fft in self.fft_sizes:
            nf = min(n_fft, n)
            if nf < 16:
                continue
            hop, win = max(8, nf // 4), np.hanning(nf).astype(np.float64)
            ch_errs = [
                float(np.mean(np.abs(np.log1p(np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(rc, nf)[::hop] * win, axis=1)))
                                     - np.log1p(np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(dc, nf)[::hop] * win, axis=1))))))
                for rc, dc in ((r_m, d_m), (r_s, d_s))
            ]
            res_dists.append(float(np.mean(ch_errs)))
            if n_fft == 1024:
                l1_1024 = ch_errs[0]
        mr_stft_l1 = float(np.mean(res_dists)) if res_dists else 0.0
        mid_corr, side_corr = self._pearson_corr(r_m, d_m), self._pearson_corr(r_s, d_s)
        has_stereo = float(np.sqrt(np.mean(r_s * r_s))) >= 1e-4 or float(np.sqrt(np.mean(d_s * d_s))) >= 1e-4
        return {
            "si_sdr_db": round(si_sdr, 3),
            "mr_stft_log_mag_l1": round(mr_stft_l1, 5),
            "log_spec_l1": round(l1_1024 if l1_1024 is not None else mr_stft_l1, 5),
            "stereo_mid_corr": round(mid_corr, 4),
            "stereo_side_corr": round(side_corr, 4),
            "ms_stereo_corr": round(0.5 * (mid_corr + side_corr) if has_stereo else mid_corr, 4),
        }


class OptionalViSQOLJudge:
    """Optional Google ViSQOL v3 audio quality evaluator (MOS-LQO 1.0..4.75) when installed."""

    def __init__(self) -> None:
        self._cli: str | None = shutil.which("visqol")

    @property
    def available(self) -> bool:
        return self._cli is not None or importlib.util.find_spec("visqol") is not None

    def score_pair(self, ref_wav: np.ndarray, dec_wav: np.ndarray, sample_rate: int) -> dict[str, Any]:
        if not self.available:
            return {"visqol_available": False, "visqol_mos_lqo": None}
        r_m, d_m = _to_channels_first_stereo(ref_wav).mean(axis=0), _to_channels_first_stereo(dec_wav).mean(axis=0)
        n = min(len(r_m), len(d_m))
        r_m, d_m = np.clip(r_m[:n], -1.0, 1.0), np.clip(d_m[:n], -1.0, 1.0)
        if self._cli:
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as fr, tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as fd:
                    sf.write(fr.name, r_m.astype(np.float32), int(sample_rate), subtype="PCM_16")
                    sf.write(fd.name, d_m.astype(np.float32), int(sample_rate), subtype="PCM_16")
                    out = subprocess.run([self._cli, "--reference_file", fr.name, "--degraded_file", fd.name], capture_output=True, text=True, timeout=60, check=False)
                    for line in (out.stdout + "\n" + out.stderr).splitlines():
                        if "MOS-LQO:" in line:
                            return {"visqol_available": True, "visqol_mos_lqo": round(float(line.split("MOS-LQO:")[-1].strip().split()[0]), 4)}
            except Exception:
                pass
        return {"visqol_available": True, "visqol_mos_lqo": None}


class OptionalFADJudge:
    """Optional corpus-level Fréchet Audio Distance / CLAP-FAD evaluator (`fadtk` / `frechet_audio_distance`)."""

    @staticmethod
    def _backend() -> str | None:
        return next((m for m in ("fadtk", "frechet_audio_distance") if importlib.util.find_spec(m) is not None), None)

    @property
    def available(self) -> bool:
        return self._backend() is not None

    def score_directories(self, ref_dir: str | Path, dec_dir: str | Path, model_name: str = "clap-laion-audio") -> dict[str, Any]:
        backend = self._backend()
        if backend is None:
            return {"fad_available": False, "fad_backend": None, "fad_score": None}
        try:
            if backend == "fadtk":
                from fadtk import FrechetAudioDistance, MODEL_LOADER_TYPES
                score = float(FrechetAudioDistance(MODEL_LOADER_TYPES[model_name](), audio_load_worker=2).score(str(ref_dir), str(dec_dir)))
                return {"fad_available": True, "fad_backend": f"fadtk:{model_name}", "fad_score": round(score, 4)}
            from frechet_audio_distance import FrechetAudioDistance as FADClassic
            score = float(FADClassic(model_name="vggish", sample_rate=16000, use_pca=False, use_activation=False).score(str(ref_dir), str(dec_dir)))
            return {"fad_available": True, "fad_backend": "frechet_audio_distance:vggish", "fad_score": round(score, 4)}
        except Exception:
            return {"fad_available": True, "fad_backend": backend, "fad_score": None}


class HumanJudges2026:
    """Unified lazy facade over active 2025-2026 perceptual & objective judges for Image, Audio, and Video."""

    def __init__(self, device: str | torch.device | None = None, enable_heavy_vlm: bool = False) -> None:
        _ = enable_heavy_vlm
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cvvdp, self.topiq, self.audiobox = ColorVideoVDPJudge(device=self.device), TOPIQPIPALJudge(device=self.device), AudioboxAestheticsJudge(device=self.device)
        self.audio_objective, self.visqol, self.fad = ObjectiveAudioMetricsJudge(), OptionalViSQOLJudge(), OptionalFADJudge()

    def evaluate_image(self, ref_img: Image.Image, dec_img: Image.Image) -> dict[str, Any]:
        return {**self.cvvdp.score_image(ref_img, dec_img), **self.topiq.score_image(ref_img, dec_img)}

    def evaluate_audio(
        self, ref_wav: np.ndarray, dec_wav: np.ndarray, sample_rate: int,
        log_spec_l1: float | None = None, stereo_side_corr: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate audio via Meta Audiobox Aesthetics, standard objective metrics (SI-SDR, M/S stereo corr,
        multi-res STFT log-mag L1), and optional ViSQOL. Never emits uncalibrated synthetic MUSHRA scores."""
        out = self.audiobox.score_pair(ref_wav, dec_wav, sample_rate)
        obj = self.audio_objective.score_pair(ref_wav, dec_wav, sample_rate)
        if log_spec_l1 is not None:
            obj["log_spec_l1"] = round(float(log_spec_l1), 5)
        if stereo_side_corr is not None:
            obj["stereo_side_corr"] = round(float(stereo_side_corr), 4)
        out.update(obj)
        out.update(self.visqol.score_pair(ref_wav, dec_wav, sample_rate))
        return out

    def evaluate_video(self, ref_frames: list[Image.Image] | list[np.ndarray], dec_frames: list[Image.Image] | list[np.ndarray], fps: float = 30.0) -> dict[str, Any]:
        return self.cvvdp.score_video(ref_frames, dec_frames, fps=fps)

    def availability_report(self) -> dict[str, bool]:
        return {
            "colorvideovdp": self.cvvdp.available, "topiq_fr_pipal": self.topiq.available,
            "audiobox_aesthetics": self.audiobox.available, "objective_audio_metrics": True,
            "visqol": self.visqol.available, "fad": self.fad.available,
        }



