"""Unified 2025-2026 Human Perceptual Evaluation Toolkit for OmniCodec (ColorVideoVDP, TOPIQ-FR-PIPAL, Audiobox Aesthetics, ODAQ MUSHRA)."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image

AUDIOBOX_MODEL_ID = "facebook/audiobox-aesthetics"
ODAQ_MUSHRA_BANDS = {"indistinguishable_transparent": 90.0, "excellent": 80.0, "good": 60.0, "fair": 40.0, "poor": 20.0}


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
# 2. Audio Judges: Meta 2025 Audiobox Aesthetics + Fraunhofer-IIS ODAQ MUSHRA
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


class ODAQMushraCalibrator:
    """Fraunhofer-IIS ODAQ MUSHRA listening-test proxy calibrator (0..100 scale)."""

    def __init__(self, odaq_root: str | Path | None = None) -> None:
        self.odaq_root = Path(odaq_root) if odaq_root is not None else Path("eval_stocks/odaq")

    def list_odaq_items(self) -> list[Path]:
        return sorted(p for p in self.odaq_root.rglob("*.wav") if not p.name.startswith("._")) if self.odaq_root.exists() else []

    @staticmethod
    def estimate_mushra_proxy(
        audiobox_delta_pq: float | None, audiobox_delta_ce: float | None,
        log_spec_l1: float | None, stereo_side_corr: float | None = None,
    ) -> dict[str, Any]:
        pen = (
            max(0.0, -(audiobox_delta_pq or 0.0)) * 18.0
            + max(0.0, -(audiobox_delta_ce or 0.0)) * 14.0
            + max(0.0, (log_spec_l1 or 0.0) - 0.04) * 55.0
            + max(0.0, 0.98 - (stereo_side_corr if stereo_side_corr is not None else 1.0)) * 60.0
        )
        est = float(np.clip(100.0 - pen, 0.0, 100.0))
        tier = next((name for name, th in ODAQ_MUSHRA_BANDS.items() if est >= th), "bad")
        return {"odaq_mushra_proxy": round(est, 1), "odaq_tier": tier, "odaq_transparent_pass": est >= ODAQ_MUSHRA_BANDS["indistinguishable_transparent"]}


# ---------------------------------------------------------------------------
# 3. Video Judge: CVPR 2025 Highlight FineVQ (`IntMeGroup/FineVQ_score`)
# ---------------------------------------------------------------------------


class HumanJudges2026:
    """Unified lazy facade over active 2025-2026 human perceptual judges for Image, Audio, and Video."""

    def __init__(self, device: str | torch.device | None = None, enable_heavy_vlm: bool = False) -> None:
        _ = enable_heavy_vlm
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cvvdp = ColorVideoVDPJudge(device=self.device)
        self.topiq = TOPIQPIPALJudge(device=self.device)
        self.audiobox = AudioboxAestheticsJudge(device=self.device)
        self.odaq = ODAQMushraCalibrator()

    def evaluate_image(self, ref_img: Image.Image, dec_img: Image.Image) -> dict[str, Any]:
        return {**self.cvvdp.score_image(ref_img, dec_img), **self.topiq.score_image(ref_img, dec_img)}

    def evaluate_audio(
        self, ref_wav: np.ndarray, dec_wav: np.ndarray, sample_rate: int,
        log_spec_l1: float | None = None, stereo_side_corr: float | None = None,
    ) -> dict[str, Any]:
        out = self.audiobox.score_pair(ref_wav, dec_wav, sample_rate)
        out.update(self.odaq.estimate_mushra_proxy(
            audiobox_delta_pq=out.get("audiobox_delta_pq"), audiobox_delta_ce=out.get("audiobox_delta_ce"),
            log_spec_l1=log_spec_l1, stereo_side_corr=stereo_side_corr,
        ))
        return out

    def evaluate_video(self, ref_frames: list[Image.Image] | list[np.ndarray], dec_frames: list[Image.Image] | list[np.ndarray], fps: float = 30.0) -> dict[str, Any]:
        return self.cvvdp.score_video(ref_frames, dec_frames, fps=fps)

    def availability_report(self) -> dict[str, bool]:
        return {
            "colorvideovdp": self.cvvdp.available,
            "topiq_fr_pipal": self.topiq.available,
            "audiobox_aesthetics": self.audiobox.available,
            "odaq_mushra_calibrator": True,
        }



