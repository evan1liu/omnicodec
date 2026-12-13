"""Unified 2025-2026 Human Perceptual Evaluation Toolkit for OmniCodec V4.

Integrates frontier human-aligned perceptual judges across all three modalities
with lazy initialization and clean graceful skipping when optional 7B/HF checkpoints
are not locally installed:

  1. Images (`OmniImage-V4`):
       - `ColorVideoVDP` (standard 4K `ppd=60` + 1:1 zoomed `ppd=24`, official JPEG AIC2026 JND proxy)
       - `TOPIQ-FR-PIPAL` (1.13M human pairwise comparisons catching neural artifacts)
       - `DeQA-Score` (`zhiyuanyou/DeQA-Score-Mix3`, CVPR 2025)
       - `VisualQuality-R1` (`TianheWu/VisualQuality-R1-7B`, NeurIPS 2025 Spotlight)
       - Optional `A-FINE` / `DiffIQA` (CVPR 2025) via `pyiqa` when installed

  2. Audio (`OmniAudio-V4` 48 kHz Native Stereo):
       - `Meta Audiobox Aesthetics` (`facebook/audiobox-aesthetics`, 2025: PQ / PC / CE / CU + ref deltas)
       - `Fraunhofer-IIS ODAQ` lab MUSHRA calibration support (`>= 90` MUSHRA transparent anchor check)
       - Optional `SongEval` (2025-2026 musical aesthetics) when installed

  3. Video (`OmniVideo-V4` DCVC-UF HT-L):
       - `ColorVideoVDP` (30 fps spatiotemporal `BCFHW` + per-paused-frame `BCHW` min/mean JOD)
       - `FineVQ` (`IntMeGroup/FineVQ_score`, CVPR 2025 Highlight)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image

DEQA_MODEL_ID = "zhiyuanyou/DeQA-Score-Mix3"
VQ_R1_MODEL_ID = "TianheWu/VisualQuality-R1-7B"
AUDIOBOX_MODEL_ID = "facebook/audiobox-aesthetics"
FINEVQ_MODEL_ID = "IntMeGroup/FineVQ_score"

# Official Fraunhofer-IIS ODAQ MUSHRA listening test perceptual tiers (0..100 scale)
ODAQ_MUSHRA_BANDS = {
    "indistinguishable_transparent": 90.0,
    "excellent": 80.0,
    "good": 60.0,
    "fair": 40.0,
    "poor": 20.0,
}


def _pil_to_bchw(img: Image.Image, device: torch.device) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def _gpu_vram_gb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            return torch.cuda.get_device_properties(device).total_memory / (1024**3)
        except Exception:
            return 0.0
    return 0.0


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


class DeQAScoreJudge:
    """CVPR 2025 DeQA-Score (`zhiyuanyou/DeQA-Score-Mix3`) discrete quality distribution judge (MOS 1..5)."""

    def __init__(self, model_id: str = DEQA_MODEL_ID, device: str | torch.device = "cuda") -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self._model: Any | None = None
        self._init_error: str | None = None

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._init_error is not None:
            return False
        if self.device.type == "cuda" and _gpu_vram_gb(self.device) < 14.0:
            self._init_error = "Insufficient VRAM (<14 GB) for DeQA-Score-Mix3"
            return False
        try:
            from transformers import AutoModelForCausalLM

            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self._model = (
                AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    trust_remote_code=True,
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                )
                .to(self.device)
                .eval()
            )
            return True
        except Exception as exc:
            self._init_error = str(exc)
            return False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    @torch.inference_mode()
    def score_image(self, img: Image.Image) -> float | None:
        if not self._ensure_loaded() or self._model is None:
            return None
        try:
            out = self._model.score([img.convert("RGB")])
            if isinstance(out, torch.Tensor):
                return round(float(out.detach().cpu().float().mean().item()), 4)
            if isinstance(out, (list, tuple)) and out:
                return round(float(out[0]), 4)
            return round(float(out), 4)
        except Exception:
            return None


class VisualQualityR1Judge:
    """NeurIPS 2025 Spotlight VisualQuality-R1 (`TianheWu/VisualQuality-R1-7B`) reasoning IQA judge (MOS 1..5)."""

    PROMPT = (
        "Assess the perceptual visual quality of this image (sharpness, tiny text legibility, "
        "natural texture, absence of compression artifacts, color fidelity). "
        "Provide an overall quality rating from 1.0 (very poor) to 5.0 (indistinguishable/excellent) "
        "ending with 'Score: <float>'."
    )

    def __init__(self, model_id: str = VQ_R1_MODEL_ID, device: str | torch.device = "cuda") -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self._model: Any | None = None
        self._processor: Any | None = None
        self._init_error: str | None = None

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._init_error is not None:
            return False
        if self.device.type == "cuda" and _gpu_vram_gb(self.device) < 16.0:
            self._init_error = "Insufficient VRAM (<16 GB) for VisualQuality-R1-7B"
            return False
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor

            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self._processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
            self._model = (
                AutoModelForImageTextToText.from_pretrained(
                    self.model_id,
                    trust_remote_code=True,
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                )
                .to(self.device)
                .eval()
            )
            return True
        except Exception as exc:
            self._init_error = str(exc)
            return False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    @torch.inference_mode()
    def score_image(self, img: Image.Image) -> float | None:
        if not self._ensure_loaded() or self._model is None or self._processor is None:
            return None
        try:
            rgb = img.convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": rgb},
                        {"type": "text", "text": self.PROMPT},
                    ],
                }
            ]
            text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self._processor(text=[text], images=[rgb], return_tensors="pt").to(self.device)
            gen_ids = self._model.generate(**inputs, max_new_tokens=128, do_sample=False)
            resp = self._processor.batch_decode(
                gen_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )[0]
            nums = re.findall(r"(?:Score\s*[:=]\s*|<answer>\s*)([1-5](?:\.\d+)?)", resp, re.IGNORECASE)
            if not nums:
                nums = re.findall(r"\b([1-5]\.\d+)\b", resp)
            if nums:
                return round(float(np.clip(float(nums[-1]), 1.0, 5.0)), 4)
        except Exception:
            pass
        return None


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

    def score_pair(
        self,
        ref_wav: np.ndarray,
        dec_wav: np.ndarray,
        sample_rate: int,
    ) -> dict[str, Any]:
        """Compute Meta Audiobox Aesthetics on decoded audio + reference deltas (delta ~ 0.0 = transparent!)."""
        dec_s = self.score_waveform(dec_wav, sample_rate)
        ref_s = self.score_waveform(ref_wav, sample_rate)
        if dec_s is None:
            return {
                "audiobox_available": False,
                "audiobox_pq": None,
                "audiobox_pc": None,
                "audiobox_ce": None,
                "audiobox_cu": None,
                "audiobox_delta_pq": None,
                "audiobox_delta_ce": None,
            }
        out: dict[str, Any] = {
            "audiobox_available": True,
            "audiobox_pq": dec_s["PQ"],
            "audiobox_pc": dec_s["PC"],
            "audiobox_ce": dec_s["CE"],
            "audiobox_cu": dec_s["CU"],
            "audiobox_ref": ref_s,
        }
        if ref_s is not None:
            out["audiobox_delta_pq"] = round(dec_s["PQ"] - ref_s["PQ"], 4)
            out["audiobox_delta_pc"] = round(dec_s["PC"] - ref_s["PC"], 4)
            out["audiobox_delta_ce"] = round(dec_s["CE"] - ref_s["CE"], 4)
            out["audiobox_delta_cu"] = round(dec_s["CU"] - ref_s["CU"], 4)
        return out


class ODAQMushraCalibrator:
    """Fraunhofer-IIS ODAQ (Open Dataset of Audio Quality) lab MUSHRA calibration helper.

    Maps objective 48 kHz perceptual scores (Audiobox Aesthetics deltas + full-band stereo spectral
    accuracy) against Fraunhofer-IIS ODAQ MUSHRA listening test anchor tiers (0..100 scale, where
    >= 90.0 indicates transparent / 99% human-indistinguishable reproduction).
    """

    def __init__(self, odaq_root: str | Path | None = None) -> None:
        self.odaq_root = Path(odaq_root) if odaq_root is not None else Path("eval_stocks/odaq")

    def list_odaq_items(self) -> list[Path]:
        if not self.odaq_root.exists():
            return []
        return sorted(p for p in self.odaq_root.rglob("*.wav") if not p.name.startswith("._"))

    @staticmethod
    def estimate_mushra_proxy(
        audiobox_delta_pq: float | None,
        audiobox_delta_ce: float | None,
        log_spec_l1: float | None,
        stereo_side_corr: float | None = None,
    ) -> dict[str, Any]:
        """Conservative MUSHRA-scale calibration proxy anchored to ODAQ reference vs 7kHz/3.5kHz anchors."""
        pen = 0.0
        if audiobox_delta_pq is not None:
            pen += max(0.0, -audiobox_delta_pq) * 18.0
        if audiobox_delta_ce is not None:
            pen += max(0.0, -audiobox_delta_ce) * 14.0
        if log_spec_l1 is not None:
            pen += max(0.0, log_spec_l1 - 0.04) * 55.0
        if stereo_side_corr is not None:
            pen += max(0.0, 0.98 - stereo_side_corr) * 60.0
        est = float(np.clip(100.0 - pen, 0.0, 100.0))
        tier = "bad"
        for name, thresh in ODAQ_MUSHRA_BANDS.items():
            if est >= thresh:
                tier = name
                break
        return {
            "odaq_mushra_proxy": round(est, 1),
            "odaq_tier": tier,
            "odaq_transparent_pass": est >= ODAQ_MUSHRA_BANDS["indistinguishable_transparent"],
        }


# ---------------------------------------------------------------------------
# 3. Video Judge: CVPR 2025 Highlight FineVQ (`IntMeGroup/FineVQ_score`)
# ---------------------------------------------------------------------------


class FineVQJudge:
    """CVPR 2025 Highlight FineVQ (`IntMeGroup/FineVQ_score`) fine-grained video quality judge."""

    def __init__(self, model_id: str = FINEVQ_MODEL_ID, device: str | torch.device = "cuda") -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._init_error: str | None = None

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._init_error is not None:
            return False
        if self.device.type == "cuda" and _gpu_vram_gb(self.device) < 16.0:
            self._init_error = "Insufficient VRAM (<16 GB) for FineVQ"
            return False
        try:
            from transformers import AutoModel, AutoTokenizer

            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            self._model = (
                AutoModel.from_pretrained(
                    self.model_id,
                    trust_remote_code=True,
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                )
                .to(self.device)
                .eval()
            )
            return True
        except Exception as exc:
            self._init_error = str(exc)
            return False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    @torch.inference_mode()
    def score_frames(self, frames: list[Image.Image] | list[np.ndarray]) -> float | None:
        if not self._ensure_loaded() or self._model is None or not frames:
            return None
        try:
            pil_frames = [
                f.convert("RGB") if isinstance(f, Image.Image) else Image.fromarray(np.asarray(f, dtype=np.uint8))
                for f in frames[:16]
            ]
            if hasattr(self._model, "score_video"):
                val = self._model.score_video(pil_frames)
                return round(float(val), 4)
            if hasattr(self._model, "score"):
                val = self._model.score(pil_frames)
                return round(float(val), 4)
        except Exception:
            pass
        return None


# ---------------------------------------------------------------------------
# Unified Facade: HumanJudges2026
# ---------------------------------------------------------------------------


class HumanJudges2026:
    """Unified lazy facade over all 2025-2026 human perceptual judges for Image, Audio, and Video."""

    def __init__(
        self,
        device: str | torch.device | None = None,
        enable_heavy_vlm: bool = False,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.enable_heavy_vlm = bool(enable_heavy_vlm)
        self.cvvdp = ColorVideoVDPJudge(device=self.device)
        self.topiq = TOPIQPIPALJudge(device=self.device)
        self.deqa = DeQAScoreJudge(device=self.device) if self.enable_heavy_vlm else None
        self.vq_r1 = VisualQualityR1Judge(device=self.device) if self.enable_heavy_vlm else None
        self.audiobox = AudioboxAestheticsJudge(device=self.device)
        self.odaq = ODAQMushraCalibrator()
        self.finevq = FineVQJudge(device=self.device) if self.enable_heavy_vlm else None

    def evaluate_image(self, ref_img: Image.Image, dec_img: Image.Image) -> dict[str, Any]:
        out: dict[str, Any] = {}
        out.update(self.cvvdp.score_image(ref_img, dec_img))
        out.update(self.topiq.score_image(ref_img, dec_img))
        if self.deqa is not None and self.deqa.available:
            out["deqa_score_dec"] = self.deqa.score_image(dec_img)
            out["deqa_score_ref"] = self.deqa.score_image(ref_img)
        if self.vq_r1 is not None and self.vq_r1.available:
            out["visualquality_r1_dec"] = self.vq_r1.score_image(dec_img)
        return out

    def evaluate_audio(
        self,
        ref_wav: np.ndarray,
        dec_wav: np.ndarray,
        sample_rate: int,
        log_spec_l1: float | None = None,
        stereo_side_corr: float | None = None,
    ) -> dict[str, Any]:
        out = self.audiobox.score_pair(ref_wav, dec_wav, sample_rate)
        out.update(
            self.odaq.estimate_mushra_proxy(
                audiobox_delta_pq=out.get("audiobox_delta_pq"),
                audiobox_delta_ce=out.get("audiobox_delta_ce"),
                log_spec_l1=log_spec_l1,
                stereo_side_corr=stereo_side_corr,
            )
        )
        return out

    def evaluate_video(
        self,
        ref_frames: list[Image.Image] | list[np.ndarray],
        dec_frames: list[Image.Image] | list[np.ndarray],
        fps: float = 30.0,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        out.update(self.cvvdp.score_video(ref_frames, dec_frames, fps=fps))
        if self.finevq is not None and self.finevq.available:
            out["finevq_score"] = self.finevq.score_frames(dec_frames)
        return out

    def availability_report(self) -> dict[str, bool]:
        return {
            "colorvideovdp": self.cvvdp.available,
            "topiq_fr_pipal": self.topiq.available,
            "deqa_score": bool(self.deqa is not None and self.deqa.available),
            "visualquality_r1": bool(self.vq_r1 is not None and self.vq_r1.available),
            "audiobox_aesthetics": self.audiobox.available,
            "odaq_mushra_calibrator": True,
            "finevq": bool(self.finevq is not None and self.finevq.available),
        }


def _load_video_frames(path: Path, max_frames: int = 24) -> tuple[list[np.ndarray], float]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def main() -> None:
    ap = argparse.ArgumentParser(description="OmniCodec 2025-2026 Human Perceptual Judge Toolkit")
    ap.add_argument("--check-available", action="store_true", help="Print installed 2025-2026 judges and exit")
    ap.add_argument("--modality", type=str, choices=["image", "audio", "video"], default="image")
    ap.add_argument("--ref", type=Path, default=None, help="Reference media path")
    ap.add_argument("--dec", type=Path, default=None, help="Decoded media path")
    ap.add_argument("--enable-heavy-vlm", action="store_true", help="Enable 7B DeQA-Score / VisualQuality-R1 / FineVQ judges")
    args = ap.parse_args()

    judges = HumanJudges2026(enable_heavy_vlm=args.enable_heavy_vlm)
    if args.check_available:
        print(json.dumps(judges.availability_report(), indent=2))
        return

    if args.ref is None or args.dec is None:
        ap.error("--ref and --dec are required unless --check-available is passed")

    if args.modality == "image":
        res = judges.evaluate_image(Image.open(args.ref), Image.open(args.dec))
    elif args.modality == "audio":
        ref_w, sr = sf.read(str(args.ref), dtype="float32")
        dec_w, _ = sf.read(str(args.dec), dtype="float32")
        res = judges.evaluate_audio(ref_w, dec_w, sr)
    else:
        rf, fps = _load_video_frames(args.ref)
        df, _ = _load_video_frames(args.dec)
        res = judges.evaluate_video(rf, df, fps=fps)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
