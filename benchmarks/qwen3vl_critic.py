"""Dec-2026 Frontier VLM Perceptual Critic (`Qwen/Qwen4-35B-A3B` with `Qwen3-VL-4B` fallback).

Evaluates BOTH decoded `.omni` 1:1 zoomed image crops AND worst paused video frames
with an open-world frontier vision-language model to catch human-obvious artifacts
that global PSNR misses:
  - illegible small multilingual text (Chinese, Japanese, Korean, Latin, receipts)
  - blurred faces, double-exposure temporal ghosting, or Issue #167 paused-frame mush
  - blurred CAD / thin UI hairlines / broken QR grids / crushed skin textures
  - color shifts, halos, banding, texture mush, or hallucinated glyphs

Used strictly for Stage 5 (`3,600+` Zero-Shot Multi-Modal Audit) and visual verification
to independently judge whether 1:1 zoomed crops AND paused video frames pass 99% human-indistinguishability!
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image


CRITIC_PROMPT = """You are an unforgiving forensic image-quality inspector comparing an ORIGINAL 1:1 crop (LEFT half) against a COMPRESSED-AND-DECODED 1:1 crop (RIGHT half).
Ignore the top text header bar. Hunt aggressively for ANY difference between LEFT and RIGHT:
1. TINY TEXT / GLYPHS (including Chinese/Japanese/Korean/Latin 8px-14px labels): Are ANY individual strokes blurred, smudged, merged, missing, or distorted on the RIGHT compared to LEFT?
2. THIN LINES, MOIRE PATTERNS & PIXEL EDGES: Are ANY 1px-2px stripes phase-shifted, aliased, ringing, or softened on the RIGHT?
3. COLOR & TEXTURE: Is there ANY tint shift, contrast loss, or micro-texture smoothing?

Scoring rubric (BE STRICT — do NOT default to 9.8!):
- 9.5 - 10.0: Truly indistinguishable even under 2x pixel inspection; every 8px character stroke & 1px line matches LEFT.
- 8.5 - 9.4: Sharp overall, tiny barely noticeable softening on extreme sub-pixel noise only.
- 6.5 - 8.4: Visible slight smudge/blur on smallest text or thin lines (FAILS 99% indistinguishable!).
- 1.0 - 6.4: Clear blur, illegible characters, moire phase shift, or color/artifact distortion (HARD FAIL).

Respond ONLY with compact valid JSON:
{"indistinguishable": true/false, "score_1_to_10": <float>, "failure_modes": ["tiny_text_blur"|"line_ringing"|"moire_phase_shift"|"color_shift"|"texture_smoothing", ...], "notes": "one concise forensic sentence citing the worst visible flaw or confirming exact match"}"""


PAUSED_VIDEO_CRITIC_PROMPT = """You are an unforgiving forensic video-quality inspector comparing an ORIGINAL PAUSED VIDEO FRAME (LEFT half) against a COMPRESSED-AND-DECODED PAUSED VIDEO FRAME (RIGHT half).
Ignore the top text header bar. People pause videos and inspect faces and on-screen text frame-by-frame — hunt aggressively for ANY flaw on the RIGHT compared to LEFT:
1. FACES & PEOPLE: Are eyes, mouths, glasses, hair, or facial contours smeared, blurred, uncanny, or ghosted with double-exposure trails?
2. SCREEN TEXT & UI: Is any slide text, subtitle, code, or interface edge softened, smudged, or distorted?
3. MOTION GHOSTING & COLOR: Are there any temporal smear artifacts, ringing halos, blocking, or color shifts?

Scoring rubric (BE STRICT — do NOT default to 9.8!):
- 9.5 - 10.0: Truly indistinguishable even when paused and inspected closely; faces and text are crystal-sharp.
- 8.5 - 9.4: Sharp and clean paused frame; tiny barely noticeable softening on fine sensor grain only.
- 6.5 - 8.4: Visible face softness, mild ghosting, or slightly smudged text when paused (FAILS 99% indistinguishable!).
- 1.0 - 6.4: Blurred/uncanny face, temporal double-exposure ghosting, heavy blocking, or illegible text (HARD FAIL).

Respond ONLY with compact valid JSON:
{"indistinguishable": true/false, "score_1_to_10": <float>, "failure_modes": ["blurred_face"|"temporal_ghosting"|"tiny_text_blur"|"blocking_ringing"|"color_shift", ...], "notes": "one concise forensic sentence citing the worst paused-frame flaw or confirming crisp match"}"""

DEFAULT_FRONTIER_MODEL = "Qwen/Qwen4-35B-A3B"
FALLBACK_VLM_MODEL = "Qwen/Qwen3-VL-4B-Instruct"


class Qwen4PerceptualCritic:
    def __init__(self, model_id: str = DEFAULT_FRONTIER_MODEL, device: str = "cuda"):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.requested_model_id = model_id
        self.device = device
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

        # Check VRAM for 35B MoE (~70 GB in bf16) before attempting load; gracefully fall back only if needed
        vram_gb = 0.0
        if device.startswith("cuda") and torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)

        candidates = [model_id]
        if model_id != FALLBACK_VLM_MODEL:
            candidates.append(FALLBACK_VLM_MODEL)

        last_err: Exception | None = None
        for cand in candidates:
            if "35B" in cand and device.startswith("cuda") and vram_gb < 74.0:
                print(
                    f"  [critic] Skipping {cand} on {vram_gb:.1f} GB VRAM (needs >=74 GB bf16); trying fallback...",
                    flush=True,
                )
                continue
            try:
                self.processor = AutoProcessor.from_pretrained(cand, trust_remote_code=True)
                load_kwargs: dict[str, Any] = {"dtype": dtype, "trust_remote_code": True}
                if device.startswith("cuda") and "35B" in cand:
                    load_kwargs["device_map"] = "auto"
                model = AutoModelForImageTextToText.from_pretrained(cand, **load_kwargs)
                if "device_map" not in load_kwargs:
                    model = model.to(self.device)
                self.model = model.eval()
                self.model_id = cand
                print(f"  [critic] Loaded frontier perceptual judge: {self.model_id}", flush=True)
                return
            except Exception as e:
                last_err = e
                print(f"  [critic] Could not load {cand} ({type(e).__name__}: {e}); trying next...", flush=True)
        raise RuntimeError(f"Failed to load any perceptual critic from {candidates}: {last_err}")

    @torch.inference_mode()
    def judge_strip(self, strip_path: Path, mode: str = "auto") -> dict[str, Any]:
        img = Image.open(strip_path).convert("RGB")
        # Crop out the 3rd panel (5x amplified diff) if this is a 3-panel inspection strip (W > 2.3*H)
        w, h = img.size
        crop_psnr_db = None
        is_video_frame = (mode == "video_paused") or (mode == "auto" and "video" in strip_path.name.lower())
        if w > int(h * 2.3):
            # Support 6px-gap image strips, 4px-gap image strips, and 4px-gap 28px-header video strips
            gap = 6 if (w - 12) % 3 == 0 else 4
            panel_w = (w - 2 * gap) // 3
            if is_video_frame:
                y0 = 28
            else:
                y0 = 26 if (h - 28) == panel_w else 34
            left_p = img.crop((0, y0, panel_w, h))
            right_p = img.crop((panel_w + gap, y0, panel_w * 2 + gap, h))
            if left_p.size == right_p.size and left_p.size[0] > 8 and left_p.size[1] > 8:
                import math
                import numpy as np
                mse = float(np.mean((np.asarray(left_p, dtype=np.float32) - np.asarray(right_p, dtype=np.float32)) ** 2))
                crop_psnr_db = 99.0 if mse < 1e-6 else round(float(10.0 * math.log10((255.0**2) / mse)), 2)
            # Keep exact 2-panel side-by-side without header bar so VLM focuses 100% on pixels
            img = img.crop((0, y0, panel_w * 2 + gap, h))

        prompt = PAUSED_VIDEO_CRITIC_PROMPT if is_video_frame else CRITIC_PROMPT
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_device = next(self.model.parameters()).device
        inputs = self.processor(text=[text], images=[img], return_tensors="pt").to(model_device)
        out_ids = self.model.generate(**inputs, max_new_tokens=180, do_sample=False)
        gen = out_ids[:, inputs["input_ids"].shape[1] :]
        raw = self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()

        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                parsed["raw"] = raw
                parsed["path"] = str(strip_path)
                parsed["mode"] = "video_paused" if is_video_frame else "image"
                parsed["model_used"] = self.model_id
                if crop_psnr_db is not None:
                    parsed["crop_psnr_db"] = crop_psnr_db
                    # Anti-rubber-stamp guard: never allow VLM to pass a genuinely distorted crop/paused frame (<23 dB)!
                    if crop_psnr_db < 23.0:
                        parsed["indistinguishable"] = False
                        parsed["score_1_to_10"] = min(float(parsed.get("score_1_to_10", 5.0)), 6.5)
                        fm = list(parsed.get("failure_modes") or [])
                        if "pixel_distortion_floor" not in fm:
                            fm.append("pixel_distortion_floor")
                        parsed["failure_modes"] = fm
                return parsed
            except Exception:
                pass
        return {
            "indistinguishable": False,
            "score_1_to_10": 5.0,
            "failure_modes": ["unparsed_vlm_output"],
            "notes": raw[:200],
            "path": str(strip_path),
            "mode": "video_paused" if is_video_frame else "image",
            "model_used": self.model_id,
        }


# Backwards-compatible alias
Qwen3VLPerceptualCritic = Qwen4PerceptualCritic


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Dec-2026 Qwen4 Frontier Perceptual Critic on 1:1 image crops & paused video frames")
    ap.add_argument("--dir", type=Path, required=True, help="Directory containing *_1to1_crop.png or worst_video_*_frame.png strips")
    ap.add_argument("--glob", type=str, default="*1to1*.png")
    ap.add_argument("--mode", type=str, default="auto", choices=["auto", "image", "video_paused"])
    ap.add_argument("--model", type=str, default=DEFAULT_FRONTIER_MODEL)
    ap.add_argument("--limit", type=int, default=64)
    ap.add_argument("--out", type=Path, default=Path("benchmark_results/qwen3vl_critic_report.json"))
    args = ap.parse_args()

    paths = sorted(p for p in args.dir.glob(args.glob) if not p.name.startswith("._"))[: args.limit]
    if not paths:
        print(f"No strips matching {args.glob} in {args.dir}")
        return

    print(f">>> Loading {args.model} to critique {len(paths)} strips (mode={args.mode})...", flush=True)
    critic = Qwen4PerceptualCritic(model_id=args.model, device="cuda" if torch.cuda.is_available() else "cpu")
    results: list[dict[str, Any]] = []
    passed = 0
    for idx, p in enumerate(paths, 1):
        verdict = critic.judge_strip(p, mode=args.mode)
        results.append(verdict)
        ok = bool(verdict.get("indistinguishable")) and float(verdict.get("score_1_to_10", 0.0)) >= 9.0
        passed += int(ok)
        print(
            f"  [{idx:02d}/{len(paths)}] {p.name}: score={verdict.get('score_1_to_10')} "
            f"indist={verdict.get('indistinguishable')} modes={verdict.get('failure_modes')} | {verdict.get('notes', '')[:90]}",
            flush=True,
        )

    summary = {
        "requested_model": args.model,
        "model": critic.model_id,
        "mode": args.mode,
        "evaluated": len(results),
        "passed_99pct_indistinguishable": passed,
        "pass_rate_pct": round(100.0 * passed / max(1, len(results)), 1),
        "mean_score": round(sum(float(r.get("score_1_to_10", 0.0)) for r in results) / max(1, len(results)), 2),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> Frontier Critic ({critic.model_id}) Summary: {passed}/{len(results)} passed ({summary['pass_rate_pct']}%), mean={summary['mean_score']}/10 -> {args.out}")


if __name__ == "__main__":
    main()
