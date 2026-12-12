"""2026 Frontier VLM Perceptual Critic (`Qwen3-VL-4B-Instruct` / `Qwen3-VL-2B-Instruct`).

Evaluates decoded `.omni` images & worst 1:1 zoomed crops with an open-world
vision-language model to catch human-obvious artifacts that global PSNR misses:
  - illegible small multilingual text (Chinese, Japanese, Korean, Latin, receipts)
  - blurred CAD / thin UI hairlines / broken QR grids / crushed faces
  - color shifts, halos, banding, texture mush, or hallucinated glyphs

Used strictly for Stage 5 (`2,500+` Zero-Shot Multi-Modal Audit) and visual verification
to independently judge whether 1:1 zoomed crops pass 99% human-indistinguishability!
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


class Qwen3VLPerceptualCritic:
    def __init__(self, model_id: str = "Qwen/Qwen3-VL-4B-Instruct", device: str = "cuda"):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.device = device
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=dtype,
        ).to(self.device).eval()

    @torch.inference_mode()
    def judge_strip(self, strip_path: Path) -> dict[str, Any]:
        img = Image.open(strip_path).convert("RGB")
        # Crop out the 3rd panel (5x amplified diff) if this is a 3-panel inspection strip (W > 2.4*H)
        w, h = img.size
        crop_psnr_db = None
        if w > int(h * 2.3):
            # Support both 6px-gap (tw*3+12, hdr=26) and 4px-gap (tw*3+8, hdr=34) 3-panel strips with 0-pixel shift!
            gap = 6 if (w - 12) % 3 == 0 else 4
            panel_w = (w - 2 * gap) // 3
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

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": CRITIC_PROMPT},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[img], return_tensors="pt").to(self.model.device)
        out_ids = self.model.generate(**inputs, max_new_tokens=160, do_sample=False)
        gen = out_ids[:, inputs["input_ids"].shape[1] :]
        raw = self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()

        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                parsed["raw"] = raw
                parsed["path"] = str(strip_path)
                if crop_psnr_db is not None:
                    parsed["crop_psnr_db"] = crop_psnr_db
                    # Anti-rubber-stamp guard: never allow VLM to pass a genuinely distorted worst crop (<23 dB)!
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
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Qwen3-VL Perceptual Critic on 1:1 inspection crops")
    ap.add_argument("--dir", type=Path, required=True, help="Directory containing *_1to1_crop.png or comparison strips")
    ap.add_argument("--glob", type=str, default="*1to1*.png")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--limit", type=int, default=64)
    ap.add_argument("--out", type=Path, default=Path("benchmark_results/qwen3vl_critic_report.json"))
    args = ap.parse_args()

    paths = sorted(p for p in args.dir.glob(args.glob) if not p.name.startswith("._"))[: args.limit]
    if not paths:
        print(f"No strips matching {args.glob} in {args.dir}")
        return

    print(f">>> Loading {args.model} to critique {len(paths)} 1:1 worst-region crops...", flush=True)
    critic = Qwen3VLPerceptualCritic(model_id=args.model, device="cuda" if torch.cuda.is_available() else "cpu")
    results: list[dict[str, Any]] = []
    passed = 0
    for idx, p in enumerate(paths, 1):
        verdict = critic.judge_strip(p)
        results.append(verdict)
        ok = bool(verdict.get("indistinguishable")) and float(verdict.get("score_1_to_10", 0.0)) >= 9.0
        passed += int(ok)
        print(
            f"  [{idx:02d}/{len(paths)}] {p.name}: score={verdict.get('score_1_to_10')} "
            f"indist={verdict.get('indistinguishable')} modes={verdict.get('failure_modes')} | {verdict.get('notes', '')[:90]}",
            flush=True,
        )

    summary = {
        "model": args.model,
        "evaluated": len(results),
        "passed_99pct_indistinguishable": passed,
        "pass_rate_pct": round(100.0 * passed / max(1, len(results)), 1),
        "mean_score": round(sum(float(r.get("score_1_to_10", 0.0)) for r in results) / max(1, len(results)), 2),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> Qwen3-VL Critic Summary: {passed}/{len(results)} passed ({summary['pass_rate_pct']}%), mean={summary['mean_score']}/10 -> {args.out}")


if __name__ == "__main__":
    main()
