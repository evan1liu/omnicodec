"""2026 Frontier VLM Perceptual Critic (`Qwen3-VL-4B-Instruct` / `Qwen3-VL-2B-Instruct`).

Evaluates decoded `.omni` images & worst 1:1 zoomed crops with an open-world
vision-language model to catch human-obvious artifacts that global PSNR misses:
  - illegible small multilingual text (Chinese, Japanese, Korean, Latin, receipts)
  - blurred CAD / thin UI hairlines / broken QR grids / crushed faces
  - color shifts, halos, banding, texture mush, or hallucinated glyphs

Used in Stage 5 (`2,500+` Multi-Modal Audit) and Round-2 Hard-Example Mining
to feed real failure images straight back into Option-B training!
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image


CRITIC_PROMPT = """You are a strict human visual quality inspector comparing an ORIGINAL image (left) against a COMPRESSED-AND-DECODED image (right) in a side-by-side 1:1 zoomed crop.
Ignore the 3rd panel on the far right if present (amplified error heatmap).
Focus ONLY on whether an observant human zooming in on the left vs middle/right image can tell ANY visible difference:
1. Are ALL small characters/text (including Chinese, Japanese, Korean, numbers, UI labels) 100% sharp and legible?
2. Are thin lines, faces, edges, patterns, and textures free of blur, ringing, smear, or hallucinated strokes?
3. Are colors and brightness identical with no tint shift or banding?

Respond ONLY with compact valid JSON:
{"indistinguishable": true/false, "score_1_to_10": <float 1.0-10.0 where >=9.0 means 99% human-indistinguishable>, "failure_modes": ["short_tag", ...], "notes": "one concise sentence"}"""


class Qwen3VLPerceptualCritic:
    def __init__(self, model_id: str = "Qwen/Qwen3-VL-4B-Instruct", device: str = "cuda"):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.device = device
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto" if device.startswith("cuda") else None,
        ).eval()

    @torch.inference_mode()
    def judge_strip(self, strip_path: Path) -> dict[str, Any]:
        img = Image.open(strip_path).convert("RGB")
        # Crop out the 3rd panel (5x amplified diff) if this is a 3-panel inspection strip (W > 2.4*H)
        w, h = img.size
        if w > int(h * 2.3):
            panel_w = w // 3
            img = img.crop((0, 0, panel_w * 2, h))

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
