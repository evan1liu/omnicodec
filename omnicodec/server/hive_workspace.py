"""Self-contained native Hive Workspace HTML builder (zero external deps, offline-CSP safe)."""
from __future__ import annotations
import base64, io, json, re
from pathlib import Path
from typing import Any
from PIL import Image
from omnicodec.presets import load_quality_presets

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_PATH = Path(__file__).resolve().parent / "static" / "hive_workspace.html"
EVAL_DIR, STATUS_PATH = REPO_ROOT / "eval_blind_suites", REPO_ROOT / "models" / "training_status.json"
_CACHE: list[dict[str, str]] | None = None
def _b64_webp(path: Path, width: int = 440, quality: int = 84) -> str:
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, max(1, int(round(im.height * width / im.width)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=quality, method=4)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
def _samples() -> list[dict[str, str]]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    manifest = EVAL_DIR / "manifest.json"
    if not manifest.exists():
        return []
    imgs = next((s.get("items", []) for s in json.loads(manifest.read_text()).get("suites", []) if s.get("modality") == "image"), [])
    out: list[dict[str, str]] = []
    for idx in (1, 2, 4):
        if idx >= len(imgs):
            continue
        it = imgs[idx]
        op, mp = EVAL_DIR / it["orig"].replace("/api/eval/media/", ""), EVAL_DIR / it["omni"].replace("/api/eval/media/", "")
        if not (op.exists() and mp.exists()):
            continue
        m = re.search(r"([0-9.]+)\s*KB", it.get("omni_label", "")); omni_kb, jbuf = (float(m.group(1)) if m else 32.0), io.BytesIO()
        Image.open(op).convert("RGB").save(jbuf, format="JPEG", quality=90); jpg_kb = len(jbuf.getvalue()) / 1024.0
        out.append({"label": it.get("label", f"Sample #{idx + 1}"), "orig": _b64_webp(op), "omni": _b64_webp(mp), "tag": ".omni V5.4", "orig_sz": f"{jpg_kb:.0f} KB JPEG", "omni_sz": f"{omni_kb:.1f} KB", "ratio": f"{jpg_kb / max(1.0, omni_kb):.1f}× vs JPEG"})
    _CACHE = out
    return out

def render_hive_workspace_html(health: dict[str, Any] | None = None) -> str:
    training = json.loads(STATUS_PATH.read_text(encoding="utf-8")) if STATUS_PATH.exists() else {}
    snap = {"samples": _samples(), "training": training, "presets": load_quality_presets(), "health": health or {"gpu_state": "stopped", "local_studio_online": True, "gpu_name": "Apple Silicon (Local)"}}
    return TEMPLATE_PATH.read_text(encoding="utf-8").replace("__OMNI_SNAP_JSON__", json.dumps(snap, separators=(",", ":")).replace("</", "<\\/"))
