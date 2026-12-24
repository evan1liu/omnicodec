"""Per-modality quality presets (`image`, `audio`, `video` x 3 tiers) with atomic disk persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

MODALITIES: tuple[str, ...] = ("image", "audio", "video")
TIERS: tuple[str, ...] = ("max_compression", "balanced", "highest_quality")
TIER_LABELS: dict[str, str] = {
    "max_compression": "Maximum Compression",
    "balanced": "Balanced",
    "highest_quality": "Highest Quality",
}
DEFAULT_PRESETS: dict[str, dict[str, int]] = {
    "image": {"max_compression": 24, "balanced": 42, "highest_quality": 75},
    "audio": {"max_compression": 16, "balanced": 32, "highest_quality": 55},
    "video": {"max_compression": 16, "balanced": 32, "highest_quality": 65},
}
PRESET_ALIASES: dict[str, str] = {
    "compact": "max_compression",
    "max_compression": "max_compression",
    "balanced": "balanced",
    "high": "highest_quality",
    "highest_quality": "highest_quality",
}
PRESETS: dict[str, dict[str, int]] = {
    "compact": {m: DEFAULT_PRESETS[m]["max_compression"] for m in MODALITIES},
    "balanced": {m: DEFAULT_PRESETS[m]["balanced"] for m in MODALITIES},
    "high": {m: DEFAULT_PRESETS[m]["highest_quality"] for m in MODALITIES},
}


def presets_path() -> Path:
    env_p = os.environ.get("OMNI_PRESETS_PATH", "").strip()
    if env_p:
        return Path(env_p)
    return Path(__file__).resolve().parents[1] / "models" / "quality_presets.json"


def _normalize(raw: Any) -> dict[str, dict[str, int]]:
    out = {m: dict(DEFAULT_PRESETS[m]) for m in MODALITIES}
    if not isinstance(raw, dict):
        return out
    for m in MODALITIES:
        sub = raw.get(m)
        if not isinstance(sub, dict):
            continue
        for t in TIERS:
            if t in sub and sub[t] is not None:
                try:
                    out[m][t] = max(1, min(100, int(round(float(sub[t])))))
                except Exception:
                    pass
    return out


def load_quality_presets() -> dict[str, dict[str, int]]:
    p = presets_path()
    if not p.exists():
        return _normalize(None)
    try:
        return _normalize(json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return _normalize(None)


def save_quality_presets(updates: dict[str, Any] | None = None, *, reset: bool = False) -> dict[str, dict[str, int]]:
    cur = _normalize(None) if reset else load_quality_presets()
    if isinstance(updates, dict) and not reset:
        for m in MODALITIES:
            sub = updates.get(m)
            if isinstance(sub, dict):
                for t in TIERS:
                    if t in sub and sub[t] is not None:
                        cur[m][t] = max(1, min(100, int(round(float(sub[t])))))
    p = presets_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cur, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return cur


def resolve_preset_quality(modality: str | None, tier: str | None, fallback_quality: int) -> int:
    m = (modality or "").strip().lower()
    t = PRESET_ALIASES.get((tier or "").strip().lower(), "")
    if m in MODALITIES and t in TIERS:
        return int(load_quality_presets()[m][t])
    return max(1, min(100, int(fallback_quality)))
