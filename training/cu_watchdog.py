"""Compute-Unit safety floor helper for long Blackwell training runs.

Reads an optional watchdog stop-flag file written by the local orchestrator
(which polls `colab --auth adc usage`) AND checks wall-clock budget caps so no
training job ever runs past the safety floor or loses a checkpoint mid-save.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

STOP_FLAG_PATH = Path("/workspace/CU_STOP_FLAG")


class BudgetGuard:
    """Enforces wall-clock budget caps and external CU safety-floor stops."""

    def __init__(self, max_hours: float, cu_rate_per_hr: float = 12.35, name: str = "train") -> None:
        self.t0 = time.monotonic()
        self.max_seconds = float(max_hours) * 3600.0
        self.cu_rate = float(cu_rate_per_hr)
        self.name = name

    def elapsed_hours(self) -> float:
        return (time.monotonic() - self.t0) / 3600.0

    def est_cu_used(self) -> float:
        return self.elapsed_hours() * self.cu_rate

    def should_stop(self) -> tuple[bool, str]:
        if STOP_FLAG_PATH.exists():
            reason = STOP_FLAG_PATH.read_text(errors="replace").strip() or "CU_STOP_FLAG present"
            return True, f"CU safety floor triggered ({reason})"
        env_flag = os.environ.get("OMNI_CU_STOP", "")
        if env_flag == "1":
            return True, "OMNI_CU_STOP=1"
        if (time.monotonic() - self.t0) >= self.max_seconds:
            return True, f"{self.name} reached phase budget cap ({self.max_seconds / 3600.0:.2f}h, ~{self.est_cu_used():.1f} CUs)"
        return False, ""
