"""Time a forecast against the local inference budget."""

from __future__ import annotations

import math
import time

from tonml.core import require

from . import kernel as k
from . import release

MAX_BYTES = 262144
FIRST = "0" * 64
LOG_SCHEMA = "ton-v2-local-run-1"


def summary_ms(times):
    n = len(times)
    if not n:
        return {"n": 0}
    xs = sorted(x / 1e6 for x in times)
    return {
        "n": n,
        "p50_ms": xs[(n - 1) // 2],
        "p95_ms": xs[math.ceil(0.95 * n) - 1],
        "p99_ms": xs[math.ceil(0.99 * n) - 1],
        "max_ms": xs[-1],
        "over_budget": sum(v > k.BUDGET_MS for v in xs),
    }


def timed(predict, readings):
    """Wall clock includes raw file I/O and validation, excludes waiting for the caller."""
    begin = time.perf_counter_ns()
    row = predict(readings)
    return attach(row, time.perf_counter_ns() - begin)


def attach(row, duration):
    require(
        type(duration) is int
        and duration >= 0
        and row["execution_allowed"] is False
        and row["v2"]["sha256"] == release.BUNDLE,
        "Unexpected inference reply",
    )
    late = duration > k.BUDGET_MS * 1_000_000
    v2 = row["v2"]
    if late and v2["policy"]["state"] == "watch":
        # Preserve diagnostics, suppress the stale nomination.
        v2 = {
            **v2,
            "policy": {
                "state": "abstain",
                "reason": "local_timeout",
                "stake_nanoton": None,
            },
        }
    return {**row, "v2": v2, "local_inference_ns": duration, "over_budget": late}
