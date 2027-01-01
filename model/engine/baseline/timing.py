"""Time a forecast against the local inference budget."""

from __future__ import annotations

import time

from model.engine.baseline import payouts as release
from model.engine.common.artifacts import require
from model.engine.policy import selection


def timed(predict, readings):
    """Wall clock includes raw file I/O and validation, excludes waiting for the caller."""
    start_ns = time.perf_counter_ns()
    row = predict(readings)
    return attach(row, time.perf_counter_ns() - start_ns)


def attach(row, duration):
    require(
        type(duration) is int
        and duration >= 0
        and row["execution_allowed"] is False
        and row["v2"]["sha256"] == release.BUNDLE,
        "Unexpected inference reply",
    )
    over_budget = duration > selection.BUDGET_MS * 1_000_000
    baseline = row["v2"]
    if over_budget and baseline["policy"]["state"] == "watch":
        # Preserve diagnostics, suppress the stale nomination.
        baseline = {
            **baseline,
            "policy": {
                "state": "abstain",
                "reason": "local_timeout",
                "stake_nanoton": None,
            },
        }
    return {
        **row,
        "v2": baseline,
        "local_inference_ns": duration,
        "over_budget": over_budget,
    }
