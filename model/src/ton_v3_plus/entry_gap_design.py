"""One targeted check on the unseen five-second interval before a purchase."""

from __future__ import annotations

import time

from tonml.core import digest, encode, read, require

from . import (
    arrivals_fit,
    arrivals_view,
    distribution,
    field_view,
    partition,
    phase_math,
    route_view,
)
from .sources import HOME, check_write

OUT = HOME / "entry_gap80"
PLAN = OUT / "design.json"
FREEZE = OUT / "operator.json"
REPORT = OUT / "report.json"
ARMS = ("grid", "forest", "gap", "roles_and_gap", "roles")
SEED = 981002


def register():
    ext = read(HOME / "extension_hour/protocol.json", field_view.EXTRA)
    now = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    require(now < ext["start"] * 10**9, "Extra test already started")
    plan = {
        "time_ns": now,
        "code": digest(__file__),
        "ages": [80, 85, 245],
        "fee_bps": 300,
        "arms": list(ARMS),
        "seed": SEED,
        "route": route_view.PIN,
        "series": arrivals_fit.COUNTS,
        "process": arrivals_view.FIT,
        "clusters": digest(phase_math.__file__),
        "forest": digest(distribution.__file__),
        "grid": digest(partition.__file__),
        "future": {
            "protocol": field_view.EXTRA,
            "start": ext["start"],
            "end": ext["end"],
        },
        "reason": "The only extra hurdle hit for 2 TON vs 1 on 847 was a simulated miss after a buy inside [80,85). A later cash gain can be unavailable because of pre-entry activity. Use the fixed 3-channel point process as a forecast of the unobserved timing, without labeling or reading a live order.",
        "prediction": "Compute probability of at least one buyer (creator or external) during [80,85), marginalized over every possible intermediate operation, from the frozen process. With the existing forest weights estimate conditional empirical distribution of all six statuses of each size given the binary gap flag. Average using process probabilities. Nothing is refit. If no weighted support in a branch, revert to unconditional forest that row. No simulated refusals excluded.",
        "primary": "Compare average Brier for a nominal missed entry over the four stakes, gap versus grid, using 606 already studied launches. Secondary comparisons report the same measure for positive net gain and the mean of six Briers. Also compare the buy-in-gap probability to the forest. Supplemental hour separately, if any.",
        "ablation": "Additionally split gap/no gap by external, creator-only or quiet in [85,245). Exact joint probabilities from cluster survival. Compare reweighted forest over the six groups and three roles alone. Use the same fallback, report counts and minimum group support. Never inject independent marginals.",
        "uncertainty": "Compare primary paired changes by issuer and UTC 6h blocks, 4000 draws, omit each calendar day and omit 10 most favorable rows. Report risk, calibration, AP, number of actual misses and positives, early buyer prevalence. No re-ranking of the earlier models by these controls.",
        "action": "Research only. Do not change any policy or gate. No production substitution on the reused sample. A +80 forecast must accept only events with ages in [0,80).",
        "execution_allowed": False,
        "training": False,
        "promotion": False,
    }
    return check_write(PLAN, encode(plan, pretty=True))


if __name__ == "__main__":
    print(register())
