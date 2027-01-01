"""One fixed follow-up to the documented support discrepancy in depth_mean."""

import time

from tonml.core import digest, encode, read, require

from . import (
    anchor_follow,
    anchor_study,
    anchor_view,
    support_bound,
    support_calc,
    support_follow,
)
from .sources import HOME, check_write

OUT = HOME / "bounded15"
PLAN = OUT / "design.json"
FREEZE = OUT / "operator.json"
REPORT = OUT / "report.json"
ARMS = ("cash", "depth", "bounded", "clamp")
FIELDS = (
    "crps",
    "mse",
    "loss_brier",
    "mean",
    "loss",
    "minimum",
    "mass_in_gap",
    "q10",
    "q50",
    "q90",
    "cover",
    "invalid_q",
    "crps_upper",
)


def lock():
    spec = read(anchor_study.d.PLAN, anchor_study.PLAN)
    ns = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    require(ns < spec["future"]["start"] * 10**9, "Future already started")
    doc = {
        "time_ns": ns,
        "code": digest(__file__),
        "depth": anchor_follow.PIN,
        "archive": anchor_view.RESULT,
        "clock": [15, 20, 80],
        "future": spec["future"],
        "cutoff": spec["cutoff"],
        "floor": digest(support_bound.__file__),
        "projection": digest(support_calc.__file__),
        "snapshot": support_follow.PIN,
        "arms": ARMS,
        "fields": FIELDS,
        "motivation": "Internal audit found 151/2008 late profiles with a depth_mean quantile strictly within the conditional forbidden interval. Known labels, archived sensitivity test only. Use the same fixed gap projection after conditioning on depth. Archive windows have been reused. No trading choice.",
        "target": "Eliminate unsupported q10/q50/q90 under ordinary exit or writeoff, with unchanged capped mean and nonnegative-tail distribution. Track mass assigned to the minimum separately from pre-projection unresolved-payment probability. Neither projected risk nor minimum mass is a trading input.",
        "comparators": "Original cash15, depth_mean alone, depth_mean then mean-preserving projection on the open gap, and depth_mean moving the gap to its right edge only. The last intentionally sacrifices the mean and preserves the write-off mass. If a valid floor is unavailable, preserve the unmodified depth result and count separately.",
        "tests": "Calculate proper score decomposition of both halves of the outcome axis (split at zero), mean, minimum mass, loss Brier, coverage, pinball, impossible quantile counts. Require L2 non-increase on admissible labels and disclose violations of the model. Compare 154 rolling cuts, 502 archive and its corrected labels, two future slots. Equal weight per launch. No tunable parameters, no statistical selection, no guarantee at migrations.",
        "primary": "Compare bounded vs depth on unsupported quantiles and CRPS under unchanged upper-tail scores. The score gain is a mathematical result within support, not evidence for detecting winners. Show loss probability changes explicitly.",
        "promotion": False,
        "execution_allowed": False,
    }
    return check_write(PLAN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(lock())
