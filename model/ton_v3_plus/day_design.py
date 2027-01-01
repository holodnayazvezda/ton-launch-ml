"""Prevent the most prolific day alone from dominating estimated flow and cash."""

import time

from tonml.core import digest, encode, read, require

from . import arrivals_audit, exposure_audit, phase_check, phase_fit
from . import phase_design as p
from .sources import HOME, check_write

OUT = HOME / "day80"
PLAN = OUT / "design.json"
FREEZE = OUT / "fit.json"
REPORT = OUT / "report.json"
CAP = 64
NAMES = (
    "forest",
    "day_forest",
    "original",
    "day_process",
    "ridge",
    "day_ridge",
    "inventory",
    "day_inventory",
    "mixture",
)
CASH = ("forest", "day_forest", "fixed", "day_fixed", "process_blend", "mixture")


def lock():
    prior = read(p.PLAN, phase_fit.PLAN)
    ns = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    require(ns < prior["future"]["start"] * 10**9, "Too late")
    doc = {
        "time_ns": ns,
        "code": digest(__file__),
        "flow": phase_check.PIN,
        "inventory": exposure_audit.PIN,
        "clock": [80, 85, 245],
        "phase": p.CLASSES,
        "future": prior["future"],
        "hawkes": arrivals_audit.PIN,
        "payouts": CASH,
        "arms": NAMES,
        "cap": CAP,
        "background": "415 of 847 training launches share one day with many synchronized sales. This motivated the experiment after inspecting flow errors in the 606 outcomes. Exploratory, not an independent trial.",
        "rule": "For any UTC training day with n eligible launches assign min(1,64/n) to every launch on that date. Rescale to unit mean for the fits. No labels enter the weight definition. No exclusion, day search or optimization. Do not weight observations at evaluation. Refit the fixed three-channel count process, two fixed multinomial regressions and rebalance the historical forest estimation weights without changing any tree.",
        "primary": "Compare five-category Brier of the weighted process against the original process. Always report the absolute comparison to the honest forest and to the direct eight-variable state classifier.",
        "secondary": "Compare day-weighted forest payment CRPS against original, with and without fixed grid bands. Also show the average of weighted forest and weighted process with day forest conditional laws, and a mixture of the three weighted learners (day forest, day ridge8, day process). Test external demand from the weighted process and the 50/50 with the unchanged 8-input demand fit. Report paired issuer bootstrap, day/issuer exclusions and original positions. Same two one-hour follow-up cohorts. No policy change.",
        "execution_allowed": False,
        "promotion": False,
    }
    return check_write(PLAN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(lock())
