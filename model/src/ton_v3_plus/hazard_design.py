"""Protocol for the age-15 loss and unobserved payment experiment."""

import time

from tonml.core import digest, encode, read, require

from . import (
    cash_report,
    partition,
    resolution,
    support_design,
    support_follow,
    support_study,
)
from .sources import HOME, check_write

OUT = HOME / "loss15"
PLAN = OUT / "design.json"
MODEL = OUT / "fit.json"
REPORT = OUT / "report.json"
L2 = 4.0
CLIP = 1e-5
RULE = ("v3", "logistic", "geometry", "split", "blend")


def lock():
    spec = read(support_design.PLAN, support_study.PLAN)
    ns = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    require(ns < spec["future"]["start"] * 10**9, "Protected periods began")
    doc = {
        "time_ns": ns,
        "code": digest(__file__),
        "n": 7735,
        "sizes": partition.SIZES,
        "arms": RULE,
        "l2": L2,
        "clock": [15, 20, 80],
        "label_delay": 1025,
        "cutoff": read(cash_report.OUT / "fit.json")["cutoff"],
        "history": cash_report.ROLL,
        "late": cash_report.LATE,
        "states": support_study.DATA,
        "support": support_follow.PIN,
        "revisions": resolution.PIN,
        "scope": "Conditional age-15 reduction in squared error of Pr(net <= -20% stake) for each stake including conservative write-offs. Known payouts can be a miss, ordinary liquidation or another recorded resolution. No change to policy. Older and late outcomes and ancillary studies have already been examined. No independent inference from their reuse.",
        "design": "Risk calibration with V3 cash summary only, never V3+ promotions. Pooled logistic regression as log odds correction with fixed ridge penalty. Intercept, risk, ordinary miss, write-off and positive logits, class size, fee. Extra fixed state measurements represent the floor, depth, immediate and worst static loss, single sale threshold and indicators. No issuer identifier. Direct and two-stage arms. The latter fits write-off and known loss given no write-off separately. Enforce zero ordinary known loss if the loss threshold is below the conditional lower bound. Keep write-off component there. This is an experimental assumption, report violations, including resolved outcomes. Fallback to V3 when no history.",
        "primary": "Half original V3, half split. Brier on all historical cuts with one unit weight per launch, plus late 502 unchanged and corrected, vs V3. No tuning. Report unblended, direct without mechanical features and direct with mechanical features. Aggregate loss, AP, log score, calibration, issuer and week resampling, by amount, fee 300bp, December, leave-out-ten, equal issuer, selected. No automatic promotion, even on a win.",
        "validation": "Train daily using only earlier out-of-fold predictions with t+1025<=the original daily training cutoff (the preceding UTC midnight). Refit once before Dec 29 on eligible older predictions only. No hidden warm-up or adaptive use of late outcomes. Scaled, clipped logits to [-11.513,11.513] using p in [1e-5,1-1e-5].",
        "confirmation": "Two prospective, disjoint, separately reported cohorts. Use support inputs at [0,15) matched to post-label archives. Any small number of cases is diagnostic only. No outcomes used to tune weights or inclusion.",
        "future": spec["future"],
        "promotion": False,
        "execution_allowed": False,
        "references": [
            "https://www.stat.ethz.ch/CRAN/web/packages/predRupdate/vignettes/predRupdate_technical.html",
            "https://doi.org/10.1111/j.1467-9868.2007.00587.x",
        ],
    }
    return check_write(PLAN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(lock())
