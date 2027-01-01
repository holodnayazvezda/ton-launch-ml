"""One pre-specified factorization of risk of a gain, plus controls."""

import time

from tonml.core import digest, encode, read, require

from . import (
    arrivals_audit,
    arrivals_fit,
    payoff_check,
    phase_check,
    reserve_fit,
    support_design,
    support_study,
)
from .sources import HOME, check_write

OUT = HOME / "route80"
PLAN = OUT / "design.json"
FREEZE = OUT / "operator.json"
REPORT = OUT / "report.json"
ARMS = (
    "grid",
    "constant",
    "forest",
    "converted_forest",
    "global_rates",
    "any_buyer",
    "direct_role",
    "route",
    "blend",
)


def lock():
    future = read(support_design.PLAN, support_study.PLAN)["future"]
    now = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    require(now < future["start"] * 10**9, "Late registration")
    doc = {
        "time_ns": now,
        "code": digest(__file__),
        "clock": [80, 85, 245],
        "future": future,
        "arms": ARMS,
        "process": arrivals_audit.PIN,
        "series": arrivals_fit.COUNTS,
        "flow": phase_check.PIN,
        "payout": payoff_check.PIN,
        "reserve": reserve_fit.INPUT,
        "target": "Probability of strictly positive pre-entry stressed net at +245 for a new 1 TON attempt, not the nominal threshold. Include rejected entries and full write-offs as non-wins. Same eligibility, same three percent tariff. No trading.",
        "motivation": "An internal exploratory audit of 847 December training and the already seen 606 later cases yielded a possible 2.72 percent decrease in profit Brier on only twelve wins. The effect and sample are known. Not confirmatory. Record exactly one factorization before both subsequent windows and retain all controls.",
        "events": "E: >=1 external executed buy in [85,245), C: at least one creator buy and no external buy, H: reserve change at least the 1 TON breakeven level fixed at +80, P: net positive after costs. Evaluate only P in subsequent windows. H is a training surrogate; other stakes do not use their own threshold.",
        "estimator": "Compute e=P(E), a=P(E or C) via the already fixed 3-type cluster process integrating events over the hidden [80,85). Use 847 already trained distribution-forest neighbors w on x[0,80). Estimate h=e*w(EH)/w(E)+(a-e)*w(CH)/w(C). Map h to p=q0+(q1-q0)*h, where q0,q1 are Jeffreys-smoothed unconditional proportions of P among not H and H. This is a forecast approximation, not an independence assertion. No use of post-entry information as an input.",
        "controls": "Registered grid P+, training constant with Jeffreys smoothing, direct forest P+, convert direct forest H, global smoothed role conditional H rates with e,a, pooled role one forest rate for H given any buyer times a, direct role forest predicting P given E and C with remaining no-purchase group, half route half grid. No post-test intercept. Diagnostic oracle means not deployable.",
        "primary": "Compare Brier for route versus grid at 1 TON on all 606, then irregular small first and extra windows separately. No weight selection, no thresholds from evaluation, no automatic promotion. Other sizes and competing arms constitute sensitivity checks only.",
        "secondary": "AP, log loss, calibration, paired 4000-draw issuer and 6h block intervals, omit dates, remove best ten issuers, conditional unknown assignments, contrast the upper group using each method's 90th training percentile, unknown and rejection counts and actual simulated payout, plus mean-shift oracle as retrospective diagnostic. Significance claims prohibited on reused data.",
        "execution_allowed": False,
        "promotion": False,
    }
    return check_write(PLAN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(lock())
