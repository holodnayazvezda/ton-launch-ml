"""Age-80 predictive study of observable holder-side inventory and recent activity."""

import time

from tonml.core import digest, encode, read, require

from . import phase_check, phase_fit
from . import phase_design as p
from .sources import HOME, check_write

OUT = HOME / "exposure80"
PLAN = OUT / "design.json"
EVIDENCE = OUT / "ledger.json.gz"
MODEL = OUT / "fit.json"
REPORT = OUT / "report.json"
L2 = 10.0
ARMS = ("forest", "hawkes", "ridge8", "ridge_inventory", "combined")
CASH = ("forest", "ridge8", "ridge_inventory", "combined", "payoff", "fixed_bands")


def lock():
    future = read(p.PLAN, phase_fit.PLAN)["future"]
    now = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    require(now < future["start"] * 10**9, "Slot already open")
    doc = {
        "time_ns": now,
        "code": digest(__file__),
        "phase": phase_check.PIN,
        "classes": p.CLASSES,
        "future": future,
        "clock": [80, 85, 245],
        "arms": ARMS,
        "payouts": CASH,
        "l2": L2,
        "reason": "The original process overstated sale-only probability in the archive and hurt full CRPS. Test a new state description of who might still be able to sell. These data have been explored multiple times already, so this is not new confirmation.",
        "scope": "Same training and comparison set as 5-state process. Build an observable balance proxy at t0+80 by summing signed executed jetton quantities by address from the preceding trades. Missing transfers can make a proxy negative. Count their severity, do not claim a real balance. No future, address identity, time of day, issuer memory or late label is a model input.",
        "statistics": "Fixed features of the issuer, external holders, concentration, sell-through, residual exposure, recency, monotone amount changes and time. Multinomial logistic ridge with intercept, slopes penalty 10, mean and scale from the 847 inputs, clipped at five train stdev. One 8-input control, one 8 plus exposure fit, a simple equal mixture of the new fit with the same forest mass, no tuning. The uncalibrated Hawkes forecast is a second reference.",
        "primary": "Compare five-category Brier (sum over classes) of the inventory fit against 8-feature control, on all 606 archive launches.",
        "secondary": "Compare state log loss, calibration and per-class Brier. Convert phase probabilities to payment CDF by within-class reweighting of the frozen forest, measure CRPS, MSE and Brier of positive and loss20 at 4 sizes. Economic-state preserving update only for the blend. Issuer CI 4000, ten-issuer sensitivity, days and issuer weights. Separately report the two hours in the original phase study. No change to policy.",
        "references": [
            "https://arxiv.org/abs/1809.08060",
            "https://arxiv.org/abs/2107.12872",
            "https://arxiv.org/abs/1312.0563",
        ],
        "promotion": False,
        "execution_allowed": False,
    }
    return check_write(PLAN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(lock())
