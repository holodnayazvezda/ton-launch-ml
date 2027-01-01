"""Count tails of filled buys, using the existing immutable event model."""

import time

from tonml.core import digest, encode, read, require

from . import arrivals_audit
from . import arrivals_fit as base
from . import demand_model as m
from .sources import HOME, check_write

OUT = HOME / "counts"
MODEL = OUT / "model.json"
REPORT = OUT / "report.json"
PLAN = OUT / "design.json"
AT = (1, 2, 3, 5, 10)
LIMIT = 10


def lock():
    ns = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    slots = m.study()["future"]
    require(ns < slots["start"] * 10**9, "Late time")
    doc = {
        "time_ns": ns,
        "code": digest(__file__),
        "forecast": arrivals_audit.PIN,
        "data": base.COUNTS,
        "clock": [80, 85, 245],
        "future": slots,
        "levels": AT,
        "last": LIMIT,
        "population": "Same 847 December training and 606 later 3% launches as the initial study, no conditioning on subsequent fills. Use only seconds 0 to 79 for prediction. Counts include repeat buyers, exclude creator and include neither requests nor failed transactions. Number of actual filled buys in [85,245).",
        "known": "A preliminary review suggested positive average counterfactual cash for the nine observed test examples with at least five buys. This is outcome information, unavailable to the model. The level five is descriptive. All December results are exploratory.",
        "model": "With the three-channel count model held fixed use the probability generating function of all future cluster events, retaining degrees 0 to 9 and all remaining probability mass at 10+. Do not assume zero events at unobserved seconds 80-84. Direct reference is the existing eight inputs, ridge penalty 10, one model per threshold, Euclidean isotonic repair in count order. Fixed half blend of process tails and repaired reference. No calibration or model tuning.",
        "primary": "Compare average of the Brier losses at four thresholds 2,3,5,10 between half blend and repaired reference. Equal launch weight, paired issuer bootstrap with 4000 draws, omit each calendar day and ten favorable issuers. Threshold 1 excluded from primary endpoint due to prior selection.",
        "secondary": "Compare raw process, direct model and mixture at all levels. Show Brier, average precision and predicted means, paired intervals, and profitability of top groups defined by the 90th percentile of each training prediction (higher). Never trade. Separately evaluate same frozen last two windows as external demand.",
        "method_source": "https://www.cambridge.org/core/journals/journal-of-applied-probability/article/abs/cluster-process-representation-of-a-selfexciting-process/E836A3D07D808068E2F9F3E7E366B081",
        "promotion": False,
        "execution_allowed": False,
    }
    return check_write(PLAN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(lock())
