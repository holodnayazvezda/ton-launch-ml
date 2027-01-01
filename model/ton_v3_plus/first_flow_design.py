"""Age-15 transfer of the secondary arrival experiment. No production changes."""

import time

from tonml.core import digest, encode, read, require

from . import arrivals_audit, retention_design
from . import demand_model as m
from . import flow_design as f
from .sources import HOME, check_write

OUT = HOME / "first_flow"
RULE = OUT / "design.json"
EVIDENCE = OUT / "counts.json.gz"
MODEL = OUT / "fit.json"
REPORT = OUT / "report.json"
BINS = (15, 20, 30, 45, 60, 80)


def lock():
    ns = read(RULE)["time_ns"] if RULE.exists() else time.time_ns()
    slots = m.study()["future"]
    require(ns < slots["start"] * 10**9, "Late time")
    doc = {
        "time_ns": ns,
        "code": digest(__file__),
        "earlier": arrivals_audit.PIN,
        "flow": digest(f.EVIDENCE),
        "flow_estimates": digest(f.MODEL),
        "paired": digest(retention_design.INDEX),
        "future": slots,
        "clock": [15, 20, 80],
        "knots": BINS,
        "training": "Uranus v3.1 fee 3% launches only, no conditioning on subsequent +80 eligibility. Training period December 13–27, with 875 tokens, evaluation December 28–31 on 615, excluding only the existing masked risk and profit outcomes. Earlier June-November 1077 launches for intensity features alone.",
        "method": "Same discrete count specification as the age-80 study, beginning at +15 and ending before +80. Fit three types of intensity from 875 histories to predict at least one external buy. Compare a fixed half blend vs 17-feature ridge and also show the unblended process. Use only [0,15) events and marginalize the 5s delivery gap.",
        "primary": "Compare average Brier for external demand of half vs 17-feature ridge on the 615 later launches with paired intervals by issuer, only historical research. Use a separate supplemental frozen future comparison on the same last two windows as the demand study.",
        "secondary": "Learn THREE early intensities from 1077 older histories, fixed before the 875 December launches used for training predictors of positive net payout and 20% drawdown incl. unknown outcomes for 1 TON. Compare addition of all three intensities to each of the 17-feature and retained controls, using original ridge settings. Include a paired comparison on the 465 later rows matching V3, with original and corrected labels. No post-selection, no trade, no adoption based on this study.",
        "known": "A favorable +80 order flow result and early retained control scores were already seen on overlapping dates. This is a new transformation on the same archive, not an independent trial.",
        "execution_allowed": False,
        "promotion": False,
    }
    return check_write(RULE, encode(doc, pretty=True))


if __name__ == "__main__":
    print(lock())
