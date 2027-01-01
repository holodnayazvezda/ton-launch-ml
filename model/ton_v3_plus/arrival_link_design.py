"""Separated temporal training for an arrival-process augmented cash model."""

import time

from tonml.core import digest, encode, read, require

from . import arrivals_audit, arrivals_fit, grid
from . import demand_model as m
from .sources import HOME, check_write

OUT = HOME / "arrival_link"
RULE = OUT / "design.json"
EVIDENCE = OUT / "old.json.gz"
MODEL = OUT / "model.json"
REPORT = OUT / "report.json"


def lock():
    spec = m.study()
    ns = read(RULE)["time_ns"] if RULE.exists() else time.time_ns()
    require(ns < spec["future"]["start"] * 10**9, "Too late")
    return check_write(
        RULE,
        encode(
            {
                "time_ns": ns,
                "code": digest(__file__),
                "sample": m.SAMPLE,
                "forecast": arrivals_audit.PIN,
                "reused": arrivals_fit.COUNTS,
                "grid": grid.RULE,
                "future": spec["future"],
                "clock": [80, 85, 245],
                "fee_bps": 300,
                "question": "Does the ordering of trades add value beyond the 8 current features for the probability of a net positive outcome? Event-count study already inspected. This is post hoc and does not change policy.",
                "fit": "Train a 3-type Poisson count process only on the June-November historical source of 1053 launches with the same +80 eligibility. Remove a row only if transaction interpretation was previously marked incomplete. Use the existing frozen count formula, age intervals, intensity prior and penalty. No test or December row enters the process fit. Score conditional probabilities of an external buy, creator buy and sale in [85,245) given [0,80). Train the 24 separate economic probability heads on 847 recent launches and project each stake independently onto the six-state simplex, retaining the original training and evaluation cohorts. Each arm uses L2 strength 10 on standardized features clipped at 5. No stake pooling.",
                "arms": [
                    "production eight-variable control",
                    "eight + external probability",
                    "eight + three probabilities",
                    "three probabilities alone",
                ],
                "primary": "Compare average of the four stake-specific Brier losses for net positive outcome between 8+3 and 8 on the 606 later launches, resampling whole issuers (4000 draws). Keep payouts, failures and writeoffs in the denominator, plus explicit unknown and miss probabilities.",
                "secondary": "Compare mean of all 24 losses, per-event and at 1 TON, AP, loss conditional on original upper group, deletion of ten best issuers and one day at a time. Show top group selected solely by q90 of 1 TON positivity in training and arithmetic net, no trading. A supplemental frozen two-hour sample uses the same study as demand. New inputs unavailable or empty must not be forced into the reference. No refitting or threshold search.",
                "execution_allowed": False,
                "promotion": False,
            },
            pretty=True,
        ),
    )


if __name__ == "__main__":
    print(lock())
