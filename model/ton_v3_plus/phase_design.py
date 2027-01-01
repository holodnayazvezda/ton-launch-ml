"""Prespecified flow-state probability experiment on age-80 payment laws."""

from __future__ import annotations

import time

from tonml.core import digest, encode, read, require

from . import (
    arrivals_audit,
    arrivals_fit,
    distribution_replay,
    payoff_check,
    support_design,
    support_study,
)
from .sources import HOME, check_write

OUT = HOME / "phase80"
PLAN = OUT / "design.json"
FREEZE = OUT / "operator.json"
REPORT = OUT / "report.json"
CLASSES = ("quiet", "buy_only", "sell_only", "both", "entry_gap")
ARMS = ("forest", "process", "blend", "payoff", "fixed_bands")
HOURS = ("first", "extra")


def lock():
    future = read(support_design.PLAN, support_study.PLAN)["future"]
    now = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    require(now < future["start"] * 10**9, "Late experiment")
    rule = {
        "time_ns": now,
        "code": digest(__file__),
        "clock": [80, 85, 245],
        "classes": CLASSES,
        "arms": ARMS,
        "process": arrivals_audit.PIN,
        "series": arrivals_fit.COUNTS,
        "forest": distribution_replay.PIN,
        "payoff": payoff_check.PIN,
        "future": future,
        "archive": "Uranus v3.1, base fee 300bp. Same age-80 launches as the count and distribution archives. 847 training, then 606 evaluation. These datasets have been examined in previous experiments. Exploratory, no independent statistical selection.",
        "target": "Joint state of subsequent filled trades. Any trade in [80,85) takes precedence. Otherwise, in [85,245), neither direction, only buys by any address, only sells, or both directions. Use a five-way inclusion/exclusion probability from the prior three-channel self-exciting model. No further fitting.",
        "operator": "Use the frozen forest sample weights conditional on each of five states and tilt those masses to the predicted state law. All sizes share the exact same neighbor weights. Primary half new law plus half original forest. No changes to purchase actions. Report raw process update and a different operator, restoring the six pre-existing economic margins after tilting the flow mass with the half blend.",
        "primary": "Compare average CRPS for capped conservative net payouts over all four sizes at once, half blend vs original forest. Same nTON outcomes for all arms.",
        "secondary": "Compare Brier of five-way flow to direct forest. Compare net-mean MSE, positive and loss Brier, coverage, positive part of CRPS, and economic-band preserving variant vs payoff. Report paired 4000-draw issuer intervals, one day omission and ten most helpful issuer omissions. Use same forecast parameters for both new hours separately. Record coverage and insufficient samples. Never change selection after a result.",
        "references": [
            "https://arxiv.org/abs/1502.04592",
            "https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf",
        ],
        "promotion": False,
        "execution_allowed": False,
    }
    return check_write(PLAN, encode(rule, pretty=True))


if __name__ == "__main__":
    print(lock())
