"""One constrained projection of an early empirical law onto fixed probabilities."""

import time

from tonml.core import digest, encode, read, require

from . import law_design, law_follow, law_study
from .sources import HOME, check_write

OUT = HOME / "anchor15"
PLAN = OUT / "design.json"
FREEZE = OUT / "fit.json"
REPORT = OUT / "report.json"
ARMS = ("base", "depth_fixed", "depth_mean", "depth_v3", "plain_v3")


def lock():
    spec = read(law_design.DESIGN, law_study.PLAN)
    ns = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    require(ns < spec["future"]["start"] * 10**9, "Late projection")
    doc = {
        "time_ns": ns,
        "code": digest(__file__),
        "law": law_follow.PIN,
        "arms": ARMS,
        "clock": [15, 20, 80],
        "future": spec["future"],
        "cutoff": spec["cutoff"],
        "motivation": "Transfer the secondary positive finding on depth to a mean-compatible CDF without moving the original probabilities. Retrospective data reused repeatedly, no statistical selection or promotion.",
        "problem": "Freeze each of six base-law masses: write-off, refusal, settled loss of at least 20%, settled other nonpositive, strictly positive but below net 20%, and net at least 20%. Inside each ordinary cell, use the empirically regularized depth law from law15 without calendar reweighting. If needed, impose an overall mean by L2 projection in cumulative probability space, on the same within-band integer support, preserving all six probabilities. For an infeasible mean clamp to the nearest feasible one and count it explicitly. Refusal and write-off retain their fixed payouts. No issuer or date inputs.",
        "primary": "Compare average age-15 CRPS after restoring the original cash15 mean and cell probabilities (depth_mean) to cash15 itself. Same 154 daily cuts and two later label sets. Inspect mean-preservation numerically, not as evidence of improved mean prediction. Use separate prospective hours registered in advance.",
        "secondary": "Compare just the six-cell adjustment with no mean constraint and projection to raw V3 capped ROI, with and without depth. Report pinball loss 10/50/90, coverage, MSE and fraction outside support. Paired 4000-draw issuer and week sensitivity, drop ten favorable issuers, drop single days. Distinguish MSE gains from truncation artifacts. Document any shifts to extreme simulated outcomes.",
        "derivation": "Under CRPS geometry a fixed outcome mass in each disjoint interval fixes the CDF at the interval ends. Subtract all fixed atoms, including the refusal, before modifying the remaining CDF. On the nonconstant subintervals a shared vertical shift clipped to the two cell bounds solves the mean-constrained least-squares problem. Solve monotonically. This is a separate implementation and an empirical question.",
        "references": [
            "https://proceedings.mlr.press/v84/rowland18a.html",
            "https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf",
        ],
        "promotion": False,
        "execution_allowed": False,
    }
    return check_write(PLAN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(lock())
