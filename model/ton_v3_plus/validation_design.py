"""Secondary temporal sensitivity checks. Never alter the already fixed candidate."""

from __future__ import annotations

import time

from tonml.core import digest, encode, read

from . import choose, fit, matrix
from .sources import HOME, check_write

ROOT = HOME / "nested"
PLAN = ROOT / "protocol.json"
POOL = ("genesis", "combined", "returns", "history", "burst", "smooth", "focused")


def lock():
    design = {
        "study": "Residual selection optimism",
        "matrix": digest(matrix.MANIFEST),
        "first_screen": digest(fit.SHORTLIST),
        "locked_candidate": digest(choose.CANDIDATE),
        "status": "Secondary robustness only. No replacement of deployed estimates, learned weights, signals or final holdout.",
        "pool": POOL,
        "arms": 7,
        "neutral_below": 500,
        "clock": "At the first eligible daily cutoff of each UTC month ending in December 2026 use only outcomes fully matured before that cutoff. Freeze selection and weights for the entire month, train the underlying trees daily on data matured by the same day. Never re-use December outcomes for selection.",
        "selection": "Repeat the four-date screen within each past cohort, then choose the two best overall plus one specialized third as in the main design; use daily OOF results for the same convex grid. Freeze before testing each month. V3 fallback before 500 launches. The methods were researched on these archives, so still not independent.",
        "commercial": "Keep the exact V3 decision method. Report the unfiltered economic counterfactual even if it is worse. For signal ranking compare P(+20%) using historical top 1% and 5% thresholds by past score with 500 mature launches. No threshold tuning.",
        "exclusions": "Never rank by realized cash or ex-post stake. Do not mix the conditional nominal event and the stressed cash outcome. No tuning on later 439, 188, or other sealed windows.",
        "execution_allowed": False,
        "trading_signal": False,
        "created_ns": read(PLAN)["created_ns"] if PLAN.exists() else time.time_ns(),
    }
    return check_write(PLAN, encode(design, pretty=True))


if __name__ == "__main__":
    print(lock())
