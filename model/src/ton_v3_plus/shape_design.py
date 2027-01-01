"""One registered post-processing experiment. Never changes V3 history or actions."""

from __future__ import annotations

import time

from tonml.core import digest, encode, read, require

from . import field_view, portable
from .sources import HOME, check_write

OUT = HOME / "joint15"
PLAN = OUT / "design.json"
FREEZE = OUT / "operator.json"
REPORT = OUT / "report.json"


def register():
    extra = read(HOME / "extension_hour/protocol.json", field_view.EXTRA)
    now = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    require(extra["created_ns"] < now < extra["start"] * 10**9, "Late experiment")
    spec = {
        "time_ns": now,
        "clock": [15, 20, 80],
        "version": extra["v3_plus"],
        "code": digest(__file__),
        "profiles": list(portable.COLUMNS),
        "problem": "A diagnostic on +15 is suppressed on some rows because six separately estimated marginals need not be jointly attainable. Never silently replace the recorded fields.",
        "approach": "Euclidean projection of all six outputs in their native dimensionless units with equal weights onto the convex hull of feasible joint label endpoints. Ordinary payout is used for ROI, loss and positive; conditional simulation for gain, miss and robustness.",
        "vertices": "At stake S in nTON start with unknown (-S-16967256) with gain or miss, loss [-S-16967256,-S/5], ordinary miss at -388735, mild [-S/5+1,0], positive [1,S/5-10000001], nominal gain [S/5-10000000,S] robust or not. Divide the ROI component by S. Include full writeoff even with conditional nominal gain. Validate all labels. If any assumption fails, widen the set explicitly or withhold the module.",
        "secondary": "Report separately shifts of all six scores, the worst individual loss, positive score by size, the original visible subset and selected profiles. Also compare limiting only the gain-incompatible positive estimate with the other five fields fixed when feasible, flag impossible rows. No substitution into the execution policy.",
        "primary": "Mean six-coordinate squared loss per profile on historical OOF, reused late archive and untouched supplemental hour separately. Report before versus after for every component. Count projection corrections, decreases and increases above 1e-10. Do not equate aggregate improvement forced by convexity with alpha.",
        "evaluation": "History uses all 30937 valid sizes, then all valid size profiles in the 503 previously studied launches. Keep all abstentions separate. No learned parameters. Do not train or choose weights from observed errors.",
        "monitor": {
            "protocol": field_view.EXTRA,
            "start": extra["start"],
            "end": extra["end"],
            "role": "Post hoc replay of the unmodified V3+ columns only. No change to collection or the original 5h or 1h evaluation. No delivery claim.",
        },
        "sources": {
            "history": digest(HOME / "scores.npz"),
            "late": digest(HOME / "late.json"),
        },
        "training": False,
        "execution_allowed": False,
        "promotion": False,
        "trading_signal": False,
    }
    return check_write(PLAN, encode(spec, pretty=True))


if __name__ == "__main__":
    print(register())
