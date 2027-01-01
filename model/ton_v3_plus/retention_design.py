"""Paired risk comparison. No policy change or online updates during scoring."""

from __future__ import annotations

import time

from tonml.core import digest, encode, read, require

from . import cash_report, resolution_design
from . import flow_design as f
from .sources import HOME, check_write

OUT = HOME / "retention"
PLAN = OUT / "design.json"
INDEX = OUT / "pairs.json"
RESULT = OUT / "report.json"


def register():
    inputs = {
        k: digest(f.OUT / k)
        for k in ("matrix.json.gz", "weights.json", "validation.json")
    }
    require(
        inputs["validation.json"]
        == "2a98a6b0257df6b385acd56db1ae83eccff88c08a8b1f901174b0c2597007680",
        "Earlier results changed",
    )
    return check_write(
        PLAN,
        encode(
            {
                "issued_ns": read(PLAN)["issued_ns"]
                if PLAN.exists()
                else time.time_ns(),
                "code": digest(__file__),
                "flow": inputs,
                "baseline": cash_report.LATE,
                "corrections": digest(resolution_design.LATE),
                "task": "Compare the current V3 risk score with a 17-feature December model and its retained-supply expansion, trained only before 28 December. Frozen estimates for +15, entry at +20, exit +80, 1 TON, fee 3%, same lower bound and write-off cost.",
                "known": "A secondary result on the older 614 usable outcomes suggested 12.75 percent less Brier loss vs the 17-feature model. This led to this study. Not a new or blind test. Original V3 training reaches 29 December 00 UTC, so evaluate only identical members of the 502 newer archived launch cohort.",
                "primary": "Compare Brier with the incumbent on the subset aligned in both samples. No replacement or new training. Keep unresolved conservative outcomes. Include a prespecified equal average with the incumbent as a sensitivity.",
                "secondary": "Compare original vs independently recovered labels without retraining. Report average precision, log loss, group-based paired intervals by issuer, equally weighted issuers, exclusion of a day and of the 10 most favorable issuers. Inspect the group with existing external buyers. Dynamic early-sale counters need previous finishes including held-out earlier dates, subject to observation time and archival coverage. No extrapolation to stale snapshots.",
                "execution_allowed": False,
                "promotion": False,
            },
            pretty=True,
        ),
    )


if __name__ == "__main__":
    print(register())
