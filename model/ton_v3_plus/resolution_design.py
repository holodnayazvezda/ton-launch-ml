"""Paired sensitivity to better measurements of early withdrawals. No promotion."""

from __future__ import annotations

import sys
import time

from ton_v2 import corpus
from tonml.core import ROOT, digest, encode, read, require

from . import cash_fit, cash_report, cash_scores, fee_refit, parent_fee
from .sources import HOME, check_write

OUT = HOME / "resolution"
DESIGN = OUT / "design.json"
LATE = OUT / "edits.json"
AGENT = "8afa73e8f111990e939307c433165a1bc63475ccb4ddee93c4149d203c05317b"


def register():
    if not LATE.exists():
        p = ROOT / "research/ton_v3_plus_corrected_alert/events.json"
        edits = read(p, AGENT)["late"]["edits"]
        require(
            len(edits) == len(set((a, b) for a, b, *_ in edits)) == 24
            and len({r[0] for r in edits}) == 6,
            "Invalid historical corrections",
        )
        check_write(LATE, encode({"source": AGENT, "edits": edits}, pretty=True))
    require(read(LATE)["source"] == AGENT, "Wrong update")
    spec = {
        "issued_ns": read(DESIGN)["issued_ns"] if DESIGN.exists() else time.time_ns(),
        "question": "Can the corrected labels improve the forecast of the full capped, stressed return, separately from their mechanical effect on scoring?",
        "design": digest(__file__),
        "inputs": {
            "rolling": cash_report.ROLL,
            "late": cash_report.LATE,
            "original_scores": digest(HOME / "scores.npz"),
            "rolling_changes": fee_refit.EDITS,
            "late_changes": digest(LATE),
            "earlier_parent_refit": digest(parent_fee.RESULT),
            "earlier_tree_refit": digest(fee_refit.REPORT),
            "convention": digest(cash_scores.__file__),
            "training": digest(cash_fit.__file__),
        },
        "method": "Score old and new predictions on identical revised truth. Rebuild historical atoms with the original 154 cutoffs. Incumbent keeps old atom locations and old forecast masses. First intervention changes only the atoms for 128 earlier profiles. Second changes both these atoms and the three economic heads, and refits the two existing trees. Keep the nominal 7-event vector and time, fee, charge and size conventions unchanged. Verify original late predictions before any corrected head comparison. No tuning.",
        "primary": "V3+ cash CRPS on 502 later launches (2008 profiles, 24 labels corrected in validation only), first intervention versus incumbent. Never use late edits for fitting. If authentic model covariates are available, repeat in second intervention.",
        "secondary": "Rolling CRPS, squared error and Brier scores for each intervention. Report per-launch weighted means and paired 95% resampling by issuer, by week in long cohorts only. Inspect December, fee=3%, stake=1 TON and the old watch set. Show the effect of deleting the ten most favorable issuers. Contrast corrected V3 with V3+ using identical data. No order or score threshold changes.",
        "known_limit": "Both calendar groups and marginal writeoff risk have been inspected before. Reused history is a sensitivity analysis, not a new test. Exact on-chain transfers cannot establish counterfactual execution.",
        "execution_allowed": False,
        "promotion": False,
    }
    return check_write(DESIGN, encode(spec, pretty=True))


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    print(register())
