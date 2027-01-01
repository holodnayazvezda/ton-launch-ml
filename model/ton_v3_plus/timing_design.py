"""Fixed target and comparison for the waiting time until external demand."""

from __future__ import annotations

import time

from tonml.core import digest, encode, read, require

from . import arrivals_audit, arrivals_fit, field_view, phase_math
from .sources import HOME, check_write

OUT = HOME / "timing80"
PLAN = OUT / "design.json"
FREEZE = OUT / "operator.json"
REPORT = OUT / "report.json"
AGES = (80, 85, 245)
MARKS = (10, 30, 60, 100, 160)
SEED = 960084
ARMS = ("ridge_count", "same_total", "process", "timed")


def register():
    ext = read(HOME / "extension_hour/protocol.json", field_view.EXTRA)
    now = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    require(now < ext["start"] * 10**9, "Future sample already open")
    plan = {
        "time_ns": now,
        "code": digest(__file__),
        "ages": AGES,
        "deadlines_after_entry": MARKS,
        "fee_bps": 300,
        "arms": ARMS,
        "seed": SEED,
        "process": arrivals_audit.PIN,
        "series": arrivals_fit.COUNTS,
        "survival": digest(phase_math.__file__),
        "future": {
            "protocol": field_view.EXTRA,
            "start": ext["start"],
            "end": ext["end"],
        },
        "data": "Same 847 training prefixes and 606 extensively re-used launches, then the previously fixed extra hour separately. Report on all eligible launches including periods with no future demand.",
        "target": "First executed non-creator buy in [85,245) given only events in [0,80). Ordered outcomes numbered 1..160 for t=85..244, 161 for no event. The five hidden seconds are integrated out. Times are integer ledger seconds, not receipt times or execution latencies.",
        "arms_math": "Let L be existing ridge probability of any external buy, H_d prior Hawkes cumulative probability by deadline d, M=(L+H_160)/2, G_d conditional empirical CDF of event times for the 847 train launches with an event. CDFs: ridge_count = L*G_d; same_total = M*G_d; process = H_d; timed = M*H_d/H_160. No additional estimator or fitted hyperparameters. Positive immigration ensures nonzero H_160. Endpoint of timed and same_total must agree with the previously frozen mixture on every launch.",
        "primary": "Mean squared error of the cumulative indicator at all 160 integer deadlines (ranked probability score divided by 160), averaged equally by launch. Compare timed vs same_total. The endpoint probability is identical: isolates value of time profile. No re-ranking of alternatives.",
        "secondary": "Report all four arms, marginal Briers, predicted/observed shares for the five stated deadlines, normalized score conditional on observing an event, leave-day and omit ten most favorable creators. Compare time profile vs joint probability improvement by holding CDF G fixed and changing L to M. 4000 paired bootstrap draws separately over creators and UTC 6-hour blocks. No inference for extra hour.",
        "action": "No changes to trading, policy, sizes or timestamps. No display of a personalized time curve unless timed beats same_total on primary and on removing the ten most favorable creators. If not, report the empirical-time reference separately as descriptive only. No timing decisions.",
        "references": [
            "https://arxiv.org/abs/1507.02822",
            "https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf",
        ],
        "promotion": False,
        "execution_allowed": False,
    }
    return check_write(PLAN, encode(plan, pretty=True))


if __name__ == "__main__":
    print(register())
