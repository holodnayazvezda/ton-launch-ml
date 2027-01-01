"""One pre-specified experiment on the dependence between trade sizes and arrivals."""

import time

from tonml.core import digest, encode, read, require, utc

from . import arrivals_audit, arrivals_fit, grid, reserve_audit, reserve_fit
from . import demand_model as m
from .sources import HOME, check_write

OUT = HOME / "volume"
PLAN = OUT / "design.json"
SAMPLE = OUT / "records.json.gz"
MODEL = OUT / "model.json"
REPORT = OUT / "report.json"
BEGIN = utc("2027-01-01") + 6 * 3600 + 45 * 60
TICKS = 128
WIDTH = 65536
ENDS = (0, 2, 4, 6)


def lock():
    stamp = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    slots = m.study()["future"]
    require(stamp < BEGIN * 10**9 and slots["end"] == BEGIN + 3600, "Registration time")
    doc = {
        "time_ns": stamp,
        "code": digest(__file__),
        "earlier": arrivals_audit.PIN,
        "clock": [80, 85, 245],
        "grid": grid.RULE,
        "rows": reserve_fit.INPUT,
        "labels": reserve_audit.PIN,
        "tapes": arrivals_fit.COUNTS,
        "prior_study": digest(
            HOME.parents[2] / "research/ton_v3_plus_arrival_econ/summary.json"
        ),
        "future": {
            "start": BEGIN,
            "end": BEGIN + 3600,
            "slot": slots["slots"][-1],
            "parent": slots["parent"],
        },
        "sources": [
            "https://arxiv.org/abs/1602.07663",
            "https://arxiv.org/abs/2001.08442",
        ],
        "scope": "3 percent, 847 training launches before Dec 28, 606 later Dec 28-31 already examined, chronologically later but exploratory only. Burn no reserved launches. Supplement with the fifth pre-specified hour only, after the freeze. No replacement or trading decision based on these comparisons.",
        "target": "One TON, net reserve increase over [85,245) at least the credit threshold for single-purchase break-even computed at +80. Use unchanged and verified reserve80 labels. Distinct from net profit after slippage, rejection and charges.",
        "primary": "Compare average Brier for a volume-dependent cluster model against an otherwise identical pooled three-channel process with unconditional marks. Also compare with the prior direct eight-input logistic regression, the previous mark study and the average probability of the six-channel process and the direct model. No tuning.",
        "channels": "Split each of external buy, creator buy and sale into events whose absolute reserve change is below one quarter of the contemporaneous launch's fixed credit hurdle and those at or above. One hurdle per token, computed at +80 from prefix only. Use actual gross reserve movements, not cash paid to sellers. Fit six linked conditional Poisson intensities [80,245), geometric kernels 5,20,80 and five baseline bins as before. No simultaneous excitation. Same L2=10 on excitation, 0.25 pseudo-events per baseline rate (same total by role).",
        "distribution": "Empirical signed marks normalized by each token's hurdle on actual training events in [85,245). Aggregate within six channels and ignore wallet identity. Exact geometric recursion on complex transforms includes descendants of events in the invisible five seconds. Round nearest to 1/128 hurdle on a circular grid of width 65536. Bound aliasing using exponential moments of gross movement, compare floor/ceil versions. First confirm agreement of reference with the previous pooled implementation. Include every launch, even those with no buys.",
        "secondary": "Compare demand for >=1 other-address buy with the previous pure process. Evaluate Brier, AP, calibration, log loss, 4000 paired issuer bootstrap, fixed six-hour blocks, equal issuer weights and deletion of ten favorable issuers. Contrast high score groups at the fixed 90th training percentile and net cash at 1 TON incl. write-offs. No promotion or training on January.",
        "promotion": False,
        "execution_allowed": False,
    }
    return check_write(PLAN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(lock())
