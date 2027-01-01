"""Predeclare a separate measure of ordinary settlement uncertainty."""

from __future__ import annotations

import time

from tonml.core import digest, encode, read

from . import matrix
from .sources import HOME, check_write

ROOT = HOME / "coverage"
PLAN = ROOT / "protocol.json"


def lock():
    design = {
        "scope": "Secondary diagnostic of failure to determine an ordinary cash payout, not a financial loss forecast. Never trade on it. It cannot change the primary model or rule.",
        "target": "One probability per amount of ordinary_status == unknown. Strict and bounded are known and misses are measured separately. Do not equate conditional unsupported with ordinary unknown.",
        "reference": "Out-of-fold V3 conditional unsupported as proxy and expanding matured ordinary frequency with 20 pseudo-launches at 2% unknown per stake.",
        "comparison": "Score every active profile, then average per token. Primary cohort excludes launches with a successful visible creator claim before 15s. No substitutions for known write-off rules. Publish full and recent 3% cohorts.",
        "fit": "Daily chronological complete launches with labels mature as of cutoff. Exclude early creator claims. ExtraTrees regressor (48 trees, min leaf 24, depth 10, 28 features, seed 31125) on the fixed combined causal view. Single specification. No search. Equal launch weight. Compare unblended and a declared half-blend with the prior; primary is the unblended forest.",
        "validation": "Use Brier score and log loss, AP per size, calibration, December, clustered uncertainty and sensitivity to owners. Report post-cutoff separately. No auto-promotion. A notice of an early claim is not an issuer sale.",
        "matrix": digest(matrix.MANIFEST),
        "design": matrix.PIN,
        "execution_allowed": False,
        "trading_signal": False,
        "shadow": True,
        "created_ns": read(PLAN)["created_ns"] if PLAN.exists() else time.time_ns(),
    }
    return check_write(PLAN, encode(design, pretty=True))


if __name__ == "__main__":
    print(lock())
