"""One stake-sensitive sensitivity check on the previously frozen +80 path."""

from __future__ import annotations

import time

from tonml.core import digest, encode, read, require

from . import distribution, field_view, grid, route_core, route_view
from .sources import HOME, check_write

OUT = HOME / "size80"
PLAN = OUT / "design.json"
FREEZE = OUT / "operator.json"
REPORT = OUT / "report.json"
RECORD = OUT / "history.json.gz"
TRAIN = "4ee143d8cdcd055c83ba37ab7c23151a39e3e3db587e3c829b3b8513518ec4c9"
TEST = "02ed412f80ab8138d037e22fef49feccf9d4fc7bbc5af7da3cc595cf46dbd44b"
SEED = 987312


def register():
    hour = read(HOME / "extension_hour/protocol.json", field_view.EXTRA)
    now = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    require(now < hour["start"] * 10**9, "Extra window started")
    doc = {
        "time_ns": now,
        "code": digest(__file__),
        "clock": [80, 85, 245],
        "fee_bps": 300,
        "parent": route_view.PIN,
        "formula": digest(route_core.__file__),
        "forest": digest(distribution.__file__),
        "hurdles": digest(grid.__file__),
        "train_source": TRAIN,
        "test_source": TEST,
        "calendar": {
            "protocol": field_view.EXTRA,
            "start": hour["start"],
            "end": hour["end"],
        },
        "reason": "The empirical signs of net outcomes on 1 and 2 TON are identical on the 847 existing reference rows. Imported probabilities therefore coincide even though one of 606 previously studied test signs differs. A size correction must not be justified by this single observation.",
        "prediction": "On each prefix before +80 compute the additional credit needed to break even hj with one external buy on each size j. Use fixed neighbor weights and buyer role probabilities from route80. A reference label is positive for the query-specific hurdle if delta_i * h1 >= hj * h1_i where delta_i is actual net change [85,245) in reference i. Compute role-adjusted coverage probability as in route80. Use unchanged 1 TON posteriors for P|H and P|not H on every stake. No refit, no changing weights, no threshold search.",
        "primary": "Compare average of four stake-specific Briers on net positive signs versus the previous route, equal weight per launch. No change at 1 TON is mandatory. Missing per-size hurdle uses parent estimate, counted as unsupported. Grid remains a separate control.",
        "secondary": "Compare individual Briers, average precision, bias and expected counts. Show changes in probability of sufficient reserve versus old H1 if mechanical outcome is defined for the full group. Report size ordering and differences, event support and the number of incompatibilities with other grid predictions. Do not mix the probabilities into a trading rule.",
        "uncertainty": "On the reused 606 only, paired 95% resampling by issuer and by UTC 6h blocks with 4000 draws, equal issuer contribution and deleting ten most favorable examples. Exclude no settlement failure from the primary net outcome. Supplemental hour is a separate small check, using already fixed parent prefixes only. No other January windows.",
        "seed": SEED,
        "training": False,
        "promotion": False,
        "trading_signal": False,
        "execution_allowed": False,
    }
    return check_write(PLAN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(register())
