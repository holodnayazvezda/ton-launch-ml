from __future__ import annotations

import math

from model.engine.baseline import prefix
from model.engine.baseline import smoothing as smooth
from model.engine.common.artifacts import require

MODE = "ton-prefix-six-risk-v1"
SAFE = {
    "execution_allowed": False,
    "promotion": False,
    "training": False,
    "delivery_verified": False,
    "requires_wallet_snapshot": False,
}
EVENTS = (
    "entry_missed",
    "unsupported",
    "at_least_20pct_loss_even_upper",
    "other_nonpositive_lower",
    "positive_below_20pct_lower",
    "at_least_20pct_gain_lower",
)


def primary(ref, up):
    missed, unavailable, bad, positive, original = (
        ref[k] for k in ("refused", "unsupported", "severe", "positive", "network")
    )
    require(
        type(up) in (float, int)
        and math.isfinite(up)
        and 0 < up < 1
        and 0 < original < positive < 1,
        "Incompatible +20 response",
    )
    p = [
        missed,
        unavailable,
        bad,
        1 - (missed + unavailable + positive + bad),
        positive - original,
        original,
    ]
    smooth.check(p)
    result = [v * ((1 - up) / (1 - original)) for v in p[:5]] + [up]
    smooth.check(result)
    return result


def pack(profiles, references, totals):
    require(
        set(profiles) == set(prefix.STAKES)
        and set(references) == {s for s, p in profiles.items() if p["status"] == "ok"},
        "Size availability mismatch",
    )
    columns = {}
    checked = []
    for stake in prefix.STAKES:
        row = profiles[stake]
        status = row["status"]
        up = row["p_confirmed_up20"]
        require(
            row["stake_nanoton"] == int(stake)
            and (
                (status == "ok" and type(up) in (float, int) and 0 < up < 1)
                or (status == "unavailable" and up is None)
                or (status == "blocked" and up == 0)
            ),
            "Malformed primary quote",
        )
        columns[stake] = {
            "status": status,
            "stake_nanoton": int(stake),
            "min_out_raw": row["min_out_raw"],
            "quoted_out_raw": row["quoted_out_raw"],
            "raw": None,
            "conditional": None,
            "ordinary": None,
        }
        if status == "ok":
            checked.append((stake, primary(references[stake], up)))
    if checked:
        results = smooth.forecast([p for _, p in checked], *totals)
        for k, (stake, p) in enumerate(checked):
            current = results["shared"][k]
            ordinary = results["ordinary"][k]
            require(
                p[5] == current[5] >= ordinary[5] and current[1] <= ordinary[1],
                "Changed upper target or resolution",
            )
            columns[stake].update(raw=p, conditional=current, ordinary=ordinary)
    return columns
