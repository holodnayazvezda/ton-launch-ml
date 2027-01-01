"""CPU-only, one-token six-way forecast over four size profiles. No order handling."""

from __future__ import annotations

import math
from hashlib import sha256

import ton_prefix as prefix
import ton_prefix_levels as levels
import ton_risk_shared as smooth
from tonml.core import encode, require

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


def forecast(pair, rows, t0, model):
    from tonml.lab_first15_probe import closed_prefix

    require(
        type(t0) is int and t0 * 10**9 >= model["issued_ns"], "Launch before risk pilot"
    )
    release = model["base"]
    parent = levels.forecast(pair, rows, t0, release)
    payload, ids = closed_prefix(pair, rows, t0)
    require(
        parent["levels"] == model["parent"]
        and parent["t0"] == t0
        and parent["prefix_sha256"] == sha256(encode(payload)).hexdigest()
        and parent["chain_sha256"] == sha256(encode(ids)).hexdigest()
        and parent["clock_seconds"] == [15, 20, 80]
        and all(parent[k] is v for k, v in levels.SAFE.items()),
        "Different parent",
    )
    _, launch, events = prefix.sf.closed(payload)
    cells = prefix.quotes.project(launch, events)
    market = prefix.markets(cells, release["base"]["base"]["weights"])
    results = pack(
        parent["profiles"], {s: r[0] for s, r in market.items()}, model["counts"]
    )
    return {
        "schema": MODE,
        "events": list(EVENTS),
        "t0": t0,
        "model": model["id"],
        "token_sha256": parent["token_sha256"],
        "chain_sha256": parent["chain_sha256"],
        "prefix_sha256": parent["prefix_sha256"],
        "levels_sha256": sha256(encode(parent)).hexdigest(),
        "clock_seconds": [15, 20, 80],
        "training_age_seconds": parent["training_age_seconds"],
        "profiles": results,
        **SAFE,
    }
