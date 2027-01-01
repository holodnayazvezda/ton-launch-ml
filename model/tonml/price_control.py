"""Prediction-only control for the two UTC blocks after noon, 28 December.
Inputs are complete initial minutes. This module never opens outcome tables.
"""

from __future__ import annotations

import gzip
import json
import math
from hashlib import sha256

from . import ladder, price
from .core import TON, encode, require
from .market import market_inputs


def frozen(issue, root=None):
    if root is None:
        root = price.BASE / "fits" / "current"
    with gzip.open(root / "forest.json.gz", "rb") as f:
        blob = f.read(price.LIMIT + 1)
    require(
        len(blob) <= price.LIMIT and sha256(blob).hexdigest() == issue["weights"], "Wrong price weights"
    )
    m = price.validate(json.loads(blob))
    require(
        m["version"] == "current" and m["fit_n"] == 14315 and issue["plan"] == price.PLAN,
        "Wrong price cutoff",
    )
    other, sha = ladder.load()
    require(sha == issue["ladder"], "Wrong ordinal weights")
    position = {}
    for i, r in enumerate(m["support"]):
        for k, v in price.targets(r["state"], r["path"]).items():
            ids = position.setdefault(k, [])
            if v:
                ids.append(i)
    return m, other, position


def predict(prefix, bundle):
    m, other, position = bundle
    x = market_inputs(prefix)
    require(x["t0"] >= m["cutoff"] == other["cutoff"], "Historical input")
    out = dict(
        jetton=x["jetton"],
        t0=x["t0"],
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        curve=None,
        ordinal=None,
        execution_allowed=False,
    )
    if x["graduated_60s"] or x["no_entry"]:
        return out
    w, bias, _ = price.mix(m["trees"], x, m["fit_n"], m["pseudo"])
    out["curve"] = {k: math.fsum(w[i] for i in ids) + bias for k, ids in position.items()}
    out["ordinal"] = {
        price.column(TON, pct): prob for pct, prob in ladder.probabilities(other, x, TON).items()
    }
    require(all(0 < prob < 1 for prob in out["curve"].values()), "Bad forecast")
    return out
