"""Causal prior summaries for launch templates and co-occurring early buyers.

No addresses are model inputs. Sell records cannot make someone a buyer.
An identical pair contributes at most one observation from any launch.
"""

from __future__ import annotations

import math
from hashlib import sha256

from ton_v2 import market as m
from tonml.core import encode, require

FAMILIES = (
    "curve",
    "init",
    "profile",
    "issuer",
    "first",
    "first_pair",
    "issuer_pair",
    "first_ticket",
)
FIELDS = (
    "n",
    "age",
    "roi",
    "risk",
    "rise",
    "miss",
    "green",
    "bad_exit",
    "recent_n",
    "recent_roi",
    "recent_rise",
    "recent_miss",
)
WIDTH = len(FAMILIES) * len(FIELDS)


def groups(px):
    p = px["launch"]
    params = p["parameters"]
    who = p["request_sender"].upper()
    initial = p["initial_buy_nanoton"]
    shape = params["base_fee_bps"], params["beta"], params["raising_funds"]
    external = {}
    for r in px["events"]:
        require(0 <= r["event_utc"] - p["activation_utc"] < m.CLOSE, "Late buyer")
        if r["side"] == "buy" and r["trader"].upper() != who:
            external.setdefault(r["trader"].upper(), r["quote_nanoton"])
    leaders = list(external)[:2]
    first = leaders[0] if leaders else None
    pair = sorted(leaders) if len(leaders) == 2 else None
    keys = (
        shape,
        (shape, initial),
        (shape, initial, min(5, len(external))),
        who,
        first,
        pair,
        (who, first) if first else None,
        (shape, external[first]) if first else None,
    )
    return tuple(
        sha256(encode([kind, key])).hexdigest() if key is not None else None
        for kind, key in zip(FAMILIES, keys, strict=True)
    )


def observe(state, groups_for_row, stamp, stats):
    require(len(stats) == 6 and len(groups_for_row) == len(FAMILIES), "Template width")
    for k in groups_for_row:
        if k is None:
            continue
        row = state.setdefault(k, [stamp, 0, *([0.0] * 10)])
        require(row[0] <= stamp, "Nonchronological template observations")
        factor = 2 ** (-(stamp - row[0]) / (14 * m.DAY))
        row[0] = stamp
        row[1] += 1
        for i, v in enumerate(stats):
            row[i + 2] += v
        for i, v in enumerate((1.0, stats[0], stats[2], stats[3])):
            row[i + 8] = row[i + 8] * factor + v


def features(state, keys, t):
    data = []
    for k in keys:
        r = state.get(k) if k else None
        if not r:
            data.extend([0.0] * len(FIELDS))
            continue
        require(r[0] <= t and r[1] > 0, "Template from the future")
        residual = 2 ** (-(t - r[0]) / (14 * m.DAY))
        data.extend(
            (
                math.log1p(r[1]),
                residual,
                *(v / (r[1] + 6) for v in r[2:8]),
                r[8] * residual,
                *(v * residual / (r[8] * residual + 3) for v in r[9:]),
            )
        )
    require(len(data) == WIDTH and all(map(math.isfinite, data)), "Peer features")
    return tuple(data)
