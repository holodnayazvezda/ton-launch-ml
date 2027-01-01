"""Causal prior summaries for launch templates and co-occurring early buyers.

No addresses are model inputs. Sell records cannot make someone a buyer.
An identical pair contributes at most one observation from any launch.
"""

from __future__ import annotations

import math
from hashlib import sha256

from model.engine.common.artifacts import encode, require
from model.engine.pricing import execution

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
    launch = px["launch"]
    params = launch["parameters"]
    issuer = launch["request_sender"].upper()
    initial = launch["initial_buy_nanoton"]
    shape = params["base_fee_bps"], params["beta"], params["raising_funds"]
    external_buys = {}
    for event in px["events"]:
        require(
            0 <= event["event_utc"] - launch["activation_utc"] < execution.CLOSE,
            "Late buyer",
        )
        if event["side"] == "buy" and event["trader"].upper() != issuer:
            external_buys.setdefault(event["trader"].upper(), event["quote_nanoton"])
    first_buyers = list(external_buys)[:2]
    first = first_buyers[0] if first_buyers else None
    pair = sorted(first_buyers) if len(first_buyers) == 2 else None
    keys = (
        shape,
        (shape, initial),
        (shape, initial, min(5, len(external_buys))),
        issuer,
        first,
        pair,
        (issuer, first) if first else None,
        (shape, external_buys[first]) if first else None,
    )
    return tuple(
        sha256(encode([kind, key])).hexdigest() if key is not None else None
        for kind, key in zip(FAMILIES, keys, strict=True)
    )


def features(state, keys, t):
    data = []
    for group_key in keys:
        history = state.get(group_key) if group_key else None
        if not history:
            data.extend([0.0] * len(FIELDS))
            continue
        require(history[0] <= t and history[1] > 0, "Template from the future")
        decay_factor = 2 ** (-(t - history[0]) / (14 * execution.DAY))
        data.extend(
            (
                math.log1p(history[1]),
                decay_factor,
                *(total / (history[1] + 6) for total in history[2:8]),
                history[8] * decay_factor,
                *(
                    total * decay_factor / (history[8] * decay_factor + 3)
                    for total in history[9:]
                ),
            )
        )
    require(len(data) == WIDTH and all(map(math.isfinite, data)), "Peer features")
    return tuple(data)
