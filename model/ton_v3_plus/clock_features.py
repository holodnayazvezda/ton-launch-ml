"""Age-15 and age-80 inputs for a matched future target, no outcomes."""

from __future__ import annotations

import math

from research.ton_v3_plus_curve import hurdle
from tonml.core import require

from . import grid

TON = 10**9


def _validate(launch, trades, limit):
    t = launch["activation_utc"]
    previous = t
    last_lt = 0
    require(launch["parameters"]["base_fee_bps"] == 300, "Different fee")
    for e in trades:
        at = e["event_utc"]
        require(
            type(at) is int
            and previous <= at < t + limit
            and e["transaction_lt"] > last_lt
            and e["account"].upper() == launch["account"].upper()
            and e["side"] in ("buy", "sell")
            and type(e["quote_nanoton"]) is int
            and e["quote_nanoton"] > 0
            and e["trader"]
            and e.get("age_seconds", at - t) == at - t,
            "Out-of-scope flow event",
        )
        last_lt = e["transaction_lt"]
        previous = at


def early(launch, trades):
    _validate(launch, trades, 15)
    snapshot = grid.snapshot(launch, trades)
    require(snapshot is not None, "No early reserve state")
    threshold = hurdle.solve(snapshot, TON).required_credit
    require(threshold is not None and threshold > 0, "No threshold")
    return _flow(launch, trades, 15, 4, threshold)


def _flow(launch, trades, end, split, threshold):
    actors = set()
    owner = launch["request_sender"].upper()
    last = before = after = sold = initial = raised = 0
    creator_sold = False
    for e in trades:
        actor = e["trader"].upper()
        age = e["event_utc"] - launch["activation_utc"]
        raised = e["raised_funds_nanoton"]
        if age < split:
            initial = raised
        q = e["quote_nanoton"]
        if e["side"] == "sell":
            sold += q
            creator_sold |= actor == owner
        elif actor != owner:
            actors.add(actor)
            last = age
            if age < split:
                before += q
            else:
                after += q
    return [
        math.log1p(len(actors)),
        math.log1p(before / TON),
        math.log1p(after / TON),
        math.log1p(sold / TON),
        int(creator_sold),
        (end - last) / end,
        (raised - initial) / threshold,
        math.log1p(threshold / TON),
    ]


def turnover(launch, trades):
    _validate(launch, trades, 80)
    owner = launch["request_sender"].upper()
    first = set()
    seen = set()
    amounts = [0, 0, 0, 0]
    for e in trades:
        actor = e["trader"].upper()
        age = e["event_utc"] - launch["activation_utc"]
        q = e["quote_nanoton"]
        if age < 15:
            if actor != owner and e["side"] == "buy":
                first.add(actor)
                seen.add(actor)
            continue
        if e["side"] == "sell":
            if actor in first:
                amounts[2] += q
        elif actor == owner:
            amounts[3] += q
        else:
            amounts[int(actor in seen)] += q
            seen.add(actor)
    return [math.log1p(a / TON) for a in amounts]
