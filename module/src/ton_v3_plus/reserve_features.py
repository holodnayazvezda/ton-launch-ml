"""Ten causal pressure summaries at age 80. Never accept an event aged 80 or older."""

from __future__ import annotations

import math
from collections import Counter

from tonml.core import require

TON = 10**9


def expand(launch, tape):
    t0 = launch["activation_utc"]
    owner = launch["request_sender"].upper()
    left = last = raised = 0
    net = [0, 0, 0]
    bought, exited = Counter(), set()
    first_time = {}
    recent_in = recent_out = purchases = vol = repeat = 0
    for v in tape:
        age = v["event_utc"] - t0
        lt = v["transaction_lt"]
        require(
            left <= age < 80
            and v["account"].upper() == launch["account"].upper()
            and lt > last,
            "Invalid feature clock",
        )
        left, last = age, lt
        flow = v["raised_funds_nanoton"] - raised
        raised += flow
        actor = v["trader"].upper()
        discount = math.exp(-(80 - age) / 12)
        if v["side"] == "buy":
            require(flow > 0 and flow == v["quote_nanoton"], "Invalid inflow")
            if actor == owner:
                repeat += 1
            else:
                first_time.setdefault(actor, age)
                bought[actor] += flow
            recent_in += flow * discount
            purchases += flow
        else:
            require(v["side"] == "sell" and flow < 0, "Invalid withdrawal")
            if actor in bought:
                exited.add(actor)
            recent_out -= flow * discount
        vol += abs(flow)
        if age >= 20:
            net[age // 20 - 1] += flow
    features = [
        *(math.asinh(v / TON) for v in net),
        math.log1p(recent_in / TON),
        math.log1p(recent_out / TON),
        len(exited) / max(len(first_time), 1),
        math.log1p(sum(v >= 60 for v in first_time.values())),
        max(bought.values(), default=0) / max(sum(bought.values()), 1),
        (vol - purchases) / max(vol, 1),
        math.log1p(max(0, repeat - 1)),
    ]
    require(len(features) == 10 and all(map(math.isfinite, features)), "Feature count")
    return features
