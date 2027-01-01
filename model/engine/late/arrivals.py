"""Portable count forecast. Standard library only, no counterfactual trade."""

from __future__ import annotations

import math
import time

from model.engine.common.artifacts import read, require
from model.engine.common.identifiers import HOME
from model.engine.late import counts as count_view
from model.engine.late import demand as demand_view
from model.engine.late import eligibility as second

OUT = HOME / "arrivals"
FIT = "cf22a28c0cad207ec6457b89891d885e4a5fb497f35a87beb954a71fdfb3e6a0"
PLAN = "5bac6149bd4efbd2a585c83ed83da7c54bc2680baeaf6e8e3b33806ab1b7dde1"
REPORT = "60b3c13a70ec7ebd9b394bbb6cbc3d1533d48d690e52ce424877ad98381c3f81"


def load():
    model = read(OUT / "fit.json", FIT)
    rule = read(OUT / "design.json", PLAN)
    require(
        model["plan"] == PLAN
        and model["reference"] == demand_view.FIT
        and not model["execution_allowed"]
        and not model["promotion"]
        and rule["time_ns"] <= model["time_ns"] < rule["future"]["start"] * 10**9
        and rule["clock"] == [80, 85, 245]
        and rule["channels"] == ["external_buy", "creator_buy", "sale"],
        "Unexpected arrival model",
    )
    weights = model["params"]
    bins = rule["knots"]
    decay = tuple(math.exp(-1 / scale) for scale in rule["seconds"])
    beta = weights["beta"]
    # Backward dynamic program. h[k][j] folds the probability of a target
    # hit from a later type-j event against geometric time kernel k.
    h = [[0.0] * 3 for _ in decay]
    mu = []
    grid = []
    z = len(bins) - 2
    for s in reversed(range(245)):
        effect = tuple(
            math.fsum(beta[i][k][j] * h[k][j] for k in range(len(h)) for j in range(3))
            for i in range(3)
        )
        if s >= 80:
            if s < bins[z]:
                z -= 1
            require(bins[z] <= s < bins[z + 1], "Age bin")
            prob = [-math.expm1(-v) for v in effect]
            if s >= 85:
                prob[0] = 1.0
            mu.append(
                math.fsum(x * y for x, y in zip(prob, weights["rate"][z], strict=True))
            )
        else:
            # At ages 0..79 the process has been observed. Only children at
            # 80 or later are random. Do not seed an observed event twice.
            prob = (0.0, 0.0, 0.0)
            grid.append(effect)
        h = [
            [r * v + (1 - r) * p for v, p in zip(a, prob, strict=True)]
            for r, a in zip(decay, h, strict=True)
        ]
    base = math.fsum(mu)
    require(
        z == 0
        and base > 0
        and len(grid) == 80
        and all(math.isfinite(v) and v >= 0 for r in grid for v in r),
        "Invalid probability recursion",
    )
    return (
        base,
        tuple(reversed(grid)),
        model["time_ns"],
        count_view.prepare(weights, bins, decay),
    )


def probability(bundle, events):
    base, grid = bundle[:2]
    impacts = []
    last = 0
    for age, channel in events:
        require(
            type(age) is int
            and last <= age < 80
            and type(channel) is int
            and 0 <= channel < 3,
            "An ordered 80-second prefix is required",
        )
        impacts.append(grid[age][channel])
        last = age
    return -math.expm1(-base - math.fsum(impacts))


def evaluate(bundle, flow, compiled, launch, tape):
    row = demand_view.evaluate(bundle, flow, launch, tape)
    item = row["demand"]
    if item is None:
        return row
    events = []
    owner = launch["request_sender"].upper()
    t0 = launch["activation_utc"]
    prev = 0
    for event in tape:
        lt = event["transaction_lt"]
        require(
            lt > prev
            and event["account"].upper() == launch["account"].upper()
            and event["side"] in ("buy", "sell"),
            "Wrong event",
        )
        ch = 2 if event["side"] == "sell" else int(event["trader"].upper() == owner)
        events.append((event["event_utc"] - t0, ch))
        prev = lt
    p = probability(compiled, events)
    extra = count_view.predict(compiled[3], events, p)
    item.update(
        process_probability=p,
        **{
            f"process_at_least_{n}": value
            for n, value in zip(count_view.LEVELS, extra, strict=True)
        },
        blended_probability=(p + item["probability"]) / 2,
        process_fit=FIT,
        process_precedes_launch=compiled[2] < t0 * 10**9,
        observed_trades=len(events),
    )
    return row


class Session(demand_view.Session):
    def __init__(self, bundle):
        super().__init__(bundle)
        self.arrivals = load()

    def one(self, factory, prefix, expected=None):
        start = time.perf_counter_ns()
        try:
            launch, tape, files = second.ingest(self.adapter, factory, prefix, expected)
            r = evaluate(self.bundle, self.flow, self.arrivals, launch, tape)
        except Exception:  # noqa: BLE001
            raise ValueError("Invalid 80-second evidence") from None
        dt = time.perf_counter_ns() - start
        r.update(
            local_inference_ns=dt, files_sha256=files, over_budget=dt > second.LIMIT
        )
        if r["over_budget"]:
            r.update(reason="local_timeout", by_nanoton=None, payoff=None, demand=None)
        return r
