from __future__ import annotations

import time

from tonml.core import require

from . import demand_model as m
from . import distribution, payoff, second

FIT = "550df041a194bbdaf2574c9173411307394042fe590ab15eb1b43096037364bb"


def params():
    # Keep the pre-specified recent branch, independently of the ablation estimate.
    doc = m.load(FIT)
    spec = doc["arms"]["recent"]["flow"]["external"]
    require(spec["n"] == 847 and spec["hits"] == 144, "Training coverage")
    return spec, doc["time_ns"]


def evaluate(bundle, flow, launch, tape):
    row = payoff.evaluate(bundle, launch, tape)
    params, ns = flow
    row["demand"] = None
    if row["reason"] is not None:
        return row
    t = launch["activation_utc"]
    creator = launch["request_sender"]
    state = second.classify80(
        t, creator, launch["parameters"], tape, covered_until=t + 80
    )
    require(
        state["status"] == "ok" and row["group"] == state["group"], "Inconsistent group"
    )
    x = second.features(t, creator, tape, state)
    row["demand"] = {
        "probability": second.probability(params, x),
        "target": "executed_buy_by_non_creator_address",
        "age_from": 85,
        "age_until_exclusive": 245,
        "fit": FIT,
        "branch": "recent",
        "training_precedes_launch": ns < t * 10**9,
        "used_in_policy": False,
        "execution_allowed": False,
        "research_only": True,
    }
    return row


class Session:
    def __init__(self, bundle):
        self.bundle = bundle
        self.flow = params()
        self.adapter = distribution.Session(bundle[0]).adapter

    def one(self, factory, prefix, expected=None):
        start = time.perf_counter_ns()
        try:
            launch, tape, files = second.ingest(self.adapter, factory, prefix, expected)
            r = evaluate(self.bundle, self.flow, launch, tape)
        except Exception:  # noqa: BLE001 - malformed pages contain untrusted text
            raise ValueError("Invalid 80-second evidence") from None
        dt = time.perf_counter_ns() - start
        r.update(
            local_inference_ns=dt, files_sha256=files, over_budget=dt > second.LIMIT
        )
        if r["over_budget"]:
            r.update(reason="local_timeout", by_nanoton=None, payoff=None, demand=None)
        return r
