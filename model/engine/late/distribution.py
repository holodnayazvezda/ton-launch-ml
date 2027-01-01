"""Portable honest-forest CDF. All position sizes share the same historical neighbors.

The support holds conservative per-attempt payments, after costs. Fractional
upside is capped at one. Estimation labels stay separate from splitting labels
within each tree. This module does not have access to new outcomes.
"""

from __future__ import annotations

import math
import struct
import time

from model.engine.common.artifacts import require
from model.engine.late import eligibility as second
from model.engine.late import probabilities as partition
from model.engine.late.activity import classify80

VIEW = "80/85/245-pre-entry-lower"
FLOATS = struct.Struct("8f")
ALLOWED = frozenset((0, 1, 3, 4 | 8, 16, 4 | 32))
PRIORITY = (0.10, 0.50, 0.90)


def inputs(x):
    require(
        len(x) == 8 and all(math.isfinite(v) and abs(v) < 1e20 for v in x),
        "Feature range",
    )
    # sklearn.apply converts its input to float32 before comparing to a float64 cut.
    return FLOATS.unpack(FLOATS.pack(*x))


def weights(model, values):
    x = inputs(values)
    cfg = model["config"]
    n = len(model["states"])
    q = cfg["prior"]
    parts = [q / n] * n
    size = (1 - q) / len(model["trees"])
    for tree in model["trees"]:
        row = tree[0]
        while row[0] != -1:
            f, cut, left, right = row
            row = tree[left if x[f] <= cut else right]
        selected = row[1]
        delta = size / len(selected)
        for i in selected:
            parts[i] += delta
    norm = math.fsum(parts)
    require(abs(norm - 1) < 1e-12 and min(parts) > 0, "Invalid probabilities")
    return [x / norm for x in parts]


def indices(states, j):
    return sorted(range(len(states)), key=lambda i: states[i][j][0])


def validate_support(model):
    require(
        model["view"] == VIEW
        and len(model["states"]) == 847
        and tuple(model["sizes"]) == partition.SIZES
        and tuple(model["fields"]) == partition.FIELDS
        and len(model["trees"]) == model["config"]["count"],
        "Training scope",
    )
    for row in model["states"]:
        for stake, (net, mask) in zip(partition.SIZES, row, strict=True):
            require(
                type(net) is int
                and -stake - 16967256 <= net <= stake
                and mask in ALLOWED
                and (net > 0) == bool(mask & 1)
                and (net * 5 <= -stake) == bool(mask & 4)
                and (not mask & 8 or net == -stake - 16_967_256)
                and (not mask & 16 or net == -388735)
                and (not mask & 2 or (net + 10_000_000) * 5 >= stake),
                "Invalid support",
            )
    require(
        model["order"] == [indices(model["states"], j) for j in range(4)],
        "Misordered returns",
    )


def profile(model, w, j, bps):
    """Report weighted lower quantiles and an integral of the worst 10%."""
    require(type(bps) is int and -10000 <= bps <= 10000, "Invalid net threshold")
    stake = partition.SIZES[j]
    goal = stake * bps
    masks = [0.0] * 64
    hit = total = tail = acc = 0.0
    q = []
    data = model["states"]
    observed_hits = 0
    for i in model["order"][j]:
        net, code = data[i][j]
        prob = w[i]
        masks[code] += prob
        total += prob * net
        if acc < 0.10:
            tail += min(prob, 0.10 - acc) * net
        acc += prob
        while len(q) < 3 and acc >= PRIORITY[len(q)]:
            q.append(net / stake)
        if net * 10_000 >= goal:
            hit += prob
            observed_hits += 1
    require(len(q) == 3 and abs(acc - 1) < 1e-11, "Bad CDF")
    events = {}
    for i, k in enumerate(partition.FIELDS):
        mass = math.fsum(masks[v] for v in ALLOWED if v & (1 << i))
        events[k] = min(1.0, mass)
    return {
        "marginals": events,
        "mean": total / stake,
        "mean_nt": total,
        "q10": q[0],
        "median": q[1],
        "q90": q[2],
        "worst_decile_mean": tail / (0.1 * stake),
        "chance_at_least_requested": min(1.0, hit),
        "observed_hits_in_training": observed_hits,
        "boundary": observed_hits in (0, len(w)),
    }


def predict(model, x, bps=2000):
    w = weights(model, x)
    groups = [0.0] * model["issuer_count"]
    for i, a in zip(model["group"], w, strict=True):
        groups[i] += a
    return {
        "net_threshold_bps": bps,
        "effective_launches": 1.0 / math.fsum(t * t for t in w),
        "effective_issuers": 1.0 / math.fsum(t * t for t in groups),
        "largest_issuer_share": max(groups),
        "by_nanoton": {
            str(k): profile(model, w, j, bps) for j, k in enumerate(partition.SIZES)
        },
    }


def evaluate(bundle, launch, tape, bps):
    model, issued, checksum = bundle
    start = launch["activation_utc"]
    fee = launch["parameters"]["base_fee_bps"]
    require(
        all(
            v["account"] == launch["account"] and start <= v["event_utc"] < start + 80
            for v in tape
        ),
        "Foreign/late",
    )
    base = {
        "token_sha256": second.ident(launch["account"]),
        "activation_utc": start,
        "clock": [80, 85, 245],
        "fee_bps": fee,
        "model": checksum,
        "model_precedes_launch": issued < start * 10**9,
        "execution_allowed": False,
        "trading_signal": False,
        "coverage_proved": False,
        "research_only": True,
        "calibration_certified": False,
        "conservative_net_roi_upper_cap": 1.0,
        "net_threshold_bps": bps,
        "unknown_fully_written_off": True,
        "by_nanoton": None,
    }
    if fee != 300:
        return {**base, "reason": "other_fee"}
    owner = launch["request_sender"]
    state = classify80(
        start, owner, launch["parameters"], tape, covered_until=start + 80
    )
    if state["status"] != "ok":
        return {**base, "reason": state["status"]}
    if state["group"] not in ("external_interest", "no_external_interest"):
        return {**base, "reason": state["group"]}
    v = second.features(start, owner, tape, state)
    return {**base, "reason": None, "group": state["group"], **predict(model, v, bps)}


class Session:
    def __init__(self, bundle):
        from model.engine.baseline import scoring as core

        self.adapter = core.adapter()
        self.bundle = bundle

    def one(self, factory, prefix, bps=2000, expected=None):
        start = time.perf_counter_ns()
        try:
            launch, events, files = second.ingest(
                self.adapter, factory, prefix, expected
            )
            r = evaluate(self.bundle, launch, events, bps)
        except Exception:  # noqa: BLE001 - conceal untrusted evidence in CLI exceptions
            raise ValueError("Invalid 80-second evidence") from None
        dt = time.perf_counter_ns() - start
        r.update(
            local_inference_ns=dt, files_sha256=files, over_budget=dt > second.LIMIT
        )
        if r["over_budget"]:
            r.update(reason="local_timeout", by_nanoton=None)
            for name in (
                "effective_launches",
                "effective_issuers",
                "largest_issuer_share",
            ):
                r.pop(name, None)
        return r
