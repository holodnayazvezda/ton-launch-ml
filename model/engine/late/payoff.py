"""Refresh six state masses, preserving the conditional empirical payout law.

The masses are estimated separately for each stake. Only within a stake are
the probabilities and amounts a single joint distribution. The net mean is
a research estimate and never changes the V3 selection policy.
"""

from __future__ import annotations

import math
import time

from model.engine.common.artifacts import require
from model.engine.late import distribution
from model.engine.late import eligibility as second
from model.engine.late import outcomes as grid
from model.engine.late import probabilities as partition

ORDER = {
    3: "gain",
    1: "other_positive",
    36: "known_loss",
    12: "unknown",
    16: "miss",
    0: "remaining",
}
PLAN = "7f4b391867010e8da47678b136aa564e5eb7ef58093337cbedc9d32acda9d55e"


def tilted(model, w, j, probabilities):
    """Update category mass iff training support covers every category."""
    p = partition.components(probabilities)
    require(
        min(p.values()) >= 0 and abs(math.fsum(p.values()) - 1) < 1e-12, "Invalid mass"
    )
    weights = {k: [] for k in ORDER}
    for prob, row in zip(w, model["states"], strict=True):
        weights[row[j][1]].append(prob)
    prior = {k: math.fsum(v) for k, v in weights.items()}
    require(min(prior.values()) > 0, "No historical support for a state")
    factors = {k: p[name] / prior[k] for k, name in ORDER.items()}
    revised = [
        q * factors[row[j][1]] for q, row in zip(w, model["states"], strict=True)
    ]
    require(abs(math.fsum(revised) - 1) < 1e-12 and min(revised) >= 0, "Missing mass")
    return revised


def estimate(model, w, j, probabilities):
    new = tilted(model, w, j, probabilities)
    support = model["states"]
    stake = partition.SIZES[j]
    amounts = {k: [] for k in ORDER}
    winners = []
    wins = 0
    for i, prob in enumerate(new):
        net, status = support[i][j]
        amounts[status].append(prob * net)
        if net > 0:
            winners.append(prob)
            wins += 1
    parts = {name: math.fsum(amounts[code]) / stake for code, name in ORDER.items()}
    positive = math.fsum((parts["gain"], parts["other_positive"]))
    expense = -math.fsum(
        (parts["known_loss"], parts["unknown"], parts["miss"], parts["remaining"])
    )
    mean = positive - expense
    prob = probabilities["positive"]
    win = positive / prob if prob > 0 else None
    loss = expense / (1.0 - prob) if prob < 1 else None
    square = math.fsum(v * v for v in winners)
    floor = (
        loss / (loss + win)
        if win is not None and loss is not None and win + loss > 0
        else None
    )
    unknown = probabilities["unresolved"]
    result = {
        "mean": mean,
        "profit_probability": prob,
        "given_win": win,
        "given_nonwin_cost": loss,
        "positive_contribution": positive,
        "nonpositive_cost": expense,
        "component_contributions": parts,
        "break_even_probability_at_same_severities": floor,
        "sensitivity_excluding_unknown": (mean - parts["unknown"]) / (1 - unknown)
        if unknown < 1
        else None,
        "positive_samples": wins,
        "effective_positives": prob * prob / square if square > 0 else None,
        "effective_launches": 1 / math.fsum(q * q for q in new),
        "research_only": True,
        "execution_allowed": False,
    }
    require(win is None or win > 0, "Invalid conditional win")
    require(loss is None or loss >= 0, "Invalid conditional loss")
    require(abs(math.fsum(parts.values()) - mean) <= 1e-12, "Conservation")
    return result


def predict(bundle, features):
    forest, baseline, _ = bundle
    w = distribution.weights(forest[0], features)
    p = partition.view(baseline[0], features)
    return {
        str(k): estimate(forest[0], w, j, p[str(k)])
        for j, k in enumerate(partition.SIZES)
    }


def evaluate(bundle, launch, tape):
    forest, baseline, issued = bundle
    result = grid.evaluate(baseline, launch, tape)
    result["payoff_forest"] = forest[2]
    result["combination_precedes_launch"] = issued < launch["activation_utc"] * 10**9
    result["payoff"] = None
    if not result["reason"]:
        t = launch["activation_utc"]
        creator = launch["request_sender"]
        state = distribution.classify80(
            t, creator, launch["parameters"], tape, covered_until=t + 80
        )
        features = second.features(t, creator, tape, state)
        result["payoff"] = predict(bundle, features)
        require(
            all(
                v["profit_probability"] == result["by_nanoton"][k]["positive"]
                for k, v in result["payoff"].items()
            ),
            "Other forecast",
        )
    return result


class Session:
    def __init__(self, bundle):
        self.bundle = bundle
        self.adapter = distribution.Session(bundle[0]).adapter

    def one(self, factory, prefix, expected=None):
        start = time.perf_counter_ns()
        try:
            launch, tape, files = second.ingest(self.adapter, factory, prefix, expected)
            result = evaluate(self.bundle, launch, tape)
        except Exception:  # noqa: BLE001 - conceal untrusted page content
            raise ValueError("Invalid 80-second evidence") from None
        dt = time.perf_counter_ns() - start
        result.update(
            local_inference_ns=dt, files_sha256=files, over_budget=dt > second.LIMIT
        )
        if result["over_budget"]:
            result.update(reason="local_timeout", by_nanoton=None, payoff=None)
        return result
