"""Stable left quantiles for the UI, keeping pre-registered scoring unchanged.

Ordinary sequential accumulation can turn 9 * 0.1 into a number just below
0.9 and shift the quantile by one observation. At a tie, round the sum of
the prefix once. This presentation layer never modifies event probabilities,
conditional means, training labels, the historical CRPS or the decision rule.
"""

import math
import time

from tonml.core import require

from . import distribution as old
from . import partition, second


def left_quantiles(order, weights, states, j, stake):
    total = 0.0
    values = []
    for n, i in enumerate(order):
        total += weights[i]
        # With <=847 nonnegative weights summing to one, the ordinary
        # summation error is below 1e-12 outside this guard band.
        if abs(total - old.PRIORITY[len(values)]) < 1e-12:
            total = math.fsum(weights[t] for t in order[: n + 1])
        while len(values) < 3 and total >= old.PRIORITY[len(values)]:
            values.append(states[i][j][0] / stake)
        if len(values) == 3:
            return dict(zip(("q10", "median", "q90"), values, strict=True))
    raise ValueError("Incomplete quantile mass")


def displayed(model, features, sizes):
    weights = old.weights(model, features)
    for j, k in enumerate(partition.SIZES):
        sizes[str(k)].update(
            left_quantiles(model["order"][j], weights, model["states"], j, k)
        )


def evaluate(bundle, launch, tape, bps):
    result = old.evaluate(bundle, launch, tape, bps)
    if result["by_nanoton"] is not None:
        t = launch["activation_utc"]
        creator = launch["request_sender"]
        state = old.classify80(
            t, creator, launch["parameters"], tape, covered_until=t + 80
        )
        require(
            state["status"] == "ok" and result["group"] == state["group"],
            "Inconsistent inputs",
        )
        displayed(
            bundle[0], second.features(t, creator, tape, state), result["by_nanoton"]
        )
    return result


class Session(old.Session):
    def one(self, factory, prefix, bps=2000, expected=None):
        start = time.perf_counter_ns()
        try:
            launch, tape, files = second.ingest(self.adapter, factory, prefix, expected)
            result = evaluate(self.bundle, launch, tape, bps)
        except Exception:  # noqa: BLE001 - conceal untrusted page content
            raise ValueError("Invalid 80-second evidence") from None
        dt = time.perf_counter_ns() - start
        result.update(
            local_inference_ns=dt, files_sha256=files, over_budget=dt > second.LIMIT
        )
        if result["over_budget"]:
            result.update(reason="local_timeout", by_nanoton=None)
            for name in (
                "effective_launches",
                "effective_issuers",
                "largest_issuer_share",
            ):
                result.pop(name, None)
        return result
