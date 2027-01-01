"""Age-15 integer atom reweighting with exactly fixed risk and profit probabilities."""

from __future__ import annotations

import numpy as np

from tonml.core import require

from . import cash_curve, day_design, partition
from . import cash_scores as cs
from . import law_design as d


def bucket(state):
    if state is None:
        return -1
    _, b, _, _, _, _, r = state
    require(type(b) is int and b > 0 and type(r) is int and r >= 0, "Depth inputs")
    # Compare exactly in integer arithmetic before binary64 conversion.
    den = (b + r) ** 2
    return sum(100 * (den - b * b) > q * den for q in d.BINS)


def prepare(z, states, cut, j):
    ids = np.flatnonzero((z.ready <= cut) & (z.events[:, j] >= 0))
    amount = partition.SIZES[j]
    nt = np.rint(z.Y[ids, 0, j] * amount).astype("i8")
    require(
        np.array_equal(nt / amount, z.Y[ids, 0, j]) and np.all(z.ready[ids] <= cut),
        "Payment rounding",
    )
    order = np.argsort(nt, kind="stable")
    ids = ids[order]
    nt = nt[order]
    dates = (z.ready[ids] - 1025) // 86400
    _, idx, counts = np.unique(dates, return_inverse=True, return_counts=True)
    daily = np.minimum(1.0, day_design.CAP / counts[idx])
    klass = z.events[ids, j].astype(int)
    flag = z.status[ids, j].astype(int)
    depth = np.asarray([bucket(states[i]) for i in ids], int)
    return {
        "event": klass,
        "nt": nt,
        "flag": flag,
        "day_weight": daily,
        "depth": depth,
        "fee": z.extra["fee"][ids],
        "n": len(ids),
        "cell": cs.cells(nt, amount),
    }


def kernel(pool, fee, depth, calendar):
    weight = pool["day_weight"] if calendar else np.ones(pool["n"])
    event = pool["event"]
    prior = np.bincount(event, weights=weight, minlength=7)
    require(min(prior) > 0, "Empty event")
    chosen = weight * (pool["fee"] == fee)
    by_fee = np.bincount(event, weights=chosen, minlength=7)
    w = (chosen + d.STRENGTH * weight / prior[event]) / (d.STRENGTH + by_fee[event])
    if depth >= 0:
        local = chosen * (pool["depth"] == depth)
        counts = np.bincount(event, weights=local, minlength=7)
        w = (local + d.STRENGTH * w) / (d.STRENGTH + counts[event])
    require(
        np.all(w > 0) and np.all(abs(np.bincount(event, weights=w) - 1) < 1.0e-10),
        "Layer weights",
    )
    return w


FIELDS = (
    "crps",
    "mse",
    "net20",
    "unknown",
    "miss",
    "pin10",
    "pin50",
    "pin90",
    "cover",
    "mean",
    "unknown_p",
    "miss_p",
)


def scores(prob, table, size, net, flags):
    out = np.empty((len(prob), len(FIELDS)))
    value = table["nt"] / size
    y = net / size
    cdf = np.cumsum(prob, axis=1)
    first = (prob * np.abs(value[None, :] - y[:, None])).sum(1)
    half = (prob * value[None, :] * (2 * cdf - prob - 1)).sum(1)
    est = prob @ value
    p = prob @ np.column_stack(
        (5 * table["nt"] >= size, table["flag"] == 1, table["flag"] == 0)
    ).astype(float)
    obs = np.column_stack((5 * net >= size, flags == 1, flags == 0))
    out[:, 0] = first - half
    out[:, 1] = (est - y) ** 2
    out[:, 2:5] = (p - obs) ** 2
    values = []
    for i, tau in enumerate((0.1, 0.5, 0.9)):
        q = value[(cdf >= tau).argmax(1)]
        out[:, 5 + i] = (tau - (y < q).astype(float)) * (y - q)
        values.append(q)
    out[:, 8] = (values[0] <= y) & (y <= values[2])
    out[:, 9] = est
    out[:, 10:] = p[:, 1:]
    require(
        np.isfinite(out).all()
        and (out[:, :9] >= -1.0e-11).all()
        and np.all(abs(cdf[:, -1] - 1) < 1.0e-10),
        "CDF integrity",
    )
    return out


def evaluate(rows, states, pools):
    result = np.empty((len(rows), len(d.ARMS), len(FIELDS)))
    groups = {}
    for i, row in enumerate(rows):
        state = states[row["id"]]
        require(state is None or state[4] == row["fee"], "Fee mismatch")
        groups.setdefault((row["j"], row["fee"], bucket(state)), []).append(i)
    for (j, fee, depth), indices in groups.items():
        size = partition.SIZES[j]
        table = pools[j]
        event = table["event"]
        cell = table["cell"]
        operators = [
            kernel(table, fee, k, weighted)
            for weighted, k in ((False, -1), (True, -1), (False, depth), (True, depth))
        ]
        for start in range(0, len(indices), 32):
            ix = indices[start : start + 32]
            block = [rows[i] for i in ix]
            law = np.array([r["law"] for r in block])
            target = np.array(
                [cash_curve.masses(r["risk"], r["plus"]) for r in block], float
            )
            net = np.array([r["net"] for r in block], np.int64)
            flags = np.array([r["flag"] for r in block])
            require(
                law.min() > 0 and np.all(abs(law.sum(1) - 1) < 1.0e-10),
                "Invalid nominal law",
            )
            for arm, operator in enumerate(operators):
                raw = law[:, event] * operator
                marginal = np.column_stack([raw[:, cell == c].sum(1) for c in range(3)])
                require(np.min(marginal) > 0, "Empty risk band")
                prob = raw * (target / marginal)[:, cell]
                check = prob @ np.eye(3)[cell]
                require(
                    np.max(np.abs(check - target)) < 1.0e-10, "Economic mass mismatch"
                )
                result[ix, arm] = scores(prob, table, size, net, flags)
    return result
