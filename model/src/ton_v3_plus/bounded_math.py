"""Paired proper-score audit of the depth law under the ordinary-exit hypothesis."""

from collections import defaultdict

import numpy as np

from tonml.core import require

from . import anchor_math, cash_curve, law_math, partition, support_bound, support_calc
from . import bounded_design as d


def score(x, p, y, stake, floor):
    low = -stake - cash_curve.COST
    inside = (x > low) & (x < floor[:, None])
    gap = (inside * p).sum(1)
    raw = support_calc.evaluate(x, p, y, stake, gap)
    partial = p.cumsum(1)
    require(np.max(np.abs(partial[:, -1] - 1)) < 1e-10, "Probability mass")
    q = np.column_stack(
        [x[np.arange(len(y)), (partial >= a).argmax(1)] for a in (0.1, 0.5, 0.9)]
    )
    quantiles = np.array([0.1, 0.5, 0.9])
    err = (quantiles - (y[:, None] < q)) * (y[:, None] - q) / stake
    coverage = (q[:, 0] <= y) & (y <= q[:, 2])
    invalid = np.any((q > low) & (q < floor[:, None]), axis=1)
    # Right-hand integral of the CRPS equals the full CRPS after
    # truncating both random variable and outcome from below at zero.
    pos = np.maximum(x, 0) / stake
    crps_upper = (p * np.abs(pos - np.maximum(y, 0)[:, None] / stake)).sum(1) - (
        p * pos * (2 * partial - p - 1)
    ).sum(1)
    require(np.all(crps_upper <= raw[:, 0] + 1e-10), "CRPS partition")
    return np.column_stack((raw, err, coverage, invalid, crps_upper))


def compare(x, cash, depth, y, stake, floor):
    low = -stake - cash_curve.COST
    full = np.broadcast_to(x, cash.shape)
    moved, p, _ = support_calc.transform(x, depth, low, floor)
    v = np.stack(
        [
            score(full, cash, y, stake, floor),
            score(full, depth, y, stake, floor),
            score(moved, p, y, stake, floor),
            score(moved, depth, y, stake, floor),
        ],
        axis=1,
    )
    ok = (y == low) | (y >= floor)
    require(
        np.isfinite(v).all()
        and np.all(v[:, 2:, 6] == 0)
        and np.all(v[:, 2:, 11] == 0)
        and np.all(v[ok, 2, 0] <= v[ok, 1, 0] + 1e-10)
        and np.all(abs(v[:, 2, 3] - v[:, 1, 3]) < 1e-10)
        and np.all(abs(v[:, 3, 5] - v[:, 1, 5]) < 1e-10)
        and np.all(abs(v[:, 1:, 12] - v[:, 1:2, 12]) < 1e-10),
        "Conditional bound changed protected quantities",
    )
    return v, ok


def evaluate(rows, states, pools):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        state = states[r["id"]]
        require(state is None or r["fee"] == state[4], "Fee mismatch")
        groups[r["j"], r["fee"], law_math.bucket(state)].append(i)
    values = np.full((len(rows), len(d.ARMS), len(d.FIELDS)), np.nan)
    valid = np.zeros(len(rows), bool)
    supported = np.zeros(len(rows), bool)
    for (j, fee, b), ix in groups.items():
        stake = partition.SIZES[j]
        low = -stake - cash_curve.COST
        table = pools[j]
        for start in range(0, len(ix), 24):
            ids = ix[start : start + 24]
            group = [rows[i] for i in ids]
            law = np.array([r["law"] for r in group])
            target = np.array([cash_curve.masses(r["risk"], r["plus"]) for r in group])
            curves, _, _ = anchor_math.build(
                table, stake, fee, b, law, target, np.zeros(len(group))
            )
            bound = [support_bound.lower(states[r["id"]], stake) for r in group]
            supported[ids] = [q is not None and q > low for q in bound]
            floor = np.array([low if q is None else q for q in bound], np.int64)
            y = np.array([r["net"] for r in group], np.int64)
            values[ids], valid[ids] = compare(
                table["nt"], curves[0], curves[2], y, stake, floor
            )
    require(np.isfinite(values).all(), "Missing profiles")
    return values, valid, supported


def summary(g, arrays):
    values, ok, supported = arrays

    def group(sel):
        ix = np.flatnonzero(sel)
        if not len(ix):
            return {"n": 0, "profiles": 0}
        _, code, n = np.unique(g["id"][ix], return_counts=True, return_inverse=True)
        v = values[ix]
        record = {
            "n": len(n),
            "profiles": len(ix),
            "unsupported": int((~supported[ix]).sum()),
            "violations": int((~ok[ix]).sum()),
            "crps_increases": int((v[:, 2, 0] > v[:, 1, 0] + 1e-10).sum()),
            "crps_decreases": int((v[:, 2, 0] < v[:, 1, 0] - 1e-10).sum()),
            "arms": {},
        }
        for j, k in enumerate(d.ARMS):
            a = np.average(v[:, j], axis=0, weights=1 / n[code])
            record["arms"][k] = {
                **dict(zip(d.FIELDS, a.tolist(), strict=True)),
                "invalid_profiles": int(v[:, j, 11].sum()),
                "crps_lower": float(a[0] - a[-1]),
            }
        return record

    masks = {
        "all": g["j"] >= 0,
        "watch": g["selected"].astype(bool),
        "fee300": g["fee"] == 300,
    }
    masks.update({str(q): g["j"] == j for j, q in enumerate(partition.SIZES)})
    return {k: group(sel) for k, sel in masks.items()}
