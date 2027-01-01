"""L2 projection of a forecast CDF on a known gap, without post-forecast information."""

from __future__ import annotations

import numpy as np

from tonml.core import require

from . import cash_curve, partition, support_bound
from . import cash_scores as cs

ARMS = ("base", "projected", "clipped")
FIELDS = ("crps", "mse", "risk_error", "mean", "risk", "mass_at_minimum", "gap_mass")


def transform(x, p, low, bound):
    """For each p replace the gap by a flat CDF. Rows include all outcomes.

    x is sorted integer nTON and p is a matrix of row probabilities. Place
    the extra mass of the mean-preserving arm at the left endpoint, leaving
    all payout support on either side unchanged. The ablation uses the
    right endpoint only. The mass of a write-off at low is kept in both.
    """
    require(
        x.ndim == 1
        and p.shape == (len(bound), len(x))
        and x.dtype.kind == "i"
        and np.all(x[1:] >= x[:-1])
        and x[0] == low
        and np.all(p >= 0)
        and np.all(np.abs(p.sum(1) - 1) < 1e-10)
        and (bound >= low).all()
        and (bound < 0).all(),
        "Input support",
    )
    gap = (x[None, :] > low) & (x[None, :] < bound[:, None])
    gap_mass = (gap * p).sum(1)
    moved = np.where(gap, bound[:, None], x[None, :])
    alpha = (moved - x) / np.maximum(1, bound - low)[:, None]
    shift = alpha * p
    projected = p - shift
    projected[:, 0] += shift.sum(1)
    require(
        (projected >= 0).all()
        and np.abs(projected.sum(1) - 1).max() < 1e-10
        and (np.diff(moved, axis=1) >= 0).all()
        and (np.abs((projected * moved).sum(1) - p @ x) < 1e-3).all(),
        "Projection failed",
    )
    return moved, projected, gap_mass


def evaluate(values, prob, y, stake, gap_mass):
    require(values.shape == prob.shape, "Support size")
    # Integrate in sorted order. Ties at either endpoint contribute zero width.
    n = values / stake
    cdf = np.cumsum(prob, axis=1)
    outcome = y / stake
    first = (prob * np.abs(n - outcome[:, None])).sum(1)
    second = (prob * n * (2 * cdf - prob - 1)).sum(1)
    crps = first - second
    require(crps.min() >= -1e-10, "Negative CRPS")
    average = (prob * n).sum(1)
    risk = (prob * (5 * values <= -stake)).sum(1)
    low = (prob * (values == -stake - cash_curve.COST)).sum(1)
    return np.column_stack(
        (
            crps,
            (average - outcome) ** 2,
            (risk - (5 * y <= -stake)) ** 2,
            average,
            risk,
            low,
            gap_mass,
        )
    )


def parameters(records, history, states):
    """Caller provides nominal laws and risk estimates. States do not contain labels."""
    n = len(records)
    out = np.zeros((n, len(ARMS), len(FIELDS)), float)
    floor = np.zeros(n, np.int64)
    supported = np.zeros(n, bool)
    groups = {}
    for i, r in enumerate(records):
        groups.setdefault((r["j"], r["fee"]), []).append(i)
    for (j, fee), selected in groups.items():
        stake = partition.SIZES[j]
        low = -stake - cash_curve.COST
        event, x, status, w, _, cell = cs.components(history[str(stake)], fee, stake)
        require(np.array_equal(x == low, status == 1), "Write-off support collision")
        for start in range(0, len(selected), 32):
            ix = selected[start : start + 32]
            rows = [records[i] for i in ix]
            bound = []
            for r in rows:
                state = states[r["id"]]
                if state is not None:
                    require(state[4] == fee, "Incorrect fee")
                bound.append(support_bound.lower(state, stake))
            supported[ix] = [b is not None for b in bound]
            floor[ix] = [low if b is None else b for b in bound]
            law = np.array([r["law"] for r in rows], float)
            require(
                law.shape == (len(ix), 7)
                and law.min() > 0
                and np.abs(law.sum(1) - 1).max() < 1e-10,
                "Probability mass",
            )
            base = law[:, event] * w
            bands = np.stack([base[:, cell == c].sum(1) for c in range(3)], axis=1)
            target = np.array(
                [cash_curve.masses(r["risk"], r["plus"]) for r in rows], float
            )
            p = base * (target / bands)[:, cell]
            moved, projected, gap = transform(x, p, low, floor[ix])
            y = np.array([r["net"] for r in rows], np.int64)
            full = np.broadcast_to(x, p.shape)
            out[ix, 0] = evaluate(full, p, y, stake, gap)
            out[ix, 1] = evaluate(moved, projected, y, stake, gap)
            out[ix, 2] = evaluate(moved, p, y, stake, gap)
            require(
                np.abs(out[ix, 0, 3] - out[ix, 1, 3]).max() < 1e-11
                and np.abs(out[ix, 2, 5] - out[ix, 0, 5]).max() < 1e-11,
                "Mean or write-off was not preserved",
            )
            legal = (y == low) | (y >= floor[ix])
            require(
                ((out[ix, 1, 0] - out[ix, 0, 0])[legal] < 1e-10).all(),
                "Mean-preserving projection increased CRPS outside gap",
            )
    return out, floor, supported
