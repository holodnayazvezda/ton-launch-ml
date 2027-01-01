"""An exact five-way partition from four no-hit probabilities of a Poisson cluster."""

from __future__ import annotations

import numpy as np

from tonml.core import require

from . import arrivals_design as clock
from . import arrivals_math as ma
from . import distribution, partition, payoff


def label(seq):
    if any(80 <= t < 85 for t, _ in seq):
        return 4
    buy = any(85 <= t < 245 and j != 2 for t, j in seq)
    sell = any(85 <= t < 245 and j == 2 for t, j in seq)
    return int(buy) + 2 * int(sell)


def survival(kernel, rates, forbidden):
    """Emit the compiled negative log probability of *no* hit on the mask.

    The output for a root at second s is 1 if it is itself forbidden.
    Otherwise every child cluster must miss the target, including descendants.
    All children are strictly later than their parent, even for equal-time trades.
    """
    steps, k = forbidden.shape
    require(
        k == 3
        and rates.shape == forbidden.shape
        and np.all(rates >= 0)
        and forbidden.dtype == bool
        and np.all(kernel >= 0)
        and len(kernel) >= steps + clock.START - 1,
        "Kernel shape",
    )
    hits = np.empty_like(forbidden, dtype=float)
    for t in reversed(range(steps)):
        term = np.einsum("aij,aj->i", kernel[: steps - t - 1], hits[t + 1 :])
        hits[t] = np.where(forbidden[t], 1.0, -np.expm1(-term))
    offset = float((rates * hits).sum())
    coef = np.stack(
        [
            np.einsum("aij,aj->i", kernel[lag : lag + steps], hits)
            for lag in reversed(range(clock.START))
        ]
    )
    require(
        np.isfinite(offset) and np.isfinite(coef).all() and (coef >= 0).all(),
        "Nonnegative exponent",
    )
    return offset, coef.tolist()


def operator(model):
    k = ma.kernel(model["beta"], clock.END)
    rates = np.repeat(np.asarray(model["rate"], float), np.diff(clock.BINS), axis=0)
    possible = np.ones(rates.shape, dtype=bool)
    gap = np.arange(len(rates))[:, None] < 5
    sale = np.arange(3)[None, :] == 2
    # no gap events plus no trades, no sells, no buys or no further constraints.
    masks = (possible, gap | sale, gap | ~sale, gap & possible)
    return [[a, b] for a, b in (survival(k, rates, m) for m in masks)]


def combine(q):
    quiet, no_sale, no_buy, clear = q.T
    result = np.column_stack(
        (
            quiet,
            no_sale - quiet,
            no_buy - quiet,
            clear - no_sale - no_buy + quiet,
            1 - clear,
        )
    )
    require(
        q.shape == (len(result), 4)
        and np.isfinite(q).all()
        and (result >= -1.0e-12).all()
        and (result <= 1 + 1.0e-12).all(),
        "Impossible event mass",
    )
    p = np.maximum(result, 0.0)
    return p / p.sum(1, keepdims=True)


def probability(op, sequences):
    x = ma.series(sequences, 80)
    surv = np.column_stack(
        [np.exp(-base - np.einsum("nij,ij->n", x, coef)) for base, coef in op]
    )
    return combine(surv)


def tilt(weights, groups, prob):
    indicator = np.eye(5)[groups]
    prior = weights @ indicator
    require(
        prob.shape == prior.shape and (prior > 0).all() and (prob >= 0).all(),
        "Missing flow support",
    )
    proposed = weights * (prob / prior)[:, groups]
    blended = (proposed + weights) * 0.5
    require(
        np.allclose(proposed @ indicator, prob, rtol=1.0e-12, atol=1.0e-12)
        and np.all(np.abs(weights.sum(1) - 1) < 1.0e-11)
        and np.all(np.abs(blended.sum(1) - 1) < 1.0e-11),
        "Missing mass",
    )
    return prior, proposed, blended


def forecasts(bundle, frozen, x, seq):
    """Strictly prefix-only, with six-category controls for each position size."""
    require(len(x) == len(seq), "Unaligned inputs")
    model = bundle[0][0]
    groups = np.asarray(frozen["classes"], int)
    raw = probability(frozen["operator"], seq)
    w = np.asarray([distribution.weights(model, row) for row in x], float).reshape(
        len(x), len(groups)
    )
    prior, transfer, blend = tilt(w, groups, raw)
    flow = np.stack((prior, raw, (prior + raw) / 2), axis=1)
    q = [partition.view(bundle[1][0], v) for v in x]
    by_size = []
    for j, k in enumerate(partition.SIZES):

        def adjust(wt, j=j, k=k):
            rows = [
                payoff.tilted(model, p, j, a[str(k)])
                for p, a in zip(wt, q, strict=True)
            ]
            return np.asarray(rows, float).reshape(w.shape)

        old = adjust(w)
        both = adjust(blend)
        classes = np.asarray([s[j][1] for s in model["states"]], int)
        target = (classes[:, None] >> np.arange(6)) & 1
        require(
            np.all(np.abs((old - both) @ target) < 1.0e-10),
            "Original economic bands changed",
        )
        by_size.append((w, transfer, blend, old, both))
    return flow, by_size
