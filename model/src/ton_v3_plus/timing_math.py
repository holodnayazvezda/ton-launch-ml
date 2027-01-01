"""Cumulative first-hit scores on a fixed grid of seconds, including no event."""

from __future__ import annotations

import numpy as np

from tonml.core import require

from . import arrivals_design as clock
from . import arrivals_fit, arrivals_math, phase_math
from . import timing_design as d

W = clock.END - clock.BUY
STEPS = np.arange(1, W + 1)


def outcome(seq):
    # A launch with the first qualifying payment at 85 sec is in the first
    # bucket. All launches without one by 245 sec share category 161.
    return min(
        (t - clock.BUY + 1 for t, j in seq if clock.BUY <= t < clock.END and j == 0),
        default=W + 1,
    )


def empirical(labels):
    t = np.asarray(labels)
    require(
        t.ndim == 1 and (t <= W).any() and np.all((t >= 1) & (t <= W + 1)),
        "Timing labels",
    )
    return (t[t <= W, None] <= STEPS).mean(axis=0)


def rules(params):
    kernel = arrivals_math.kernel(params["beta"], clock.END)
    rates = np.repeat(np.asarray(params["rate"], float), np.diff(clock.BINS), axis=0)
    require(rates.shape == (clock.END - clock.START, 3), "Process grid")

    def one(deadline):
        # The first five seconds are latent and can trigger later events. A root
        # *at* age 85+deadline cannot have affected this deadline and is skipped.
        end = clock.BUY + int(deadline) - clock.START
        forbidden = np.zeros((end, 3), bool)
        forbidden[clock.BUY - clock.START :, 0] = True
        offset, coeff = phase_math.survival(kernel, rates[:end], forbidden)
        return [float(offset), coeff]

    return [one(t) for t in STEPS]


def forecast(params, compiled, g, x, seen):
    require(len(x) == len(seen) and len(compiled) == W, "Mismatched timing inputs")
    count = arrivals_math.series(seen, clock.START)
    ridge, process, blend = arrivals_fit.forecast(params, x, count)[:, 3:].T
    offsets = np.asarray([a for a, _ in compiled])
    coeff = np.asarray([b for _, b in compiled])
    h = -np.expm1(-offsets[None, :] - np.einsum("ntj,dtj->nd", count, coeff))
    require(
        np.allclose(h[:, -1], process, atol=2e-13, rtol=0) and np.all(h[:, -1] > 0),
        "The original terminal process probability must be recovered",
    )
    timed = h / h[:, -1:] * blend[:, None]
    same = np.asarray(g)[None, :] * blend[:, None]
    require(
        np.array_equal(same[:, -1], timed[:, -1])
        and np.array_equal(timed[:, -1], blend),
        "Terminal mass drift",
    )
    result = np.stack((ridge[:, None] * g, same, h, timed), axis=1)
    require(
        result.shape == (len(seen), len(d.ARMS), W)
        and np.isfinite(result).all()
        and (result >= 0).all()
        and (result <= 1).all()
        and (np.diff(result, axis=2) >= -1e-13).all(),
        "Invalid cumulative law",
    )
    return result


def interval(change, groups):
    _, ids = np.unique(groups, return_inverse=True)
    total = np.bincount(ids, weights=change)
    counts = np.bincount(ids)
    draws = np.random.default_rng(d.SEED).integers(
        len(counts), size=(4000, len(counts))
    )
    return np.quantile(
        total[draws].sum(1) / counts[draws].sum(1), [0.025, 0.975]
    ).tolist()


def compare(errors, ref, dates, issuer, blocks):
    delta = errors - ref
    order = np.argsort(np.bincount(issuer, weights=delta), kind="stable")
    keep = ~np.isin(issuer, order[:10])
    return {
        "difference": float(delta.mean()),
        "issuer": interval(delta, issuer),
        "six_hour": interval(delta, blocks),
        "drop_ten_issuers": float(delta[keep].mean()),
        "omit_day": {
            d: float(delta[dates != d].mean()) for d in sorted(set(dates.tolist()))
        },
    }


def evaluate(predictions, labels, meta, blocks=None):
    n = len(labels)
    require(
        n == len(meta) == len(predictions) and predictions.shape == (n, len(d.ARMS), W),
        "Inconsistent samples",
    )
    obs = np.asarray(labels, int)
    require(
        np.all((obs >= 1) & (obs <= W + 1)) and all(type(t) is int for t in labels),
        "Waiting time categories",
    )
    pos = obs <= W
    out = {"n": n, "hits": int(pos.sum()), "none": int((~pos).sum())}
    if not n:
        return out
    y = (obs[:, None] <= STEPS).astype(float)
    board = {}
    scores = {}
    for i, arm in enumerate(d.ARMS):
        p = predictions[:, i, :]
        err = (p - y) ** 2
        scores[arm] = err.mean(axis=1)
        conditioned = p[pos] / p[pos, -1:]
        board[arm] = {
            "mean_rps": float(scores[arm].mean()),
            "event_only_rps": float(((conditioned - y[pos]) ** 2).mean())
            if pos.any()
            else None,
            "timing": {
                str(t): {
                    "brier": float(err[:, t - 1].mean()),
                    "predicted": float(p[:, t - 1].mean()),
                    "observed": float(y[:, t - 1].mean()),
                    "count": int(y[:, t - 1].sum()),
                }
                for t in d.MARKS
            },
        }
    out["arms"] = board
    if blocks is not None:
        issuer = np.asarray([r[1] for r in meta], int)
        dates = np.array([r[0] for r in meta])
        require(
            n == len(blocks) and len(set(issuer)) > 10 and len(set(dates)) > 1,
            "Unidentified old group",
        )
        out["timed_vs_same_total"] = compare(
            scores["timed"], scores["same_total"], dates, issuer, blocks
        )
        out["same_total_vs_ridge"] = compare(
            scores["same_total"], scores["ridge_count"], dates, issuer, blocks
        )
        out["timing_display_pass"] = (
            out["timed_vs_same_total"]["difference"] < 0
            and out["timed_vs_same_total"]["drop_ten_issuers"] < 0
        )
    return out
