"""One fixed rule. Compare stakes at age 80, then compare exits for that stake."""

from __future__ import annotations

import numpy as np

from model.engine.common.artifacts import TON, require
from model.engine.policy.selection import REFUSAL
from model.engine.pricing import execution
from model.engine.pricing.costs import COST

REFERENCE = 80
# Entry at +20, six seconds to receive, one clock boundary, five to submit.
MIN_EXIT = 32
SIZES = np.asarray(execution.SIZES, dtype=np.int64)
OTHER, PROFIT, SEVERE, REFUSED = range(4)


def partition(base, positive=None):
    """Project the reference marginals onto four disjoint financial outcomes."""
    risk, miss, green = base[:, 1], base[:, 3], base[:, 4]
    cash = np.where(green + risk > 1, (1 + green - risk) / 2, green)
    bad = np.where(green + risk > 1, 1 - cash, risk)
    miss = np.clip(miss, 0, 1 - cash - bad)
    mass = np.column_stack((np.maximum(0, 1 - cash - bad - miss), cash, bad, miss))
    if positive is not None:
        # Keep proportions among the non-winning outcomes after calibration.
        scale = (1 - positive) / np.maximum(1 - cash, np.finfo(float).eps)
        mass *= scale[:, None]
        mass[:, PROFIT] = positive
        mass[:, OTHER] += np.where(cash == 1, 1 - positive, 0.0)
    return mass


def coherent(scores, refused, amounts):
    """Is the capped return possible with these win, loss and refusal masses?"""
    roi, profit, risk = np.moveaxis(scores, -1, 0)
    mild = 1 - profit - risk - refused
    missed = refused * (REFUSAL / amounts)
    lower = -(1 + COST / amounts) * risk - 0.2 * np.maximum(mild, 0) - missed
    upper = profit - 0.2 * risk - missed
    tol = 64 * np.finfo(float).eps
    return (
        (mild >= -tol)
        & (risk >= -tol)
        & (profit >= -tol)
        & (refused >= -tol)
        & (roi >= lower - tol)
        & (roi <= upper + tol)
        & np.isfinite(scores).all(axis=-1)
    )


def choose_stake(scores, eligible):
    """Positive capped return and a majority win score, then expected net nanotons."""
    roi, win = scores[:, 0], scores[:, 1]
    allowed = eligible & (roi > 0) & (win > 0.5)
    estimated_net = np.rint(roi * (SIZES / TON) * TON)
    return (
        int(np.where(allowed, estimated_net, -np.inf).argmax()) if allowed.any() else -1
    )


def choose_exit(times, scores, refused, stake):
    """Resolve equal scores in favor of the earlier exit. The reference is admissible."""
    roi, win = scores[:, 0], scores[:, 1]
    allowed = (
        (times >= MIN_EXIT) & (roi > 0) & (win > 0.5) & coherent(scores, refused, stake)
    )
    require(allowed.any(), "Reference exit missing")
    return int(np.where(allowed, np.rint(win * 1e9), -np.inf).argmax())
