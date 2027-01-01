"""One probability measure for an attempt with a specified sale time.

States are refusal, unresolved payout, priced loss at least 20%, other
non-positive, gain below 20% and gain at least 20%. The identity transition
covers a source state with zero historical support in the frozen leaves.
"""

from __future__ import annotations

import numpy as np

from model.engine.common.artifacts import require

CLASSES = 6


def anchor(cash, risk):
    positive, _, _, miss, up = cash
    severe, writeoff, priced = risk
    p = np.asarray(
        [miss, writeoff, priced, 1 - positive - severe - miss, positive - up, up],
        dtype=np.float64,
    )
    require(
        np.isfinite(p).all() and p.min() >= -1e-12 and abs(p.sum() - 1.0) < 1e-12,
        "Invalid +80 distribution",
    )
    return np.maximum(p, 0.0)


def propagate(origin, at_exit, weights, p):
    transitions = np.bincount(
        origin * CLASSES + at_exit, weights, minlength=CLASSES**2
    ).reshape(CLASSES, CLASSES)
    support = transitions.sum(1, keepdims=True)
    conditional = np.divide(
        transitions, support, where=support > 0, out=np.eye(CLASSES)
    )
    result = p @ conditional
    require(
        result.min() >= 0
        and abs(result.sum() - 1.0) < 1e-10
        and abs(result[0] - p[0]) < 1e-10,
        "Incoherent outcome transition",
    )
    return result
