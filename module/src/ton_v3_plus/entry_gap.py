"""Age-80 forecast, explicit separation of buy risk during [80,85)."""

from __future__ import annotations

import math

import numpy as np

from tonml.core import require

from . import (
    arrivals_design,
    arrivals_math,
    arrivals_view,
    distribution,
    partition,
    phase_math,
)


def group(seq):
    """For mature labels only. No interaction with the prediction routine."""
    gap = any(80 <= t < 85 and c != 2 for t, c in seq)
    ext = any(85 <= t < 245 and c == 0 for t, c in seq)
    buy = any(85 <= t < 245 and c == 1 for t, c in seq)
    return 3 * int(gap) + (2 if ext else int(buy))


def compile_rules(params):
    kernel = arrivals_math.kernel(params["beta"], arrivals_design.END)
    rates = np.repeat(
        np.asarray(params["rate"], float), np.diff(arrivals_design.BINS), axis=0
    )
    t = np.arange(len(rates))[:, None]
    channel = np.arange(3)[None, :]
    gap = (t < 5) & (channel < 2)
    any_post = (t >= 5) & (channel < 2)
    other_post = (t >= 5) & (channel == 0)
    masks = (gap, any_post, other_post, gap | any_post, gap | other_post)
    return [list(phase_math.survival(kernel, rates, m)) for m in masks]


def probabilities(rules, seen):
    b, a, e, ba, be = [arrivals_view.probability(rule, seen) for rule in rules]
    no_both = 1 - ba
    no_gap_creator = ba - be
    no_gap_external = be - b
    joint = np.array(
        [
            no_both,
            no_gap_creator,
            no_gap_external,
            1 - a - no_both,
            a - e - no_gap_creator,
            e - no_gap_external,
        ]
    )
    require(
        np.isfinite(joint).all()
        and joint.min() >= -1e-12
        and abs(float(joint.sum()) - 1) < 1e-12,
        "Not a valid partition",
    )
    return np.maximum(joint, 0.0)


def transport(weights, assignment, p):
    """Replace only the group masses, preserving relative weights within each group."""
    total = np.bincount(assignment, weights=weights, minlength=len(p))
    if (total <= 0).any():
        return weights, True
    new = weights * (p / total)[assignment]
    require(new.min() >= 0 and abs(float(new.sum()) - 1) < 1e-10, "Mass conservation")
    return new, False


def classes(states):
    values = np.asarray(states, dtype=np.int64)
    require(
        values.shape == (len(states), 4, 2)
        and np.array_equal(values[:, :, 1] & 1, values[:, :, 0] > 0),
        "Status ordering",
    )
    return ((values[:, :, 1, None] >> np.arange(6)) & 1).astype(float)


def prepare(model, grid, source, rules):
    states = classes(model["states"])
    groups = np.array([group(seq) for seq in source])
    require(
        len(states) == len(groups) == 847
        and math.isclose(float(groups.min()), 0.0)
        and groups.max() <= 5,
        "Time split",
    )
    return model, grid, groups, states.reshape(847, 24), rules


def predict(bundle, x, seen):
    model, grid, groups, values, rules = bundle
    probs = probabilities(rules, seen)
    order = probs.reshape(2, 3)
    weights = np.asarray(distribution.weights(model, x), float)
    raw = partition.view(grid, x)
    matrix = [
        np.array([[raw[str(k)][j] for j in partition.FIELDS] for k in partition.SIZES])
    ]
    matrix.append((weights @ values).reshape(4, 6))
    missing = []
    for assignments, p in (
        (groups // 3, order.sum(1)),
        (groups, probs),
        (groups % 3, order.sum(0)),
    ):
        new, failed = transport(weights, assignments, p)
        matrix.append((new @ values).reshape(4, 6))
        missing.append(failed)
    outcome = np.asarray(matrix)
    check = outcome.transpose(2, 0, 1)
    positive, gain, risk, unknown, miss, known = check
    require(
        outcome.min() >= -1.0e-12
        and outcome.max() <= 1 + 1.0e-12
        and (gain <= positive + 1e-12).all()
        and (risk + miss + positive <= 1 + 1e-12).all()
        and (abs(risk - unknown - known) < 1.0e-12).all(),
        "Not coherent",
    )
    return outcome, [float(weights[groups >= 3].sum()), float(order[1].sum())], missing
