"""L² projection on a single mean slice of the interval-constrained CDF polytope."""

from __future__ import annotations

import numpy as np

from tonml.core import require

from . import anchor_design as d
from . import cash_curve, partition
from . import law_math as m


def solve(headroom, width, request):
    """Solve sum_i width[i] min(t,headroom[i]) == request for each row.

    The left side is nondecreasing concave and piecewise linear. Tangents
    from below the root never overshoot it. Clamp at the last breakpoint.
    """
    require(
        headroom.shape == (len(request), len(width))
        and np.all(width >= 0)
        and np.all(headroom >= 0)
        and np.all(request >= 0),
        "Invalid CDF envelope",
    )
    available = headroom @ width
    goal = np.minimum(request, available)
    answer = np.zeros(len(request))
    if not len(width):
        return answer, available
    at_end = request >= available
    answer[at_end] = np.max(headroom[at_end], axis=1)
    for _ in range(80):
        moved = np.minimum(answer[:, None], headroom) @ width
        active = goal - moved > 1.0e-13
        if not active.any():
            break
        slope = (answer[active, None] < headroom[active]) @ width
        require(np.all(slope > 0), "No room to move")
        answer[active] += (goal[active] - moved[active]) / slope
    require(
        np.all(abs(np.minimum(headroom, answer[:, None]) @ width - goal) < 3.0e-12),
        "Projection did not converge",
    )
    return answer, available


def project(p, values, classes, goal):
    """Classes 0..3 ordered ordinary positions, 4 and 5 are immutable atoms."""
    require(
        p.shape == (len(goal), len(values))
        and classes.shape == values.shape
        and np.all(np.diff(values) >= 0)
        and np.isfinite(goal).all()
        and np.all(p >= 0)
        and np.all(np.abs(p.sum(1) - 1) < 1.0e-10)
        and np.isin(classes, np.arange(6)).all(),
        "CDF input",
    )
    current = p @ values
    increase = goal >= current
    ordinary = []
    caps = []
    intervals = []
    for k in range(4):
        ix = np.flatnonzero(classes == k)
        if len(ix) < 2:
            continue
        acc = np.cumsum(p[:, ix], axis=1)
        total = acc[:, [-1]]
        acc = acc[:, :-1]
        caps.append(np.where(increase[:, None], acc, total - acc))
        intervals.append(np.diff(values[ix]))
        ordinary.append((ix, acc, total))
    if not ordinary:
        return p.copy(), abs(goal - current) > 1.0e-10, np.zeros(len(goal))
    a, capacity = solve(
        np.column_stack(caps), np.concatenate(intervals), np.abs(goal - current)
    )
    shift = np.where(increase, -a, a)
    updated = p.copy()
    for ix, cumulative, mass in ordinary:
        z = np.maximum(0.0, np.minimum(mass, cumulative + shift[:, None]))
        updated[:, ix] = np.diff(z, axis=1, prepend=0.0, append=mass)
    changed = updated @ values
    achievable = current + np.sign(goal - current) * np.minimum(
        abs(goal - current), capacity
    )
    clip = np.abs(goal - current) > capacity + 1.0e-10
    require(
        np.all(abs(changed - achievable) < 1.0e-10)
        and np.all(updated >= 0)
        and np.all(np.abs(updated.sum(1) - 1) < 1.0e-10),
        "Projection failed",
    )
    return updated, clip, shift


def cells(table, size):
    raw = table["nt"]
    return np.where(
        table["flag"] == 1,
        4,
        np.where(
            table["flag"] == 0,
            5,
            np.where(
                5 * raw <= -size,
                0,
                np.where(raw <= 0, 1, np.where(5 * raw >= size, 3, 2)),
            ),
        ),
    )


def build(table, size, fee, depth, law, target, roi):
    """Outcomes for these rows are not arguments to the forecasting operator."""
    event = table["event"]
    cell = table["cell"]
    bands = cells(table, size)
    indicator = np.eye(6)[bands]
    value = table["nt"] / size
    base = law[:, event] * m.kernel(table, fee, -1, False)
    levels = base @ np.eye(3)[cell]
    require(np.all(levels > 0), "Insufficient cash support")
    base *= (target / levels)[:, cell]
    masses = base @ indicator
    fine = law[:, event] * m.kernel(table, fee, depth, False)
    fine *= (masses / np.maximum(fine @ indicator, 1.0e-200))[:, bands]
    keep, s0, t0 = project(fine, value, bands, base @ value)
    guided, s1, t1 = project(fine, value, bands, roi)
    plain, s2, t2 = project(base, value, bands, roi)
    require(not s0.any() and np.array_equal(s1, s2), "Different supports in a cell")
    arms = (base, fine, keep, guided, plain)
    for a in arms[1:]:
        require(np.all(abs(a @ indicator - masses) < 1.0e-10), "Economic band changed")
    return arms, s1, np.column_stack((t0, t1, t2))


def evaluate(rows, states, pools):
    result = np.empty((len(rows), len(d.ARMS), len(m.FIELDS) + 2))
    clipped = np.zeros(len(rows), bool)
    shifts = np.empty((len(rows), 3))
    groups = {}
    for i, r in enumerate(rows):
        state = states[r["id"]]
        require(state is None or state[4] == r["fee"], "State mismatch")
        groups.setdefault((r["j"], r["fee"], m.bucket(state)), []).append(i)
    for (j, fee, depth), indices in groups.items():
        size = partition.SIZES[j]
        table = pools[j]
        nt = table["nt"]
        low = (nt == nt[table["flag"] == 2].min()) & (table["flag"] == 2)
        high = nt == nt.max()
        for start in range(0, len(indices), 24):
            ix = indices[start : start + 24]
            block = [rows[i] for i in ix]
            law = np.array([r["law"] for r in block])
            target = np.array([cash_curve.masses(r["risk"], r["plus"]) for r in block])
            roi = np.array([r["roi"] for r in block])
            probs, clipped[ix], shifts[ix] = build(
                table, size, fee, depth, law, target, roi
            )
            net = np.array([r["net"] for r in block], np.int64)
            flags = np.array([r["flag"] for r in block])
            for a, p in enumerate(probs):
                result[ix, a, :-2] = m.scores(p, table, size, net, flags)
                result[ix, a, -2] = p @ low
                result[ix, a, -1] = p @ high
    require(
        np.isfinite(result).all()
        and np.isfinite(shifts).all()
        and np.all(abs(result[:, 0, 9] - result[:, 2, 9]) < 1.0e-10)
        and np.all(abs(result[:, 0:1, 2:5] - result[:, :, 2:5]) < 1.0e-10),
        "Mean or band drift",
    )
    return result, clipped, shifts
