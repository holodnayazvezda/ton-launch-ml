"""Age-80 path to a positive cash result. No calls for post-entry events."""

import math

from tonml.core import require

from . import arrivals_view, distribution, partition


def intensity(op, events):
    e = arrivals_view.probability(op["other"], events)
    a = arrivals_view.probability(op["any"], events)
    require(0 <= e <= a + 1.0e-12 and a <= 1, "Impossible purchase mixture")
    return e, max(e, a)


def mechanism(op, w, events):
    e, a = intensity(op, events)
    sums = [math.fsum(map(w.__getitem__, ix)) for ix in op["classes"]]
    no, c, ch, o, oh = sums
    require(
        abs(math.fsum(sums) - 1) < 1e-10
        and min(no, c + ch, o + oh) > 0
        and min(sums) >= 0,
        "Role support",
    )
    qe = oh / (o + oh)
    qc = ch / (c + ch)
    h = e * qe + (a - e) * qc
    require(0 <= h <= a + 1e-12, "Invalid hurdle probability")
    return e, a, qe, qc, h, sums


def infer(op, w, events):
    e, a, qe, qc, h, _ = mechanism(op, w, events)
    return {
        "external": e,
        "creator_only": a - e,
        "sufficient_given_external": qe,
        "sufficient_given_creator_only": qc,
        "p_sufficient_1ton": h,
        "by_nanoton": {
            str(k): lo + (hi - lo) * h
            for k, (lo, hi) in zip(partition.SIZES, op["conversion"], strict=True)
        },
    }


def all_arms(op, forest, grid, features, events):
    w = distribution.weights(forest, features)
    controls = partition.view(grid, features)
    e, a, _, _, h, sums = mechanism(op, w, events)
    no, c, ch, o, oh = sums
    observed = (no, c + ch, o + oh)
    expected = (1 - a, a - e, e)
    global_e, global_c = op["global"]
    out = []
    for j, k in enumerate(partition.SIZES):
        lo, hi = op["conversion"][j]
        delta = hi - lo
        ref = controls[str(k)]["positive"]
        by_role = [math.fsum(map(w.__getitem__, ix)) for ix in op["winners"][j]]
        direct = math.fsum(
            mass * win / total
            for mass, win, total in zip(expected, by_role, observed, strict=True)
        )
        route = lo + delta * h
        out.append(
            [
                ref,
                op["constant"][j],
                math.fsum(by_role),
                lo + delta * (oh + ch),
                lo + delta * (e * global_e + (a - e) * global_c),
                lo + delta * a * (oh + ch) / (c + ch + o + oh),
                direct,
                route,
                (route + ref) / 2,
            ]
        )
    require(
        all(math.isfinite(v) and 0 <= v <= 1 for row in out for v in row),
        "Output probabilities",
    )
    return out
