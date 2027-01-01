"""Independently join per-master response bounds to maturity-checked prefix observations."""

from __future__ import annotations

import math
from hashlib import sha256
from random import Random

from . import envelope as m
from . import reliability_data as rd
from . import response_bounds as rb
from .core import TON, encode, require


def check(impact):
    y = m.target(m.label(impact))
    require(
        y[:2] == rb.indicators(impact, 0) and y[2:4] == rb.indicators(impact, 20),
        "Different gain endpoint conventions",
    )
    if impact["status"] != "unknown":
        require(
            y[4:6] == (int(impact["high_nt"] * 5 <= -TON), int(impact["low_nt"] * 5 <= -TON)),
            "Loss bounds reversed",
        )
    else:
        require(y[4:6] == (0, 1), "Unbounded loss flag")
    return dict(zip(m.NAMES, y, strict=True))


def load():
    src = m.design()["sources"]
    require(
        src["bounds"] == rb.SEAL and src["label"] == rb.LABELS_SHA and src["participant"] == rd.pm.SEAL,
        "Changed response labels or participant history",
    )
    rows = rd.load()
    labels = {x["jetton"]: x for x in rb.rows() if x["eligible"]}
    for r in rows:
        rec = labels.pop(r["jetton"])
        label = m.label(rec)
        require(
            r["t0"] == rec["t0"]
            and rec["visible"] == r["obs"]["visible"]
            and (not r["obs"]["blocked"] or label in (0, 1))
            and (rec["status"] != "strict" or r["strict_nt"] == rec["strict_nt"]),
            "Wrong price, master, outcome, or cap",
        )
        r.update(label=label, y=check(rec), cash=(rec["low_nt"], rec["high_nt"]), evidence=rec["status"])
    require(not labels, "Missing forward labels")
    return rows


def batch(train, cutoff):
    require(
        train
        and len(train) == len({r["jetton"] for r in train})
        and max(r["available"] for r in train) <= cutoff,
        "Maturity or identity violation",
    )
    active = [r for r in train if not r["obs"]["blocked"]]
    w = [m.r.domain.age_weight("flow", cutoff, r["t0"]) for r in active]
    total = math.fsum(w)
    w = [v * len(active) / total for v in w]
    inactive = [r for r in train if r["obs"]["blocked"]]
    fixed = rd.prior(
        inactive, [m.r.domain.age_weight("flow", cutoff, r["t0"]) for r in inactive], [0.5, 0.5]
    )
    prior = rd.prior(active, w, [0.5] * m.K)
    buckets = []
    for i in range(12):
        idx = [j for j, r in enumerate(active) if r["obs"]["slot"] == i]
        buckets.append(rd.prior([active[j] for j in idx], [w[j] for j in idx], [16 * z for z in prior]))
    stats = dict(
        plan=m.PLAN,
        blocked_plan=m.BLOCKED,
        execution_allowed=False,
        cutoff=cutoff,
        n=len(train),
        active=len(active),
        latest=max(r["available"] for r in train),
        blocked=fixed + [0.0] * (m.K - 2),
        prior=prior,
        buckets=buckets,
        inputs=sha256(
            b"".join(
                encode([r["jetton"], r["t0"], r["available"], r["label"], r["obs"], r["memory"]])
                for r in train
            )
        ).hexdigest(),
    )
    return stats, active, w


def split(n, num):
    require(n > 2 and 0 <= num < m.TREES, "Invalid honest split")
    keys = list(range(n))
    Random(6721 + num).shuffle(keys)
    cut = n * 55 // 100
    return keys[:cut], keys[cut:]


def fit_leaf(q, prior):
    total = math.fsum(q) + 8
    return m.valid([(v + 8 * b) / total for v, b in zip(q, prior, strict=True)])


def verify_tree(tree, raw, rows, w, i):
    a, b = split(len(raw), i)
    require(not set(a).intersection(b) and len(a) + len(b) == len(raw), "In-sample estimation")
    prior = rd.prior([rows[k] for k in b], [w[k] for k in b], [0.5] * m.K)
    counts = {id(node): [0.0] * m.K for node in tree if len(node) == m.K}
    for k in b:
        node = m.leaf(tree, raw[k])
        counts[id(node)][rows[k]["label"]] += w[k]
    for node in tree:
        if len(node) == m.K:
            require(node == fit_leaf(counts[id(node)], prior), "Leaf contains unexpected observations")


def verify_linear(linear, rows, weights, prior):
    vals = [r["obs"]["raw"] for r in rows]
    center, sd = m.r.domain.normalize(vals)
    require(center == linear["center"] and sd == linear["sd"], "Incorrect ridge scaling")
    b, W = linear["bias"], linear["weights"]
    exp = [math.exp(t) for t in b]
    s = math.fsum(exp)
    g = [8 * (x / s - t) + 1e-4 * z for x, t, z in zip(exp, prior, b, strict=True)]
    A = [[12 * t for t in row] for row in W]
    for v, r, w in zip(vals, rows, weights, strict=True):
        x = m.r.normalize(v, center, sd)
        p = m.ridge(linear, v)
        for k, q in enumerate(p):
            a = w * (q - int(k == r["label"]))
            g[k] += a
            row = A[k]
            for j, t in enumerate(x):
                row[j] += a * t
    gap = max(map(abs, g + [v for row in A for v in row])) / len(rows)
    require(gap < 1e-5 and abs(gap - linear["gap"]) < 1e-11, "Unverified ridge derivative")
