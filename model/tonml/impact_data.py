"""Join labels only after minute-level predictors have been computed and validated."""

from __future__ import annotations

import math
from collections import defaultdict
from hashlib import sha256
from random import Random

from . import envelope_data as e
from . import impact as m
from . import response_grid as g
from .core import encode, require

folds = e.rd.folds


def category(v, z):
    require(type(v) is type(z) is int and z > 0, "Invalid whole nanoton bound")
    return 0 if 5 * v <= -z else 1 if v <= 0 else 2 if 5 * v < z else 3


def label(q, z):
    if q.status == "miss":
        value = 0
    elif q.status == "unknown":
        value = 1
    else:
        require(q.status in ("strict", "bounded") and q.low <= q.high, "Missing interval")
        value = 2 + m.base.PAIRS.index((category(q.low, z), category(q.high, z)))
    expected = tuple(v for k in (0, 20, -20) for v in g.interval(q, z, k))
    require(expected == m.base.MATRIX[value][:6], "Disagrees with published endpoints")
    return value


def codes(x, row):
    out = []
    for j, z in enumerate(m.SIZES):
        offer = x["offers"][j]
        items = row[3 * j : 3 * j + 3]
        require(all(q.allowed == (offer is not None) for q in items), "Inconsistent size eligibility")
        if offer is None:
            out.append(None)
            continue
        require(
            all(
                tuple(t) == (q.min_out, q.visible, q.blocked)
                for t, q in zip(offer["limits"], items, strict=True)
            ),
            "Altered price conditions",
        )
        code = m.pattern(tuple(label(q, z) for q in items))
        require(m.compatible(code, offer["group"] // 4), "Unreachable training pattern")
        out.append(code)
    return tuple(out)


def load():
    d = m.design()
    require(
        d["sources"]["labels"] == g.SEAL
        and m.SIZES == g.SIZES
        and m.CAPS == g.CAPS
        and g.COST == m.COST,
        "Different label archive",
    )
    rows = e.load()
    states = {item["jetton"]: item for item in m.base.r.entry_model.c.rows()}
    by = {r["jetton"]: r for r in rows}
    for key, t, grid in g.rows():
        item = states.pop(key)
        require(t == item["t0"], "Misaligned grid time")
        if key not in by:
            require(not grid[10].allowed, "Missing training observation")
            continue
        r = by.pop(key)
        x = m.context(m.base.r.entry_model.minute(item), r["obs"])
        y = codes(x, grid)
        require(
            t == r["t0"] and m.triplet(y[m.ANCHOR])[1] == r["label"] and r["available"] <= t + 1025,
            "Wrong anchor launch",
        )
        r.update(x=x, codes=y)
    require(not states and not by and len(rows) == 14315, "Population changed")
    return rows


def split(n, i):
    require(0 <= i < m.TREES and n > 2, "Invalid estimation sample")
    keys = list(range(n))
    Random(m.SEED + i).shuffle(keys)
    cut = n * 55 // 100
    return keys[:cut], keys[cut:]


def pattern_counts(rows, weights, i):
    tab = defaultdict(float)
    for r, w in zip(rows, weights, strict=True):
        code = r["codes"][i]
        if code is not None:
            tab[code] += w
    return tab


def stats(rows, w, *, bucket=False):
    """Hierarchical smoothing in the current training or estimation subset only."""
    group_counts = defaultdict(lambda: defaultdict(float))
    block_counts = defaultdict(lambda: defaultdict(float))
    bucket_counts = defaultdict(lambda: defaultdict(float))
    for r, v in zip(rows, w, strict=True):
        for j, code in enumerate(r["codes"]):
            if code is not None:
                gr = r["x"]["offers"][j]["group"]
                group_counts[j, gr][code] += v
                block_counts[j, gr // 4][code] += v
                if bucket:
                    bucket_counts[j, gr, r["x"]["slot"]][code] += v
    out = []
    for j in range(len(m.SIZES)):
        family = []
        for blocked in range(4):
            c = block_counts[j, blocked]
            for code in m.SUPPORT:
                if m.compatible(code, blocked):
                    c[code] += 0.02
            family.append(m.project(sorted(c.items())))
        table = {}
        for gr in m.REGIMES:
            prior = m.project(sorted(group_counts[j, gr].items()), family[gr // 4], 4.0)
            table[str(gr)] = (
                [list(m.project(sorted(bucket_counts[j, gr, i].items()), prior, 16.0)) for i in range(6)]
                if bucket
                else list(prior)
            )
        out.append(table)
    return out


def batch(train, cutoff):
    require(
        train
        and len({r["jetton"] for r in train}) == len(train)
        and max(r["available"] for r in train) <= cutoff,
        "Leaked or duplicated launch",
    )
    weights = [m.base.r.domain.age_weight("flow", cutoff, r["t0"]) for r in train]
    total = math.fsum(weights)
    weights = [v * len(train) / total for v in weights]
    identity = sha256()
    for r in train:
        identity.update(encode([r["jetton"], r["t0"], r["available"], r["x"], r["codes"]]))
    meta = dict(
        plan=m.PLAN,
        inputs=identity.hexdigest(),
        cutoff=cutoff,
        latest=max(r["available"] for r in train),
        n=len(train),
        execution_allowed=False,
        bucket=stats(train, weights, bucket=True),
    )
    return meta, weights


def leaf_counts(keys, indices, rows, w):
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for k, i in zip(keys, indices, strict=True):
        r = rows[k]
        node = out[int(i)]
        for j, code in enumerate(r["codes"]):
            if code is not None:
                group = r["x"]["offers"][j]["group"]
                node[str(j * 16 + group)][code] += w[k]
    return {
        i: {g: [[c, v] for c, v in sorted(table.items())] for g, table in groups.items()}
        for i, groups in out.items()
    }


def linear_sample(rows, w, j):
    ids = [k for k, r in enumerate(rows) if r["codes"][j] is not None]
    sub = [rows[k] for k in ids]
    weights = [w[k] for k in ids]
    counts = pattern_counts(sub, weights, j)
    codes = sorted(set(counts).union(m.SUPPORT))
    prior = [counts[c] + 0.02 for c in codes]
    total = math.fsum(prior)
    prior = [v / total for v in prior]
    raw = [m.linear_input(r["x"], j) for r in sub]
    center, sd = m.base.r.domain.normalize(raw)
    values = [m.base.r.normalize(t, center, sd) for t in raw]
    labels = [codes.index(r["codes"][j]) for r in sub]
    blocked = [r["x"]["offers"][j]["group"] // 4 for r in sub]
    return dict(codes=codes, center=center, sd=sd), values, weights, blocked, labels, prior


def check_tree(tree, vec, rows, w, i):
    """Reconstruct counts without using scikit-learn or cached terminal predictions."""
    from .ladder_check import compare

    a, b = split(len(rows), i)
    require(not set(a).intersection(b) and len(a) + len(b) == len(rows), "Estimation overlap")
    expected = stats([rows[k] for k in b], [w[k] for k in b])
    compare(tree["prior"], expected)
    nodes = tree["nodes"]
    index = {id(n[0]): i for i, n in enumerate(nodes) if len(n) == 1}
    indices = [index[id(m.leaf(nodes, vec[k]))] for k in b]
    recalculated = leaf_counts(b, indices, rows, w)
    for j, n in enumerate(nodes):
        if len(n) == 1:
            compare(recalculated.get(j, {}), n[0])
