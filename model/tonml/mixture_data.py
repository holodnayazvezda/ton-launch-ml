"""Prediction-only history for prequential probability combinations."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter
from hashlib import sha256
from typing import NamedTuple

from . import mixture as m
from . import price_assess
from .core import END, encode, require, utc

DAY = 86400
NAMES = ("2026-07-11", "2026-07-25", "2026-08-15", "2026-09-01", "later", "dec13", "dec24")
TIMES = (*NAMES[:4], "2026-10-01", "2026-12-13", "2026-12-24")
CUTS = dict(zip(NAMES, map(utc, TIMES), strict=True))


class Item(NamedTuple):
    jetton: str
    t0: int
    period: str
    y: tuple
    fee: int
    direct: tuple
    conditional: tuple


def load():
    m.design()
    root, meta = m.multihead.release()
    payload = price_assess.unzip(root / "scores.csv.gz", 12_000_000)
    require(sha256(payload).hexdigest() == meta["table"], "Changed base forecasts")
    it = csv.DictReader(io.StringIO(payload.decode()))
    out = []
    for row in it:
        probs = {k: {i: float(row[f"{k}_p{i}"]) for i in m.LEVELS} for k in m.COMPONENTS}
        y = tuple(int(row[f"y_p{i}"]) for i in m.LEVELS)
        t = int(row["t0"])
        key = row["period"]
        require(
            t >= CUTS[key]
            and t + END <= m.FINAL
            and y == tuple(sorted(y, reverse=True))
            and set(y) <= {0, 1},
            "Immature or unordered forecast history",
        )
        fee = float(row["fee"])
        require(fee.is_integer() and 0 <= fee < 10000, "Invalid historical fee")
        out.append(Item(row["jetton"], t, key, y, int(fee), *m.matrices(probs)))
    out.sort(key=lambda t: (t.t0, t.jetton))
    require(
        len(out) == len({r.jetton for r in out}) == 9886
        and tuple(dict.fromkeys(r.period for r in out)) == NAMES,
        "Wrong blend cohort",
    )
    return out


def midnight(t):
    return t // DAY * DAY


def calendar(rows):
    return sorted({midnight(r.t0) for r in rows} | {m.FINAL})


def mature(rows, cutoff):
    require(
        type(cutoff) is int and cutoff % DAY == 0 and cutoff <= m.FINAL,
        "Updates require a registered day boundary",
    )
    active = [r for r in rows if r.t0 + END <= cutoff]
    counts = Counter(r.t0 // DAY for r in active)
    per_day = {
        d: min(1, m.DAILY / n) * 2 ** (-(cutoff // DAY - d - 1) / m.HALF) for d, n in counts.items()
    }
    weighted = [(per_day[r.t0 // DAY], r) for r in active]
    meta = dict(
        plan=m.PLAN,
        cutoff=cutoff,
        days=len(counts),
        n=len(active),
        effective=math.fsum(w for w, _ in weighted),
        latest=max((r.t0 + END for r in active), default=None),
        membership=sha256(b"".join(encode([r.jetton, r.t0]) for r in active)).hexdigest(),
        execution_allowed=False,
    )
    return meta, weighted


def evidence(rows):
    pooled = []
    condition = [[] for _ in m.LEVELS]

    def event(positive, q):
        return q if positive else tuple(1 - p for p in q)

    for weight, item in rows:
        for j, (y, raw, step) in enumerate(zip(item.y, item.direct, item.conditional, strict=True)):
            if j:
                pooled.append((weight / 4, event(y, raw)))
            if not j or item.y[j - 1]:
                condition[j].append((weight, event(y, step)))
    return pooled, condition


def calibrate(rows, weights):
    result = [[] for _ in m.LEVELS]
    for w, r in rows:
        stage = m.steps(m.ordered(m.pool(r.direct, weights)))
        for j, t in enumerate(stage):
            if not j or r.y[j - 1]:
                result[j].append((w, m.logit(t), r.y[j]))
    return result


def optimal(evidence, weights):
    """Check all six equality-constrained derivatives without optimizer dependencies."""
    m.simplex(weights)
    target = math.fsum(w for w, _ in evidence) + m.N * m.PRIOR
    grad = [m.PRIOR / w for w in weights]
    for weight, label_probs in evidence:
        denom = math.fsum(w * p for w, p in zip(weights, label_probs, strict=True))
        require(0 < denom <= 1 + 1e-12 and 0 < weight <= 1, "Impossible combination evidence")
        a = weight / denom
        for i, p in enumerate(label_probs):
            grad[i] += a * p
    require(max(abs(v - target) for v in grad) < 1e-5, "Combination is not a simplex optimum")


def balance(cases, b):
    return math.fsum(w * (m.logistic(x + b) - y) for w, x, y in cases) + m.RIDGE * b


def check(rows, model):
    m.validate(model)
    doc, items = mature(rows, model["cutoff"])
    require(all(v == model[k] for k, v in doc.items()), "Different maturity weights")
    common, stages = evidence(items)
    optimal(common, model["pooled"])
    for q, w in zip(stages, model["conditional"], strict=True):
        optimal(q, w)
    stats = calibrate(items, model["pooled"])
    for q, b in zip(stats, model["shifts"], strict=True):
        require(abs(balance(q, b)) < 1e-7, "Shift is not optimal")
