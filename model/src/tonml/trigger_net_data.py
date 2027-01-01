"""Join the three exit targets only after the market and experience vectors are fixed."""

from __future__ import annotations

import math
from hashlib import sha256

from . import exit_clock, exit_trigger_payout
from . import reliability_data as rd
from . import trigger_net as m
from .core import END, TON, encode, require

v = m.v


def archive():
    d = m.design()
    require(
        d["inputs"]["clock"] == exit_clock.SEAL
        and d["inputs"]["payout"] == exit_trigger_payout.SEAL
        and m.pn.mem.SEAL == rd.pm.SEAL,
        "Changed outcome or history",
    )
    rows = rd.load()
    before = {}
    for x in rows:
        key = sha256(x["jetton"].upper().encode()).hexdigest()
        require(key not in before and x["available"] == x["t0"] + END, "Unexpected record")
        x.update(key=key, inputs=m.row(x["obs"], x["memory"]))
        before[key] = x
    unavailable = 0
    for r in exit_trigger_payout.rows():
        if not r.outcome.allowed:
            unavailable += 1
            require(r.key not in before, "Unpriced launch in training data")
            continue
        x = before.pop(r.key)
        require(
            x["t0"] == r.t0
            and r.late.visible == r.early.visible == x["obs"]["visible"]
            and r.late.blocked == r.early.blocked == x["obs"]["blocked"],
            "Changed entry terms",
        )
        labels = []
        for q in r[2:]:
            label = v.label(dict(status=q.status, low_nt=q.low, high_nt=q.high))
            y = v.MATRIX[label]
            check = tuple(p for k in (0, 20, -20) for p in exit_trigger_payout.g.interval(q, TON, k))
            require(
                y[:6] == check and (not x["obs"]["blocked"] or label in (0, 1)),
                "Labels disagree with execution interval",
            )
            labels.append(label)
        require(len(set(z == 0 for z in labels)) == 1, "Price refusal changed")
        x.update(
            target=tuple(labels),
            bounds=(r.outcome.low, r.outcome.high),
            evidence=r.outcome.status,
            action=r.outcome.trigger,
        )
    require(not before and unavailable == 14 and len(rows) == 14315, "Wrong number of launches")
    return rows


def signature(rows):
    h = sha256()
    for x in rows:
        h.update(
            encode(
                [
                    x["key"],
                    x["t0"],
                    x["available"],
                    x["inputs"],
                    x["obs"]["blocked"],
                    x["obs"]["slot"],
                    x["target"],
                ]
            )
        )
    return h.hexdigest()


def prior(rows, offset):
    counts = list(offset)
    for r in rows:
        counts[r["target"][0]] += 1
    return [v / math.fsum(counts) for v in counts]


def prepare(train, cutoff):
    require(
        train
        and len({r["key"] for r in train}) == len(train)
        and all(
            r["available"] == r["t0"] + END <= cutoff
            and r["domain"] == "v31"
            and len(r["target"]) == 3
            and all(type(y) is int and 0 <= y < m.K for y in r["target"])
            and (not r["obs"]["blocked"] or all(y in (0, 1) for y in r["target"]))
            for r in train
        ),
        "Future, invalid or duplicated training record",
    )
    active = [r for r in train if not r["obs"]["blocked"]]
    require(active, "Empty active set")
    blocked = prior([r for r in train if r["obs"]["blocked"]], [0.5, 0.5]) + [0.0] * (m.K - 2)
    all_rate = prior(active, [0.5] * m.K)
    buckets = [
        prior([r for r in active if r["obs"]["slot"] == k], [16 * p for p in all_rate])
        for k in range(12)
    ]
    center, scale = m.pn.domain.normalize([r["inputs"] for r in active])
    meta = dict(
        plan=m.PLAN,
        inputs=signature(train),
        columns=list(m.COLUMNS),
        center=center,
        scale=scale,
        n=len(train),
        n_active=len(active),
        cutoff=cutoff,
        latest=max(x["available"] for x in train),
        conditional_only=True,
        execution_allowed=False,
        prior=all_rate,
        buckets=buckets,
        blocked=blocked,
        low_support=sum(x["target"][0] == m.K - 1 for x in active),
    )
    return meta, active
