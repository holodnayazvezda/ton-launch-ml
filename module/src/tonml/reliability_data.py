"""Cross-check first-minute features, cap and counterfactual diagnostic labels."""

from __future__ import annotations

import math
from hashlib import sha256

from . import domain_data as ds
from . import price, sizes
from . import pulse_memory as pm
from . import pulse_memory_data as inputs
from . import strict_probability as m
from . import scenario_curve as c
from .core import END, TON, encode, require


def response(row, cap):
    reason = row["strict_reason"]
    strict = row["strict180"]
    require((strict is None) == bool(reason), "Replay status inconsistent")
    if not cap:
        return 0
    if reason:
        return {
            "a recorded request shares the planned entry or exit second": 1,
            "the simulated entry changes the slippage outcome of an observed request": 2,
            "later sale depends on a wallet that could have received fewer tokens": 3,
        }.get(reason, 4)
    require(type(strict) is int, "Not an integer quote")
    return 5 if 5 * strict <= -TON else 7 if strict > 0 else 6


def load():
    src = m.design()["inputs"]
    require(
        src["curve"] == c.TAPE_SHA and src["sizes"] == sizes.LABELS_SHA and src["memory"] == pm.SEAL,
        "Unrelated receipt data",
    )
    states = {r["jetton"]: r for r in c.rows()}
    rows, _, _, _ = inputs.load()
    checked = {r["jetton"]: r for r in sizes.load_rows(size_nanoton=TON)}
    out = []
    for x in rows:
        if x["domain"] != "v31":
            continue
        master = x["jetton"]
        s = states.pop(master)
        rec = checked.pop(master)
        before = m.before(x, m.entry_model.minute(s))
        cap = price.within(price.entry_ratio(s, TON), 105, 100)
        t = x["t0"]
        truth = response(rec, cap)
        require(
            t == s["t0"] == rec["t0"]
            and rec["net_main"] == x["nets"][-1]
            and x["available"] == t + END
            and x["prior_cut"] < x["factory_time"] <= t
            and rec["eligible"]
            and rec["immediate_nanoton"] == before["net"]
            and not (before["blocked"] and cap)
            and cap == (truth != 0),
            "Inconsistent replay clock, label, own size, or first-minute terms",
        )
        out.append(
            dict(
                t0=t,
                available=t + END,
                jetton=master,
                domain=x["domain"],
                period=x["period"],
                memory=x["memory"]["experience"],
                obs=before,
                label=truth,
                strict_nt=rec["strict180"],
                net=rec["net_main"],
                owner=x["identity"]["issuer"],
            )
        )
    require(
        len(out) == 14315 and len(states) == len(checked) == 14 and set(states) == set(checked),
        "Incomplete source coverage",
    )
    return out


def folds(rows):
    yield from ds.folds(rows)


def prior(rows, weights, base):
    total = list(base)
    for r, w in zip(rows, weights, strict=True):
        total[r["label"]] += w
    return [v / math.fsum(total) for v in total]


def batch(train, cutoff):
    require(
        train
        and len(train) == len({r["jetton"] for r in train})
        and max(r["available"] for r in train) <= cutoff,
        "Maturity or identity violation",
    )
    active = [r for r in train if not r["obs"]["blocked"]]
    w = [m.domain.age_weight("flow", cutoff, r["t0"]) for r in active]
    total = math.fsum(w)
    weights = [x * len(active) / total for x in w]
    stats = dict(
        plan=m.PLAN,
        cutoff=cutoff,
        fit_n=len(train),
        open=len(active),
        latest=max(r["available"] for r in train),
        labels=list(m.LABELS),
        prior=prior(active, weights, [0.5] * m.K),
        execution_allowed=False,
        keys_sha256=sha256(
            b"".join(encode([r["jetton"], r["t0"], r["available"], r["label"]]) for r in train)
        ).hexdigest(),
    )
    return stats, active, weights


def meta(tag, stats, rows, weights):
    result = dict(**stats, tag=tag)
    if tag == "constant":
        return result
    if tag == "bucket":
        groups = [[] for _ in range(12)]
        for r, v in zip(rows, weights, strict=True):
            groups[r["obs"]["slot"]].append((r, v))
        base = [q * 16 for q in stats["prior"]]
        result["buckets"] = [prior([r for r, _ in z], [w for _, w in z], base) for z in groups]
        return result
    raw = [features(r, tag) for r in rows]
    center, scale = m.domain.normalize(raw)
    return dict(
        result, center=center, scale=scale, inputs_sha256=sha256(b"".join(map(encode, raw))).hexdigest()
    )


def features(r, tag):
    return r["obs"]["raw"] + (r["memory"] if tag in ("context", "memory") else ())


def normalized(r, meta):
    return m.normalize(features(r, meta["tag"]), meta["center"], meta["scale"])
