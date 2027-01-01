"""Audit predeclared self-impact forecasts from the frozen fits, one observation per launch."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
import random
from array import array
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from . import impact as m
from . import impact_data as d
from .core import TON, digest, encode, put, read, require, save
from .inference import decode
from .ladder_check import compare
from .mixture_data import NAMES as PERIODS
from .price_assess import unzip
from .window_report import metrics

SCORED = tuple(i for i in range(m.D) if i % m.N < 6)
REFERENCE = m.SIZES.index(TON)
NOT_ANCHOR = tuple(i for i in range(len(m.SIZES)) if i != REFERENCE)
TAGS = m.TAGS


def anchors():
    root, meta = m.base.release()
    payload = unzip(root / "scores.csv.gz", 20_000_000)
    require(sha256(payload).hexdigest() == meta["scores"], "Different anchor file")
    yield from csv.DictReader(io.StringIO(payload.decode()))


def error(y, p, keys):
    ll = ms = 0.0
    for i in keys:
        v, q = y[i], p[i]
        ll -= math.log(max(1.0e-15, q if v else 1 - q))
        ms += (q - v) ** 2
    return ll / len(keys), ms / len(keys)


def score_one(r, period, cutoff, actual, old):
    require(
        period == old["period"]
        and r["t0"] == int(old["t0"])
        and int(old["cutoff"]) == cutoff
        and cutoff <= r["t0"]
        and int(old["label"]) == r["label"],
        "Earlier anchor mismatch",
    )
    oldq = tuple(float(old["hybrid_" + name]) for name in m.NAMES)
    items = []
    for j, z in enumerate(m.SIZES):
        code = r["codes"][j]
        if code is None:
            require(actual[j] is None, "Imputed unavailable size")
            items.append(None)
            continue
        q = {t: array("d", actual[j][t]) for t in TAGS}
        y = m.targets(code)
        items.append(dict(code=code, y=y, group=r["x"]["offers"][j]["group"], **q))
    include = [i for i in NOT_ANCHOR if items[i] is not None]
    require(include, "No historical forecast")
    ll = {}
    for t in TAGS:
        errors = [error(items[j]["y"], items[j][t], SCORED) for j in include]
        ll[t] = tuple(fmean(v) for v in zip(*errors, strict=True))
    a = items[REFERENCE]
    old = error(a["y"][m.N : 2 * m.N], oldq, range(6))
    new = error(a["y"][m.N : 2 * m.N], a["joint"][m.N : 2 * m.N], range(6))
    return dict(
        period=period,
        t0=r["t0"],
        key=sha256(r["jetton"].encode()).hexdigest(),
        cutoff=cutoff,
        cases=len(include) * 3,
        items=items,
        errors=ll,
        anchor=dict(old=old, new=new),
        old=oldq,
    )


def replay(root, *, leaves=False, gradients=False):
    data = d.load()
    old = anchors()
    rows = []
    fits = {}
    for tag, cutoff, train, test in d.folds(data):
        path = (root / "model.json.gz") if tag == "final" else root / "fits" / (tag + ".json.gz")
        raw = unzip(path, m.MAX_BYTES)
        model = m.validate(decode(raw))
        stats, w = d.batch(train, cutoff)
        compare({k: v for k, v in model.items() if k not in ("logit", "forest")}, stats)
        metadata = []
        for j, h in enumerate(model["logit"]):
            expected, x, v, b, labels, prior = d.linear_sample(train, w, j)
            compare({k: h[k] for k in expected}, expected)
            require(h["samples"] == len(labels), "Wrong logit sample")
            if gradients:
                from .impact_objective import check

                check(h, x, v, b, labels, prior)
            metadata.append({k: h[k] for k in ("gap", "loss", "steps", "samples")})
        if leaves:
            vec = [m.base.f32(r["x"]["split"]) for r in train]
            for i, tree in enumerate(model["forest"]):
                d.check_tree(tree, vec, train, w, i)
        cache = {}
        for r in test:
            prior = next(old)
            require(int(prior["ordinal"]) == len(rows), "Reordered reference")
            rows.append(score_one(r, tag, cutoff, m.rates(r["x"], model, cache=cache), prior))
        fits[tag] = dict(
            n=len(train),
            held=len(test),
            latest=stats["latest"],
            cutoff=cutoff,
            heads=metadata,
            sha256=sha256(raw).hexdigest(),
            inputs=stats["inputs"],
        )
        print("Checked conditional responses", tag, len(test), flush=True)
        del cache, model, raw
    require(
        len(rows) == len(set(r["key"] for r in rows)) == 9886
        and next(old, None) is None
        and sum(r["cases"] for r in rows) == 9886 * 21 - 3
        and [(r["t0"], r["period"]) for r in rows] == sorted((r["t0"], r["period"]) for r in rows),
        "Wrong historical evaluation",
    )
    return rows, fits


def interval(changes):
    grouped = defaultdict(list)
    for t, v in changes:
        grouped[t // 259200].append(v)
    blocks = [(len(v), math.fsum(v)) for v in grouped.values()]
    n = sum(cnt for cnt, _ in blocks)
    require(n > 0, "Empty evaluation")
    rng = random.Random(28122026)
    distribution = []
    for _ in range(2000):
        sample = rng.choices(blocks, k=len(blocks))
        distribution.append(math.fsum(x for _, x in sample) / sum(k for k, _ in sample))
    distribution.sort()
    return dict(
        n=n,
        groups=len(blocks),
        delta=math.fsum(x for _, x in blocks) / n,
        q025=distribution[49],
        q975=distribution[1949],
    )


def pairs(rows, *, key="errors", names=TAGS):
    return {
        t: dict(
            n=len(rows),
            log_loss=fmean(r[key][t][0] for r in rows),
            brier=fmean(r[key][t][1] for r in rows),
        )
        for t in names
    }


def event(pairs, days):
    stat = metrics(pairs)
    count = Counter(d for d, (_, y) in zip(days, pairs, strict=True) if y)
    e = math.fsum(p for p, _ in pairs)
    return dict(
        **stat,
        expected=e,
        days=len(count),
        most_in_one_day=max(count.values(), default=0),
        zero_positive=sum(y and p == 0 for p, y in pairs),
        certain_negative=sum((not y) and p == 1 for p, y in pairs),
    )


def calibration(pairs):
    edges = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0001)
    groups = defaultdict(list)
    for p, y in pairs:
        k = next(i for i, v in enumerate(edges) if p < v)
        groups[k].append((p, y))
    return [
        dict(
            from_p=edges[i - 1] if i > 0 else 0.0,
            to_p=min(1.0, edges[i]),
            n=len(values),
            expected=math.fsum(p for p, y in values),
            positive=sum(y for p, y in values),
        )
        for i, values in sorted(groups.items())
    ]


def single(rows, j, l):
    examples = [(r["t0"] // 86400, r["items"][j]) for r in rows if r["items"][j] is not None]
    days = [t for t, q in examples]
    outcomes = [q for _, q in examples]
    s = l * m.N
    result = {}
    for tag in TAGS:
        scores = {}
        for i, k in enumerate(m.NAMES, s):
            obs = [(q[tag][i], q["y"][i]) for q in outcomes]
            scores[k] = event(obs, days)
            if tag == "joint":
                scores[k]["calibration"] = calibration(obs)
        result[tag] = dict(
            n=len(outcomes),
            log_loss=fmean(scores[k]["log_loss"] for k in m.NAMES[:6]),
            brier=fmean(scores[k]["brier"] for k in m.NAMES[:6]),
            events=scores,
        )
    blocked = [q for q in outcomes if q["group"] // 4 > l]
    require(all(q["y"][s + 6] or q["y"][s + 7] for q in blocked), "Blocked historical event")
    result["blocked"] = dict(
        n=len(blocked),
        unknown=sum(q["y"][s + 6] for q in blocked),
        predicted=math.fsum(q["joint"][s + 6] for q in blocked),
    )
    return result


def support(rows, events):
    out = {}
    for key, index in events.items():
        by_day = Counter()
        cells = 0
        for r in rows:
            n = sum(q["y"][i] for q in r["items"] if q is not None for i in range(index, m.D, m.N))
            if n:
                by_day[r["t0"] // 86400] += 1
                cells += n
        out[key] = dict(
            cells=cells,
            launches=sum(by_day.values()),
            days=len(by_day),
            max_per_day=max(by_day.values(), default=0),
        )
    return out


def assess(rows, fits):
    grouped = {p: [r for r in rows if r["period"] == p] for p in PERIODS}
    early = [r for p in PERIODS[:4] for r in grouped[p]]
    dec = [r for r in rows if r["period"].startswith("dec")]
    require(len(dec) == 1022 and len(early) == 7649, "Wrong December or early population")
    periods = {p: pairs(z) for p, z in grouped.items()}
    for p, z in (("early", early), ("december", dec), ("all", rows)):
        periods[p] = pairs(z)
    primary = interval((r["t0"], r["errors"]["joint"][0] - r["errors"]["bucket"][0]) for r in rows)
    anchor = interval((r["t0"], r["anchor"]["new"][0] - r["anchor"]["old"][0]) for r in rows)
    anchors = {
        k: pairs(v, key="anchor", names=("old", "new"))
        for k, v in (("all", rows), ("december", dec), *grouped.items())
    }
    details = {}
    by_amount = {}
    for j, z in enumerate(m.SIZES):
        amount = {}
        for l, b in enumerate(m.CAPS):
            amount[str(b)] = single(rows, j, l)
        details[str(z)] = amount
        by_amount[str(z)] = {t: fmean(cell[t]["log_loss"] for cell in amount.values()) for t in TAGS}

    def better(k):
        return periods[k]["joint"]["log_loss"] < periods[k]["bucket"]["log_loss"]

    gates = dict(
        negative_upper=primary["q975"] < 0,
        early=sum(better(k) for k in PERIODS[:4]) >= 3,
        periods=sum(better(k) for k in PERIODS) >= 5,
        autumn=better("later"),
        december=better("december"),
        brier=periods["all"]["joint"]["brier"] < periods["all"]["bucket"]["brier"],
        all_sizes=all(
            by_amount[str(z)]["joint"] < by_amount[str(z)]["bucket"] for z in m.SIZES if z != TON
        ),
    )
    # Conditional rate diagnostics include all unresolved branches at every size.
    subsets = {
        k: support(v, dict(zip(m.NAMES, range(m.N), strict=True)))
        for k, v in (("all", rows), ("december", dec), *grouped.items())
    }
    return dict(
        plan=m.PLAN,
        execution_allowed=False,
        primary=primary,
        summary=periods,
        by_amount=by_amount,
        anchor=anchor,
        anchors=anchors,
        by_cell=details,
        distinct=subsets,
        conditions=gates,
        passed=all(gates.values()),
        fits=fits,
        anchor_december=single(dec, REFERENCE, 1),
        n=len(rows),
        cells=sum(r["cases"] + 3 for r in rows),
        period_wins=sum(better(p) for p in PERIODS),
    )


def table(rows):
    f = io.StringIO(newline="")
    o = csv.writer(f, lineterminator="\n")
    o.writerow(
        [
            "period",
            "master_sha256",
            "t0",
            "cutoff",
            "non_anchor_cells",
            *(t + "_loss" for t in TAGS),
            "legacy_anchor_loss",
            "anchor_loss",
            "full_forecast_sha256",
        ]
    )
    for r in rows:
        digest_all = sha256(
            encode(
                [
                    None if x is None else [x["group"], x["code"], *[list(x[t]) for t in TAGS]]
                    for x in r["items"]
                ]
            )
        ).hexdigest()
        o.writerow(
            [
                r["period"],
                r["key"],
                r["t0"],
                r["cutoff"],
                r["cases"],
                *(r["errors"][t][0] for t in TAGS),
                r["anchor"]["old"][0],
                r["anchor"]["new"][0],
                digest_all,
            ]
        )
    return f.getvalue().encode()


def deliver(root=m.BASE, *, build=False, leaves=False, gradients=False):
    root = Path(root).resolve()
    if build:
        require(
            not (root / "seal.json").exists() and (root != m.BASE or not m.SEAL),
            "Existing impact publication",
        )
    else:
        m.release(root)
    rows, fits = replay(root, leaves=leaves, gradients=gradients)
    doc = assess(rows, fits)
    raw = table(rows)
    meta = dict(
        plan=m.PLAN,
        execution_allowed=False,
        candidate="joint",
        passed=doc["passed"],
        report=sha256(encode(doc, pretty=True)).hexdigest(),
        scores=sha256(raw).hexdigest(),
        file=digest(root / "model.json.gz"),
        model=fits["final"]["sha256"],
    )
    if build:
        save(root / "report.json", doc)
        put(root / "scores.csv.gz", gzip.compress(raw, compresslevel=5, mtime=0))
        save(root / "seal.json", meta)
    compare(read(root / "seal.json", m.SEAL if root == m.BASE else None), meta)
    compare(read(root / "report.json", meta["report"]), doc)
    require(unzip(root / "scores.csv.gz", 6_000_000) == raw, "Changed conditional forecasts")
    return doc


def show(doc):
    print("Только TON · интервалы сценариев реакции на заявку · без торговли")
    print("Ошибка вероятностей по 7 суммам вне опорной и 3 ценам. Ниже лучше.")
    print("Период           N    Группы    Логит  Деревья   Вместе")
    for p in (*PERIODS, "december", "all"):
        q = doc["summary"][p]
        print(f"{p:<12}{q['joint']['n']:6}", *(f"{q[t]['log_loss']:8.5f}" for t in TAGS))
    for k in ("primary", "anchor"):
        z = doc[k]
        print(k, f"Δ {z['delta']:+.6f}  95% [{z['q025']:+.6f}, {z['q975']:+.6f}]")
    print("Критерии", doc["conditions"])
    print("Разные запуски с нижней границей от +20%", doc["distinct"]["all"]["up20_low"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_mutually_exclusive_group()
    cmd.add_argument("--build", action="store_true")
    cmd.add_argument("--verify", action="store_true")
    p.add_argument("--leaves", action="store_true")
    p.add_argument("--gradients", action="store_true")
    p.add_argument("--out", type=Path, default=m.BASE)
    a = p.parse_args()
    rpt = (
        deliver(a.out, build=a.build, leaves=a.leaves, gradients=a.gradients)
        if a.verify or a.leaves or a.gradients or a.build
        else m.report(a.out)
    )
    show(rpt)


if __name__ == "__main__":
    main()
