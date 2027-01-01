"""Portable verification of paired terminal-distribution scores and regime summaries."""

from __future__ import annotations

import csv
import gzip
import io
import math
import random
from collections import defaultdict
from hashlib import sha256
from statistics import fmean

from . import return_dist as rd
from .core import require, utc

METHODS = ("forest", "half")
EFFECTS = ("score", "brier_unmarked", "crps", "loss_stress", "refusal_stress")
FOLDS = ("2026-07-11", "2026-07-25", "2026-08-15", "2026-09-01", "later", "dec13", "dec24")
FIELDS = (
    *EFFECTS,
    "entry",
    "unmarked",
    "positive",
    "positive_brier",
    "known_n",
    "known_crps",
    "known_mean",
    "known_observed",
    "known_abs_error",
    "known_sq_error",
    "known_coverage90",
    "known_no_support",
    "observed_entry",
    "observed_unmarked",
    "observed_positive",
    "up20",
    "observed_up20",
    "up20_ll",
    "up20_brier",
    *(f"pit_{k}" for k in range(10)),
)
IX = {k: i for i, k in enumerate(FIELDS)}


def describe(values):
    require(len(values) == len(FIELDS) and all(math.isfinite(x) for x in values), "Bad score layout")
    d = dict(zip(FIELDS, values, strict=True))
    require(
        abs(d["score"] - d["crps"] - d["brier_unmarked"]) < 1e-10
        and abs(d["known_n"] + d["observed_unmarked"] - 1) < 1e-10
        and min(d[k] for k in EFFECTS) >= -1e-9
        and 0 <= d["known_n"] <= 1,
        "Missing categories or incoherent two-part score",
    )
    out = {k: v for k, v in d.items() if not k.startswith(("pit_", "known_"))}
    n = d["known_n"]
    q = [d[f"pit_{j}"] / n for j in range(10)] if n else []
    require(not n or abs(math.fsum(q) - 1) < 1e-8, "Conditional histogram lost mass")
    out.update(
        miss=1 - d["entry"],
        observed_miss=1 - d["observed_entry"],
        known=n,
        known_no_support=d["known_no_support"],
        pit=q,
        pit_total_variation=math.fsum(abs(v - 0.1) for v in q) / 2 if q else None,
    )
    for k in (
        "known_crps",
        "known_mean",
        "known_observed",
        "known_abs_error",
        "known_sq_error",
        "known_coverage90",
    ):
        out[k] = d[k] / n if n else None
    out["mean_bias"] = out["known_mean"] - out["known_observed"] if n else None
    return out


def panel(n, values):
    a, b = map(describe, values)
    return dict(
        n=n, forest=a, half=b, delta={k: b[k] - a[k] for k in (*EFFECTS, "up20_ll", "positive_brier")}
    )


def aggregate(rows):
    if not rows:
        return None
    return panel(
        len(rows),
        [[fmean(vals) for vals in zip(*(row[-1][i] for row in rows), strict=True)] for i in range(2)],
    )


def paired(rows, key):
    ix = IX[key]
    blocks = defaultdict(list)
    changes = []
    for _, t, *_, metrics in rows:
        delta = metrics[1][ix] - metrics[0][ix]
        blocks[t // 259200].append(delta)
        changes.append(delta)
    n = len(changes)
    stats = [(len(v), math.fsum(v)) for v in blocks.values()]
    rand = random.Random(281248)
    spread = []
    for _ in range(2000):
        batch = rand.choices(stats, k=len(stats))
        spread.append(math.fsum(v for _, v in batch) / sum(count for count, _ in batch))
    spread.sort()
    result = math.fsum(changes)
    return dict(
        n=n,
        blocks=len(stats),
        delta=result / n,
        q025=spread[49],
        q975=spread[1949],
        without_best=(result - min(changes)) / (n - 1),
        without_worst=(result - max(changes)) / (n - 1),
        without_best_block=max((result - v) / (n - count) for count, v in stats),
        improved=sum(x < 0 for x in changes),
        worse=sum(x > 0 for x in changes),
    )


def check(rows):
    model = rd.surface
    root, seal = model.release()
    payload = gzip.decompress((root / "scores.csv.gz").read_bytes())
    require(sha256(payload).hexdigest() == seal["records"], "Historical predictions changed")
    old = csv.DictReader(io.StringIO(payload.decode()))
    require(len({x[0] for x in rows}) == len(rows) == 9886, "Invalid holdout identity")
    start, pause, resume, end = map(utc, ("2026-06-01", "2026-11-28", "2026-12-13", "2026-12-28"))
    for v, (key, t, period, bps, excluded, n, metrics) in zip(old, rows, strict=True):
        require(
            (start <= t < pause or resume <= t < end)
            and key == v["master_sha256"]
            and int(v["t0"]) == t
            and int(v["cutoff"]) <= t
            and period == v["period"]
            and period in FOLDS
            and 0 <= bps <= 10000
            and int(v["n"]) == n
            and n in (18, 21)
            and abs(float(v["half_excluded"]) - excluded) < 1e-11,
            "Changed release row",
        )
        for method, data in zip(METHODS, metrics, strict=True):
            require(
                len(data) == len(FIELDS)
                and abs(float(v[method + "_up20"]) - data[IX["up20_ll"]]) < 1e-10,
                "Net returns disagree with the +20 event",
            )


def summary(table):
    spec = rd.design()
    require(
        table["plan"] == rd.PLAN
        and table["execution_allowed"] is False
        and tuple(table["columns"]) == FIELDS
        and table["api_checks"] == 21
        and table["up20_max_error"] < 1e-10,
        "Wrong distribution projection",
    )
    rows = table["records"]
    check(rows)
    windows = {name: aggregate([r for r in rows if r[2] == name]) for name in FOLDS}
    regimes = {
        "december": aggregate([r for r in rows if r[2].startswith("dec")]),
        "early": aggregate([r for r in rows if r[2] in FOLDS[:4]]),
        "fee_le100": aggregate([r for r in rows if r[3] <= 100]),
        "fee_gt100": aggregate([r for r in rows if r[3] > 100]),
        "excluded_le1pct": aggregate([r for r in rows if r[4] <= 0.01]),
        "excluded_gt1pct": aggregate([r for r in rows if r[4] > 0.01]),
    }
    groups = {key: panel(n, data) for key, (n, data) in table["groups"].items()}
    report = rd.surface.report()
    total = sum(r[5] for r in rows)
    require(
        groups["visible"]["n"] + groups["over_limit"]["n"]
        == groups["supported"]["n"] + groups["thin"]["n"]
        == sum(groups["cap_" + str(cap)]["n"] for cap in rd.CAPS)
        == total,
        "Dropped cap/amount observations",
    )
    for size in rd.SIZES:
        for cap in rd.CAPS:
            g = groups[f"grid_{size}_{cap}"]
            for method in METHODS:
                ref = report["grid"][method][str(size)][str(cap)]
                require(
                    g["n"] == ref["entry"]["n"]
                    and all(
                        abs(g[method][field] * g["n"] - ref[field]["expected"]) < 1e-7
                        and abs(g[method]["observed_" + field] * g["n"] - ref[field]["positive"]) < 1e-7
                        for field in ("entry", "unmarked", "positive", "up20")
                    ),
                    "Historical price surface disagrees",
                )
    primary = aggregate(rows)
    results = {k: paired(rows, k) for k in EFFECTS}
    require(
        all(abs(primary["delta"][k] - v["delta"]) < 1e-12 for k, v in results.items()),
        "Inconsistent aggregate",
    )
    return dict(
        plan=rd.PLAN,
        surface=spec["pins"]["surface"],
        execution_allowed=False,
        n=len(rows),
        nonanchor_cells=total,
        paired=results,
        primary=primary,
        windows=windows,
        regimes=regimes,
        groups=groups,
        api_checks=table["api_checks"],
        up20_max_error=table["up20_max_error"],
    )
