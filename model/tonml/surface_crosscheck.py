"""Independent historical unit checks for the TON price/amount forecast. Read-only and offline."""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import random
from collections import Counter, defaultdict
from hashlib import sha256
from statistics import fmean

from . import surface as m
from .core import END, TON, digest, read, require, utc

FOLDS = ("2026-07-11", "2026-07-25", "2026-08-15", "2026-09-01", "later", "dec13", "dec24")
METHODS = ("forest", "half")
EVENTS = ("entry", "unmarked", "loss20", "positive", "up20", "up50", "up100", "up300")


def observed(state, principal):
    """Exact static mark via explicit entry and added balances, no project(), net() or price targets."""
    p = state["parameters"]
    d = 10000 + p["base_fee_bps"]
    credit = principal * 10000 // d
    x = p["alpha"] - state["s60"]
    y = p["beta"] + state["r60"]

    def units(age):
        s, r = state["s" + age], state["r" + age]
        u = (p["alpha"] - s) * credit // (p["beta"] + r + credit)
        return u if s + u < p["on_sell_supply"] and r + credit < p["raising_funds"] else 0

    if state["graduated_60s"] or not units("60"):
        return None
    if state["reason_before"] or not (quantity := units("65")):
        return 3, None
    band = sum(principal * x * 10000 > quantity * y * (10000 + b) for b in m.CAPS)
    if (
        state["reason_during"]
        or state["peak_supply"] + quantity >= p["on_sell_supply"]
        or state["peak_raised"] + credit >= p["raising_funds"]
    ):
        return band, None
    supply = state["s245"] + quantity
    capital = state["r245"] + credit
    gross = quantity * (p["beta"] + capital) // (p["alpha"] - supply + quantity)
    received = gross * 10000 // d
    return band, (received - principal - m.COST if 0 < received and gross <= capital else None)


def indicators(label, amount, cap_index):
    band, pnl = label
    if band > cap_index:
        return (0,) * 8
    if pnl is None:
        return (1, 1, 0, 0, 0, 0, 0, 0)
    return (
        1,
        0,
        int(5 * pnl <= -amount),
        int(pnl > 0),
        *(int(pnl * 100 >= q * amount) for q in (20, 50, 100, 300)),
    )


def unpack(cube, q):
    """Reconstruct the pooled measure by conditioning on each of 16 cells individually."""
    groups = defaultdict(list)
    for packed, power, _ in cube:
        codes = tuple((packed >> shift) & 31 for shift in range(0, 40, 5))
        require(
            all(a // 8 <= b // 8 for a, b in zip(codes, codes[1:])), "Larger size improves entry band"
        )
        side, outcome = divmod(codes[3], 8)
        groups[outcome + 8 * (side > 1)].append((codes, power))
    supported = math.fsum(q[k] for k in groups)
    masses = {k: math.fsum(w for _, w in rows) for k, rows in groups.items()}
    total = math.fsum(masses.values())
    require(total > 0 and supported > 0, "No support")
    hist = [[[0.0] * 32 for _ in m.SIZES] for _ in METHODS]
    for k, items in groups.items():
        for codes, w in items:
            old = w / total
            new = (old + (q[k] / supported) * (w / masses[k])) / 2
            for i, z in enumerate(codes):
                hist[0][i][z] += old
                hist[1][i][z] += new
    require(all(abs(math.fsum(row) - 1) < 1e-10 for method in hist for row in method), "Mass loss")
    return hist, 1 - supported


def risks(hist, limit):
    levels = [sum(hist[x : (limit + 1) * 8 : 8]) for x in range(8)]
    return (sum(levels), levels[0], levels[1], *(sum(levels[i:]) for i in range(3, 8)))


def neglog(p, hit):
    return -math.log(min(1 - 1e-12, max(1e-12, p if hit else (1 - p))))


def audit():
    from . import scenario_curve as c

    report = m.report()
    _, seal = m.release()
    require(seal["fit"] == m.FIT, "Different trajectory table")
    fit = read(m.BASE / "fit.json", m.FIT)
    net, meta = m.risk.release()

    def table(path, pin):
        body = gzip.decompress(path.read_bytes())
        require(sha256(body).hexdigest() == pin, "Changed historical predictions")
        return csv.DictReader(io.StringIO(body.decode()))

    neural = table(net / "scores.csv.gz", meta["table"])
    original = table(m.BASE / "scores.csv.gz", seal["records"])
    states = {s["jetton"]: s for s in c.rows()}
    by_day = defaultdict(list)
    pts = defaultdict(list)
    pooled = defaultdict(list)
    consumed = set()
    counts = Counter()
    max_error = 0.0
    for name in FOLDS:
        info = fit["folds"][name]
        require(info["last"] + END <= info["latest_label"] <= info["cutoff"], "Future label")
        path = m.BASE / "tapes" / (name + ".jsonl.gz")
        require(digest(path) == info["compressed_sha256"], "Modified dated tape")
        with gzip.open(path, "rb") as stream:
            for line in stream:
                key, t, cube = json.loads(line)
                row, score = next(original), next(neural)
                h = sha256(key.encode()).hexdigest()
                state = states[key]
                require(
                    key not in consumed
                    and int(row["ordinal"]) == int(score["ordinal"]) == len(consumed)
                    and row["master_sha256"] == score["master_sha256"] == h
                    and row["period"] == score["period"] == name
                    and t == state["t0"] == int(row["t0"]) == int(score["t0"])
                    and int(row["cutoff"])
                    == int(score["cutoff"])
                    == info["cutoff"]
                    <= int(score["prior_cut"])
                    <= t
                    and (
                        utc("2026-06-01") <= t < utc("2026-11-28")
                        or utc("2026-12-13") <= t < utc("2026-12-28")
                    ),
                    "Misaligned holdout",
                )
                consumed.add(key)
                counts["trajectories"] += len(cube)
                counts[name] += 1
                q = [
                    float(score[f"{side}_{event}"])
                    for side in ("accepted", "missed")
                    for event in m.j.NAMES
                ]
                tables, missing = unpack(cube, q)
                require(
                    abs(missing - float(row["half_excluded"])) < 1e-12,
                    "Incorrect unsupported probability",
                )
                loss = [[0.0] * 8, [0.0] * 8]
                count = 0
                for a, size in enumerate(m.SIZES):
                    realized = observed(state, size)
                    if realized is None:
                        counts["unavailable"] += 1
                        continue
                    for b, limit in enumerate(m.CAPS):
                        observed_events = indicators(realized, size, b)
                        if size != TON:
                            count += 1
                        for z, tag in enumerate(METHODS):
                            estimates = risks(tables[z][a], b)
                            if size != TON:
                                for j, (p, hit) in enumerate(
                                    zip(estimates, observed_events, strict=True)
                                ):
                                    loss[z][j] += neglog(p, hit)
                            pts[tag, size, limit].append((estimates[4], observed_events[4]))
                            counts[tag + "_zero_up300"] += int(observed_events[7] and estimates[7] == 0)
                            counts[tag + "_one_miss"] += int(
                                not observed_events[0] and estimates[0] >= 1
                            )
                require(count == int(row["n"]), "Different non-anchor denominator")
                for z, tag in enumerate(METHODS):
                    for j, k in enumerate(EVENTS):
                        err = abs(loss[z][j] / count - float(row[tag + "_" + k]))
                        max_error = max(max_error, err)
                    pooled[tag].append(loss[z][4] / count)
                by_day[t // 259200].append((loss[1][4] - loss[0][4]) / count)
        require(counts[name] == info["test"], "Different assessed population")
    require(
        len(consumed) == 9886 and next(original, None) is None and next(neural, None) is None,
        "Extra observations",
    )
    require(max_error < 1e-9, "Launch-level losses changed")
    for (tag, size, limit), pairs in pts.items():
        ref = report["grid"][tag][str(size)][str(limit)]["up20"]
        require(
            sum(y for _, y in pairs) == ref["positive"]
            and len(pairs) == ref["n"]
            and abs(fmean((p - y) ** 2 for p, y in pairs) - ref["brier"]) < 1e-12
            and abs(fmean(neglog(p, y) for p, y in pairs) - ref["log_loss"]) < 1e-12,
            "Grid audit mismatch",
        )
    groups = [(len(v), math.fsum(v)) for v in by_day.values()]
    rand = random.Random(281248)
    spread = []
    for _ in range(2000):
        batch = rand.choices(groups, k=len(groups))
        spread.append(math.fsum(x for _, x in batch) / sum(n for n, _ in batch))
    spread.sort()
    measured = {tag: fmean(x) for tag, x in pooled.items()}
    summary = dict(delta=measured["half"] - measured["forest"], q025=spread[49], q975=spread[1949])
    require(
        all(abs(v - report["paired"]["half"][k]) < 1e-12 for k, v in summary.items()),
        "Different uncertainty",
    )
    return dict(n=len(consumed), max_error=max_error, counts=dict(counts), paired=summary, loss=measured)


def api():
    """Rebuild the seven historical forests and compare individual queries to the held predictions."""
    from threadpoolctl import threadpool_limits

    from . import earliness_data as e
    from . import offer_data as src
    from . import offer_fit as of
    from . import surface_data as sd
    from .market import FULL, market_features

    raw = e.minutes()
    rows, control = src.load()
    expected = {r["x"]["jetton"]: r["x"] for r in rows}
    matches = 0
    for v in raw:
        if v["jetton"] not in expected:
            continue
        l, t = e.restore(v, 60)
        require(all(0 <= item["age_seconds"] < 60 for item in t), "prefix")
        x = market_features(l, t)
        y = expected[v["jetton"]]
        require(all(x[k] == y[k] for k in FULL), "Different input columns")
        matches += 1
    require(matches == 14315, "Missing restored feature rows")
    del raw, expected
    meta = read(m.BASE / "fit.json", m.FIT)
    recipe = m.j.o.p.design()["training"]
    scores = sd.frozen("risk")
    cases = 0
    max_error = 0
    max_support_error = 0
    with threadpool_limits(limits=1):
        for name, cutoff, test in src.ds.validation(rows):
            train = src.ds.samples(rows, cutoff)
            require(
                max(r["x"]["available"] for r in train) <= cutoff <= min(r["x"]["t0"] for r in test),
                "Leakage",
            )
            info = meta["folds"][name]
            trees, pin = of.train("current", train, recipe, info["trees"])
            model = dict(
                trees=trees, support=[v["atom"] for v in train], pseudo=recipe["prior_equivalent_cases"]
            )
            for idx, (trial, (key, t0, joint)) in enumerate(
                zip(test, sd.compressed(m.BASE, info, name), strict=True)
            ):
                row = next(scores)
                if idx not in (0, len(test) // 2, len(test) - 1):
                    continue
                require(key == trial["x"]["jetton"] and int(row["t0"]) == t0, "Mismatched shot")
                q = sd.hist(row)
                w, near, missing = m.weights(model, trial["x"], trial["minute"], q)
                mass = [0.0] * 16
                for code, v, sq in joint:
                    cell = (code >> 15) & 31
                    pos = cell % 8 + (8 if cell >= 16 else 0)
                    mass[pos] += v
                covered = sum(q[k] for k, x in enumerate(mass) if x > 0)
                require(abs(missing + covered - 1) < 1e-10, "unavailable")
                for k, b in enumerate(m.SIZES):
                    obs = m.quote(trial["minute"], b, m.LIMITS, model["support"], w, near)
                    if not obs["eligible"]:
                        continue
                    for j, limit in enumerate(obs["limits"]):
                        cells = [0.0] * 8
                        sq_mass = 0
                        for code, v, sq in joint:
                            c = (code >> (5 * k)) & 31
                            if c // 8 > j:
                                continue
                            a = (code >> 15) & 31
                            pos = a % 8 + (8 if a >= 16 else 0)
                            shift = 0.5 / sum(mass) + 0.5 * q[pos] / covered / mass[pos]
                            cells[c % 8] += v * shift
                            sq_mass += sq * shift**2
                        effective = sum(cells) ** 2 / sq_mass if sq_mass else 0
                        max_support_error = max(
                            max_support_error, abs(effective - limit["support"]["effective"])
                        )
                        p = dict(
                            entry=sum(cells),
                            unmarked=cells[0],
                            loss20=cells[1],
                            adverse=sum(cells[:2]),
                            positive=sum(cells[3:]),
                            up20=sum(cells[4:]),
                            up50=sum(cells[5:]),
                            up100=sum(cells[6:]),
                            up300=cells[7],
                        )
                        max_error = max(max_error, max(abs(y - limit["joint"][x]) for x, y in p.items()))
                        if p["entry"] > 0:
                            max_error = max(
                                max_error,
                                max(
                                    abs(y / p["entry"] - limit["given"][x])
                                    for x, y in p.items()
                                    if x != "entry"
                                ),
                            )
                cases += 1
    require(
        cases == 21 and max_error < 1e-10 and max_support_error < 1e-8, "Archived API and weights differ"
    )
    return dict(
        inputs=matches,
        columns=len(FULL),
        cases=cases,
        probability_error=max_error,
        ess_error=max_support_error,
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--api",
        action="store_true",
        help="Rebuild dated estimators with the offline training dependencies",
    )
    args = cli.parse_args()
    result = audit()
    if args.api:
        result["api"] = api()
    print(json.dumps(result, sort_keys=True, indent=2))
