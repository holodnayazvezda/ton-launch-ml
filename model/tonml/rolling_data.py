"""Reproducible calendars and right-censoring rules. No timestamps from one row inform its features."""

from __future__ import annotations

import math
from collections import Counter
from hashlib import sha256

from .barriers import market_key
from .core import END, digest, encode, iso, read, require, utc
from .mark_plan import COST, ORDERS, STAKE
from .mark_runtime import CURRENT, SPLITS, TABLES
from .market import FULL, market_inputs
from .rolling import DEPTH, INITIAL, PARTS, design
from .verify import number, table

PRICE_DIGEST = "2e8797f16350dc4facf15f4f9bcab8347883faefb674a2710fae01198b97b210"


def record(period, x, net, active, available):
    raw = {col: float(x[col]) for col in FULL}
    t = int(x["t0"])
    known = net is not None
    require(
        all(math.isfinite(a) for a in raw.values())
        and (not known or type(net) is int and net > -STAKE - COST)
        and active in (0, 1)
        and (active or (net or 0) <= 0)
        and type(available) is int,
        "Bad launch row",
    )
    net_scaled = (-STAKE - COST if net is None else min(net, STAKE)) / STAKE
    return dict(
        period=period,
        jetton=x["jetton"],
        t0=t,
        available=max(available, t + END),
        win=int((net or 0) > 0),
        active=active,
        loss_or_missing=int(net is None or net * 5 <= -STAKE),
        net_scaled=net_scaled,
        net=net,
        graduated_60s=int(x["graduated_60s"]),
        eligible=int(not raw["no_entry"] and not int(x["graduated_60s"])),
        **raw,
    )


def archive():
    design()
    inputs = read(TABLES / "index.json")
    prices = read(CURRENT / "metrics.json", PRICE_DIGEST)["label_sha256"]
    rows = []
    for k in ("development", *SPLITS):
        features = TABLES / (k + "_features.csv")
        early = k == "development"
        labels = (TABLES if early else CURRENT) / (k + "_labels.csv")
        require(
            inputs["files"][features.name] == digest(features)
            and digest(labels) == (inputs["files"][labels.name] if early else prices[k]),
            "Changed development or test data",
        )
        for x, y in zip(table(features), table(labels), strict=True):
            r = record(k, x, number(y["net_main"]), int(y["active"]), 0)
            require(
                r["available"] <= INITIAL
                and all(str(r[v]) == y[v] for v in ("jetton", "t0", "win", "loss_or_missing"))
                and r["net_scaled"] == float(y["net_scaled"]),
                "Unmatched availability, address or outcome",
            )
            rows.append(r)
    require(
        len(rows) == 14329 and sum(r["eligible"] for r in rows) == 14315,
        "Unexpected historical coverage",
    )
    return rows


def added(names):
    from .update import directory, observations, stored_model

    keys = sorted(names)
    require(len(set(keys)) == len(keys), "Repeated update window")
    rows = []
    sources = []
    last = INITIAL
    for name in keys:
        src, items = observations(name, model_dir=stored_model(directory(name)))
        require(
            src["ready"] and items and not src["unknown_inputs"] and not src["unknown_outcomes"],
            "Incomplete or empty feedback",
        )
        require(
            src["start"] >= last and src["end"] <= src["available_at"], "Overlapping or premature sample"
        )
        for obs in items:
            require(obs["covered"], "Unverified feedback")
            x = market_inputs(obs["prefix"])
            row = record(name, x, obs["net"], obs["targets"]["active"], src["available_at"])
            require(
                row["win"] == obs["targets"]["win"]
                and row["loss_or_missing"] == obs["targets"]["loss_or_missing"]
                and row["eligible"] == obs["row"]["eligible"],
                "New targets do not agree",
            )
            rows.append(row)
        sources.append(src)
        last = src["end"]
    return rows, sources


def population(names=()):
    extra, sources = added(names)
    raw = archive() + extra
    raw.sort(key=lambda r: (r["t0"], r["jetton"]))
    require(len(raw) == len({r["jetton"] for r in raw}), "Launch reused across two datasets")
    latest = max([INITIAL] + [r["available"] for r in extra])
    return raw, sources, latest


def before(rows, cutoff):
    return [r for r in rows if r["eligible"] and r["t0"] + END <= cutoff and r["available"] <= cutoff]


def folds(rows):
    for _, day, end in ORDERS:
        start = utc(day)
        yield (
            day,
            start,
            [
                r
                for r in rows
                if r["period"] == "development" and start <= r["t0"] and r["available"] <= utc(end)
            ],
        )
    for k, start in zip(SPLITS, ("2026-10-01", "2026-12-13", "2026-12-24"), strict=True):
        yield k, utc(start), [r for r in rows if r["period"] == k]


def segments(fit):
    """Use complete seconds for boundaries. Each historical calibrator is fitted strictly out of time."""
    require(
        len(fit) > DEPTH
        and all(r["eligible"] for r in fit)
        and all((a["t0"], a["jetton"]) < (b["t0"], b["jetton"]) for a, b in zip(fit, fit[1:])),
        "Expected unique, sorted eligible rows",
    )
    starts = sorted({fit[i]["t0"] for i in range(-DEPTH, 0, DEPTH // PARTS)})
    require(len(starts) == PARTS, "Too few distinct seconds for four folds")
    for start, end in zip(starts, [*starts[1:], fit[-1]["t0"] + 1], strict=True):
        earlier = before(fit, start)
        current = [r for r in fit if start <= r["t0"] < end]
        require(
            earlier
            and current
            and max(r["available"] for r in earlier) <= start <= min(r["t0"] for r in current)
            and max(r["t0"] for r in earlier) + END <= start,
            "Future dependence in calibration",
        )
        yield start, earlier, current


def support(rows, cutoff):
    fit = before(rows, cutoff)
    return dict(
        n=len(fit),
        by_curve=dict(Counter(market_key(r) for r in fit)),
        by_source=dict(Counter(r["period"] for r in fit)),
        t0_min=iso(min(r["t0"] for r in fit)),
        t0_max=iso(max(r["t0"] for r in fit)),
        latest_available=max(r["available"] for r in fit),
    )


def keys(fit):
    return b"".join(
        encode(
            dict(
                jetton=r["jetton"],
                t0=r["t0"],
                mature=r["t0"] + END,
                available=r["available"],
                period=r["period"],
                sha256=sha256(encode(r)).hexdigest(),
            )
        )
        for r in fit
    )
