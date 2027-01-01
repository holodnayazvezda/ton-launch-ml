"""Join model features to disjoint price targets by jetton and activation clock."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

from . import price, rolling_data
from . import scenario_curve as curve
from . import scenario_path as path
from .core import END, TON, encode, require
from .mark_plan import COST, STAKE

PRIMARY = tuple(price.column(TON, p) for p in (20, 50, 100, 300))
BARRIERS = tuple(f"{tag}_{p}" for tag in ("peak", "final") for p in (20, 50, 100, 300))
DETAILS = (
    tuple(price.column(s, p) for s in price.SIZES for p in price.LEVELS)
    + tuple(f"{key}_{p}" for key in ("peak", "final") for p in price.PRICES)
    + tuple("cap_" + str(bp) for bp in price.LIMITS)
)
VERSIONS = {"current": (), "plus_v30": ("v30",), "plus_all": ("v30", "v2", "v1")}


def observation(x, state, history, domain):
    require(
        x["jetton"] == state["jetton"] == history["jetton"]
        and x["t0"] == state["t0"] == history["t0"]
        and x["available"] >= x["t0"] + (END if domain == "v31" else 1800)
        and x["net"] == curve.net(state, STAKE)
        and x["eligible"] == curve.eligible(state, STAKE)
        and x["active"] == state["active"],
        "Inconsistent source, outcome or maturity",
    )
    y = price.targets(state, history)
    require(tuple(y) == DETAILS and y[price.column(STAKE, 0)] == x["win"], "Changed outcome order")
    for p in price.PRICES:
        require(y["peak_" + str(p)] >= y["final_" + str(p)], "Final price above high")
    net = curve.net(state, TON)
    split_y = [
        x["active"],
        y[price.column(STAKE, 0)],
        y[price.column(TON, 0)],
        y[price.column(5 * TON, 0)],
        y[price.column(TON, 20)],
        (-(TON + COST) if net is None else min(net, TON)) / TON,
        y["peak_20"],
        y["final_20"],
        y[price.column(TON, 100)],
    ]
    return dict(x=x, state=state, path=history, domain=domain, y=y, split_y=split_y)


def identity(r):
    return r["x"]["t0"], r["x"]["jetton"]


def load(tag):
    require(tag in VERSIONS, "Invalid training variant")
    base = rolling_data.archive()
    states = {r["jetton"]: r for r in curve.rows()}
    paths = {r["jetton"]: r for r in path.rows()}
    require(len(states) == len(paths) == len(base), "Unequal source populations")
    main = [
        observation(x, states.pop(x["jetton"]), paths.pop(x["jetton"]), "v31")
        for x in base
        if x["eligible"]
    ]
    require(len(states) == len(paths) == 14 and len(main) == 14315, "Unexpected training support")
    classes = VERSIONS[tag]
    if classes:
        from . import legacy_data as old

        seen = {x["jetton"] for x in base}
        for v in classes:
            paths = {r["jetton"]: r for r in old.load_file(v, "paths")}
            for x, s in old.examples([v]):
                require(x["jetton"] not in seen and x["period"] == v, "Historical identity collision")
                seen.add(x["jetton"])
                h = paths.pop(x["jetton"])
                if x["eligible"]:
                    main.append(observation(x, s, h, v))
            require(not paths, "Unpaired legacy labels")
    main.sort(key=identity)
    require(len({identity(r)[1] for r in main}) == len(main), "Duplicate histories")
    return main


def signature(rows):
    """Fingerprint exactly what the learner sees, including labels and all clocks."""
    h = sha256()
    for r in rows:
        h.update(
            encode(
                [
                    identity(r),
                    r["domain"],
                    r["x"]["available"],
                    [r["x"][k] for k in price.FULL],
                    r["split_y"],
                    r["y"],
                    r["state"],
                    r["path"],
                ]
            )
        )
    return h.hexdigest()


def samples(rows, cutoff):
    return [
        r
        for r in rows
        if r["x"]["available"] <= cutoff and r["x"]["t0"] + END <= cutoff and r["x"]["eligible"]
    ]


def validation(rows):
    main = [r["x"] for r in rows if r["domain"] == "v31"]
    table = {r["x"]["jetton"]: r for r in rows if r["domain"] == "v31"}
    seen = set()
    for name, start, test in rolling_data.folds(main):
        held = [table[x["jetton"]] for x in test]
        keys = {x["jetton"] for x in test}
        require(
            len(keys) == len(test) and keys.isdisjoint(seen) and min(r["t0"] for r in test) >= start,
            "Overlapping validation",
        )
        seen.update(keys)
        yield name, start, held
    require(len(seen) == 9886, "Incorrect test population")


def report_fit(rows, cutoff):
    require(
        rows
        and all(identity(a) < identity(b) for a, b in zip(rows, rows[1:]))
        and all(
            x["x"]["eligible"] and x["x"]["t0"] + END <= x["x"]["available"] <= cutoff for x in rows
        ),
        "Wrong historical fit",
    )
    return dict(
        n=len(rows),
        start=identity(rows[0])[0],
        last=identity(rows[-1])[0],
        latest_label=max(r["x"]["available"] for r in rows),
        cutoff=cutoff,
        domains=dict(Counter(r["domain"] for r in rows)),
        keys_sha256=sha256(
            b"".join(encode([*identity(x), x["x"]["available"]]) for x in rows)
        ).hexdigest(),
    )
