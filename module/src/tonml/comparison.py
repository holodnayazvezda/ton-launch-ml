"""Show which observations improved the loss. Do not select a model from a prospective day."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from .core import digest, iso, read, require
from .mark_plan import COST, STAKE
from .update import ID, ROOT, directory
from .verify import lines
from .window_report import metrics, num


def loss(p, y):
    require(y in (0, 1) and 0 <= p <= 1, "Invalid probability or class")
    return -math.log(max(1e-15, p if y else 1 - p))


def paired(triples):
    """Provide both within-class conditional errors and contributions to the paired mean."""
    n = len(triples)
    result = {}
    for key, v in (("positive", 1), ("nonpositive", 0), ("all", None)):
        diffs = [loss(p, y) - loss(q, y) for p, q, y in triples if v is None or y == v]
        total = math.fsum(diffs)
        result[key] = dict(
            n=len(diffs),
            conditional_delta=total / len(diffs) if diffs else None,
            contribution=total / n if n else None,
            improved=sum(d < 0 for d in diffs),
        )
    return result


def detail(rows):
    usable = [r for r in rows if r["covered"] and r["eligible"]]
    result = {}
    for variant in ("quote", "latest", "adaptive", "reserve"):
        name = "reserve_probability" if variant == "reserve" else variant + "_p_positive_mark"
        probabilities = [(r[name], r["positive_mark"]) for r in usable]
        grouped = []
        for a, b in ((0, 0.01), (0.01, 0.05), (0.05, 0.20), (0.20, 1)):
            pairs = [(p, y) for p, y in probabilities if a <= p and (p < b or b == p == 1)]
            grouped.append(dict(low=a, high=b, **metrics(pairs)))
        require(sum(x["n"] for x in grouped) == len(usable), "Missed calibration cells")
        delta = paired([(r[name], r["quote_p_positive_mark"], r["positive_mark"]) for r in usable])
        result[variant] = dict(bins=grouped, difference_from_quote=delta)
    nets = [r["net_impact_nanoton"] for r in usable if r["net_impact_nanoton"] is not None]
    event_counts = {
        k: dict(gain20=sum(5 * v >= den for v in nets), double=sum(v >= den for v in nets))
        for k, den in (("stake", STAKE), ("outlay", STAKE + COST))
    }
    return dict(
        observed=len(rows), scored=len(usable), known_marks=len(nets), counts=event_counts, models=result
    )


def intervals(name):
    require(ID.fullmatch(name), "Invalid archive name")
    return tuple(
        int(datetime.strptime(t, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp())
        for t in name.split("_")
    )


def overlaps(name, cutoff, root=ROOT):
    """Report only possible collisions in this project's archive. No global access guarantee."""
    a, b = intervals(name)
    found = []
    for d in sorted(root.glob("*")):
        if not ID.fullmatch(d.name) or d.name == name or not (d / "late/requests.jsonl").exists():
            continue
        x, y = intervals(d.name)
        if max(x, a) < min(y, b) and any(
            r["start_ns"] < cutoff for r in lines(d / "late/requests.jsonl")
        ):
            found.append(d.name)
    return found


def chronology(name):
    root = directory(name)
    doc = read(root / "commitment.json")
    first = lines(root / "first/requests.jsonl")
    path = root / "late/requests.jsonl"
    later = lines(path) if path.exists() else []
    t = doc["sealed_utc_ns"]
    last = t
    side = root / "distribution/commitment.json"
    if side.exists():
        last = read(side)["saved_ns"]
        require(t <= last, "Secondary comparison before primary commitment")
    updates = root / "learner/commitment.json"
    if updates.exists():
        published = read(updates)["saved_ns"]
        require(published >= last, "Update sequence predates other commitments")
        last = published
    before = max(r["finished_ns"] for r in first)
    after = min((r["start_ns"] for r in later), default=None)
    require(before <= t <= last and (after is None or last <= after), "Forecast stage order failed")
    times = [t / 1e9 - r["activation_utc"] - 60 for r in lines(root / "observations.jsonl")]
    return dict(
        primary_sha256=digest(root / "commitment.json"),
        extra_sha256=digest(side) if side.exists() else None,
        learner_sha256=digest(updates) if updates.exists() else None,
        primary_utc=iso(t // 10**9),
        first_get=len(first),
        late_get=len(later),
        first_to_primary_seconds=(t - before) / 1e9,
        last_seal_to_outcome_seconds=(after - last) / 1e9 if after else None,
        archive_lag_min_s=min(times, default=None),
        archive_lag_max_s=max(times, default=None),
        earlier_local_outcome_overlap=overlaps(name, last),
    )


def details(card, rows):
    names = [s["window"] for s in card["sources"]]
    require(
        set(r["window"] for r in rows) <= set(names) and len(rows) == card["all"]["rows"],
        "Different archive ledger",
    )
    all_rows = detail(rows)
    diff = all_rows["models"]["adaptive"]["difference_from_quote"]["all"]["contribution"]
    target = card["all"]["log_loss_delta"]
    require(
        diff == target or (diff is not None and target is not None and abs(diff - target) < 1e-12),
        "Contribution sum changed",
    )
    return dict(
        note="Paired mean log loss by class. A negative contribution favours the named model. A calendar window is not a real-time test.",
        chronology={n: chronology(n) for n in names},
        all=all_rows,
        periods={n: detail([r for r in rows if r["window"] == n]) for n in names},
    )


def show(info):
    c = info["all"]["models"]["adaptive"]["difference_from_quote"]
    print(
        "Вклад в изменение log loss · плюсы",
        num(c["positive"]["contribution"], 6),
        "· остальные",
        num(c["nonpositive"]["contribution"], 6),
    )
    if any(v["earlier_local_outcome_overlap"] for v in info["chronology"].values()):
        print("Есть пересечение с ранее открытым архивом. Независимость сравнения не подтверждена.")
