"""One row per TON launch, kept separate from real-time samples and from model fitting."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter

from .adaptive import DOMINANT, HEADS
from .core import TON, digest, encode, iso, put, require
from .mark_plan import COST, STAKE
from .update import config, directory, observations, stored_model
from .verify import average_precision

MODELS = ("quote", "latest", "adaptive")


def metrics(pairs):
    n = len(pairs)
    hits = sum(y for p, y in pairs)
    require(
        all(math.isfinite(p) and 0 <= p <= 1 and y in (0, 1) for p, y in pairs), "Invalid probabilities"
    )
    return dict(
        n=n,
        positive=hits,
        rate=hits / n if n else None,
        ap=average_precision(pairs),
        mean_p=math.fsum(p for p, y in pairs) / n if n else None,
        brier=math.fsum((p - y) ** 2 for p, y in pairs) / n if n else None,
        log_loss=math.fsum(-math.log(max(1e-15, p if y else 1 - p)) for p, y in pairs) / n
        if n
        else None,
    )


def amounts(rows):
    known = [r["net"] for r in rows if r["covered"] and r["net"] is not None]
    unknown = len(rows) - len(known)
    return dict(
        n=len(rows),
        known=len(known),
        unknown=unknown,
        positive=sum(v > 0 for v in known),
        sum_known_ton=sum(known) / TON if known else None,
        without_best_ton=(sum(known) - max(known)) / TON if len(known) > 1 else None,
        stress_ton=(sum(known) - unknown * (STAKE + COST)) / TON if rows else None,
        simultaneous=sum(r["covered"] and (r["exit_tie"] or r["entry_tie"]) for r in rows),
    )


def evaluate(rows):
    usable = [r for r in rows if r["covered"] and r["row"]["eligible"]]
    result = {}
    for key in MODELS:
        part = {}
        for y, p in HEADS.items():
            part[y] = metrics([(r["forecasts"][key][p], r["targets"][y]) for r in usable])
        part["watch"] = amounts([r for r in rows if r["forecasts"][key]["status"].startswith("watch")])
        part["value_gate"] = amounts(
            [r for r in rows if r["forecasts"][key]["status"] == "watch_positive_estimate"]
        )
        result[key] = part
    reserve = metrics([(r["reserve_probability"], r["targets"]["win"]) for r in usable])
    reserve["raw_rank_ap"] = average_precision(
        [(r["reserve_momentum"], r["targets"]["win"]) for r in usable]
    )
    activity = average_precision(
        [(r["forecasts"]["quote"]["p_activity"], r["targets"]["win"]) for r in usable]
    )
    return dict(
        rows=len(rows),
        scored=len(usable),
        missing_outcome=sum(not r["covered"] for r in rows),
        unavailable_at_decision=sum(not r["row"]["eligible"] for r in rows),
        unknown_mark=sum(r["net"] is None for r in usable),
        zero_trades=sum(not r["prefix"]["events"] for r in rows),
        missing_reasons=dict(Counter(r["reason"] for r in usable if r["reason"] is not None)),
        models=result,
        reserve=reserve,
        activity_rank_ap=activity,
        log_loss_delta=result["adaptive"]["win"]["log_loss"] - result["quote"]["win"]["log_loss"]
        if usable
        else None,
    )


def as_record(name, r):
    a = r["row"]
    f = r["forecasts"]["quote"]
    valid = r["covered"]
    detail = dict(
        window=name,
        jetton=a["jetton"],
        decision_utc=f["decision_utc"],
        prefix_sha256=f["prefix_sha256"],
        fee_and_beta_micros=r["group"],
        trades=f["trades"],
        buyers=f["buyers"],
        buy_ton=f["buy_ton"],
        curve_cap_ton=f["curve_cap_ton"],
        eligible=int(a["eligible"]),
        covered=int(valid),
    )
    for k in MODELS:
        forecast = r["forecasts"][k]
        for field in (*HEADS.values(), "estimated_capped_net_ton", "status"):
            detail[k + "_" + field] = forecast[field]
    return dict(
        **detail,
        reserve_momentum=r["reserve_momentum"],
        reserve_probability=r["reserve_probability"],
        active=r["targets"]["active"] if valid else None,
        positive_mark=r["targets"]["win"] if valid else None,
        loss20_or_unavailable=r["targets"]["loss_or_missing"] if valid else None,
        net_impact_nanoton=r.get("net"),
        net_impact_ton=r["net"] / TON if valid and r["net"] is not None else None,
        uncertainty=r.get("reason") if valid else "unverified_history",
        entry_same_second=r.get("entry_tie"),
        exit_same_second=r.get("exit_tie"),
        execution_allowed=False,
    )


def csv_bytes(records):
    output = io.StringIO(newline="")
    if records:
        writer = csv.DictWriter(output, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return output.getvalue().encode()


def report(names, *, pinned=False):
    """Output is conditional on complete input/outcome coverage and index visibility."""
    keys = sorted(names)
    registered = config()
    require(keys and len(keys) == len(set(keys)), "Empty or repeated windows")
    if pinned:
        require(keys == registered["windows"], "All three prospective windows are required")
    sources = []
    all_rows = []
    ledger = []
    separate = {}
    identifiers = set()
    for name in keys:
        src, rows = observations(name, model_dir=stored_model(directory(name)))
        if sources:
            require(sources[-1]["end"] <= src["start"], "Overlapping measurement windows")
            require(sources[-1]["versions"] == src["versions"], "Cannot pool different model versions")
        if name in registered["windows"] or name == registered["pilot"]:
            require(src["versions"] == registered["forecast_version"], "Changed frozen models")
        for r in rows:
            addr = r["row"]["jetton"]
            require(addr not in identifiers, "Repeated master address")
            identifiers.add(addr)
            ledger.append(as_record(name, r))
        all_rows.extend(rows)
        sources.append(src)
        separate[name] = evaluate(rows)
    complete = not any(s["unknown_inputs"] or s["unknown_outcomes"] for s in sources)
    return dict(
        method="Archived first minutes, fixed price scenario with no wallet settlement. One day cannot establish profitability.",
        sources=sources,
        first_utc=iso(sources[0]["start"]),
        end_exclusive=iso(sources[-1]["end"]),
        deployments=sum(s["deployments"] for s in sources),
        complete=complete,
        registered_all=bool(pinned),
        versions=sources[0]["versions"],
        periods=separate,
        all=evaluate(all_rows),
        dominant=evaluate([r for r in all_rows if r["group"] == DOMINANT]),
    ), ledger


def write_report(folder, summary, rows, *, verify_only=False):
    folder = folder.resolve()
    data = csv_bytes(rows)
    for name, raw in (("scores.csv", data), ("report.json", encode(summary, pretty=True))):
        path = folder / name
        require(not path.is_symlink(), "Redirected report")
        if verify_only or path.exists():
            require(path.read_bytes() == raw, "Different " + name)
        else:
            put(path, raw)
    return digest(folder / "scores.csv")


def num(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}"


def show(result):
    main = result["all"]
    print(result["first_utc"], "→", result["end_exclusive"], "· историческая проверка, без ордеров")
    print(
        "Контракты",
        result["deployments"],
        "· первые минуты",
        main["rows"],
        "· доступные прогнозы с проверкой",
        main["scored"],
        "· не удалось проверить",
        main["missing_outcome"],
        "· без котировки",
        main["unknown_mark"],
    )
    if not result["complete"]:
        print("Неполная выборка. Пропущенные истории остаются без меток.")
    if not main["scored"]:
        print("Пока нет проверенных прогнозов.")
        return
    print("Положительных оценок", main["models"]["quote"]["win"]["positive"])
    print("Модель          AP   log loss    Brier   Наблюдать  Два фильтра  Сумма TON*")
    for k, m in main["models"].items():
        x = m["win"]
        print(
            f"{k:11} {num(x['ap']):>6}    {num(x['log_loss']):>6}   {num(x['brier']):>6}   "
            f"{m['watch']['n']:9}  {m['value_gate']['n']:10}  {num(m['value_gate']['sum_known_ton'], 6):>10}"
        )
    r = main["reserve"]
    print(f"Цена        {num(r['raw_rank_ap']):>6}    {num(r['log_loss']):>6}   {num(r['brier']):>6}")
    print(
        "AP активности",
        num(main["activity_rank_ap"]),
        "· изменение log loss после поправки",
        num(main["log_loss_delta"], 6),
    )
    print(
        "* Сумма известных котировок после двух фильтров. Внеблокчейн задержка и фактическое исполнение неизвестны."
    )
