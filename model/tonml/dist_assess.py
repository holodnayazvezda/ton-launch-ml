"""Independently join locked distribution estimates to realised marks using only the standard library."""

from __future__ import annotations

import math
from pathlib import Path

from . import dist_data, dist_model
from .core import END, HOME, TON, digest, read, require, save, utc
from .dist_data import BASE, PLAN, PREPARED, TABLE, plan
from .dist_forward import FROZEN
from .dist_model import OUTPUTS, forecast, load, status, validate
from .mark_plan import COST, ORDERS, STAKE
from .mark_runtime import CURRENT, SPLITS, TABLES
from .verify import average_precision, check_fields, lines, number, table
from .window_report import metrics, num

VALUE = "estimated_capped_net_ton"
WATCH = "watch_positive_estimate"
MAIN = "p_positive_mark"
LOSS = "p_loss20_or_unavailable"
BINARY = (MAIN, "p_gain20", "p_double", LOSS, "p_unavailable", "p_activity")
KEYS = (MAIN, LOSS, "p_activity", VALUE)


def assert_locked(folder=BASE):
    directory = Path(folder)
    plan()
    seal = read(directory / "seal.json", FROZEN)
    require(
        seal["plan"] == PLAN
        and digest(Path(__file__).with_name("dist_study.py")) == seal["training_code"],
        "Different distribution fitter",
    )
    for item, sha in seal["files"].items():
        require(sha == digest(directory / item), "Changed distribution artifact " + item)
    meta = read(PREPARED)
    check_fields(
        meta,
        plan=PLAN,
        schema_sha256=digest(Path(dist_data.__file__)),
        build_sha256=digest(Path(__file__).with_name("dist_tables.py")),
    )
    require(meta["files"][TABLE.name] == digest(TABLE), "Changed training states")
    selection = read(directory / "selection.json")
    check_fields(selection, plan=PLAN, scores=digest(directory / "development.jsonl"))
    for name in ("future", "release"):
        doc = read(directory / name / "fit.json")
        check_fields(
            doc,
            plan=PLAN,
            prepared=digest(PREPARED),
            training_table=digest(TABLE),
            selection=digest(directory / "selection.json"),
            variant=selection["winner"],
            fit=digest(Path(__file__).with_name("dist_fit.py")),
            runtime=digest(Path(dist_model.__file__)),
        )
        model, _ = load(directory / name)
        require(model["variant"] == selection["winner"], "Variant changed")
    return selection


def truth(net, active):
    if net is not None:
        require(type(net) is int and net > -STAKE - COST, "Unexpected gross payout")
    require(active in (0, 1) and (active or net is None or net <= 0), "Invalid target")
    # These are observed classes. An unavailable quote is a different outcome from a loss.
    return dict(
        p_positive_mark=int(net is not None and net > 0),
        p_gain20=int(net is not None and net * 5 >= STAKE),
        p_double=int(net is not None and net >= STAKE),
        p_loss20_or_unavailable=int(net is None or net * 5 <= -STAKE),
        p_unavailable=int(net is None),
        p_activity=int(active),
        estimated_capped_net_ton=(-STAKE - COST if net is None else min(net, STAKE)) / TON,
    )


def cash(vals):
    known = [v for v in vals if v is not None]
    unknown = len(vals) - len(known)
    return dict(
        n=len(vals),
        known=len(known),
        unknown=unknown,
        positive=sum(v > 0 for v in known),
        sum_ton=sum(known) / TON if known else None,
        without_best_ton=(sum(known) - max(known)) / TON if len(known) > 1 else None,
        stress_ton=(sum(known) - unknown * (STAKE + COST)) / TON if vals else None,
    )


def statistics(rows, version):
    """Every comparison is on the intersection of eligible, available launch histories."""
    forecasts = [r[version] for r in rows]
    labels = [r["truth"] for r in rows]
    result = {}
    for k in BINARY:
        if not rows or k not in forecasts[0]:
            continue
        result[k] = metrics([(p[k], y[k]) for p, y in zip(forecasts, labels, strict=True)])
        if k in ("p_gain20", "p_double"):
            for name in ("quote_rank", "reserve_momentum"):
                if name in rows[0]:
                    result[k][name + "_ap"] = average_precision([(r[name], r["truth"][k]) for r in rows])
    result["capped_rmse_ton"] = (
        math.sqrt(
            math.fsum((p[VALUE] - y[VALUE]) ** 2 for p, y in zip(forecasts, labels, strict=True))
            / len(rows)
        )
        if rows
        else None
    )
    for gate, accepted in (("watch", {"watch", WATCH}), ("value_gate", {WATCH})):
        selected = [r for r in rows if r[version]["status"] in accepted]
        result[gate] = cash([r["net"] for r in selected])
        result[gate]["gain20"] = sum(r["truth"]["p_gain20"] for r in selected)
        result[gate]["double"] = sum(r["truth"]["p_double"] for r in selected)
        if rows and "strict" in rows[0]:
            result["strict_" + gate] = cash([r["strict"] for r in selected])
    return result


def group(items, key="jetton"):
    out = {r[key]: r for r in items}
    require(len(items) == len(out), "Repeated launch")
    return out


def base(p):
    data = {k: float(p[k]) for k in KEYS if k in p}
    s = status(data)
    require(
        int(p["watch"]) == int(s.startswith("watch")) and int(p["value_gate"]) == int(s == WATCH),
        "Changed comparison filters",
    )
    return dict(**data, status=s)


def tagged(x, y, q, s):
    t = int(x["t0"])
    a = x["jetton"]
    require(
        y["jetton"] == q["jetton"] == a and int(q["t0"]) == int(y["t0"]) == t, "Lost launch identity"
    )
    net = number(y["net_main"])
    obs = truth(net, int(y["active"]))
    require(
        int(y["win"]) == obs[MAIN] and int(y["loss_or_missing"]) == obs[LOSS],
        "Inconsistent outcome class",
    )
    return dict(
        t0=t,
        jetton=a,
        truth=obs,
        net=net,
        strict=s,
        quote=base(q),
        quote_rank=float(q[MAIN]),
        reserve_momentum=float(x["reserve_momentum"]),
    )


def join_pred(raw, row, cutoff):
    check_fields(raw, jetton=row["jetton"], t0=row["t0"], status=status(raw))
    require(raw.get("cutoff", cutoff) == cutoff <= row["t0"], "Premature launch prediction")
    validate([raw[k] for k in OUTPUTS])
    return raw


def eligible(x):
    return not int(x["no_entry"]) and not int(x["graduated_60s"])


def archive(folder, replay=True):
    locked = lines(folder / "archive_predictions.jsonl")
    daily = group(lines(folder / "daily_predictions.jsonl"))
    frozen = load(folder / "release")
    periods = {}
    total = 0
    for name in SPLITS:
        stats = group([r for r in locked if r["period"] == name])
        features = group(table(TABLES / (name + "_features.csv")))
        labels, v2, strict = [
            group(table(CURRENT / (name + "_" + k + ".csv")))
            for k in ("labels", "predictions", "strict")
        ]
        require(
            features.keys() == labels.keys() == v2.keys() == strict.keys(), "Different test universe"
        )
        require(set(stats) == {a for a, x in features.items() if eligible(x)}, "Lost eligible forecasts")
        if name == "dec24":
            require(daily.keys() == stats.keys(), "Latest-day history changed")
        if replay:
            prefixes = lines(TABLES / (name + "_prefixes.jsonl"))
            seen = set()
            for payload in prefixes:
                pred = forecast(payload, *frozen)
                a = pred["jetton"]
                require(a in features and a not in seen, "Unexpected prefix")
                seen.add(a)
                if a in stats:
                    check_fields(pred, **{k: stats[a][k] for k in (*OUTPUTS, "status")})
                else:
                    require(pred["status"] == "unavailable", "Valid score silently dropped")
            require(seen == set(features), "Missing prefix")
        rows = []
        for a, pred in stats.items():
            r = tagged(features[a], labels[a], v2[a], number(strict[a]["strict180"]))
            r["minute"] = join_pred(pred, r, utc("2026-10-01"))
            if name == "dec24":
                r["rolling"] = join_pred(daily[a], r, r["t0"] // 86400 * 86400)
            rows.append(r)
        total += len(rows)
        variants = ("quote", "minute", "rolling") if name == "dec24" else ("quote", "minute")
        periods[name] = dict(
            launches=len(features), scored=len(rows), models={k: statistics(rows, k) for k in variants}
        )
    require(total == len(locked), "Unrecognised period")
    return periods


def development(folder, selection):
    features = group(table(TABLES / "development_features.csv"))
    labels = group(table(TABLES / "development_labels.csv"))
    strict = group(
        [
            r
            for name in ("jun_jul", "aug_nov")
            for r in lines(HOME / "indexed_costs" / (name + ".jsonl"))
        ],
        "account",
    )
    base_scores = group(table(HOME / "walk/release/development_predictions.csv"))
    observed = lines(folder / "development.jsonl")
    variants = ("minute", "augmented")
    prob = {v: group([r for r in observed if r["variant"] == v]) for v in variants}
    cleaned = {a for a in base_scores if eligible(features[a])}
    require(
        all(set(v) == cleaned for v in prob.values()) and len(observed) == len(cleaned) * len(variants),
        "Unequal training folds",
    )
    rows = []
    for a, q in base_scores.items():
        if a not in cleaned:
            continue
        x = features[a]
        t = int(x["t0"])
        (day,) = [start for _, start, end in ORDERS if utc(start) <= t and t + END <= utc(end)]
        r = tagged(x, labels[a], q, strict[a]["net_180"])
        for v in variants:
            p = prob[v][a]
            require(p["period"] == day, "Wrong calendar fold")
            r[v] = join_pred(p, r, utc(day))
        rows.append(r)
    losses = {}
    for v in variants:
        terms = []
        for _, day, _ in ORDERS:
            m = metrics([(r[v][MAIN], r["truth"][MAIN]) for r in rows if r[v]["period"] == day])
            check_fields(selection["periods"][day][v], **m)
            terms.append(m["log_loss"])
        losses[v] = math.fsum(terms) / len(terms)
    check_fields(selection["mean_log_loss"], **losses)
    require(selection["winner"] == min(variants, key=losses.get), "Wrong winning estimator")
    return dict(
        launches=len(base_scores),
        scored=len(rows),
        models={k: statistics(rows, k) for k in ("quote", *variants)},
    )


def build(folder=BASE, *, replay=True):
    folder = Path(folder)
    selection = assert_locked(folder)
    periods = {"development": development(folder, selection)}
    periods.update(archive(folder, replay=replay))
    return dict(
        seal=FROZEN,
        winner=selection["winner"],
        mean_log_loss=selection["mean_log_loss"],
        note="Reused historical data. Same eligible rows for every comparison. Reference v2 fits a separate calibration slice. Daily and minute use more recent labels. Marks are not wallet returns.",
        periods=periods,
    )


def verify(folder=BASE):
    obj = build(folder)
    require(read(folder / "metrics.json") == obj, "Different distribution metrics")
    return obj


def show(obj):
    print("Только первая минута · сценарий покупки на 0,1 TON · удержание 180 с")
    print(
        "Средняя ошибка log loss по четырём проверкам",
        *[f"{k} {v:.6f}" for k, v in obj["mean_log_loss"].items()],
    )
    print(
        "Период        Модель         N    AP(+)     LL(+)    AP ≥20%    AP ≥100%   Фильтры  Сумма TON*"
    )
    for key in ("development", "later", "dec13", "dec24"):
        g = obj["periods"][key]
        for version in ("quote", "minute", "augmented", "rolling"):
            if version not in g["models"]:
                continue
            m = g["models"][version]
            ap = m[MAIN]["ap"]
            print(
                f"{key:12}  {version:10}  {g['scored']:5}  {num(ap):>7}   {num(m[MAIN]['log_loss']):>7}   {num(m.get('p_gain20', {}).get('ap')):>8}   {num(m.get('p_double', {}).get('ap')):>9}   {m['value_gate']['n']:7}  {num(m['value_gate']['sum_ton'], 6):>10}"
            )
    print("* Оба фильтра. Сумма известных расчётных результатов в TON. Результат исполнения неизвестен.")
    print(
        "Периоды повторно использованы. У леса в обучение входят также метки из периода калибровки quote."
    )


if __name__ == "__main__":
    result = build()
    if (BASE / "metrics.json").exists():
        require(read(BASE / "metrics.json") == result, "Cannot overwrite report")
    else:
        save(BASE / "metrics.json", result)
    show(result)
