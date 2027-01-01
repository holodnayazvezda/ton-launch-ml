"""Report ordinary and refitted forecasts per launch. No scenario changes when cost or outcome is missing."""

from __future__ import annotations

import math

from .comparison import paired
from .core import OBSERVE, TON, iso, require
from .dist_assess import cash
from .mark_plan import ALERT, COST, STAKE
from .rolling import OUTPUTS
from .window_report import metrics, num


def scored(r, p, q):
    """Match probability estimates by jetton master and time, including abstentions."""
    present = r["eligible"]
    seen = r["covered"]
    require(
        r["jetton"] == p["jetton"] == q["jetton"] and r["t0"] == int(p["t0"]) == int(q["t0"]),
        "Unmatched rolling inputs",
    )
    d = dict(
        period=r["period"],
        jetton=r["jetton"],
        decision=iso(r["t0"] + OBSERVE),
        eligible=int(present),
        covered=int(seen),
        activation_utc=r["t0"],
        model_sha256=p["model_sha256"],
        baseline_sha256=q.get("model_sha256"),
        win=r["win"] if seen else None,
        activity=r["active"] if seen else None,
        loss=r["loss_or_missing"] if seen else None,
        net=r.get("net"),
        strict=r.get("strict"),
        execution_allowed=False,
    )
    for k, obj in (("rolling", p), ("quote", q)):
        for y, key in OUTPUTS.items():
            value = obj.get(key)
            d[k + "_" + y] = float(value) if present and value is not None else None
        value = obj["estimated_capped_net_ton"]
        d[k + "_net"] = float(value) if present else None
        for action in ("watch", "value_gate"):
            d[k + "_" + action] = int(obj[action])
        if present:
            prob = d[k + "_win"]
            require(
                prob is not None
                and 0 <= prob <= 1
                and d[k + "_watch"] == int(prob >= ALERT)
                and d[k + "_value_gate"] == int(prob >= ALERT and d[k + "_net"] > 0)
                and -(STAKE + COST) / TON - 1e-12 <= d[k + "_net"] <= STAKE / TON + 1e-12,
                "Invalid rolling forecast or decision",
            )
        else:
            require(not (d[k + "_watch"] or d[k + "_value_gate"]), "Ineligible observation traded")
    if present:
        require(
            d["rolling_win"] <= d["rolling_activity"] <= 1
            and 0 <= d["rolling_loss"] <= 1 - d["rolling_win"] + 1e-12,
            "Inconsistent activity or risk",
        )
    if seen:
        net = r["net"]
        require(
            d["win"] == int((net or 0) > 0) <= d["activity"]
            and d["loss"] == int(net is None or net * 5 <= -STAKE),
            "Different price target",
        )
    return d


def assess(rows):
    valid = [r for r in rows if r["eligible"] and r["covered"]]
    result = {}
    for name in ("quote", "rolling"):
        obj = {}
        for y in OUTPUTS:
            pairs = [(r[name + "_" + y], r[y]) for r in valid if r[name + "_" + y] is not None]
            obj[y] = metrics(pairs)
        errors = []
        for r in valid:
            n = r["net"]
            actual = -(STAKE + COST) if n is None else min(n, STAKE)
            errors.append(r[name + "_net"] - actual / TON)
        obj["capped_value_mae_ton"] = math.fsum(abs(v) for v in errors) / len(errors) if errors else None
        obj["capped_value_bias_ton"] = math.fsum(errors) / len(errors) if errors else None
        for choice in ("watch", "value_gate"):
            cases = [r for r in rows if r[name + "_" + choice]]
            obj[choice] = dict(
                marks=cash([r["net"] for r in cases]),
                strict=cash([r["strict"] for r in cases]),
                missing_history=sum(not r["covered"] for r in cases),
            )
        result[name] = obj
    contrast = paired([(r["rolling_win"], r["quote_win"], r["win"]) for r in valid])
    if valid:
        require(
            abs(
                result["rolling"]["win"]["log_loss"]
                - result["quote"]["win"]["log_loss"]
                - contrast["all"]["conditional_delta"]
            )
            < 1e-12,
            "Unequal probability denominators",
        )
    return dict(
        n=len(rows),
        scored=len(valid),
        lost=sum(not r["covered"] for r in rows),
        blocked=sum(not r["eligible"] for r in rows),
        no_price=sum(r["net"] is None for r in valid),
        models=result,
        paired=contrast,
    )


def show(doc):
    print("Полное переобучение · один прогноз через 60 секунд · совпадающие примеры")
    print("Период           N   Плюс  AP база  AP новая    Δ LL   Риск*   MAE, TON  Отбор  Сумма**")
    data = {"новые": doc["all"]} if "all" in doc else doc["periods"]
    for k in ("development", "later", "dec13", "dec24", "новые"):
        if k not in data:
            continue
        row = data[k]
        p = row["models"]["rolling"]
        q = row["models"]["quote"]
        s = p["value_gate"]["marks"]
        print(
            f"{k:13} {row['scored']:5d} {p['win']['positive']:5d}  {num(q['win']['ap']):>6s}   {num(p['win']['ap']):>6s} {num(row['paired']['all']['conditional_delta'], 5):>9s} {num(p['loss']['brier']):>7s}   {num(p['capped_value_mae_ton'], 5):>7s} {s['n']:6d}  {num(s['sum_ton'], 5):>9s}"
        )
    print(
        "Отрицательная Δ LL означает меньшую ошибку. * Brier для риска. MAE учитывает ограничение выигрыша и штраф за неизвестную цену."
    )
    print("** Сумма известных расчётных результатов в TON после обоих фильтров без учёта исполнения.")
    print("Период           Ожидали +   Факт +   Вклад +    Вклад остальных  Строгих / выбрано")
    for k in ("development", "later", "dec13", "dec24", "новые"):
        if k not in data:
            continue
        row = data[k]
        p = row["models"]["rolling"]
        event = p["win"]
        expected = num(event["n"] * event["mean_p"], 1) if event["n"] else "—"
        strict = p["value_gate"]["strict"]
        positive = row["paired"]["positive"]["contribution"]
        negative = row["paired"]["nonpositive"]["contribution"]
        print(
            f"{k:13} {expected:>11s} {event['positive']:8d} {num(positive, 6):>11s} {num(negative, 6):>16s}    {strict['known']:4d} / {strict['n']:<5d}"
        )
    print("Оба вклада в сумме дают Δ LL. Плюс означает положительную котировку после расходов.")
