"""Transparent economics for four possible amounts. No action API."""

from __future__ import annotations

from tonml.core import digest, read, require

from . import (
    arrivals_view,
    demand_view,
    distribution_replay,
    grid,
    partition,
    payoff,
    route_view,
    second,
    second_view,
)
from .sources import HOME

OUT = HOME / "payoff"
PIN = "2b92a087a56e411453f4321170e434e98f6eeb0b8ccbef4a77d3c1d28479e7fc"
REPORT = "586f8ad03d4b2fdc0ca0b59cc6940de7e377eb33a097597ac7134d59b7de920b"


def load():
    observed = read(OUT / "freeze.json", PIN)
    rule = read(OUT / "design.json", payoff.PLAN)
    forest = distribution_replay.load()
    require(
        observed["plan"] == payoff.PLAN
        and observed["operator"] == digest(payoff.__file__)
        and observed["partition"] == digest(partition.__file__)
        and observed["grid_code"] == digest(grid.__file__)
        and observed["model"] == forest[2]
        and observed["grid"] == grid.RULE
        and rule["time_ns"] <= observed["time_ns"] < rule["future"]["start"] * 10**9
        and not observed["execution_allowed"]
        and not observed["promotion"],
        "Wrong payoff release",
    )
    return forest, grid.load(), observed["time_ns"]


def report():
    load()
    r = read(OUT / "report.json", REPORT)
    require(
        r["sample"] == "record"
        and r["freeze"] == PIN
        and not r["promotion"]
        and r["results"]["n"] == 606,
        "Unverified payoff report",
    )
    return r


def overview(q):
    r = q["results"]
    a = r["comparisons_vs_forest"]["all"]
    low, high = a["delta_ci95_by_creator"]
    yield "Раздельная оценка суммы выигрыша и потери. Исследовательская версия."
    yield f"Ошибка всего распределения (CRPS) · лес {a['reference']:.6f} · с частотами --grid {a['model']:.6f} ({-a['reduction_pct']:+.2f}%)."
    yield f"95% интервал разницы с группировкой по создателям [{low:.6f}, {high:.6f}] включает ноль."
    yield "  TON    Прогноз среднего   Среднее в тесте    Лучший прогноз    Исходов в плюсе"
    for stake in partition.SIZES:
        s = r["by_size"][str(stake)]
        yield f"{stake / 1e9:5g}       {s['average_prediction']:+9.2%}         {s['actual_mean']:+9.2%}          {s['highest_prediction']:+9.2%}           {s['actual_positive']}/606"
    yield "По всем суммам средний прогноз оставался отрицательным. Рабочее правило отбора V3 сохранено."


def fmt(value):
    return "—" if value is None else f"{value:.2%}"


def describe(rows):
    for r in rows:
        if not r["payoff"]:
            continue
        yield f"Разбор ожидаемого результата · {r['token_sha256'][:12]} · после расходов"
        if r.get("demand"):
            d = r["demand"]
            yield f"Покупка другим адресом в интервале [85, 245) с · базовая оценка {d['probability']:.2%}, по потоку {d['process_probability']:.2%}, смесь {d['blended_probability']:.2%}."
            yield "Число покупок по модели потока · " + " · ".join(
                f"≥{k} {d[f'process_at_least_{k}']:.2%}" for k in (2, 3, 5, 10)
            )
            yield "Повторные покупки учитываются. Модель может завышать частоту. Суммы покупок неизвестны."
        yield from route_view.describe(r.get("route"))
        if (r.get("route") or {}).get("size_sensitivity"):
            yield "Порог в TON округлён до пяти знаков. Точную величину в нанотонах даёт required_credit_nt в JSON."
        yield "  TON   P(плюс)   Выигрыш¹   Потеря²   Для нуля³   Среднее   Без списаний⁴"
        for k, m in r["payoff"].items():
            plus = grid.percent(m["profit_probability"])
            yield f"{int(k) / 1e9:5g}   {plus:>7}   {fmt(m['given_win']):>9}  {fmt(m['given_nonwin_cost']):>8}   {fmt(m['break_even_probability_at_same_severities']):>9}  {m['mean']:+8.2%}   {fmt(m['sensitivity_excluding_unknown']):>10}"
    yield "¹ Средний выигрыш при плюсе. ² Средняя величина потери в остальных попытках, включая отказы и списания."
    yield "³ Доля выигрышей для безубыточности при тех же средних размерах выигрыша и потери."
    yield "⁴ Среднее при исключении неопределённых выплат. Параметры неопределённых исходов неизвестны."
    yield "Величины в процентах от суммы заявки. Рост ограничен на +100%. Прочерк означает отсутствие оценки."
    yield "Итог не влияет на отбор. Положительных примеров для оценки размера выигрыша очень мало."


def demo():
    bundle = load()
    demand = demand_view.params()
    kernel = arrivals_view.load()
    route = route_view.load()
    samples = read(second.T / "examples.json", second_view.verify()["examples"])
    return [
        route_view.evaluate(bundle, demand, kernel, route, v["launch"], v["events"])
        for v in samples
    ]


def run(args, output):
    rows = [route_view.Session(load()).one(*args.files[0])] if args.files else demo()
    lines = (
        []
        if args.files
        else ["Исторические примеры с заменой адресов. Оценки пересчитаны."]
    )
    lines.extend(grid.describe(rows))
    lines.extend(describe(rows))
    if args.files:
        lines.append(
            "По локальным файлам нельзя подтвердить полноту последних секунд или время доставки."
        )
    output(
        {
            "rows": rows,
            "archived_example": not args.files,
            "payoff_release": PIN,
            "execution_allowed": False,
        },
        lines,
        args.json,
    )
