"""Independent, synthetic return range; no trading action or wallet interface."""

from __future__ import annotations

import math
import re
from decimal import Decimal

from tonml.core import read, require

from . import distribution_replay as e
from . import grid, partition, second, second_view
from . import quantiles as serve

RESULT = "46b2400672bea7d7daccf336d36ba4207e6adfd664b5025679eb1b34545fdfcf"


def basis_points(text):
    value = text.replace(",", ".")
    if not re.fullmatch(r"[+-]?[0-9]{1,3}(?:\.[0-9]{1,2})?", value):
        raise ValueError("Invalid percentage")
    bps = int(Decimal(value) * 100)
    require(-10000 <= bps <= 10000, "Out-of-range threshold")
    return bps


def demo(bps):
    model = e.load()
    examples = read(second.T / "examples.json", second_view.verify()["examples"])
    return [serve.evaluate(model, q["launch"], q["events"], bps) for q in examples]


def report():
    _, _, version = e.load()
    r = read(e.OUT / "report.json", RESULT)
    require(
        r["model"] == version
        and r["receipt"] == e.PIN
        and not r["promotion"]
        and not r["execution_allowed"]
        and r["results"]["n"] == 606,
        "Distribution sample",
    )
    return r


def show_report(q):
    r = q["results"]
    a, b, c = r["crps"], r["mse"], r["brier_vs_grid"]
    yield f"Распределение доходности на +80 с · 28–31 декабря · {r['n']} запусков · {r['issuers']} создателей"
    yield f"Ошибка прогноза всего распределения (CRPS) · общая статистика {a['reference']:.6f} · лес {a['model']:.6f} ({-a['reduction_pct']:+.2f}%)."
    lo, hi = a["delta_ci95_by_creator"]
    yield f"95% интервал разницы с группировкой по создателю [{lo:.6f}, {hi:.6f}]. Дней всего четыре."
    yield f"Ошибка прогноза средней доходности (MSE) · общая статистика {b['reference']:.6f} · лес {b['model']:.6f} ({-b['reduction_pct']:+.2f}%)."
    yield f"По шести событиям (Брайер) · --grid {c['reference']:.6f} · лес {c['model']:.6f} ({-c['reduction_pct']:+.2f}%). Меньше лучше."
    yield "  TON    CRPS лес    CRPS общая   Прогноз¹    Факт¹   Лучший прогноз   Внутри q10–q90"
    for stake in partition.SIZES:
        s = r["by_size"][str(stake)]
        d = s["crps"]
        yield f"{stake / 1e9:5g}   {d['model']:9.6f}    {d['reference']:9.6f}   {s['mean_forecast']:+8.2%}  {s['actual_mean']:+8.2%}     {s['max_forecast']:+9.2%}          {s['coverage_10_90']:7.2%}"
    yield f"Запусков с положительным средним прогнозом хотя бы для одной суммы — {r['predicted_positive_launches']}. В симуляции хотя бы одна сумма дала плюс у {r['observed_positive_launches']}."
    yield "¹ Среднее по всем попыткам. С учётом расходов, списаний и ограничения роста на +100%."
    yield "Эта выборка использовалась и в других исследованиях. Прибыльность не подтверждена."


def describe(rows, bps):
    yield f"Распределение для комиссии 3% · решение +80 с · вход +85 с · выход +245 с · цель {bps / 100:+g}% после расходов"
    for r in rows:
        token = r["token_sha256"][:12]
        delay = (
            f" · {r['local_inference_ns'] / 1e6:.2f} мс"
            if "local_inference_ns" in r
            else ""
        )
        if r["reason"]:
            yield f"{token} · нет оценки · {second.REASONS[r['reason']]}{delay}"
            continue
        yield f"{token} · наибольшая доля одного создателя в расчёте {r['largest_issuer_share']:.1%}{delay}"
        yield "  TON   P(плюс)   P(≥цель)    Среднее     q10     Медиана     q90    Худшие 10%¹   Примеров²"
        for k, risk in r["by_nanoton"].items():
            plus = grid.percent(risk["marginals"]["positive"])
            p = grid.percent(risk["chance_at_least_requested"])
            if risk["boundary"]:
                p = "—*" if risk["observed_hits_in_training"] == 0 else "100%*"
            yield f"{int(k) / 1e9:5g}  {plus:>8}   {p:>8}   {risk['mean']:+8.2%}  {risk['q10']:+8.2%}   {risk['median']:+8.2%}  {risk['q90']:+8.2%}   {risk['worst_decile_mean']:+8.2%}        {risk['observed_hits_in_training']:>3}/847"
    yield "¹ Средний результат худшей десятой части расчётных исходов. q10 и q90 ограничивают центральную часть прогноза."
    yield "² Столько запусков достигли цели при обучении. По единичным случаям вероятность оценена ненадёжно."
    yield "Списания включают расходы. Потеря может превышать сумму заявки. Рост ограничен на +100%."
    yield "Звёздочка означает край обучающей выборки. Редкие исходы возможны и за её пределами."
    if bps == 0:
        yield "Нулевая цель включает результат ровно в ноль. Плюс означает строго положительный результат."
    yield "Диагностика, без выбора позиции и реальных ордеров."


def run(args, output):
    if args.report:
        q = report()
        output(q, show_report(q), args.json)
        return
    bps = args.target_pct if args.target_pct is not None else 2000
    require(math.isfinite(bps), "Invalid goal")
    rows = (
        [serve.Session(e.load()).one(*args.files[0], bps=bps)]
        if args.files
        else demo(bps)
    )
    lines = (
        []
        if args.files
        else ["Исторические примеры с заменой адресов. Оценки пересчитаны."]
    )
    lines.extend(describe(rows, bps))
    if args.files:
        lines.append(
            "По локальным файлам нельзя подтвердить полноту последних секунд или время доставки."
        )
    output(
        {"rows": rows, "archived_example": not args.files, "execution_allowed": False},
        lines,
        args.json,
    )
