"""Stake-specific reserve sensitivity, isolated from the original +80 probabilities."""

from __future__ import annotations

from functools import lru_cache

from tonml.core import digest, read, require

from . import partition, size_math
from .sources import HOME

OUT = HOME / "size80"
OPERATOR = "df5d8bd6efc597c52fe53255c48361ef069bc24ce4469f26376744e69ffd9afb"
REPORT = "7ae9b8058e08f883a6c077ea3133bee5df8b7fc326c9512eb7bc65f708290fd0"


@lru_cache(maxsize=1)
def load(parent):
    method = read(OUT / "operator.json", OPERATOR)
    plan = read(OUT / "design.json", method["plan"])
    ref = read(OUT / "reference.json", method["reference"])
    rows = tuple(tuple(r) for r in ref["ratios"])
    require(
        plan["parent"] == parent == method["parent"]
        and not (
            method["training"] or method["execution_allowed"] or method["promotion"]
        )
        and not (ref["training"] or ref["execution_allowed"])
        and plan["hurdles"] == digest(size_math.grid.__file__)
        and method["engine"] == digest(size_math.__file__)
        and ref["plan"] == method["plan"]
        and len(rows) == 847
        and all(type(x) is type(y) is int and y > 0 for x, y in rows)
        and plan["time_ns"] <= method["time_ns"] < plan["calendar"]["start"] * 10**9,
        "Size source",
    )
    return rows, method["time_ns"]


def attach(parent, op, w, tape, grid, t):
    ratios, ns = load(parent)
    raw = [grid[str(s)]["single_buy_scenario"] for s in partition.SIZES]
    amount = [q.get("break_even_nt") if q else None for q in raw]
    depth = [q * 100 // 103 if q is not None else None for q in amount]
    p = size_math.solve(op, ratios, depth, w, tape)
    for k, data in p.items():
        g = grid[k]
        value = data["p_positive"]
        valid = (
            value + g["loss20"] + g["miss"] <= 1 + 1e-12
            and value + 1e-12 >= g["nominal20"]
        )
        data["compatible_with_grid"] = bool(valid)
        # Expose an independently named estimate only when the size is supported.
        if not data["supported"]:
            data.update(p_positive=None, p_flow=None, compatible_with_grid=None)
    return {
        "operator": OPERATOR,
        "by_nanoton": p,
        "weights_precede_launch": ns < t * 10**9,
        "research_only": True,
        "used_in_policy": False,
        "execution_allowed": False,
    }


def describe(q):
    if not q:
        return
    yield "Отдельный сценарий с порогом для каждой суммы · прирост резерва учитывает и продажи."
    yield "  TON    Нужно в резерв, TON    Шанс притока    Альтернативный шанс плюса"
    skipped = False
    for s in partition.SIZES:
        r = q["by_nanoton"][str(s)]
        if not r["supported"]:
            yield f"{s / 1e9:5g} · порог недоступен"
            continue
        compatible = r["compatible_with_grid"]
        skipped |= not compatible
        plus = f"{r['p_positive']:.3%}" if compatible else "—"
        yield f"{s / 1e9:5g}          {r['required_credit_nt'] / 1e9:11.5f}          {r['p_flow']:7.3%}             {plus:>8}"
    if skipped:
        yield "Прочерк скрывает отдельный шанс плюса, несовместимый с основной сеткой."
    yield "Чистый приток в резерв меньше платежа покупателя из-за комиссии. Выбор суммы не выполняется."


def report():
    q = read(OUT / "report.json", REPORT)
    require(
        q["operator"] == OPERATOR
        and q["metrics"]["n"] == 606
        and not q["promotion"]
        and not q["execution_allowed"],
        "Size study",
    )
    return q


def overview(q):
    pair = q["metrics"]["pairs_1_2"]
    stat = q["metrics"]["primary"]
    yield f"При учёте размера порога средняя ошибка Брайера по ставкам {stat['before']:.6f} → {stat['after']:.6f} ({stat['after'] / stat['before'] - 1:+.2%})."
    yield f"1 и 2 TON · прогнозы различаются у {pair['different_probability']} запусков, фактический знак различается у {pair['different_result']}."
    yield "Преимущество исчезает без десяти самых благоприятных примеров. Оценки по размеру носят исследовательский характер."
