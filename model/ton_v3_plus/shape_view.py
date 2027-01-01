"""Optional, clock-aware post-processing of the six +15 outputs only."""

from __future__ import annotations

import time
from datetime import datetime

from tonml.core import digest, read, require

from . import portable
from . import shape_math as math15
from .sources import HOME
from .weights import BUNDLE

OUT = HOME / "joint15"
PLAN = "0087e9753dfcda3d1a76d90d923add78f6dd36b9d8fbb12af2953d91ad2afc1d"
OPERATOR = "f15aeec40d3864b460c63e0164b1d0117ca0816d49e7f3eb196dbd3ad828cd1c"
REPORT = "d817629ed15dad5ecb3b5b1b37113d58ea46ee63247b60fb5a9c68dd554fd615"


def version():
    action = read(OUT / "operator.json", OPERATOR)
    plan = read(OUT / "design.json", PLAN)
    require(
        action["plan"] == PLAN
        and action["algorithm"] == digest(math15.__file__)
        and plan["profiles"] == list(portable.COLUMNS)
        and plan["version"] == BUNDLE
        and not (action["promotion"] or action["execution_allowed"])
        and plan["time_ns"] <= action["time_ns"] < plan["monitor"]["start"] * 10**9,
        "Unrecognized joint profile",
    )
    return action["time_ns"]


def calculate(by_nanoton):
    """Return separate diagnostics. This function never mutates its argument."""
    if by_nanoton is None:
        return None
    require(set(by_nanoton) == {str(s) for s in math15.SIZES}, "Incomplete profiles")
    out = {}
    for k, item in by_nanoton.items():
        if item is None:
            out[k] = None
            continue
        size = int(k)
        require(item["stake_nanoton"] == size, "Misaligned joint size")
        initial = tuple(item[label] for label in portable.COLUMNS)
        require(all(type(v) in (float, int) for v in initial), "Non-numeric input")
        result = math15.project(size, initial)
        gap = math15.certificate(size, initial, result)
        require(
            math15.excess(size, result) <= math15.EPS and gap <= math15.EPS,
            "Joint bounds failed",
        )
        out[k] = {
            "stake_nanoton": size,
            "changed": initial != result,
            "raw": dict(zip(portable.COLUMNS, initial, strict=True)),
            "joint": dict(zip(portable.COLUMNS, result, strict=True)),
            "original_displayed": item["marginals_consistent"],
            "positive_interval_if_others_fixed": math15.interval(size, initial),
        }
    return out


def attach(items, *, t0, source, token, policy, inherited_ns=None):
    """The CLI is for research. Reject if a timed local chain exceeds its budget."""
    start = time.perf_counter_ns()
    method_ns = version()
    require(policy["state"] in ("watch", "skip", "abstain"), "Invalid V3 decision")
    if policy["state"] == "abstain":
        items = None
    else:
        require(items is not None, "Conflicting V3 availability")
    if inherited_ns is not None:
        require(
            type(inherited_ns) is int and inherited_ns >= 0, "Invalid local duration"
        )
    by_size = calculate(items)
    extra = time.perf_counter_ns() - start
    over = inherited_ns is not None and inherited_ns + extra > 40_000_000
    return {
        "source": source,
        "clock": [15, 20, 80],
        "token_sha256": token,
        "t0": t0,
        "operator": OPERATOR,
        "operator_precedes_launch": t0 is not None and method_ns < t0 * 10**9,
        "policy_source": "v3",
        "original_policy": dict(policy),
        "state": "abstain" if over or by_size is None else "diagnostic",
        "by_nanoton": None if over else by_size,
        "timed_input_ns": inherited_ns,
        "postprocess_ns": extra,
        "over_budget": over,
        "fresh_timestamp": False,
        "network_requests": 0,
        "execution_allowed": False,
        "trading_signal": False,
    }


def demo():
    from . import exhibit, exhibit_pin

    source = read(exhibit.OUT / "input.json", exhibit_pin.INPUT)
    first = exhibit.first_forecast(source["inputs"]["first"])
    older = source["recorded"]["first"]
    exhibit._match(first["v3_plus"]["by_nanoton"], older["profile"])
    exhibit._match(first["v3"]["policy"], older["policy"])
    require(
        first["token_sha256"] == source["token_sha256"]
        and first["t0"] == source["t0"]
        and first["v3_plus"]["sha256"] == older["weights"] == BUNDLE,
        "Recorded forecast changed",
    )
    return attach(
        first["v3_plus"]["by_nanoton"],
        t0=first["t0"],
        source="archived_example",
        token=first["token_sha256"],
        policy=older["policy"],
    )


def describe(q):
    yield f"Дополнительная оценка на +15 с · {(q['token_sha256'] or 'вход')[:12]} · решение V3 оставлено без изменения."
    if q["over_budget"]:
        yield "Лимит 40 мс превышен. Дополнительный прогноз не выдан."
        return
    if not q["by_nanoton"]:
        yield "Нет пригодных входных данных."
        return
    yield "Для каждой суммы проверены ограничения между доходностью и пятью вероятностями."
    yield "  TON    Плюс до → после    Потеря ≥20%    Рост ≥20%   Нет входа   Устойчивый рост   Среднее"
    moved = 0
    impossible = False
    for s in math15.SIZES:
        line = q["by_nanoton"][str(s)]
        if line is None:
            yield f"{s / 1e9:5g} · размер недоступен"
            continue
        r = line["joint"]
        raw = line["raw"]["p_stressed_positive"]
        change = " *" if line["changed"] else ""
        moved += line["changed"]
        impossible |= line["positive_interval_if_others_fixed"] is None
        yield f"{s / 1e9:5g}   {raw:7.3%} → {r['p_stressed_positive']:7.3%}       {r['p_stressed_loss20']:7.2%}      {r['p_nominal_up20']:7.2%}    {r['p_nominal_miss']:7.2%}       {r['p_robust_up20']:7.3%}       {r['expected_capped_roi']:+7.2%}{change}"
    if moved:
        yield "* В строке изменились одна или несколько оценок. Исходные числа сохранены в JSON."
    if impossible:
        yield "Для части сумм согласовать все числа изменением только шанса плюса невозможно."
    yield "Устойчивый рост означает номинальные +20% во всех проверенных вариантах задержки."
    yield "Совместимость оценок не гарантирует точность каждого прогноза. Сам режим не отбирает токены для торговли."
    if not q["operator_precedes_launch"]:
        yield "Метод согласования появился после этого запуска. Показан архивный пересчёт."


def report():
    version()
    result = read(OUT / "report.json", REPORT)
    require(
        result["operator"] == OPERATOR
        and not (result["execution_allowed"] or result["promotion"]),
        "Wrong joint report",
    )
    return result


def display_report(q):
    yield "Согласование на +15 с · средний квадрат ошибки шести полей с равными весами."
    for k, label in (("history", "История"), ("late", "Поздний архив")):
        d = q[k]["all"]
        b = d["loss"]["v3_plus"]
        a = d["loss"]["joint"]
        yield f"{label} · проверено {d['rows']} пар токен × сумма, скорректировано {d['changed']}, из них {d['additional_conflicts']} не выявлялись прежней проверкой."
        yield f"  Все поля {b['combined']:.7f} → {a['combined']:.7f} ({a['combined'] / b['combined'] - 1:+.2%}). Чистый плюс {b['positive']:.7f} → {a['positive']:.7f}."
        yield f"  Риск потери от 20% {b['risk']:.7f} → {a['risk']:.7f}. Отказ {b['failed']:.7f} → {a['failed']:.7f}."
    yield "Суммарная ошибка снижается по свойству проекции. Отдельные оценки могут стать хуже."
    yield "Исходная V3 по-прежнему определяет отбор. Исполнение отключено."


def run(args, output):
    if args.report:
        q = report()
        output(q, display_report(q), args.json)
        return
    if args.files:
        from . import engine

        source = engine.load()(args.files)
        v = source["v3_plus"]
        q = attach(
            v["by_nanoton"],
            t0=source.get("t0"),
            source="files",
            token=source.get("token_sha256"),
            policy=v["policy"],
            inherited_ns=source.get("local_inference_ns"),
        )
    elif args.case is not None:
        from . import cli

        source = cli.cases(args.case)
        q = attach(
            source["by_nanoton"],
            t0=int(datetime.fromisoformat(source["t0"]).timestamp()),
            source="case",
            token=source["token_hash"],
            policy={"state": "watch", "stake_nanoton": source["order_size_nanoton"]},
        )
    else:
        q = demo()
    output(q, describe(q), args.json)
