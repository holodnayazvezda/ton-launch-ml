"""TON V3+ · Uranus v3.1 · консольный прогноз без реальных сделок."""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

from ton_v2 import journal, market
from ton_v3 import cli as original
from tonml.core import encode, read, require

from . import engine, portable
from . import explain as scenarios
from .sources import HOME

LATE = "ae907f6c65627c4ff0dc7a3aa17f26ed1c39e92351a194d8f9b991d31d2cbc81"
CALIBRATION = "b18ac98e95866ccbdf8cfb7d2ad7a23775d8981c43c360984bd5a0e8f9005566"
MIGRATION = "205ffa0f0e59bfda7de740ed99f26f6916544a471651b196920fa2a8efc7c2ee"
RECENCY = "4c821caba7b7ce3a29eb983bd1bbcd6420c78348e977bc6c57c3258e135fa5ff"

# Number of V3 watch records shipped in the pinned examples.json.
CASE_COUNT = 323

RU = {
    "roi": "Доходность",
    "risk": "Убыток ≥20%",
    "gain": "Рост ≥20%",
    "failed": "Нет входа",
    "positive": "Чистый плюс",
    "robust": "Рост в стресс-тесте",
}
ACTION = {"watch": "НАБЛЮДАТЬ", "abstain": "НЕТ ОЦЕНКИ", "skip": "ПРОПУСТИТЬ"}
WARN = {
    "unsupported_early_claim": "Создатель запросил комиссию. Базовый симулятор может ошибиться при расчёте выплаты.",
    "check_curve_state": "Достигнута цель сбора. Для закрытия кривой нужно отдельное подтверждение.",
}


def no_network(event, args):
    if event.startswith("socket."):
        raise RuntimeError("Offline only")


def figures(values):
    yield "  TON    Рост ≥20%   Убыток ≥20%   Нет входа   Плюс*      ROI**"
    for k in market.KEYS:
        item = values.get(k)
        if item is None:
            yield f"{int(k) / 1e9:5g}    размер недоступен"
            continue
        positive = (
            f"{item['p_stressed_positive']:8.2%}"
            if item["marginals_consistent"]
            else "       —"
        )
        yield (
            f"{int(k) / 1e9:5g}     {item['p_nominal_up20']:7.2%}       {item['p_stressed_loss20']:7.2%}"
            f"    {item['p_nominal_miss']:7.2%} {positive}   {item['expected_capped_roi']:+8.2%}"
        )
    if any(v and not v["marginals_consistent"] for v in values.values()):
        yield "Прочерк в графе «Плюс» означает, что отдельные прогнозы противоречат друг другу."


def explain():
    yield "* Положительный результат с дополнительными расходами. Оценка не участвует в отборе."
    yield "  В поздней выборке ошибка этой оценки выросла относительно V3. Подробности в --report."
    yield "** Ожидаемая доходность симуляции с ограничением роста до +100%."
    yield "Рост ≥20% и отсутствие входа относятся к номинальному сценарию. Убыток учитывает дополнительные расходы."
    yield "Вероятности описывают разные события и не складываются в 100%."


def forecast(row):
    x = row["v3_plus"]
    policy = x["policy"]
    stake = policy["stake_nanoton"]
    status = ACTION[policy["state"]] + (f" · {stake / 1e9:g} TON" if stake else "")
    clock = (
        f" · {row['local_inference_ns'] / 1e6:.2f} мс"
        if "local_inference_ns" in row
        else ""
    )
    yield f"{(row.get('token_sha256') or 'вход')[:12]} · {status} · {original.WHY[policy['reason']]}{clock}"
    if x["diagnostics"]:
        meta = x["diagnostics"]
        yield f"Базовая комиссия {meta['fee_bps'] / 100:g}% · внешних покупателей {meta['external_buyers']}"
        if meta["coverage_warning"]:
            yield "Предупреждение. " + WARN[meta["coverage_warning"]]
    if x["by_nanoton"]:
        yield from figures(x["by_nanoton"])
        yield from scenarios.show(x.get("scenario"))


def report():
    cfg, _, audit, stamp = portable.configuration()
    late = read(HOME / "late.json", LATE)
    migration = read(HOME / "migration/impact.json", MIGRATION)
    require(
        migration["version"] == stamp and not migration["promotion"],
        "Migration sensitivity",
    )
    require(late["version"] == stamp, "Mismatched historical window")
    return {
        "stamp": stamp,
        "issued": cfg["issued_utc"],
        "enabled": cfg["enabled"],
        "n": audit["n"],
        "rows": audit["stake_rows"],
        "folds": audit["folds"],
        "scores": {
            n: {
                "all": r["groups"]["all"],
                "december": r["groups"]["december"],
                "passed": r["passed"],
                "failed_checks": r["failed_checks"],
                "ci": r["ci95"],
            }
            for n, r in audit["results"].items()
        },
        "policy": audit["policy"][
            "after_tests" if cfg["policy_change"] else "baseline"
        ],
        "policy_source": "plus" if cfg["policy_change"] else "v3",
        "post_cutoff_replay": late,
        "migration_sensitivity": migration,
        "execution_allowed": False,
        "live_validated": False,
    }


def describe_report(q):
    yield f"Веса от {q['issued']} · запусков {q['n']} · расчётов по суммам {q['rows']} · срезов обучения {q['folds']}"
    yield "Кандидат в сравнении с V3. Чем меньше ошибка, тем лучше."
    yield "Метрика                   V3     Кандидат    Изменение ошибки   Выбрано"
    for n in portable.LABELS:
        s = q["scores"][n]
        a = s["all"]
        yield f"{RU[n]:<20}  {a['old']:.6f}  {a['mean']:.6f}     {-a['reduction_pct']:+7.2f}%       {'V3+' if s['passed'] else 'V3'}"
    p = q["policy"]
    yield f"Отбор по {q['policy_source'].replace('plus', 'V3+').upper()} · отмечено {p['selected']} из {p['eligible']} запусков"
    yield f"Рост ≥20% у {p['nominal20']}, чистый плюс у {p['positive']}, крупный убыток у {p['loss20']}, неизвестный исход у {p['unknown']}."
    sim = p["simulation"]
    yield f"Отдельная симуляция портфеля · {sim['attempts']} попыток · {sim['start_ton']} → {sim['end_ton']:.3f} TON."
    if sim["halted"]:
        yield "Симуляция остановлена после неизвестного исхода. Сумма списана полностью."
    more = q["migration_sensitivity"]["same_orders"]
    yield f"Если сохранить чужие заявки в примере №93, эмулятор даёт {more['attempts']} попытки до остановки на №{more['stop_case']}, остаток {more['end_nt'] / 1e9:.3f} TON."
    yield "Это отдельный сценарий. Основные метки и отбор V3 сохранены."
    yield f"Отдельный старт в декабре с 10 TON дал {p['december_reset']['end_ton']:.3f} TON."
    late = q["post_cutoff_replay"]
    stats = late["statistics"]
    yield f"Поздняя проверка по архиву · {late['from'][:10]} — {late['last'][:10]} UTC"
    yield f"Доступно {stats['active']} из {stats['n']} запусков, комиссия 3% у {stats['fees']['300']}. Отметок наблюдения {stats['plus']['selected']}."
    yield f"Хотя бы при одной сумме рост ≥20% у {stats['any_nominal20']}, чистый плюс у {stats['any_positive']}. Неизвестный исход у {stats['unknown']}."
    base = stats["v3"]["loss"]["positive"]
    new = stats["plus"]["loss"]["positive"]
    yield f"Ошибка Брайера для чистого плюса · V3 {base:.6f} · V3+ {new:.6f} · изменение {new / base - 1:+.2%}."
    yield "Оценка плюса экспериментальная. На выбор токена и суммы она не влияет."
    yield "Это исследование истории. Прибыль в реальных сделках не проверена."


def cases(j):
    cfg, _, _, _ = portable.configuration()
    examples = read(HOME / "examples.json", cfg["examples"])
    require(
        len(examples) == CASE_COUNT and 1 <= j <= len(examples), "Case out of range"
    )
    return examples[j - 1]


def show_case(item):
    yield f"Исторический сигнал №{item['case']} · {item['t0']} · срез обучения {item['cut']}"
    yield f"Размер {item['order_size_nanoton'] / 1e9:g} TON · оценка отбора {item['selection_roi']:+.2%} · комиссия {item['fee_bps'] / 100:g}%"
    yield from figures(item["by_nanoton"])
    yield from scenarios.show(item.get("scenario"))
    verdict = {
        "miss": "вход не состоялся",
        "unknown": "исход не определён, учтено списание",
        "known": "расчётный результат",
    }[item["outcome"]]
    yield f"Симуляция одного сигнала · {verdict} · {item['simulated_pnl_ton']:+.6f} TON."
    yield (
        "Входит в портфельный прогон."
        if item["in_portfolio"]
        else "Правила портфеля пропустили этот сигнал."
    )
    yield from explain()


def bench(repeats, *, explain=False, cash=False, target_pct=None):
    require(1 <= repeats <= 200, "Use 1 to 200 repetitions")
    tasks = original.jobs()
    t = time.perf_counter_ns()
    if cash:
        from . import cash_view

        model = cash_view.Session(2000 if target_pct is None else target_pct)
    else:
        model = scenarios.load() if explain else engine.load()
    load = (time.perf_counter_ns() - t) / 1e6
    first = model(tasks["archive"][0])["local_inference_ns"] / 1e6
    groups = {}
    for group, items in tasks.items():
        durations = []
        for i in range(1 + (repeats if group != "busiest_three" else max(30, repeats))):
            for item in items:
                row = model(item)
                require(
                    not row["execution_allowed"]
                    and row["matched_expected_sha256"]
                    and row["v3_plus"]["sha256"] == model._model.stamp,
                    "Benchmark identity",
                )
                if i:
                    durations.append(row["local_inference_ns"])
        groups[group] = {"distinct": len(items), **journal.summary_ms(durations)}
    return {
        "groups": groups,
        "init_ms": load,
        "first_ms": first,
        "execution_allowed": False,
        "stamp": model._model.stamp,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "budget_ms": 40,
        "startup_collection": True,
        "include_scenario": explain,
        "include_cash15": cash,
        "p99_ok": all(q["p99_ms"] <= 40 for q in groups.values()),
        "network": False,
    }


def output(obj, lines, as_json):
    if as_json:
        print(encode(obj).decode().strip())
    else:
        print("TON V3+ · Uranus v3.1 · симуляция без денежных операций")
        print(*lines, sep="\n")


def grid_report(as_json, with_payoff=False):
    from . import grid

    q = grid.summary()
    detail = read(HOME / "ordinal/partition/calibration.json", CALIBRATION)
    require(detail["rule"] == grid.RULE, "Different grid assessment")
    q["calibration"] = detail
    c = detail["sizes"]["1000000000"]
    a, b = c["upper_bin"], c["rest"]
    lines = [
        *grid.report_text(q),
        "Проверка ранжирования для 1 TON по частоте чистого плюса.",
        f"Граница верхней десятой части оценок на обучении · {c['train_q90']:.2%}.",
        f"На проверке выше границы · {a['hits']}/{a['n']} в плюсе ({a['observed']:.2%}). В остальных · {b['hits']}/{b['n']} ({b['observed']:.2%}).",
        f"Средний результат верхней группы · {a['lower_mean_nt'] / 1e9:+.2%}. Без неизвестных выплат · {a['known_mean_nt'] / 1e9:+.2%}.",
        "Ранжирование помогает найти активные случаи, но средний результат группы остаётся отрицательным.",
    ]
    if with_payoff:
        from . import (
            arrivals_view,
            count_view,
            demand_view,
            payoff_view,
            route_view,
            size_view,
            timing_view,
        )

        q["payoff"] = payoff_view.report()
        lines.extend(payoff_view.overview(q["payoff"]))
        q["demand"] = demand_view.report()
        lines.extend(demand_view.describe_report(q["demand"]))
        comparison = read(HOME / "demand/control.json", RECENCY)["primary"]
        q["demand_vs_recency"] = comparison
        lines.append(
            f"Простой прогноз по давности последней покупки даёт ошибку {comparison['reference']:.6f}. Преимущество модели в {comparison['reduction_pct']:.2f}% нестабильно по дням."
        )
        q["arrivals"] = arrivals_view.report()
        lines.extend(arrivals_view.describe(q["arrivals"]))
        q["timing"] = timing_view.report()
        lines.extend(timing_view.describe(q["timing"]))
        q["counts"] = count_view.report()
        lines.extend(count_view.describe(q["counts"]))
        q["route"] = route_view.report()
        lines.extend(route_view.overview(q["route"]))
        q["size_sensitivity"] = size_view.report()
        lines.extend(size_view.overview(q["size_sensitivity"]))
    output(q, lines, as_json)


def directory(path):
    """Canonicalize macOS /var and /tmp without following a final symlink."""
    p = Path(path).expanduser().absolute()
    require(p.name not in ("", ".", "..") and not p.is_symlink(), "Invalid directory")
    return p.parent.resolve() / p.name


def extra_checks():
    from . import (
        cash_view,
        demand_view,
        distribution_view,
        grid,
        payoff_view,
        second_view,
    )

    grid_rows = grid.demo()
    joint = payoff_view.demo()
    require(
        len(joint) == 3
        and all(
            x["by_nanoton"] == y["by_nanoton"]
            for x, y in zip(grid_rows, joint, strict=True)
        ),
        "Misaligned economics",
    )
    bands = distribution_view.demo(2000)
    sizes = market.KEYS
    require(len(grid_rows) == len(bands) == 3, "Missing 80-second examples")
    for one, two in zip(grid_rows, bands, strict=True):
        require(
            one["token_sha256"] == two["token_sha256"]
            and one["reason"] == two["reason"]
            and not (one["execution_allowed"] or two["execution_allowed"]),
            "Preview sample or permissions",
        )
        if one["reason"] is None:
            require(
                set(one["by_nanoton"]) == set(two["by_nanoton"]) == set(sizes),
                "Missing stake",
            )
    require(
        len(second_view.demo()) == 3
        and distribution_view.report()["results"]["n"] == 606,
        "Later models",
    )
    payload = report()
    require(
        cash_view.report()["late"]["statistics"]["all"]["n"] == 502
        and demand_view.report()["metrics"]["n"] == 606
        and all(bool(row["demand"]) == bool(row["payoff"]) for row in joint),
        "Different cash or demand experiment",
    )
    require(
        payload["migration_sensitivity"]["same_orders"]["stop_case"] == 109,
        "Migration report changed",
    )
    return {"grid": grid.RULE, "distribution": bands[0]["model"], "cases": len(bands)}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--demo", action="store_true", help="Встроенные примеры запуска без сети"
    )
    g.add_argument(
        "--recorded",
        action="store_true",
        help="Посмотреть первую запись с реальными задержками",
    )
    g.add_argument(
        "--report", action="store_true", help="Ошибки прогнозов и симуляция портфеля"
    )
    g.add_argument(
        "--mvp",
        action="store_true",
        help="Пересчитать оба прогноза на одном токене. С --explain разобрать решение и вклад моделей",
    )
    g.add_argument(
        "--field",
        action="store_true",
        help="Проверка новых запусков. С --explain пересчитать прогнозы по каждому токену",
    )
    g.add_argument(
        "--capture-demand",
        nargs=2,
        type=Path,
        metavar=("SESSION", "NEW_DIR"),
        help="Сеть · два публичных чтения для проверки будущих покупок после закрытого сеанса --dual",
    )
    g.add_argument(
        "--check-demand",
        nargs=2,
        type=Path,
        metavar=("SESSION", "DIR"),
        help="Без сети · сверить прогноз спроса с повторными чтениями из --capture-demand",
    )
    g.add_argument(
        "--case",
        type=int,
        metavar="N",
        help=f"Показать историческую отметку watch по номеру от 1 до {CASE_COUNT}",
    )
    g.add_argument(
        "--files",
        nargs=2,
        metavar=("FACTORY", "PREFIX"),
        type=Path,
        action="append",
        help="Пара исходных страниц. Повторить до трёх раз",
    )
    g.add_argument(
        "--bench",
        nargs="?",
        const=5,
        type=int,
        metavar="N",
        help="Проверить скорость с разбором страниц. От 1 до 200 повторов, по умолчанию 5",
    )
    g.add_argument(
        "--validate",
        action="store_true",
        help="Проверить модель на встроенных примерах",
    )
    g.add_argument(
        "--observe",
        type=Path,
        metavar="DIR",
        help="Наблюдать публичные запуски через GET, сохранить в новую папку",
    )
    g.add_argument(
        "--replay",
        type=Path,
        metavar="DIR",
        help="Пересчитать локальный журнал наблюдения",
    )
    p.add_argument(
        "--seconds", type=int, default=None, help="Срок наблюдения от 30 до 7200 секунд"
    )
    p.add_argument("--json", action="store_true", help="Машиночитаемый результат")
    p.add_argument(
        "--dual",
        action="store_true",
        help="С --observe записать прогнозы по двум срезам, с --bench замерить оба среза в одной сессии",
    )
    p.add_argument(
        "--cash",
        action="store_true",
        help="Чистая доходность и шанс достичь заданного порога по первым 15 секундам",
    )
    p.add_argument(
        "--distribution",
        action="store_true",
        help="Диапазон чистой доходности после 80 секунд для четырёх сумм",
    )
    p.add_argument(
        "--target-pct",
        metavar="P",
        help="Порог чистой доходности для --cash или --distribution от -100 до 100 процентов. По умолчанию 20",
    )
    p.add_argument(
        "--grid",
        action="store_true",
        help="Повторная оценка через 80 секунд для четырёх сумм. Допускает --files или --report",
    )
    p.add_argument(
        "--second",
        action="store_true",
        help="Отдельный прогноз после 80 секунд для 1 TON. Допускает --files или --report",
    )
    p.add_argument(
        "--explain",
        action="store_true",
        help="Условная покупка для +20%%, разбор выплат с --grid или подтверждённые прогнозы с --replay, проверка вероятностей с --report",
    )
    p.add_argument(
        "--joint",
        action="store_true",
        help="Согласовать все шесть оценок на +15 с без изменения решения V3",
    )
    args = p.parse_args(argv)
    if args.bench is not None and not 1 <= args.bench <= 200:
        p.error("--bench принимает число повторов от 1 до 200")
    if args.case is not None and not 1 <= args.case <= CASE_COUNT:
        p.error(f"--case принимает номер исторической отметки от 1 до {CASE_COUNT}")
    if (args.capture_demand or args.check_demand) and any(
        (
            args.dual,
            args.explain,
            args.joint,
            args.cash,
            args.grid,
            args.distribution,
            args.second,
            args.seconds is not None,
        )
    ):
        p.error(
            "Команды проверки спроса принимают только два пути и необязательный --json"
        )
    if args.joint and (
        args.mvp
        or args.field
        or args.observe
        or args.dual
        or args.replay
        or args.bench is not None
        or args.recorded
        or args.validate
        or args.explain
        or args.distribution
        or args.second
        or args.cash
        or args.grid
    ):
        p.error("--joint допускает --demo, --case, --files или --report")
    if (args.mvp or args.field) and any(
        (
            args.dual,
            args.cash,
            args.distribution,
            args.grid,
            args.second,
        )
    ):
        p.error("С --mvp и --field доступны только --explain и --json")
    if (
        args.dual
        and not args.observe
        and (
            args.bench is None
            or args.cash
            or args.grid
            or args.distribution
            or args.second
            or args.explain
            or args.target_pct is not None
        )
    ):
        p.error(
            "--dual требует --observe или --bench. При --replay режим определяется по журналу."
        )
    if args.target_pct is not None:
        if not (args.distribution or args.cash) or args.report:
            p.error("--target-pct требует --cash или --distribution без --report")
        from .distribution_view import basis_points

        try:
            args.target_pct = basis_points(args.target_pct)
        except ValueError:
            p.error("Укажите проценты от -100 до 100, до двух знаков после запятой")
    if sum((args.second, args.grid, args.distribution, args.cash)) > 1:
        p.error("Выберите один режим из --cash, --grid, --distribution и --second")
    if args.cash and (
        args.explain
        or args.observe
        or args.replay
        or args.recorded
        or args.validate
        or args.case is not None
    ):
        p.error("--cash допускает --demo, --bench, --report или --files")
    if (args.second or args.grid or args.distribution) and (
        (args.explain and not args.grid)
        or args.observe
        or args.replay
        or args.recorded
        or args.validate
        or args.case is not None
        or args.bench is not None
        or (args.files and len(args.files) != 1)
    ):
        p.error(
            "Для оценки через 80 с укажите --demo, --report или одну пару --files FACTORY PREFIX80"
        )
    if args.explain and (args.observe or args.validate or args.recorded):
        p.error(
            "--explain сочетается с --demo, --case, --files, --bench, --replay, --mvp, --field, --report и --grid"
        )
    if args.observe:
        if args.json:
            p.error("Результат наблюдения доступен в summary.json")
        if args.seconds is not None and not 30 <= args.seconds <= 7200:
            p.error("Укажите длительность от 30 до 7200 секунд")
    elif args.seconds is not None:
        p.error("--seconds работает вместе с --observe")
    if args.files and len(args.files) > 3:
        p.error("Допустимо до трёх чтений")
    return args


def main(argv=None):
    args = parse(argv)
    if not (args.observe or args.capture_demand):
        sys.addaudithook(no_network)
    if args.capture_demand or args.check_demand:
        from . import demand_outcomes

        session, folder = args.capture_demand or args.check_demand
        q = demand_outcomes.run(
            directory(session), directory(folder), collect=bool(args.capture_demand)
        )
        output(q, demand_outcomes.describe(q), args.json)
        return 0 if q["ready"] and q["stop"] == "finished" and not q["missing"] else 3
    if args.joint:
        from . import shape_view

        shape_view.run(args, output)
        return 0
    if args.mvp:
        from . import exhibit

        q = exhibit.run(explain=args.explain)
        output(q, exhibit.describe(q), args.json)
        return 0
    if args.field:
        from . import field_view

        detail = None
        if args.explain and (HOME / "extension_hour/delivery.json").is_file():
            from . import field_replay

            detail = field_replay.replay()
        q = field_view.report()
        lines = list(field_view.describe(q))
        if detail is not None:
            q["launches"] = detail
            lines.extend(field_replay.describe(detail))
        output(q, lines, args.json)
        return 0
    if args.bench is not None and args.dual:
        from . import dual_bench

        q = dual_bench.run(args.bench)
        output(q, dual_bench.describe(q), args.json)
        return 0
    if args.cash and args.bench is None:
        from . import cash_view

        cash_view.run(args, output)
    elif args.distribution:
        from . import distribution_view

        distribution_view.run(args, output)
    elif args.grid and args.report:
        grid_report(args.json, args.explain)
    elif args.grid and args.explain:
        from . import payoff_view

        payoff_view.run(args, output)
    elif args.grid:
        from . import grid

        grid.run(args, output)
    elif args.second:
        from . import second_view

        second_view.run(args, output)
    elif args.report:
        q = report()
        if args.explain:
            from . import reliability

            q["reliability"] = reliability.report()
            output(
                q,
                [*describe_report(q), "", *reliability.describe(q["reliability"])],
                args.json,
            )
        else:
            output(q, describe_report(q), args.json)
    elif args.recorded:
        from . import recording

        q = recording.read_example()
        output(q, recording.describe(q), args.json)
    elif args.case is not None:
        item = cases(args.case)
        if args.explain:
            item["scenario"] = scenarios.case(item)
        output(item, show_case(item), args.json)
    elif args.files:
        session = scenarios.load() if args.explain else engine.load()
        item = session(args.files)
        output(item, [*forecast(item), *explain()], args.json)
    elif args.bench is not None:
        q = bench(
            args.bench, explain=args.explain, cash=args.cash, target_pct=args.target_pct
        )
        lines = [
            f"Загрузка {q['init_ms']:.1f} мс · первый прогноз {q['first_ms']:.2f} мс"
        ]
        for k, r in q["groups"].items():
            lines.append(
                f"{k} · {r['n']} прогнозов · p50 {r['p50_ms']:.2f} · p99 {r['p99_ms']:.2f} · максимум {r['max_ms']:.2f} мс · сверх 40 мс {r['over_budget']}"
            )
        output(q, lines, args.json)
    elif args.observe or args.replay:
        from . import observer, paired

        root = directory(args.observe or args.replay)
        if args.observe:
            sensor = paired if args.dual else observer
            q = sensor.observe(root, args.seconds or 600)
        else:
            sensor = (
                paired
                if (root / paired.SUB).exists() or "paired" in read(root / "open.json")
                else observer
            )
            q = sensor.verify(root)
            if args.explain:
                from . import review

                result = review.summarize(root, q)
                if result["dual"]:
                    from . import review_demand

                    result = review_demand.attach(root, q, result)
                output(result, review.describe(result), args.json)
                return 0 if q["reason"] in ("finished", "interrupted") else 3
        s = q["summary"]
        details = []
        if "age80" in q:
            late = q["age80"]["summary"]
            details.append(
                f"Чтений в +80 с {late['requests']} · два согласованных до +85 с у {late['two_by_85']} · с прогнозами у {late['two_with_forecast']}"
            )
        output(
            q,
            [
                f"Причина остановки · {q['reason']}",
                f"Активаций {s['activations']} · рассчитано {s['scored']} · два согласованных чтения до +20 с {s['two_consistent_by_20']}",
                *details,
            ],
            args.json,
        )
        if q["reason"] not in ("finished", "interrupted"):
            return 3
    else:
        p = (scenarios.ExplainPredictor if args.explain else portable.Predictor)(
            preload=False
        )
        if args.validate:
            q = p.check()
            q.update(v3_plus=p.stamp, age80=extra_checks(), execution_allowed=False)
            output(
                q,
                ["Проверены прогнозы по первым 15 и 80 секундам.", p.stamp],
                args.json,
            )
        else:
            rows = p.demo()
            lines = [
                "Архивные примеры. Условия отбора определяет версия, указанная в --report."
            ]
            for row in rows:
                lines.extend(forecast(row))
            lines.extend(explain())
            output(rows, lines, args.json)
    return 0
