"""TON V3 · оценка новых запусков Uranus v3.1 без исполнения сделок."""

from __future__ import annotations

import argparse
import contextlib
import platform
import sys
import time
from pathlib import Path

import ton_final_batch as batch
from ton_v2 import evidence_pins, journal, release
from tonml.core import digest, encode, read, require

from . import api, forest, pins, runtime

DISCLAIMER = "Шанс плюса после расходов экспериментальный. Он не участвует в отборе."
HEADER = "    TON    нет входа V2 → V3     рост ≥20%    убыток ≥20%     оценка ROI"

LABELS = {"watch": "наблюдать", "skip": "пропуск", "abstain": "нет решения"}
WHY = {
    "positive_estimate": "положительная оценка ROI",
    "nonpositive_estimate": "нет положительного прогноза ROI",
    "no_usable_profile": "нет допустимого размера",
    "conflict": "расхождение чтений",
    "local_timeout": "превышено 40 мс",
    "graduated_in_prefix": "стартовая кривая закрыта в первые 15 секунд",
}


def describe(row):
    if "v3" not in row:
        yield "Ошибка чтения задания"
        return
    panel = row["v3"]
    policy = panel["policy"]
    clock = (
        f"    {row['local_inference_ns'] / 1e6:.2f} мс"
        if "local_inference_ns" in row
        else ""
    )
    who = (row.get("token_sha256") or "разные входы")[:12]
    choice = LABELS[policy["state"]]
    if policy["stake_nanoton"]:
        choice += f" с {policy['stake_nanoton'] / 1e9:g} TON"
    yield f"{who}    {choice}    {WHY[policy['reason']]}{clock}"
    if not panel["by_nanoton"]:
        return
    extra = row.get("profit_diagnostic")
    if extra:
        yield DISCLAIMER
    yield HEADER + ("    шанс плюса" if extra else "")
    for k, item in panel["by_nanoton"].items():
        if not item:
            yield f"{int(k) / 1e9:7g}    вход недоступен"
            continue
        missed = row["profiles"][k]["events"][release.core.EVENTS[0]]
        line = (
            f"{int(k) / 1e9:7g}    {missed:7.2%} → {item['p_nominal_miss']:7.2%}"
            f"    {item['p_nominal_up20']:9.2%}   {item['p_stressed_loss20']:11.2%}"
            f"   {item['expected_capped_roi']:+12.2%}"
        )
        if extra:
            line += f"   {extra['p_stressed_positive'][k]:10.2%}"
        if not item["coherent"]:
            line += "   исключено"
        yield line


def card(*, profit=False):
    model, _ = runtime.load_config()
    data = read(forest.ROOT / "audit/development.json", model["audit"])
    info = {
        "model": pins.BUNDLE,
        "issued_utc": model["issued_utc"],
        "v2": model["v2"],
        "enabled": model["enabled"],
        "execution_allowed": False,
        "live_validated": False,
        "development": data,
    }
    pin_file = forest.ROOT / "blind/report.json"
    if profit:
        from .evidence import CASH_AUDIT

        info["profit_diagnostic"] = read(forest.ROOT / "cash/audit.json", CASH_AUDIT)
    if pin_file.exists():
        from .evidence import REPORT

        require(REPORT, "Missing verification pin")
        info["fresh"] = read(pin_file, REPORT)
    return info


def describe_card(info):
    data = info["development"]
    old = data["scores"]["failed"]
    group = old["groups"]["all"]
    score = old["average_precision"]
    chosen = data["policies"]["selected"]
    yield f"TON V3   {info['issued_utc']}   •   локальная симуляция"
    yield f"{data['n']} запусков, {data['profiles']} сценариев, {data['cuts']} временных среза."
    yield f"Несостоявшийся вход, Brier   {group['old']:.6f} → {group['mean']:.6f}. Меньше лучше."
    yield f"Средняя точность ранжирования отказов (AP)   {score['old']:.6f} → {score['new']:.6f}."
    yield "Для риска, доходности и роста от 20% сохранены оценки V2."
    yield f"Из {chosen['eligible']} запусков с достаточной историей отобрано {chosen['selected']}, в плюсе {chosen['positive']}."
    yield f"Портфельная симуляция остановилась после {chosen['simulation']['attempts']} попыток из-за неизвестного исхода."
    if "profit_diagnostic" in info:
        yield DISCLAIMER
        review = info["profit_diagnostic"]["scores"]
        before = review["nominal"]["groups"]["all"]["brier"]
        now = review["net"]["groups"]["all"]["brier"]
        yield f"Brier чистого плюса   {before:.6f} → {now:.6f}. Устойчивое улучшение не подтверждено."
    if "fresh" in info:
        for title, tag in (
            ("Новый архив", "archival"),
            ("После фиксации", "post_freeze"),
        ):
            block = info["fresh"][tag]
            v2, v3 = block["v2"], block["v3"]
            msg = f"{title}   запусков {block['n']}, отмечено {v3['selected']}."
            if block["active"]:
                msg += f" Brier отказа {v2['brier_miss']:.6f} → {v3['brier_miss']:.6f}."
            yield msg
    yield "Реальных заявок нет. Своевременность получения данных и прибыль не подтверждены."


def historical(*, profit=False):
    from .evidence import CASES, CASH_AUDIT

    data = read(forest.ROOT / "audit/cases.json", CASES)
    require(
        data["bundle"] == pins.BUNDLE
        and len(data["cases"]) == 26
        and not data["execution_allowed"],
        "Incorrect case ledger",
    )
    if profit:
        report = read(forest.ROOT / "cash/audit.json", CASH_AUDIT)
        for item, entry in zip(data["cases"], report["cases"], strict=True):
            require(item["token"] == entry["token"], "Unpaired history")
            for point in item["estimates"]:
                point["p_stressed_positive_experimental"] = entry["estimates"][
                    str(point["nanoton"])
                ]
    return data["cases"]


def describe_history(item):
    yield f"Историческая попытка {item['case']}    {item['t0']}   {item['token'][:12]}"
    yield f"Данные обучения до {item['training_cut']}. Сделок за 15 секунд    {item['early_trades']}."
    has_profit = "p_stressed_positive_experimental" in item["estimates"][0]
    if has_profit:
        yield DISCLAIMER
    yield HEADER + ("    шанс плюса" if has_profit else "")
    for r in item["estimates"]:
        suffix = "   выбрано" if r["executed_scenario"] else ""
        if has_profit:
            suffix = f"   {r['p_stressed_positive_experimental']:10.2%}" + suffix
        yield (
            f"{r['nanoton'] / 1e9:7g}    {r['miss_v2']:7.2%} → {r['miss_v3']:7.2%}"
            f"    {r['up']:9.2%}   {r['risk']:11.2%}   {r['roi']:+12.2%}" + suffix
        )
    result = item["simulation"]
    label = {
        "known": "расчёт",
        "refused": "отказ",
        "unknown": "полное списание, остановка",
    }[result["outcome"]]
    yield f"Исход симуляции    {label}   {result['pnl']:+.6f} TON. Баланс {result['balance']:.3f} TON."


def jobs():
    """Pinned raw examples, including active launches and a disagreement."""
    root = release.BASE / "runtime/samples/later"
    doc = read(root / "manifest.json", evidence_pins.SAMPLE_PINS["later"])
    require(digest(root / "jobs.jsonl") == doc["jobs"], "Changed timing cases")
    group = [
        batch._parse(line, root)[1]
        for line in (root / "jobs.jsonl").read_bytes().splitlines()
    ]
    from . import evidence, replay

    cohort = replay.ROOT / "archival"
    manifest = read(cohort / "manifest.json", evidence.ARCHIVAL)
    tasks = replay.checked_rows(cohort / "jobs.jsonl", manifest["jobs"])
    refs = replay.checked_rows(cohort / "reference.jsonl", manifest["reference"])
    samples = [batch._parse(encode(task), cohort)[1] for task in tasks]
    require(len(samples) == len(refs) == manifest["n"], "Incomplete speed sample")
    largest = max(range(len(refs)), key=lambda i: refs[i]["count"])
    return {
        "archive": group,
        "three": release.rt.example_pairs(),
        "dec31": samples,
        "busiest_three": [samples[largest] * 3],
    }


def bench(n, *, profit=False):
    require(1 <= n <= 1000, "Invalid number of repeats")
    cases = jobs()
    start = time.perf_counter_ns()
    session = api.load(profit=profit)
    setup = (time.perf_counter_ns() - start) / 1e6
    first = session(cases["archive"][0])["local_inference_ns"] / 1e6
    groups = {}
    for key, samples in cases.items():
        times = []
        passes = n if key != "busiest_three" else max(n, 30)
        for step in range(passes + 1):
            for inputs in samples:
                row = session(inputs)
                require(
                    row["v3"]["sha256"] == pins.BUNDLE
                    and row["matched_expected_sha256"]
                    and not row["execution_allowed"]
                    and (row["status"] == "conflict")
                    == (row["v3"]["by_nanoton"] is None),
                    "Invalid benchmark",
                )
                if step:
                    times.append(row["local_inference_ns"])
        groups[key] = {"distinct": len(samples), **journal.summary_ms(times)}
    return {
        "model": pins.BUNDLE,
        "platform": platform.machine(),
        "python": platform.python_version(),
        "init_ms": setup,
        "first_ms": first,
        "groups": groups,
        "budget_ms": 40,
        "profit_diagnostic": profit,
        "p99_ok": all(q["p99_ms"] <= 40 for q in groups.values()),
        "execution_allowed": False,
    }


def show_bench(results):
    yield f"Подготовка {results['init_ms']:.2f} мс, первый вызов {results['first_ms']:.2f} мс."
    for k, v in results["groups"].items():
        name = {
            "archive": "Архив V2",
            "three": "Три чтения",
            "dec31": "Архив 31 декабря",
            "busiest_three": "Самый длинный префикс 31 декабря, три одинаковых чтения",
        }[k]
        yield (
            f"{name}, {v['n']} вызовов. p50 {v['p50_ms']:.2f} мс, p95 {v['p95_ms']:.2f} мс, "
            f"p99 {v['p99_ms']:.2f} мс, максимум {v['max_ms']:.2f} мс. Свыше 40 мс {v['over_budget']}."
        )
    yield "В замер входят чтение, проверка, декодирование и четыре суммы. Сеть и запись лога исключены."


def emit(obj):
    sys.stdout.buffer.write(encode(obj))
    sys.stdout.buffer.flush()


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = p.add_mutually_exclusive_group()
    for flag, title in [
        ("tour", "Демонстрация и итоги без подключения к сети"),
        ("report", "Метрики проверки по времени"),
        ("demo", "Встроенные примеры без внешних библиотек"),
        ("demo-raw", "Примеры с декодированием исходных транзакций"),
        ("check", "Проверить сборку и численный прогноз"),
        ("check-raw", "Проверить также чтение транзакций"),
        ("bench", "Измерить локальную задержку"),
        ("validate", "Повторить прогнозы на контрольных запусках и проверить оценки"),
        (
            "rebuild-profit",
            "Заново проверить обе экспериментальные модели чистого плюса",
        ),
        ("stdin", "Задания JSONL, по одному запуску на строку"),
        ("refit", "Воспроизвести оба леса и сравнить с весами выпуска"),
        ("backtest", "Пересчитать проверочные метрики из прогнозов каждого среза"),
        ("walk", "Переобучить все временные срезы и проверить прогнозы"),
    ]:
        group.add_argument("--" + flag, action="store_true", help=title)
    group.add_argument(
        "--files", nargs=2, type=Path, action="append", metavar=("FACTORY", "PREFIX")
    )
    group.add_argument(
        "--case", type=int, metavar="N", help="Одна из 26 исторических попыток"
    )
    group.add_argument(
        "--paper", action="store_true", help="Все попытки портфельной симуляции"
    )
    group.add_argument("--batch", type=Path, help="Локальный файл заданий JSONL")
    p.add_argument("--repeat", type=int, help="Повторы для --bench")
    p.add_argument("--json", action="store_true", help="Машиночитаемые результаты")
    p.add_argument(
        "--profit",
        action="store_true",
        help="Показать экспериментальную оценку шанса плюса после расходов",
    )
    p.add_argument(
        "--expect", nargs=2, action="append", metavar=("FACTORY_SHA", "PREFIX_SHA")
    )
    p.add_argument(
        "--log", type=Path, help="Записать новые прогнозы в свободный файл JSONL"
    )
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.profit and any(
        (
            args.walk,
            args.check,
            args.check_raw,
            args.refit,
            args.backtest,
            args.validate,
            args.rebuild_profit,
        )
    ):
        p.error("Для проверки расчётов чистого плюса используйте --rebuild-profit.")
    if args.repeat is not None and (not args.bench or not 1 <= args.repeat <= 1000):
        p.error("Задайте от 1 до 1000 повторов вместе с --bench.")
    if args.files and len(args.files) > 3:
        p.error("Укажите максимум три пары файлов одного запуска.")
    if args.expect and (not args.files or len(args.files) != len(args.expect)):
        p.error("Укажите одну пару --expect на каждую пару --files.")
    if args.log and not (
        args.files or args.stdin or args.batch or args.demo or args.demo_raw
    ):
        p.error("Для --log нужен вход или --demo.")
    if args.case is not None or args.paper:
        if args.case is not None and not 1 <= args.case <= 26:
            p.error("Номер попытки от 1 до 26.")
        cases = historical(profit=args.profit)
        if args.case is not None:
            cases = [cases[args.case - 1]]
        if args.json:
            emit({"cases": cases, "model": pins.BUNDLE, "execution_allowed": False})
        else:
            for entry in cases:
                print(*describe_history(entry), sep="\n")
        return 0
    if args.bench:
        b = bench(args.repeat or 5, profit=args.profit)
        if args.json:
            emit(b)
        else:
            print(*show_bench(b), sep="\n")
        return 0 if b["p99_ok"] else 1
    if args.validate:
        from . import replay

        result = replay.verify()
        if args.json:
            emit(result)
        else:
            print(*replay.describe(result), sep="\n")
        return 0
    if args.rebuild_profit:
        from . import cash_train, net_train

        result = {
            "calibration": net_train.run(verify=True),
            "table": cash_train.run(verify=True),
        }
        if args.json:
            emit(result)
        else:
            print("Расчёты воспроизведены. Временных срезов", result["table"]["cuts"])
        return 0
    if args.refit or args.walk or args.backtest:
        from . import refit

        with contextlib.redirect_stdout(sys.stderr):
            q = refit.check(
                "walk" if args.walk else "backtest" if args.backtest else "refit"
            )
        if args.json:
            emit(q)
        else:
            print("Проверка пройдена.", q)
        return 0
    if args.check or args.check_raw:
        if args.check_raw:
            q = api.load().check(raw=True)
        else:
            model = runtime.Predictor()
            check = model.check()
            demos = model.demo()
            qty = sum(
                p is not None
                for r in demos
                for p in (r["v3"]["by_nanoton"] or {}).values()
            )
            require(
                qty == 12
                and sum(r["v3"]["policy"]["state"] == "abstain" for r in demos) == 1,
                "Incorrect V3 fixture",
            )
            q = {
                **check,
                "v3": pins.BUNDLE,
                "profiles_v3": qty,
                "enabled": model.v3_config["enabled"],
            }
        if args.json:
            emit(q)
        else:
            print(
                "Проверка пройдена. Профилей V3",
                q["profiles_v3"],
                "SHA-256",
                pins.BUNDLE,
            )
        return 0
    if args.report or not any(
        (args.batch, args.stdin, args.files, args.demo, args.demo_raw)
    ):
        report = card(profit=args.profit)
        if args.report:
            if args.json:
                emit(report)
            else:
                print(*describe_card(report), sep="\n")
            return 0
        demo = api.Predictor(profit=args.profit).demo()
        if args.json:
            emit({"report": report, "demo": demo})
        else:
            print(*describe_card(report), sep="\n")
            print("\nПервая попытка в исторической симуляции")
            print(*describe_history(historical(profit=args.profit)[0]), sep="\n")
            print("\nОценка другого запуска и проверка конфликта входных данных")
            for item in (demo[0], next(r for r in demo if r["status"] == "conflict")):
                print(*describe(item), sep="\n")
            print(
                "Все примеры доступны с --demo, скорость с --bench, проверка с --check."
            )
        return 0
    with contextlib.ExitStack() as stack:
        if args.demo:
            rows = api.Predictor(profit=args.profit).demo()
        else:
            session = api.load(profit=args.profit)
            if args.demo_raw:
                rows = (session(g) for g in release.rt.example_pairs())
            elif args.files:
                pins0 = args.expect or [None] * len(args.files)
                rows = [
                    session(
                        [(a, b, k) for (a, b), k in zip(args.files, pins0, strict=True)]
                    )
                ]
            else:
                stream = (
                    sys.stdin.buffer
                    if args.stdin
                    else stack.enter_context(args.batch.open("rb"))
                )
                parent = (
                    Path.cwd() if args.stdin else args.batch.resolve(strict=True).parent
                )
                rows = batch.stream(session, stream, parent)
        log = stack.enter_context(args.log.open("xb")) if args.log else None
        bad = 0
        count = 0
        for row in rows:
            count += 1
            bad += int(row["status"] == "invalid")
            row = {**row, "model_sha256": pins.BUNDLE, "recorded_ns": time.time_ns()}
            if log:
                log.write(encode(row))
                log.flush()
            if args.json or args.stdin or args.batch:
                emit(row)
            else:
                print(*describe(row), sep="\n")
        return 1 if bad or not count else 0
