"""TON Boost. Проверка кандидата на рост цены после расходов, только локальные прогнозы."""

from __future__ import annotations

import argparse
import math
import sys
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import ton_refresh as base
from tonml import lab_first15_boost_release as release
from tonml.core import HOME, TON, digest, encode, iso, read, require
from tonml.inference import decode

VERSION = "c741c98284d4580615fea9474a4945bfa3f2a26ea1ae2458755a6d13d90e76a2"
DEMO = "f7c912b6357c16488b0de6705ad99e92c3283be2bbc43c03e5e40d4cb7025636"
EXAMPLES = HOME / "lab_boost_demo"
KEYS = release.KEYS
METRICS = ("log_loss", "ap", "brier", "expected", "positive")
SCOPES = ("all", "december", "without_july_august")


def load(history=None, history_sha=None):
    require(
        (history is None) == (history_sha is None), "Для внешней истории нужны и файл, и SHA-256"
    )
    return release.load(VERSION, history=history, history_sha=history_sha)


def validate(pair):
    targets = set(METRICS)
    for info in pair.values():
        require(
            set(info) == targets
            and all(release.number(v) and v >= 0 for v in info.values())
            and info["ap"] <= 1
            and info["brier"] <= 1,
            "Некорректная историческая метрика",
        )
    require(pair["boost"]["positive"] == pair["transfer"]["positive"], "Разный набор подтверждений")


def pair(table):
    p = {
        name: {k: table[arm][k] for k in METRICS}
        for name, arm in (("transfer", "transfer"), ("boost", "stack"))
    }
    validate(p)
    return p


def historical():
    folder = HOME / "lab_first15_boost"
    seal = read(folder / "seal.json", release.HISTORICAL)
    report = read(folder / "report.json", seal["report"])
    require(
        seal["plan"] == report["plan"] == release.design()["research_plan"]
        and report["passed_historical"] is True
        and len(report["checks"]) == 9
        and all(report["checks"].values())
        and report["execution_allowed"] is report["delivery_verified"] is False,
        "Изменился исходный эксперимент",
    )
    groups = {}
    for name in SCOPES:
        section = report["evaluation"]["conditional"]["cohorts"][name]
        stakes = {z: pair(section["stakes"][z]["primary"]) for z in KEYS}
        macro = pair(section["macro"])
        require(
            all(
                math.isclose(
                    macro[arm][metric],
                    math.fsum(item[arm][metric] for item in stakes.values()) / len(KEYS),
                    abs_tol=1e-12,
                    rel_tol=0.0,
                )
                for arm in macro
                for metric in METRICS
            ),
            "Сводка и оценки для отдельных сумм различаются",
        )
        groups[name] = {
            "n": section["n"],
            "distinct_hits": section["distinct_positive_launches"],
            "stakes": stakes,
            "macro": macro,
        }
    return {
        "version": VERSION,
        "base_version": release.OLD,
        "historical": release.HISTORICAL,
        "execution_allowed": False,
        "delivery_verified": False,
        "shadow_only": True,
        "conditional_payout": True,
        "age": 15,
        "entry": 20,
        "sale": 80,
        "dates_before": "2026-12-28",
        "target": "lower net return at least 20% given simulated conditional settlement",
        "cash_filter_changed": False,
        "groups": groups,
    }


def examples():
    """Local illustrative inputs only. No labels or later price information."""
    manifest = read(EXAMPLES / "receipt.json", DEMO)
    raw = (EXAMPLES / "prefixes.jsonl").read_bytes()
    require(
        manifest["version"] == VERSION
        and manifest["example_only"] is True
        and manifest["execution_allowed"] is manifest["delivery_verified"] is False
        and sha256(raw).hexdigest() == manifest["prefixes"],
        "Изменились примеры TON Boost",
    )
    records = list(map(decode, raw.splitlines()))
    for i, (row, meta) in enumerate(zip(records, manifest["examples"], strict=True)):
        require(
            i == meta["index"]
            and sha256(encode(row)).hexdigest() == meta["prefix"]
            and row["through_utc_exclusive"] == meta["activation_utc"] + 15
            and row["launch"]["activation_utc"] == meta["activation_utc"]
            and manifest["from_ns"] <= meta["factory_utc"] * 10**9
            and meta["factory_utc"] < manifest["until_utc_exclusive"]
            and len(row["events"]) == meta["events"],
            "Нарушена граница демонстрационного среза",
        )
    demo = next(i for i, row in enumerate(records) if row["events"])
    require(demo == manifest["demo_index"], "Изменился порядок примеров")
    return records, demo


def check():
    kit = load()
    reference = historical()
    require(
        kit.version == VERSION and kit.original.version == reference["base_version"],
        "Неверная версия",
    )
    info = read(release.BASE / "report.json")
    records, _ = examples()
    for row in records:
        outcome = predict(row, kit)
        require(
            outcome["boost_status"] == "ok"
            and outcome["history_lag_from_target_seconds"] == 0
            and outcome["prefix_sha256"] == sha256(encode(row)).hexdigest(),
            "Демонстрационный прогноз не воспроизвёлся",
        )
    return {
        "version": kit.version,
        "execution_allowed": False,
        "models": len(kit.trees),
        "test_launches": reference["groups"]["all"]["n"],
        "clock": [15, 20, 80],
        "weights_sha256": digest(release.BASE / "weights.json"),
        "export_parity_profiles": sum(v["portable_verified"] for v in info["fits"].values()),
        "examples_checked": len(records),
        "execution_mode": "offline integrity only",
    }


def predict(record, kit):
    result = release.forecast(record, kit)
    require(
        result["version"] == VERSION
        and result["clock_seconds"] == [15, 20, 80]
        and result["execution_allowed"] is False
        and result["delivery_verified"] is False
        and result["shadow_only"] is True
        and set(result["profiles"]) == set(KEYS),
        "Неожиданный прогноз",
    )
    return result


def forecasts(stream, kit):
    count = 0
    while raw := stream.readline(base.MAX_BYTES + 1):
        count += 1
        require(len(raw) <= base.MAX_BYTES, f"Строка {count} превышает 16 МиБ")
        try:
            yield predict(decode(raw), kit)
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            ArithmeticError,
            RecursionError,
        ) as err:
            raise ValueError(f"Ошибка записи {count}. {err}") from err
    require(count > 0, "Вход пуст")


def show_scores(report):
    print("TON Boost · проверка на истории до 28 декабря · решение +15, вход +20, продажа +80")
    print("Цель — не менее +20% после расходов, условный сценарий выплат")
    for scope, title in zip(SCOPES, ("Все даты", "Декабрь", "Без июля и августа"), strict=True):
        info = report["groups"][scope]
        print(
            f"\n{title} · запусков {info['n']} · подтверждений хотя бы при одной сумме {info['distinct_hits']}"
        )
        print(
            "TON        AP до → после       log loss до → после       Brier до → после      Ожидалось до / после   Факт"
        )
        for z in (*KEYS, "macro"):
            vals = info["macro"] if z == "macro" else info["stakes"][z]
            label = "Сред." if z == "macro" else f"{int(z) / TON:.1f}"
            a, b = vals["transfer"], vals["boost"]
            print(
                f"{label:<5} {a['ap']:8.5f} → {b['ap']:.5f}      {a['log_loss']:.6f} → {b['log_loss']:.6f}      {a['brier']:.6f} → {b['brier']:.6f}       {a['expected']:7.2f} / {b['expected']:7.2f}  {b['positive']:7.2f}"
            )
    print("\nДо — TON Refresh, после — кандидат с бустингом. Чем выше AP и ниже ошибки, тем лучше.")
    print(
        "Средняя строка даёт равный вес четырём суммам. Один запуск может повторяться в четырёх строках."
    )
    print(
        "История уже использовалась для проверки гипотез. Денежное правило сохранено. Отправка заявок отключена."
    )


def show(doc):
    print(f"{iso(doc['t0'])}  {doc['jetton']}")
    print("Наблюдение до +15 с · покупка +20 · продажа +80 · условная выплата")
    lag = doc["history_lag_from_target_seconds"]
    if lag is not None:
        print(f"Отклонение даты снимка участников от расчётной границы в секундах — {lag}")
    print("  TON         Состояние    База +20%  Boost +20%    P(−20%)    P(отказ)   P(неясно)")
    for z in KEYS:
        v = doc["profiles"][z]
        p = v["boost"]
        num = base.number
        print(
            f"{int(z) / TON:5.1f} {v['boost_status']:>17} {num(v['transfer']['p_confirmed_up20']):>11} {num(p['p_confirmed_up20']):>11} {num(p['p_confirmed_down20']):>10} {num(p['p_refusal']):>11} {num(p['p_unsupported']):>11}"
        )
    print("Прочерк означает отсутствие оценки. Кандидат работает только для наблюдения.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summary", action="store_true", help="история по суммам и периодам")
    mode.add_argument("--input", metavar="JSONL", help="префиксы по одному на строку, - для stdin")
    mode.add_argument(
        "--demo", action="store_true", help="воспроизвести пример TON Boost из локального архива"
    )
    mode.add_argument(
        "--sample", action="store_true", help="вывести первые 15 секунд примера TON Boost"
    )
    mode.add_argument("--check", action="store_true", help="сверить веса и метрики")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--history-sha256")
    parser.add_argument(
        "--table", action="store_true", help="показать прогноз таблицей при --input"
    )
    parser.add_argument("--json", action="store_true", help="выдать сводку или демонстрацию в JSON")
    args = parser.parse_args()
    if args.table and not args.input:
        parser.error("--table используется с --input")
    if args.json and (args.input or args.sample or args.check):
        parser.error("JSON для этого режима уже используется по умолчанию")
    if (args.history is not None or args.history_sha256 is not None) and not (
        args.input and args.history and args.history_sha256
    ):
        parser.error("Вместе укажите --input, --history и --history-sha256")
    if args.check:
        sys.stdout.buffer.write(encode(check(), pretty=True))
    elif args.input:
        kit = load(args.history, args.history_sha256)
        with (
            nullcontext(sys.stdin.buffer) if args.input == "-" else Path(args.input).open("rb")
        ) as source:
            for doc in forecasts(source, kit):
                if args.table:
                    show(doc)
                else:
                    sys.stdout.buffer.write(encode(doc))
                    sys.stdout.buffer.flush()
    elif args.sample or args.demo:
        records, demo = examples()
        record = records[demo]
        if args.sample:
            sys.stdout.buffer.write(encode(record))
            return
        answer = predict(record, load())
        if args.json:
            sys.stdout.buffer.write(encode(answer, pretty=True))
        else:
            show(answer)
    else:
        report = historical()
        if args.json:
            sys.stdout.buffer.write(encode(report, pretty=True))
        else:
            show_scores(report)


if __name__ == "__main__":
    for channel in (sys.stderr, sys.stdout):
        if hasattr(channel, "reconfigure"):
            channel.reconfigure(encoding="utf-8")
    try:
        main()
    except (
        ValueError,
        IndexError,
        OSError,
        KeyError,
        TypeError,
        ArithmeticError,
        RecursionError,
    ) as err:
        print(f"Ошибка. {err}", file=sys.stderr)
        raise SystemExit(2) from None
