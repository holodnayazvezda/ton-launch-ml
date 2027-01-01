"""Воспроизводимые оценки по первым 30 секундам TON Uranus v3.1 для четырёх сумм."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import ton_entry as original
from tonml import lab_amount_model as engine
from tonml.core import HOME, TON, digest, encode, iso, read, require
from tonml.inference import decode

VERSION = "aaa049cbc090a1571d0d4e1ce3da432fc750b59ba0c5f9d02eb542e5a50704a5"
DAILY = "d51ae20608d825f55ab84c45ad4b4a9298f598ec72fc05abba64b6db3d05750a"
ARCHIVED_PREDICTIONS = "b7e517ec774fecf8ee346d09eb6143ada2a0f200e28ffc313fc79957b86a84bf"
LABELS = ("0,1", "0,5", "1", "2")


def release(*, history=None, history_sha=None):
    return engine.load(VERSION, history=history, history_sha=history_sha)


def forecasts(stream, kit):
    n = 0
    while line := stream.readline(original.MAX_BYTES + 1):
        n += 1
        require(len(line) <= original.MAX_BYTES, f"Строка {n} больше 16 МиБ")
        try:
            observation = decode(line)
            row = engine.forecast(observation, kit)
            require(
                row["version"] == VERSION
                and row["execution_allowed"] is False
                and row["delivery_verified"] is False
                and row["age"] == 30
                and set(row["profiles"]) == set(engine.api.KEYS),
                "Контракт прогноза изменён",
            )
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            ArithmeticError,
            RecursionError,
        ) as err:
            raise ValueError(f"Ошибка строки {n}. {err}") from err
        yield row
    require(n > 0, "Вход пуст")


def example():
    return engine.m.e.truncate(decode(original.archived().readline()), 30)


def check(kit):
    spec = original.day_data()[1]
    result = sha256()
    statuses = Counter()
    seen = set()
    for window in spec["windows"]:
        for line in original.day.data(window, spec).splitlines():
            wire = decode(line)
            pred = engine.forecast(wire, kit)
            baseline = engine.m.forecast(wire, kit.entry)
            require(
                pred["prefix_sha256"] == baseline["prefix_sha256"] and pred["jetton"] not in seen,
                "Повтор или расхождение границы",
            )
            seen.add(pred["jetton"])
            control = pred["profiles"][str(TON)]
            require(
                all(
                    control[k] == baseline[k]
                    for k in (
                        "status",
                        "visible_now",
                        "positive_cash_weight_share",
                        "raw_mark_before_limits",
                    )
                ),
                "Расхождение контрольной оценки 1 TON",
            )
            require(
                pred == engine.forecast(engine.m.e.truncate(wire, 30), kit),
                "Прогноз зависит от последующих секунд",
            )
            statuses.update(x["status"] for x in pred["profiles"].values())
            result.update(encode(pred))
    require(
        len(seen) == spec["n"] == 165
        and sum(statuses.values()) == 660
        and result.hexdigest() == ARCHIVED_PREDICTIONS,
        "Ответы модели изменились",
    )
    contexts = []
    for info in kit.entry.ledgers:
        ready = max(info["cutoff"] + 61, info["published_ns"] // 1_000_000_000 + 1)
        state = engine.m.ledger_at(kit.entry, ready)
        require(state is not None and state.pin == info["pin"], "Ошибочный снимок участников")
        contexts.append(iso(state.until))
    return {
        "version": VERSION,
        "execution_allowed": False,
        "delivery_verified": False,
        "unique_launches": len(seen),
        "profiles": sum(statuses.values()),
        "statuses": dict(statuses),
        "signed_parity_1_ton": len(seen),
        "prefix_parity": len(seen),
        "archive_replay_sha256": result.hexdigest(),
        "snapshots": contexts,
    }


def historical():
    folder = HOME / "lab_early_amount_fit"
    seal = read(folder / "seal.json", engine.TRAIN)
    result = read(folder / "report.json", seal["report"])
    require(
        result["plan"] == seal["plan"]
        and result["historical_only"] is True
        and not result["execution_allowed"]
        and seal["portable"] == digest(engine.api.__file__)
        and result["held"] == 9889,
        "Другая версия проверки",
    )
    return result


def display(value, percent=False):
    if value is None:
        return "—"
    return f"{value:.3%}" if percent else f"{value:.5f}"


def demo(kit):
    row = engine.forecast(example(), kit)
    print("TON Uranus · архивный пример · первые 30 секунд")
    print("Активация", iso(row["t0"]))
    print("Жетон", row["jetton"])
    print("Лимит +5% · виртуальный вход на 35-й секунде · продажа на 95-й или 215-й")
    print(
        f"{'TON':>5}  {'Рост ≥20%':>11}  {'Потеря ≥20%':>12}  {'Отказ':>10}  {'Нет исхода':>11}  {'Ден. балл':>10}"
    )
    for title, z in zip(LABELS, engine.api.KEYS, strict=True):
        p = row["profiles"][z]
        marks = [
            display(p[k], True)
            for k in ("p_confirmed_up20", "p_confirmed_down20", "p_refusal", "p_unsupported")
        ]
        cash = display(p["positive_cash_weight_share"])
        print(
            f"{title:>5}  {marks[0]:>11}  {marks[1]:>12}  {marks[2]:>10}  {marks[3]:>11}  {cash:>10}"
        )
    print("Рост и потеря требуют подтверждения на всей границе расчёта.")
    print("Денежный балл учитывает величину результата. Его нельзя читать как вероятность.")
    print("Оценки могут занижать частоту роста. Реальные сделки отключены.")


def daily_summary():
    folder = HOME / "lab_amount_daily"
    pin = read(folder / "seal.json", DAILY)
    doc = read(folder / "report.json", pin["report"])
    require(
        pin["plan"] == doc["plan"]
        and pin["training"] == doc["training"]
        and not doc["execution_allowed"]
        and doc["historical_only"]
        and doc["held"] == doc["signed_parity"] == 9889
        and doc["updates"] == 154,
        "Изменился исторический протокол обновлений",
    )
    return doc


def summary():
    data = historical()
    daily = daily_summary()
    for k in ("overall", "december"):
        require(
            daily["metrics"][k]["mean"]["static"] == data["metrics"][k]["mean"]["network"],
            "Разные календарные срезы",
        )
    print("Основной тест · переобучение в каждую доступную дату · задержка обратной связи 24 часа")
    print("154 среза · 9 889 запусков · четыре связанных сценария на запуск")
    print(
        f"{'TON':>5}  {'Подтв.':>8}  {'Ожид.':>7}  {'AP':>8}  {'Log loss':>10}  {'Brier':>10}  {'Попытки':>8}  {'Итог, TON':>10}  {'Декабрь':>10}"
    )
    for title, z in zip(LABELS, engine.api.KEYS, strict=True):
        x = daily["metrics"]["overall"]["stakes"][z]["network"]
        cash = daily["decisions"][z]
        a = cash["all"]
        print(
            f"{title:>5}  {x['positive']:>8}  {x['expected']:>7.2f}  {x['ap']:>8.5f}  {x['log_loss']:>10.6f}  {x['brier']:>10.6f}  {a['attempts']:>8}  {a['stress_nt'] / TON:>+10.4f}  {cash['december']['stress_nt'] / TON:>+10.5f}"
        )
    print(
        "Подтверждения и ожидания относятся ко всем запускам. Денежные итоги относятся к отдельному правилу отбора."
    )
    print("Числа ниже сравнивают ту же сеть при редком и ежедневном обучении.")
    for k, name in (("overall", "Все"), ("december", "Декабрь")):
        rates = daily["metrics"][k]["mean"]
        ref, y = rates["static"], rates["network"]
        print(
            f"{name} · AP {ref['ap']:.5f} → {y['ap']:.5f} · log loss {ref['log_loss']:.6f} → {y['log_loss']:.6f}"
        )
    print("В декабре оба показателя ухудшились. В архиве частота подтверждений выше прогноза.\n")
    print(
        "Исторический тест · 7 срезов обучения · по 9 889 одних и тех же запусков на каждую сумму"
    )
    print(
        f"{'TON':>5}  {'Рост ≥20%':>10}  {'Ожидалось':>11}  {'AP':>8}  {'Log loss':>10}  {'Brier':>10}  {'Потерь ≥20%':>13}"
    )
    for title, z in zip(LABELS, engine.api.KEYS, strict=True):
        values = data["metrics"]["overall"]["stakes"][z]
        m = values["network"]
        print(
            f"{title:>5}  {m['positive']:>10}  {m['expected']:>11.2f}  {m['ap']:>8.5f}  {m['log_loss']:>10.6f}  {m['brier']:>10.6f}  {values['severe']['positive']:>13}"
        )
    for scope, title in (("overall", "Все"), ("december", "Декабрь")):
        v = data["metrics"][scope]["mean"]
        a, b = v["one_ton"], v["network"]
        print(
            f"{title} · перенос прогноза 1 TON → учёт суммы · AP {a['ap']:.5f} → {b['ap']:.5f} · log loss {a['log_loss']:.6f} → {b['log_loss']:.6f}"
        )
    print("Интервалы изменения ошибки включают ноль при группировке по датам и по создателям.")
    print("\nОтдельный денежный балл выше 0,5 · стресс с учётом повышенных расходов")
    print(
        f"{'TON':>5}  {'Попытки':>10}  {'Рост ≥20%':>10}  {'Итог, TON':>12}  {'Без лучшей':>12}  {'Декабрь':>11}"
    )
    for title, z in zip(LABELS, engine.api.KEYS, strict=True):
        card = data["decisions"][z]
        a = card["all"]
        print(
            f"{title:>5}  {a['attempts']:>10}  {a['hits']:>10}  {a['stress_nt'] / TON:>+12.4f}  {a['without_best_nt'] / TON:>+12.4f}  {card['december']['stress_nt'] / TON:>+11.5f}"
        )
    print(
        "Правила выбрали разные попытки. Суммы не складываются. Декабрь убыточен во всех четырёх сериях."
    )
    print("Реальные сделки отключены.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="пример на первом архивном жетоне")
    modes.add_argument("--summary", action="store_true", help="оценить качество за семь периодов")
    modes.add_argument(
        "--sample", action="store_true", help="вывести один допустимый 30-секундный ввод JSON"
    )
    modes.add_argument(
        "--check", action="store_true", help="пересчитать 660 профилей на 165 запусках"
    )
    modes.add_argument("--input", metavar="JSONL", help="по одному префиксу на строку, - для stdin")
    parser.add_argument("--history", type=Path, help="дополнительный проверенный дневной каталог")
    parser.add_argument("--history-sha256", help="ожидаемый SHA-256 дополнительной истории")
    args = parser.parse_args()
    if (args.history is not None or args.history_sha256 is not None) and not (
        args.history and args.history_sha256 and args.input
    ):
        parser.error("С доверенным каталогом нужны --history, --history-sha256 и --input")
    if args.sample:
        sys.stdout.buffer.write(encode(example()))
        return
    if args.summary:
        summary()
        return
    kit = release(history=args.history, history_sha=args.history_sha256)
    if args.check:
        sys.stdout.buffer.write(encode(check(kit), pretty=True))
    elif args.input is not None:
        with (
            nullcontext(sys.stdin.buffer) if args.input == "-" else Path(args.input).open("rb")
        ) as source:
            for doc in forecasts(source, kit):
                sys.stdout.buffer.write(encode(doc))
                sys.stdout.buffer.flush()
    else:
        demo(kit)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Проверка остановлена. {exc}")
