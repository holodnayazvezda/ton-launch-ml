"""Ранний прогноз для жетонов TON Uranus v3.1. Работает локально, торговля отключена."""

from __future__ import annotations

import argparse
import io
import sys
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

from tonml import lab_entry_dec28 as day
from tonml.core import HOME, digest, encode, iso, read, require
from tonml.inference import decode

review = day.review
engine = review.m
VERSION = "c1a05fc88852e6b245277aefeeba961632b4eee0450b0e800daefacffdf6faf0"
ARCHIVE = "603a0152dee4bc517f86ce34d6fcff195d82a8c2fcc47707fca21532abfd41d6"
DEMO = "20261228T000000Z_20261228T060000Z"
MAX_BYTES = 16 * 1024 * 1024


def release(*, history=None, history_sha=None):
    require(review.VERSION == VERSION, "Несовместимая версия модели")
    return engine.load(VERSION, history=history, history_sha=history_sha)


def day_data():
    proof = read(day.BASE / "seal.json", ARCHIVE)
    spec = day.design()
    expected = read(day.BASE / "report.json", proof["report"])
    require(
        day.PLAN == proof["plan"] == expected["plan"]
        and digest(day.__file__) == proof["code"]
        and digest(review.__file__) == proof["review"]
        and expected["post_hoc"]
        and not expected["execution_allowed"]
        and expected["metrics"]["version"] == VERSION,
        "Изменился контрольный набор",
    )
    return proof, spec, expected


def archived():
    return io.BytesIO(day.data(DEMO, day_data()[1]))


def historical():
    docs = {}
    for folder, pin in (("lab_early_fit", engine.CONTROL), ("lab_early_history", engine.TRAIN)):
        root = HOME / folder
        seal = read(root / "seal.json", pin)
        doc = read(root / "report.json", seal["report"])
        require(
            doc["historical_only"] is True
            and doc["execution_allowed"] is False
            and doc["plan"] == seal["plan"],
            "Изменился отчёт по разработке",
        )
        docs[folder] = doc["arms"]
    return docs


def forecasts(stream, kit, age):
    number = 0
    while line := stream.readline(MAX_BYTES + 1):
        number += 1
        require(len(line) <= MAX_BYTES, f"Строка {number} длиннее 16 МиБ")
        try:
            prefix = decode(line)
            result = engine.forecast(prefix, kit, age)
            require(
                result["version"] == VERSION and result["execution_allowed"] is False,
                "Изменилась версия модели",
            )
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            ArithmeticError,
            RecursionError,
        ) as err:
            raise ValueError(f"Ошибка прогноза в строке {number}. {err}") from err
        yield result
    require(number, "Пустой вход")


def check(kit):
    seal, spec, expected = day_data()
    blocks = day.forecast_archive(spec, kit)
    predictions = [row for batch in blocks.values() for row in batch]
    # Open labels only after forecasting every archive input.
    raw = (day.BASE / "scores.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == seal["scores"], "Изменились архивные ответы")
    tape = [decode(line) for line in raw.splitlines()]
    for row, saved in zip(predictions, tape, strict=True):
        require(row == {k: saved[k] for k in row}, "Прогноз не совпал с контрольным ответом")
    actual = day.summarize(tape, {key: len(rows) for key, rows in blocks.items()})
    require(encode(actual) == encode(expected), "Изменились результаты проверки")
    # Also validate both dated contexts, even though only the first was valid on the demo date.
    contexts = []
    for info in kit.ledgers:
        ready = max(info["cutoff"] + 61, info["published_ns"] // 1_000_000_000 + 1)
        snap = engine.ledger_at(kit, ready)
        require(snap.pin == info["pin"], "Неверный снимок участников")
        contexts.append(snap.context())
    stats = actual["metrics"]["conditional"]
    return {
        "version": VERSION,
        "execution_allowed": False,
        "post_hoc": True,
        "activations": len(tape),
        "reproduced_forecasts": 2 * len(tape),
        "contexts": contexts,
        "by_age": {
            k: {
                "scores": stats[k]["scores"],
                "paper_attempts": stats[k]["strict_signed"]["attempts"],
            }
            for k in review.AGES
        },
    }


def summary():
    docs = historical()
    print("TON · семь отложенных периодов · виртуальный вход 1 TON · лимит +5%")
    print("Сравнивайте прогнозы внутри одного срока. Для каждого срока свои исходы.")
    print(f"{'Входы':23} {'Цель':>10} {'Ожид.':>7} {'Log loss':>10} {'Brier':>10} {'AP':>9}")
    for age in review.AGES:
        for folder, name in (("lab_early_fit", "рынок"), ("lab_early_history", "с участниками")):
            d = docs[folder][age]["metrics"]["overall"]["network"]
            title = f"{age} с, {name}"
            count = f"{d['positive']}/{d['n']}"
            print(
                f"{title:23} {count:>10} {d['expected']:7.2f} {d['log_loss']:10.6f} {d['brier']:10.6f} {d['ap']:9.5f}"
            )
    decision = docs["lab_early_history"]["30"]["decisions"]["signed"]
    print("\nДенежный балл по 30 секундам выше 0,5 · стресс с расходами")
    for k, name in (
        ("all", "Вся оценка после прогрева"),
        ("december", "Декабрь"),
        ("strict_slot", "Ожидание до 1 025 с"),
    ):
        x = decision[k]
        amount = x["by_cost"]["extra_pair_cost"]["open_loss_nt"][0] / 1e9
        print(f"{name:28} попытки {x['attempts']} · от +20% {x['hits']} · {amount:+.3f} TON")
    lower = decision["sensitivity"]["without_best_launch_nt"] / 1e9
    print(f"Без лучшей попытки {lower:+.3f} TON. Выборка мала, устойчивость не подтверждена.")
    s = day_data()[2]["metrics"]
    print(f"Архив за 28 декабря · {s['n']} запусков · только проверка воспроизводимости")
    for age in review.AGES:
        a = s["conditional"][age]
        print(
            f"{age} с · подтверждений {a['scores']['market']['positive']} · попыток по баллу {a['strict_signed']['attempts']}"
        )
    print("Торговля отключена.")


def demo(kit, age):
    row = next(
        x
        for x in forecasts(archived(), kit, age)
        if x["status"] == "ok" and x["history_status"] == "ok"
    )
    p = row["market_probabilities"]
    print(f"TON · {age} секунд наблюдения · архивный пример")
    print("Активация", iso(row["t0"]))
    print("Жетон", row["jetton"])
    print(f"Виртуальный вход 1 TON на секунде {row['clock_seconds'][1]} при допуске цены +5%")
    print(f"Оценка шанса получить от +20% по нижней границе    {p['up20_low']:.4%}")
    print(f"Оценка риска потерять от 20% при любом исполнении  {p['down20_low']:.4%}")
    print(f"Вероятность полного отказа                        {p['miss']:.4%}")
    print(f"Вероятность неопределённого выхода                {p['unsupported']:.4%}")
    print(
        f"Денежный балл с историей покупателей              {row['positive_cash_weight_share']:.6f}"
    )
    print("Балл измеряет долю положительных весов. Порог для проверки строго выше 0,5.")
    print("Условная симуляция. Доставка в срок не проверена. Реальные сделки отключены.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="пример на первом доступном запуске")
    modes.add_argument(
        "--summary", action="store_true", help="показать метрики разработки и стрессовый результат"
    )
    modes.add_argument(
        "--check", action="store_true", help="пересчитать 330 прогнозов и обе версии меток"
    )
    modes.add_argument(
        "--input", metavar="JSONL", help="файл первых 30 секунд или минут, знак - для stdin"
    )
    parser.add_argument(
        "--age", choices=engine.AGE, type=int, help="длина наблюдения, по умолчанию 30"
    )
    parser.add_argument("--history", type=Path, help="дополнительный проверенный дневной каталог")
    parser.add_argument("--history-sha256", help="ожидаемый SHA-256 дополнительной истории")
    args = parser.parse_args()
    if args.age is not None and (args.summary or args.check):
        parser.error("Проверка и сводка всегда используют оба срока")
    if (args.history is not None or args.history_sha256 is not None) and not (
        args.history and args.history_sha256 and args.input
    ):
        parser.error("Для замены снимка укажите --input, --history и --history-sha256")
    if args.summary:
        summary()
        return
    kit = release(history=args.history, history_sha=args.history_sha256)
    if args.check:
        print(encode(check(kit), pretty=True).decode(), end="")
    elif args.input is not None:
        with (
            nullcontext(sys.stdin.buffer) if args.input == "-" else Path(args.input).open("rb")
        ) as source:
            for doc in forecasts(source, kit, args.age or 30):
                sys.stdout.buffer.write(encode(doc))
                sys.stdout.buffer.flush()
    else:
        demo(kit, args.age or 30)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError) as exc:
        sys.exit(f"Проверка остановлена. {exc}")
