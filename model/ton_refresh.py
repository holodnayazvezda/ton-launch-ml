"""Локальные прогнозы TON Uranus v3.1 по первым 15 или 30 секундам. Без заявок."""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import ton_sizes as previous
from tonml import lab_first15_prices as early
from tonml import lab_size_refresh as daily
from tonml.core import HOME, TON, digest, encode, iso, read, require
from tonml.inference import decode

MODEL15 = "3051acad56fe210c5dfe563c831786374516e6ead647c1436bb247b968a93b08"
MODEL30 = "4b01d10901dcc9879adc659c340848e02bac520d519d064890f1fadf6e58c260"
AMOUNT = "a7eb921cb4081f7d922601168fae25527919f0af749fc04455b52785bb73eb83"
CALIBRATED = "29539aedf84090bd2222200ccae2752afb65bd85c436d8efdeb7ec9df096b0ea"
MINUTES = HOME / "lab_refresh_examples"
KEYS = early.KEYS
AGES = (15, 30)
MAX_BYTES = 16 * 1024 * 1024


def release(age, *, history=None, history_sha=None):
    require(type(age) is int and age in AGES, "Выберите возраст 15 или 30 секунд")
    module, pin = (early, MODEL15) if age == 15 else (daily, MODEL30)
    return module.load(pin, history=history, history_sha=history_sha)


def predict(payload, kit, age):
    require(type(age) is int and age in AGES, "Ожидался срез 15 или 30 секунд")
    if age == 15:
        result = early.forecast(payload, kit)
        require(
            result["version"] == MODEL15 and result["clock_seconds"] == [15, 20, 80],
            "Неверная версия ранней модели",
        )
    else:
        result = daily.forecast(payload, kit)
        require(
            result["version"] == MODEL30 and result["clock_seconds"] == [30, 35, 90, 95, 215],
            "Неверная версия 30-секундной модели",
        )
    require(
        result["execution_allowed"] is result["delivery_verified"] is False
        and result["conditional_payout"] is True
        and result["age"] == age
        and result["t0"] + age == result["through_utc_exclusive"]
        and set(result["profiles"]) == set(KEYS),
        "Изменился формат расчёта",
    )
    return result


def forecasts(stream, kit, age):
    count = 0
    while raw := stream.readline(MAX_BYTES + 1):
        count += 1
        require(len(raw) <= MAX_BYTES, f"Строка {count} превышает 16 МиБ")
        try:
            yield predict(decode(raw), kit, age)
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            ArithmeticError,
            RecursionError,
        ) as err:
            raise ValueError(f"Ошибка строки {count}. {err}") from err
    require(count > 0, "Вход пуст")


def historical(age):
    if age == 30:
        d = previous.daily_summary()
        return {
            z: {
                "probability": d["metrics"]["overall"]["stakes"][z]["network"],
                "december": d["metrics"]["december"]["stakes"][z]["network"],
                "attempts": d["decisions"][z]["all"]["attempts"],
                "stress_nt": d["decisions"][z]["all"]["stress_nt"],
                "december_nt": d["decisions"][z]["december"]["stress_nt"],
            }
            for z in KEYS
        }
    require(age == 15, "Только 15 и 30 секунд")
    folders = [HOME / key for key in ("lab_first15_amount", "lab_first15_transfer")]
    models = [
        read(base / "seal.json", pin)
        for base, pin in zip(folders, (AMOUNT, CALIBRATED), strict=True)
    ]
    docs = [
        read(base / "report.json", k["report"]) for base, k in zip(folders, models, strict=True)
    ]
    require(
        models[1]["parent"] == AMOUNT
        and all(
            d["execution_allowed"] is False
            and d["historical_only"] is True
            and d["held"] == 9891
            and d["plan"] == k["plan"]
            for d, k in zip(docs, models, strict=True)
        ),
        "Не совпали протоколы исторической проверки",
    )
    money = docs[0]["evaluation"]["conditional"]["costs"]
    market = docs[1]["evaluation"]["conditional"]["probability"]
    out = {}
    for z in KEYS:
        s = money[z]["continue_under_stress"]["slices"]
        out[z] = {
            "probability": market["all"]["stakes"][z]["network"],
            "december": market["december"]["stakes"][z]["network"],
            "attempts": s["all"]["attempts"],
            "stress_nt": s["all"]["stress_nt"],
            "december_nt": s["december"]["stress_nt"],
        }
    return out


def summary(age, *, as_json=False):
    entries = historical(age)
    if as_json:
        sys.stdout.buffer.write(
            encode(
                {
                    "age": age,
                    "clock_seconds": [15, 20, 80] if age == 15 else [30, 35, 90, 95, 215],
                    "historical_only": True,
                    "conditional_payout": True,
                    "execution_allowed": False,
                    "delivery_verified": False,
                    "model": "transfer" if age == 15 else "network",
                    "folds_daily": 154,
                    "holdout_end_exclusive": "2026-12-28T00:00:00Z",
                    "probability_target": "p_confirmed_up20",
                    "stress_units": "nanoton",
                    "stake_units": "nanoton",
                    "stake_scenarios": entries,
                }
            )
        )
        return
    route = (
        "фиксированный выход +80 с, скорректированный прогноз"
        if age == 15
        else "адаптивный выход +95 или +215 с"
    )
    print(f"Архив до 28 декабря · 154 дневных среза · решение +{age} с · {route}")
    print(
        "Суммы относятся к разным сценариям одного запуска. Каждый сценарий оценивается отдельно."
    )
    print(
        f"{'TON':>5} {'Запуски':>8} {'+20%':>6} {'Ожид.':>8} {'AP':>8} {'Log loss':>10} {'Brier':>10} {'Попытки':>8} {'Стресс TON':>12} {'Декабрь':>10}"
    )
    for z, r in entries.items():
        p = r["probability"]
        print(
            f"{int(z) / TON:5.1f} {p['n']:8} {p['positive']:6} {p['expected']:8.2f} {p['ap']:8.5f} {p['log_loss']:10.6f} {p['brier']:10.6f} {r['attempts']:8} {r['stress_nt'] / TON:+12.4f} {r['december_nt'] / TON:+10.4f}"
        )
    print(
        "Симуляция с условными выплатами и повышенными расходами. В столбце «Декабрь» указан итог в TON."
    )
    print(
        "Попытки определяет отдельный денежный балл. Неподтверждённая позиция списывается полностью, расчёт продолжается."
    )
    print(
        "Выборка использовалась для исследования нескольких гипотез. Доставку сигнала и исполнение эти числа не доказывают."
    )


def records():
    # The included corpus is built from a complete, verified, post-publication
    # archive. It contains only authentic inputs and hashes of the saved outputs.
    from ton_refresh_example import PIN

    seal = read(MINUTES / "seal.json", PIN)
    sample_plan = read(MINUTES / "plan-v2.json", seal["plan"])
    require(
        seal["versions"] == [MODEL15, MODEL30]
        and sample_plan["versions"] == seal["versions"]
        and sample_plan["code"]["ton_refresh.py"] == digest(__file__)
        and sample_plan["schema"] == "ton-refresh-examples-v2"
        and seal["window"] in sample_plan["windows"]
        and seal["execution_allowed"] is False
        and seal["delivery_verified"] is False
        and type(seal["count"]) is int
        and seal["count"] > 0
        and type(seal["sample_index"]) is int
        and 0 <= seal["sample_index"] < seal["count"],
        "Неверный паспорт контрольных данных",
    )
    data = (MINUTES / "prefixes.jsonl").read_bytes()
    require(sha256(data).hexdigest() == seal["prefixes"], "Изменены контрольные префиксы")
    wires = data.splitlines()
    require(len(wires) == seal["count"], "Не все контрольные строки на месте")
    samples = [decode(raw) for raw in wires]
    require(
        len({p["launch"]["account"] for p in samples}) == len(wires)
        and all(
            p["launch"]["activation_utc"] >= daily.AFTER
            and p["through_utc_exclusive"] == p["launch"]["activation_utc"] + 30
            for p in samples
        ),
        "Неверная граница данных или повторный запуск",
    )
    return seal, samples


def example(age):
    require(type(age) is int and age in AGES, "Выберите момент прогноза")
    seal, rows = records()
    return early.m.m.e.truncate(rows[seal["sample_index"]], age)


def check():
    seal, rows = records()
    result = {
        "execution_allowed": False,
        "delivery_verified": False,
        "window": seal["window"],
        "launches": len(rows),
        "verified": {},
    }
    for age in AGES:
        kit = release(age)
        acc = sha256()
        for row in rows:
            output = predict(row, kit, age)
            bounded = early.m.m.e.truncate(row, age)
            require(predict(bounded, kit, age) == output, "Прогноз зависит от будущих событий")
            acc.update(encode(output))
        require(acc.hexdigest() == seal["outputs"][str(age)], "Изменился вывод модели")
        result["verified"][str(age)] = {
            "profiles": len(rows) * len(KEYS),
            "sha256": acc.hexdigest(),
        }
    return result


def number(value, percentage=True):
    if value is None:
        return "—"
    return f"{value:.3%}" if percentage else f"{value:.4f}"


def display(out):
    age = out["age"]
    print(f"{iso(out['t0'])}  {out['jetton']}")
    print(
        f"Возраст {age} с · вход +{age + 5} с · лимит +5% · история участников {out['history_status']}"
    )
    print(
        f"{'TON':>5} {'Статус':>20} {'P(+20%)':>10} {'P(−20%)':>10} {'P(отказ)':>10} {'P(неясно)':>11} {'Балл':>9}"
    )
    for z in KEYS:
        card = out["profiles"][z]
        p = card["transfer"] if age == 15 else card
        print(
            f"{int(z) / TON:5.1f} {card['status']:>20} {number(p['p_confirmed_up20']):>10} {number(p['p_confirmed_down20']):>10} {number(p['p_refusal']):>10} {number(p['p_unsupported']):>11} {number(card['positive_cash_weight_share'], False):>9}"
        )
    print("Балл учитывает размер выигрышей и потерь. Его нельзя считать вероятностью роста.")
    print("Исследовательская модель. Отправка заявок отключена.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--input", metavar="JSONL", help="файл с одним префиксом на строку или - для stdin"
    )
    modes.add_argument("--sample", action="store_true", help="показать одну закрытую запись JSON")
    modes.add_argument("--check", action="store_true", help="проверить оба выпуска на одном архиве")
    modes.add_argument(
        "--summary", action="store_true", help="показать метрики отложенных запусков"
    )
    modes.add_argument(
        "--demo", action="store_true", help="таблица на одном реальном архивном запуске"
    )
    parser.add_argument(
        "--age", type=int, choices=AGES, default=15, help="возраст решения в секундах"
    )
    parser.add_argument("--history", type=Path, help="внешний проверенный снимок истории")
    parser.add_argument("--history-sha256", help="доверенный SHA-256 истории")
    parser.add_argument("--json", action="store_true", help="вывести --summary в формате JSON")
    parser.add_argument(
        "--table", action="store_true", help="при --input вывести таблицу вместо JSONL"
    )
    args = parser.parse_args()
    if args.table and not args.input:
        parser.error("--table требует --input")
    if args.json and not args.summary:
        parser.error("--json применяется к --summary, при --input результат уже в JSONL")
    if (args.history is not None or args.history_sha256 is not None) and not (
        args.history and args.history_sha256 and args.input
    ):
        parser.error("Вместе укажите --input, --history и --history-sha256")
    if args.summary:
        summary(args.age, as_json=args.json)
    elif args.sample:
        sys.stdout.buffer.write(encode(example(args.age)))
    elif args.check:
        sys.stdout.buffer.write(encode(check(), pretty=True))
    else:
        kit = release(args.age, history=args.history, history_sha=args.history_sha256)
        if args.input is not None:
            with (
                nullcontext(sys.stdin.buffer) if args.input == "-" else Path(args.input).open("rb")
            ) as source:
                for doc in forecasts(source, kit, args.age):
                    if args.table:
                        display(doc)
                    else:
                        sys.stdout.buffer.write(encode(doc))
                        sys.stdout.buffer.flush()
        else:
            display(predict(example(args.age), kit, args.age))


if __name__ == "__main__":
    for channel in (sys.stdout, sys.stderr):
        if hasattr(channel, "reconfigure"):
            channel.reconfigure(encoding="utf-8")
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, ImportError) as exc:
        sys.exit(f"Проверка остановлена. {exc}")
