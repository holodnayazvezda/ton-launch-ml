"""One offline TON V3+ forecast from the example, two raw pages or SQLite."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("Нужен Python 3.11 или новее.")

# Directory execution (python3 model) does not add the repository to sys.path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True


def predict(args: argparse.Namespace):
    from model.forecast import Session, forecast_archive, forecast_example

    if args.db:
        return forecast_archive(
            args.db,
            args.account,
            age=args.age,
            config=args.config,
            factory_db=args.factory_db,
            factory_config=args.factory_config,
        )
    if not args.files:
        return forecast_example(args.age)
    factory, master = args.files
    return Session().forecast(
        factory.read_bytes(),
        master.read_bytes(),
        age=args.age,
        covered_until_utc_exclusive=args.until,
    )


def display(result):
    def percent(x):
        return "—" if x is None else f"{x:.2%}"

    print(f"TON V3+ · Uranus 3.1 · +{result.clock[0]} с · без отправки ордеров")
    if result.reason:
        print("Прогноз недоступен ·", result.reason)
        return
    if result.policy_state:
        reason = {"nonpositive_estimate": "нет положительной оценки доходности"}.get(
            result.policy_reason, result.policy_reason
        )
        print("Решение", result.policy_state, "·", reason)
        if result.policy_stake_nanoton:
            print(f"Сумма для наблюдения {result.policy_stake_nanoton / 1e9:g} TON")
    else:
        print("Отдельная оценка на +80 с. Решение о входе не принимается.")
    print("  TON     P(плюс)   P(потеря ≥20%)")
    for profile in result.profiles:
        size = profile.stake_nanoton / 1e9
        if not profile.available:
            print(f"{size:5g}     {profile.reason}")
        else:
            positive = (
                None if profile.marginals_consistent is False else profile.p_positive
            )
            print(
                f"{size:5g}   {percent(positive):>9}   {percent(profile.p_loss20):>14}"
            )
    if any(profile.marginals_consistent is False for profile in result.profiles):
        print("Прочерк означает, что оценки для этой суммы не согласуются.")
    if result.demand:
        print(
            "Вероятность покупки другим адресом",
            percent(result.demand.blended_probability),
        )


def main():
    parser = argparse.ArgumentParser(
        description="TON V3+ · без аргументов запускается пример"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--files", type=Path, nargs=2, metavar=("FACTORY", "MASTER"))
    source.add_argument("--db", type=Path, help="База SQLite сборщика")
    parser.add_argument("--age", type=int, choices=(15, 80), default=15)
    parser.add_argument(
        "--until", type=int, help="Исключающая граница окна в Unix-секундах"
    )
    parser.add_argument("--account", help="Адрес master для --db")
    parser.add_argument("--config", type=Path, help="План сборщика для --db")
    parser.add_argument("--factory-db", type=Path)
    parser.add_argument("--factory-config", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if bool(args.files) != (args.until is not None):
        parser.error("--files и --until используются вместе")
    if bool(args.db) != (args.account is not None):
        parser.error("--db и --account используются вместе")
    if not args.db and (args.config or args.factory_db or args.factory_config):
        parser.error("Настройки архива требуют --db")
    if args.factory_config and not args.factory_db:
        parser.error("--factory-config требует --factory-db")
    result = predict(args)
    if args.json:
        print(
            json.dumps(result.as_dict(), ensure_ascii=False, allow_nan=False, indent=2)
        )
    else:
        display(result)
    return 0 if result.available else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ImportError as exc:
        sys.exit(
            f"Не загрузился {exc.name}. Для своих данных установите model/requirements.txt."
        )
    except (
        OSError,
        sqlite3.Error,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
    ) as exc:
        sys.exit(f"Не удалось получить прогноз. {exc}")
