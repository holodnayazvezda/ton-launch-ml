"""One offline TON V3+ forecast from the example, two raw pages or SQLite."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("Нужен Python 3.11 или новее.")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.dont_write_bytecode = True


def example(age):
    """Use only the prepared prefix. No precomputed predictions or outcomes."""
    import ton_final_core
    from ton_v3_plus import (
        arrivals_view,
        cash_view,
        demand_view,
        local_api,
        payoff_view,
        route_view,
    )

    inputs = json.loads((HERE / "example.json").read_bytes())
    if age == 15:
        view = inputs["first"]
        engine = cash_view.Predictor(preload=False)
        score = ton_final_core._score(engine._model, view)
        return local_api._early(engine._finish([score], [view], "archived_example"))
    prefix = inputs["second"]
    row = route_view.evaluate(
        payoff_view.load(),
        demand_view.params(),
        arrivals_view.load(),
        route_view.load(),
        prefix["launch"],
        prefix["events"],
    )
    return local_api._late(row)


def archive(args, session):
    sys.path.insert(0, str(HERE.parent))
    from collector.core import demo, store
    from collector.core.plan import address, load
    from ton_v2.market import token
    from ton_v3_plus.factory_cells import FACTORY

    plan = load(args.config or demo.CONFIG)
    factory_plan = load(args.factory_config) if args.factory_config else plan
    factory = store.read_page(factory_plan, args.factory_db or args.db, FACTORY)
    master = store.read_page(plan, args.db, address(args.account))
    store.check_forecast_window(factory, master, args.age)
    return session.forecast(
        factory.raw,
        master.raw,
        age=args.age,
        covered_until_utc_exclusive=master.job.end,
        expected_pages=(factory.checksum, master.checksum),
        expected_token_sha256=token(master.job.account),
    )


def predict(args):
    if not (args.files or args.db):
        return example(args.age)
    from ton_v3_plus.local_api import Session

    session = Session()
    if args.db:
        return archive(args, session)
    factory, master = args.files
    return session.forecast(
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
    for p in result.profiles:
        size = p.stake_nanoton / 1e9
        if not p.available:
            print(f"{size:5g}     {p.reason}")
        else:
            positive = None if p.marginals_consistent is False else p.p_positive
            print(f"{size:5g}   {percent(positive):>9}   {percent(p.p_loss20):>14}")
    if any(p.marginals_consistent is False for p in result.profiles):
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
