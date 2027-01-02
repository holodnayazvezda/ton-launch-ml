"""Forecast an offline Uranus launch from the bundled example, TON pages or SQLite."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("Нужен Python 3.11 или новее.")

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True


def read_page(path: Path) -> bytes:
    from model.engine.chain.activation import MAX_BODY

    if (
        path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= MAX_BODY
    ):
        raise ValueError("Нужен обычный непустой файл размером до 8 МБ.")
    with path.open("rb") as stream:
        return stream.read(MAX_BODY + 1)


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
        read_page(factory),
        read_page(master),
        age=args.age,
        covered_until_utc_exclusive=args.until,
    )


def percent(x: float | None) -> str:
    if x is None:
        return "—"
    if 0 < x < 0.0001:
        return "<0.01%"
    if 0.9999 < x < 1:
        return ">99.99%"
    return f"{x:.2%}"


def display_stage(result) -> None:
    observed, entry, reference = result.clock
    print(
        f"\nНаблюдение +{observed} с · вход +{entry} с · расчёт для выхода +{reference} с"
    )
    if result.reason:
        print("Прогноз недоступен ·", result.reason)
        return
    print("   TON    P(плюс)    P(≥ +20%)    P(≤ −20%)    P(нет входа)")
    for p in result.profiles:
        size = p.stake_nanoton / 1e9
        if not p.available:
            print(f"{size:6g}    {p.reason}")
            continue
        positive = None if p.marginals_consistent is False else p.p_positive
        print(
            f"{size:6g}   {percent(positive):>8}   {percent(p.p_net20):>10}"
            f"   {percent(p.p_loss20):>10}   {percent(p.p_miss):>13}"
        )
    if any(p.marginals_consistent is False for p in result.profiles):
        print("Прочерк в P(плюс) означает несогласованные оценки для этой суммы.")
    if result.demand:
        print("Отдельная оценка спроса · вход не выбирается.")
        print(
            "Вероятность покупки другим адресом",
            percent(result.demand.blended_probability),
        )
        print("Чистый результат от +20% для этого сценария не оценивался.")
    if result.policy_state == "skip":
        reason = {
            "nonpositive_estimate": "нет положительной оценки доходности",
            "no_eligible_stake": "нет доступной суммы",
            "incoherent_reference": "нет согласованной оценки",
            "insufficient_win_score": "оценка шанса плюса не превышает 50% для подходящих сумм",
        }.get(result.policy_reason, result.policy_reason)
        print("Решение skip ·", reason)
    if proposal := result.proposal:
        print(
            f"Решение watch · {proposal.stake_nanoton / 1e9:g} TON · "
            f"вход +{proposal.entry_age_seconds} с · выход +{proposal.exit_age_seconds} с"
        )
        estimate = proposal.estimates_at_exit
        print(
            f"На выбранном выходе P(плюс) {percent(estimate.p_positive)} · "
            f"P(≥ +20%) {percent(estimate.p_net20)} · P(≤ −20%) {percent(estimate.p_loss20)}"
        )


def display(result) -> None:
    print("TON V3+ · Uranus 3.1 · MVP · симуляция без отправки ордеров")
    if result.opening:
        display_stage(result.opening)
    display_stage(result)
    if result.policy_weights_precede_launch is False:
        print("Архивный пример · веса зафиксированы позднее запуска.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TON V3+ · без аргументов запускается двухэтапный пример",
        allow_abbrev=False,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--files", type=Path, nargs=2, metavar=("FACTORY", "MASTER"))
    source.add_argument("--db", type=Path, help="База SQLite сборщика")
    parser.add_argument(
        "--age",
        type=int,
        choices=(1, 15, 80),
        help="Отдельный этап. Без флага для двух проверок нужны первые 15 секунд.",
    )
    parser.add_argument(
        "--until", type=int, help="Исключающая граница окна в Unix-секундах"
    )
    parser.add_argument("--account", help="Адрес master для --db")
    parser.add_argument("--config", type=Path, help="План сборщика для --db")
    parser.add_argument("--factory-db", type=Path, help="Отдельная база Factory")
    parser.add_argument("--factory-config", type=Path, help="Отдельный план Factory")
    parser.add_argument("--json", action="store_true", help="Вывести прогноз как JSON")
    args = parser.parse_args()
    if bool(args.files) != (args.until is not None):
        parser.error("--files и --until используются вместе")
    if bool(args.db) != (args.account is not None):
        parser.error("--db и --account используются вместе")
    if not args.db and (args.config or args.factory_db or args.factory_config):
        parser.error("Настройки архива требуют --db")
    if args.factory_config and not args.factory_db:
        parser.error("--factory-config требует --factory-db")
    return args


def main() -> int:
    args = parse_args()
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
            f"Не загрузился {exc.name}. Установите зависимости из model/requirements.txt."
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
