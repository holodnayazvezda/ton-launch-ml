"""Decode a verified Uranus Factory archive into one time window per token, offline."""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "model")]
sys.dont_write_bytecode = True

from collectors import demo, store
from collectors.pages import unpack
from collectors.plan import ArchiveError, load, require, utc


def roster(config, db, output, seconds):
    from ton_v3_plus.factory_cells import FACTORY, decode

    require(0 < seconds <= 2**32 - 1, "Интервал должен быть положительным числом секунд.")
    plan = load(config)
    with store.reader(db) as con:
        shard, _, _ = store.identity(con, plan)
        jobs = plan.part(shard) if shard else plan.jobs
        factory = next((job for job in jobs if job.account == FACTORY), None)
        require(factory, "В плане нет Uranus Factory.")
        launches = {}

        def scan(work, page):
            if work.job != factory or not page.count:
                return
            rows, found = decode(unpack(page.payload), factory.start, factory.end)
            require(len(rows) == page.count, "Не совпала длина страницы.")
            for account, (launch, _) in found.items():
                require(account not in launches, "Повтор адреса в развёртываниях.")
                launches[account] = launch["factory_tx"]["chain_utc"]

        pending = store.verify(con, jobs, scan)
        require(all(w.job != factory for w in pending), "Сбор Factory ещё не завершён.")
    require(launches, "В этом окне нет подтверждённых развёртываний Uranus v3.1.")
    result = []
    for account, stamp in sorted(launches.items(), key=lambda item: (item[1], item[0])):
        require(stamp + seconds < 2**32, "Окно вне допустимого диапазона TON.")
        result.append((account, utc(stamp), utc(stamp + seconds)))
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["account", "start_utc", "end_utc"])
        writer.writerows(result)
    return len(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=demo.CONFIG, help="Original Factory plan")
    parser.add_argument("--db", type=Path, required=True, help="Verified shard or merged archive")
    parser.add_argument("--output", type=Path, required=True, help="New CSV for a second plan")
    parser.add_argument(
        "--seconds", type=int, default=1800, help="Time from Factory message, default 1800"
    )
    args = parser.parse_args()
    count = roster(args.config, args.db, args.output, args.seconds)
    print(f"Uranus v3.1 · адресов {count} · отсчёт от Factory · запросов в сеть 0")


if __name__ == "__main__":
    try:
        main()
    except ArchiveError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from None
    except ImportError:
        print("Нужны macOS или Linux и зависимости из requirements.txt.", file=sys.stderr)
        raise SystemExit(2) from None
    except (
        OSError,
        sqlite3.Error,
        csv.Error,
        KeyError,
        ValueError,
        TypeError,
        RuntimeError,
    ) as exc:
        print(
            f"{type(exc).__name__}. Проверьте конфигурацию, архив и путь к новому файлу.",
            file=sys.stderr,
        )
        raise SystemExit(2) from None
