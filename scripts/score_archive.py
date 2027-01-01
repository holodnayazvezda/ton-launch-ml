"""Run one offline forecast directly from two verified collector pages."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "model")]
sys.dont_write_bytecode = True

from collectors import demo, store
from collectors.pages import decode
from collectors.plan import ArchiveError, address, load, require


def check_window(factory: store.ArchivedPage, master: store.ArchivedPage, age: int) -> None:
    """Check acquisition bounds even when no trades distinguish +15 from +80."""
    require(type(age) is int and age in (15, 80), "Нужен возраст 15 или 80 секунд.")
    require(factory.source == master.source, "Нельзя смешивать пример и сетевые результаты.")
    require(factory.count and master.count, "Пустая страница Factory или master.")
    require(factory.job.end <= master.job.end, "Период Factory выходит за границу наблюдения.")
    # Pages are ordered and checked against the plan in store.read_page.
    # The model independently verifies that this transaction is the activation.
    first = decode(master.raw)["transactions"][0]["now"]
    require(
        master.job.end == first + age,
        "Окно master должно заканчиваться ровно через указанный возраст после активации.",
    )


def score(config, db, account, age, factory_config=None, factory_db=None):
    from ton_v2.market import token
    from ton_v3_plus.factory_cells import FACTORY
    from ton_v3_plus.local_api import Session

    plan = load(config)
    factory_plan = load(factory_config) if factory_config else plan
    factory = store.read_page(factory_plan, factory_db or db, FACTORY)
    master = store.read_page(plan, db, address(account))
    check_window(factory, master, age)
    result = Session().forecast(
        factory.raw,
        master.raw,
        age=age,
        covered_until_utc_exclusive=master.job.end,
        expected_pages=(factory.checksum, master.checksum),
        expected_token_sha256=token(master.job.account),
    )
    return {
        **result.as_dict(),
        "network_requests": 0,
        "archive": {
            "source": master.source,
            "factory": provenance(factory, factory_plan),
            "master": provenance(master, plan),
        },
    }


def provenance(page, plan):
    return {
        "plan": plan.fingerprint,
        "start_utc": page.job.start,
        "end_utc_exclusive": page.job.end,
        "transactions": page.count,
        "sha256": page.checksum,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--db", type=Path, required=True, help="Master shard or merged database")
    parser.add_argument("--config", type=Path, default=demo.CONFIG, help="Master plan")
    parser.add_argument("--account", required=True, help="Raw token master address")
    parser.add_argument("--age", required=True, type=int, choices=(15, 80))
    parser.add_argument("--factory-db", type=Path, help="Separate Factory database")
    parser.add_argument("--factory-config", type=Path, help="Separate Factory plan")
    args = parser.parse_args()
    if args.factory_config and not args.factory_db:
        parser.error("--factory-config requires --factory-db")
    result = score(**vars(args))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if result["available"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ArchiveError as exc:
        print(str(exc), file=sys.stderr)
    except ImportError:
        print("Установите зависимости из requirements.txt.", file=sys.stderr)
    except (
        OSError,
        sqlite3.Error,
        csv.Error,
        KeyError,
        ValueError,
        TypeError,
        RuntimeError,
    ) as exc:
        print(f"{type(exc).__name__}. Проверьте конфигурацию, архив и сборку.", file=sys.stderr)
    raise SystemExit(2)
