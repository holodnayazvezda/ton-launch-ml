"""Run one offline forecast directly from two verified collector pages."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "module/src")]
sys.dont_write_bytecode = True

from collector.core import demo, store
from collector.core.plan import ArchiveError, address, load


def score(config, db, account, age, factory_config=None, factory_db=None):
    from ton_v2.market import token
    from ton_v3_plus.factory_cells import FACTORY
    from ton_v3_plus.local_api import Session

    plan = load(config)
    factory_plan = load(factory_config) if factory_config else plan
    factory = store.read_page(factory_plan, factory_db or db, FACTORY)
    master = store.read_page(plan, db, address(account))
    store.check_forecast_window(factory, master, age)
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
        print("Установите зависимости из module/requirements.txt.", file=sys.stderr)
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
