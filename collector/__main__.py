"""Manage disjoint historical TON Center archives. Only start uses the network."""

from __future__ import annotations

import argparse
import csv
import json
import signal
import sqlite3
import sys
import threading
from pathlib import Path

if sys.version_info < (3, 11):  # noqa: UP036
    sys.exit("Нужен Python 3.11 или новее.")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from collector.core import demo, store, transport, worker
from collector.core.plan import DEFAULT_CONFIG, ArchiveError, address, load, utc


def parse_args(argv):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="action", required=True)
    for name, help_text in (
        (
            "plan",
            "Validate the roster and show the partition without contacting TON Center",
        ),
        ("demo", "Collect, merge and export two recorded pages offline"),
        ("start", "Download or resume one shard, Ctrl+C to stop"),
        ("status", "Read progress without validating payloads"),
        ("check", "Validate the whole archive offline"),
        ("merge", "Check and merge shards into a new archive"),
        ("export", "Export one complete response for the --files interface"),
        (
            "discover",
            "Decode Uranus Factory deployments from an archive into a new CSV",
        ),
    ):
        subparser = commands.add_parser(name, help=help_text, allow_abbrev=False)
        if name != "demo":
            subparser.add_argument(
                "--config",
                type=Path,
                default=DEFAULT_CONFIG,
                help="Dataset and worker TOML",
            )
        if name in {"start", "demo"}:
            subparser.add_argument(
                "--directory", type=Path, required=True, help="Local output directory"
            )
        if name == "start":
            subparser.add_argument(
                "--multi-key",
                action="store_true",
                help="Use TONCENTER_KEYS_1_8 or enter eight slots privately. A dash disables a slot.",
            )
            subparser.add_argument(
                "--shard", type=int, required=True, help="One-based shard number"
            )
        if name in {"status", "check", "export", "discover"}:
            subparser.add_argument("--db", type=Path, required=True)
        if name in {"merge", "export", "discover"}:
            subparser.add_argument(
                "--output",
                type=Path,
                required=True,
                help="New file (never overwritten)",
            )
        if name == "export":
            subparser.add_argument("--account", required=True, help="TON raw address")
        if name == "discover":
            subparser.add_argument(
                "--seconds", type=int, default=1800, help="Seconds after Factory launch"
            )
        if name == "merge":
            subparser.add_argument("--allow-partial", action="store_true")
            subparser.add_argument("parts", nargs="+", type=Path)
    return cli.parse_args(argv or ["--help"])


def log(message):
    print(message, file=sys.stderr, flush=True)


def main(argv):
    args = parse_args(argv)
    stop = threading.Event()
    if args.action == "demo":
        report = demo.run(args.directory, stop, log)
    elif args.action == "discover":
        # Only this command uses the canonical decoder from the model.
        from collector.core.discover import roster

        try:
            count = roster(args.config, args.db, args.output, args.seconds)
        except ImportError as exc:
            raise ArchiveError(
                "Для discover нужны model/engine и пакеты из collector/requirements.txt."
            ) from exc
        report = {"deployments": count, "network_requests": 0}
    else:
        plan = load(args.config)
        if args.action == "plan":
            report = dict(
                plan=plan.fingerprint,
                jobs=len(plan.jobs),
                start_utc=utc(min(job.start for job in plan.jobs)),
                end_utc_exclusive=utc(max(job.end for job in plan.jobs)),
                shards={
                    shard_id: len(plan.part(shard_id))
                    for shard_id in range(1, plan.shards + 1)
                },
                threads=plan.threads,
                requests_per_second=plan.requests_per_second,
                limit_mib=plan.limit_mib,
                network_requests=0,
            )
        elif args.action == "start":
            plan.part(args.shard)
            path = args.directory / f"part-{args.shard:03}.sqlite3"
            with transport.clients(plan.threads, args.multi_key) as clients:
                # Install after hidden input. Ctrl+C stops new jobs and drains the writer.
                for sig in (signal.SIGINT, signal.SIGTERM):
                    signal.signal(sig, lambda *_: stop.set())
                return worker.run(plan, args.shard, path, clients, stop, log=log)
        elif args.action == "merge":
            report = store.merge(
                plan, args.parts, args.output, partial=args.allow_partial
            )
        elif args.action == "export":
            report = store.export_page(
                plan, args.db, address(args.account), args.output
            )
        else:
            report = store.inspect(args.db, plan, check=args.action == "check")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except ArchiveError as exc:
        log(str(exc))
        raise SystemExit(2) from None
    except (
        OSError,
        EOFError,
        KeyError,
        ValueError,
        TypeError,
        RuntimeError,
        sqlite3.Error,
        csv.Error,
    ) as exc:
        log(
            f"{type(exc).__name__}. Проверьте конфигурацию, имена файлов и свободное место."
        )
        raise SystemExit(2) from None
