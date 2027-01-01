"""CLI for the demand models and the separate local-history experiment."""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

from . import ladder, multihead_cli, pulse
from . import pulse_memory as memory
from .core import HOME, TON, encode, require
from .inference import decode
from .price_cli import DEMO, nanos
from .serving import records

ACTIONS = (
    "pulse",
    "pulse-report",
    "train-pulse",
    "pulse-memory",
    "pulse-memory-report",
    "train-pulse-memory",
)


def amount(text):
    n = nanos(text)
    if n not in ladder.SIZES:
        raise argparse.ArgumentTypeError("Use 0.1, 0.25, 0.5 or 1 TON")
    return n


def arguments(modes):
    for name in ("pulse", "pulse-memory"):
        requires = name == "pulse-memory"
        prediction = modes.add_parser(
            name,
            help="first-minute research model"
            + (" with prior wallet history" if requires else " with demand features"),
        )
        prediction.add_argument(
            "--variant", choices=memory.CANDIDATES if requires else (*pulse.TAGS, "vote")
        )
        prediction.add_argument("--amounts", nargs="+", type=amount, default=[TON], metavar="TON")
        prediction.add_argument("--input", help="a first-minute JSON file or - for stdin")
        prediction.add_argument("--run", type=Path)
        stream = prediction.add_mutually_exclusive_group()
        stream.add_argument("--json", action="store_true")
        stream.add_argument("--jsonl", action="store_true")
        report = modes.add_parser(
            name + "-report", help="compare AP and log loss under the frozen calendar"
        )
        report.add_argument("--run", type=Path)
        report.add_argument("--verify", action="store_true")
        report.add_argument("--json", action="store_true")
        training = modes.add_parser(
            "train-" + name, help="refit the frozen study locally from training data"
        )
        training.add_argument("--out", type=Path)


def show(doc):
    if doc.get("offline_only"):
        print("Офлайн-проверка по локальной истории участников.")
        if "history" in doc:
            view = doc["history"]
            print(
                f"История до {view['history_utc']} · {view['n']} запусков за 60 дней, "
                f"{view['week']} за 7 дней. Пропущено дней {view['excluded_days']}."
            )
            if view["stale"]:
                print("Со дня выпуска история не обновлялась. Учитывайте задержку архива.")
        if doc["status"] in ("missing_history", "history_out_of_range"):
            print("Нет подходящей истории на момент активации. Прогноз недоступен.")
            return
        if "support" in doc:
            info = doc["support"]
            print(
                "Отправитель встречался ранее"
                if info["known"]
                else "Отправитель не встречался в этом окне",
                f"· внешних покупателей {info['buyers']}",
            )
            if info["truncated"]:
                print("Учтены 24 крупнейших внешних покупателя.")
    multihead_cli.show(doc)


def main(opts):
    action = opts.action
    require(action in ACTIONS, "Invalid demand command")
    uses_memory = "memory" in action
    library = memory if uses_memory else pulse
    if action not in ("pulse", "pulse-memory"):
        if uses_memory:
            from . import pulse_memory_assess as qa
        else:
            from . import pulse_assess as qa
        if action.startswith("train-"):
            if uses_memory:
                from . import pulse_memory_fit as learn
            else:
                from . import pulse_fit as learn
            suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            folder = opts.out or HOME / "runs" / f"{action}-{suffix}"
            require(not folder.exists(), "Use a new folder for the refit")
            learn.run(folder)
            qa.show(qa.deliver(folder, build=True))
            print("Веса и оценки записаны в", folder)
            return
        card = qa.deliver(opts.run or library.BASE) if opts.verify else library.report(opts.run)
        if opts.json:
            print(encode(card, pretty=True).decode().strip())
        else:
            qa.show(card)
        return
    bundle = library.load(opts.variant, root=opts.run)
    path = opts.input or DEMO
    with nullcontext(sys.stdin.buffer) if path == "-" else open(path, "rb") as source:
        count = 0
        for line in records(source, opts.jsonl):
            doc = library.forecast(decode(line), bundle, amounts=opts.amounts)
            if opts.json or opts.jsonl:
                print(encode(doc, pretty=not opts.jsonl).decode().strip(), flush=True)
            else:
                show(doc)
            count += 1
        require(count, "No observations")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli.add_subparsers(dest="action", required=True))
    main(cli.parse_args())
