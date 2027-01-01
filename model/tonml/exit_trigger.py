"""State-dependent early sale. Historical labels only, not a live exit or a payout assumption."""

from __future__ import annotations

import argparse
import gzip
import json
from hashlib import sha256
from typing import NamedTuple

from . import exit_clock as fixed
from . import exit_trigger_engine as engine
from .core import HOME, TON, digest, encode, put, read, require, save
from .price_assess import unzip

BASE = HOME / "exit_trigger"
PLAN = "b87b4d74d0bc5217bd1b966c3a40fb53b8d044db330d67423a2aa8607e096e6a"
SEAL = "c00b818286e0b27db558528e0d25bd106b8bd37155933c4cc1afa242a648daaf"
LIMIT = 8_000_000
TRIGGER, EARLY, LATE = engine.TRIGGER, engine.EARLY, engine.LATE
FORECAST = fixed.dx
g = fixed.g


class Record(NamedTuple):
    key: str
    t0: int
    outcome: engine.Result
    early: g.Cell
    late: g.Cell


def design():
    spec = read(BASE / "plan.json", PLAN)
    direct, boxes = engine.exact, engine.cover
    inputs = {
        "orders": g.rb.TAPE_SHA,
        "states": g.surface.j.o.c.TAPE_SHA,
        "clocks": fixed.SEAL,
        "means": FORECAST.MEANS,
    }
    limits = {
        "states": direct.STATES,
        "transitions": direct.TRANSITIONS,
        "total": direct.LAUNCH,
        "brute": direct.BRUTE,
        "boxes": boxes.BOXES,
        "rank": boxes.RANK,
        "launch": boxes.LAUNCH,
    }
    require(
        spec["schema"] == "ton-exit-trigger-1"
        and spec["inputs"] == inputs
        and spec["limits"] == limits
        and spec["bootstrap"] == fixed.BOOTSTRAP
        and spec["n"] == g.N
        and spec["held"] == FORECAST.N
        and spec["clock"] == [g.rb.DECISION, g.rb.ENTRY, TRIGGER, EARLY, LATE]
        and (EARLY, LATE) == (fixed.EXITS[1], fixed.EXITS[-1])
        and spec["size"] == TON
        and spec["target_nt"] == engine.TARGET
        and spec["pair_cost"] == g.COST
        and spec["cap_bps"] == g.rb.CAP
        and spec["execution_allowed"] is spec["conditional_payout"] is False,
        "Changed post-purchase trigger",
    )
    return spec


def validate(item):
    q = item.outcome
    require(
        type(q.entries) is type(q.misses) is int
        and q.entries > 0
        and 0 <= q.misses <= q.entries
        and q.status in g.STATUS
        and q.prefix in ("miss", "unavailable", "fixed", "exact", "boxes", "unknown")
        and q.support in ("uniform", "open", "exact", "ranked", "boxes", "hull", "miss", "unavailable"),
        "Invalid conditional outcome",
    )
    for old in (item.early, item.late):
        require(
            old.allowed == q.allowed and old.misses * q.entries == q.misses * old.ranks,
            "Price refusal changed",
        )
    if not q.allowed:
        require(
            q.trigger == q.prefix == q.support == "unavailable" and q.low is q.high is None,
            "Ineligible entry has an outcome",
        )
        return
    if q.status == "miss":
        require(
            q.trigger == q.prefix == q.support == "miss"
            and q.entries == q.misses
            and q.low == q.high == 0,
            "Incomplete rejection",
        )
        return
    require(q.misses < q.entries, "Omitted whole-order refusal")
    if q.trigger in ("early", "wait"):
        ref = item.early if q.trigger == "early" else item.late
        require(
            q.support == "uniform" and (q.status, q.low, q.high) == (ref.status, ref.low, ref.high),
            "Uniform action differs from fixed horizon",
        )
    elif q.trigger in ("both", "possible_both"):
        require(
            q.status in ("unknown", "bounded")
            and q.support != "uniform"
            and (q.trigger != "possible_both" or q.prefix == "boxes"),
            "Unwarranted certainty",
        )
    else:
        require(
            q.trigger == "unknown"
            and q.prefix == "unknown"
            and q.status == "unknown"
            and q.support == "open",
            "Unknown trigger treated as an execution",
        )
    if q.status == "unknown":
        require(q.low is q.high is None, "Unknown branch quoted as cash")
    else:
        require(
            type(q.low) is type(q.high) is int
            and -engine.CASH < q.low <= q.high
            and (not q.misses or q.low <= 0 <= q.high),
            "Missing refusal or invalid amount",
        )
        if item.early.low is not None and item.late.low is not None:
            require(
                min(item.early.low, item.late.low)
                <= q.low
                <= q.high
                <= max(item.early.high, item.late.high),
                "Adaptive outcome escaped both fixed supports",
            )


def parse(raw):
    require(len(raw) <= LIMIT, "Unexpected archive length")
    items = []
    for line, base in zip(raw.splitlines(), fixed.rows("ordinary"), strict=True):
        key, t0, body = json.loads(line)
        q = engine.Result(*body)
        require((base.key, base.t0, base.entry_ranks) == (key, t0, q.entries), "Different input clock")
        item = Record(key, t0, q, base.cells[1], base.cells[-1])
        validate(item)
        items.append(item)
    require(len(items) == g.N, "Missing chronological history")
    return items


def release():
    design()
    require(SEAL, "No conditional trigger release")
    card = read(BASE / "seal.json", SEAL)
    require(
        card["plan"] == PLAN
        and card["fields"] == list(engine.Result._fields)
        and card["conditional_payout"] is card["execution_allowed"] is False,
        "Changed trigger experiment",
    )
    return card


def report():
    return read(BASE / "report.json", release()["report"])


def dataset():
    card = release()
    file = BASE / "labels.jsonl.gz"
    require(
        file.is_file() and not file.is_symlink() and digest(file) == card["archive"],
        "Trigger archive changed",
    )
    body = unzip(file, LIMIT)
    require(sha256(body).hexdigest() == card["raw"], "Wrong trigger outcomes")
    return body


def rows():
    return parse(dataset())


def publish(*, projected=None):
    from . import exit_trigger_stats as stats

    design()
    require(not SEAL and not (BASE / "seal.json").exists(), "Trigger has already been published")
    raw, checks = projected if projected is not None else engine.compute()
    results = parse(raw)
    doc = stats.summary(results, checks)
    body = gzip.compress(raw, compresslevel=5, mtime=0)
    put(BASE / "labels.jsonl.gz", body)
    save(BASE / "report.json", doc)
    card = {
        "plan": PLAN,
        "fields": list(engine.Result._fields),
        "archive": sha256(body).hexdigest(),
        "raw": sha256(raw).hexdigest(),
        "report": digest(BASE / "report.json"),
        "conditional_payout": False,
        "execution_allowed": False,
    }
    save(BASE / "seal.json", card)
    print("SHA-256", digest(BASE / "seal.json"))
    return doc


def verify(*, sources=False):
    from . import exit_trigger_stats as stats

    doc = report()
    if sources:
        raw, checks = engine.compute()
        require(dataset() == raw and checks == doc["checks"], "Rebuilt adaptive paths differ")
    require(stats.summary(rows(), doc["checks"]) == doc, "Conditional counts changed")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--part",
        choices=("all", "held", "december", "half", "donor", "half_fixed", "donor_fixed"),
        default="held",
    )
    args = parser.parse_args()
    doc = verify(sources=args.sources) if args.verify or args.sources else report()
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        from . import exit_trigger_stats as stats

        stats.show(doc["by"][args.part])


if __name__ == "__main__":
    main()
