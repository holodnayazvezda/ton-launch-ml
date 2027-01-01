"""All-launch TON response intervals. These retrospective target rows may never be used as live features."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256

from .core import HOME, TON, encode, read, require, utc
from .mark_plan import COST

BASE = HOME / "response_bounds"
PLAN = "29463a4ca0eef528f647f6684656e617ad6d381587bc0a013f7548b6117eba66"
SEAL = "1185c74efe041049fe07909a49a2753de9dec6990298851b700030b28433a59a"
TAPE = BASE / "orders.jsonl.gz"
LABELS = BASE / "labels.jsonl.gz"
TAPE_SHA = "bd49ee4c7d793962d8539b59f06c109cae11d1fd3dcd13675c86cb512f42d383"
LABELS_SHA = "ef9aaa68674b9bced91edeb415711afd4c85d074f851e06a57a911da9f443dc2"
N = 14_329
DECISION, ENTRY, EXIT = 60, 65, 245
CAP = 500
START, PAUSE, RESUME, STOP = map(utc, ("2026-06-01", "2026-11-28", "2026-12-13", "2026-12-28"))
AUGUST, OCTOBER, DEC24 = map(utc, ("2026-08-01", "2026-10-01", "2026-12-24"))
MAX_PAIRS = 4096
MAX_STEPS = 2_000_000
MAX_SUFFIX = 7
VALIDATE = 512
LIMIT = 64_000_000
FIELDS = (
    "jetton",
    "t0",
    "split",
    "source",
    "eligible_base",
    "eligible",
    "visible",
    "min_out_raw",
    "status",
    "reason",
    "low_nt",
    "high_nt",
    "strict_nt",
    "cap",
    "ranks",
    "misses",
    "open_ranks",
    "min_margin_bps",
    "max_margin_bps",
    "first_conflict_age",
    "includes_zero",
    "entry_ranks",
    "exit_ranks",
    "reason_counts",
)
STATUS = ("strict", "miss", "bounded", "unknown")


def allowed(t):
    return type(t) is int and (START <= t and t + EXIT < PAUSE or RESUME <= t and t + EXIT < STOP)


def design():
    doc = read(BASE / "plan.json", PLAN)
    spec = doc["limits"]
    require(
        doc["execution_allowed"] is False
        and doc["universe"] == N
        and doc["clock"] == [DECISION, ENTRY, EXIT]
        and doc["stake_nt"] == TON
        and doc["cap_bps"] == CAP
        and doc["roundtrip_nt"] == COST
        and doc["miss_cost_nt"] == 0
        and tuple(doc["fields"]) == FIELDS
        and tuple(doc["status"]) == STATUS
        and (
            spec["max_pairs"],
            spec["max_steps_times_pairs"],
            spec["max_exact_suffix"],
            spec["max_exact_validation_pairs"],
        )
        == (MAX_PAIRS, MAX_STEPS, MAX_SUFFIX, VALIDATE),
        "Different response design",
    )
    return doc


def unpack(path, pin):
    require(
        pin and not path.is_symlink() and 0 < path.stat().st_size <= LIMIT,
        "Unsealed or invalid response archive",
    )
    with gzip.open(path, "rb") as f:
        raw = f.read(LIMIT + 1)
    require(len(raw) <= LIMIT and sha256(raw).hexdigest() == pin, "Changed response archive")
    return raw


def validate(r):
    """Contradictions are hard failures. Open rows are retained and explicitly marked."""
    require(
        set(r) == set(FIELDS) and r["status"] in STATUS and allowed(r["t0"]),
        "Invalid response identity or label",
    )
    key = r["jetton"]
    t = r["t0"]
    require(
        type(key) is str
        and len(key) == 66
        and key.startswith("0:")
        and all(v in "0123456789ABCDEF" for v in key[2:])
        and r["split"]
        == (
            "development" if t < OCTOBER else "later" if t < PAUSE else "dec13" if t < DEC24 else "dec24"
        )
        and r["source"] == ("jun_jul" if t < AUGUST else "aug_nov" if t < PAUSE else r["split"]),
        "Changed launch period or master",
    )
    n, misses, opened = r["ranks"], r["misses"], r["open_ranks"]
    lo, hi, strict = r["low_nt"], r["high_nt"], r["strict_nt"]
    a, b = r["min_margin_bps"], r["max_margin_bps"]
    status = r["status"]
    require(
        all(type(r[k]) is bool for k in ("visible", "eligible", "eligible_base", "includes_zero"))
        and type(r["reason"]) is str
        and r["reason"]
        and type(r["reason_counts"]) is dict
        and all(type(x) is int and x > 0 for x in r["reason_counts"].values())
        and all(type(r[k]) is int and r[k] > 0 for k in ("entry_ranks", "exit_ranks", "ranks"))
        and type(misses) is int
        and type(opened) is int
        and 0 <= misses <= n
        and 0 <= opened <= n - misses
        and n == r["entry_ranks"] * r["exit_ranks"] == sum(r["reason_counts"].values())
        and r["reason_counts"].get("miss", 0) == misses
        and misses % r["exit_ranks"] == 0,
        "Invalid request rank accounting",
    )
    require(
        (a is None and b is None)
        or (
            type(a) is int
            and type(b) is int
            and -10000 <= a <= b
            and (a < 0) == bool(misses)
            and (b < 0) == (misses == n)
        ),
        "Unsupported margin claim",
    )
    conflict = r["first_conflict_age"]
    require(conflict is None or (type(conflict) is int and 0 <= conflict <= EXIT), "Bad conflict time")
    require(
        (r["eligible"] and type(r["min_out_raw"]) is int and r["min_out_raw"] > 0)
        or (not r["eligible"] and not r["visible"] and r["min_out_raw"] is None and status == "unknown"),
        "Unexpected eligibility",
    )
    if status == "unknown":
        require(
            opened > 0 and r["cap"] == "unknown" and lo is hi is strict is None and r["includes_zero"],
            "An open branch cannot prove a finite interval",
        )
        return
    require(
        opened == 0
        and type(lo) is int
        and type(hi) is int
        and -(TON + COST) <= lo <= hi
        and r["includes_zero"] == (lo <= 0 <= hi)
        and (not misses or lo <= 0 <= hi)
        and a is not None
        and b is not None,
        "A closed interval dropped a possible miss or entry rank",
    )
    if status == "miss":
        require(
            misses == n and lo == hi == 0 and strict is None and r["cap"] == "no",
            "Unproved guaranteed miss",
        )
    elif status == "strict":
        require(
            misses == 0
            and n == 1
            and type(strict) is int
            and lo == hi == strict
            and r["cap"] == "yes"
            and r["reason_counts"] == {"known": 1},
            "Unsupported strict value",
        )
    else:
        require(
            misses < n
            and strict is None
            and r["cap"] == ("mixed" if misses else "yes")
            and (n > 1 or r["reason_counts"] != {"known": 1}),
            "Invalid partial interval",
        )


def manifest():
    design()
    require(SEAL, "Unsealed response release")
    doc = read(BASE / "seal.json", SEAL)
    require(
        doc["plan"] == PLAN
        and doc["tape"] == TAPE_SHA
        and doc["labels"] == LABELS_SHA
        and doc["n"] == N
        and doc["execution_allowed"] is False,
        "Mismatched response release",
    )
    return doc


def rows():
    """Verified labels sorted by (activation, master), no filtering by status or visibility."""
    doc = manifest()
    result = [json.loads(line) for line in unpack(LABELS, doc["labels"]).splitlines()]
    require(
        len(result) == len({r["jetton"] for r in result}) == N
        and result == sorted(result, key=lambda r: (r["t0"], r["jetton"])),
        "Missing or unordered response rows",
    )
    for r in result:
        validate(r)
    return result


def report():
    return read(BASE / "report.json", manifest()["report"])


def indicators(row, level=20):
    """Inclusive percentage hurdles or strictly positive at zero. Open rows return [0,1]."""
    require(type(level) is int and level >= 0, "Nonnegative integer target required")
    if row["status"] == "unknown":
        return (0, 1)

    def hit(nt):
        return int(nt > 0 if level == 0 else nt * 100 >= TON * level)

    return hit(row["low_nt"]), hit(row["high_nt"])


def raw_labels(values):
    return b"".join(encode(r) for r in values)


def group(values):
    closed = [r for r in values if r["low_nt"] is not None]
    events = {}
    for level in (0, 20, 50, 100, 300):
        outcomes = [indicators(r, level) for r in values]
        low = sum(a for a, _ in outcomes)
        high = sum(b for _, b in outcomes)
        events[str(level)] = dict(
            lower=low, upper=high, ambiguous=high - low, upper_closed=high - len(values) + len(closed)
        )
    return dict(
        n=len(values),
        closed=len(closed),
        status=dict(Counter(r["status"] for r in values)),
        cap=dict(Counter(r["cap"] for r in values)),
        reason=dict(Counter(r["reason"] for r in values)),
        matches_base=sum(r["eligible"] == r["eligible_base"] for r in values),
        eligible=sum(r["eligible"] for r in values),
        visible=sum(r["visible"] for r in values),
        incomplete_margin=sum(r["min_margin_bps"] is None for r in values),
        ties=sum(r["ranks"] > 1 for r in values),
        ranks=sum(r["ranks"] for r in values),
        max_ranks=max((r["ranks"] for r in values), default=0),
        partial_miss=sum(0 < r["misses"] < r["ranks"] for r in values),
        unknown_with_miss=sum(r["status"] == "unknown" and r["misses"] > 0 for r in values),
        events=events,
    )


def summary(values, checks):
    require(
        len(values) == checks["oracle_matches"] == N and checks["pilot_matches"] == 116,
        "Unverified response cohort",
    )
    return dict(
        plan=PLAN,
        tape=TAPE_SHA,
        labels=LABELS_SHA,
        execution_allowed=False,
        checks=checks,
        groups={
            "all": group(values),
            "eligible": group([r for r in values if r["eligible"]]),
            "visible": group([r for r in values if r["visible"]]),
            **{
                name: group([r for r in values if r["split"] == name])
                for name in ("development", "later", "dec13", "dec24")
            },
            **{name: group([r for r in values if r["status"] == name]) for name in STATUS},
        },
    )


def compute(*, sources=False):
    from .response_bounds_replay import replay

    tape = unpack(TAPE, TAPE_SHA)
    if sources:
        from .response_bounds_source import reconstruct

        require(reconstruct() == tape, "Raw source request projection changed")
    result, checks = replay(tape)
    raw = raw_labels(result)
    require(
        sha256(raw).hexdigest() == LABELS_SHA and len(raw) <= LIMIT, "Response labels do not reproduce"
    )
    return summary(result, checks), raw


def verify(*, sources=False):
    doc = report()
    fresh, raw = compute(sources=sources)
    require(fresh == doc and raw == raw_labels(rows()), "Different response statistics or labels")
    return doc


def show(doc):
    print("Conditional response bounds • 1 TON • +5% cap • historical targets only")
    print("group         total   strict   miss   bounded   unknown    +20% lower..upper")
    for key in ("all", "eligible", "visible", "development", "later", "dec13", "dec24"):
        g = doc["groups"][key]
        s = g["status"]
        y = g["events"]["20"]
        print(
            f"{key:12} {g['n']:6} {s.get('strict', 0):8} {s.get('miss', 0):6} {s.get('bounded', 0):9} {s.get('unknown', 0):9} {y['lower']:9}..{y['upper']}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", action="store_true", help="Reconstruct all requests from original local archives"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    doc = verify(sources=args.sources)
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        show(doc)


if __name__ == "__main__":
    main()
