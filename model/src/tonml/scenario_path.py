"""Price barriers on the unmodified historical curve. Python standard library only.

`path(launch, events)` returns outcomes, never a feature to use at the decision.
The initial print at age 65 precedes all trades in that second. Migration and
unobserved terminal price are kept separate from known pre-migration touches.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import gcd

from . import scenario_curve as c
from .core import DATA, HOME, digest, encode, read, require

OUT = HOME / "scenario_path"
ARCHIVE = OUT / "paths.jsonl.gz"
PLAN_SHA = "b496972d7435862bb0356eb1f0e7ca61134d6c7c9fe7c383f8595ca3aeb23bbb"
RESERVED_SHA = "c1df55d0f40209eaca2a4b72c5b46cc8061be7bfe1d781b4bbcb3a9caed3cf29"
OBSERVED_PLAN_SHA = "84875552dc112f1007ccc07ca1598c11769561ff534c317f87f12698e043b1b7"
PATH_SHA = "32e5d409e27643ad88190eebc03070a2716a0b9fcc458e7ad56681b494193453"
DELTA_SHA = "87ce7de0a2f0059c3851ba9518665fc51462860675a5b6db0dcb92ad47b9bd45"
DELTA = OUT / "reserved_delta.jsonl"
REPORT_SHA = "889e88ec96c2969fe556503022c49ae1b5ce3eb33203849153f2339014b7c4d7"
LIMIT = 8_000_000
THRESHOLDS = (0, 10, 20, 50, 100, 300, 1000)
FIELDS = (
    "jetton",
    "t0",
    "split",
    "source",
    "max_num",
    "max_den",
    "min_num",
    "min_den",
    "final_num",
    "final_den",
    "max_age",
    "max_lt",
    "min_age",
    "min_lt",
    "migration_age",
    "reserved_age",
    "reason",
    "points",
    "entry_tie",
    "exit_tie",
)
ARCHIVES = {
    "jun_jul": DATA / "ton_ml_indexed/jun_jul",
    "aug_nov": DATA / "ton_ml_indexed",
    "dec13": DATA / "ton_uranus_more",
    "dec24": DATA / "ton_ml_native_1224",
}


def _plan():
    observed = read(OUT / "observed_plan.json", OBSERVED_PLAN_SHA)
    require(
        observed["initial_plan_sha256"] == PLAN_SHA
        and observed["initial_paths_sha256"] == RESERVED_SHA,
        "Unbound alternative projection",
    )
    spec = read(OUT / "plan.json", PLAN_SHA)
    require(
        spec["clock"] == [c.DECISION, c.ENTRY, c.EXIT]
        and spec["tape_sha256"] == c.TAPE_SHA
        and tuple(spec["thresholds_pct"]) == THRESHOLDS,
        "Different path contract",
    )
    return spec


def _fraction(p, s60, r60, s, r):
    n = (p["beta"] + r) * (p["alpha"] - s60)
    d = (p["alpha"] - s) * (p["beta"] + r60)
    require(n > 0 and d > 0, "Invalid virtual reserves")
    factor = gcd(n, d)
    return n // factor, d // factor


def _later(r, key, n, d):
    return n * r[key + "_den"] - d * r[key + "_num"]


def _point(out, state, s, r, age, lt):
    n, d = _fraction(state["parameters"], state["s60"], state["r60"], s, r)
    for k, direction in (("max", 1), ("min", -1)):
        if not out["points"] or direction * _later(out, k, n, d) > 0:
            out[k + "_num"] = n
            out[k + "_den"] = d
            out[k + "_age"] = age
            out[k + "_lt"] = lt
    out["points"] += 1
    return n, d


def _cause(event, kind):
    t = event["age_seconds"]
    phase = (
        "before_decision"
        if t < c.DECISION
        else "before_entry"
        if t < c.ENTRY
        else "during_hold"
    )
    return kind + "_" + phase


def _extract(launch, events, state, *, conservative=False):
    out = dict.fromkeys(FIELDS)
    out.update(
        {
            k: state[k]
            for k in ("jetton", "t0", "split", "source", "entry_tie", "exit_tie")
        }
    )
    out["points"] = 0
    before = []
    during = []
    for event in events:
        age = event["age_seconds"]
        if age >= c.EXIT:
            break
        if event["graduated"]:
            out["migration_age"] = age
        elif out["reserved_age"] is None and c._reserved(
            state["parameters"],
            event["circulating_supply_raw"],
            event["raised_funds_nanoton"],
        ):
            out["reserved_age"] = age
        (before if age < c.ENTRY else during).append(event)

    # A crossing without the graduation flag is a model boundary only.
    # A later observed migration is retained even if this earlier boundary binds.
    def problem(e):
        age = e["age_seconds"]
        if e["graduated"]:
            return _cause(e, "migration")
        if (
            conservative
            and age == out["reserved_age"]
            and c._reserved(
                state["parameters"],
                e["circulating_supply_raw"],
                e["raised_funds_nanoton"],
            )
        ):
            return _cause(e, "reserved_region")
        return None

    for e in before:
        reason = problem(e)
        if reason:
            out["reason"] = reason
            return out
    if launch["covered_seconds"] < c.ENTRY:
        out["reason"] = "missing_entry_coverage"
        return out
    terminal = _point(out, state, state["s65"], state["r65"], c.ENTRY, None)
    for e in during:
        reason = problem(e)
        if reason:
            out["reason"] = reason
            return out
        terminal = _point(
            out,
            state,
            e["circulating_supply_raw"],
            e["raised_funds_nanoton"],
            e["age_seconds"],
            e["transaction_lt"],
        )
    if launch["covered_seconds"] < c.EXIT:
        out["reason"] = "missing_exit_coverage"
    else:
        out["final_num"], out["final_den"] = terminal
    return out


def path(launch, events, *, split="external", source="external", conservative=False):
    """Read verified master events in LT order. Return exact post-activation targets."""
    flow = list(events)
    state = c.from_events(launch, flow, split=split, source=source)
    return _extract(launch, flow, state, conservative=conservative)


def _threshold(num, den):
    require(
        type(num) is type(den) is int and min(num, den) > 0,
        "Use a positive integer ratio",
    )


def hit(row, num, den=1):
    """Barrier reached at least once. None for censored misses or no observations."""
    _threshold(num, den)
    if not row["points"]:
        return None
    if _later(row, "max", num, den) <= 0:
        return True
    if row["reason"] in (None, "migration_during_hold"):
        return False
    return None


def held(row, num, den=1):
    """At or above the barrier at expiry, allowing earlier dips. Missing is unknown."""
    _threshold(num, den)
    return None if row["final_num"] is None else _later(row, "final", num, den) <= 0


def _check(r, s, *, conservative=False):
    require(
        all(
            r[k] == s[k]
            for k in ("jetton", "t0", "source", "split", "entry_tie", "exit_tie")
        ),
        "Different trajectory identity or endpoint timing",
    )
    require(
        (r["final_num"] is None) == (r["reason"] is not None),
        "Missing terminal state without reason",
    )
    require(
        (r["migration_age"] is not None)
        == (
            s["reason_before"] == "migration_before_entry"
            or s["reason_during"] == "migration_during_hold"
        ),
        "Migration state differs",
    )
    for k in ("max", "min", "final"):
        n, d = r[k + "_num"], r[k + "_den"]
        if n is None:
            require(
                d is None and (k == "final" or r["points"] == 0), "Partial fraction"
            )
            continue
        require(
            type(n) is type(d) is int and min(n, d) > 0 and gcd(n, d) == 1,
            "Bad fraction",
        )
        require(
            r["points"] > 0 and _later(r, "max", n, d) <= 0 <= _later(r, "min", n, d),
            "Trajectory outside extrema",
        )
        if k != "final":
            require(
                c.ENTRY <= r[k + "_age"] < c.EXIT
                and (r[k + "_lt"] is not None or r[k + "_age"] == c.ENTRY),
                "Bad extremum time",
            )
    if r["points"]:
        entry = _fraction(s["parameters"], s["s60"], s["r60"], s["s65"], s["r65"])
        require(
            _later(r, "max", *entry) <= 0 <= _later(r, "min", *entry),
            "Initial quote out of range",
        )
    if r["reason"] is None:
        require(
            r["migration_age"] is None
            and (not conservative or r["reserved_age"] is None)
            and (r["final_num"], r["final_den"])
            == _fraction(s["parameters"], s["s60"], s["r60"], s["s245"], s["r245"]),
            "Final quote differs from historical reserves",
        )
    else:
        require(
            s["reason_before"] or s["reason_during"],
            "Unexplained missing terminal observation",
        )


def reconstruct():
    """No downloader. Check source checksums and state sequence against scenario_curve."""
    spec = _plan()
    pins = read(HOME / "marks_v2/tables/index.json", spec["index_sha256"])[
        "sha256_sources"
    ]
    states = c.rows()
    expected = {s["jetton"]: s for s in states}
    out = {}
    reserved = {}
    for source, root in ARCHIVES.items():
        doc = read(root / "manifest.json", pins[source])
        for file in ("launches.jsonl", "events.jsonl"):
            require(digest(root / file) == doc["files"][file], "Different source table")
        launches = {}
        with (root / "launches.jsonl").open("rb") as stream:
            for launch in map(json.loads, stream):
                a = launch["account"]
                if a not in expected:
                    continue
                require(
                    a not in launches and expected[a]["source"] == source,
                    "Wrong source or repeated activation",
                )
                launches[a] = launch
        ledger = defaultdict(list)
        with (root / "events.jsonl").open("rb") as stream:
            for e in map(json.loads, stream):
                if e["account"] in launches and e["age_seconds"] <= c.EXIT:
                    ledger[e["account"]].append(e)
        for a, launch in launches.items():
            s = expected.pop(a)
            events = ledger[a]
            require(
                c.from_events(
                    launch,
                    events,
                    source=source,
                    split=s["split"],
                    max_supply_raw=s["max_supply_raw"],
                )
                == s,
                "Earlier state archive disagrees",
            )
            out[a] = _extract(launch, events, s)
            _check(out[a], s)
            reserved[a] = (
                _extract(launch, events, s, conservative=True)
                if out[a]["reserved_age"] is not None
                else out[a]
            )
            _check(reserved[a], s, conservative=True)
    require(not expected and len(out) == len(states), "Partial source population")
    observed = [out[s["jetton"]] for s in states]
    strict = [reserved[s["jetton"]] for s in states]
    require(
        sha256(_pack(strict)).hexdigest() == RESERVED_SHA,
        "Earlier conservative projection changed",
    )
    return _pack(observed), _pack(
        [b for a, b in zip(observed, strict, strict=True) if a != b]
    )


def _pack(records):
    return b"".join(encode([r[k] for k in FIELDS]) for r in records)


def _decode(raw):
    return [
        dict(zip(FIELDS, json.loads(line), strict=True)) for line in raw.splitlines()
    ]


def rows(*, conservative=False):
    """Same schema as path(). Only the known external split/source tags differ."""
    _plan()
    require(
        not ARCHIVE.is_symlink() and 0 < ARCHIVE.stat().st_size <= LIMIT,
        "Bad path archive",
    )
    with gzip.open(ARCHIVE, "rb") as fp:
        raw = fp.read(LIMIT + 1)
    require(
        len(raw) <= LIMIT and sha256(raw).hexdigest() == PATH_SHA,
        "Different trajectory evidence",
    )
    result = _decode(raw)
    if conservative:
        raw = DELTA.read_bytes()
        require(sha256(raw).hexdigest() == DELTA_SHA, "Changed sensitivity rows")
        changed = {r["jetton"]: r for r in _decode(raw)}
        result = [changed.pop(r["jetton"], r) for r in result]
        require(
            not changed and sha256(_pack(result)).hexdigest() == RESERVED_SHA,
            "Alternative differs from the original projection",
        )
    for row, s in zip(result, c.rows(), strict=True):
        _check(row, s, conservative=conservative)
    return result


def _counts(records, threshold_pct):
    num = 100 + threshold_pct
    pairs = Counter((hit(r, num, 100), held(r, num, 100)) for r in records)
    require(
        not pairs[False, True] and not pairs[None, True],
        "Terminal crossing without a touch",
    )
    return {
        "hit": sum(pairs[True, k] for k in (True, False, None)),
        "no_hit": sum(pairs[False, k] for k in (True, False, None)),
        "hit_unknown": sum(pairs[None, k] for k in (True, False, None)),
        "hit_and_held": pairs[True, True],
        "hit_and_lost": pairs[True, False],
        "hit_and_terminal_unknown": pairs[True, None],
        "terminal_known": sum(r["final_num"] is not None for r in records),
    }


def _summarize(records):
    return {
        "launches": len(records),
        "points": sum(r["points"] for r in records),
        "no_observable_point": sum(not r["points"] for r in records),
        "migration": sum(r["migration_age"] is not None for r in records),
        "conservative_limit": sum(r["reserved_age"] is not None for r in records),
        "reason": dict(Counter(r["reason"] or "known" for r in records)),
        "percent": {str(k): _counts(records, k) for k in THRESHOLDS},
    }


def verify(*, sources=False, rebuild=False):
    """Portable audit. Full source mode rereads only local historical event tables."""
    _plan()
    if sources or rebuild:
        raw, delta = reconstruct()
        require(
            sha256(raw).hexdigest() == PATH_SHA
            and sha256(delta).hexdigest() == DELTA_SHA,
            "Raw histories differ",
        )
        if rebuild:
            if not ARCHIVE.exists():
                c._restore(ARCHIVE, gzip.compress(raw, compresslevel=6, mtime=0))
            c._restore(DELTA, delta)
    observed = rows()
    alt = rows(conservative=True)
    by_split = defaultdict(list)
    for r in observed:
        by_split[r["split"]].append(r)
    result = {
        "schema": "tonml.scenario_path/observed-2",
        "initial_plan_sha256": PLAN_SHA,
        "observed_plan_sha256": OBSERVED_PLAN_SHA,
        "paths_sha256": PATH_SHA,
        "conservative_sha256": RESERVED_SHA,
        "delta_sha256": DELTA_SHA,
        "observed": _summarize(observed),
        "conservative": _summarize(alt),
        "changed_rows": sum(x != y for x, y in zip(observed, alt, strict=True)),
        "by_split": {k: _summarize(v) for k, v in by_split.items()},
    }
    report = encode(result, pretty=True)
    require(sha256(report).hexdigest() == REPORT_SHA, "Unexpected price barrier counts")
    if rebuild:
        c._restore(OUT / "summary.json", report)
    require((OUT / "summary.json").read_bytes() == report, "Stored report differs")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument(
        "--sources", action="store_true", help="verify against original local archives"
    )
    opts.add_argument(
        "--rebuild", action="store_true", help="restore missing pinned artifacts"
    )
    parser.add_argument(
        "--json", action="store_true", help="include conservative comparison and splits"
    )
    args = parser.parse_args()
    result = verify(sources=args.sources, rebuild=args.rebuild)
    print(
        encode(result if args.json else result["observed"], pretty=True).decode(),
        end="",
    )


if __name__ == "__main__":
    main()
