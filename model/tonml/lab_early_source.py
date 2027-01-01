"""Rebuild the +30/+60 payoff pairs for one explicitly closed ton_day archive."""

from __future__ import annotations

import re
import time
from collections import Counter
from hashlib import sha256

from . import context_refresh_guard as guard
from . import earliness_data as minute_data
from . import entry_model as entry
from . import impact_forward_source as impact
from . import lab_early_audit as audit
from . import lab_early_clock as clock
from . import trigger_forward_source as trigger
from .core import END, TON, digest, encode, read, require, utc
from .inference import make_prefix
from .update import NS
from .verify import lines

ep = clock.ep
WINDOWS = (*impact.rb_fresh.WINDOWS, "20261228T180000Z_20261229T000000Z")
EVENING = {
    "plan": "76df292e67550894e0bc2d066c2c32354b1f17949ef4a0b2d75e112a0545cec0",
    "commitment": "36908290a3cee83db486a523273eca128e3b0918cb6809b8cd116b023f08d7d0",
    "results": "d099dc4d006e3b9332b091272f95443e94a4bf2c661bce7c7484be251b88436f",
    "manifest": "3834b086416500b611aa926fa23b35b82a3c76905bcfba7ae860c3f44134f058",
    "native_audit": "5daf4ba17c07efe3b5af34d3e83515e32a895508f73aca1981fb7274489dcba4",
}
CLOCK_SEAL = "ca171026719bd855f4d922d84cf0f66ccea6ef132edae47a1de7323aefe9020b"
MODULES = (
    (clock, "5a474303bc5bae41b8a5b6d449cf61ccbbfdc7bc4c84b3b71b1af282346971cf"),
    (audit, clock.EARLY_AUDIT),
    (impact, "0647891b9162671b1d3d4dee6af31f9232ec23c9a78d0c2ad862a7318965fcf7"),
    (trigger, "068eb8ae25a0b4171b4ea2382d1251018e38332f4588bf421e03f1e7539353ad"),
    (impact.src, "0ac5ef2436f574c31119ef5f82fd1812d132571fd391eff8c0fb0fd22c027631"),
    (
        impact.rb_fresh,
        "5ea5b419670d6a97b89972e8465b278d3349d0df1ad364e74802ee5b18e2acfd",
    ),
)
PINS = frozenset(("plan", "commitment", "results", "manifest"))


def clock_release():
    seal = read(clock.BASE / "seal.json", CLOCK_SEAL)
    require(
        seal["plan"] == clock.PLAN
        and seal["code"] == MODULES[0][1]
        and seal["execution_allowed"] is False
        and all(digest(module.__file__) == pin for module, pin in MODULES),
        "Changed frozen early-clock source or canonical comparison",
    )
    clock.design()


def pin(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def boundary(name, released, now_ns):
    start, stop = impact.rb_fresh.parse(name)
    require(now_ns >= (stop + END) * NS, "The archive has not reached label maturity")
    if name in WINDOWS:
        require(released is None, "The four original archives have fixed pins")
        pins = (
            EVENING
            if name == WINDOWS[-1]
            else impact.rb_fresh.design()["windows"][name]
        )
        return dict(pins), None

    require(
        all(stop <= lo or hi <= start for lo, hi in map(guard.d.dates, guard.RESERVED)),
        "This adapter does not open the independent protected comparisons",
    )
    require(
        start >= utc("2026-12-29") and callable(released),
        "This archive requires an explicit released boundary",
    )
    published = released(name)
    require(
        type(published) is dict
        and set(published)
        == {
            "window",
            "start",
            "end",
            "ended_ns",
            "complete",
            "execution_allowed",
            "pins",
        }
        and published["window"] == name
        and type(published["start"]) is type(published["end"]) is int
        and (published["start"], published["end"]) == (start, stop)
        and type(published["ended_ns"]) is int
        and (stop + END) * NS <= published["ended_ns"] <= now_ns
        and published["complete"] is True
        and published["execution_allowed"] is False,
        "Published closure does not cover this mature Factory interval",
    )
    pins = published["pins"]
    require(
        type(pins) is dict
        and set(pins) in (PINS, PINS | {"native_audit"})
        and all(pin(value) for value in pins.values()),
        "Published boundary requires full external archive hashes",
    )
    return dict(pins), published["ended_ns"]


def validate_boundary(root, name, pins, ended):
    """For a supplemental trial check exact files and official ton_day before any pricing."""
    import ton_day
    import ton_ml_window as archive

    for key in PINS:
        file = archive.safe(root / (key + ".json"))
        require(
            file.is_file() and digest(file) == pins[key], "Changed published " + key
        )
    result = read(root / "results.json", pins["results"])
    require(
        result["ready"] is True
        and result["unknown_outcomes"] == result["unknown_inputs"] == 0
        and result["manifest_sha256"] == pins["manifest"],
        "Archive is not fully complete",
    )
    requests = archive.ledger(root / "late" / "requests.jsonl")
    require(
        requests
        and len(requests) == result["inventory"]["requests"]
        and all(
            type(r["finished_ns"]) is int and r["finished_ns"] <= ended
            for r in requests
        ),
        "Published boundary predates a result request",
    )
    verified = ton_day.check_window(name, pins["commitment"])
    require(
        verified["stage"] == "outcomes"
        and verified["external_pin"] is True
        and verified["commitment_sha256"] == pins["commitment"]
        and verified["results"] == result,
        "Canonical ton_day verification disagrees with the publication",
    )


def references(root, header, launches, events, pins):
    indexed = list(impact.src.indexed(root, header, launches, events))
    if "native_audit" in pins:
        from . import evidence

        native_pin = evidence.checked(evidence.ROOT / root.name / "audit.json")
        require(
            digest(native_pin) == pins["native_audit"], "Changed native market audit"
        )
        native = list(impact.src.native(root, header, launches, events, pins))
        require(
            indexed == native,
            "Independent native response differs from the indexed reference",
        )
    records = {r["jetton"]: r for r in indexed}
    require(
        len(records) == len(indexed) == header["count"],
        "Missing or repeated reference path",
    )
    return records


def prefixes(root, header):
    commit = read(root / "commitment.json", header["commitment"])
    prefix_file = root / "prefixes.jsonl"
    require(
        prefix_file == prefix_file.resolve()
        and digest(prefix_file) == commit["prefixes_sha256"],
        "Changed sealed prefix file",
    )
    rows = lines(prefix_file)
    tids = {r["launch"]["account"]: r for r in rows}
    require(
        len(tids) == len(rows) == header["count"], "Missing or duplicate sealed prefix"
    )
    return tids, commit["sealed_utc_ns"]


def source_paths(root, header, launches, events, references, saved_ns):
    """Expose the verified payout case consumed by the canonical opaque trigger adapter."""
    import ton_ml_indexed_replay as ar
    import ton_ml_window as archive

    ar.verified_library()
    idx = ar.idx
    cache = archive.Cache(
        root, "late", budget=None, sealed_hash=header["commitment"], after_ns=saved_ns
    )
    for i, launch in enumerate(launches):
        a, t0 = launch["account"], launch["activation_utc"]
        factory = launch["factory_tx"]["chain_utc"]
        ref = references.pop(a)
        require(
            t0 == ref["t0"]
            and header["start"] <= factory < header["end"]
            and factory <= t0
            and t0 + END <= header["available_at"]
            and launch["covered_seconds"] == impact.rb.EXIT + 1,
            "Uncovered, reordered or immature launch",
        )
        txs = idx.chain(
            cache.history(archive.Query("outcome", a, t0, t0 + impact.rb.EXIT + 1)), a
        )
        records, ledger = [], []
        for tx in txs:
            item = idx.transaction(tx, t0)
            trade = idx.trade(tx, item)
            item.update(
                has_trade=trade is not None,
                trade_message_hash=trade["message_hash"] if trade else None,
                trade_side=trade["side"] if trade else None,
            )
            if trade is not None:
                ledger.append(trade)
            records.append(item)
        require(
            ledger == events[a], "Indexed ledger differs from the sealed event table"
        )
        by_hash = ar.checked_ledger(launch, records, ledger)
        params = ar.CurveParameters(**launch["parameters"])
        rejected = {
            r["lt"]: r["request_owner"]
            for r in records
            if r["operation"] == "sell" and not r["has_trade"]
        }

        def steps(end, params=params, records=records, by_hash=by_hash, a=a):
            return ar.checked_index_steps(params, records, by_hash, a, end)

        proof = impact.projection(
            params, t0, [r["age_seconds"] for r in records], steps, rejected, ref
        )
        state = impact.c.from_events(launch, ledger, split=root.name, source="ton_day")
        path = impact.FreshPath(proof, state)
        require(
            all(ref[k] == value for k, value in path.labels().items()),
            "Changed original +60 price reference",
        )
        clean, payment, row = impact.claimed(
            i, launch, txs, records, by_hash, proof, ref, state
        )
        yield (
            path,
            clean,
            row,
            payment,
            sha256(encode([proof, row])).hexdigest(),
            make_prefix(launch, ledger, archive.FACTORY),
        )
    require(
        not references
        and cache.inventory()
        == read(root / "results.json", header["results"])["inventory"],
        "Unconsumed records or raw archive pages",
    )


def quote_parity(prefix, age, replay):
    observed = [
        r
        for r in prefix["events"]
        if r["event_utc"] < prefix["launch"]["activation_utc"] + age
    ]
    state = entry.state({"launch": prefix["launch"], "events": observed})
    offered, _, _, _, (terms,) = entry.context(state, TON, ((105, 100),))
    expected = terms if offered else (None, False, None)
    for branch in replay:
        require(
            branch.outcome.allowed == offered
            and all(
                (cell.min_out, cell.visible, cell.blocked) == expected
                for cell in (branch.early, branch.late)
            ),
            f"Payout entry terms disagree with the sealed +{age} prefix",
        )


def joined(source, anchors, sealed_prefixes):
    rows = []
    translate, standard, conditional = Counter(), Counter(), Counter()
    for path, clean, case, payment, proof, reconstructed in source:
        a = reconstructed["launch"]["account"]
        frozen = sealed_prefixes.pop(a)
        require(
            reconstructed == frozen,
            "Raw outcome events and sealed first minute disagree",
        )
        minute = minute_data.project(frozen)
        t0 = minute["t0"]
        state = path.signal
        require(
            a == state["jetton"] == minute["jetton"]
            and t0 == state["t0"]
            and minute["parameters"] == path.p
            and clock.before(minute["events"], 60)
            == (state["s60"], state["r60"], bool(state["graduated_60s"])),
            "Different activation, pre-decision state or contract terms",
        )
        ref = ep.portable.one(path, clean, case)
        require(
            next(anchors, None)
            == {
                "jetton": a,
                "t0": t0,
                "inputs": proof,
                "payment": payment,
                "ordinary": ref.ordinary,
                "conditional": ref.conditional,
            },
            "Source or +60 payout changed from the canonical trigger replay",
        )
        observed, used = clock.translate(path, clean, case, minute, translate)
        quote_parity(frozen, 60, ref)
        quote_parity(frozen, 30, observed)
        audit.check(path, [], observed.ordinary.outcome, standard)
        if used:
            audit.check(
                clean, case["claims"], observed.conditional.outcome, conditional
            )
        else:
            require(
                observed.ordinary == observed.conditional,
                "Unverified payout altered the early result",
            )
        rows.append({"jetton": a, "t0": t0, "30": observed, "60": ref})
    require(
        not sealed_prefixes and next(anchors, None) is None,
        "Incomplete archive or unexpected extra source row",
    )
    return sorted(rows, key=lambda x: (x["t0"], x["jetton"]))


def compute(window, *, released=None):
    """Return sorted rows {jetton, t0, '30', '60'}, with both clocks as portable.Pair.

    Other named archives require ``released(window)`` to independently verify an
    already published local boundary and return exactly:

        {"window": window, "start": start_utc_seconds, "end": end_utc_seconds,
         "ended_ns": final_observation_or_publication_utc_ns, "complete": True,
         "execution_allowed": False,
         "pins": {"plan": sha, "commitment": sha, "results": sha, "manifest": sha}}

    ``pins`` may additionally specify ``native_audit`` for mandatory BOC parity.
    The callback must be read-only and use evidence of the original publication,
    including any registered forecast receipts. It is called only after maturity.
    This adapter independently validates canonical ton_day and every raw path.
    The two separately protected early Dec29 comparison windows are excluded.
    """
    pins, ended = boundary(window, released, time.time_ns())
    clock_release()
    if ended is not None:
        from .update import directory

        validate_boundary(directory(window), window, pins, ended)
    root, header, launches, events = impact.src.load_window(window, pins)
    original, saved = prefixes(root, header)
    refs = references(root, header, launches, events, pins)
    anchor = trigger.paths(root, header, launches, events, dict(refs))
    rows = joined(
        source_paths(root, header, launches, events, refs, saved), anchor, original
    )
    require(
        len(rows) == header["count"] == len({row["jetton"] for row in rows})
        and all(digest(root / (key + ".json")) == pins[key] for key in PINS),
        "Archive population or publication changed during the early replay",
    )
    return rows
