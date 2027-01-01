"""Restore a two-exit path from an existing, sealed archive and compare the fixed exit."""

from __future__ import annotations

from hashlib import sha256

from . import exit_trigger_forward as rule
from . import impact_forward_source as origin
from .core import digest, encode, read, require


def paths(root, header, launches, events, references):
    import ton_ml_indexed_replay as ar
    import ton_ml_window as archive

    ar.verified_library()
    idx = ar.idx
    commit = read(root / "commitment.json", header["commitment"])
    cache = archive.Cache(
        root, "late", sealed_hash=header["commitment"], after_ns=commit["sealed_utc_ns"]
    )
    for i, launch in enumerate(launches):
        a, start = launch["account"], launch["activation_utc"]
        ref = references.pop(a)
        require(ref["t0"] == start, "Reordered activation")
        txs = idx.chain(cache.history(archive.Query("outcome", a, start, start + origin.rb.EXIT + 1)), a)
        records, ledger = [], []
        for tx in txs:
            item = idx.transaction(tx, start)
            record = idx.trade(tx, item)
            item.update(
                has_trade=record is not None,
                trade_message_hash=record["message_hash"] if record else None,
                trade_side=record["side"] if record else None,
            )
            if record:
                ledger.append(record)
            records.append(item)
        require(ledger == events[a], "Event stream differs from indexed history")
        by_hash = ar.checked_ledger(launch, records, ledger)
        params = ar.CurveParameters(**launch["parameters"])
        rejected = {
            t["lt"]: t["request_owner"]
            for t in records
            if t["operation"] == "sell" and not t["has_trade"]
        }

        def steps(end):
            return ar.checked_index_steps(params, records, by_hash, a, end)

        proof = origin.projection(
            params, start, [t["age_seconds"] for t in records], steps, rejected, ref
        )
        state = origin.c.from_events(launch, ledger, split=root.name, source="ton_day")
        path = origin.FreshPath(proof, state)
        require(all(ref[k] == v for k, v in path.labels().items()), "Different strict anchor")
        clean, payment, row = origin.claimed(i, launch, txs, records, by_hash, proof, ref, state)
        both = rule.one(path, clean, row)
        yield dict(
            jetton=a,
            t0=start,
            inputs=sha256(encode([proof, row])).hexdigest(),
            payment=payment,
            ordinary=both.ordinary,
            conditional=both.conditional,
        )
    require(
        not references
        and cache.inventory() == read(root / "results.json", header["results"])["inventory"],
        "Unconsumed records or page inventory",
    )


def compute(name, *, native=False):
    refs = origin.rb_fresh.compare(name) if native else origin.rb_fresh.compute(name)
    root, header, launches, events = origin.src.load_window(name, {})
    by = {r["jetton"]: r for r in refs}
    results = list(paths(root, header, launches, events, by))
    require(
        len(results) == header["count"] == len(set(r["jetton"] for r in results))
        and header["results"] == digest(root / "results.json")
        and header["commitment"] == digest(root / "commitment.json"),
        "Changed sealed source",
    )
    return sorted(results, key=lambda r: (r["t0"], r["jetton"]))
