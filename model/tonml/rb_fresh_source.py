"""Read-only TON master request extraction from one explicitly named, complete ton_day archive."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict

from . import evidence as proof
from . import response_bounds as rb
from .core import digest, read, require
from .rb_fresh_engine import project
from .verify import lines


def load_window(name, pins):
    import ton_ml_window as archive

    from .update import directory, header

    root = directory(name)
    for artifact in ("commitment", "results", "manifest", "plan"):
        path = archive.safe(root / (artifact + ".json"))
        require(path.is_file(), "No complete local outcome seal for " + name)
        if pins:
            require(digest(path) == pins[artifact], "Changed pinned ton_day " + artifact)
    src = header(name, pins.get("commitment"))
    require(
        src["ready"] and src["count"] > 0 and not src["unknown_outcomes"] and not src["unknown_inputs"],
        "Incomplete ton_day archive. No partial labels were produced.",
    )
    report = read(root / "results.json", src["results"])
    require(
        report["manifest_sha256"] == digest(root / "manifest.json")
        and report["covered_seconds"] == rb.EXIT + 1,
        "Outcome manifest missing or stale",
    )
    check = archive.check(name, src["commitment"])
    require(
        check["stage"] == "outcomes" and check["results"] == report,
        "Source replay disagrees with outcome seal",
    )
    launches = lines(root / "launches.jsonl")
    keys = {r["account"] for r in launches}
    require(
        len(keys) == len(launches) == src["count"]
        and all(
            src["start"] <= r["factory_tx"]["chain_utc"] < src["end"]
            and r["factory_tx"]["chain_utc"] <= r["activation_utc"]
            and r["covered_seconds"] == rb.EXIT + 1
            for r in launches
        ),
        "Wrong launch set or horizon",
    )
    events = defaultdict(list)
    for ev in lines(root / "events.jsonl"):
        require(ev["account"] in keys, "Foreign event")
        events[ev["account"]].append(ev)
    return root, src, launches, events


def indexed(root, src, launches, events):
    import ton_ml_indexed_replay as ar
    import ton_ml_window as archive

    ar.verified_library()
    idx = ar.idx
    commit = read(root / "commitment.json", src["commitment"])
    cache = archive.Cache(root, "late", sealed_hash=src["commitment"], after_ns=commit["sealed_utc_ns"])
    for launch in launches:
        a, start = launch["account"], launch["activation_utc"]
        raw = cache.history(archive.Query("outcome", a, start, start + rb.EXIT + 1))
        txs = []
        ledger = []
        for tx in idx.chain(raw, a):
            item = idx.transaction(tx, start)
            record = idx.trade(tx, item)
            item.update(
                has_trade=record is not None,
                trade_message_hash=record["message_hash"] if record else None,
                trade_side=record["side"] if record else None,
            )
            if record:
                ledger.append(record)
            txs.append(item)
        require(ledger == events[a], "Event stream differs from raw indexed transactions")
        by_hash = ar.checked_ledger(launch, txs, ledger)
        params = ar.CurveParameters(**launch["parameters"])
        rejected = {
            t["lt"]: t["request_owner"] for t in txs if t["operation"] == "sell" and not t["has_trade"]
        }

        def reader(end, params=params, txs=txs, by_hash=by_hash, a=a):
            return ar.checked_index_steps(params, txs, by_hash, a, end)

        yield project(
            root.name, launch, ledger, [t["age_seconds"] for t in txs], params, reader, rejected
        )
    require(
        cache.inventory() == read(root / "results.json", src["results"])["inventory"], "Unconsumed pages"
    )


def pinned_heads(folder, src, launches, pins):
    path = proof.checked(folder / "audit.json")
    require(path.is_file(), "A sealed native audit is required. No index fallback.")
    if pins:
        require(
            digest(path) == pins.get("native_audit"), "Missing or different registered native evidence"
        )
    audit = proof.verify_assets(folder.name)
    doc = read(folder / "scope.json", audit["scope"])
    keys = [proof.FACTORY, *sorted(x["account"] for x in launches)]
    require(
        doc["window"] == audit["window"] == folder.name
        and doc["keys"] == keys
        and doc["pins"] == proof.PINS
        and doc["page"] == proof.PAGE
        and doc["batch"] == proof.BATCH
        and doc["inventory"] == src["results"]
        and doc["commitment"] == src["commitment"]
        and doc["requested_horizon"] == rb.EXIT + 1,
        "Changed native scope",
    )
    verified = {}
    for i in range(0, len(keys), proof.BATCH):
        key = f"proofs/{i:04d}.json.gz"
        require(key in audit["files"], "Unsealed native head")
        verified.update(proof.capture(folder / key, keys[i : i + proof.BATCH], src, False))
    witnesses = {r["account"]: r for r in audit["results"]}
    require(
        len(witnesses) == len(audit["results"]) == src["count"]
        and set(witnesses) == set(keys[1:])
        and all(
            all(
                r[k] is True
                for k in ("matching_chain", "matching_first_minute", "matching_events", "matching_label")
            )
            for r in witnesses.values()
        ),
        "Partial native audit",
    )
    return verified, witnesses, audit["files"]


def prefix(a, head, start, pages, witness):
    """Use only the original master's +245 prefix. The prior pinned native audit certified its chain."""
    import ton_dedust as dex

    require(
        head["verified_through_utc"] >= start + rb.EXIT and witness["t0"] == start,
        "Native head too early",
    )
    before = head["head_lt"] + 1
    selected = []
    for _ in range(proof.MAX_PAGES):
        part = pages.part(a, before, head["received_utc_ms"] // 1000)
        for record in part:
            require(record["lt"] < before, "Unordered native page")
            before = record["lt"]
            # Pages may also hold later activity. No post-exit BOC is decoded or used.
            if record["utime"] > start + rb.EXIT:
                continue
            require(record["utime"] >= start, "Earlier foreign transaction")
            tx = dex.decode_transaction(record, a)
            if selected:
                dex.check_link(tx, selected[-1])
            selected.append(tx)
            if not tx.prev_trans_lt:
                require(
                    tx.prev_trans_hash == bytes(32)
                    and tx.now == start
                    and tx.cell.hash.hex() == witness["activation"]
                    and selected[0].cell.hash.hex() == witness["window_last_hash"]
                    and len(selected) == witness["through_exit"],
                    "Unpaired native prefix",
                )
                return list(reversed(selected))
    raise ValueError("Missing complete native prefix")


def native(root, src, launches, events, pins):
    import ton_dedust as dex
    from ton_uranus_curve import parameters_from_activation, verified_library
    from ton_uranus_replay import checked_steps
    from ton_uranus_trade import SELL_REQUEST, trade_from_transaction

    verified_library()
    folder = proof.checked(proof.ROOT / root.name)
    heads, witnesses, files = pinned_heads(folder, src, launches, pins)
    pages = proof.Pages(folder, 0)
    expected = proof.index_chains(root)
    for launch in launches:
        a, start = launch["account"], launch["activation_utc"]
        txs = prefix(a, heads[a], start, pages, witnesses[a])
        require(
            [(t.lt, t.cell.hash.hex(), t.now) for t in txs] == expected[a], "Different native sequence"
        )
        params = parameters_from_activation(txs[0])
        require(asdict(params) == launch["parameters"], "Different native curve")
        ledger = []
        rejected = {}
        for t in txs:
            trade = trade_from_transaction(t, a)
            if trade is not None:
                trade.pop("evidence")
                ledger.append(dict(**trade, age_seconds=t.now - start))
            elif dex.operation(t.in_msg) == SELL_REQUEST:
                body = t.in_msg.body.begin_parse()
                body.load_uint(32)
                body.load_uint(64)
                body.load_coins()
                body.load_coins()
                rejected[t.lt] = dex.raw_address(body.load_address())
        require(
            ledger == [{k: v for k, v in x.items() if k != "evidence"} for x in events[a]],
            "Native trade or output mismatch",
        )

        def reader(end, params=params, txs=txs, a=a):
            return checked_steps(params, txs, a, end)

        yield project(root.name, launch, ledger, [t.now - start for t in txs], params, reader, rejected)
    require(
        all(files.get("pages/" + key + ".json.gz") == pin for key, pin in pages.used.items()),
        "Unsealed native page",
    )
