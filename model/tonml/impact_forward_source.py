"""Future grids from already sealed, complete local archives; no network and no generation of forecasts."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

from . import payout as payout
from . import payout_grid_engine as overlays
from . import rb_fresh
from . import rb_fresh_source as src
from . import response_bounds as rb
from . import response_grid as grid
from . import response_grid_replay as standard
from . import response_refine_grid as refined
from . import response_support as support
from . import scenario_curve as c
from .core import digest, encode, read, require
from .rb_fresh_engine import FreshPath
from .response_bounds_source import projection


def claimed(i, launch, txs, records, by_hash, proof, reference, state):
    """Apply the historical checks without the historical calendar or the historical ids."""
    from . import payout_source as check

    idx = check.idx
    address, calls, tail, failure = proof
    if not reference["eligible"] or failure != "unsupported_call":
        return None, "outside", None
    target = reference["strict_reason"].removeprefix(support.BLOCK)
    require(
        len(target) == 64 and reference["strict_reason"] == support.BLOCK + target and tail,
        "Missing link to first unsupported call",
    )
    case = support.Target(i, reference, reference, calls, tail, target)
    messages = [
        support.Message(
            tx["age_seconds"],
            tx["hash"],
            idx.opcode({"opcode": tx["op"]}),
            tx["status"],
            tx["exit_code"],
            tx["sender"] == launch["request_sender"],
            tx["out_messages"],
            bool(tx["bounced"]),
            tx["has_trade"],
        )
        for tx in records
    ]
    census = support.classify(case, messages)
    if not payout.allowed(census):
        return None, "unresolved_operation", None
    first = txs[0]["in_msg"]
    if not first.get("init_state"):
        return None, "missing_init", None
    require(
        idx.state_init(first, launch["request_sender"]) == launch["parameters"]
        and idx.hexhash(first["init_state"]["hash"]) == launch["state_init_hash"]
        and idx.hexhash(first["hash"]) == launch["init_message_hash"],
        "Different activation",
    )
    init = check.v.StateInit.deserialize(idx.checked_cell(first["init_state"]).begin_parse())
    row = check.index_case(case, launch, txs, init, records, by_hash)
    why = row["reason"]
    if why:
        require(
            why
            in (
                "missing_index_commitment",
                "unsupported_referrer",
                "unsupported_nonfill",
                "unsupported_graduation",
                "unsupported_rounding",
                "migration",
            ),
            "Unknown exclusion",
        )
        return None, why, None
    charges = row["claims"]
    counts = row["checks"]
    require(
        row["observed_only"] is True
        and row["static_partner_bps"] in (0, 5000, 6000)
        and [(q["age"], q["opcode"]) for q in census["unsupported"]]
        == [(q["age"], q["opcode"]) for q in charges]
        and charges[0]["tx"] == census["first_transaction_commitment"]
        and len(charges) == len(set(q["tx"] for q in charges)) == counts["claim_pairs"]
        and all(
            type(q["amount"]) is int
            and q["amount"] >= 0
            and (q["before"] == q["after"]) == (q["amount"] == 0)
            for q in charges
        )
        and all(
            counts["matched_" + k] >= 2 * len(charges)
            and counts["matched_" + k] + counts.get("missing_" + k, 0) == 2 * counts["observed"] - 1
            for k in ("data_hash", "code_hash")
        ),
        "Unverified archived payout",
    )
    ordered = sorted([(q[1], q[0]) for q in row["records"]] + [(q["lt"], q["age"]) for q in charges])
    require(
        row["records"][: len(calls)] == calls
        and [t for _, t in ordered] == [q[0] for q in calls] + tail
        and len({lt for lt, _ in ordered}) == len(ordered)
        and counts["observed"] - len(ordered) in (0, 1)
        and counts.get("fills", 0) == sum(r[7] is not None for r in row["records"]),
        "Changed original ledger",
    )
    clean = FreshPath([address, row["records"], [], None], state)
    require(
        [clean.quantity(j) for j in clean.indices(rb.ENTRY)] == row["outputs"]
        and len(row["outputs"]) == reference["entry_ranks"]
        and len(clean.indices(rb.EXIT)) == reference["exit_ranks"],
        "Payout changed an entry, exit rank or price",
    )
    timing = "after" if any(q["age"] > rb.ENTRY for q in charges) else "before"
    return clean, timing, row


def source(root, header, launches, events, references):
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
        raw = cache.history(archive.Query("outcome", a, start, start + rb.EXIT + 1))
        txs = idx.chain(raw, a)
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
        require(ledger == events[a], "Event stream differs from raw index")
        by_hash = ar.checked_ledger(launch, records, ledger)
        params = ar.CurveParameters(**launch["parameters"])
        rejected = {
            t["lt"]: t["request_owner"]
            for t in records
            if t["operation"] == "sell" and not t["has_trade"]
        }

        def read_steps(end):
            return ar.checked_index_steps(params, records, by_hash, a, end)

        proof = projection(params, start, [q["age_seconds"] for q in records], read_steps, rejected, ref)
        state = c.from_events(launch, ledger, split=root.name, source="ton_day")
        path = FreshPath(proof, state)
        require(all(ref[k] == v for k, v in path.labels().items()), "Different anchor observation")
        ordinary = standard.one(path, {z: Counter() for z in grid.SIZES})
        standard.reconcile(ref, ordinary)
        closed = refined.one(path, reference=ordinary)
        clean, reason, row = claimed(i, launch, txs, records, by_hash, proof, ref, state)
        if clean is not None:
            conditional, _ = overlays.project(clean, row, closed, {z: Counter() for z in grid.SIZES})
        else:
            conditional = closed
        yield dict(
            jetton=a,
            t0=start,
            original=ordinary,
            refined=closed,
            conditional=conditional,
            payment=reason,
            claims=0 if row is None else len(row["claims"]),
            inputs=sha256(encode([proof, row])).hexdigest(),
        )
    require(
        not references
        and cache.inventory() == read(root / "results.json", header["results"])["inventory"],
        "Unconsumed records or page inventory",
    )


def compute(name, *, native=False):
    """Read only a complete local ton_day window; all validations are mandatory."""
    refs = rb_fresh.compare(name) if native else rb_fresh.compute(name)
    root, header, launches, events = src.load_window(name, {})
    records = {r["jetton"]: r for r in refs}
    results = list(source(root, header, launches, events, records))
    require(
        len(results) == header["count"] == len(set(r["jetton"] for r in results))
        and header["results"] == digest(root / "results.json")
        and header["commitment"] == digest(root / "commitment.json"),
        "Changed sealed source",
    )
    return sorted(results, key=lambda r: (r["t0"], r["jetton"]))
