"""Offline provenance for the first unsupported call in the sealed response archive.

Only the original, approved market histories are read. Publication never replaces a
file in the parent response_bounds experiment.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

from . import response_bounds as rb
from . import sizes
from .core import HOME, TON, digest, encode, put, read, require, save, utc
from .verify import lines

ROOT = HOME / "response_support"
PLAN = "240126c51a21817bd10e06088e6e0f5bd8def85d0cd1d08392b146e634afb633"
SEAL = "a0c3c0487f9b32d1c2fadb5a442f4f5ed751f1706b5fc94436262208f5d5b952"
BLOCK = "unmodelled operation before exit at "
CREATOR = 0xAD7269A8
PARTNER = 0x7F4BCBF4
WALLET = 0x2C76B973
TRADE = (0x796F5A0C, 0x94826557, 0x646AD424)
LABELS = {CREATOR: "creator_claim", PARTNER: "static_partner_claim", WALLET: "provide_wallet_address"}
SOURCES = ("jun_jul", "aug_nov", "dec13", "dec24")


def design():
    doc = read(ROOT / "plan.json", PLAN)
    refs = doc["parent"]
    require(
        doc["execution_allowed"] is False
        and doc["offline_only"] is True
        and doc["universe"] == rb.N
        and doc["clock"] == [60, 65, 245]
        and doc["limits_bps"] == rb.CAP
        and doc["stake"] == TON
        and doc["extra_cost"] == rb.COST
        and refs["response"] == rb.SEAL
        and refs["orders"] == rb.TAPE_SHA
        and refs["labels"] == rb.LABELS_SHA
        and refs["sizes"] == sizes.LABELS_SHA
        and rb.design()["inputs"]["sources"] == refs["sources"],
        "Different response census",
    )
    return doc


@dataclass(frozen=True, slots=True)
class Target:
    index: int
    label: dict
    original: dict
    calls: list
    tail: list
    transaction: str


def targets():
    spec = design()
    old = sizes.load_rows(size_nanoton=TON)
    cases = {}
    tape = map(json.loads, rb.unpack(rb.TAPE, rb.TAPE_SHA).splitlines())
    for i, (r, q, (a, steps, tail, kind)) in enumerate(zip(rb.rows(), old, tape, strict=True)):
        require(
            a == q["jetton"] == r["jetton"]
            and q["t0"] == r["t0"]
            and r["source"] == q["source"]
            and rb.allowed(q["t0"]),
            "Inconsistent response keys",
        )
        if kind != "unsupported_call":
            require(r["reason"] != "unsupported_call", "Unbound call blocker")
            continue
        tx = q["strict_reason"].removeprefix(BLOCK)
        require(
            len(tx) == 64 and q["strict_reason"] == BLOCK + tx and tail and a not in cases,
            "Missing original call evidence",
        )
        cases[a] = Target(i, r, q, steps, tail, tx)
    require(
        len(cases) == spec["expected_first_unsupported"]
        and sum(v.label["reason"] == "unsupported_call" for v in cases.values())
        == spec["expected_direct_reason"],
        "Different unsupported population",
    )
    return cases


@dataclass(frozen=True, slots=True)
class Message:
    age: int
    tx: str
    op: int | None
    status: str
    code: int | None
    owner: bool
    outputs: int
    bounced: bool
    trade: bool


def opcode(op):
    return "absent" if op is None else f"0x{op:08x}"


def timing(t):
    return "pre" if t < 65 else "entry_tie" if t == 65 else "holding" if t < 245 else "exit_tie"


def classify(target, messages):
    label = target.label
    unrecognized = [m for m in messages if not m.trade and (m.bounced or m.op not in TRADE)]
    require(
        unrecognized
        and unrecognized[0].tx == target.transaction
        and unrecognized[0].age == target.tail[0],
        "Unknown message first position differs",
    )
    first = unrecognized[0]
    ages = [m.age for m in messages]
    projected = [q[0] for q in target.calls] + target.tail
    require(
        ages in (projected, [0, *projected])
        and ages == sorted(ages)
        and label["entry_ranks"] == 1 + ages.count(65)
        and label["exit_ranks"] == 1 + ages.count(245),
        "Raw request ranks differ",
    )
    return dict(
        ordinal=target.index,
        source=label["source"],
        split=label["split"],
        reason=label["reason"],
        kind=LABELS.get(first.op, "other"),
        opcode=opcode(first.op),
        age=first.age,
        stage=timing(first.age),
        status=first.status,
        exit_code=first.code,
        from_creator=first.owner,
        bounced=first.bounced,
        outputs=first.outputs,
        first_transaction_commitment=sha256(encode([label["jetton"], first.tx])).hexdigest(),
        same_second=sum(m.age == first.age for m in messages),
        unsupported=[
            dict(age=m.age, opcode=opcode(m.op), status=m.status, exit_code=m.code) for m in unrecognized
        ],
        open_ranks=label["open_ranks"],
        later_unsupported=sum(m.age >= 65 for m in unrecognized),
        ranks=label["ranks"],
        misses=label["misses"],
    )


def original_failure(call, target):
    from ton_dedust import EvidenceError

    try:
        call()
    except EvidenceError as exc:
        require(str(exc) == BLOCK + target.transaction, "First unsupported transaction changed")
        return
    raise ValueError("An unsupported transaction appears supported")


def indexed(name, targets, reference):
    import ton_ml_indexed_replay as ar

    doc = read(sizes.INDEXED[name] / "manifest.json", design()["parent"]["sources"][name])
    period = ar.idx.PERIODS[name]
    require(
        (period.start, period.end) == (doc["start_utc"], doc["end_utc_exclusive"])
        and period.end <= utc("2026-11-28")
        and doc["evidence"] == ar.idx.EVIDENCE,
        "Unapproved index interval",
    )
    for launch, txs, events in ar.accounts(period, doc):
        a = launch["account"]
        if a not in targets:
            continue
        case = targets[a]
        sizes._verify_launch(reference[a], name, launch)
        by_hash = ar.checked_ledger(launch, txs, events)
        params = ar.CurveParameters(**launch["parameters"])
        t0 = launch["activation_utc"]
        original_failure(lambda: ar.checked_index_steps(params, txs, by_hash, a, t0 + 245), case)
        records = [
            Message(
                tx["age_seconds"],
                tx["hash"],
                ar.idx.opcode({"opcode": tx["op"]}),
                tx["status"],
                tx["exit_code"],
                tx["sender"] == launch["request_sender"],
                tx["out_messages"],
                bool(tx["bounced"]),
                tx["has_trade"],
            )
            for tx in txs
            if tx["age_seconds"] <= 245
        ]
        yield a, classify(case, records)


def native_chain(src, doc, root, launch, target):
    """Read only the archived master prefix. Do not fetch or expand a later Factory head."""
    import ton_dedust as dex

    t0 = launch["activation_utc"]
    a = launch["account"]
    require(
        a == target.label["jetton"]
        and t0 == target.label["t0"]
        and rb.allowed(t0)
        and launch["native_head_matched"]
        and not launch["decode_gaps"]
        and launch["status"] == "native_30m",
        "Unverified native prefix",
    )
    cursor = launch["factory_tx"]["lt"]
    n = (
        len(target.calls)
        + len(target.tail)
        + int(not launch["initial_buy_nanoton"] and target.tail[0] > 0)
    )
    txs = []
    for _ in range(20):
        if len(txs) >= n:
            break
        uri = src.page_url(a, cursor)
        filename = "pages/" + sha256(uri.encode()).hexdigest() + ".json.gz"
        pin = doc["pages"][filename]
        page = dex.audited_json(root / filename, pin["sha256"])
        require(
            page["url"] == uri and len(page["transactions"]) == pin["count"] > 0,
            "Unexpected native account page",
        )
        for record in page["transactions"][: n - len(txs)]:
            require(t0 <= record["utime"] <= t0 + 245, "Native transaction exceeds registered clock")
            tx = dex.decode_transaction(record, a)
            if txs:
                dex.check_link(txs[-1], tx)
            else:
                require(
                    tx.now == t0
                    and tx.prev_trans_lt == 0
                    and tx.prev_trans_hash == bytes(32)
                    and tx.cell.hash.hex() == launch["activation_hash"],
                    "Different activation root",
                )
            require(tx.lt > cursor, "Non-increasing account LT")
            cursor = tx.lt
            txs.append(tx)
    require(len(txs) == n, "Incomplete receipt prefix")
    return txs


def native(name, targets, reference):
    import ton_dedust as dex
    import ton_ml_curve_audit as raw
    from ton_dedust_factory import successful
    from ton_uranus_curve import CurveParameters
    from ton_uranus_replay import checked_steps
    from ton_uranus_trade import trade_from_transaction

    root = sizes.NATIVE[name]
    require(
        digest(root / "manifest.json") == design()["parent"]["sources"][name], "Different native source"
    )
    src, doc = raw._source(root)
    require(
        utc("2026-12-13") <= src.START < src.END <= utc("2026-12-28")
        and (src.START, src.END) == sizes.RANGES[name]
        and digest(root / "launches.jsonl") == doc["files"]["launches.jsonl"],
        "Unapproved BOC interval",
    )
    for launch in lines(root / "launches.jsonl"):
        a = launch["account"]
        if a not in targets:
            continue
        case = targets[a]
        sizes._verify_launch(reference[a], name, launch)
        txs = native_chain(src, doc, root, launch, case)
        t0 = launch["activation_utc"]
        params = CurveParameters(**launch["parameters"])
        original_failure(lambda: checked_steps(params, txs, a, t0 + 245), case)
        records = []
        for tx in txs:
            msg = tx.in_msg
            status = "success" if successful(tx) else "aborted" if tx.description.aborted else "other"
            records.append(
                Message(
                    tx.now - t0,
                    tx.cell.hash.hex(),
                    dex.operation(msg),
                    status,
                    getattr(tx.description.compute_ph, "exit_code", None),
                    dex.raw_address(msg.info.src) == launch["request_sender"],
                    len(tx.out_msgs),
                    bool(msg.info.bounced),
                    trade_from_transaction(tx, a) is not None,
                )
            )
        yield a, classify(case, records)


def census():
    import ton_ml_indexed_replay as ar

    plan = design()
    reference, _, pins = sizes.references(sizes.plan())
    require(pins == plan["parent"]["sources"], "Different Factory roster")
    ar.verified_library()
    pending = targets()
    output = []
    for name in SOURCES:
        procedure = indexed if name in sizes.INDEXED else native
        for a, row in procedure(name, pending, reference):
            require(a in pending and row["source"] == name, "Reused raw launch")
            pending.pop(a)
            output.append(row)
    require(not pending, "Unresolved raw provenance")
    return sorted(output, key=lambda r: r["ordinal"])


def tally(rows):
    breakdown = {}
    for name in (*SOURCES, "all"):
        data = [v for v in rows if name == "all" or v["source"] == name]
        relevant = [v for v in data if v["reason"] == "unsupported_call"]
        breakdown[name] = dict(
            first=len(data),
            outcomes=dict(Counter(v["reason"] for v in data)),
            direct=len(relevant),
            opcodes=dict(Counter(v["opcode"] for v in relevant)),
            timing=dict(Counter(v["stage"] for v in relevant)),
            status=dict(Counter(f"{v['status']}/{v['exit_code']}" for v in relevant)),
            first_tied=sum(v["same_second"] > 1 for v in relevant),
            multiple=sum(len(v["unsupported"]) > 1 for v in relevant),
            all_operations=dict(Counter(m["opcode"] for v in relevant for m in v["unsupported"])),
            pre_only=sum(not v["later_unsupported"] for v in relevant),
            with_unverified_later_call=sum(
                v["stage"] == "pre" and v["later_unsupported"] > 0 for v in relevant
            ),
            open_ranks=sum(v["open_ranks"] for v in relevant),
            already_missed=sum(v["misses"] for v in relevant),
        )
    return dict(
        schema="ton-response-support-census-1",
        plan=PLAN,
        execution_allowed=False,
        offline_only=True,
        reference=rb.SEAL,
        sources=breakdown,
    )


def release():
    require(SEAL, "No census release")
    manifest = read(ROOT / "seal.json", SEAL)
    require(manifest["plan"] == PLAN and manifest["execution_allowed"] is False, "Unregistered census")
    return manifest


def data():
    manifest = release()
    raw = rb.unpack(ROOT / "calls.jsonl.gz", manifest["calls"])
    return list(map(json.loads, raw.splitlines()))


def verify(sources=False):
    manifest = release()
    rows = data()
    targets_by_id = {v.index: v for v in targets().values()}
    require([v["ordinal"] for v in rows] == sorted(targets_by_id), "Wrong response census membership")
    for row in rows:
        prior = targets_by_id[row["ordinal"]]
        r = prior.label
        require(
            all(row[k] == r[k] for k in ("source", "split", "reason", "ranks", "open_ranks", "misses"))
            and row["age"] == prior.tail[0]
            and row["stage"] == timing(row["age"])
            and row["first_transaction_commitment"]
            == sha256(encode([r["jetton"], prior.transaction])).hexdigest(),
            "Changed first unsupported message",
        )
    result = tally(rows)
    require(result == read(ROOT / "report.json", manifest["report"]), "Changed census report")
    if sources:
        require(rows == census(), "Source evidence changed")
    return result


def build():
    require(
        SEAL is None
        and not any((ROOT / name).exists() for name in ("seal.json", "calls.jsonl.gz", "report.json")),
        "Do not overwrite a census",
    )
    rows = census()
    report = tally(rows)
    raw = b"".join(map(encode, rows))
    put(ROOT / "calls.jsonl.gz", gzip.compress(raw, mtime=0))
    save(ROOT / "report.json", report)
    save(
        ROOT / "seal.json",
        dict(
            plan=PLAN,
            execution_allowed=False,
            calls=sha256(raw).hexdigest(),
            report=digest(ROOT / "report.json"),
        ),
    )
    print(digest(ROOT / "seal.json"))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sources", action="store_true")
    cli.add_argument("--json", action="store_true")
    opts = cli.parse_args()
    result = verify(opts.sources)
    print(encode(result if opts.json else result["sources"]["all"], pretty=True).decode().strip())
