"""Historical verification of ordinary fee collections around the TON response experiment.

Reproducing the fees that were paid originally does not certify anything
about an alternate settlement. These records are for sensitivity analysis.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256

from . import response_bounds as rb
from . import response_grid as g
from . import response_refine_range as rr
from . import response_support as s
from . import response_support_pre as pre
from .core import HOME, digest, encode, put, read, require, save
from .price_assess import unzip
from .response_bounds_replay import Path as Replay

BASE = HOME / "payout"
PLAN = "cddfb5679eb6f55d93797c3a77b163bc5a3e08a4a90aded09080b582c45d13d7"
SEAL = "3457585a029a195f66ef4c1080dcc9631c5625d911ee103e0dc88c5f9b28b922"
LIMIT = 18_000_000
N = 1252


def design():
    d = read(BASE / "plan.json", PLAN)
    expected = dict(calls=s.SEAL, prior=pre.SEAL, bounds=rb.SEAL, original_grid=g.SEAL, range=rr.SEAL)
    require(
        d["inputs"] == expected
        and d["schema"] == "ton-observed-payout-ledger-v1"
        and d["execution_allowed"] is False
        and d["clock"] == [60, 65, 245]
        and d["n"] == N,
        "Different settlement design",
    )
    return d


def allowed(q):
    return (
        not q["bounced"]
        and q["reason"] != "ineligible"
        and bool(q["unsupported"])
        and all(
            0 <= m["age"] <= 245
            and m["age"] not in (65, 245)
            and m["status"] == "success"
            and m["exit_code"] == 0
            and m["opcode"] in (s.opcode(s.CREATOR), s.opcode(s.PARTNER))
            for m in q["unsupported"]
        )
    )


def cases():
    design()
    ids = {q["ordinal"] for q in s.data() if allowed(q)}
    out = {q.index: q for q in s.targets().values() if q.index in ids}
    require(
        set(out) == ids
        and len(out) == N
        and all(r.label["eligible"] for r in out.values())
        and Counter(r.label["reason"] for r in out.values())
        == dict(unsupported_call=906, below_limit=346),
        "Different settlement population",
    )
    return out


def path(case, row, state):
    require(
        row["reason"] is None and row["observed_only"] is True and row["ordinal"] == case.index,
        "No verified trade-only projection",
    )
    previous = dict(case.original, strict180=row["price"], strict_reason=row["issue"])
    q = Replay([case.label["jetton"], row["records"], [], None], state, previous)
    require(
        [q.quantity(i) for i in q.indices(rb.ENTRY)] == row["outputs"]
        and len(row["outputs"]) == case.label["entry_ranks"]
        and len(q.indices(rb.EXIT)) == case.label["exit_ranks"],
        "Payout changed an entry, exit rank or price",
    )
    return q


def validate(case, census, previous, row, state):
    why = row["reason"]
    require(
        row["ordinal"] == case.index == census["ordinal"]
        and allowed(census)
        and census["source"] == state["source"]
        and case.label["jetton"] == state["jetton"]
        and state["t0"] == case.label["t0"],
        "Misaligned settlement observations",
    )
    if why:
        require(
            set(row) == {"ordinal", "reason"}
            and why
            in (
                "missing_index_commitment",
                "unsupported_referrer",
                "unsupported_nonfill",
                "unsupported_graduation",
                "unsupported_rounding",
                "migration",
            ),
            "Unexplained exclusion",
        )
        return None
    require(why is None and row["static_partner_bps"] in (0, 5000, 6000), "Unverified payout conditions")
    recorded = row["claims"]
    c = row["checks"]
    calls = row["records"]
    ages = [(p["age"], p["opcode"]) for p in recorded]
    require(
        ages == [(q["age"], q["opcode"]) for q in census["unsupported"]]
        and recorded[0]["tx"] == census["first_transaction_commitment"]
        and len({p["tx"] for p in recorded}) == len(recorded) == c["claim_pairs"]
        and all(
            type(p["amount"]) is int
            and p["amount"] >= 0
            and type(p["lt"]) is int
            and p["lt"] > 0
            and all(
                len(p[k]) == 64 and len(bytes.fromhex(p[k])) == 32 for k in ("tx", "before", "after")
            )
            and (p["before"] == p["after"]) == (p["amount"] == 0)
            for p in recorded
        )
        and [p["lt"] for p in recorded] == sorted({p["lt"] for p in recorded}),
        "Broken payout linkage",
    )
    if previous is not None:
        require(
            [p for p in recorded if p["age"] < rb.ENTRY] == previous["claims"]
            and previous["tape"] is not None,
            "Pre-entry evidence differs",
        )
    messages = sorted([(x[1], x[0]) for x in calls] + [(x["lt"], x["age"]) for x in recorded])
    full = [x[0] for x in case.calls] + case.tail
    require(
        calls[: len(case.calls)] == case.calls
        and [q[1] for q in messages] == full
        and len({q[0] for q in messages}) == len(messages)
        and c["observed"] - len(messages) in (0, 1)
        and c.get("fills", 0) == sum(x[7] is not None for x in calls)
        and all(type(v) is int and v >= 0 for v in c.values()),
        "Original trade sequence changed",
    )
    if census["source"] in s.sizes.NATIVE:
        require(c["exact_roots"] == c["observed"], "Missing native root")
    else:
        for field in ("data_hash", "code_hash"):
            require(
                c["matched_" + field] >= 2 * len(recorded)
                and c["matched_" + field] + c.get("missing_" + field, 0) == 2 * c["observed"] - 1,
                "Missing indexed claim pair",
            )
    q = path(case, row, state)
    if previous is not None and not any(p["age"] > rb.ENTRY for p in recorded):
        old = previous["tape"]
        require(
            (calls, row["price"], row["issue"], row["outputs"])
            == (old["records"], old["net"], old["oracle"], old["outputs"]),
            "Verified pre-entry projection changed",
        )
    return q


def inspect(rows):
    selected = cases()
    index = {r["ordinal"]: r for r in s.data()}
    prior = {r["ordinal"]: r for r in pre.packed("proofs")}
    require([p["ordinal"] for p in rows] == sorted(selected), "Missing or reordered fee operations")
    states = {i: a for i, a in enumerate(g.surface.j.o.c.rows()) if i in selected}
    by = {group: Counter() for group in ("all", *s.SOURCES, "direct", "miss_at_anchor")}
    issues = Counter()
    for r in rows:
        k = r["ordinal"]
        case = selected[k]
        source = case.label["source"]
        p = validate(case, index[k], prior.get(k), r, states[k])
        stats = Counter(requested=1)
        if p is None:
            stats[r["reason"]] += 1
            issues[r["reason"]] += 1
        else:
            c = r["checks"]
            after = [v for v in r["claims"] if v["age"] > rb.ENTRY]
            more = [v for v in p.calls if after and v.lt > after[0]["lt"]]
            stats.update(
                verified=1,
                requests=len(p.calls),
                after=int(bool(after)),
                pre_only=int(not after),
                author_claims=sum(x["opcode"] == s.opcode(s.CREATOR) for x in r["claims"]),
                partner_claims=sum(x["opcode"] == s.opcode(s.PARTNER) for x in r["claims"]),
                claims=len(r["claims"]),
                after_claims=len(after),
                native_roots=c.get("exact_roots", 0),
                indexed_pairs=c["claim_pairs"] if source in s.sizes.INDEXED else 0,
                later_requests=len(more),
                with_later=int(bool(more)),
                no_later=int(bool(after) and not more),
                pre_crosschecks=int(k in prior),
                price_checks=len(r["outputs"]),
            )
        tag = "direct" if case.label["reason"] == "unsupported_call" else "miss_at_anchor"
        for group in ("all", source, tag):
            by[group].update(stats)
    return dict(
        plan=PLAN,
        n=N,
        execution_allowed=False,
        observed_only=True,
        issues=dict(issues),
        by={k: dict(v) for k, v in by.items()},
    )


def release():
    design()
    require(SEAL, "No settlement receipt")
    meta = read(BASE / "seal.json", SEAL)
    require(
        meta["plan"] == PLAN
        and meta["n"] == N
        and meta["execution_allowed"] is False
        and meta["observed_only"] is True,
        "Unrecognized settlement release",
    )
    return meta


def report():
    return read(BASE / "report.json", release()["report"])


def packed():
    card = release()
    file = BASE / "observed.jsonl.gz"
    require(
        file.is_file() and not file.is_symlink() and digest(file) == card["archive"],
        "Replaced payout proof",
    )
    body = unzip(file, LIMIT)
    require(sha256(body).hexdigest() == card["raw"], "Modified payout proof")
    return [json.loads(line) for line in body.splitlines()]


def verify(*, sources=False):
    items = packed()
    if sources:
        from . import payout_source as src

        require(items == src.reconstruct(verbose=True), "Payout reconstruction failed")
    doc = inspect(items)
    require(doc == report(), "Different settlement summary")
    return doc


def build():
    from . import payout_source as src

    require(SEAL is None and not (BASE / "seal.json").exists(), "Already sealed")
    items = src.reconstruct(verbose=True)
    doc = inspect(items)
    body = b"".join(encode(q) for q in items)
    require(len(body) < LIMIT, "Oversized archive")
    stored = gzip.compress(body, compresslevel=5, mtime=0)
    put(BASE / "observed.jsonl.gz", stored)
    save(BASE / "report.json", doc)
    meta = dict(
        plan=PLAN,
        n=N,
        execution_allowed=False,
        observed_only=True,
        report=digest(BASE / "report.json"),
        raw=sha256(body).hexdigest(),
        archive=sha256(stored).hexdigest(),
    )
    save(BASE / "seal.json", meta)
    print("SHA-256", digest(BASE / "seal.json"))
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for name in ("build", "verify", "sources"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    doc = (
        build()
        if args.build
        else verify(sources=args.sources)
        if args.verify or args.sources
        else report()
    )
    print("Исходные операции с комиссиями. Встречные расчёты и исполнение не подтверждены.")
    for name, group in doc["by"].items():
        print(
            name,
            group["requested"],
            group["verified"],
            group["claims"],
            group["after"],
            group.get("no_later", 0),
        )
    print("Не подтверждены", doc["issues"])


if __name__ == "__main__":
    main()
