"""An opt-in historical overlay for exactly verified TON fee claims before +65.

Only replaces a formerly unknown row with a closed mechanical interval. No
projection, claim or interval is an input feature for a live trading model.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256

from . import response_bounds as rb
from . import response_support as s
from . import scenario_curve as c
from .core import TON, digest, encode, put, read, require, save
from .response_bounds_replay import Path

OUT = s.ROOT / "pre_entry"
PLAN = "6854fec3bf5ed8787cb6ba4da20b523f8a9907e02dbdb2d14ca4bb2f7e2fa38f"
SEAL = "bee70efc919eacb7e348ab42361d36390821c3c7e66a929d9a9f187cc1f11b77"
KEYS = (
    "jetton",
    "source",
    "split",
    "t0",
    "eligible_base",
    "eligible",
    "visible",
    "min_out_raw",
    "entry_ranks",
    "exit_ranks",
    "ranks",
)
N = 134


def design():
    spec = read(s.ROOT / "pre_entry_plan.json", PLAN)
    s.design()
    require(
        spec["offline_only"] is True
        and spec["execution_allowed"] is False
        and spec["no_scoring_selection"] is True
        and spec["reference"] == rb.SEAL
        and spec["census"] == s.SEAL
        and (spec["entry"], spec["exit"], spec["cap_bps"], spec["cost"], spec["stake"])
        == (rb.ENTRY, rb.EXIT, rb.CAP, rb.COST, TON),
        "Different pre-entry design",
    )
    return spec


def subjects():
    design()
    selected = {
        r.index: r
        for r in s.targets().values()
        if r.label["reason"] == "unsupported_call" and r.tail[0] < rb.ENTRY
    }
    require(
        len(selected) == N
        and all(r.label["status"] == "unknown" and r.label["eligible"] for r in selected.values()),
        "Inconsistent pre-entry cohort",
    )
    return selected


def audit_claims(case, census, proof):
    claims = proof["claims"]
    stats = proof["checks"]
    expected = [(m["age"], m["opcode"]) for m in census["unsupported"] if m["age"] < rb.ENTRY]
    require(
        case.index == proof["ordinal"] == census["ordinal"]
        and census["reason"] == "unsupported_call"
        and [(m["age"], m["opcode"]) for m in claims] == expected
        and expected
        and claims[0]["tx"] == census["first_transaction_commitment"]
        and len({m["tx"] for m in claims}) == len(claims)
        and [m["lt"] for m in claims] == sorted({m["lt"] for m in claims})
        and all(
            type(m["age"]) is int
            and 0 <= m["age"] < rb.ENTRY
            and type(m["lt"]) is int
            and m["lt"] > 0
            and m["opcode"] in (s.opcode(s.CREATOR), s.opcode(s.PARTNER))
            and type(m["amount"]) is int
            and m["amount"] >= 0
            and (m["before"] == m["after"]) == (m["amount"] == 0)
            and all(
                len(m[k]) == 64 and bytes.fromhex(m[k]).hex() == m[k] for k in ("before", "after", "tx")
            )
            for m in claims
        ),
        "Wrong pre-entry claim set",
    )
    require(
        all(type(v) is int and v >= 0 for v in stats.values())
        and stats["observed"] >= len(claims) + stats.get("fills", 0),
        "Wrong historical checks",
    )
    checked = stats.get("claim_pairs", 0)
    if case.label["source"] in s.sizes.NATIVE:
        require(
            stats["exact_roots"] == stats["observed"] and checked == len(claims), "Unverified TON root"
        )
    else:
        for field in ("data_hash", "code_hash"):
            matches = stats.get("matched_" + field, 0)
            require(
                matches >= 2 * checked
                and matches + stats.get("missing_" + field, 0) == 2 * stats["observed"] - 1,
                "Unverified indexed states",
            )
    tape = proof["tape"]
    if tape is None:
        require(
            proof["unavailable"] == "missing_index_commitment"
            and case.label["source"] in s.sizes.INDEXED
            and checked < len(claims)
            and (stats.get("missing_data_hash", 0) or stats.get("missing_code_hash", 0)),
            "Unexplained missing proof",
        )
        return
    require(proof["unavailable"] is None and checked == len(claims), "Incomplete pre-entry proof")
    records, tail = tape["records"], tape["tail"]
    ages = [m[0] for m in records]
    original = [m[0] for m in case.calls] + case.tail
    later = [m["age"] for m in census["unsupported"] if m["age"] >= rb.ENTRY]
    require(
        records[: len(case.calls)] == case.calls
        and sorted(ages + tail + [m["age"] for m in claims]) == original
        and not {m[1] for m in records}.intersection(m["lt"] for m in claims)
        and (not tail or tail[0] >= rb.ENTRY)
        and (not later or (tail and tail[0] <= later[0]))
        and (Counter(later) <= Counter(tail)),
        "Dropped or reordered historical messages",
    )
    n = sum(age < rb.ENTRY for age in ages) + len(claims)
    require(
        stats["observed"] - n in (0, 1)
        and stats.get("fills", 0) == sum(m[0] < rb.ENTRY and m[7] is not None for m in records),
        "Inconsistent historical fills",
    )


def audit_candidate(case, census, proof, state, checks):
    audit_claims(case, census, proof)
    tape = proof["tape"]
    if tape is None:
        return None
    original = dict(case.original, strict180=tape["net"], strict_reason=tape["oracle"])
    path = Path([state["jetton"], tape["records"], tape["tail"], tape["failure"]], state, original)
    require(
        [path.quantity(i) for i in path.indices(rb.ENTRY)] == tape["outputs"],
        "Independent quote differs",
    )
    checks["replays"] += 1
    checks["matched_entry_quotes"] += sum(v is not None for v in tape["outputs"])
    checks["open_entry_quotes"] += sum(v is None for v in tape["outputs"])
    checks["replayed_requests"] += len(path.calls)
    checks["uncapped_oracle"] += int(not tape["tail"])
    result = path.response(checks)
    prior = case.label
    require(
        all(result[k] == prior[k] for k in KEYS)
        and (not tape["tail"] or result["status"] in ("unknown", "miss"))
        and result["misses"] >= prior["misses"]
        and result["open_ranks"] <= prior["open_ranks"],
        "Unsupported refinement",
    )
    return result


def refine(old, patch):
    """Apply only a closed correction to a parent row. Prior labels remain immutable."""
    seen = set()
    rows = old.copy()
    for i, r in patch:
        rb.validate(r)
        require(
            type(i) is int
            and 0 <= i < len(old)
            and i not in seen
            and old[i]["reason"] == "unsupported_call"
            and old[i]["status"] == "unknown"
            and r["status"] != "unknown"
            and r["eligible"]
            and all(r[k] == old[i][k] for k in KEYS)
            and r["misses"] >= old[i]["misses"],
            "Attempt to modify a known response or a fixed field",
        )
        seen.add(i)
        rows[i] = r
    return rows


def replay(cases, proofs):
    require([p["ordinal"] for p in proofs] == sorted(cases), "Incomplete pre-entry audit")
    census = {r["ordinal"]: r for r in s.data()}
    prior = rb.rows()
    states = c.rows()
    patch = []
    checks = Counter()
    by_source = {}
    for name in (*s.SOURCES, "all"):
        by_source[name] = dict(
            cases=0,
            status=Counter(),
            open=Counter(),
            checks=Counter(),
            claims=Counter(),
            total_ranks=0,
            proven_miss_with_unproved_suffix=0,
        )
    for p in proofs:
        i = p["ordinal"]
        case = cases[i]
        require(prior[i] == case.label, "Different parent labels")
        candidate = audit_candidate(case, census[i], p, states[i], checks)
        if candidate is not None and candidate["status"] != "unknown":
            patch.append([i, candidate])
        for name in (case.label["source"], "all"):
            group = by_source[name]
            group["cases"] += 1
            group["checks"].update(p["checks"])
            group["total_ranks"] += case.label["ranks"]
            group["claims"].update(m["opcode"] for m in p["claims"])
            status = candidate["status"] if candidate else "unknown"
            group["status"][status] += 1
            if status == "unknown":
                group["open"][candidate["reason"] if candidate else p["unavailable"]] += 1
            if status == "miss" and p["tape"]["tail"]:
                group["proven_miss_with_unproved_suffix"] += 1
    result = refine(prior, patch)
    require(
        len(result) == len(prior) == rb.N and len(patch) + by_source["all"]["status"]["unknown"] == N,
        "Incomplete response coverage",
    )
    eligible = lambda rows: [r for r in rows if r["eligible"]]
    report = dict(
        schema="ton-response-support-pre-entry-1",
        plan=PLAN,
        census=s.SEAL,
        reference=rb.SEAL,
        execution_allowed=False,
        offline_only=True,
        checks=dict(checks),
        by_source=by_source,
        before=rb.group(eligible(prior)),
        after=rb.group(eligible(result)),
        resolved=rb.group([r for _, r in patch]),
        parent_status=dict(Counter(r["status"] for r in prior)),
        overlay_status=dict(Counter(r["status"] for r in result)),
        unchanged=len(prior) - len(patch),
        labels=sha256(rb.raw_labels(result)).hexdigest(),
    )
    return patch, report


def manifest():
    design()
    require(SEAL, "Unsealed response overlay")
    spec = read(OUT / "seal.json", SEAL)
    require(
        spec["plan"] == PLAN
        and spec["parent"] == rb.SEAL
        and spec["census"] == s.SEAL
        and spec["execution_allowed"] is False
        and spec["attempted"] == N
        and spec["n"] == rb.N,
        "Changed parent response experiment",
    )
    return spec


def report():
    return read(OUT / "report.json", manifest()["report"])


def packed(name):
    raw = rb.unpack(OUT / (name + ".jsonl.gz"), manifest()[name])
    return list(map(json.loads, raw.splitlines()))


def rows():
    """All parent keys and fields, original order. Only verified closures are overlaid."""
    meta = manifest()
    result = refine(rb.rows(), packed("patch"))
    require(sha256(rb.raw_labels(result)).hexdigest() == meta["labels"], "Changed historical overlay")
    return result


def verify(sources=False):
    s.verify(sources=sources)
    cases = subjects()
    proofs = packed("proofs")
    if sources:
        from .response_support_source import reconstruct

        require(proofs == reconstruct(cases), "Changed claim evidence")
    patch, result = replay(cases, proofs)
    require(
        patch == packed("patch") and result == report() and result["labels"] == manifest()["labels"],
        "Changed response replay",
    )
    rows()
    return result


def build():
    require(SEAL is None and not OUT.exists(), "Do not overwrite a released overlay")
    from .response_support_source import reconstruct

    cases = subjects()
    proofs = reconstruct(cases)
    patch, result = replay(cases, proofs)
    pins = {}
    for name, items in (("proofs", proofs), ("patch", patch)):
        raw = b"".join(map(encode, items))
        pins[name] = sha256(raw).hexdigest()
        put(OUT / (name + ".jsonl.gz"), gzip.compress(raw, mtime=0))
    save(OUT / "report.json", result)
    save(
        OUT / "seal.json",
        dict(
            **pins,
            plan=PLAN,
            parent=rb.SEAL,
            census=s.SEAL,
            execution_allowed=False,
            report=digest(OUT / "report.json"),
            labels=result["labels"],
            attempted=N,
            n=rb.N,
        ),
    )
    print(digest(OUT / "seal.json"))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sources", action="store_true")
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    result = verify(sources=args.sources)
    print(
        encode(
            result
            if args.json
            else dict(
                parent=result["parent_status"],
                overlay=result["overlay_status"],
                checks=result["checks"],
                execution_allowed=False,
            ),
            pretty=True,
        )
        .decode()
        .strip()
    )
