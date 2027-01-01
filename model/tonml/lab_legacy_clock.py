"""Reconstruct training-only adaptive exit labels from local Legacy pages."""

from __future__ import annotations

import argparse
import gzip
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from . import exit_trigger_forward as trigger
from . import exit_trigger_payout
from . import legacy_data as old
from . import legacy_response_bounds as prior
from . import legacy_response_bounds_guard as guard
from . import response_grid as grid
from .core import HOME, TON, encode, read, require
from .inference import decode
from .price_assess import unzip

BASE = HOME / "lab_legacy_clock"
PLAN = "f595d2806b43f296960b5a46ff13848d2af30fa8f104863682375caa7d56e2d0"
CLOCK = (60, 65, 120, 125, 245)
N = prior.N


def design():
    doc = read(BASE / "plan.json", PLAN)
    files = {**old.INDEXES, "old_bounds": guard.SEAL, "modern_trigger": exit_trigger_payout.SEAL}
    require(
        doc["files"] == files
        and tuple(doc["clock"]) == CLOCK
        and doc["amount_nanoton"] == TON
        and doc["cap_bps"] == prior.RATE
        and doc["cost_nanoton"] == grid.COST
        and doc["purge"] == prior.MATURITY
        and doc["training_only"]
        and not doc["execution_allowed"],
        "Unexpected Legacy schedule",
    )
    return doc


def support(q):
    y = {
        str(k): tuple(grid.interval(q, TON, k))
        if k in grid.THRESHOLDS
        else ((0, 1) if q.status == "unknown" else (int(2 * q.low >= TON), int(2 * q.high >= TON)))
        for k in (0, -20, 20, 50)
    }
    require(y["50"][0] <= y["20"][0] and y["50"][1] <= y["20"][1], "Nonmonotone threshold")
    return dict(status=q.status, low=q.low, high=q.high, y=y)


def responses(signal, ledger, source_feature, original):
    from .legacy_response_bounds_source import Prefix
    from .rb_fresh_engine import FreshPath
    from .response_grid_replay import amount

    results = {}
    for law in prior.METHODS:
        prefix = Prefix(signal, ledger, law)
        tail = prefix.ages[len(prefix.calls) :]
        key = source_feature["jetton"]
        path = FreshPath((key, [r[:8] for r in prefix.calls], tail, prefix.failure), signal)
        old = amount(path, TON, Counter())[1]
        ref = original[law]
        lookup = prior.rates(old)
        require(
            all(encode(lookup[k]) == encode(ref[k]) for k in lookup)
            and old.min_out == source_feature["quote60"]["min_out_raw"]
            and old.visible == source_feature["obs"]["visible"]
            and old.blocked == source_feature["obs"]["blocked"],
            "Frozen +245 anchor changed",
        )
        pair = trigger.one(path).ordinary
        new = pair.late
        require(
            new[1:6] == old[1:6]
            and new.open_ranks <= old.open_ranks
            and (old.low is None or old.low <= new.low <= new.high <= old.high)
            and (old.status not in ("miss", "strict") or new == old),
            "Refinement changed old evidence",
        )
        results[law] = dict(
            outcome=support(pair.outcome),
            early=support(pair.early),
            late=support(pair.late),
            action=pair.outcome.trigger,
            first_issue=prefix.failure,
        )
    return results


def rebuild():
    from . import legacy_market as lm
    from . import legacy_response_source as src
    from . import legacy_source as source

    design()
    old_manifest = prior.release()
    paired = {
        r["jetton"]: (f, r)
        for f, r in zip(prior.features(), prior.table(prior.LABEL, old_manifest), strict=True)
    }
    require(len(paired) == N, "Incorrect Legacy sample")
    result = []
    checks = {}
    for version in old.VERSIONS:
        meta = old.index(version)
        originals, states, excluded = (
            {r["jetton"]: r for r in old.load_file(version, n)}
            for n in ("origins", "states", "exclusions")
        )
        archive = source.Archive(network=None)
        requests = source.deployments(archive, version, all_messages=True)
        roster = {}
        for request in requests:
            roster.setdefault(request[0], request)
        require(
            len(roster) == meta["candidates"]
            and len(requests) == meta["messages"]
            and roster.keys() == states.keys() | excluded.keys()
            and states.keys() == originals.keys()
            and states.keys().isdisjoint(excluded),
            "Different population",
        )
        totals = Counter()
        bins = defaultdict(Counter)
        duplicates = requests if version == "v1" else ()
        for key, factory, init, rows, end in source.histories(
            archive, roster.values(), repeats=duplicates
        ):
            require(rows and end <= source.END, "Missing archived chain")
            launch = lm.genesis(version, factory, init, rows[0])
            require(
                launch and launch["activation_utc"] + source.COVER <= end,
                "Unavailable Legacy activation",
            )
            if key in excluded:
                missing = excluded.pop(key)
                first = lm.decode_trade(rows[0], launch)[0]
                require(
                    missing["reason"] == "different_initial_fee"
                    and missing["init_hash"] == init["hash"]
                    and not old.initial_supported(launch, [first] if first else []),
                    "Changed exclusion",
                )
                totals["excluded"] += 1
                continue
            signal, origin = states.pop(key), originals.pop(key)
            require(
                signal["t0"] == origin["t0"] == launch["activation_utc"]
                and signal["parameters"] == launch["parameters"]
                and signal["source"] == version
                and signal["split"] == "training_only"
                and launch["factory"] == meta["factory"]
                and launch["account"] == key
                and launch["request_sender"] == origin["creator"]
                and all(launch[k] == origin[k] for k in ("activation_tx", "factory_tx"))
                and launch["init_message_hash"] == origin["init_hash"],
                "Changed historical activation",
            )
            if key not in paired:
                require(not prior.audit.curve.eligible(signal, TON), "Lost eligible first minute")
                totals["unavailable"] += 1
                continue
            f, known = paired.pop(key)
            require(
                f["domain"] == version
                and f["t0"] == signal["t0"]
                and f["minute"] == prior.entry_model.minute(signal),
                "Mismatched paired token",
            )
            prior.paired(f, known)
            launch["tail16"] = src.initial_tail(version, init)
            ledger = src.ledger(version, launch, rows, bins)
            tags = responses(signal, ledger, f, known)
            result.append(
                dict(
                    jetton=key,
                    t0=signal["t0"],
                    available=f["available"],
                    domain=version,
                    index=tags["index"],
                    storage=tags["storage"],
                    training_only=True,
                )
            )
            totals["eligible"] += 1
        require(
            not states
            and not originals
            and not excluded
            and len(archive.visited) == meta["raw_pages"]
            and sha256(encode(archive.visited)).hexdigest() == meta["inputs_sha256"],
            "Different raw archive",
        )
        checks[version] = dict(totals, pages=meta["raw_pages"])
        print(version, checks[version], flush=True)
    require(
        not paired and len(result) == N and sum(x["pages"] for x in checks.values()) == 810,
        "Coverage changed",
    )
    result.sort(key=lambda x: (x["t0"], x["jetton"]))
    return result, checks


def stats(rows):
    out = {}
    for version in (*old.VERSIONS, "all"):
        valid = [x for x in rows if version == "all" or x["domain"] == version]
        out[version] = dict(n=len(valid), rules={})
        for law in prior.METHODS:
            methods = {}
            for name in ("early", "outcome", "late"):
                cells = [r[law][name] for r in valid]
                methods[name] = dict(
                    states=dict(Counter(x["status"] for x in cells)),
                    levels={
                        str(k): [sum(x["y"][str(k)][i] for x in cells) for i in (0, 1)]
                        for k in (0, -20, 20, 50)
                    },
                )
            out[version]["rules"][law] = methods
    return out


def load(root=BASE):
    seal = read(root / "seal.json")
    require(
        seal["plan"] == PLAN and seal["training_only"] and not seal["execution_allowed"], "Wrong release"
    )
    raw = unzip(root / "labels.jsonl.gz", 12_000_000)
    require(sha256(raw).hexdigest() == seal["labels"], "Changed provenance")
    rows = [decode(s) for s in raw.splitlines()]
    require(
        len(rows) == N == len({r["jetton"] for r in rows})
        and all(
            x["t0"] + prior.MATURITY == x["available"]
            and x["training_only"]
            and x["domain"] in old.VERSIONS
            for x in rows
        ),
        "Changed sample",
    )
    return rows, read(root / "report.json", seal["report"])


def deliver(root=BASE, *, build=False, sources=False):
    if not build and not sources:
        return load(root)[1]
    result, checks = rebuild()
    doc = dict(
        plan=PLAN,
        rows=len(result),
        checks=checks,
        stats=stats(result),
        execution_allowed=False,
        training_only=True,
    )
    raw = b"".join(encode(r) for r in result)
    seal = dict(
        plan=PLAN,
        labels=sha256(raw).hexdigest(),
        report=sha256(encode(doc, pretty=True)).hexdigest(),
        execution_allowed=False,
        training_only=True,
    )
    if build:
        root.mkdir(parents=True, exist_ok=True)
        for key, body in (
            ("labels.jsonl.gz", gzip.compress(raw, compresslevel=5, mtime=0)),
            ("report.json", encode(doc, pretty=True)),
            ("seal.json", encode(seal, pretty=True)),
        ):
            with (root / key).open("xb") as out:
                out.write(body)
    require(
        read(root / "seal.json") == seal
        and unzip(root / "labels.jsonl.gz", 12_000_000) == raw
        and read(root / "report.json", seal["report"]) == doc,
        "Archive rebuild differs",
    )
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--sources", action="store_true")
    cli.add_argument("--out", type=Path, default=BASE)
    args = cli.parse_args()
    doc = deliver(args.out, build=args.build, sources=args.sources)
    for k, data in doc["stats"].items():
        print(
            k,
            data["n"],
            {law: {exp: c["levels"]["20"] for exp, c in v.items()} for law, v in data["rules"].items()},
        )
