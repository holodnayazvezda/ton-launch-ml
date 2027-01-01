"""Reconstruct raw TON request prefixes from sealed local archives, never from a client."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

from . import response_bounds as rb
from . import sizes
from .core import TON, digest, encode, read, require, utc

ERRORS = {
    "unmodelled operation before exit": "unsupported_call",
    "unverified Uranus referrer branch": "referrer",
    "unmodelled non-fill": "unsupported_nonfill",
    "buy reaches the reserved graduation region": "graduation",
    "Uranus sell rounded to zero": "rounding",
}


def projection(params, start, ages, loader, rejected, expected):
    """Preserve all chronological request positions through +245, including unknown suffix length."""
    from ton_dedust import EvidenceError
    from ton_uranus_replay import replay_path

    def checked(age):
        try:
            return loader(start + age), None
        except EvidenceError as exc:
            return None, str(exc)

    require(ages and ages[0] == 0 and ages == sorted(ages) and ages[-1] <= rb.EXIT, "Invalid raw clock")
    calls, issue = checked(rb.EXIT)
    raw_net = None
    raw_reason = issue
    tail = []
    failure = None
    if issue is None:
        try:
            path = replay_path(params, calls, start + rb.ENTRY, start + rb.EXIT, TON)
        except EvidenceError as exc:
            raw_reason = str(exc)
        else:
            require(path["entry_gross_nanoton"] == TON, "Different raw oracle size")
            raw_net = path["exit_net_curve_nanoton"] - TON - rb.COST
    else:
        failure = ERRORS[issue.split(" at ")[0]]
        distinct = sorted(set(ages))
        previous, last = -1, len(distinct) - 1
        while last - previous > 1:
            mid = (last + previous) // 2
            if checked(distinct[mid])[1] is None:
                previous = mid
            else:
                last = mid
        first = distinct[last]
        calls, ok = checked(first - 1)
        require(ok is None and checked(first)[1] == issue, "Unsupported prefix moved")
        tail = [age for age in ages if age >= first]
    require(
        (raw_net, raw_reason) == (expected["strict180"], expected["strict_reason"]),
        "Historical uncapped oracle changed",
    )
    actors = {}
    records = []
    for step, _state in calls:
        actor = step.trader
        if not actor and step.side == "sell":
            actor = rejected.get(step.lt)
        who = actors.setdefault(actor.upper(), len(actors) + 1) if actor else 0
        records.append(
            [
                step.utc - start,
                step.lt,
                step.side == "buy",
                step.amount,
                step.minimum,
                step.partner_bps,
                who,
                step.actual_output,
            ]
        )
    require(len(ages) - len(records) - len(tail) in (0, 1), "Unaccounted master transactions")
    return [expected["jetton"], records, tail, failure]


def reconstruct():
    import ton_ml_curve_audit as native
    import ton_ml_indexed_replay as ar
    from ton_uranus_replay import checked_steps

    spec = rb.design()
    ar.verified_library()
    original, pilot, pins = sizes.references(sizes.plan())
    require(pins == spec["inputs"]["sources"], "Changed source manifests")
    expected = {r["jetton"]: r for r in sizes.load_rows(size_nanoton=TON)}
    keys = sorted(expected, key=lambda a: (expected[a]["t0"], a))
    require(
        len(original) == len(keys) == rb.N and expected.keys() == original.keys(),
        "Unpaired raw population",
    )
    packed = {}
    counts = Counter()

    def add(name, launch, params, ages, loader, rejected):
        a = launch["account"]
        info = original.pop(a)
        sizes._verify_launch(info, name, launch)
        start = launch["activation_utc"]
        require(rb.allowed(start) and start == expected[a]["t0"], "Unapproved activation")
        row = projection(params, start, ages, loader, rejected, expected[a])
        packed[a] = encode(row)
        counts[name] += 1

    for name, root in sizes.INDEXED.items():
        doc = read(root / "manifest.json", pins[name])
        period = ar.idx.PERIODS[name]
        require(
            period.root == root
            and period.start == doc["start_utc"]
            and period.end == doc["end_utc_exclusive"] <= utc("2026-11-28")
            and doc["evidence"] == ar.idx.EVIDENCE,
            "Unregistered index",
        )
        for launch, txs, events in ar.accounts(period, doc):
            a = launch["account"]
            if a in pilot:
                require(
                    sizes.PILOT <= launch["factory_tx"]["chain_utc"] < sizes.PILOT + 86400
                    and pilot.pop(a) == launch["activation_utc"],
                    "Unknown pilot omission",
                )
                continue
            trades = ar.checked_ledger(launch, txs, events)
            params = ar.CurveParameters(**launch["parameters"])

            def read_steps(through, params=params, txs=txs, trades=trades, a=a):
                return ar.checked_index_steps(params, txs, trades, a, through)

            prefix = [tx for tx in txs if tx["age_seconds"] <= rb.EXIT]
            rejected = {
                tx["lt"]: tx["request_owner"]
                for tx in prefix
                if tx["operation"] == "sell" and not tx["has_trade"]
            }
            add(name, launch, params, [tx["age_seconds"] for tx in prefix], read_steps, rejected)

    for name, root in sizes.NATIVE.items():
        require(digest(root / "manifest.json") == pins[name], "Unregistered BOC archive")
        src, doc = native._source(root)
        require(
            (doc["start_factory_utc"], doc["end_factory_utc_exclusive"]) == sizes.RANGES[name]
            and utc("2026-12-13") <= src.START < src.END <= utc("2026-12-28"),
            "Unregistered BOC range",
        )
        pages = {}
        candidates, heads = native._factory(root, src, doc, pages)
        launch_hash, event_hash = sha256(), sha256()
        for candidate in candidates:
            a = candidate["destination"]
            launch, raw, history = native._prefix(root, src, candidate, pages, heads[a])
            require(
                launch["native_head_matched"]
                and launch["status"] == "native_30m"
                and not launch["decode_gaps"],
                "Unverified BOC prefix",
            )
            launch_hash.update(encode(launch))
            for event in raw["events"]:
                event_hash.update(encode(event))
            start = launch["activation_utc"]
            require(rb.allowed(start), "Out of scope launch")
            params = ar.CurveParameters(**launch["parameters"])
            txs = native.checked_loader(
                raw, lambda _a, end, txs=history: [tx for tx in txs if tx.now <= end]
            )(a, start + rb.EXIT)

            def read_steps(through, params=params, txs=txs, a=a):
                return checked_steps(params, txs, a, through)

            add(name, launch, params, [tx.now - start for tx in txs], read_steps, {})
        require(
            pages == doc["pages"]
            and launch_hash.hexdigest() == doc["files"]["launches.jsonl"]
            and event_hash.hexdigest() == doc["files"]["events.jsonl"],
            "BOC population changed",
        )

    require(
        not original
        and not pilot
        and len(packed) == rb.N
        and counts == Counter(r["source"] for r in expected.values()),
        "Missing proof rows",
    )
    return b"".join(packed[a] for a in keys)
