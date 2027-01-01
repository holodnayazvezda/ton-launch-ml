"""Offline demand replay of previously verified +80 observations.

The original receipts attest to the grid, not to this additional calculation.
Only recover() returns private decoded inputs. Never serialize its result.
"""

from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import ton_final_core as core
from ton_v2 import market
from tonml.core import encode, read, require

from . import arrivals_view, demand_view, observer, paired, review, second


def _ledger(folder, pin):
    raw = (folder / "requests.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == pin, "Changed replay ledger")
    for n, line in enumerate(raw.splitlines(), 1):
        item = json.loads(line)
        require(item["n"] == n, "Wrong replay order")
        yield item


def _original(report):
    result = deepcopy(report)
    for item in result["launches"]:
        if item["age80"] is not None:
            item["age80"].pop("demand_replay", None)
    return result


def _check_session(root, verified, report):
    extra = verified.get("age80")
    require(
        root.resolve() == root and extra and report["dual"], "Invalid paired source"
    )
    first = read(root / "summary.json", extra["primary"])
    require(
        encode(read(root / paired.SUB / "summary.json")) == encode(extra)
        and encode({**first, "reason": extra["reason"], "age80": extra})
        == encode(verified)
        and encode(review.summarize(root, verified)) == encode(report),
        "Mismatched paired replay",
    )
    start = read(root / "open.json", verified["open"])["start"]
    return review._receipts(root / paired.SUB, extra, start=start)


def _decode(adapter, root, factory, entry, state, token, receipts):
    """Reconstruct only the confirmed reading, with the original raw file pins."""
    meta = entry["meta"]
    t0 = state["t0"]
    n = entry["n"]
    sub = root / paired.SUB
    require(
        state["cross"] == "matched"
        and not state["conflict"]
        and state["eligible"]
        and state["valid"] >= 2
        and state["first"] < state["confirmed"] == observer.score_path(sub, n).name
        and factory["n"] <= entry["after_primary"]
        and market.token(meta["account"]) == token
        and meta["account"] in factory["parsed"]["discovered"]
        and meta["kind"] == "score80"
        and meta["query_from"] == t0
        and meta["query_to_exclusive"] == t0 + second.DECISION,
        "Wrong confirmed prefix",
    )
    keys = ("chain", "tape_sha256", "input15", "grid", "distribution")
    for name in (state["first"], state["confirmed"]):
        row, _ = review._confirmed(receipts, name, token, t0, second.DECISION)
        require(
            paired.io.sha(encode({k: row[k] for k in keys})) == state["fingerprint"],
            "Disagreement between the two recorded forecasts",
        )
    require(
        row["files_sha256"] == {"factory": factory["sha"], "prefix": entry["sha"]}
        and row["input15"] == state["input15"]
        and row["token"] == token
        and row["t0"] == t0,
        "Changed confirmation",
    )
    deploy = observer.journal_path(root, factory["n"])
    master = observer.journal_path(sub, n)
    pins = (factory["sha"], entry["sha"])
    launch, tape, files = second.ingest(adapter, deploy, master, pins)
    # Include failed operations and non-trades in the chain, just as paired.Evaluator does.
    raw = core.local._bytes(master, paired.io.MAX_BODY)
    require(sha256(raw).hexdigest() == entry["sha"], "Changed master page")
    idx = paired.w.feed.idx
    ordered = idx.chain(paired.io.decode_body(raw, meta), meta["account"])
    chain = paired.io.sha(
        encode([(int(tx["lt"]), idx.hexhash(tx["hash"])) for tx in ordered])
    )
    require(
        launch["account"] == meta["account"]
        and launch["activation_utc"] == t0
        and launch["parameters"]["base_fee_bps"] == 300
        and len(ordered) == row["n"]
        and files == row["files_sha256"]
        and chain == row["chain"] == state["chain"]
        and paired.io.sha(encode(tape)) == row["tape_sha256"]
        and paired.original_input(launch, tape, ordered) == row["input15"],
        "Changed transactions or trades",
    )
    return launch, tape, chain


def recover(root, verified, report):
    """Return {token_sha256: (launch, tape, chain_sha)} for confirmed +80 grids.

    Requires paired.verify(root) and its review.summarize result, optionally
    enriched by attach. No recovery for absent, conflicting or unconfirmed rows.
    """
    plain = (
        _original(report)
        if any("demand_replay" in (item["age80"] or {}) for item in report["launches"])
        else report
    )
    requested = {
        row["token_sha256"]: row["age80"]
        for row in plain["launches"]
        if row["age80"] and row["age80"]["by_nanoton"] is not None
    }
    require(len(requested) == plain["confirmed_forecasts80"], "Missing confirmed grid")
    if not requested:
        return {}
    root = Path(root).absolute()
    receipts = _check_session(root, verified, plain)
    factories = {}
    for item in _ledger(root, verified["ledger"]):
        for account in item["parsed"].get("discovered", ()):
            token = market.token(account)
            if token in requested:
                require(token not in factories, "Ambiguous deployment")
                factories[token] = item
    extra = verified["age80"]
    sub = root / paired.SUB
    targets = {v["file"] for v in requested.values()}
    entries = {
        observer.score_path(sub, item["n"]).name: item
        for item in _ledger(sub, extra["ledger"])
        if observer.score_path(sub, item["n"]).name in targets
    }
    require(
        factories.keys() == requested.keys() and entries.keys() == targets,
        "Unpaired inputs",
    )
    adapter = core.adapter()
    result = {}
    for token, view in requested.items():
        state = extra["summary"]["scores"][token]
        entry = entries[view["file"]]
        try:
            result[token] = _decode(
                adapter, root, factories[token], entry, state, token, receipts
            )
        except Exception:  # noqa: BLE001 - decoder details can contain private input
            raise ValueError("Invalid confirmed age-80 evidence") from None
    return result


def _forecast(flow, compiled, launch, tape):
    t0 = launch["activation_utc"]
    owner = launch["request_sender"]
    require(
        launch["parameters"]["base_fee_bps"] == 300
        and all(event["account"] == launch["account"] for event in tape),
        "Different fee or foreign trades",
    )
    state = second.classify80(
        t0, owner, launch["parameters"], tape, covered_until=t0 + second.DECISION
    )
    require(
        state["status"] == "ok"
        and state["group"] in ("external_interest", "no_external_interest"),
        "Outside the frozen demand cohort",
    )
    features = second.features(t0, owner, tape, state)
    events = [
        (
            v["event_utc"] - t0,
            2 if v["side"] == "sell" else int(v["trader"].upper() == owner.upper()),
        )
        for v in tape
    ]
    ridge = second.probability(flow[0], features)
    process = arrivals_view.probability(compiled, events)
    ready = flow[1] < t0 * observer.NS
    process_ready = compiled[2] < t0 * observer.NS
    return {
        "target": "executed_buy_by_non_creator_address",
        "branch": "recent",
        "prefix_until_exclusive": second.DECISION,
        "age_from": second.ENTRY,
        "age_until_exclusive": second.EXIT,
        "observed_trades": len(tape),
        "probability": ridge,
        "process_probability": process,
        "blended_probability": (ridge + process) / 2,
        "fit": demand_view.FIT,
        "process_fit": arrivals_view.FIT,
        "training_precedes_launch": ready,
        "process_precedes_launch": process_ready,
        "weights_precede_launch": ready and process_ready,
        "offline_replay": True,
        "live": False,
        "trading_signal": False,
        "completeness_proven": False,
        "research_only": True,
        "used_in_policy": False,
        "execution_allowed": False,
    }


def attach(root, verified, report):
    """Add separate offline estimates without altering any original forecast."""
    result = _original(report)
    records = recover(root, verified, result)
    if not records:
        return result
    flow = demand_view.params()
    compiled = arrivals_view.load()
    for item in result["launches"]:
        token = item["token_sha256"]
        if token in records:
            launch, tape, _ = records[token]
            item["age80"]["demand_replay"] = _forecast(flow, compiled, launch, tape)
    return result
