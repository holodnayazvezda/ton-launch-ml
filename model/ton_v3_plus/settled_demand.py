"""Retrospective external-buy count for a confirmed age-80 Uranus prefix.

No requests, inference or orders. The caller verifies request metadata, coverage
and independent receipt times. Two agreeing index reads cannot prove that the
index contains the last transaction or that its records are native chain proofs.
"""

from __future__ import annotations

import re
import time
from hashlib import sha256

import ton_ml_indexed as idx
import ton_verified_local as local
from tonml.core import encode, require

_OBS, _START, _END = 80, 85, 245
_TRADE_OPS = (idx.BUY_EVENT, idx.SELL_EVENT)
_REQUESTS = ("init", "buy", "sell")
_CLAIMS = ("creator_claim", "static_partner_claim")
_ERROR = "Invalid or incomplete settled demand evidence"


def _chain_digest(rows):
    # Identical ordered identity pairs and serialization to paired.Evaluator.
    pairs = [(idx.number(tx["lt"]), idx.hexhash(tx["hash"])) for tx in rows]
    return sha256(encode(pairs)).hexdigest()


def _genesis(launch, head, account, creator):
    """Use the matched factory deployment already verified by second.ingest."""
    factory = launch["factory_tx"]
    msg = head["in_msg"]
    require(
        type(factory["chain_utc"]) is int
        and type(factory["lt"]) is int
        and factory["lt"] > 0
        and re.fullmatch(r"[a-f0-9]{64}", factory["hash"])
        and encode(idx.tx_key(head)) == encode(launch["activation_tx"])
        and idx.hexhash(msg["hash"]) == launch["init_message_hash"]
        and idx.hexhash(msg["init_state"]["hash"]) == launch["state_init_hash"]
        and idx.number(msg["created_at"]) == factory["chain_utc"]
        and idx.number(msg["created_lt"]) > idx.number(factory["lt"])
        and idx.opcode({"opcode": launch["deploy_opcode"]}) in idx.DEPLOY_REQUESTS,
        "Different activation",
    )
    # Recheck genesis account, first predecessor, StateInit, library and creator.
    # Factory-message identity comes from launch above. We have no second factory
    # page here, and therefore do not use the repeated message as a new witness.
    genesis = idx.activate({"account": account, "factory_tx": factory}, msg, head)
    require(
        launch["cohort"] == genesis["cohort"]
        and launch["evidence"] == genesis["evidence"]
        and encode(idx.state_init(msg, creator)) == encode(launch["parameters"]),
        "Changed curve",
    )
    body = idx.read_body(msg, idx.INIT_MEME)
    init = (
        body.load_uint(64),
        body.load_coins(),
        idx.affiliate_config(body),
        idx.affiliate_config(body),
    )
    expected = tuple(
        launch[k]
        for k in (
            "query_id",
            "initial_buy_nanoton",
            "partner_config",
            "referrer_config",
        )
    )
    require(
        not body.remaining_bits
        and not body.remaining_refs
        and encode(init) == encode(expected),
        "Changed init request",
    )


def _execution(tx, rec, first):
    """Only direct requests, confirmed rejections, and recognized fee claims."""
    desc = tx["description"]
    op = rec["operation"]
    require(
        (op == "init") == first
        and op in (*_REQUESTS, *_CLAIMS)
        and rec["bounced"] is False
        and (op not in _REQUESTS or rec["terms"] == "decoded")
        and all(
            idx.opcode(m) in _TRADE_OPS
            for m in tx["out_msgs"]
            if m["destination"] is None
        ),
        "Unsupported operation",
    )
    compute = desc["compute_ph"]
    action = desc.get("action")
    require(compute["skipped"] is False, "No execution")
    if idx.successful(tx):
        require(action["valid"] is True, "Uncertain execution")
    else:
        require(
            not first
            and desc["aborted"] is True
            and compute["success"] is False
            and compute["exit_code"] not in (0, 1)
            and action is None,
            "Uncertain rejection",
        )


def _extra_rate(rec):
    """Only supported v3.1 layouts from ton_r2_referral_steps.effective.

    An affiliate share in a request is not an extra cost at that same rate.
    Never infer a missing rate from the size of the observed transfer.
    """
    partner = rec["partner_id"] is not None
    referrer = rec["referrer_id"] is not None
    x, y = rec["partner_fee_bps"], rec["referrer_fee_bps"]
    if not referrer and y == 0 and ((not partner and x == 0) or (partner and x == 60)):
        return x
    if referrer and not partner and x == 0 and y is None and rec["operation"] == "sell":
        return 0
    if (
        referrer
        and partner
        and x == 60
        and y in (1666, 3333)
        and rec["operation"] in ("buy", "sell")
    ):
        return 50
    raise ValueError("Unsupported affiliate layout")


def _check_fill(p, before, rec, event):
    """Complement idx.curve_step with a fee budget and strict supply cap."""
    supply, raised, _ = before
    x, y = p["alpha"] - supply, p["beta"] + raised
    fee_den = 10_000 + p["base_fee_bps"] + _extra_rate(rec)
    amount = rec["requested_amount"]
    gross = amount if event["side"] == "buy" else y * amount // (x + amount)
    quote = gross * 10_000 // fee_den
    if event["side"] == "buy":
        remaining = p["on_sell_supply"] - supply
        require(0 < remaining < x, "No available supply")
        # Strictly more than the remaining supply triggers the capped purchase.
        # A match at equality still has a sellable curve.
        clipped = x * quote // (y + quote) > remaining
        require(event["graduated"] is clipped, "Graduation differs")
        if clipped:
            require(event["jetton_raw"] == remaining, "Unfilled final supply")
            quote = (y * remaining + x - remaining - 1) // (x - remaining)
    require(
        event["quote_nanoton"] == quote
        and sum(event["fees_nanoton"].values()) <= gross - quote,
        "Unverified trade fee or credit",
    )


def _events(rows, launch, creator):
    start = launch["activation_utc"]
    state = (0, 0, False)
    seen = set()
    messages = set()
    prev_mc = 0
    events = []
    for i, tx in enumerate(rows):
        # As in second.ingest, validate all message bodies, opcodes, senders,
        # unique hashes per direction, state code, receipt fields and output count.
        local._envelope(tx, idx, messages)
        require(
            tx["account_state_before"].get("account_status")
            in (None, tx["orig_status"])
            and tx["account_state_after"].get("account_status")
            in (None, tx["end_status"]),
            "Conflicting account status",
        )
        if i:
            require(
                encode(rows[i - 1]["account_state_after"])
                == encode(tx["account_state_before"]),
                "Conflicting account states",
            )
        rec = idx.transaction(tx, start)
        require(
            rec["hash"] not in seen
            and rec["mc_seqno"] >= prev_mc
            and rec["mc_seqno"] > 0,
            "Duplicate or unordered transaction",
        )
        seen.add(rec["hash"])
        prev_mc = rec["mc_seqno"]
        _execution(tx, rec, i == 0)
        event = idx.trade(tx, rec)
        expected = (
            rec["status"] == "success"
            and rec["operation"] in _REQUESTS
            and (i > 0 or rec["requested_amount"] > 0)
        )
        require((event is not None) == expected, "Missing or spurious execution")
        if event is None:
            continue
        actor = idx.address(event["trader"])
        require(i > 0 or actor == creator, "Initial trader")
        previous = state
        state = idx.curve_step(launch["parameters"], previous, rec, event)
        _check_fill(launch["parameters"], previous, rec, event)
        events.append(event)
    return events


def _inspect(launch, tape, chain_sha, pages):
    require(
        type(launch) is dict
        and type(tape) is list
        and type(chain_sha) is str
        and re.fullmatch(r"[a-f0-9]{64}", chain_sha)
        and type(pages) is list
        and len(pages) == 2,
        "Invalid settlement shape",
    )
    t0 = launch["activation_utc"]
    require(
        type(t0) is int and t0 > 0 and (t0 + _END) * 10**9 <= time.time_ns(),
        "Window has not closed",
    )
    account = idx.address(launch["account"])
    creator = idx.address(launch["request_sender"])
    for page in pages:
        require(
            type(page) is list
            and 0 < len(page) < 1000
            and all(
                type(tx) is dict
                and type(tx["now"]) is int
                and t0 <= tx["now"] < t0 + _END
                and type(tx["out_msgs"]) is list
                for tx in page
            ),
            "Empty, truncated or out of range",
        )
    # Compare canonical decoded transactions, including non-trades, not HTTP gzip
    # bytes or index metadata unrelated to the requested account.
    require(
        len(pages[0]) == len(pages[1])
        and all(encode(a) == encode(b) for a, b in zip(*pages, strict=True)),
        "Different repeats",
    )
    rows = idx.chain(pages[0], account)
    require(rows == pages[0] and rows[0]["now"] == t0, "Unexpected ordering or start")
    prefix = [tx for tx in rows if tx["now"] < t0 + _OBS]
    require(_chain_digest(prefix) == chain_sha, "Changed 80-second transaction history")
    _genesis(launch, rows[0], account, creator)
    events = _events(rows, launch, creator)
    require(
        encode([e for e in events if e["age_seconds"] < _OBS]) == encode(tape),
        "Changed 80-second trades",
    )
    hits = [
        e["age_seconds"]
        for e in events
        if _START <= e["age_seconds"] < _END
        and e["side"] == "buy"
        and e["trader"].upper() != creator.upper()
    ]
    return {
        "external_buys": len(hits),
        "first_external_age_s": hits[0] if hits else None,
        "transactions": len(rows),
        "chain_sha256": _chain_digest(rows),
    }


def inspect(launch, tape, chain_sha, pages):
    """Validate two decoded [activation,+245) responses, then count buys in [85,245).

    Supply the confirmed launch and tape from second.ingest and the ordered-chain
    digest from paired.Evaluator. Each page must come from a closed ascending
    request for this one account (limit=1000, offset=0), decoded by
    observer.io.decode_body. Independent HTTP receipts are the caller's duty.
    A buy is an executed curve event, not a request, a distinct buyer, native
    transfer finality at the trader, a clean cash flow or a profit. Unknown
    calls or fee layouts of executed trades leave the whole example unscored.
    Raises ValueError without leaking indexed accounts or treating failures as zero.
    """
    try:
        return _inspect(launch, tape, chain_sha, pages)
    except Exception:  # noqa: BLE001, S110 - intentionally discard every decoder error and raw payload
        pass
    raise ValueError(_ERROR)
