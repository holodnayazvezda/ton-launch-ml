from __future__ import annotations

import base64
import re
from dataclasses import asdict
from datetime import datetime, timezone

from pytoniq_core import Cell, StateInit

from model.engine.chain.curve import CurveState, storage_curve
from model.engine.chain.deployment import (
    DEPLOY_REQUESTS,
    FACTORY,
    INIT_MEME,
    MEME_CODE_HASH,
    MEME_LIBRARY_HASH,
    affiliate_config,
    fixed_prefix_address,
)
from model.engine.chain.swaps import (
    BUY_EVENT,
    BUY_REQUEST,
    SELL_EVENT,
    SELL_REQUEST,
    event_trade,
)
from model.engine.chain.validation import raw_address

LIMIT = 1000
HORIZON = 1800
MAX_BODY = 48_000_000
ADDRESS = re.compile(r"(?:0|-1):[0-9A-F]{64}")
NUMBER = re.compile(r"0|[1-9][0-9]*")
EVIDENCE = "toncenter_v3_index_only"


def date_utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).date().isoformat()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def unique(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "Duplicate field " + k)
        out[k] = v
    return out


def number(s):
    if type(s) is int:
        require(s >= 0, "Negative integer")
        return s
    require(type(s) is str and NUMBER.fullmatch(s), "Non-canonical unsigned integer")
    return int(s)


def b64(s):
    require(type(s) is str, "Expected base64 string")
    return base64.b64decode(s, validate=True)


def hexhash(s):
    value = b64(s)
    require(len(value) == 32, "Invalid hash")
    return value.hex()


def address(s):
    require(type(s) is str and ADDRESS.fullmatch(s), "Invalid raw address")
    return s


def opcode(msg):
    s = msg.get("opcode") if msg else None
    if s is None:
        return None
    require(
        type(s) is str and re.fullmatch("0x[0-9a-fA-F]{1,8}", s), "Malformed opcode"
    )
    return int(s, 16)


def successful(tx):
    d = tx["description"]
    compute = d.get("compute_ph") or {}
    action = d.get("action") or {}
    return (
        d["type"] == "ord"
        and d["aborted"] is False
        and d["destroyed"] is False
        and compute.get("success") is True
        and compute.get("exit_code") == 0
        and action.get("success") is True
        and action.get("result_code") == 0
    )


def tx_key(tx):
    return dict(
        chain_utc=number(tx["now"]), lt=number(tx["lt"]), hash=hexhash(tx["hash"])
    )


def chain(rows, account):
    ordered = sorted(rows, key=lambda r: number(r["lt"]))
    for tx in ordered:
        require(
            tx["account"] == account
            and tx["emulated"] is False
            and tx["finality"] == "finalized",
            "Foreign or unfinalized transaction",
        )
        tx_key(tx)
    for a, b in zip(ordered, ordered[1:]):
        require(
            number(a["lt"]) < number(b["lt"]) and a["now"] <= b["now"],
            "Account time is reversed",
        )
        require(
            a["hash"] == b["prev_trans_hash"]
            and number(a["lt"]) == number(b["prev_trans_lt"]),
            "Broken transaction predecessor for " + account,
        )
        require(
            hexhash(a["account_state_after"]["hash"])
            == hexhash(b["account_state_before"]["hash"]),
            "Broken account-state chain for " + account,
        )
    return ordered


def checked_cell(field):
    cell = Cell.one_from_boc(b64(field["body"]))
    require(cell.hash.hex() == hexhash(field["hash"]), "BOC hash mismatch")
    return cell


def read_body(msg, op):
    body = checked_cell(msg["message_content"]).begin_parse()
    require(body.load_uint(32) == op, "Indexed opcode and payload differ")
    return body


def state_init(msg, creator=None):
    cell = checked_cell(msg["init_state"])
    init = StateInit.deserialize(cell.begin_parse())
    require(
        cell.hash == init.serialize().hash
        and init.split_depth == 8
        and init.special is None
        and init.library is None
        and init.code is not None
        and init.data is not None,
        "Unsupported original StateInit",
    )
    require(
        init.code.type_ == 2
        and len(init.code.bits) == 264
        and not init.code.refs
        and init.code.hash.hex() == MEME_CODE_HASH
        and init.code.bits.tobytes() == bytes.fromhex("02" + MEME_LIBRARY_HASH),
        "Wrong Meme code or library",
    )
    require(
        fixed_prefix_address(cell.hash) == msg["destination"],
        "Mismatched StateInit destination",
    )
    if creator is not None:
        config = init.data.begin_parse().load_ref().begin_parse()
        require(
            raw_address(config.load_address()) == creator,
            "Factory sender and StateInit creator differ",
        )
    params, state, initialized, migrated, fees = storage_curve(init.data)
    require(
        not initialized
        and not migrated
        and state == CurveState(0, 0)
        and fees == (0, 0),
        "Unexpected initial curve state",
    )
    return asdict(params)


def deployment(tx, msg):
    im = tx["in_msg"]
    require(
        tx["account"] == FACTORY
        and successful(tx)
        and opcode(im) in DEPLOY_REQUESTS
        and im["destination"] == FACTORY
        and im["bounced"] is False,
        "Invalid deploy request",
    )
    source = address(im["source"])
    require(
        msg["source"] == FACTORY
        and msg["bounced"] is False
        and opcode(msg) == INIT_MEME,
        "Invalid outgoing InitMeme",
    )
    require(
        number(msg["created_at"]) == tx["now"]
        and number(msg["created_lt"]) > number(tx["lt"]),
        "Factory message clock mismatch",
    )
    request = read_body(im, opcode(im))
    launch = read_body(msg, INIT_MEME)
    query_id = request.load_uint(64)
    require(
        query_id == launch.load_uint(64),
        "Factory request and InitMeme query IDs differ",
    )
    amount = launch.load_coins()
    partner, referrer = affiliate_config(launch), affiliate_config(launch)
    require(
        not launch.remaining_bits and not launch.remaining_refs,
        "Unsupported InitMeme tail",
    )
    return dict(
        account=address(msg["destination"]),
        factory_tx=tx_key(tx),
        request_sender=source,
        parameters=state_init(msg, source),
        initial_buy_nanoton=amount,
        query_id=query_id,
        partner_config=partner,
        referrer_config=referrer,
        deploy_opcode=im["opcode"],
        init_message_hash=hexhash(msg["hash"]),
        state_init_hash=hexhash(msg["init_state"]["hash"]),
    )


def activate(candidate, msg, tx):
    if (
        tx["account"] == candidate["account"]
        and number(tx["prev_trans_lt"]) == 0
        and (tx.get("in_msg") or {}).get("hash") == msg["hash"]
        and tx["description"]["aborted"]
    ):
        raise ValueError("InitMeme activation aborted")
    require(
        candidate["account"] == tx["account"]
        and successful(tx)
        and number(tx["prev_trans_lt"]) == 0
        and hexhash(tx["prev_trans_hash"]) == "00" * 32
        and tx["orig_status"] == "nonexist"
        and tx["end_status"] == "active",
        "Not a canonical successful genesis",
    )
    # TON Center omits the expanded code_hash on some historical state rows.
    # The code is still independently present in the two matching StateInit BOCs.
    code = tx["account_state_after"]["code_hash"]
    require(
        code is None or hexhash(code) == MEME_CODE_HASH, "Unexpected activation code"
    )
    im = tx["in_msg"]
    require(
        im
        and im["hash"] == msg["hash"]
        and im["bounced"] is False
        and im["source"] == FACTORY
        and im["destination"] == candidate["account"]
        and opcode(im) == INIT_MEME
        and im["value"] == msg["value"],
        "Mismatched Factory and activation messages",
    )
    for field in ("message_content", "init_state"):
        require(
            checked_cell(im[field]).hash.hex() == hexhash(msg[field]["hash"]),
            "Activation payload differs",
        )
    require(
        number(im["created_lt"]) == number(msg["created_lt"]) < number(tx["lt"])
        and number(im["created_at"]) == number(msg["created_at"]) <= tx["now"],
        "Mismatched activation clock",
    )
    return dict(
        **candidate,
        activation_utc=tx["now"],
        activation_tx=tx_key(tx),
        covered_seconds=HORIZON,
        activation_code_crosscheck="index_missing" if code is None else "matched",
        cohort=date_utc(candidate["factory_tx"]["chain_utc"]),
        evidence=EVIDENCE,
    )


def affiliate_ref(cell):
    if cell is None:
        return None
    b = cell.begin_parse()
    require(b.remaining_bits in (256, 272), "Unexpected affiliate layout")
    # Some accepted requests supply only the ID. Do not invent a missing fee rate.
    config = dict(
        id=b.load_bytes(32).hex(), fee_bps=b.load_uint(16) if b.remaining_bits else None
    )
    require(
        not b.remaining_bits and not b.remaining_refs, "Unexpected affiliate fields"
    )
    return config


def request_details(msg):
    """The amount and minimum are in opposite units for the two directions."""
    op = opcode(msg)
    require(
        op in (INIT_MEME, BUY_REQUEST, SELL_REQUEST) and msg["bounced"] is False,
        "Not a direct request",
    )
    sender = address(msg["source"])
    body = read_body(msg, op)
    query_id, amount = body.load_uint(64), body.load_coins()
    if op == INIT_MEME:
        require(sender == FACTORY, "Unexpected InitMeme sender")
        minimum = 0
        owner = None
        excess = None
        partner, referrer = affiliate_config(body), affiliate_config(body)
    else:
        minimum = body.load_coins()
        owner = (
            sender if op == BUY_REQUEST else address(raw_address(body.load_address()))
        )
        excess = raw_address(body.load_address())
        partner = affiliate_ref(body.load_maybe_ref())
        referrer = affiliate_ref(body.load_maybe_ref())
    require(
        not body.remaining_bits and not body.remaining_refs,
        "Unparsed trade request suffix",
    )
    return dict(
        query_id=query_id,
        requested_amount=amount,
        min_out=minimum,
        request_owner=owner,
        excess_destination=excess,
        partner_fee_bps=partner["fee_bps"] if partner else 0,
        referrer_fee_bps=referrer["fee_bps"] if referrer else 0,
        partner_id=partner["id"] if partner else None,
        referrer_id=referrer["id"] if referrer else None,
    )


OP_NAMES = {
    INIT_MEME: "init",
    BUY_REQUEST: "buy",
    SELL_REQUEST: "sell",
    0xAD7269A8: "creator_claim",
    0x7F4BCBF4: "static_partner_claim",
}
REQUEST_FIELDS = (
    "query_id",
    "requested_amount",
    "min_out",
    "request_owner",
    "excess_destination",
    "partner_fee_bps",
    "referrer_fee_bps",
    "partner_id",
    "referrer_id",
)


def tx_status(tx):
    return (
        "success"
        if successful(tx)
        else "aborted"
        if tx["description"]["aborted"]
        else "not_successful"
    )


def transaction(tx, start):
    """Use only the current transaction and incoming payload. No later route outcomes."""
    im = tx["in_msg"] or {}
    desc = tx["description"]
    compute = desc.get("compute_ph") or {}
    action = desc.get("action") or {}
    op = opcode(im)
    details = dict.fromkeys(REQUEST_FIELDS)
    terms = "not_trade_request"
    if op in (INIT_MEME, BUY_REQUEST, SELL_REQUEST) and im["bounced"] is False:
        try:
            details = request_details(im)
            terms = "decoded"
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
        ) as exc:
            # Failed requests may be malformed. They are retained, never silently
            # treated as an executed buy, or as a request for zero principal.
            terms = "unparsed_" + type(exc).__name__
    if im:
        require(im["destination"] == tx["account"], "Wrong inbound message destination")
    fees = number(tx["total_fees"])
    op_name = "bounce" if im.get("bounced") else OP_NAMES.get(op, "other")
    return dict(
        account=tx["account"],
        lt=number(tx["lt"]),
        hash=hexhash(tx["hash"]),
        prev_trans_lt=number(tx["prev_trans_lt"]),
        prev_trans_hash=hexhash(tx["prev_trans_hash"]),
        utime=tx["now"],
        age_seconds=tx["now"] - start,
        mc_seqno=number(tx["mc_block_seqno"]),
        trace_id=hexhash(tx["trace_id"]) if tx.get("trace_id") else None,
        in_msg_hash=hexhash(im["hash"]) if im else None,
        sender=im.get("source"),
        op=im.get("opcode"),
        operation=op_name,
        bounced=im.get("bounced"),
        terms=terms,
        **details,
        message_value_nanoton=number(im["value"])
        if im.get("value") is not None
        else None,
        message_created_utc=number(im["created_at"])
        if im.get("created_at") is not None
        else None,
        status=tx_status(tx),
        aborted=desc["aborted"],
        exit_code=compute.get("exit_code"),
        compute_success=compute.get("success"),
        compute_skipped=compute.get("skipped"),
        action_code=action.get("result_code"),
        action_success=action.get("success"),
        total_fees_nanoton=fees,
        gas_fees_nanoton=number(compute["gas_fees"])
        if compute.get("gas_fees") is not None
        else None,
        gas_used=number(compute["gas_used"])
        if compute.get("gas_used") is not None
        else None,
        out_messages=len(tx["out_msgs"]),
        state_before=hexhash(tx["account_state_before"]["hash"]),
        state_after=hexhash(tx["account_state_after"]["hash"]),
    )


def trade(tx, row):
    matches = [
        m
        for m in tx["out_msgs"]
        if m["destination"] is None and opcode(m) in (BUY_EVENT, SELL_EVENT)
    ]
    if not matches:
        return None
    require(
        len(matches) == 1 and successful(tx) and row["terms"] == "decoded",
        "Trade lacks one supported request and event",
    )
    msg = matches[0]
    op = opcode(tx["in_msg"])
    require(
        msg["source"] == tx["account"]
        and number(msg["created_at"]) == tx["now"]
        and number(msg["created_lt"]) > row["lt"],
        "Unexpected trade message envelope",
    )
    body = checked_cell(msg["message_content"])
    require(
        body.begin_parse().load_uint(32) == opcode(msg), "Event opcode and body differ"
    )
    event = event_trade(body)
    require(
        event.amount_in <= row["requested_amount"]
        and event.amount_out >= row["min_out"],
        "Execution outside request bounds",
    )
    if op == INIT_MEME:
        require(
            event.side == "buy"
            and row["sender"] == FACTORY
            and row["prev_trans_lt"] == 0,
            "Invalid initial purchase",
        )
        origin = "factory_initial_buy"
    else:
        require(
            op == (BUY_REQUEST if event.side == "buy" else SELL_REQUEST)
            and row["request_owner"] == event.trader,
            "Trade side or owner mismatch",
        )
        origin = "ordinary_trade"
    return dict(
        **asdict(event),
        project="uranus",
        account=tx["account"],
        quote_nanoton=event.quote_nanoton,
        jetton_raw=event.jetton_raw,
        origin=origin,
        query_id=row["query_id"],
        transaction_hash=row["hash"],
        message_hash=hexhash(msg["hash"]),
        event_utc=tx["now"],
        transaction_lt=row["lt"],
        age_seconds=row["age_seconds"],
        evidence=EVIDENCE,
    )


def curve_step(params, state, row, event):
    """Check curve amounts from before/after. A graduating buy has a capped branch."""
    supply, raised, done = state
    require(not done, "Trade after graduation")
    j = params["alpha"] - supply
    t = params["beta"] + raised
    q = event["quote_nanoton"]
    u = event["jetton_raw"]
    require(j > 0 and t > 0 and q > 0 and u > 0, "Invalid curve inputs")
    gross = row["requested_amount"]
    if event["side"] == "buy":
        new = (supply + u, raised + q, event["graduated"])
        if not event["graduated"]:
            require(u == j * q // (t + q), "Inconsistent buy output")
        else:
            require(
                new[0] == params["on_sell_supply"] or new[1] == params["raising_funds"],
                "Graduation not at a reserve threshold",
            )
    else:
        gross = t * u // (j + u)
        require(
            u == row["requested_amount"] and q <= gross,
            "Inconsistent sale credit or output",
        )
        new = (supply - u, raised - gross, False)
    require(
        new[:2] == (event["circulating_supply_raw"], event["raised_funds_nanoton"])
        and min(new[:2]) >= 0,
        "Discontinuous curve state",
    )
    # Infer a compatible total rate for the executed amount only. A referral
    # field can be a revenue share. Do not add it to the fee paid by users.
    if not new[2]:
        lo = max(0, gross * 10000 // (q + 1) + 1 - 10000)
        hi = gross * 10000 // q - 10000
        require(0 <= lo <= hi, "No integer fee agrees with this event")
        row["total_fee_bps_min"], row["total_fee_bps_max"] = lo, hi
        if row["partner_fee_bps"] is not None:
            given = params["base_fee_bps"] + row["partner_fee_bps"]
            row["base_plus_partner_matches"] = lo <= given <= hi
    return new
