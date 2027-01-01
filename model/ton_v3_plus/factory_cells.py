"""One checked BOC per transaction body and pin, limited to a single transaction.

The static deployment routines mirror ton_ml_indexed and ton_ml_latency.
The accompanying test checks their syntax trees excluding reader injection.
No dynamic code, handler changes, persistent cache or model state.
"""

from __future__ import annotations

import ton_ml_indexed as idx
import ton_verified_local as local
from ton_ml_indexed import (
    DEPLOY_REQUESTS,
    FACTORY,
    INIT_MEME,
    MEME_CODE_HASH,
    MEME_LIBRARY_HASH,
    CurveState,
    StateInit,
    address,
    affiliate_config,
    asdict,
    fixed_prefix_address,
    hexhash,
    number,
    opcode,
    raw_address,
    require,
    storage_curve,
    successful,
    tx_key,
)
from ton_ml_latency import CHECK
from ton_v3_plus import confirm as c


class _Reader:
    """Small index interface used by _envelope. Only immutable strings are keys."""

    __slots__ = ("_cells",)

    FACTORY = idx.FACTORY
    MEME_CODE_HASH = idx.MEME_CODE_HASH
    BUY_EVENT = idx.BUY_EVENT
    SELL_EVENT = idx.SELL_EVENT
    number = staticmethod(idx.number)
    address = staticmethod(idx.address)
    hexhash = staticmethod(idx.hexhash)
    opcode = staticmethod(idx.opcode)
    successful = staticmethod(idx.successful)

    def __init__(self):
        self._cells = {}

    def checked_cell(self, field):
        body, pin = field["body"], field["hash"]
        if (
            type(body) is not str
            or type(pin) is not str
            or len(body) > 16384
            or len(pin) > 64
        ):
            return idx.checked_cell(field)
        key = body, pin
        if key in self._cells:
            return self._cells[key]
        cell = idx.checked_cell(field)
        if len(self._cells) < 16:
            self._cells[key] = cell
        return cell

    def verified(self, ordered):
        seen = set()
        for tx in ordered:
            self._cells.clear()
            local._envelope(tx, self, seen)
            yield tx
        self._cells.clear()

    def read_body(self, msg, op):
        body = self.checked_cell(msg["message_content"]).begin_parse()
        require(body.load_uint(32) == op, "Indexed opcode and payload differ")
        return body

    def state_init(self, msg, creator=None):
        cell = self.checked_cell(msg["init_state"])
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

    def deployment(self, tx, msg):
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
        request = self.read_body(im, opcode(im))
        launch = self.read_body(msg, INIT_MEME)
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
        return dict(  # noqa: C408 - preserve the reference AST
            account=address(msg["destination"]),
            factory_tx=tx_key(tx),
            request_sender=source,
            parameters=self.state_init(msg, source),
            initial_buy_nanoton=amount,
            query_id=query_id,
            partner_config=partner,
            referrer_config=referrer,
            deploy_opcode=im["opcode"],
            init_message_hash=hexhash(msg["hash"]),
            state_init_hash=hexhash(msg["init_state"]["hash"]),
        )

    def factory_candidates(self, rows):
        """Keep finalized launches without assuming the newest indexed row is terminal."""
        found = {}
        for tx in rows:
            if tx.get("finality") != "finalized":
                continue
            outbound = [m for m in tx["out_msgs"] if idx.opcode(m) == idx.INIT_MEME]
            if idx.opcode(tx["in_msg"]) in idx.DEPLOY_REQUESTS and idx.successful(tx):
                CHECK(len(outbound) == 1, "unresolved Factory request")
                msg = outbound[0]
                launch = self.deployment(tx, msg)
                a = launch["account"]
                CHECK(
                    a == idx.fixed_prefix_address(idx.b64(msg["init_state"]["hash"]))
                    and a not in found,
                    "invalid or duplicate deployment",
                )
                found[a] = (launch, msg)
            else:
                CHECK(not outbound, "unexpected InitMeme")
        return found


def decode(raw, start_utc, end_utc_exclusive):
    """Same JSON/gzip grammar, chain, state links, envelopes and deployments.

    Validate every envelope before interpreting that transaction. The common
    seen set and common launch map cover the whole page. For an out-of-range
    page validate the envelopes and let Factory report the original range
    error before decoding deployments.
    """
    try:
        txs, _ = c._decode(raw)
    except c._Reject:
        raise ValueError("Invalid Factory response") from None
    require(0 < len(txs) < idx.LIMIT, "Empty or full Factory page")
    rows = idx.chain(txs, idx.FACTORY)
    require(
        len({idx.hexhash(t["hash"]) for t in rows}) == len(rows),
        "Duplicate transaction",
    )
    reader = _Reader()
    stream = reader.verified(rows)
    if not (start_utc <= rows[0]["now"] and rows[-1]["now"] < end_utc_exclusive):
        for _ in stream:
            pass
        return rows, {}
    return rows, reader.factory_candidates(stream)
