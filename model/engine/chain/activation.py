from __future__ import annotations

from model.engine.chain import transactions as idx

FACTORY = idx.FACTORY
MAX_BODY = 8_000_000
CHECK = idx.require


def factory_candidates(rows):
    """Keep finalized launches without assuming the newest indexed row is terminal."""
    found = {}
    for tx in rows:
        if tx.get("finality") != "finalized":
            continue
        outbound = [m for m in tx["out_msgs"] if idx.opcode(m) == idx.INIT_MEME]
        if idx.opcode(tx["in_msg"]) in idx.DEPLOY_REQUESTS and idx.successful(tx):
            CHECK(len(outbound) == 1, "unresolved Factory request")
            msg = outbound[0]
            launch = idx.deployment(tx, msg)
            account = launch["account"]
            CHECK(
                account == idx.fixed_prefix_address(idx.b64(msg["init_state"]["hash"]))
                and account not in found,
                "invalid or duplicate deployment",
            )
            found[account] = (launch, msg)
        else:
            CHECK(not outbound, "unexpected InitMeme")
    return found


def activation(pair, rows):
    candidate, msg = pair
    CHECK(rows, "empty activation response")
    ordered = idx.chain(rows, candidate["account"])
    return idx.activate(candidate, msg, ordered[0])
