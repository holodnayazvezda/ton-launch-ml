from __future__ import annotations

from model.engine.chain import page_contract as pattern
from model.engine.chain import verification as local
from model.engine.common.artifacts import require


def _decode(pair, rows, first):
    """Decode the first 15 seconds and count buyers with failed requests.

    Both pages have passed _page, which orders the chain, verifies predecessor
    links, finality, account, uniqueness and every message envelope.
    """
    feed = first.probe.feed
    idx = feed.idx
    launch = feed.activation(pair, rows)
    t0 = rows[0]["now"]
    master = launch["account"]
    require(
        launch["activation_utc"] == t0
        and idx.successful(rows[0])
        and idx.number(rows[0]["prev_trans_lt"]) == 0,
        "Activation",
    )
    records, ids, events = [], [], []
    failed, accepted = set(), set()
    state = (0, 0, False)
    for i, tx in enumerate(rows):
        require(
            tx["account"] == master
            and t0 <= tx["now"] < t0 + 15
            and tx["emulated"] is False
            and tx["finality"] == "finalized",
            "Closed master prefix",
        )
        record = idx.transaction(tx, t0)
        op = idx.opcode(tx["in_msg"])
        require((op == idx.INIT_MEME) == (i == 0), "Activation operation")
        if op in (idx.INIT_MEME, idx.BUY_REQUEST, idx.SELL_REQUEST):
            local._need(record["terms"] == "decoded", "Неподтверждённые условия заявки")
        event = idx.trade(tx, record)
        if event is not None:
            state = idx.curve_step(launch["parameters"], state, record, event)
            events.append(event)
        if record["operation"] == "buy":
            actor = record["sender"]
            require(type(actor) is str, "Missing buyer")
            if event is not None:
                accepted.add(actor.upper())
            else:
                require(record["request_owner"] == actor, "Missing order owner")
                failed.add(actor.upper())
        records.append(record)
        ids.append(first._identity(tx))
    payload = first.make_prefix(launch, events, feed.FACTORY)
    payload.update(schema=first.probe.earliness.CLIPPED, through_utc_exclusive=t0 + first.AGE)
    _, _, age = first.probe.earliness._validated(payload)
    require(age == first.AGE == 15, "Observation age")
    flags = (records[0]["query_id"] == 0, len(failed - accepted), len(failed))
    observation = {
        "jetton": master,
        "t0": t0,
        "prefix": payload,
        "ordered_transactions": ids,
    }
    return observation, records, flags
