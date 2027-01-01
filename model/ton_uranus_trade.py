# /// script
# requires-python = ">=3.13"
# dependencies = ["pytoniq-core==0.2.1"]
# ///
"""Read Uranus bonding-curve trade events from an already scoped account history."""

import argparse
from collections import Counter, deque
from dataclasses import asdict, dataclass
import hashlib
from http.client import HTTPException
import json
from pathlib import Path

from pytoniq_core.boc.deserialize import BocError
from pytoniq_core.boc.slice import SliceError
from pytoniq_core.tlb.tlb import TlbError
from pytoniq_core.tlb.transaction import ExternalMsgInfo, ExternalOutMsgInfo, InternalMsgInfo

import ton_dedust as dex
from ton_dedust_factory import message_cells, successful
from ton_native_proof import NativeProofClient, one_match, parse_block
from ton_uranus_factory import FACTORY, destination_activation, factory_candidate

# The event decoder is also used by the standalone model. Avoid importing legacy
# download clients (and creating their data directories) just for this error list.
EVIDENCE_ERRORS = (OSError, ValueError, KeyError, BocError, SliceError, TlbError, HTTPException)


PROJECT = "uranus"
BUY_EVENT = 0xA0AA6BC2
SELL_EVENT = 0x3AB0FCCC
INIT_MEME = 0x796F5A0C
BUY_REQUEST = 0x94826557
SELL_REQUEST = 0x646AD424
FEE_NAMES = ("creator", "protocol", "partner", "referrer")
PROBE = dex.ROOT / "data/ton_uranus_trade_probe"
TEST_WINDOW_SECONDS = 600


@dataclass(frozen=True)
class Trade:
    side: str
    trader: str
    amount_in: int
    amount_out: int
    fees_nanoton: dict
    circulating_supply_raw: int
    raised_funds_nanoton: int
    graduated: bool | None

    @property
    def quote_nanoton(self):
        return self.amount_in if self.side == "buy" else self.amount_out

    @property
    def jetton_raw(self):
        return self.amount_out if self.side == "buy" else self.amount_in


def event_trade(body):
    """Decode the exact field layout published for v3.1, including inline fees."""
    source = body.begin_parse()
    operation = source.load_uint(32)
    dex.require(operation in (BUY_EVENT, SELL_EVENT), "not a documented Uranus trade event")
    buying = operation == BUY_EVENT
    trader = dex.raw_address(source.load_address())
    amount_in, amount_out = source.load_coins(), source.load_coins()
    fees = {name: source.load_coins() for name in FEE_NAMES}
    supply, raised = source.load_coins(), source.load_coins()
    graduated = source.load_bool() if buying else None
    dex.require(trader is not None and min(amount_in, amount_out) > 0,
                "trade event does not identify a trader and positive amounts")
    dex.require(source.remaining_bits == source.remaining_refs == 0, "unsupported trailing fields in Uranus trade event")
    return Trade("buy" if buying else "sell", trader, amount_in, amount_out, fees, supply, raised, graduated)


def classify_request(tx, event, account):
    incoming = tx.in_msg
    dex.require(incoming is not None and isinstance(incoming.info, InternalMsgInfo) and not incoming.info.bounced
                and dex.raw_address(incoming.info.dest) == account, "trade has no ordinary incoming request for the Meme")
    message = incoming.body.begin_parse()
    operation, query = message.load_uint(32), message.load_uint(64)
    sender = dex.raw_address(incoming.info.src)
    amount = message.load_coins()
    if operation == INIT_MEME:
        dex.require(sender == FACTORY and event.side == "buy" and incoming.init is not None and tx.prev_trans_lt == 0,
                    "factory initial buy is not bound to the deployment")
        dex.require(event.amount_in <= amount, "initial buy exceeds its request amount")
        return "factory_initial_buy", query
    dex.require(operation == (BUY_REQUEST if event.side == "buy" else SELL_REQUEST),
                "trade event and request directions differ")
    minimum = message.load_coins()
    owner = sender if event.side == "buy" else dex.raw_address(message.load_address())
    dex.require(owner == event.trader, "trade event trader differs from its request")
    dex.require(event.amount_in <= amount and event.amount_out >= minimum,
                "trade event amounts differ from request bounds")
    return "ordinary_trade", query


def trade_from_transaction(tx, account):
    """Return the emitted trade, rather than inferring fills from transfer totals."""
    dex.require(tx.account_addr.hex().upper() == account.split(":", 1)[1], "wrong Meme account")
    _, outgoing = message_cells(tx)
    matches = [
        (message, cell) for message, cell in zip(tx.out_msgs, outgoing, strict=True)
        if isinstance(message.info, ExternalOutMsgInfo) and dex.operation(message) in (BUY_EVENT, SELL_EVENT)
    ]
    if not matches:
        return None
    dex.require(len(matches) == 1 and successful(tx), "unsupported multiple trade events or unsuccessful transaction")
    message, cell = matches[0]
    dex.require(dex.raw_address(message.info.src) == account, "trade event was not emitted by the Meme account")
    event = event_trade(message.body)
    origin, query = classify_request(tx, event, account)
    return {
        **asdict(event), "project": PROJECT, "account": account,
        "quote_nanoton": event.quote_nanoton, "jetton_raw": event.jetton_raw,
        "origin": origin, "query_id": query, "transaction_hash": tx.cell.hash.hex(), "message_hash": cell.hash.hex(),
        "event_utc": tx.now, "transaction_lt": tx.lt, "evidence": "bonding_curve_event_only",
    }


def checked_trades(records, account, head_lt, head_hash):
    """Verify the raw chain from activation through a caller-authenticated account tip."""
    transactions = [dex.decode_transaction(record, account) for record in records]
    dex.require(transactions and transactions[0].prev_trans_lt == 0 and transactions[0].prev_trans_hash == bytes(32),
                "Meme transaction history does not start at account creation")
    head = transactions[-1]
    dex.require((head.lt, head.cell.hash.hex()) == (head_lt, head_hash.lower()),
                "Meme history differs from the authenticated head")
    for previous, current in zip(transactions, transactions[1:]):
        dex.check_link(previous, current)
    return [event for tx in transactions if (event := trade_from_transaction(tx, account)) is not None]


def check_receipt(receipt):
    block, seqno, _ = parse_block(receipt["masterchain_block"], -1)
    dex.require(receipt["status"] == "certified_account_heads" and receipt["masterchain_seqno"] == seqno,
                "not a stored native account-head receipt")
    commands = receipt["commands"]
    for command in commands:
        bits = command["transcript"].encode()
        dex.require(command["exit_code"] == 0 and len(bits) == command["transcript_bytes"]
                    and hashlib.sha256(bits).hexdigest() == command["transcript_sha256"],
                    "captured native command transcript differs from the receipt")
    dex.require(sum(command["action"] == "masterchain_proof" for command in commands) == 1,
                "receipt omits the exact masterchain proof command")
    remaining = deque(commands)

    def recorded(action, request):
        dex.require(bool(remaining) and (remaining[0]["action"], remaining[0]["command"]) == (action, request),
                    "native transcript action differs from the exact receipt request")
        return remaining.popleft()

    checkpoint = parse_block(receipt["checkpoint"], -1)[0]
    output, proof_end = NativeProofClient._exact_proof(recorded, "masterchain_proof", checkpoint, block)
    timestamp = one_match(r"^last block in chain was generated at (\d+) \(", output, "recorded proved masterchain time")
    dex.require(proof_end < timestamp.start() and int(timestamp[1]) == receipt["masterchain_gen_utc"],
                "recorded masterchain time differs from the receipt")
    if "predecessor" in receipt:
        predecessor, predecessor_seqno, _ = parse_block(receipt["predecessor"], -1)
        dex.require(receipt["predecessor_seqno"] == predecessor_seqno < seqno,
                    "recorded masterchain predecessor is inconsistent")
        NativeProofClient._exact_proof(recorded, "masterchain_ancestor_proof", block, predecessor)
    accounts = receipt["accounts"]
    dex.require(bool(accounts), "empty recorded account receipt")
    checked_accounts = set()
    for _ in accounts:
        dex.require(bool(remaining) and remaining[0]["action"] == "account_proof", "missing recorded account proof")
        request = remaining[0]["command"].split(" ", 2)
        dex.require(len(request) == 3 and request[1] in accounts and request[1] not in checked_accounts,
                    "unexpected account in native transcript")
        account = request[1]
        actual = NativeProofClient._account_head(recorded, account, block)
        dex.require(all(accounts[account][field] == value for field, value in actual.items()),
                    "recorded native account head differs from the receipt")
        checked_accounts.add(account)
    shards = sorted({head["shard_block"] for head in accounts.values()})
    shard_times = {shard: NativeProofClient._shard_time(recorded, shard) for shard in shards}
    for account in accounts.values():
        shard_time = shard_times[account["shard_block"]]
        dex.require(account["shard_gen_utc"] == shard_time and account["verified_through_utc"] == shard_time - 1,
                    "recorded shard time differs from the receipt")
    dex.require(not remaining, "unexpected native commands in recorded receipt")
    return block


def probe_report(directory):
    """Reverify captured proof receipts and raw trade counts without a network call."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    dex.require(manifest["network"] == "ton-mainnet" and manifest["evidence_file"] == "evidence.json.gz",
                "unsupported Uranus evidence manifest")
    evidence = dex.audited_json(directory / manifest["evidence_file"], manifest["evidence_sha256"])
    birth_proof, market_proof = evidence["factory_proof"], evidence["meme_proof"]
    factory_block, account_block = check_receipt(birth_proof), check_receipt(market_proof)
    dex.require(factory_block == manifest["factory_snapshot"] and account_block == manifest["meme_snapshot"]
                and market_proof["predecessor"] == factory_block and
                sum(item["action"] == "masterchain_ancestor_proof" for item in market_proof["commands"]) == 1
                and birth_proof["checkpoint"] == market_proof["checkpoint"] == manifest["source_checkpoint"],
                "stored Factory and Meme receipts are not anchored to the stated account snapshots")
    rows = manifest["cases"]
    dex.require(len(rows) == len(evidence["factory_transactions"]) == 5
                and len({row["meme"] for row in rows}) == len(rows)
                and set(market_proof["accounts"]) == {row["meme"] for row in rows},
                "fixed five-launch cohort differs from its account receipts")
    factory_transactions = [dex.decode_transaction(row, FACTORY) for row in evidence["factory_transactions"]]
    head = birth_proof["accounts"][FACTORY]
    genesis_tip = factory_transactions[0]
    dex.require((genesis_tip.lt, genesis_tip.cell.hash.hex()) == (head["head_lt"], head["head_hash"].lower()),
                "Factory rows do not start at the proved head")
    for newer, older in zip(factory_transactions, factory_transactions[1:]):
        dex.check_link(older, newer)
    summary = []
    for row, factory_tx in zip(rows, factory_transactions, strict=True):
        candidate = factory_candidate(factory_tx)
        pool = row["meme"]
        dex.require(candidate is not None and candidate["destination"] == pool
                    and candidate["message_hash"] == row["outbound_message_hash"]
                    and candidate["factory_tx"]["hash"] == row["factory_transaction_hash"],
                    "Meme address or exact launch message differs from the stored Factory candidate")
        proof = market_proof["accounts"][pool]
        records = evidence["account_histories"].get(pool)
        if records is None:
            summary.append({"meme": pool, "status": "history_or_activation_unresolved"})
            continue
        activation = destination_activation(dex.decode_transaction(records[0], pool), candidate)
        activated_utc = activation["activation_tx"]["chain_utc"]
        dex.require(len(records) == row["account_transactions"] and activated_utc == row["activation_utc"]
                    and proof["verified_through_utc"] == row["verified_through_utc"]
                    and proof["verified_through_utc"] == proof["shard_gen_utc"] - 1,
                    "activation or account coverage differs from the probe manifest")
        trades = checked_trades(records, pool, proof["head_lt"], proof["head_hash"])
        dex.require(trades == row["trades"], "observed trade events differ from their frozen summaries")
        init_addresses = {trade["trader"] for trade in trades if trade["origin"] == "factory_initial_buy"}
        known_launch_addresses = {candidate["request_sender"], FACTORY, pool} | init_addresses
        outside = next((trade for trade in trades if trade["origin"] == "ordinary_trade"
                        and trade["side"] == "buy" and trade["trader"] not in known_launch_addresses), None)
        delay = outside["event_utc"] - activated_utc if outside is not None else None
        counts = Counter(trade["origin"] + "_" + trade["side"] for trade in trades)
        closed = proof["verified_through_utc"] >= activated_utc + TEST_WINDOW_SECONDS - 1
        summary.append({"meme": pool, "status": "observed", "activation_utc": activated_utc,
                        "account_transactions": len(records), "event_counts": dict(counts),
                        "first_ordinary_buy_different_address_delay_seconds": delay,
                        "different_address_buy_within_first_600_seconds": delay is not None and delay < TEST_WINDOW_SECONDS
                        if closed else None,
                        "graduation_buy_observed": any(trade["graduated"] is True for trade in trades)})
    return {
        "scope": manifest["scope"], "factory_snapshot": factory_block, "meme_snapshot": account_block,
        "trust": "saved locally within a native proof session anchored to the adopted TON Center key block",
        "evidence_sha256": manifest["evidence_sha256"], "cohort": summary,
        "account_histories_verified": sum(row["status"] == "observed" for row in summary),
        "different_address_buy_within_first_600_seconds": sum(
            row.get("different_address_buy_within_first_600_seconds") is True for row in summary
        ),
        "quote_scope": "emitted bonding-curve events; wallet delivery and independent actor ownership are not established",
    }


def settlement_from_trace(tree, expected):
    from ton_dedust_trace_costs import finalized_operation, owner_cash_delta, verified_graph

    root, nodes = verified_graph(tree)
    dex.require(not tree.get("emulated") and isinstance(root.tx.in_msg.info, ExternalMsgInfo)
                and root.account == expected["trader"] and len(root.outgoing_internal) == 1,
                "trace does not establish one request from the trader account")
    trade_tx = nodes.get(expected["transaction_hash"])
    dex.require(trade_tx is not None and trade_from_transaction(trade_tx.tx, expected["account"]) == expected,
                "trace differs from the proved Meme trade event")
    dex.require(all(finalized_operation(node) for node in nodes.values()), "trace includes a failed or bounced branch")
    account_txs = sorted((node for node in nodes.values() if node.account == root.account), key=lambda node: node.tx.lt)
    dex.require(len(account_txs) >= 2 and account_txs[0] is root, "trader account receipt is missing from the trace")
    deltas = [owner_cash_delta(node) for node in account_txs]
    for previous, credit, delta in zip(account_txs[:-1], account_txs[1:], deltas[1:], strict=True):
        dex.check_link(previous.tx, credit.tx)
        dex.require(not credit.outgoing_internal and
                    credit.record["end_balance"] - previous.record["end_balance"] == delta,
                    "receipt has further spending or its reported wallet balance does not reconcile")
    net = sum(deltas)
    quote = expected["quote_nanoton"]
    gap = -net - quote if expected["side"] == "buy" else quote - net
    return {
        "side": expected["side"], "trade_event_transaction_hash": trade_tx.hash, "trade_account": expected["account"],
        "trader_account": root.account, "provider_marks_account_as_wallet": root.record["account"]["is_wallet"],
        "node_count": len(nodes), "trade_event_ton_nanoton": quote,
        "trader_account_net_ton_nanoton": net, "gap_to_event_nanoton": gap, "root_tx": root.hash,
        "trader_account_transactions": [
            {"transaction_hash": node.hash, "native_delta_nanoton": delta,
             "incoming_opcode": dex.operation(node.tx.in_msg)}
            for node, delta in zip(account_txs, deltas, strict=True)
        ],
    }


def settlement_report(directory):
    probe_report(directory)
    manifest_file = directory / "manifest.json"
    archive = json.loads(manifest_file.read_bytes())
    settlement = json.loads((directory / "settlement_pilot.json").read_bytes())
    dex.require(hashlib.sha256(manifest_file.read_bytes()).hexdigest() == settlement["event_manifest_sha256"]
                and settlement["raw_trace_file"] == "settlement_traces.json.gz",
                "settlement evidence does not refer to the pinned trade manifest")
    traces = dex.audited_json(directory / settlement["raw_trace_file"], settlement["raw_trace_sha256"])
    dex.require(set(traces) == {"buy", "sell"}, "expected one recorded trace per side")
    ordinary = [t for row in archive["cases"] for t in row["trades"] if t["origin"] == "ordinary_trade"]
    dex.require([row["side"] for row in settlement["cases"]] == ["buy", "sell"], "unexpected trace cohort")
    for case in settlement["cases"]:
        side = case["side"]
        expected = min((trade for trade in ordinary if trade["side"] == side),
                       key=lambda trade: (trade["event_utc"], trade["transaction_lt"], trade["transaction_hash"]))
        rebuilt = settlement_from_trace(traces[side], expected)
        dex.require(all(rebuilt[key] == case[key] for key in rebuilt), "account reconciliation differs from the frozen report")
    return settlement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PROBE)
    parser.add_argument("--settlement", action="store_true", help="recheck the two separately observed wallet traces")
    args = parser.parse_args()
    try:
        result = settlement_report(args.archive) if args.settlement else probe_report(args.archive)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (EVIDENCE_ERRORS + (KeyError, TypeError)) as error:
        parser.exit(2, f"ton_uranus_trade: {error}\n")


if __name__ == "__main__":
    main()
