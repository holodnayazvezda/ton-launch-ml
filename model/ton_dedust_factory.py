# /// script
# requires-python = ">=3.13"
# dependencies = ["pytoniq-core==0.2.1"]
# ///
"""Read local DeDust Factory deployment and destination activation evidence."""

import argparse
from contextlib import closing
from itertools import chain
import json
from pathlib import Path
import sqlite3

from pytoniq_core import Cell, Transaction
from pytoniq_core.boc.deserialize import BocError
from pytoniq_core.boc.slice import SliceError
from pytoniq_core.tlb.tlb import TlbError
from pytoniq_core.tlb.transaction import InternalMsgInfo, TransactionOrdinary

import ton_dedust as dex


FACTORY_ACCOUNT = bytes.fromhex(dex.FACTORY.split(":", 1)[1])
WATCH_ROW = "lt, hash, chain_utc, read_utc_ms, baseline, raw_boc_hex"
EVIDENCE_SCOPE = "transaction_boc_only"


def decode_boc(data):
    tx = Transaction.deserialize(Cell.one_from_boc(data).begin_parse())
    dex.require(isinstance(tx, Transaction), "BOC root is not a transaction")
    return tx


def message_cells(tx):
    """Get exact message cells from the transaction rather than reserializing messages."""
    envelope = tx.cell.refs[0].begin_parse()
    incoming = envelope.load_maybe_ref()
    outgoing = envelope.load_dict(15, value_deserializer=lambda leaf: leaf.load_ref()) or {}
    dex.require(len(outgoing) == tx.outmsg_cnt == len(tx.out_msgs), "outgoing message count mismatch")
    return incoming, [outgoing[index] for index in sorted(outgoing)]


def successful(tx):
    phase = tx.description
    return (isinstance(phase, TransactionOrdinary) and not phase.aborted and not phase.destroyed
            and phase.compute_ph.type_ == "vm" and phase.compute_ph.success and phase.compute_ph.exit_code == 0
            and phase.action is not None and phase.action.success and phase.action.result_code == 0)


def deployment_message(message):
    """Parse canonical TON workchain 0 DeDust native/jetton pool installations."""
    if (message is None or not isinstance(message.info, InternalMsgInfo) or message.info.bounced
            or message.init is None or message.init.code is None or message.init.data is None
            or dex.raw_address(message.info.src) != dex.FACTORY or dex.operation(message) != dex.INSTALL):
        return None
    if any(value is not None for value in (message.init.split_depth, message.init.special, message.init.library)):
        return None
    proof = message.init.data.begin_parse()
    if dex.raw_address(proof.load_address()) != dex.FACTORY or proof.load_uint(8) != 2:
        return None
    kind = "stable" if proof.load_bool() else "volatile"
    assets = []
    for _ in range(2):
        if proof.preload_uint(4) not in (0, 1):
            return None
        assets.append(dex.load_asset(proof))
    dex.require(not proof.remaining_bits and not proof.remaining_refs and assets[0] != assets[1],
                "invalid Factory pool StateInit data")

    init_hash = message.init.serialize().hash.hex()
    pool = dex.raw_address(message.info.dest)
    dex.require(pool == f"0:{init_hash.upper()}", "Factory deployment destination does not match StateInit")
    body = message.body.begin_parse()
    body.skip_bits(32 + 64)  # Install opcode and query ID.
    dex.require(body.load_ref().hash == message.init.code.hash, "Factory install blank code differs from StateInit")
    version = body.load_uint(16)
    code_hash = body.load_ref().hash.hex()
    return {
        "pool": pool, "pool_kind": kind, "assets": assets, "state_init_hash": init_hash,
        "implementation_version": version, "implementation_code_hash": code_hash,
        "message_lt": message.info.created_lt, "message_utc": message.info.created_at,
    }


def transaction_id(tx):
    return {"hash": tx.cell.hash.hex(), "lt": tx.lt, "chain_utc": tx.now}


def factory_candidates(tx, source):
    dex.require(tx.account_addr == FACTORY_ACCOUNT, "expected a DeDust Factory transaction BOC")
    if not successful(tx):
        return
    _, outgoing = message_cells(tx)
    for message, cell in zip(tx.out_msgs, outgoing, strict=True):
        pool = deployment_message(message)
        if pool is not None:
            dex.require(tx.lt < pool["message_lt"] and tx.now == pool["message_utc"],
                        "Factory deployment message time differs from its transaction")
            yield {
                "kind": "outbound_candidate", "evidence_scope": EVIDENCE_SCOPE,
                **pool, "message_hash": cell.hash.hex(), "factory_tx": {**transaction_id(tx), **source},
            }


def destination_activation(tx, source):
    pool = deployment_message(tx.in_msg)
    dex.require(pool is not None and successful(tx), "expected a successful destination pool activation")
    dex.require(tx.account_addr.hex() == pool["state_init_hash"], "activation account differs from destination")
    dex.require(tx.lt > pool["message_lt"] and tx.now >= pool["message_utc"],
                "activation precedes its deployment message")
    spec = dex.pool_identity(tx, pool["pool"])
    incoming, _ = message_cells(tx)
    dex.require(incoming is not None, "activation transaction has no original inbound cell")
    return {
        "kind": "destination_activation", "evidence_scope": EVIDENCE_SCOPE,
        **pool, "message_hash": incoming.hash.hex(), "fee_bps": spec.fee_bps,
        "activation_tx": {**transaction_id(tx), **source},
    }


def archive_activations(path):
    manifest = json.loads((path / "manifest.json").read_text())
    for row in manifest["pools"]:
        if row["status"] != "verified_prefix" or row["project"] != dex.TRAINING_PROJECT:
            continue
        entry = row["activation"]
        filename = entry["transaction_file"]
        dex.require(Path(filename).name == filename, "activation filename must be a basename")
        record = dex.audited_json(path / "activation" / filename, entry["transaction_sha256"])
        tx = dex.decode_transaction(record, row["pool_address"])
        dex.require(tx.cell.hash.hex() == entry["activation_hash"], "activation hash differs from manifest")
        activation = destination_activation(tx, {"source": "activation_archive"})
        dex.require(activation["pool_kind"] == row["pool_kind"] and activation["fee_bps"] == row["fee_bps"]
                    and set(activation["assets"]) == {dex.NATIVE, row["jetton"]},
                    "activation parameters differ from manifest")
        yield activation


def watch_transaction(row, account):
    lt, tx_hash, chain_utc, read_utc_ms, baseline, raw = row
    tx = decode_boc(bytes.fromhex(raw))
    dex.require((tx.account_addr.hex().upper(), tx.lt, tx.cell.hash.hex(), tx.now)
                == (account.split(":", 1)[1], lt, tx_hash, chain_utc), "watch row disagrees with transaction BOC")
    return tx, {"source": "account_watch", "read_utc_ms": read_utc_ms, "baseline": bool(baseline)}


def watched_activation(db, candidate):
    if candidate["implementation_version"] != 9 or candidate["implementation_code_hash"] != dex.V9_CODE:
        return None
    row = db.execute(
        f"SELECT {WATCH_ROW} FROM watch_transactions WHERE account = ? ORDER BY lt LIMIT 1", (candidate["pool"],)
    ).fetchone()
    if row is None:
        return None
    tx, source = watch_transaction(row, candidate["pool"])
    incoming, _ = message_cells(tx)
    if incoming is None or incoming.hash.hex() != candidate["message_hash"] or not successful(tx):
        return None
    # Only the genuine account creation is sufficient for the current activation contract.
    if tx.orig_status.type_ != "nonexist" or tx.end_status.type_ != "active" or tx.prev_trans_lt != 0:
        return None
    return destination_activation(tx, source)


def watch_candidates(path, after_lt):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        row = db.execute("SELECT accounts FROM watch_config WHERE id = 1").fetchone()
        dex.require(row is not None and dex.FACTORY in json.loads(row[0]), "watch database does not cover DeDust Factory")
        for row in db.execute(
            f"SELECT {WATCH_ROW} FROM watch_transactions WHERE account = ? AND lt > ? ORDER BY lt",
            (dex.FACTORY, after_lt),
        ):
            tx, source = watch_transaction(row, dex.FACTORY)
            for candidate in factory_candidates(tx, source):
                yield candidate, watched_activation(db, candidate)


def linked_activation(candidate, activation):
    if activation is None:
        return candidate
    dex.require((candidate["pool"], candidate["message_hash"]) == (activation["pool"], activation["message_hash"]),
                "Factory outbound and destination inbound cells differ")
    return {**candidate, "kind": "linked_activation", "activation_tx": activation["activation_tx"],
            "fee_bps": activation["fee_bps"]}


def report(factory_bocs, activation_bocs, archives, watch_db, after_lt):
    activations = {}
    supplied = (destination_activation(decode_boc(path.read_bytes()), {"source": "activation_boc"})
                for path in activation_bocs)
    archived = (activation for path in archives for activation in archive_activations(path))
    for activation in chain(supplied, archived):
        key = activation["message_hash"]
        prior = activations.get(key)
        dex.require(prior is None or prior["activation_tx"]["hash"] == activation["activation_tx"]["hash"],
                    "conflicting destination activation for one message")
        activations[key] = activation
    linked_hashes = set()
    candidates = set()
    observed_candidates = watch_candidates(watch_db, after_lt) if watch_db else ()
    supplied_candidates = ((candidate, None) for path in factory_bocs
                           for candidate in factory_candidates(decode_boc(path.read_bytes()), {"source": "factory_boc"}))
    for candidate, observed in chain(observed_candidates, supplied_candidates):
        key = candidate["message_hash"]
        dex.require(key not in candidates, "duplicate Factory deployment message")
        candidates.add(key)
        activation = activations.get(key)
        if observed is not None:
            dex.require(activation is None or activation["activation_tx"]["hash"] == observed["activation_tx"]["hash"],
                        "watch activation conflicts with supplied destination evidence")
            activation = observed
        if activation is not None:
            linked_hashes.add(key)
        yield linked_activation(candidate, activation)
    for key, activation in activations.items():
        if key not in linked_hashes:
            yield activation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--watch-db", type=Path, help="read an existing ton_account_watch SQLite database")
    source.add_argument("--factory-boc", action="append", default=[], type=Path, help="Factory transaction in binary BOC format")
    parser.add_argument("--activation-boc", action="append", default=[], type=Path, help="destination activation in binary BOC format")
    parser.add_argument("--archive", action="append", default=[], type=Path, help="read destination activations from an audit archive")
    parser.add_argument("--after-lt", type=int, default=0, help="scan Factory watch transactions with larger LT")
    args = parser.parse_args()
    if not (args.watch_db or args.factory_boc or args.activation_boc or args.archive):
        parser.error("supply a watch database, factory BOCs, activation BOCs or an audit archive")
    if not 0 <= args.after_lt <= 2**63 - 1 or (args.after_lt and not args.watch_db):
        parser.error("--after-lt requires --watch-db and a nonnegative SQLite integer")
    try:
        for row in report(args.factory_boc, args.activation_boc, args.archive, args.watch_db, args.after_lt):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False))
    except (BocError, SliceError, TlbError, OSError, sqlite3.Error, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"ton_dedust_factory: {error}\n")


if __name__ == "__main__":
    main()
