# /// script
# requires-python = ">=3.13"
# dependencies = ["pytoniq-core==0.2.1"]
# ///
"""Inspect local Uranus v3.1 Factory transaction BOCs and linked activations."""

import argparse
import json
from pathlib import Path

from pytoniq_core import Address, StateInit
from pytoniq_core.boc.deserialize import BocError
from pytoniq_core.boc.slice import SliceError
from pytoniq_core.tlb.tlb import TlbError
from pytoniq_core.tlb.transaction import InternalMsgInfo

from ton_dedust import decode_transaction, operation, raw_address, require
from ton_dedust_factory import decode_boc, message_cells, successful, transaction_id


FACTORY = "0:2691DE0F77FC60516E1BF4C2EBCA07F448E7D1D845156BF882B555869D807684"
FACTORY_ACCOUNT = bytes.fromhex(FACTORY.split(":", 1)[1])
MEME_CODE_HASH = "f4ba4ebd2678dde0c750564bd22ee0876aa2f39a1e8d3aacb606ba0c39a71d9a"
MEME_LIBRARY_HASH = "4b33b12bd3acfccfebf1e5e104ccb13c48f3e55625b07e1a33ebb29abab7bdfc"
FIXED_PREFIX_BITS = 8
DEPLOY_MEME = 0x6FF416DC
DEPLOY_CUSTOMIZED_MEME = 0x632F5D1C
INIT_MEME = 0x796F5A0C
DEPLOY_REQUESTS = {DEPLOY_MEME: "DeployMeme", DEPLOY_CUSTOMIZED_MEME: "DeployCustomizedMeme"}
EVIDENCE_SCOPE = "transaction_boc_only"


def canonical_internal(message):
    return (message is not None and isinstance(message.info, InternalMsgInfo) and not message.info.bounced
            and isinstance(message.info.src, Address) and message.info.src.anycast is None
            and isinstance(message.info.dest, Address) and message.info.dest.anycast is None)


def fixed_prefix_address(state_init_hash):
    require(len(state_init_hash) == 32, "expected a 256-bit StateInit hash")
    # v3.1 fixes exactly the first byte to the canonical Factory's shard prefix.
    return f"0:{(FACTORY_ACCOUNT[:1] + state_init_hash[1:]).hex().upper()}"


def affiliate_config(body):
    if not body.load_bit():
        return None
    return {"id": body.load_bytes(32).hex(), "fee_bps": body.load_uint(16)}


def init_meme(message, cell):
    require(canonical_internal(message) and raw_address(message.info.src) == FACTORY
            and operation(message) == INIT_MEME, "expected a canonical Uranus v3.1 InitMeme")
    state = message.init
    require(state is not None and state.split_depth == FIXED_PREFIX_BITS and state.special is None
            and state.library is None and state.code is not None and state.data is not None,
            "unsupported Uranus v3.1 StateInit layout")
    code = state.code
    require(code.type_ == 2 and not code.refs and len(code.bits) == 264
            and code.bits.tobytes() == bytes.fromhex("02" + MEME_LIBRARY_HASH)
            and code.hash.hex() == MEME_CODE_HASH, "unsupported Uranus v3.1 Meme library")

    original = cell.begin_parse()
    InternalMsgInfo.deserialize(original)
    require(original.load_bit(), "InitMeme message has no original StateInit")
    state_cell = original.load_ref() if original.load_bit() else StateInit.deserialize(original).serialize()
    require(state_cell.hash == state.serialize().hash, "non-canonical original StateInit")
    if original.load_bit():
        body_cell = original.load_ref()
        require(not original.remaining_bits and not original.remaining_refs, "trailing InitMeme envelope fields")
    else:
        body_cell = original.to_cell()
    destination = raw_address(message.info.dest)
    require(destination == fixed_prefix_address(state_cell.hash),
            "Meme destination does not match the Factory prefix and StateInit hash")

    require(body_cell.hash == message.body.hash, "InitMeme body differs from the original message")
    body = body_cell.begin_parse()
    body.skip_bits(32)
    query_id = body.load_uint(64)
    initial_buy = body.load_coins()
    partner = affiliate_config(body)
    referrer = affiliate_config(body)
    require(not body.remaining_bits and not body.remaining_refs, "unsupported trailing InitMeme fields")
    return {
        "destination": destination,
        "state_init_hash": state_cell.hash.hex(),
        "fixed_prefix_bits": FIXED_PREFIX_BITS,
        "meme_code_hash": MEME_CODE_HASH,
        "meme_library_hash": MEME_LIBRARY_HASH,
        "query_id": query_id,
        "initial_buy_nanoton": initial_buy,
        "partner_config": partner,
        "referrer_config": referrer,
        "message_lt": message.info.created_lt,
        "message_utc": message.info.created_at,
        "message_hash": cell.hash.hex(),
    }


def factory_candidate(tx):
    """Return an outbound launch candidate for a supported successful Factory request."""
    require(tx.account_addr == FACTORY_ACCOUNT, "expected a Uranus v3.1 Factory transaction BOC")
    request_op = operation(tx.in_msg)
    if request_op not in DEPLOY_REQUESTS or not successful(tx):
        return None
    request = tx.in_msg
    require(canonical_internal(request) and raw_address(request.info.dest) == FACTORY,
            "unsupported Uranus Factory deployment request envelope")
    body = request.body.begin_parse()
    body.skip_bits(32)
    request_query_id = body.load_uint(64)

    _, outgoing = message_cells(tx)
    matches = [(message, cell) for message, cell in zip(tx.out_msgs, outgoing, strict=True)
               if operation(message) == INIT_MEME]
    require(len(matches) == 1, "successful deployment lacks a unique InitMeme message")
    candidate = init_meme(*matches[0])
    require(candidate["query_id"] == request_query_id, "Factory and InitMeme query IDs differ")
    require(tx.lt < candidate["message_lt"] and tx.now == candidate["message_utc"],
            "InitMeme message time differs from its Factory transaction")
    return {
        "kind": "outbound_candidate",
        "evidence_scope": EVIDENCE_SCOPE,
        "factory": FACTORY,
        "factory_tx": transaction_id(tx),
        "request_opcode": f"0x{request_op:08x}",
        "request_type": DEPLOY_REQUESTS[request_op],
        "request_sender": raw_address(request.info.src),
        **candidate,
    }


def destination_activation(tx, candidate):
    """Verify that a successful account creation consumed the exact Factory message."""
    require(tx.account_addr.hex().upper() == candidate["destination"].split(":", 1)[1],
            "activation account differs from the candidate destination")
    require(successful(tx) and tx.orig_status.type_ == "nonexist" and tx.end_status.type_ == "active"
            and tx.prev_trans_lt == 0 and tx.prev_trans_hash == bytes(32),
            "expected successful activation with no preceding account transaction")
    incoming, _ = message_cells(tx)
    require(incoming is not None and incoming.hash.hex() == candidate["message_hash"],
            "activation inbound message does not match the Factory outbound cell")
    deployment = init_meme(tx.in_msg, incoming)
    require(all(candidate.get(field) == value for field, value in deployment.items()),
            "activation fields differ from the Factory outbound message")
    require(tx.lt > deployment["message_lt"] and tx.now >= deployment["message_utc"],
            "activation precedes its deployment message")
    return {**candidate, "kind": "destination_activation", "activation_tx": transaction_id(tx)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--factory-boc", type=Path, help="binary Factory transaction BOC")
    inputs.add_argument("--fixture", type=Path, help="JSON object with factory and optional activation records")
    parser.add_argument("--activation-boc", type=Path, help="binary destination activation transaction BOC")
    args = parser.parse_args(argv)
    if args.fixture and args.activation_boc:
        parser.error("--activation-boc requires --factory-boc")
    try:
        if args.fixture:
            fixture = json.loads(args.fixture.read_text())
            factory = decode_transaction(fixture["factory"], FACTORY)
            activation_record = fixture.get("activation")
        else:
            factory = decode_boc(args.factory_boc.read_bytes())
            activation_record = None
        candidate = factory_candidate(factory)
        if activation_record is not None or args.activation_boc:
            require(candidate is not None, "activation requires a supported Factory deployment")
            activation = (decode_transaction(activation_record, candidate["destination"])
                          if activation_record is not None else decode_boc(args.activation_boc.read_bytes()))
            candidate = destination_activation(activation, candidate)
    except (OSError, ValueError, KeyError, TypeError, IndexError, BocError, SliceError, TlbError) as error:
        parser.exit(2, f"Uranus evidence error: {error}\n")
    result = candidate if candidate is not None else {
        "kind": "no_supported_deployment", "evidence_scope": EVIDENCE_SCOPE, "factory_tx": transaction_id(factory),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
