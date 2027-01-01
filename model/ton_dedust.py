# /// script
# requires-python = ">=3.13"
# dependencies = ["pytoniq-core==0.2.1"]
# ///
"""Audit exact DeDust v2 volatile-pool quotes on archived training transactions."""

import argparse
import collections
import dataclasses
import gzip
import hashlib
import json
from pathlib import Path

from pytoniq_core import Cell, Transaction
from pytoniq_core.tlb.transaction import ExternalOutMsgInfo, InternalMsgInfo


ROOT = Path(__file__).resolve().parent
SUPPLEMENT = ROOT / "data/ton_supplement"
EXECUTION = ROOT / "data/ton_execution"
NATIVE = "0:" + "0" * 64
FACTORY = "0:5F0564FB5F604783DB57031CE1CF668A88D4D4D6DA6DE4DB222B4B920D6FD800"
V9_CODE = "778f0d3fe6482c50888970df5e787f40f3a4ab282170c035a5920877058c99d3"
FEE_DENOMINATOR = 10_000
TRAINING_PROJECT = "dedust"
INSTALL = 0x9B3AA3FA
SWAP = 0x9C610DE3
DEPOSIT = 0xB544F4A4
WITHDRAW = 0x3AA870A6
PAYOUT = 0xAD4EB6F5
SWAP_EXTERNAL = 0x61EE542D
NO_LIQUIDITY = 294
SLIPPAGE_EXCEEDED = 304
DECISION_AFTER_OPEN_SECONDS = 300
EXECUTION_LAG_SECONDS = 5
ENTRY_AFTER_OPEN_SECONDS = DECISION_AFTER_OPEN_SECONDS + EXECUTION_LAG_SECONDS
HOLD_SECONDS = 900


class EvidenceError(ValueError):
    """The supplied evidence does not establish a supported execution state."""


@dataclasses.dataclass(frozen=True)
class PoolSpec:
    kind: str
    assets: tuple[str, str]
    fee_bps: int
    code: str
    version: int


@dataclasses.dataclass(frozen=True)
class StateEvent:
    kind: str
    reserves: tuple[int, int]
    amounts: tuple[int, int]
    assets: tuple[str, str] | None = None
    sender: str | None = None


@dataclasses.dataclass(frozen=True)
class AccountHistory:
    spec: PoolSpec
    transactions: tuple[Transaction, ...]
    verified_through_utc: int | None
    successor_utc: int | None = None
    head_utc: int | None = None


def require(condition, detail):
    if not condition:
        raise EvidenceError(detail)


def raw_address(address):
    return address.to_str(is_user_friendly=False).upper() if address is not None else None


def load_asset(body):
    tag = body.load_uint(4)
    if tag == 0:
        return NATIVE
    require(tag == 1, "unsupported Asset discriminator")
    return f"{body.load_int(8)}:{body.load_bytes(32).hex().upper()}"


def audited_json(path, expected_sha256):
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == expected_sha256, f"SHA-256 mismatch: {path.name}")
    return json.loads(gzip.decompress(content))


def decode_transaction(record, pool_address):
    raw = Cell.one_from_boc(bytes.fromhex(record["raw"]))
    require(raw.hash.hex() == record["hash"], "raw transaction hash mismatch")
    tx = Transaction.deserialize(raw.begin_parse())
    require(tx.account_addr.hex().upper() == pool_address.split(":", 1)[1], "transaction account mismatch")
    require(tx.now == record["utime"] and tx.lt == record["lt"], "provider transaction time mismatch")
    require(tx.state_update.old_hash.hex() == record["state_update_old"], "old state hash mismatch")
    require(tx.state_update.new_hash.hex() == record["state_update_new"], "new state hash mismatch")
    return tx


def pool_identity(activation, pool_address):
    incoming = activation.in_msg
    require(
        activation.orig_status.type_ == "nonexist" and activation.end_status.type_ == "active"
        and activation.prev_trans_lt == 0 and not activation.description.aborted
        and activation.description.compute_ph.exit_code == 0 and activation.description.action.result_code == 0,
        "account creation transaction is unproven",
    )
    require(
        isinstance(incoming.info, InternalMsgInfo) and raw_address(incoming.info.src) == FACTORY
        and raw_address(incoming.info.dest) == pool_address and incoming.init is not None,
        "activation lacks the canonical Factory StateInit",
    )
    initialization = incoming.init
    require(
        initialization.serialize().hash.hex().upper() == pool_address.split(":", 1)[1],
        "StateInit address mismatch",
    )
    proof = initialization.data.begin_parse()
    require(raw_address(proof.load_address()) == FACTORY and proof.load_uint(8) == 2, "wrong Factory pool proof")
    kind = "stable" if proof.load_bool() else "volatile"
    pair = load_asset(proof), load_asset(proof)
    require(not proof.remaining_bits and not proof.remaining_refs, "unexpected terms in the pool proof")

    install = incoming.body.begin_parse()
    require(install.load_uint(32) == INSTALL, "unsupported deployment opcode")
    install.load_uint(64)
    require(install.load_ref().hash == initialization.code.hash, "blank code mismatch")
    version = install.load_uint(16)
    code = install.load_ref().hash.hex()
    require(
        version == 9 and code == V9_CODE and install.remaining_bits == 32 and install.remaining_refs == 1,
        "unsupported deployed DeDust implementation",
    )
    fee_bps = install.load_uint(16)
    precision = install.load_uint(8), install.load_uint(8)
    require(0 < fee_bps < FEE_DENOMINATOR, "invalid deployed swap fee")
    require(kind != "volatile" or precision == (0, 0), "volatile pool precision fields must be zero")
    return PoolSpec(kind, pair, fee_bps, code, version)


def operation(message):
    if message is None or len(message.body.bits) < 32:
        return None
    return message.body.begin_parse().preload_uint(32)


def state_event(tx):
    messages = [m for m in tx.out_msgs if isinstance(m.info, ExternalOutMsgInfo)]
    events = [m for m in messages if operation(m) in (SWAP, DEPOSIT, WITHDRAW)]
    if not events:
        return None
    require(len(events) == len(messages) == 1, "ambiguous reserve event")
    require(
        not tx.description.aborted and tx.description.compute_ph.exit_code == 0
        and tx.description.action.result_code == 0,
        "reserve event on unsuccessful transaction",
    )
    body = events[0].body.begin_parse()
    opcode = body.load_uint(32)
    if opcode == SWAP:
        assets = load_asset(body), load_asset(body)
        amounts = body.load_coins(), body.load_coins()
        details = body.load_ref().begin_parse()
        sender = raw_address(details.load_address())
        details.load_address()  # referral, which does not change this revision's reserves
        return StateEvent("swap", (details.load_coins(), details.load_coins()), amounts, assets, sender)
    body.load_address()
    if opcode == WITHDRAW:
        body.load_coins()  # LP liquidity burned
    amounts = body.load_coins(), body.load_coins()
    return StateEvent("deposit" if opcode == DEPOSIT else "withdraw", (body.load_coins(), body.load_coins()), amounts)


def _is_full_swap_refund_instruction(tx, spec, exit_code):
    compute = tx.description.compute_ph
    if (
        tx.description.aborted or getattr(compute, "exit_code", None) != exit_code
        or operation(tx.in_msg) != SWAP_EXTERNAL or len(tx.out_msgs) != 1
        or operation(tx.out_msgs[0]) != PAYOUT
    ):
        return False
    if getattr(tx.description.action, "result_code", None) != 0:
        return False
    request = tx.in_msg.body.begin_parse()
    request.load_uint(32)
    query_id = request.load_uint(64)
    vault_proof = request.load_ref().begin_parse()
    if raw_address(vault_proof.load_address()) != FACTORY or vault_proof.load_uint(8) != 1:
        return False
    asset = load_asset(vault_proof)
    amount = request.load_coins()
    sender = raw_address(request.load_address())
    response = tx.out_msgs[0].body.begin_parse()
    response.load_uint(32)
    response_id = response.load_uint(64)
    pool_proof = response.load_ref().begin_parse()
    if raw_address(pool_proof.load_address()) != FACTORY or pool_proof.load_uint(8) != 2:
        return False
    if pool_proof.load_bool() or (load_asset(pool_proof), load_asset(pool_proof)) != spec.assets:
        return False
    return (
        asset in spec.assets and sender is not None and query_id == response_id
        and amount > 0 and amount == response.load_coins()
        and sender == raw_address(response.load_address())
        and isinstance(tx.in_msg.info, InternalMsgInfo)
        and isinstance(tx.out_msgs[0].info, InternalMsgInfo)
        and raw_address(tx.in_msg.info.src) == raw_address(tx.out_msgs[0].info.dest)
    )


def is_full_slippage_refund_instruction(tx, spec):
    return _is_full_swap_refund_instruction(tx, spec, SLIPPAGE_EXCEEDED)


def is_full_empty_pool_refund_instruction(tx, spec, reserves):
    return reserves == (0, 0) and _is_full_swap_refund_instruction(tx, spec, NO_LIQUIDITY)


def volatile_amount_out(amount_in, reserve_in, reserve_out, fee_bps):
    """Exact-input quote, with the input fee floored before the AMM division."""
    require(amount_in > 0 and reserve_in > 0 and reserve_out > 0, "positive swap amount and reserves required")
    require(0 < fee_bps < FEE_DENOMINATOR, "swap fee outside supported bounds")
    amount_after_fee = amount_in - amount_in * fee_bps // FEE_DENOMINATOR
    return reserve_out * amount_after_fee // (reserve_in + amount_after_fee)


def verify_state_transition(previous, event, spec):
    if event.kind in ("deposit", "withdraw"):
        direction = 1 if event.kind == "deposit" else -1
        expected = tuple(value + direction * delta for value, delta in zip(previous, event.amounts))
        require(expected == event.reserves, f"{event.kind} reserve delta mismatch")
        return
    require(event.assets is not None and set(event.assets) == set(spec.assets), "swap assets mismatch")
    src = spec.assets.index(event.assets[0])
    dst = 1 - src
    amount_in, amount_out = event.amounts
    predicted = volatile_amount_out(amount_in, previous[src], previous[dst], spec.fee_bps)
    require(predicted == amount_out, "exact-input quote mismatch")
    protocol_fee = amount_in * spec.fee_bps // FEE_DENOMINATOR // 5
    require(
        event.reserves[src] == previous[src] + amount_in - protocol_fee
        and event.reserves[dst] == previous[dst] - amount_out,
        "post-swap reserve mismatch",
    )


def check_link(previous, current):
    require(
        previous.cell.hash == current.prev_trans_hash and previous.lt == current.prev_trans_lt
        and previous.state_update.new_hash == current.state_update.old_hash
        and previous.now <= current.now and previous.lt < current.lt,
        "pool account history is discontinuous",
    )


def strict_pre_state(states, timestamp):
    preceding = [item for item in states if item[0] < timestamp]
    require(preceding, "no reserve state strictly before the simulated execution second")
    require(not any(item[0] == timestamp for item in states), "reserve update in simulated execution second")
    return preceding[-1]


def decode_chain(origin, records, address):
    transactions = []
    previous = origin
    for record in records:
        transaction = decode_transaction(record, address)
        check_link(previous, transaction)
        transactions.append(transaction)
        previous = transaction
    return tuple(transactions)


def load_window_history(window, activation_record, boundary_record, *,
                        execution_dir=EXECUTION, supplement_dir=SUPPLEMENT):
    address = window["pool_address"]
    activation = audited_json(
        execution_dir / "activation" / activation_record["transaction_file"], activation_record["transaction_sha256"]
    )
    require(activation["hash"] == activation_record["activation_hash"], "activation manifest hash mismatch")
    original = audited_json(supplement_dir / window["file"], window["sha256"])
    bounds = audited_json(execution_dir / "activation" / boundary_record["file"], boundary_record["sha256"])
    origin = decode_transaction(activation, address)
    spec = pool_identity(origin, address)
    if spec.kind != "volatile":
        return AccountHistory(spec, (), None)
    require(spec.assets.count(NATIVE) == 1, "expected one native TON asset")
    require(spec.fee_bps == 25, "fee outside independently validated v9 configuration")
    require(bool(bounds["after"]), "missing end-of-window successor")
    records = bounds["before"] + original + bounds["after"]
    txs = decode_chain(origin, records, address)
    successor = txs[-1].now
    return AccountHistory(spec, txs[:-1], successor - 1, successor)


def load_anchored_history(evidence):
    """Reconcile records from the separately verified account-head receipt."""
    require(evidence["coverage_status"] == "head_anchored_retrospective"
            and evidence["project"] == TRAINING_PROJECT and evidence["role"] == "train",
            "execution requires retrospective DeDust training coverage")
    address = evidence["pool_address"]
    records = evidence["transactions"]
    require(len(records) > 1 and len(records) == evidence["account_transactions"]
            and len(records) - 1 == evidence["verified_predecessor_links"], "anchored transaction count differs")
    origin = decode_transaction(records[0], address)
    require(origin.prev_trans_hash == bytes(32), "anchored history does not start at account creation")
    require((origin.lt, origin.cell.hash.hex(), origin.now)
            == (evidence["first_activation_lt"], evidence["first_activation_hash"], evidence["first_activation_utc"]),
            "anchored activation differs from its receipt")
    spec = pool_identity(origin, address)
    require((spec.kind, spec.fee_bps, list(spec.assets)) == (evidence["pool_kind"], evidence["fee_bps"], evidence["assets"]),
            "anchored pool parameters differ from its receipt")
    txs = decode_chain(origin, records[1:], address)
    last = txs[-1]
    require((last.lt, last.cell.hash.hex(), last.now, last.state_update.new_hash.hex())
            == (evidence["head_lt"], evidence["head_hash"], evidence["head_utc"], evidence["head_state_hash"]),
            "anchored head differs from its receipt")
    through = evidence["verified_through_utc"]
    require(type(through) is int and through >= last.now, "invalid inclusive account-head coverage")
    return AccountHistory(spec, txs, through, head_utc=last.now)


def audit_account_history(window, history, position_nanoton, *, decision_utc=None,
                          allow_empty_pool_refunds=False, entry_delay_seconds=EXECUTION_LAG_SECONDS):
    require(type(entry_delay_seconds) is int and entry_delay_seconds >= 0, "invalid delay from decision to entry")
    address, spec = window["pool_address"], history.spec
    if spec.kind != "volatile":
        return {"pool": address, "day": window["day"], "kind": spec.kind, "quote_status": "unsupported_pool_kind"}
    require(spec.assets.count(NATIVE) == 1, "expected one native TON asset")
    require(spec.fee_bps == 25, "fee outside independently validated v9 configuration")

    reserves = (0, 0)
    states = []
    first_swap = None
    operation_counts = collections.Counter()
    issues = []
    for tx in history.transactions:
        event = state_event(tx)
        if event is None and is_full_slippage_refund_instruction(tx, spec):
            operation_counts["matched_full_slippage_refund_instruction"] += 1
            continue
        if (allow_empty_pool_refunds and first_swap is None and event is None
                and is_full_empty_pool_refund_instruction(tx, spec, reserves)):
            operation_counts["matched_full_empty_pool_refund_instruction"] += 1
            continue
        if event is None:
            code = operation(tx.in_msg)
            issues.append(
                {"time": tx.now, "lt": tx.lt, "hash": tx.cell.hash.hex(), "reason": f"unsupported operation {code}"}
            )
            reserves = None
            continue
        if reserves is not None:
            try:
                verify_state_transition(reserves, event, spec)
            except EvidenceError as error:
                issues.append({"time": tx.now, "lt": tx.lt, "hash": tx.cell.hash.hex(), "reason": str(error)})
            else:
                operation_counts[event.kind + "_verified"] += 1
        else:
            operation_counts[event.kind + "_unanchored"] += 1
        if first_swap is None and event.kind == "swap":
            first_swap = tx.now
        reserves = event.reserves
        states.append((tx.now, tx.lt, tx.cell.hash.hex(), reserves))

    if history.head_utc is not None:
        require(first_swap == window["first_swap_utc"] == window["opened"], "anchored first swap differs from the receipt")
    if decision_utc is None:
        entry_time = None if first_swap is None else first_swap + DECISION_AFTER_OPEN_SECONDS + entry_delay_seconds
    else:
        require(type(decision_utc) is int and decision_utc == window["opened"] + DECISION_AFTER_OPEN_SECONDS,
                "decision time does not follow the declared candidate opening")
        require(first_swap is not None and decision_utc >= first_swap, "decision predates first on-chain swap")
        entry_time = decision_utc + entry_delay_seconds
    exit_time = None if entry_time is None else entry_time + HOLD_SECONDS
    result = {
        "pool": address,
        "day": window["day"],
        "kind": spec.kind,
        "assets": list(spec.assets),
        "fee_bps": spec.fee_bps,
        "code_hash": spec.code,
        "version": spec.version,
        "first_swap_utc": first_swap,
        "supplement_discovery_utc": window["opened"],
        "verified_account_links": len(history.transactions) + int(history.successor_utc is not None),
        "operations": dict(operation_counts),
        "issues": issues,
        "entry_utc": entry_time,
        "exit_utc": exit_time,
    }
    if history.successor_utc is not None:
        result["boundary_utc"] = history.successor_utc
    elif history.head_utc is not None:
        result.update(coverage_status=window["coverage_status"], account_head_utc=history.head_utc,
                      verified_through_utc=history.verified_through_utc)
    try:
        require(entry_time is not None and exit_time <= history.verified_through_utc,
                "exit second is beyond proven account coverage")
        require(not any(issue["time"] <= exit_time for issue in issues), "unsupported operation or state mismatch by exit")
        require(operation_counts["swap_verified"] > 0, "no successful validation against a real swap")
        entry = strict_pre_state(states, entry_time)
        exit_state = strict_pre_state(states, exit_time)
        native = spec.assets.index(NATIVE)
        token = 1 - native
        received = volatile_amount_out(position_nanoton, entry[3][native], entry[3][token], spec.fee_bps)
        require(received > 0, "entry quote rounded to zero")
        proceeds = volatile_amount_out(received, exit_state[3][token], exit_state[3][native], spec.fee_bps)
        result["quote_status"] = "two_historical_state_quotes"
        result["historical_state_quotes"] = {
            "assumption": "Separate historical snapshots. Own trade is not replayed through the intervening pool state.",
            "entry_state_hash": entry[2],
            "entry_state_utc": entry[0],
            "exit_state_hash": exit_state[2],
            "exit_state_utc": exit_state[0],
            "entry_ton_nanoton": str(position_nanoton),
            "entry_quote_token_raw": str(received),
            "exit_quote_ton_nanoton": str(proceeds),
        }
    except EvidenceError as error:
        result["quote_status"] = str(error)
    return result


def audit_window(window, activation_record, boundary_record, position_nanoton, *,
                 execution_dir=EXECUTION, supplement_dir=SUPPLEMENT, decision_utc=None,
                 allow_empty_pool_refunds=False, entry_delay_seconds=EXECUTION_LAG_SECONDS):
    require(type(entry_delay_seconds) is int and entry_delay_seconds >= 0, "invalid delay from decision to entry")
    history = load_window_history(window, activation_record, boundary_record, execution_dir=execution_dir,
                                  supplement_dir=supplement_dir)
    return audit_account_history(window, history, position_nanoton, decision_utc=decision_utc,
                                 allow_empty_pool_refunds=allow_empty_pool_refunds, entry_delay_seconds=entry_delay_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position-nanoton", type=int, default=1_000_000_000)
    parser.add_argument("--output", type=Path, default=EXECUTION / "audit.json")
    args = parser.parse_args()
    require(args.position_nanoton > 0, "positive paper position size required")
    windows = json.loads((SUPPLEMENT / "pool_manifest.json").read_text())
    activations = {
        record["pool_address"]: record
        for record in json.loads((EXECUTION / "activation/manifest.json").read_text())
    }
    boundaries = {
        record["pool_address"]: record
        for record in json.loads((EXECUTION / "activation/boundaries.json").read_text())
    }
    training = json.loads((ROOT / "training_windows_v2.json").read_text())
    ranges = [(item["start"], item["end"]) for item in training["windows"] if item["role"] == "train"]
    selected = [
        item for item in windows if item["project"] == TRAINING_PROJECT
        and any(start <= item["day"] <= end for start, end in ranges)
    ]
    results = []
    for window in selected:
        address = window["pool_address"]
        try:
            row = audit_window(window, activations[address], boundaries[address], args.position_nanoton)
        except EvidenceError as error:
            row = {"pool": address, "day": window["day"], "quote_status": str(error)}
        results.append(row)
    summary = {
        "pools": len(results),
        "verified_swaps": sum(row.get("operations", {}).get("swap_verified", 0) for row in results),
        "pool_full_slippage_refund_instructions": sum(
            row.get("operations", {}).get("matched_full_slippage_refund_instruction", 0) for row in results
        ),
        "quote_coverage": dict(collections.Counter(row["quote_status"] for row in results)),
        "windows": results,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps({key: value for key, value in summary.items() if key != "windows"}, indent=2))


if __name__ == "__main__":
    main()
