# /// script
# requires-python = ">=3.13"
# dependencies = ["pytoniq-core==0.2.1"]
# ///
"""Integer v3.1 curve quotes for the supported branch, audited against anchored trade events."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from pytoniq_core import Builder, Cell
from pytoniq_core.boc.deserialize import BocError
from pytoniq_core.boc.slice import SliceError
from pytoniq_core.tlb.account import Account
from pytoniq_core.tlb.tlb import TlbError
from pytoniq_core.tlb.transaction import InternalMsgInfo

import ton_dedust as dex
from ton_dedust_factory import message_cells, successful
from ton_native_proof import native_lines
from ton_uranus_factory import INIT_MEME, MEME_CODE_HASH, MEME_LIBRARY_HASH, affiliate_config, init_meme
from ton_uranus_trade import BUY_REQUEST, PROBE, SELL_REQUEST, probe_report, trade_from_transaction


LIBRARY = dex.ROOT / "data/ton_uranus_curve/meme_v31_library.boc"
LIBRARY_SOURCE = "https://toncenter.com/api/v2/getLibraries"
FEE_DENOMINATOR = 10_000
SUPPORTED_PARTNER_BPS = (0, 60)
PRINTED_CELL = re.compile(r"^( *)(SPECIAL )?x\{([0-9A-F]+_?)\}$", re.MULTILINE | re.ASCII)
ERRORS = (OSError, ValueError, KeyError, TypeError, BocError, SliceError, TlbError)


@dataclass(frozen=True)
class CurveParameters:
    alpha: int
    beta: int
    on_sell_supply: int
    raising_funds: int
    base_fee_bps: int

    def __post_init__(self):
        dex.require(all(type(value) is int for value in asdict(self).values())
                    and 0 < self.on_sell_supply < self.alpha and self.beta > 0 and self.raising_funds > 0
                    and 0 <= self.base_fee_bps < FEE_DENOMINATOR,
                    "invalid Uranus curve parameters")


@dataclass(frozen=True)
class CurveState:
    supply: int
    raised_funds: int
    graduated: bool = False


@dataclass(frozen=True)
class CurveQuote:
    amount_in: int
    amount_out: int
    curve_ton: int
    fee_nanoton: int
    state: CurveState


def parameters_from_activation(tx):
    """Decode the v3.1 StateInit fields, after checking its canonical factory envelope and library reference."""
    message, _ = message_cells(tx)
    launch = init_meme(tx.in_msg, message)
    dex.require(successful(tx) and tx.prev_trans_lt == 0 and tx.prev_trans_hash == bytes(32)
                and tx.account_addr.hex().upper() == launch["destination"].split(":")[1],
                "curve parameters require a genesis InitMeme transaction")
    params, state, initialized, migrated, accrued = storage_curve(tx.in_msg.init.data)
    dex.require(not initialized and not migrated and state == CurveState(0, 0) and accrued == (0, 0),
                "StateInit curve was already initialized, migrated or funded")
    return params


def storage_curve(data):
    cell = data.begin_parse()
    initialized, migrated = cell.load_bool(), cell.load_bool()
    config = cell.load_ref().begin_parse()
    base_fee_bps = cell.load_uint(16)
    graduated = cell.load_bool()
    alpha, beta, on_sell_supply = (cell.load_coins() for _ in range(3))
    raised, current_supply, max_supply, creator_fees, static_partner_fees = (cell.load_coins() for _ in range(5))
    dex.require(cell.remaining_bits == 16 and cell.remaining_refs == 1, "unsupported v3.1 curve data layout")
    config.load_address()  # Creator.
    config.load_address()  # Controller.
    config.load_ref()  # Metadata.
    raising_funds, liquidity_supply = config.load_coins(), config.load_coins()
    config.load_uint(128)  # Launch seed.
    dex.require(config.remaining_bits == config.remaining_refs == 0 and on_sell_supply + liquidity_supply == max_supply,
                "Meme config and supply allocation disagree")
    params = CurveParameters(alpha, beta, on_sell_supply, raising_funds, base_fee_bps)
    return params, CurveState(current_supply, raised, graduated), initialized, migrated, (creator_fees, static_partner_fees)


def terminal_account_cell(command):
    """Reconstruct the root of lite-client's exact account-cell dump, retaining exotic cell types."""
    _, separator, account = native_lines(command).partition("account state is (account")
    dex.require(separator and "\nlast transaction lt = " in account, "missing proved account cell dump")
    printed = list(PRINTED_CELL.findall(account.split("\nlast transaction lt = ", 1)[0]))
    roots = [i for i, (indent, _, _) in enumerate(printed) if not indent]
    dex.require(len(roots) == 1, "ambiguous root account cell dump")
    printed = printed[roots[0]:]

    def recover(index, depth=0):
        indent, special, value = printed[index]
        dex.require(depth == len(indent) <= 16, "unexpected printed cell tree indentation")
        bits = "".join(f"{int(nibble, 16):04b}" for nibble in value.rstrip("_"))
        if value.endswith("_"):
            dex.require(bits[-4:] != "0000", "missing partial cell top-up marker")
            bits = bits.rstrip("0")[:-1]
        index += 1
        references = []
        while index < len(printed) and len(printed[index][0]) > depth:
            child, index = recover(index, depth + 1)
            references.append(child)
        cell_type = int(bits[:8], 2) if special else -1
        return Cell(Builder().store_bits(bits).bits, references, cell_type), index

    root, consumed = recover(0)
    dex.require(consumed == len(printed), "trailing account cell dump content")
    return root


def checked_terminal_state(commands, account, head, params):
    matches = [command for command in commands if command["action"] == "account_proof"
               and command["command"].startswith(f"getaccount {account} ")]
    dex.require(len(matches) == 1, "missing unique native account dump for the proved head")
    cell = terminal_account_cell(matches[0])
    dex.require(cell.hash == head.state_update.new_hash, "proved terminal Account cell differs from head transaction")
    state = Account.deserialize(cell.begin_parse()).storage.state
    dex.require(state.type_ == "account_active" and state.state_init.code.hash.hex() == MEME_CODE_HASH,
                "proved terminal account does not contain Uranus v3.1 code")
    terminal_params, terminal, initialized, migrated, _ = storage_curve(state.state_init.data)
    dex.require(initialized and terminal_params == params, "proved terminal curve configuration differs from activation")
    return {"account_state_hash": cell.hash.hex(), "state": asdict(terminal), "migrated": migrated}


def check_quote_inputs(parameters, state, amount, partner_fee_bps, referrer_fee_bps):
    dex.require(type(amount) is int and amount > 0, "positive raw integer amount required")
    dex.require(type(partner_fee_bps) is int and partner_fee_bps in SUPPORTED_PARTNER_BPS
                and type(referrer_fee_bps) is int and referrer_fee_bps == 0,
                "unverified Uranus affiliate fee schedule")
    dex.require(type(state.supply) is int and type(state.raised_funds) is int and state.graduated is False
                and 0 <= state.supply < parameters.on_sell_supply and 0 <= state.raised_funds < parameters.raising_funds,
                "unsupported, graduated, or invalid Uranus state")
    return parameters.base_fee_bps + partner_fee_bps, parameters.alpha - state.supply, parameters.beta + state.raised_funds


def quote_buy(parameters, state, amount_nanoton, *, partner_fee_bps=0, referrer_fee_bps=0):
    """Quote from gross request TON into Jettons on the supported, non-graduating curve branch."""
    fee, jetton, ton = check_quote_inputs(parameters, state, amount_nanoton, partner_fee_bps, referrer_fee_bps)
    credit = amount_nanoton * FEE_DENOMINATOR // (FEE_DENOMINATOR + fee)
    bought = jetton * credit // (ton + credit)
    updated = CurveState(state.supply + bought, state.raised_funds + credit)
    dex.require(bought > 0, "Uranus buy rounded to zero")
    dex.require(updated.supply < parameters.on_sell_supply and updated.raised_funds < parameters.raising_funds,
                "buy reaches the reserved graduation region")
    return CurveQuote(credit, bought, credit, amount_nanoton - credit, updated)


def quote_sell(parameters, state, tokens_raw, *, partner_fee_bps=0, referrer_fee_bps=0):
    """Quote exact raw Jetton input into net TON at the curve, before wallet settlement."""
    fee, jetton, ton = check_quote_inputs(parameters, state, tokens_raw, partner_fee_bps, referrer_fee_bps)
    dex.require(tokens_raw <= state.supply, "sell exceeds the given circulating supply")
    gross = ton * tokens_raw // (jetton + tokens_raw)
    dex.require(gross <= state.raised_funds, "sell exceeds the recorded raised funds")
    received = gross * FEE_DENOMINATOR // (FEE_DENOMINATOR + fee)
    dex.require(received > 0, "Uranus sell rounded to zero")
    updated = CurveState(state.supply - tokens_raw, state.raised_funds - gross)
    return CurveQuote(tokens_raw, received, gross, gross - received, updated)


def request_terms(tx):
    """Read contract request principal, minimum and the supported per-request affiliate rate."""
    incoming = tx.in_msg
    dex.require(incoming is not None and isinstance(incoming.info, InternalMsgInfo), "missing Uranus request")
    body = incoming.body.begin_parse()
    operation = body.load_uint(32)
    body.load_uint(64)  # Query ID is validated by the event decoder.
    amount = body.load_coins()
    if operation == INIT_MEME:
        minimum = 0
        partner, referrer = affiliate_config(body), affiliate_config(body)
        partner_fee_bps = partner["fee_bps"] if partner else 0
        dex.require(referrer is None, "unverified Uranus referrer branch")
    else:
        dex.require(operation in (BUY_REQUEST, SELL_REQUEST), "unknown Uranus trade request")
        minimum = body.load_coins()
        body.load_address()  # Buy excess destination or Sell sender.
        if operation == SELL_REQUEST:
            body.load_address()  # Sell excess destination, optional.
        partner, referrer = body.load_maybe_ref(), body.load_maybe_ref()
        dex.require(referrer is None, "unverified Uranus referrer branch")
        partner_fee_bps = 0
        if partner is not None:
            partner_data = partner.begin_parse()
            partner_data.load_uint(256)
            partner_fee_bps = partner_data.load_uint(16)
            dex.require(partner_data.remaining_bits == partner_data.remaining_refs == 0,
                        "unsupported Uranus partner config layout")
    dex.require(body.remaining_bits == body.remaining_refs == 0 and partner_fee_bps in SUPPORTED_PARTNER_BPS,
                "unsupported Uranus request layout or partner fee")
    return amount, minimum, partner_fee_bps


def verified_library():
    library = LIBRARY.read_bytes()
    dex.require(Cell.one_from_boc(library).hash.hex() == MEME_LIBRARY_HASH,
                "downloaded BOC is not the library referenced by Uranus v3.1 StateInit")
    return {"url": LIBRARY_SOURCE, "cell_hash": MEME_LIBRARY_HASH,
            "boc_sha256": hashlib.sha256(library).hexdigest(), "boc_bytes": len(library)}


def report(directory=PROBE):
    archive = probe_report(directory)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    evidence = dex.audited_json(directory / manifest["evidence_file"], archive["evidence_sha256"])
    totals = Counter()
    summaries = []
    for item in archive["cohort"]:
        account = item["meme"]
        records = evidence["account_histories"].get(account)
        if not records:
            summaries.append({"meme": account, "status": "activation_or_history_unresolved"})
            continue
        state = CurveState(0, 0)
        outcomes, incomplete = [], None
        params = parameters_from_activation(dex.decode_transaction(records[0], account))
        head = dex.decode_transaction(records[-1], account)
        terminal = checked_terminal_state(evidence["meme_proof"]["commands"], account, head, params)
        totals["account_state_hashes_matched"] += 1
        for record in records:
            tx = dex.decode_transaction(record, account)
            trade = trade_from_transaction(tx, account)
            if trade is None:
                continue
            totals["observed_" + trade["side"]] += 1
            if incomplete:
                totals["not_replayed_after_unsupported_state"] += 1
                continue
            try:
                amount, minimum, partner_bps = request_terms(tx)
                quote = (quote_buy if trade["side"] == "buy" else quote_sell)(params, state, amount,
                                                                                 partner_fee_bps=partner_bps)
                dex.require((quote.amount_in, quote.amount_out, quote.state.supply, quote.state.raised_funds)
                            == (trade["amount_in"], trade["amount_out"], trade["circulating_supply_raw"], trade["raised_funds_nanoton"])
                            and quote.amount_out >= minimum and trade["graduated"] is not True,
                            "curve arithmetic differs from its proved event")
            except dex.EvidenceError as error:
                incomplete = {"transaction_hash": tx.cell.hash.hex(), "reason": str(error)}
                totals["unsupported_or_disagreeing_event"] += 1
                continue
            outcomes.append({"side": trade["side"], "origin": trade["origin"], "transaction_hash": trade["transaction_hash"],
                             "request_amount": amount, "minimum_out": minimum, "partner_fee_bps": partner_bps,
                             "full_curve_fee_nanoton": quote.fee_nanoton,
                             "emitted_fee_components_nanoton": sum(trade["fees_nanoton"].values()),
                             "quote": asdict(quote)})
            totals["matched_" + trade["side"]] += 1
            totals["matched_partner_fee_events"] += int(partner_bps != 0)
            state = quote.state
        if incomplete is None:
            dex.require(terminal["state"] == asdict(state) and not terminal["migrated"],
                        "event replay does not reach the proved terminal curve state")
            totals["terminal_states_matched"] += 1
        summaries.append({"meme": account, "status": "verified_regular_events" if incomplete is None else "unsupported",
                          "activation_tx": records[0]["hash"], "parameters": asdict(params),
                          "matched_events": outcomes, "terminal_account": terminal, "first_unsupported": incomplete})
    return {
        "status": "historical_curve_math_only", "verified_library": verified_library(),
        "evidence_sha256": archive["evidence_sha256"], "factory_snapshot": archive["factory_snapshot"],
        "meme_snapshot": archive["meme_snapshot"], "counts": dict(totals), "launches": summaries,
        "scope": "Ordinary non-graduating curve amounts. Wallet settlement, graduation, and counterfactual returns are unmeasured.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PROBE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        output = json.dumps(report(args.archive), indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as pending:
                pending.write(output)
            Path(pending.name).replace(args.output)
    except ERRORS as error:
        parser.exit(2, f"ton_uranus_curve: {error}\n")


if __name__ == "__main__":
    main()
