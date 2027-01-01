"""Offline checks with archived prefixes and synthetic indexed suffixes only.

Copies exercise local validation, not the independent HTTP receipts of a live read.
Synthetic rows do not contain native transactions or any signing material.
"""

from __future__ import annotations

import base64
import copy
import gzip
import unittest
from hashlib import sha256
from unittest.mock import patch

from pytoniq_core import begin_cell

import ton_final_core as core
import ton_ml_indexed as idx
from tonml.core import encode

from . import observer, second
from . import settled_demand as target
from .sources import HOME

_OTHER = "0:" + "AB" * 32


def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


def _marker(label):
    return _b64(sha256(label.encode("ascii")).digest())


def _digest(rows):
    # The same representation as paired.Evaluator, independently constructed.
    return sha256(
        encode([(int(tx["lt"]), idx.hexhash(tx["hash"])) for tx in rows])
    ).hexdigest()


def _body(cell):
    return {"body": _b64(cell.to_boc()), "hash": _b64(cell.hash)}


def _decode(raw, launch, seconds):
    t = launch["activation_utc"]
    return observer.io.decode_body(
        raw,
        {
            "kind": "closed",
            "query_from": t,
            "query_to_exclusive": t + seconds,
            "account": launch["account"],
            "status": 200,
            "encoding": "gzip",
            "limit": 1000,
        },
    )


def _fixture(factory, prefix):
    launch, tape, _ = second.ingest(core.adapter(), factory, prefix)
    rows = _decode(prefix.read_bytes(), launch, 80)
    if len(rows) != 1:
        raise AssertionError("Expected activation-only fixture")
    return launch, tape, _digest(rows), rows


def _message(actor, to, code, cell, t, lt):
    return {
        "source": actor,
        "destination": to,
        "opcode": hex(code),
        "hash": _marker(f"msg{lt}"),
        "created_at": t,
        "created_lt": str(lt),
        "message_content": _body(cell),
        "bounced": False if to is not None else None,
        "value": "1" if to is not None else None,
    }


def _affiliate(identity, bps):
    return begin_cell().store_uint(identity, 256).store_uint(bps, 16).end_cell()


def _suffix(fixture, orders):
    """Build a minimal indexed response. Alter only the decoded test view."""
    launch, tape, _, head = fixture
    rows = copy.deepcopy(head)
    s = tape[-1]["circulating_supply_raw"] if tape else 0
    r = tape[-1]["raised_funds_nanoton"] if tape else 0
    p = launch["parameters"]
    owner = launch["request_sender"]
    account = launch["account"]
    for number, (age, kind) in enumerate(orders, 1):
        previous = rows[-1]
        lt = int(previous["lt"]) + 512
        now = launch["activation_utc"] + age
        side = "sell" if kind == "sell" else "buy"
        actor = owner if kind == "creator" else _OTHER
        amount = 10**9 if side == "buy" else max(1, s // 4)
        crossing = kind in ("graduated", "wrong_clip")
        if crossing or kind == "over_limit":
            amount *= 10_000
        referral = kind in ("affiliate", "unknown_referrer", "mismatched_referral_rate")
        partner = referral or kind == "partner"
        min_out = 10**30 if kind == "below_min" else 0
        op = idx.BUY_REQUEST if side == "buy" else idx.SELL_REQUEST
        request = (
            begin_cell()
            .store_uint(op, 32)
            .store_uint(number, 64)
            .store_coins(amount)
            .store_coins(min_out)
        )
        if side == "sell":
            request.store_address(actor)
        request.store_address(None).store_maybe_ref(
            _affiliate(1, 60) if partner else None
        )
        request.store_maybe_ref(
            _affiliate(2, 1500 if kind == "unknown_referrer" else 1666)
            if referral
            else None
        )
        incoming = _message(actor, account, op, request.end_cell(), now, lt - 1)
        out = []
        desc = copy.deepcopy(head[0]["description"])
        if kind == "reject":
            desc["aborted"] = True
            desc["compute_ph"].update(success=False, exit_code=21)
            desc.pop("action", None)
        else:
            x, y = p["alpha"] - s, p["beta"] + r
            fee_den = 10_000 + p["base_fee_bps"]
            if kind == "partner":
                fee_den += 60
            elif kind in ("affiliate", "unknown_referrer"):
                fee_den += 50
            if side == "buy":
                paid = amount * 10_000 // fee_den
                got = x * paid // (y + paid)
                if crossing:
                    got = p["on_sell_supply"] - s
                    paid = -(-(y * got) // (x - got)) + int(kind == "wrong_clip")
                if kind == "off_curve":
                    got += 1
                s += got
                r += paid
                log = idx.BUY_EVENT
            else:
                paid = amount
                gross = y * amount // (x + amount)
                got = gross * 10_000 // fee_den
                s -= amount
                r -= gross
                log = idx.SELL_EVENT
            trader = owner if kind == "wrong_owner" else actor
            receipt = (
                begin_cell()
                .store_uint(log, 32)
                .store_address(trader)
                .store_coins(paid)
                .store_coins(got)
            )
            for f in range(4):
                receipt.store_coins(amount if kind == "excess_fees" and f == 0 else 0)
            receipt.store_coins(s).store_coins(r)
            if side == "buy":
                receipt.store_bool(crossing)
            out = [_message(account, None, log, receipt.end_cell(), now, lt + 1)]
            desc["action"]["msgs_created"] = len(out)
        old_state = previous["account_state_after"]
        after = {**old_state, "hash": _marker(f"state{lt}")}
        rows.append(
            {
                **head[0],
                "hash": _marker(f"tx{lt}"),
                "lt": str(lt),
                "now": now,
                "prev_trans_lt": previous["lt"],
                "prev_trans_hash": previous["hash"],
                "orig_status": "active",
                "account_state_before": copy.deepcopy(old_state),
                "account_state_after": after,
                "in_msg": incoming,
                "out_msgs": out,
                "description": desc,
            }
        )
    return rows


def _duplicates(rows):
    return [copy.deepcopy(rows), copy.deepcopy(rows)]


class SettledDemandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dual = HOME / "example_dual"
        trial = HOME / "onair/trial01/pages"
        cls.dual = _fixture(dual / "factory.bin", dual / "second.bin")
        cls.early = _fixture(trial / "000097.bin", trial / "000101.bin")

    def setUp(self):
        self.launch, self.tape, self.chain, self.rows = copy.deepcopy(self.dual)
        self.args = self.launch, self.tape, self.chain

    def reject(self, pages, inputs=None):
        with self.assertRaises(ValueError) as err:
            target.inspect(*(self.args if inputs is None else inputs), pages)
        self.assertEqual(
            str(err.exception), "Invalid or incomplete settled demand evidence"
        )
        self.assertIsNone(err.exception.__context__)

    def test_confirmed_zero_in_synthetic_empty_tail(self):
        for launch, tape, pin, rows in (self.dual, self.early):
            self.assertEqual(
                target.inspect(launch, tape, pin, _duplicates(rows)),
                {
                    "external_buys": 0,
                    "first_external_age_s": None,
                    "transactions": 1,
                    "chain_sha256": pin,
                },
            )

    def test_interval_count_with_creator_sale_and_rejection(self):
        orders = [
            (80, "buy"),
            (84, "buy"),
            (85, "creator"),
            (85, "buy"),
            (85, "buy"),
            (118, "sell"),
            (176, "reject"),
            (244, "buy"),
        ]
        rows = _suffix(self.dual, orders)
        raw = gzip.compress(encode({"transactions": rows}), mtime=0)
        pages = [_decode(raw, self.launch, 245) for _ in range(2)]
        proof = encode((self.args, pages))
        with patch("socket.socket.connect", side_effect=AssertionError):
            result = target.inspect(*self.args, pages)
        self.assertEqual(
            result,
            {
                "external_buys": 3,
                "first_external_age_s": 85,
                "transactions": 9,
                "chain_sha256": _digest(rows),
            },
        )
        self.assertEqual(encode((self.args, pages)), proof)

    def test_no_external_buys(self):
        rows = _suffix(
            self.dual,
            [(80, "buy"), (84, "buy"), (85, "creator"), (101, "sell"), (113, "reject")],
        )
        r = target.inspect(*self.args, _duplicates(rows))
        self.assertEqual(r["external_buys"], 0)
        self.assertIsNone(r["first_external_age_s"])

    def test_last_included_second(self):
        rows = _suffix(self.early, [(244, "buy")])
        result = target.inspect(*self.early[:3], _duplicates(rows))
        self.assertEqual(result["first_external_age_s"], 244)

    def test_exact_cutoff(self):
        t = self.launch["activation_utc"]
        with patch.object(target.time, "time_ns", return_value=(t + 245) * 10**9 - 1):
            self.reject(_duplicates(self.rows))
        with patch.object(target.time, "time_ns", return_value=(t + 245) * 10**9):
            self.assertEqual(
                target.inspect(*self.args, _duplicates(self.rows))["transactions"], 1
            )
        self.reject(_duplicates(_suffix(self.dual, [(245, "buy")])))

    def test_page_shape_and_noncanonical_values(self):
        for pages in (
            None,
            [],
            [self.rows],
            (self.rows, self.rows),
            [[], []],
            [self.rows] * 3,
            [self.rows, None],
            [self.rows * 1000] * 2,
        ):
            self.reject(pages)
        page = _duplicates(self.rows)
        page[1][0]["mc_block_seqno"] = float(page[1][0]["mc_block_seqno"])
        self.reject(page)

    def test_repeated_full_page_disagrees_beyond_prefix(self):
        rows = _suffix(self.dual, [(85, "buy"), (92, "reject")])
        self.reject([rows, rows[:-1]])
        pages = _duplicates(rows)
        pages[1][-1]["total_fees"] = "5"
        self.reject(pages)

    def test_prefix_history_and_event_link(self):
        self.reject(_duplicates(_suffix(self.dual, [(79, "reject")])))
        self.reject(_duplicates(self.rows), (self.launch, [], self.chain))
        for bad in (None, self.chain.upper(), "a" * 64, ""):
            self.reject(_duplicates(self.rows), (self.launch, self.tape, bad))
        wrong = copy.deepcopy(self.tape)
        wrong[0]["graduated"] = 0
        self.reject(_duplicates(self.rows), (self.launch, wrong, self.chain))

    def test_tape_cannot_include_second_80(self):
        rows = _suffix(self.dual, [(80, "buy")])
        extra = idx.trade(
            rows[1], idx.transaction(rows[1], self.launch["activation_utc"])
        )
        self.reject(_duplicates(rows), (self.launch, self.tape + [extra], self.chain))

    def test_prefix_with_nontrade_and_last_second_fill(self):
        rows = _suffix(
            self.dual, [(18, "reject"), (79, "buy"), (80, "buy"), (85, "buy")]
        )
        extra = idx.trade(
            rows[2], idx.transaction(rows[2], self.launch["activation_utc"])
        )
        tape = self.tape + [extra]
        result = target.inspect(self.launch, tape, _digest(rows[:3]), _duplicates(rows))
        self.assertEqual(result["external_buys"], 1)
        self.assertEqual(result["first_external_age_s"], 85)
        self.reject(_duplicates(rows), (self.launch, tape, _digest([rows[0], rows[2]])))

    def test_changed_launch(self):
        for field, value in (
            ("request_sender", _OTHER),
            ("account", _OTHER),
            ("activation_utc", self.launch["activation_utc"] + 1),
            ("initial_buy_nanoton", 0),
            ("query_id", -1),
            ("state_init_hash", "a" * 64),
            ("init_message_hash", "a" * 64),
            ("activation_tx", {}),
            ("factory_tx", {**self.launch["factory_tx"], "hash": ""}),
            ("cohort", "1900-01-01"),
            ("parameters", {**self.launch["parameters"], "alpha": 1}),
        ):
            self.reject(
                _duplicates(self.rows),
                ({**self.launch, field: value}, self.tape, self.chain),
            )

    def test_genesis_and_state(self):
        for key, value in (
            ("prev_trans_lt", "1"),
            ("prev_trans_hash", _marker("bad")),
            ("orig_status", "active"),
            ("end_status", "frozen"),
        ):
            self.reject(_duplicates([{**self.rows[0], key: value}]))
        rows = copy.deepcopy(self.rows)
        rows[0]["in_msg"]["init_state"]["body"] = "not-a-cell"
        self.reject(_duplicates(rows))

    def test_incomplete_or_disordered_chain(self):
        rows = _suffix(self.dual, [(85, "buy"), (85, "buy"), (93, "buy")])
        for page in (
            [rows[0], *rows[2:]],
            rows[1:],
            rows[::-1],
            [*rows, rows[-1]],
            [rows[0], rows[2], rows[1], rows[3]],
        ):
            self.reject(_duplicates(page))
        for k, v in (
            ("prev_trans_lt", "0"),
            ("prev_trans_hash", _marker("x")),
            ("hash", rows[1]["hash"]),
            ("lt", rows[1]["lt"]),
            ("account", _OTHER),
            ("mc_block_seqno", 0),
            ("finality", "pending"),
            ("emulated", True),
            ("now", True),
        ):
            bad = copy.deepcopy(rows)
            bad[-1][k] = v
            self.reject(_duplicates(bad))
        rows[-1]["account_state_before"]["hash"] = _marker("bad")
        self.reject(_duplicates(rows))

    def test_missing_event_even_if_output_count_agrees(self):
        rows = _suffix(self.dual, [(85, "buy")])
        rows[-1]["out_msgs"] = []
        self.reject(_duplicates(rows))
        rows[-1]["description"]["action"]["msgs_created"] = 0
        self.reject(_duplicates(rows))

    def test_contradictory_state_with_unchanged_hash(self):
        rows = _suffix(self.dual, [(85, "buy")])
        rows[-1]["account_state_before"]["account_status"] = "frozen"
        self.reject(_duplicates(rows))
        rows = _suffix(self.dual, [(85, "buy")])
        rows[-1]["account_state_before"]["balance"] = "0"
        self.reject(_duplicates(rows))
        rows = _suffix(self.dual, [(85, "buy")])
        rows[-1]["account_state_after"]["account_status"] = "frozen"
        self.reject(_duplicates(rows))

    def test_valid_clip_and_unsupported_supply(self):
        rows = _suffix(self.dual, [(85, "graduated")])
        self.assertEqual(
            target.inspect(*self.args, _duplicates(rows))["external_buys"], 1
        )
        for kind in ("over_limit", "wrong_clip", "below_min"):
            with self.subTest(kind=kind):
                self.reject(_duplicates(_suffix(self.dual, [(85, kind)])))

    def test_supply_equality_is_not_graduation(self):
        # Small integer fixture isolating the strict > switch. With x=12 and y=4
        # both 4 and 5 give 6 jettons. At 6 the provisional output becomes 7.
        p = {"alpha": 12, "beta": 4, "on_sell_supply": 6, "base_fee_bps": 0}
        rec = {
            "partner_id": None,
            "referrer_id": None,
            "partner_fee_bps": 0,
            "referrer_fee_bps": 0,
        }
        for amount, quote, migrated in [(4, 4, False), (5, 5, False), (6, 4, True)]:
            event = {
                "side": "buy",
                "jetton_raw": 6,
                "graduated": migrated,
                "quote_nanoton": quote,
                "fees_nanoton": {},
            }
            req = dict(rec, requested_amount=amount)
            target._check_fill(p, (0, 0, False), req, event)
            with self.assertRaises(ValueError):
                target._check_fill(
                    p, (0, 0, False), req, dict(event, graduated=not migrated)
                )

    def test_confirmed_and_unknown_affiliates_and_fee_budget(self):
        rows = _suffix(self.dual, [(85, "partner"), (86, "affiliate")])
        self.assertEqual(
            target.inspect(*self.args, _duplicates(rows))["external_buys"], 2
        )
        for kind in ("unknown_referrer", "mismatched_referral_rate", "excess_fees"):
            with self.subTest(kind=kind):
                self.reject(_duplicates(_suffix(self.dual, [(85, kind)])))

    def test_successful_request_cannot_be_hidden_by_opcode(self):
        rows = _suffix(self.dual, [(85, "buy")])
        rows[-1]["out_msgs"][0]["opcode"] = "0x1"
        self.reject(_duplicates(rows))
        rows = _suffix(self.dual, [(85, "buy")])
        rows[-1]["in_msg"]["opcode"] = "0xad7269a8"
        rows[-1]["out_msgs"] = []
        rows[-1]["description"]["action"]["msgs_created"] = 0
        self.reject(_duplicates(rows))

    def test_bad_trade_or_incoming_request(self):
        for kind in ("off_curve", "wrong_owner"):
            self.reject(_duplicates(_suffix(self.dual, [(85, kind)])))
        for key in ("body", "hash"):
            for incoming in (True, False):
                rows = _suffix(self.dual, [(85, "buy")])
                msg = rows[-1]["in_msg"] if incoming else rows[-1]["out_msgs"][0]
                msg["message_content"][key] = "!"
                self.reject(_duplicates(rows))

    def test_repeat_or_aborted_event(self):
        rows = _suffix(self.dual, [(85, "buy")])
        rows[-1]["out_msgs"] *= 2
        rows[-1]["description"]["action"]["msgs_created"] = 2
        self.reject(_duplicates(rows))
        rows = _suffix(self.dual, [(85, "buy")])
        rows[-1]["description"]["aborted"] = True
        self.reject(_duplicates(rows))

    def test_no_index_completeness_claim(self):
        # Matching copies missing the very last transaction are locally indistinguishable
        # from a quiet suffix. The caller must attest times and coverage separately.
        full = _suffix(self.dual, [(85, "buy")])
        self.assertEqual(
            target.inspect(*self.args, _duplicates(full))["external_buys"], 1
        )
        self.assertEqual(
            target.inspect(*self.args, _duplicates(full[:-1]))["external_buys"], 0
        )


if __name__ == "__main__":
    unittest.main()
