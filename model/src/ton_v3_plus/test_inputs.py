"""Clock, privacy and temporal tests. These operate on synthetic examples."""

from __future__ import annotations

import math
import unittest

from ton_v2.orders import Order
from tonml.core import TON

from . import adjust
from . import visible as v
from .sources import ident

A = "0:" + "ab" * 32
B = "0:" + "12" * 32


def sample(t=2000):
    return {
        "through_utc_exclusive": t + 15,
        "launch": {
            "request_sender": A,
            "activation_utc": t,
            "initial_buy_nanoton": TON,
            "parameters": {
                "base_fee_bps": 25,
                "beta": 50 * TON,
                "raising_funds": 1500 * TON,
            },
        },
        "events": [
            {
                "event_utc": t,
                "trader": A,
                "quote_nanoton": TON,
                "side": "buy",
                "raised_funds_nanoton": TON,
            },
            {
                "event_utc": t + 14,
                "trader": B,
                "quote_nanoton": 2 * TON,
                "side": "buy",
                "raised_funds_nanoton": 3 * TON,
            },
        ],
    }


def buy(age=14, filled=True):
    return Order(age, "buy", filled, not filled, 2 * TON, 0, 500, False, False, 1)


class Inputs(unittest.TestCase):
    def test_parties(self):
        p = sample()
        self.assertEqual(v.parties(p), (2000, ident(A), {ident(B): 2 * TON}, TON, 25))
        self.assertEqual(ident(A), ident(A.upper()))
        p["through_utc_exclusive"] += 1
        with self.assertRaises(ValueError):
            v.parties(p)
        for t in (1999, 2015):
            p = sample()
            p["events"][-1]["event_utc"] = t
            with self.assertRaises(ValueError):
                v.parties(p)

    def test_clock(self):
        old = v.parties(sample())
        state = v.initial()
        self.assertEqual(v.repeat_features(state, old), (0.0,) * 50)
        v.update(state, old)
        self.assertNotIn(A, str(state))
        for t in (2000, 2119):
            with self.assertRaises(ValueError):
                v.repeat_features(state, v.parties(sample(t)))
        later = v.repeat_features(state, v.parties(sample(2120)))
        self.assertEqual(later[0], 1.0)
        self.assertEqual(later[18], 1.0)
        self.assertEqual(later[-1], 1.0)
        self.assertTrue(all(map(math.isfinite, later)))

    def test_future_and_newcomer(self):
        r = v.parties(sample())
        row = (2000, 1000, ident("0:" + "cd" * 32), 1000, 3, True, 5, 0, True)
        book = {ident(A): row, ident(B): row}
        empty = v.wallet_features({}, r)
        self.assertEqual(empty, (0.0,) * 42)
        self.assertEqual(v.wallet_features(book, r), empty)
        self.assertEqual(v.wallet_features(book, v.parties(sample(2119))), empty)
        self.assertEqual(v.wallet_features(book, r, True)[0], 1)
        self.assertEqual(v.wallet_features(book, v.parties(sample(1999)), True), empty)
        ready = v.wallet_features(book, v.parties(sample(2120)))
        self.assertEqual(ready[0], 1)
        self.assertEqual(ready[12], 1)
        self.assertEqual(ready[-6], 1)
        with self.assertRaises(ValueError):
            v.available({"x": (2000, 2000, *row[2:])}, "x", 2200)

    def test_orders(self):
        p = sample()
        a = v.burst_features(p, ([buy()], False))
        b = v.burst_features(p, ([buy(filled=False)], False))
        self.assertEqual(len(a), 44)
        self.assertGreater(a[12], b[12])
        self.assertLess(a[13], b[13])
        self.assertNotEqual(a, b)
        with self.assertRaises(ValueError):
            v.burst_features(p, ([buy(15)], False))
        p["events"] = []
        self.assertTrue(all(map(math.isfinite, v.burst_features(p, ([], True)))))

    def test_optional_overlay(self):
        base = (0.0, 0.04, 0.12, 0.2, 0.15, 0.1)
        self.assertEqual(
            adjust.correction({"context": {}}, "context", base, 25, 0, 10**8), base
        )
        self.assertEqual(adjust.revise(2, 0.2, {}, {"weight": 0.0}, TON), 0.2)
        self.assertAlmostEqual(
            adjust.revise(
                2, 0.2, {"new": base}, {"weight": 0.25, "members": ["new"]}, TON
            ),
            0.18,
        )
        self.assertEqual(adjust.shift(0, 0.95, 0.1, TON), 1.0)
        self.assertGreater(adjust.shift(2, 0.001, 0.1, TON), 0.001)
