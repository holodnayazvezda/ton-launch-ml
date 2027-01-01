"""Information sets for the matched age-80 benchmark."""

import math
import unittest

from tonml.core import read

from . import clock_features as features
from . import exhibit_pin, exhibit_source
from .sources import HOME


class Clocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        doc = read(exhibit_source.OUT / "input.json", exhibit_pin.INPUT)
        cls.launch = doc["inputs"]["first"]["prefix"]["launch"]
        cls.base = cls.launch["activation_utc"]

    def event(self, age, amount, actor="buyer", order=1, side="buy"):
        return {
            "account": self.launch["account"],
            "event_utc": self.base + age,
            "age_seconds": age,
            "transaction_lt": order,
            "trader": actor,
            "quote_nanoton": amount * 10**9,
            "side": side,
            "raised_funds_nanoton": amount * 10**9,
            "circulating_supply_raw": 100,
            "graduated": False,
        }

    def test_alignment(self):
        for limit, fn in ((15, features.early), (80, features.turnover)):
            fn(self.launch, [])
            for age in (-1, limit):
                with self.assertRaises(ValueError):
                    fn(self.launch, [self.event(age, 2)])
            for bad in (
                {"account": "other"},
                {"age_seconds": 0},
                {"quote_nanoton": 0},
                {"side": "uncertain"},
            ):
                with self.assertRaises(ValueError):
                    fn(self.launch, [{**self.event(5, 2), **bad}])
            with self.assertRaises(ValueError):
                fn(self.launch, [self.event(1, 2), self.event(0, 5, order=2)])
            with self.assertRaises(ValueError):
                fn(self.launch, [self.event(1, 2), self.event(1, 5, order=1)])

    def test_split(self):
        tape = [self.event(3, 3), self.event(4, 5, order=2), self.event(14, 7, order=3)]
        x = features._flow(self.launch, tape, 15, 4, 10**9)
        self.assertEqual(
            x,
            [
                math.log1p(1),
                math.log1p(3),
                math.log1p(12),
                0,
                0,
                1 / 15,
                4.0,
                math.log1p(1),
            ],
        )
        self.assertEqual(features.turnover(self.launch, tape), [0.0] * 4)

    def test_history(self):
        owner = self.launch["request_sender"]
        tape = [
            self.event(14, 10, "Buyer"),
            self.event(15, 1, "BUYER", 2),
            self.event(15, 2, "new", 3),
            self.event(15, 3, "new", 4),
            self.event(18, 7, "buyer", 5, "sell"),
            self.event(23, 5, "new", 6, "sell"),
            self.event(79, 8, owner, 7),
        ]
        self.assertEqual(
            features.turnover(self.launch, tape), [math.log1p(x) for x in (2, 4, 7, 8)]
        )

    def test_fixed_sample(self):
        q = read(HOME / "clock80/report.json")
        self.assertEqual((q["n_train"], q["n_test"], q["issuers"]), (847, 606, 314))
        self.assertLess(q["refit_max_error"], 1e-9)
        self.assertFalse(
            q["execution_allowed"] or q["training_on_test"] or q["promotion"]
        )
        early, baseline, addresses = [
            q["arms"][k]["by_nanoton"]["1000000000"]
            for k in ("first15", "grid80", "address80")
        ]
        self.assertEqual(early["hits"], 12)
        self.assertAlmostEqual(baseline["brier"], 0.018464793748875333)
        self.assertAlmostEqual(early["brier"], 0.019156307233180316)
        self.assertGreater(addresses["brier"], baseline["brier"])
        self.assertEqual(sum(r["n"] for r in q["slices"].values()), 606)
        for k, r in q["arms"].items():
            for stake, x in r["by_nanoton"].items():
                by_group = (
                    sum(
                        s["n"] * s["arms"][k]["by_nanoton"][stake]["brier"]
                        for s in q["slices"].values()
                    )
                    / 606
                )
                self.assertAlmostEqual(by_group, x["brier"])


if __name__ == "__main__":
    unittest.main()
