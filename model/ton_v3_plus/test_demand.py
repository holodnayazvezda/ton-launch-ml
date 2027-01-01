"""Age-80 demand is a separate target and cannot turn an observation into a trade."""

import math
import unittest
from unittest.mock import patch

from tonml.core import read

from . import demand_model as m
from . import demand_view as view
from . import grid, partition, payoff_view, second, second_view


class Demand(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = m.load(view.FIT)
        cls.params = view.params()
        cls.bundle = payoff_view.load()
        cls.sample = read(second.T / "examples.json", second_view.verify()["examples"])[
            1
        ]

    def test_population(self):
        parts = m.sample()
        n = {k: len(v) for k, v in parts.items()}
        self.assertEqual(n, {"recent": 847, "old": 1053, "early": 1, "late": 606})
        self.assertEqual(sum(r["flow"] is None for r in parts["old"]), 1)
        self.assertEqual(sum(r["flow"][0] for r in parts["late"]), 64)
        self.assertEqual(self.fit["arms"]["all"]["flow"]["external"]["n"], 1900)
        self.assertLess(
            max(v["day"] for v in parts["recent"]), min(v["day"] for v in parts["late"])
        )

    def test_replay(self):
        records = m.sample()["late"]
        model = self.fit["arms"]["recent"]
        reference = grid.load()[0]
        rows = [m.forecast(model, r["x"]) for r in records]
        gap = max(
            abs(s[k] - p["grid"][stake][k])
            for p, r in zip(rows, records, strict=True)
            for stake, s in partition.view(reference, r["x"]).items()
            for k in partition.FIELDS
        )
        self.assertLess(gap, 1e-12)
        sq = math.fsum(
            (p["flow"]["external"] - r["flow"][0]) ** 2
            for p, r in zip(rows, records, strict=True)
        ) / len(records)
        stats = view.report()["metrics"]["scores"]["recent"]["flow"]["external"]
        self.assertAlmostEqual(sq, stats["vs_constant"]["model"])
        self.assertEqual((stats["upper"]["n"], stats["upper"]["hits"]), (43, 21))
        self.assertLess(stats["upper"]["simulated_mean_ton"], 0)

    def test_demo_and_eligibility(self):
        q = payoff_view.demo()
        for row in q[:2]:
            d = row["demand"]
            self.assertFalse(
                d["execution_allowed"]
                or d["used_in_policy"]
                or d["training_precedes_launch"]
            )
            self.assertTrue(0 < d["probability"] < 1)
            self.assertEqual((d["age_from"], d["age_until_exclusive"]), (85, 245))
        self.assertIsNone(q[-1]["demand"])
        event = {
            **self.sample["events"][0],
            "event_utc": self.sample["launch"]["activation_utc"] + 80,
        }
        with self.assertRaises(ValueError):
            view.evaluate(self.bundle, self.params, self.sample["launch"], [event])

    def test_expired_input_hides_forecasts(self):
        q = object.__new__(view.Session)
        q.bundle = self.bundle
        q.flow = self.params
        q.adapter = None
        with (
            patch.object(
                second,
                "ingest",
                return_value=(self.sample["launch"], self.sample["events"], {}),
            ),
            patch.object(view.time, "perf_counter_ns", side_effect=[0, 40_000_001]),
        ):
            r = q.one("a", "b")
        self.assertEqual(r["reason"], "local_timeout")
        self.assertTrue(all(r[k] is None for k in ("by_nanoton", "payoff", "demand")))


if __name__ == "__main__":
    unittest.main()
