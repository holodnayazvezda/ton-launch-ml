"""Boundary, hidden gap, endpoint and censoring tests for waiting-time scores."""

import math
import unittest

import numpy as np

from . import arrivals_audit, arrivals_fit, arrivals_view, timing_view
from . import timing_design as d
from . import timing_math as tm


class TimingTests(unittest.TestCase):
    def test_outcome(self):
        for age, expected in (
            (79, 161),
            (80, 161),
            (84, 161),
            (85, 1),
            (86, 2),
            (244, 160),
            (245, 161),
        ):
            self.assertEqual(tm.outcome([(age, 0)]), expected)
        self.assertEqual(tm.outcome([(85, 1), (85, 2), (90, 0), (90, 0), (230, 0)]), 6)
        self.assertEqual(tm.outcome([(85, 2), (90, 1)]), 161)

    def test_empirical(self):
        e = tm.empirical([1, 1, 160, 161, 161])
        self.assertEqual(e[-1], 1.0)
        self.assertEqual(e[0], 2 / 3)
        self.assertEqual(e[158], 2 / 3)
        with self.assertRaises(ValueError):
            tm.empirical([161])
        with self.assertRaises(ValueError):
            tm.empirical([0, 160])

    def test_no_excitation(self):
        p = {"beta": np.zeros((3, 3, 3)), "rate": np.tile([0.01, 0.2, 0.6], (5, 1))}
        for sec, spec in enumerate(tm.rules(p), 1):
            self.assertAlmostEqual(
                arrivals_view.probability(spec, [(3, 0), (79, 2)]),
                -math.expm1(-0.01 * sec),
                places=13,
            )

    def test_creator_during_gap_triggers_buy(self):
        # A creator buy in second 80..84 can generate external buyers at 85.
        # Without the gap marginalization this probability would be exactly zero.
        beta = np.zeros((3, 3, 3))
        beta[1, 0, 0] = 0.6
        model = {"beta": beta, "rate": np.tile([0, 0.1, 0], (5, 1))}
        spec = tm.rules(model)[0]
        decay = math.exp(-1 / 5)
        mu = sum(-0.1 * math.expm1(-0.6 * (1 - decay) * decay**j) for j in range(5))
        self.assertGreater(mu, 0)
        self.assertAlmostEqual(
            arrivals_view.probability(spec, []), -math.expm1(-mu), places=14
        )

    def test_no_late_prefix(self):
        params = arrivals_audit.weights()["params"]
        seq, rows = arrivals_fit.load()
        z = seq["recent"][0]
        x = [rows["recent"][0]["x"]]
        g = tm.empirical([1, 160])
        rules = tm.rules(params)
        with self.assertRaises(ValueError):
            tm.forecast(params, rules, g, x, [[[80, 0]]])
        predictions = tm.forecast(params, rules, g, x, [arrivals_audit.prefix_only(z)])
        self.assertEqual(predictions[0, 1, -1], predictions[0, 3, -1])
        self.assertTrue((np.diff(predictions, axis=2) >= -1e-14).all())

    def test_normalization_and_empty_period(self):
        p = np.tile(np.linspace(1 / 160, 1, 160), (1, len(d.ARMS), 1))
        obs = tm.evaluate(p, [161], [["day", 1]])
        for r in obs["arms"].values():
            self.assertIsNone(r["event_only_rps"])
            self.assertAlmostEqual(
                r["mean_rps"], sum((i / 160) ** 2 for i in range(1, 161)) / 160
            )
        self.assertEqual(tm.evaluate(p[:0], [], [])["n"], 0)
        self.assertEqual(
            tm.evaluate(np.ones_like(p), [1], [["day", 1]])["arms"]["timed"][
                "mean_rps"
            ],
            0.0,
        )

    def test_frozen_interpretation(self):
        r = timing_view.report()
        self.assertEqual(r["metrics"]["hits"], 64)
        self.assertGreater(r["metrics"]["timed_vs_same_total"]["drop_ten_issuers"], 0.0)
        self.assertFalse(r["metrics"]["timing_display_pass"])
        self.assertIn("не выбирает", "\n".join(timing_view.describe(r)))


if __name__ == "__main__":
    unittest.main()
