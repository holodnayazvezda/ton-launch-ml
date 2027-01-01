"""Exact special cases for the five-way joint probability and its tilting."""

import math
import unittest

import numpy as np

from tonml.core import read

from . import phase_check as study
from . import phase_design as d
from . import phase_math as f


class PhaseTests(unittest.TestCase):
    def test_calendar(self):
        for tape, expected in [
            ([], 0),
            ([[79, 0], [245, 2]], 0),
            ([[84, 2], [85, 0]], 4),
            ([[80, 1]], 4),
            ([[85, 1]], 1),
            ([[244, 2]], 2),
            ([[85, 2], [85, 0]], 3),
        ]:
            self.assertEqual(f.label(tape), expected)
        with self.assertRaises(ValueError):
            f.probability(study.load()["operator"], [[[80, 0]]])

    def test_independent_poisson(self):
        kernel = {
            "rate": [[0.002, 0.003, 0.001]] * 5,
            "beta": np.zeros((3, 3, 3)).tolist(),
        }
        p = f.probability(f.operator(kernel), [[], [[10, 1], [79, 2]]])
        clear = math.exp(-5 * 0.006)
        a, b = math.exp(-0.005 * 160), math.exp(-0.001 * 160)
        q = np.array(
            [
                clear * a * b,
                clear * (1 - a) * b,
                clear * a * (1 - b),
                clear * (1 - a) * (1 - b),
                1 - clear,
            ]
        )
        np.testing.assert_allclose(p, np.vstack([q, q]), atol=2.0e-15, rtol=0)

    def test_strictly_future_transmission(self):
        rates = np.zeros((3, 3))
        rates[0, 0] = 0.6
        k = np.zeros((245, 3, 3))
        k[0, 0, 1] = 0.3
        k[0, 1, 2] = 0.5
        target = np.zeros_like(rates, bool)
        target[-1, -1] = True
        a, _ = f.survival(k, rates, target)
        self.assertAlmostEqual(a, 0.6 * (1.0 - math.exp(-0.3 * (1 - math.exp(-0.5)))))
        target.fill(False)
        target[1, 2] = True
        a, _ = f.survival(k, rates, target)
        self.assertEqual(a, 0.0)

    def test_subset_and_all_mass(self):
        inputs = np.array([[0.2, 0.3, 0.4, 0.7]])
        np.testing.assert_allclose(f.combine(inputs)[0], [0.2, 0.1, 0.2, 0.2, 0.3])
        with self.assertRaises(ValueError):
            f.combine(np.array([[0.2, 0.9, 0.9, 0.95]]))
        p = np.array([[0.1, 0.2, 0.4, 0.2, 0.1]])
        g = np.array([0, 1, 2, 3, 4, 0])
        w = np.array([[0.2, 0.3, 0.2, 0.1, 0.1, 0.1]])
        prior, post, blend = f.tilt(w, g, p)
        np.testing.assert_allclose(prior, [[0.3, 0.3, 0.2, 0.1, 0.1]])
        self.assertAlmostEqual(post[0, 0] / post[0, 5], 2.0)
        np.testing.assert_allclose(blend, 0.5 * (w + post))
        with self.assertRaises(ValueError):
            f.tilt(w, np.zeros_like(g), p)

    def test_empty(self):
        frozen = study.load()
        flow, weights = f.forecasts(study.payoff_check.load(), frozen, [], [])
        self.assertEqual(flow.shape, (0, 3, 5))
        self.assertEqual(study.evaluate(None, flow, weights, [], [], [], False)["n"], 0)
        self.assertEqual(sum(frozen["counts"]), 847)

    def test_report_and_unchanged_rules(self):
        q = read(d.REPORT)
        self.assertEqual(q["method"], study.PIN)
        self.assertFalse(q["execution_allowed"] or q["promotion"])
        scores = q["metrics"]["scores"]
        self.assertEqual(sum(q["metrics"]["event_counts"]), 606)
        self.assertGreater(scores["blend"]["differences"]["crps"]["difference"], 0.0)
        for k in ("positive", "risk"):
            self.assertAlmostEqual(
                scores["fixed_bands"]["point"][k], scores["payoff"]["point"][k]
            )


if __name__ == "__main__":
    unittest.main()
