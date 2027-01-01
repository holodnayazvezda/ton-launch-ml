"""Constraints on the conditional net return distribution."""

import math
import unittest
from types import SimpleNamespace

import numpy as np

from ton_v2.release import rt

from . import anchor_math as fit
from . import anchor_view as view
from . import cash_curve, cash_data, law_math, local_api, partition


class DepthTests(unittest.TestCase):
    def test_integer_depth(self):
        for beta, raised, expected in [
            (99, 0, 0),
            (100, 1, 2),
            (1, 1, 6),
            (1, 2, 7),
            (10**30, 10**28, 2),
        ]:
            state = (0, beta, 0, 0, 300, 0, raised)
            self.assertEqual(view.bucket(state), expected)
            self.assertEqual(law_math.bucket(state), expected)
        for beta, raised in ((False, 0), (1, 1.0), (0, 0), (1, -1)):
            with self.assertRaises(ValueError):
                view.bucket((0, beta, 0, 0, 300, 0, raised))

    def test_clock_and_eligibility(self):
        stake = partition.SIZES[0]
        ready = np.array([101, 99, 100, 100, 1], int)
        z = SimpleNamespace(
            ready=ready,
            events=np.array([[4], [3], [0], [-1], [1]]),
            status=np.full((5, 1), 2),
            extra={"fee": np.arange(5) + 10},
            Y=np.array([8, -10, 11, 20, 3]).reshape(-1, 1, 1) / stake,
        )
        states = [None] * 5
        a = law_math.prepare(z, states, 100, 0)
        self.assertEqual(a["fee"].tolist(), [11, 14, 12])
        self.assertEqual(a["nt"].tolist(), [-10, 3, 11])
        self.assertEqual(a["depth"].tolist(), [-1, -1, -1])
        z.Y[0, 0, 0] = -1.0
        z.events[0, 0] = 1
        b = law_math.prepare(z, states, 100, 0)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_shrinkage(self):
        pool = {
            "n": 21,
            "event": np.tile(np.arange(7), 3),
            "fee": np.repeat([10, 10, 20], 7),
            "depth": np.repeat([1, 0, 2], 7),
            "day_weight": np.linspace(0.1, 1.0, 21),
        }
        raw = law_math.kernel(pool, 10, -1, False)
        np.testing.assert_allclose(raw[:7], (1 + 12 / 3) / 14)
        np.testing.assert_allclose(raw[14:], (12 / 3) / 14)
        np.testing.assert_allclose(raw, law_math.kernel(pool, 10, 4, False))
        v = law_math.kernel(pool, 10, 1, False)
        np.testing.assert_allclose(v[:7], (1 + 12 * raw[:7]) / 13)
        np.testing.assert_allclose(v[7:], 12 * raw[7:] / 13)
        np.testing.assert_allclose(law_math.kernel(pool, 99, 1, False), 1 / 3)
        w = law_math.kernel(pool, 10, 1, True)
        np.testing.assert_allclose(np.bincount(pool["event"], weights=w), 1.0)
        with self.assertRaises(ValueError):
            law_math.kernel(dict(pool, event=np.zeros(21, int)), 10, 1, False)

    def test_shared_shift_against_exhaustive_feasible_cdfs(self):
        # Two ordinary bins with different widths. The intervening fixed
        # atom must not change the optimum. Discretize the feasible line.
        x = np.array([-2.0, -1.0, -0.5, 0.0, 0.1, 0.2, 1.0])
        c = np.array([4, 0, 0, 5, 2, 3, 3])
        p = np.array([[0.10, 0.10, 0.20, 0.10, 0.06, 0.22, 0.22]])
        for change in (-0.11, -0.03, 0.02, 0.09, 0.18):
            goal = p @ x + change
            q, clip, _ = fit.project(p, x, c, goal)
            self.assertFalse(clip[0])
            self.assertAlmostEqual(float((q @ x)[0]), goal[0])
            np.testing.assert_array_equal(q[:, [0, 3, 4]], p[:, [0, 3, 4]])
            np.testing.assert_allclose(q @ np.eye(6)[c], p @ np.eye(6)[c])
            u = np.linspace(-0.20, 0.10, 10001)
            v = (change - u * 0.5) / 0.8
            ok = (v >= -0.22) & (v <= 0.22)
            best = np.min(0.5 * u[ok] ** 2 + 0.8 * v[ok] ** 2)
            objective = float(
                np.sum(np.cumsum(q - p, axis=1)[0, :-1] ** 2 * np.diff(x))
            )
            self.assertLessEqual(objective, best + 1e-14)
            self.assertLess(best - objective, 1e-6)

    def test_infeasible_and_singletons(self):
        x = np.array([-1.0, -0.3, 0.0, 0.2])
        y = np.array([4, 0, 5, 3])
        p = np.array([[0.25, 0.25, 0.25, 0.25]])
        q, clip, _ = fit.project(p, x, y, np.array([4.0]))
        self.assertTrue(clip[0])
        np.testing.assert_array_equal(q, p)
        x = np.array([-0.9, -0.9, -0.2, 0.0, 0.5])
        c = np.array([0, 0, 0, 5, 3])
        p = np.array([[0.05, 0.15, 0.4, 0.25, 0.15], [0.0, 0.0, 0.0, 0.8, 0.2]])
        q, clip, _ = fit.project(p, x, c, np.array([1.0, -2.0]))
        np.testing.assert_allclose(q, [[0.0, 0.0, 0.6, 0.25, 0.15], p[1]])
        self.assertEqual(clip.tolist(), [True, True])
        with self.assertRaises(ValueError):
            fit.project(p, x[::-1], c, np.zeros(2))

    def test_portable_horizontal_limits(self):
        z = view.Column([1, 2], [0, 1], [0.5, 0.5], 0.0)
        a = view.Column([1, 2, 3, 3], [0, 1, 2, 3], [0.2, 0.3, 0.2, 0.3], 1.0)
        self.assertEqual(z.cdf(2, 0.1), 0.0)
        self.assertEqual(view.solve([z], 0.0), 0.0)
        self.assertAlmostEqual(a.cdf(1, 0.0), 0.2)
        self.assertAlmostEqual(a.cdf(2, 0.1), 0.4)
        self.assertEqual(a.cdf(3, 0.8), 1.0)
        self.assertEqual(a.cdf(0, -0.8), 0.0)
        for direction in (1, -1):
            cap = a.capacity(direction > 0)
            for ratio in (0.0, 0.1, 0.4999, 0.60, 1.0):
                h = view.solve([a, z], cap * ratio * direction)
                mean = 3 - a.cdf(1, h) - a.cdf(2, h)
                self.assertAlmostEqual(mean, a.total + direction * cap * ratio)
            with self.assertRaises(ValueError):
                view.solve([a], (cap + 0.1) * direction)

    def test_degenerate_probabilities(self):
        tables, _ = view.load()
        _, base = cash_data.load()
        k = str(partition.SIZES[0])
        p = [1 / 7] * 7
        for risk, plus in ((0.0, 0.0), (0.999, 0.5), (1.0, 0.0), (0.0, 1.0)):
            b = base[k].forecast(300, p, risk, plus, 2000)
            q = tables[k].summary(300, 0, p, b)
            self.assertEqual(q["p_reach_net"], b["p_net20"])
            self.assertEqual(q["quantiles_nanoton"], sorted(q["quantiles_nanoton"]))
            self.assertTrue(math.isfinite(q["shift"]))
            self.assertFalse(q["execution_allowed"] or q["used_in_policy"])
            self.assertAlmostEqual(b["p_loss20"], cash_curve.masses(risk, plus)[0])

    def test_api_forecast(self):
        f, m, pins = rt.example_pairs()[1][0]
        s = local_api.Session()
        x = s.forecast(
            f.read_bytes(),
            m.read_bytes(),
            age=15,
            covered_until_utc_exclusive=1798631013,
            expected_pages=pins,
        )
        self.assertTrue(x.available)
        self.assertFalse(x.depth_precedes_launch)
        self.assertFalse(x.execution_allowed or x.trading_signal)
        self.assertTrue(any(v.cash and v.cash.depth for v in x.profiles))
        for v in x.profiles:
            if v.cash is None:
                continue
            d = v.cash.depth
            self.assertIn(d.bucket, range(8))
            self.assertLessEqual(d.fee_bucket_n, v.cash.same_fee_n)
            self.assertEqual(d.quantiles_nanoton, tuple(sorted(d.quantiles_nanoton)))


if __name__ == "__main__":
    unittest.main()
