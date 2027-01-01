"""Loss model checks independent of prospective measurements."""

import unittest

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from tonml.core import read

from . import hazard_design as d
from . import hazard_follow as follow
from . import hazard_math as h
from . import hazard_study as s
from . import partition


class LossTests(unittest.TestCase):
    def test_derivative_fit(self):
        rng = np.random.default_rng(7452)
        x = rng.normal(size=(130, 8))
        y = rng.binomial(1, 0.3, size=len(x))
        w = rng.uniform(0.1, 1.0, size=len(x))
        prior = rng.normal(size=len(x)) - 1

        def obj(beta):
            z = x @ beta + prior
            return w @ (np.logaddexp(0, z) - y * z) + d.L2 * np.dot(beta, beta) / 2

        old = minimize(obj, np.zeros(8), method="BFGS", tol=1e-8)
        beta = h.logistic(x, prior, y, w)
        self.assertAlmostEqual(obj(beta), old.fun, places=9)
        np.testing.assert_allclose(beta, old.x, atol=2e-6)
        np.testing.assert_allclose(
            x.T @ (w * (expit(prior + x @ beta) - y)) + d.L2 * np.array(beta),
            0,
            atol=1e-6,
        )

    def test_single_class(self):
        x = np.ones((5, 2))
        for y in [0.0, 1.0]:
            b = h.logistic(x, np.zeros(5), np.full(5, y), np.ones(5))
            self.assertTrue(all(np.isfinite(b)))
            self.assertEqual(b[0] > 0, y == 1.0)
        self.assertEqual(
            h.logistic(x[:0], np.zeros(0), np.zeros(0), np.ones(0)), [0.0, 0.0]
        )

    def test_maturity_and_alignment(self):
        self.assertEqual(h.mature(np.array([1, 2]), 1026).tolist(), [True, False])
        t = np.array([1, 2, 3])
        synthetic = {"t": t, "id": t, "truth": np.zeros((3, 6))}
        f = {
            "x": np.ones((3, 23)),
            "eligible": np.ones(3, bool),
            "offset": np.zeros((3, 3)),
        }
        older = h.fit(synthetic, f, 1026)
        self.assertEqual(older["n"], 1)
        synthetic["truth"][1:, 5] = 1
        f["x"][1:] = 999
        self.assertEqual(older, h.fit(synthetic, f, 1026))
        self.assertIsNone(h.fit(synthetic, f, 1025))

    def test_point_in_time_features_and_conditional_exclusion(self):
        stake = partition.SIZES[2]
        state = [
            1136363636363636363,
            1313636363636,
            750000000000000000,
            2500000000000,
            300,
            0,
            0,
        ]
        self.assertFalse(h.mechanism(state, stake)[1])
        self.assertTrue(h.mechanism(state, partition.SIZES[0])[1])
        self.assertTrue(h.mechanism(None, stake)[1])
        data = np.zeros((1, 4, 17))
        data[0, 2, [12, 9, 10, 11]] = [0.1, 0.02, 0.3, 0.01]
        g = {"id": [3], "j": np.array([2]), "fee": np.array([300]), "data": data}
        features = h.design(g, [state])
        g.update(t=[4], truth=[1], flag=[1])
        changed = h.design(g, [state])
        for k in features:
            np.testing.assert_equal(features[k], changed[k])
        fit = read(d.MODEL, follow.PIN)["model"]
        a = h.predict(features, fit, slice(None))[0]
        self.assertEqual(a[3], a[5])
        self.assertAlmostEqual(a[4], 0.5 * (0.1 + a[5]))
        self.assertEqual(len(fit["geometry"]), 23)
        g["fee"] = np.array([25])
        with self.assertRaises(ValueError):
            h.design(g, [state])

    def test_empty(self):
        g = {
            "id": np.zeros(0, int),
            "j": np.zeros(0),
            "fee": np.zeros(0),
            "data": np.zeros((0, 4, 17)),
        }
        f = h.design(g, [])
        fit = read(d.MODEL, follow.PIN)["model"]
        for model in (None, fit):
            out = h.predict(f, model, slice(None))
            self.assertEqual(out.shape, (0, 6))
            self.assertEqual(
                s.evaluate(g, f, out, None, past=False),
                {"all": {"n": 0, "profiles": 0}},
            )

    def test_negative_result_is_retained(self):
        cfg = s.spec()
        snap = read(d.MODEL, follow.PIN)
        self.assertLess(snap["time_ns"], cfg["future"]["start"] * 10**9)
        self.assertLessEqual(snap["model"]["latest_label"], cfg["cutoff"])
        a = read(d.REPORT)
        self.assertFalse(a["execution_allowed"] or a["promotion"])
        self.assertEqual(a["input"], follow.PIN)
        self.assertEqual(a["days"], 154)
        for k in ("rolling", "late", "corrected"):
            self.assertGreater(a[k]["all"]["arms"]["blend"]["delta"], 0)
            self.assertEqual(a[k]["all"]["violations"], 0)


if __name__ == "__main__":
    unittest.main()
