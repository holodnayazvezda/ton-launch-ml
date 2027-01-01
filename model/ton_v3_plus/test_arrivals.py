"""Count-based forecasts honor one-second causality and the five-second observation gap."""

import math
import unittest

import numpy as np

from . import arrivals_math as a


class ArrivalTests(unittest.TestCase):
    def model(self):
        return {"rate": np.full((5, 3), 0.002), "beta": np.zeros((3, 3, 3))}

    def test_runtime_matches_all_1453_event_histories(self):
        from . import arrivals_audit, arrivals_fit, arrivals_view

        kernel = arrivals_view.load()
        tapes, _ = arrivals_fit.load()
        prefixes = [
            arrivals_audit.prefix_only(seq) for seq in tapes["recent"] + tapes["late"]
        ]
        self.assertEqual(len(prefixes), 1453)
        reference = a.predict(
            a.compile_kernel(arrivals_audit.weights()["params"]), a.series(prefixes, 80)
        )
        got = [arrivals_view.probability(kernel, seq) for seq in prefixes]
        np.testing.assert_allclose(reference, got, rtol=0, atol=2e-14)
        with self.assertRaises(ValueError):
            arrivals_view.probability(kernel, [(80, 1)])

    def test_constant_rate(self):
        compiled = a.compile_kernel(self.model())
        counts = a.series([[], [[0, 0], [79, 2], [79, 1]]], 80)
        y = a.predict(compiled, counts)
        self.assertAlmostEqual(y[0], 1 - math.exp(-0.002 * 160))
        self.assertEqual(y[0], y[1])

    def test_one_lag(self):
        k = np.zeros((5, 3, 3))
        k[0, 2, 0] = 0.7
        out = a.response(k, 5, 3)
        self.assertEqual(out[1, 2], 0.0)
        self.assertAlmostEqual(out[2, 2], 1 - math.exp(-0.7))
        self.assertAlmostEqual(out[3, 2], out[2, 2])
        self.assertEqual(out[4, 2], 0.0)
        self.assertEqual(out[3, 0], 1.0)

    def test_all_future_children(self):
        k = np.zeros((5, 3, 3))
        k[0, 0, 0] = 0.4
        v = a.response(k, 4, 3)
        b = 1.0
        for n in (3, 2, 1, 0):
            self.assertAlmostEqual(v[n, 0], b)
            b = -math.expm1(-0.4 * b)

    def test_count_collisions(self):
        m = self.model()
        m["beta"][1, 1, 0] = 0.3
        base, effect = a.compile_kernel(m)
        counts = a.series([[[79, 1], [79, 1]]], 80)
        self.assertEqual(counts[0, 79, 1], 2)
        self.assertAlmostEqual(
            a.predict((base, effect), counts)[0], -math.expm1(-base - 2 * effect[79, 1])
        )
        self.assertEqual(effect[79, 0], 0.0)

    def test_invalid_prefix(self):
        for tape in ([[80, 0]], [[1, 1], [0, 2]], [[1, 3]], [[0, -1]], [[2.5, 2]]):
            with self.assertRaises((ValueError, RuntimeError)):
                a.series([tape], 80)
        with self.assertRaises((ValueError, RuntimeError)):
            a.predict(a.compile_kernel(self.model()), a.series([[]], 245))


if __name__ == "__main__":
    unittest.main()
