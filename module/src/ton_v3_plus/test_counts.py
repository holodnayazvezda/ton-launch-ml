"""Production count projection agrees with a separate batch recurrence."""

import math
import unittest

import numpy as np

from . import arrivals_audit, arrivals_fit, arrivals_math, arrivals_view
from . import count_model as c
from . import count_view as v


class CountTests(unittest.TestCase):
    def test_constant_poisson(self):
        with self.assertRaises(ValueError):
            c.compile_counts({"rate": np.zeros((5, 3)), "beta": np.zeros((3, 3, 3))})
        for rate in (1e-10, 0.005, 0.2):
            params = {"rate": np.full((5, 3), rate), "beta": np.zeros((3, 3, 3))}
            data = arrivals_math.series([[], [(0, 1), (79, 2), (79, 2)]], 80)
            dist = c.distribution(c.compile_counts(params), data)
            expected = [
                math.exp(-160 * rate) * (160 * rate) ** j / math.factorial(j)
                for j in range(10)
            ]
            expected.append(max(0.0, 1 - math.fsum(expected)))
            np.testing.assert_allclose(dist, [expected] * 2, rtol=0, atol=1e-14)

    def test_process_all_rows(self):
        bundle = arrivals_view.load()
        tapes, _ = arrivals_fit.load()
        prefixes = [
            arrivals_audit.prefix_only(seq) for seq in tapes["recent"] + tapes["late"]
        ]
        prefix_counts = arrivals_math.series(prefixes, 80)
        law = c.distribution(
            c.compile_counts(arrivals_audit.weights()["params"]), prefix_counts
        )
        self.assertTrue(np.all(law >= 0))
        np.testing.assert_allclose(law.sum(axis=1), 1.0, rtol=0, atol=1e-12)
        q = np.array(
            [
                v.predict(bundle[3], seq, arrivals_view.probability(bundle, seq))
                for seq in prefixes
            ]
        )
        self.assertEqual(q.shape, (1453, 4))
        self.assertTrue(np.all(np.diff(q, axis=1) <= 0))
        np.testing.assert_allclose(
            q,
            np.stack([law[:, k:].sum(axis=1) for k in v.LEVELS], axis=1),
            rtol=0,
            atol=2e-13,
        )

    def test_boundaries_and_repeat_buys(self):
        self.assertEqual(
            c.hits(
                [[(84, 0), (85, 0), (85, 0), (110, 1), (190, 2), (244, 0), (245, 0)]]
            ).tolist(),
            [3],
        )
        b = arrivals_view.load()
        for seq in ([(-1, 0)], [(80, 0)], [(77, 0), (75, 1)], [(79, True)], [(79, 3)]):
            with self.assertRaises(ValueError):
                v.predict(b[3], seq, 1.0)
        with self.assertRaises(ValueError):
            v.predict(b[3], [], 1.0)
        with self.assertRaises(ValueError):
            c.distribution((None, None), np.zeros((1, 81, 3), int))

    def test_report_and_live_demo(self):
        from . import payoff_view

        report = v.report()
        self.assertEqual(
            [
                report["metrics"]["arms"]["process"]["levels"][str(k)]["hits"]
                for k in v.LEVELS
            ],
            [26, 14, 9, 5],
        )
        seen = 0
        for row in payoff_view.demo():
            if row["reason"] is not None:
                self.assertIsNone(row["demand"])
                continue
            seen += 1
            q = row["demand"]
            p = q["process_probability"]
            self.assertTrue(0 <= p <= 1)
            for k in v.LEVELS:
                value = q["process_at_least_" + str(k)]
                self.assertTrue(0 <= value <= p)
                p = value
        self.assertGreater(seen, 0)


if __name__ == "__main__":
    unittest.main()
