"""The age-15 research head cannot use any of the later tape."""

import math
import unittest

import numpy as np

from . import first_flow as s
from . import first_flow_check as audit


class FirstFlowTests(unittest.TestCase):
    def test_poisson_each_type(self):
        rates = np.array([0.001, 0.002, 0.003])
        m = {"beta": np.zeros((3, 3, 3)), "rate": np.tile(rates, (5, 1))}
        out = s.inputs(m, [[], [(0, 0), (8, 1), (14, 2)]])
        for i, k in enumerate(rates):
            self.assertAlmostEqual(out[0, i], 1 - math.exp(-60 * k))
            self.assertEqual(out[0, i], out[1, i])

    def test_no_future_influence(self):
        m = audit.weights()["model"]["recent"]
        seq = [(0, 0), (11, 2), (14, 1)]
        q = s.prefixes([seq, seq + [(15, 1), (20, 2), (79, 0)]])
        self.assertEqual(q[0], q[1])
        a = s.inputs(m, q)
        np.testing.assert_array_equal(a[0], a[1])
        for invalid in ([(-1, 0)], [(15, 0)], [(1, 0), (0, 1)], [(0, 3)]):
            with self.assertRaises(ValueError):
                s.inputs(m, [invalid])

    def test_empty_and_no_events(self):
        model = audit.weights()["model"]
        p = s.external(model, [], [])
        self.assertTrue(all(v.size == 0 for v in p.values()))
        self.assertEqual(audit.assess([], p, model["threshold"]), {"n": 0})
        r = {"x": [0.0] * 17, "f": {}, "y": {"buy": 0}, "day": "day1", "g": 1}
        out = audit.assess([r], s.external(model, [r], [[]]), model["threshold"])
        self.assertEqual(out["hits"], 0)
        self.assertIsNone(out["models"]["half"]["ap"])
        self.assertIsNone(out["models"]["half"]["paired"]["ci95"])


if __name__ == "__main__":
    unittest.main()
