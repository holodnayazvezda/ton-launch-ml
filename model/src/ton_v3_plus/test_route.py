"""Age-80 reserve path is an optional prediction, separate from cash and policy."""

import unittest
from unittest.mock import patch

import numpy as np

from . import arrivals_view, cash_curve, distribution, local_api, partition, payoff_view
from . import route_audit as audit
from . import route_core as core
from . import route_view as view


class PathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op, cls.ns = view.load()
        cls.bundle = payoff_view.load()
        cls.forest = cls.bundle[0][0]
        cls.x, cls.tape, *_ = audit.history()

    def test_stake_transfer(self):
        self.assertEqual(list(map(len, self.op["classes"])), [631, 70, 2, 105, 39])
        self.assertEqual(
            sorted(i for group in self.op["classes"] for i in group), list(range(847))
        )
        for j, k in enumerate((6, 26, 28, 28)):
            self.assertEqual(self.op["conversion"][j], [0.5 / 807, (k + 0.5) / 42])

    def test_activity_partition_and_no_lookahead(self):
        external, creator = audit.fit.flags(
            [[(85, 1), (245, 0)], [(85, 1), (244, 0)], [(84, 0)], [(244, 2)]]
        )
        self.assertEqual(external.tolist(), [False, True, False, False])
        self.assertEqual(creator.tolist(), [True, False, False, False])
        for bad in ([(80, 0)], [(90, 2)], [(1, 0), (0, 1)], [(1, 3)], [(3, False)]):
            with self.assertRaises(ValueError):
                core.intensity(self.op, bad)

    def test_forecast_sufficient(self):
        q = core.infer(self.op, [1 / 847] * 847, [])
        actual = q["external"] * 39 / 144 + q["creator_only"] * 2 / 72
        self.assertAlmostEqual(q["p_sufficient_1ton"], actual)
        self.assertAlmostEqual(
            q["by_nanoton"]["1000000000"], (1 - actual) * 0.5 / 807 + actual * 28.5 / 42
        )
        with self.assertRaises(ValueError):
            core.infer(self.op, [0.0] * 847, [])

    def test_reconstruct_matrix(self):
        compiled = arrivals_view.load()
        data = []
        for x, tape in zip(self.x, self.tape, strict=True):
            result = core.infer(self.op, distribution.weights(self.forest, x), tape)
            e = arrivals_view.probability(compiled, tape)
            self.assertAlmostEqual(result["external"], e, places=12)
            self.assertLessEqual(
                result["p_sufficient_1ton"], result["external"] + result["creator_only"]
            )
            data.append([result["by_nanoton"][str(size)] for size in partition.SIZES])
        other = audit.predictions(self.op, self.bundle, self.x, self.tape)
        np.testing.assert_allclose(
            np.asarray(data), other[:, :, 7], rtol=0, atol=1.0e-13
        )
        self.assertAlmostEqual(sum(p[2] for p in data), 16.10197556069169, places=10)

    def test_report_and_empty(self):
        q = view.report()
        self.assertEqual(q["sufficient_observed"], 15)
        self.assertEqual(q["metrics"]["by_nanoton"]["1000000000"]["positive"], 12)
        self.assertFalse(q["execution_allowed"] or q["promotion"])
        empty = audit.evaluate({"op": self.op}, [], [], [], [], None)
        self.assertEqual(empty, {"n": 0, "by_nanoton": {}})
        one = audit.summarize(
            np.full((1, 9), 0.5),
            [0.9] * 9,
            np.array([0.0]),
            np.array([-(1 + cash_curve.COST / 1e9)]),
            np.array([True]),
            np.array([False]),
            [["day", 1]],
            None,
        )
        self.assertEqual(one["writeoff"], 1)
        self.assertIsNone(one["arms"]["route"]["ap"])
        self.assertEqual(one["arms"]["route"]["unknown_delta_range"], [0.0, 0.0])

    def test_cli_and_api(self):
        for row in payoff_view.demo():
            q = local_api._late(row)
            self.assertFalse(q.execution_allowed or q.trading_signal)
            if q.reason:
                self.assertIsNone(q.route)
                self.assertIsNone(row["route"])
                continue
            self.assertFalse(q.route.weights_precede_launch)
            self.assertFalse(row["route"]["used_in_policy"])
            self.assertAlmostEqual(q.route.external, q.demand.process_probability)
            for item in q.profiles:
                k = str(item.stake_nanoton)
                self.assertEqual(
                    item.p_positive_via_reserve, row["route"]["by_nanoton"][k]
                )
                self.assertEqual(item.p_positive, row["by_nanoton"][k]["positive"])

    def test_deadline_hides_path(self):
        sample = {
            "demand": {"probability": 0.1},
            "route": {"external": 0.1},
            "payoff": {},
            "by_nanoton": {},
        }
        s = object.__new__(view.Session)
        s.adapter = s.bundle = s.flow = s.arrivals = s.route = None
        with (
            patch.object(view.second, "ingest", return_value=(None, None, None)),
            patch.object(view, "evaluate", return_value=sample),
            patch.object(view.time, "perf_counter_ns", side_effect=[0, 40_000_001]),
        ):
            result = s.one(None, None)
        self.assertEqual(result["reason"], "local_timeout")
        self.assertTrue(
            all(result[k] is None for k in ("route", "demand", "payoff", "by_nanoton"))
        )


if __name__ == "__main__":
    unittest.main()
