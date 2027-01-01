"""Stake-specific transfer keeps timing, the 1 TON anchor and grid intact."""

from __future__ import annotations

import gzip
import json
import unittest
from copy import deepcopy

from tonml.core import read

from . import (
    distribution,
    grid,
    local_api,
    partition,
    payoff_view,
    route_audit,
    route_view,
    size_audit,
    size_math,
    size_view,
)


class SizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op, cls.when = route_view.load()
        cls.ratios, cls.frozen = size_view.load(route_view.PIN)
        rows = json.loads(
            gzip.decompress((size_view.OUT / "history.json.gz").read_bytes())
        )
        cls.state = grid.hurdle.Snapshot(**rows["states"][0])
        x, seen, *_ = route_audit.history()
        cls.seen = seen[0]
        cls.weights = distribution.weights(payoff_view.load()[0][0], x[0])
        cls.depth = size_math.levels(cls.state)

    def test_identity_credit_and_role(self):
        q = size_math.solve(self.op, self.ratios, self.depth, self.weights, self.seen)
        ref = q["1000000000"]
        self.assertEqual(ref["p_positive"], ref["parent_positive"])
        self.assertEqual(ref["p_flow"], ref["parent_flow"])
        self.assertLess(self.when, self.frozen)
        for k, r in q.items():
            raw = grid.cost(self.state, int(k))["break_even_nt"]
            self.assertEqual(raw * 100 // 103, r["required_credit_nt"])
            self.assertLess((raw - 1) * 100 // 103, r["required_credit_nt"])
        # Equal break-even requirements must have the same adjusted score.
        same = size_math.solve(
            self.op, self.ratios, [self.depth[2]] * 4, self.weights, self.seen
        )
        for item in same.values():
            self.assertAlmostEqual(item["p_positive"], ref["p_positive"], places=13)

    def test_eligible_size_order_and_monotonicity(self):
        q = size_math.solve(
            self.op, self.ratios, [5, 10, 20, 25], self.weights, self.seen
        )
        by_value = [q[str(s)]["p_flow"] for s in partition.SIZES]
        self.assertEqual(by_value, sorted(by_value, reverse=True))
        self.assertTrue(all(0 <= v <= 1 for v in by_value))

    def test_unsupported(self):
        q = size_math.solve(
            self.op, self.ratios, [None, *self.depth[1:]], self.weights, self.seen
        )
        self.assertFalse(q["100000000"]["supported"])
        self.assertEqual(
            q["100000000"]["p_positive"], q["100000000"]["parent_positive"]
        )
        g = {
            str(s): {
                "single_buy_scenario": None,
                "miss": 0.2,
                "loss20": 0.03,
                "nominal20": 0.01,
            }
            for s in partition.SIZES
        }
        q = size_view.attach(
            route_view.PIN, self.op, self.weights, self.seen, g, self.frozen // 10**9
        )
        self.assertFalse(q["weights_precede_launch"])
        self.assertTrue(
            all(
                not r["supported"] and r["p_positive"] is None and r["p_flow"] is None
                for r in q["by_nanoton"].values()
            )
        )
        self.assertIsNone(local_api._size_sensitivity({"size_sensitivity": q}, 10**9))

    def test_late_event_or_different_identifiers(self):
        with self.assertRaises(ValueError):
            size_math.solve(
                self.op, self.ratios, self.depth, self.weights, [*self.seen, (80, 1)]
            )
        with self.assertRaises(ValueError):
            size_math.solve(
                self.op, self.ratios[:-1], self.depth, self.weights, self.seen
            )
        with self.assertRaises(ValueError):
            size_view.load("0" * 64)

    def test_separate_probability_and_missing_size(self):
        demo = next(q for q in payoff_view.demo() if not q["reason"])
        g = demo["by_nanoton"]
        baseline = deepcopy(g)
        route = demo["route"]
        size = route["size_sensitivity"]
        self.assertFalse(size["weights_precede_launch"])
        self.assertFalse(size["used_in_policy"] or size["execution_allowed"])
        for k, r in size["by_nanoton"].items():
            actual = local_api._late_profile(demo, int(k))
            self.assertEqual(actual.p_positive, g[k]["positive"])
            self.assertEqual(actual.p_positive_via_reserve, route["by_nanoton"][k])
            self.assertEqual(actual.size_sensitivity.p_positive, r["p_positive"])
            self.assertEqual(r["parent_positive"], route["by_nanoton"][k])
        self.assertEqual(g, baseline)
        q = deepcopy(size)
        q["by_nanoton"]["100000000"]["compatible_with_grid"] = False
        self.assertIn("Прочерк", " ".join(size_view.describe(q)))
        self.assertNotEqual(q, size)

    def test_locked_sample_including_losses(self):
        q = size_view.report()
        ref = read(route_view.OUT / "report.json", route_view.REPORT)
        self.assertEqual(q["metrics"]["pairs_1_2"]["different_probability"], 606)
        self.assertEqual(q["metrics"]["pairs_1_2"]["different_result"], 1)
        for k, item in q["metrics"]["by_nanoton"].items():
            self.assertEqual(item["supported"], 606)
            base = ref["metrics"]["by_nanoton"][k]
            self.assertEqual(item["positive"], base["positive"])
            self.assertAlmostEqual(
                item["route"]["brier"], base["arms"]["route"]["brier"], places=11
            )
        primary = q["metrics"]["primary"]
        self.assertLess(primary["difference"], 0.0)
        self.assertGreater(primary["remove_best_ten"], 0.0)
        self.assertGreater(primary["issuer_interval"][1], 0.0)
        self.assertEqual(size_audit.compare([], [], [], None, [])["n"], 0)
        empty = size_audit.score(self.op, self.ratios, [], [], [])
        self.assertEqual(empty, [])
