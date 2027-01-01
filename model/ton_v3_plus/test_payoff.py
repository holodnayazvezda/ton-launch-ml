"""The exact event probabilities shown by grid must agree with the ROI calculation."""

import contextlib
import io
import json
import math
import unittest
from unittest.mock import patch

from tonml.core import read

from . import cli, distribution, partition, payoff, payoff_view, second, second_view


class PayoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = payoff_view.load()
        cls.model = cls.bundle[0][0]
        cls.sample = read(second.T / "examples.json", second_view.verify()["examples"])[
            1
        ]
        cls.x = [0.1, 0.1, 1, 0, 0, 0.4, 0.3, 5]
        cls.w = distribution.weights(cls.model, cls.x)

    def test_six_marginals(self):
        for j, k in enumerate(partition.SIZES):
            q = partition.view(self.bundle[1][0], self.x)[str(k)]
            w = payoff.tilted(self.model, self.w, j, q)
            self.assertAlmostEqual(math.fsum(w), 1.0, places=14)
            for bit, field in enumerate(partition.FIELDS):
                mass = math.fsum(
                    a
                    for s, a in zip(self.model["states"], w, strict=True)
                    if s[j][1] & (1 << bit)
                )
                self.assertAlmostEqual(mass, q[field], places=13)
            item = payoff.estimate(self.model, self.w, j, q)
            mean = (
                math.fsum(
                    s[j][0] * a for s, a in zip(self.model["states"], w, strict=True)
                )
                / k
            )
            self.assertAlmostEqual(mean, item["mean"], places=13)
            p = q["positive"]
            win, cost = item["given_win"], item["given_nonwin_cost"]
            if p and p < 1:
                self.assertAlmostEqual(p * win - (1 - p) * cost, mean, places=13)
                threshold = item["break_even_probability_at_same_severities"]
                self.assertAlmostEqual(threshold * win - (1 - threshold) * cost, 0)

    def test_zero_and_absent_support(self):
        q = dict.fromkeys(partition.FIELDS, 0.0)
        q["loss20"] = q["unresolved"] = 1.0
        result = payoff.estimate(self.model, self.w, 2, q)
        self.assertAlmostEqual(result["mean"], -1.016967256)
        self.assertIsNone(result["given_win"])
        self.assertIsNone(result["break_even_probability_at_same_severities"])
        self.assertIsNone(result["sensitivity_excluding_unknown"])
        with self.assertRaises(ValueError):
            payoff.tilted({"states": [[[0, 0]]]}, [1.0], 0, q)
        with self.assertRaises(ValueError):
            payoff.tilted(self.model, self.w, 0, {**q, "miss": 0.5})

    def test_display_consistency(self):
        for opt in ([], ["--report"]):
            args = cli.parse(["--grid", "--explain", "--json", *opt])
            f = io.StringIO()
            with contextlib.redirect_stdout(f):
                if opt:
                    cli.grid_report(True, with_payoff=True)
                else:
                    payoff_view.run(args, cli.output)
            doc = json.loads(f.getvalue())
            if opt:
                self.assertEqual(doc["payoff"]["results"]["n"], 606)
                continue
            self.assertFalse(doc["execution_allowed"])
            self.assertIsNone(doc["rows"][-1]["payoff"])
            for row in doc["rows"][:2]:
                for k, item in row["payoff"].items():
                    self.assertFalse(item["execution_allowed"])
                    self.assertEqual(
                        item["profit_probability"], row["by_nanoton"][k]["positive"]
                    )

    def test_expired_input_hides_both_predictions(self):
        session = object.__new__(payoff.Session)
        session.bundle = self.bundle
        session.adapter = None
        with (
            patch.object(
                second,
                "ingest",
                return_value=(self.sample["launch"], self.sample["events"], {}),
            ),
            patch.object(payoff.time, "perf_counter_ns", side_effect=[0, 40_000_001]),
        ):
            r = session.one("a", "b")
        self.assertEqual(r["reason"], "local_timeout")
        self.assertIsNone(r["by_nanoton"])
        self.assertIsNone(r["payoff"])


if __name__ == "__main__":
    unittest.main()
