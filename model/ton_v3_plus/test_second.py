"""Portable invariants for the independent age-80 readout."""

import contextlib
import io
import unittest
from unittest.mock import patch

from tonml.core import read

from . import cli, second, second_view


class Second(unittest.TestCase):
    def setUp(self):
        pin = second_view.verify()["examples"]
        self.row = read(second.T / "examples.json", pin)[1]
        self.params = second.weights()

    def test_examples(self):
        rows = second_view.demo()
        self.assertTrue(
            all(not r["execution_allowed"] and not r["trading_signal"] for r in rows)
        )
        self.assertTrue(all(r["clock"] == [80, 85, 245] for r in rows))
        self.assertIsNone(rows[2]["probabilities"])
        self.assertEqual(rows[1]["stake_nanoton"], 10**9)
        self.assertGreater(
            rows[1]["probabilities"]["positive"], rows[0]["probabilities"]["positive"]
        )

    def test_sliced_timestamp(self):
        q = self.row
        q["events"][0].update(
            age_seconds=80, event_utc=q["launch"]["activation_utc"] + 80
        )
        with self.assertRaises((ValueError, RuntimeError)):
            second.score(self.params, q["launch"], q["events"])

    def test_foreign_token(self):
        self.row["events"][0]["account"] = "bogus"
        with self.assertRaises((ValueError, RuntimeError)):
            second.score(self.params, self.row["launch"], self.row["events"])

    def test_does_not_read_labels(self):
        q = self.row
        original = second.score(self.params, q["launch"], q["events"])
        q["launch"]["outcome"] = "unknown"
        q["events"][0]["time_later"] = 123456
        self.assertEqual(original, second.score(self.params, q["launch"], q["events"]))

    def test_late_answer_has_no_probability(self):
        reading = (self.row["launch"], self.row["events"], {})
        s = object.__new__(second.Session)
        s.adapter = None
        s.params = self.params
        with (
            patch.object(second, "ingest", return_value=reading),
            patch.object(
                second.time, "perf_counter_ns", side_effect=[0, second.LIMIT + 1]
            ),
        ):
            r = s.one("a", "b")
        self.assertTrue(r["over_budget"])
        self.assertIsNone(r["probabilities"])
        self.assertEqual(r["reason"], "local_timeout")

    def test_frozen_evidence(self):
        q = second_view.summary()
        self.assertFalse(q["execution_allowed"])
        self.assertEqual(q["audit"]["pairs"], 660)
        self.assertEqual(q["results"]["clocks"]["245"]["counts"]["attempts"], 606)
        self.assertIn("5.79%", "\n".join(second_view.describe(q)))
        self.assertEqual(q["results"]["clocks"]["1799"]["counts"]["unknown"], 97)

    def test_option_restrictions(self):
        for args in (
            ["--explain"],
            ["--case", "1"],
            ["--recorded"],
            ["--files", "a", "b", "--files", "c", "d"],
            ["--observe", "tmp"],
            ["--validate"],
        ):
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli.parse(["--second", *args])


if __name__ == "__main__":
    unittest.main()
