"""The offline console must never turn a stale or lone reading into a forecast."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from tonml.core import read

from . import cli, observer, review
from .sources import HOME


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = HOME / "onair/trial01"
        cls.verified = observer.verify(cls.root)
        cls.token, cls.item = next(iter(cls.verified["summary"]["scores"].items()))
        cls.file = cls.item["confirmed_ontime_file"]
        cls.t0 = cls.item["t0"]

    def test_receipt_not_latest(self):
        q = review.summarize(self.root, self.verified)
        self.assertFalse(q["dual"] or q["execution_allowed"] or q["realized_outcomes"])
        self.assertEqual(q["activations"], 1)
        self.assertEqual(q["policy_counts"]["skip"], 1)
        launch = q["launches"][0]
        self.assertIsNone(launch["age80"])
        item = launch["age15"]
        self.assertEqual(item["file"], self.file)
        self.assertNotEqual(item["file"], self.item["first_ontime_file"])
        self.assertLess(item["ack_age_ms"], 20000)
        raw = read(self.root / "scores" / self.file)["v3_plus"]
        self.assertEqual(item["policy"], raw["policy"])
        self.assertEqual(len(item["by_nanoton"]), 4)
        for k, v in item["by_nanoton"].items():
            before = raw["by_nanoton"][k]
            self.assertEqual(v["miss"], before["p_nominal_miss"])
            self.assertEqual(
                v["positive"],
                before["p_stressed_positive"]
                if before["marginals_consistent"]
                else None,
            )
        self.assertIn("пропустить", "\n".join(review.describe(q)))
        self.assertNotIn("NaN", json.dumps(q, allow_nan=False))

    def test_no_display_after_conflict_or_single_read(self):
        for key, value in (("confirmed_in_time", False), ("had_conflict", True)):
            q = copy.deepcopy(self.verified)
            q["summary"]["scores"][self.token][key] = value
            result = review.summarize(self.root, q)
            self.assertEqual(result["policy_counts"]["unavailable"], 1)
            self.assertIsNone(result["launches"][0]["age15"]["by_nanoton"])
            self.assertNotIn("0.1 ", "\n".join(review.describe(result)))

    def test_empty_and_unscored_sessions(self):
        q = copy.deepcopy(self.verified)
        q["summary"]["scores"].clear()
        for n in (0, 2):
            q["summary"]["activations"] = n
            result = review.summarize(self.root, q)
            self.assertEqual(result["without_score_record"], n)
            self.assertEqual(result["policy_counts"]["unavailable"], n)
            self.assertFalse(result["launches"])
            self.assertNotIn("  TON", "\n".join(review.describe(result)))

    def test_filename_and_clock(self):
        index = review._receipts(self.root, self.verified)
        path, receipt = index[self.file]
        for field in ("clocks_ok", "timely"):
            bad = {self.file: (path, {**receipt, field: False})}
            with self.assertRaises(ValueError):
                review._early(bad, self.item, self.token, self.t0)
        for name in ("../open.json", self.item["first_ontime_file"]):
            with self.assertRaises(ValueError):
                review._early(
                    index,
                    {**self.item, "confirmed_ontime_file": name},
                    self.token,
                    self.t0,
                )
        with self.assertRaises(ValueError):
            review._early(index, self.item, self.token, self.t0 + 1)
        with self.assertRaises(ValueError):
            review._early(index, self.item, "wrong", self.t0)

    def test_last_nanosecond(self):
        path, proof = review._receipts(self.root, self.verified)[self.file]
        cutoff = (self.t0 + 20) * observer.NS
        index = {self.file: (path, {**proof, "finished_ns": cutoff - 1})}
        item = review._early(index, self.item, self.token, self.t0)
        self.assertEqual(item["ack_age_ns"], 20_000_000_000 - 1)
        self.assertLess(item["ack_age_ms"], 20_000)
        index[self.file][1]["finished_ns"] += 1
        with self.assertRaises(ValueError):
            review._early(index, self.item, self.token, self.t0)

    def test_post_replay_tamper(self):
        index = review._receipts(self.root, self.verified)
        _, receipt = index[self.file]
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "score.json"
            fake.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                review._early(
                    {self.file: (fake, receipt)}, self.item, self.token, self.t0
                )
        with self.assertRaises(ValueError):
            review._receipts(self.root, {"ledger": "bad"})

    def test_late_gates(self):
        state = {
            "conflict": False,
            "confirmed": "000002.json",
            "cross": "matched",
            "full_opportunity": True,
        }
        for change, why in [
            ({"conflict": True}, "conflict"),
            ({"confirmed": None}, "unconfirmed"),
            ({"cross": "not_available"}, "unmatched"),
            ({"confirmed": None, "full_opportunity": False}, "window_incomplete"),
        ]:
            item = review._late({}, {**state, **change}, self.token, self.t0)
            self.assertIsNone(item["by_nanoton"])
            self.assertEqual(item["reason"], why)

    def test_flags(self):
        option = ["--replay", "session", "--explain", "--json"]
        self.assertTrue(cli.parse(option).explain)
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (
                "--dual",
                "--grid",
                "--cash",
                "--joint",
                "--second",
                "--distribution",
            ):
                with self.assertRaises(SystemExit):
                    cli.parse([*option, bad])


if __name__ == "__main__":
    unittest.main()
