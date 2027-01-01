"""Mock the public transport. No socket, independent of any running observation."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from tonml.core import digest, encode, read

from . import cli, engine, observer, paired, portable
from .sources import HOME

w = observer.w
NS = w.NS
T0 = 1798772385


class ReplayClock:
    def __init__(self, status=200):
        self.t = T0 * NS
        self.status = status
        self.asked = []
        paths = HOME / "onair/trial01/pages"
        self.factory = (paths / "000097.bin").read_bytes()
        self.page = (paths / "000101.bin").read_bytes()

    def stamp(self):
        self.t += 50_000_000
        return {"utc_ns": self.t, "mono_ns": self.t - (T0 - 1000) * NS}

    def request(self, url, budget):
        self.asked.append((url, budget))
        q = parse_qs(urlsplit(url).query)
        a = q["account"][0]
        lo = int(q["start_utime"][0])
        hi = int(q["end_utime"][0])
        late = a != w.feed.FACTORY and hi == T0 + 79
        code = self.status if late else 200
        raw = self.page
        if a == w.feed.FACTORY:
            raw = (
                self.factory
                if lo <= T0 <= hi
                else gzip.compress(encode({"transactions": []}))
            )
        if code != 200:
            raw = b""
        return {
            "get_started": self.stamp(),
            "status": code,
            "encoding": "gzip",
            "wire_error": None if code == 200 else "http_status",
            "wire_finished": self.stamp(),
        }, raw


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.primary = engine.load()
        cls.later = paired.Evaluator()
        # Synthetic clock/fixture only. Trial 01 precedes both later fits. Empty
        # age-15 suffix reused to exercise the parser, never as an age-80 observation.
        cls.later.forest = (cls.later.forest[0], 0, cls.later.forest[2])
        cls.later.grid = (cls.later.grid[0], 0)

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        old = os.umask(0o077)
        self.addCleanup(os.umask, old)
        self.root = (
            Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve() / "trial"
        )
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch("socket.socket.connect", side_effect=AssertionError))
        stack.enter_context(patch.object(engine, "load", return_value=self.primary))
        stack.enter_context(patch.object(portable, "load", return_value=self.primary))
        stack.enter_context(patch.object(paired, "Evaluator", return_value=self.later))
        stack.enter_context(
            patch.object(
                w.io, "exclusive_reader", return_value=contextlib.nullcontext()
            )
        )
        stack.enter_context(patch.object(paired.time, "sleep", return_value=None))

    def capture(self, status=200):
        mock = ReplayClock(status)
        with (
            patch.object(w, "stamp", side_effect=mock.stamp),
            patch.object(w.io, "http_transport", return_value=mock.request),
        ):
            result = paired.observe(self.root, 94)
        self.assertEqual(paired.verify(self.root), result)
        self.assertEqual(observer.verify(self.root)["summary"], result["summary"])
        self.assertEqual(
            len(mock.asked),
            result["summary"]["requests"] + result["age80"]["summary"]["requests"],
        )
        return result

    def test_from_recorded_pages(self):
        obs = self.capture()
        self.assertEqual(obs["summary"]["two_consistent_by_20"], 1)
        extra = obs["age80"]["summary"]
        self.assertEqual(extra["two_by_85_complete"], 1)
        self.assertEqual(extra["two_with_forecast"], 1)
        self.assertEqual(extra["paired_inputs_matched"], 1)
        self.assertFalse(extra["errors"])
        item = next(iter(extra["scores"].values()))
        self.assertEqual(item["cross"], "matched")
        log = self.root / paired.SUB / "requests.jsonl"
        rows = list(map(json.loads, log.read_bytes().splitlines()))
        i = int(Path(item["file"]).stem) - 1
        self.assertEqual(item["ack"], rows[i]["score"]["after80_ms"])
        # Even a rewritten sidecar digest may not hide an unscheduled request.
        rows[0]["after_primary"] = 0
        log.write_bytes(b"".join(encode(r) for r in rows))
        target = self.root / paired.SUB / "summary.json"
        summary = read(target)
        summary["ledger"] = digest(log)
        target.write_bytes(encode(summary))
        with self.assertRaises((ValueError, KeyError)):
            paired.verify(self.root)

    def test_denial_stops_both(self):
        q = self.capture(403)
        self.assertEqual(q["reason"], "access_denied")
        self.assertEqual(q["age80"]["summary"]["errors"], {"transport": 1})
        self.assertFalse(q["age80"]["summary"]["two_by_85"])

    def test_transient(self):
        q = self.capture(429)
        self.assertEqual(q["reason"], "finished")
        self.assertEqual(q["age80"]["summary"]["errors"], {"transport": 1})
        ledger = read(self.root / paired.SUB / "requests.jsonl")
        with (self.root / "requests.jsonl").open("rb") as f:
            following = list(map(json.loads, f))[ledger["after_primary"] :]
        self.assertFalse(
            any(
                w.mono(r["asked"]) < w.mono(ledger["received"]) + 15 * NS
                for r in following
            )
        )

    def test_different_output_same_chain(self):
        original = self.later.evaluate

        def changed(*args):
            q = original(*args)
            if args[0][1].stem == "000002":
                q["grid"]["reason"] = "different"
            return q

        with patch.object(self.later, "evaluate", side_effect=changed):
            x = self.capture()["age80"]["summary"]
        self.assertEqual(x["changed"], 1)
        a = next(iter(x["scores"].values()))
        self.assertFalse(
            a["first"] or a["confirmed"] or a["eligible"] or a["file"] or a["ack"]
        )

    def test_earlier_chain_must_match(self):
        original = self.later.evaluate

        def mismatch(*args):
            row = original(*args)
            row["input15"][1] = "0" * 64
            return row

        with patch.object(self.later, "evaluate", side_effect=mismatch):
            q = self.capture()["age80"]["summary"]
        self.assertEqual(
            next(iter(q["scores"].values()))["reason"], "cross_prefix_changed"
        )
        self.assertEqual(q["two_by_85"], 0)

    def test_clocks_and_timeout(self):
        def stamp(ns):
            return {"utc_ns": T0 * NS + ns, "mono_ns": NS + ns}

        self.assertTrue(
            paired.clock(
                T0, stamp(0), stamp(80 * NS), stamp(85 * NS - 1), (T0 + 100) * NS
            )["timely"]
        )
        self.assertFalse(
            paired.clock(
                T0, stamp(0), stamp(80 * NS - 1), stamp(84 * NS), (T0 + 100) * NS
            )["timely"]
        )
        self.assertFalse(
            paired.clock(T0, stamp(0), stamp(80 * NS), stamp(85 * NS), (T0 + 100) * NS)[
                "timely"
            ]
        )
        row = paired.timed(
            {"grid": {"ok": True}, "distribution": {"ok": True}}, 40_000_001
        )
        self.assertIsNone(row["grid"]["by_nanoton"])
        self.assertIsNone(row["distribution"]["by_nanoton"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.parse(["--dual", "--report"])


if __name__ == "__main__":
    unittest.main()
