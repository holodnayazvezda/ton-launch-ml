"""Clock, replay and transport regression tests for the offline observer."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ton_watch_protocol as w
from ton_v2 import journal, market, release
from tonml.core import digest, encode, read

from . import observer as obs
from . import portable

NS = w.NS


def shift(clock, delta):
    return {k: clock[k] + delta for k in ("utc_ns", "mono_ns")}


class Fixture:
    def __init__(self, model):
        self._model = model
        self.duration = 1_000_000

    def __call__(self, readings):
        return portable.timeout(journal.attach(self._model(readings), self.duration))


def cfg_for(opening, end, model):
    return {
        "schema": obs.SCHEMA,
        "start": opening,
        "end_ns": end,
        "revision": model._model.stamp,
        "observer": digest(obs.__file__),
        "dependency": w.version(),
        **obs.SAFE,
    }


def setup(root, cfg, model):
    (root / "pages").mkdir()
    (root / "scores").mkdir()
    (root / "open.json").write_bytes(encode(cfg))
    return obs.Trial(root, cfg, model)


def finish(trial, finished, reason):
    root = trial.root
    result = {
        "open": digest(root / "open.json"),
        "ledger": digest(root / "requests.jsonl"),
        "finished": finished,
        "reason": reason,
        "summary": trial.report(finished),
        **obs.SAFE,
    }
    (root / "summary.json").write_bytes(encode(result, pretty=True))
    return result


class LocalTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(
            patch.object(w.io, "http_transport", side_effect=AssertionError)
        )
        stack.enter_context(patch("socket.socket.connect", side_effect=AssertionError))

    def verify(self, model):
        with patch.object(portable, "load", return_value=model):
            return obs.verify(self.root)


class InMemory:
    stamp = "qa-fixture-synthetic"
    t0 = 1_798_630_940
    token = "0:" + "A" * 64
    conflict = False
    precedes = True

    def __call__(self, readings):
        state = "observed" if len(readings) == 1 else "consistent"
        if self.conflict:
            state = "conflict"
        panel = {
            "execution_allowed": False,
            "policy": {"state": "watch" if not self.conflict else "abstain"},
            "weights_precede_launch": self.precedes,
        }
        return {
            "t0": self.t0,
            "status": state,
            "token_sha256": market.token(self.token),
            "v2": {**panel, "sha256": release.BUNDLE},
            "v3": panel,
            "v3_plus": panel,
            "matched_expected_sha256": True,
            "execution_allowed": False,
        }


class SyntheticTests(LocalTests):
    def setUp(self):
        super().setUp()
        self.stub = InMemory()
        self.model = Fixture(self.stub)
        self.opening = {"mono_ns": 10 * NS, "utc_ns": self.stub.t0 * NS}
        self.cfg = cfg_for(self.opening, w.utc(self.opening) + 60 * NS, self.model)
        self.trial = setup(self.root, self.cfg, self.model)
        self.trial.factory[self.stub.token] = (self.root / "dummy", "unused")

    def invoke(self, off, ack_ns, duration=1_000_000):
        self.model.duration = duration
        asked = shift(self.opening, off * NS)
        received = shift(asked, 50_000_000)
        ack = shift(self.opening, ack_ns)
        entry = {
            "n": off,
            "asked": asked,
            "received": received,
            "job": {"offset": off},
            "sha": "unused",
        }
        q = {"t0": self.stub.t0, "jetton": self.stub.token}
        with patch.object(w, "stamp", return_value=ack):
            self.trial.predict(entry, q)
        return entry

    def report(self):
        return self.trial.report(shift(self.opening, 60 * NS))

    def test_before_release_rejected_without_file(self):
        self.stub.precedes = False
        entry = self.invoke(15, 16 * NS)
        self.assertTrue(entry["rejected"])
        self.assertFalse(any((self.root / "scores").iterdir()))
        self.assertEqual(self.trial.progress()["scored"], 0)
        self.assertEqual(self.trial.progress()["raw_rejected"], 1)
        self.stub.precedes = True
        self.invoke(17, 18 * NS)
        self.assertEqual(self.trial.progress()["scored"], 1)
        self.assertEqual(self.trial.progress()["published"], 1)

    def test_model_only_conflict_revokes_both_assessments(self):
        self.invoke(15, 16 * NS)
        self.invoke(17, 18 * NS)
        self.stub.conflict = True
        self.invoke(19, 20 * NS - 1)
        report = self.report()
        self.assertEqual(report["clock_and_budget"], 0)
        self.assertEqual(report["two_consistent_by_20"], 0)
        row = report["scores"][market.token(self.stub.token)]
        self.assertEqual(row["policy"], "abstain")
        self.assertTrue(row["had_conflict"])
        self.assertFalse(row["confirmed_in_time"] or row["any_in_time"])
        self.assertIsNone(row["first_ontime_file"])
        self.assertIsNone(row["confirmed_ontime_file"])

    def test_confirmation_requires_two_timely_forecasts(self):
        self.invoke(15, 16 * NS, 40_000_001)
        self.invoke(17, 18 * NS, 40_000_000)
        report = self.report()
        self.assertEqual(report["clock_and_budget"], 1)
        self.assertEqual(report["two_consistent_by_20"], 0)
        row = report["scores"][market.token(self.stub.token)]
        self.assertEqual(row["first_ontime_file"], "000017.json")
        self.assertIsNone(row["confirmed_ontime_file"])
        self.assertFalse(row["last_consistent_on_time"])
        self.invoke(19, 20 * NS - 1)
        report = self.report()
        self.assertEqual(report["two_consistent_by_20"], 1)
        row = report["scores"][market.token(self.stub.token)]
        self.assertEqual(row["confirmed_ontime_file"], "000019.json")
        self.assertTrue(row["last_consistent_on_time"])

    def test_deadline(self):
        first = self.invoke(15, 16 * NS, 40_000_000)
        self.assertTrue(first["score"]["timely"])
        self.invoke(17, 18 * NS)
        late = self.invoke(19, 20 * NS)
        self.assertFalse(late["score"]["timely"])
        report = self.report()
        self.assertEqual(report["clock_and_budget"], 1)
        self.assertEqual(report["two_consistent_by_20"], 1)
        row = report["scores"][market.token(self.stub.token)]
        self.assertEqual(row["file"], "000019.json")
        self.assertEqual(row["first_ontime_file"], "000015.json")
        self.assertEqual(row["confirmed_ontime_file"], "000017.json")
        self.assertEqual(row["policy"], "abstain")
        self.assertFalse(row["last_consistent_on_time"] or row["last_on_time"])

    def test_timeout_all_panels(self):
        self.invoke(15, 16 * NS, 40_000_001)
        row = read(obs.score_path(self.root, 15))
        self.assertTrue(row["over_budget"])
        for layer in ("v2", "v3", "v3_plus"):
            self.assertEqual(row[layer]["policy"]["state"], "abstain")
            self.assertEqual(row[layer]["policy"]["reason"], "local_timeout")
        report = self.report()
        self.assertEqual(report["clock_and_budget"], 0)
        self.assertEqual(report["latency"]["over_budget"], 1)

    def test_window_limits(self):
        test = w.timing
        first = self.opening
        earliest = shift(first, 15 * NS)
        last = shift(first, 20 * NS - 1)
        end = self.cfg["end_ns"]
        self.assertTrue(test(self.stub.t0, first, earliest, last, end)["timely"])
        self.assertFalse(
            test(self.stub.t0, first, shift(earliest, -1), last, end)["timely"]
        )
        self.assertFalse(
            test(self.stub.t0, first, earliest, shift(last, 1), end)["timely"]
        )
        jump = shift(first, 19 * NS)
        jump["utc_ns"] += w.DRIFT + 1
        self.assertFalse(test(self.stub.t0, first, earliest, jump, end)["timely"])

    def simulated_transport(self):
        now = self.opening
        attempts = []
        script = iter(
            [(None, None), (429, "17"), (503, None), (200, None), (403, None)]
        )

        def advance(seconds):
            nonlocal now
            now = shift(now, round(seconds * NS))

        def transport(_url, budget):
            self.assertTrue(0 < budget <= w.io.HTTP_BUDGET)
            status, retry = next(script)
            start = now
            attempts.append(w.mono(start))
            advance(0.1)
            meta = {
                "get_started": start,
                "wire_finished": now,
                "retry_after": retry,
                "wire_error": None,
            }
            if status is not None:
                meta.update(
                    status=status,
                    headers=now,
                    receipt=now,
                    encoding="identity",
                    content_length=None,
                    server_age=None,
                    server_date=None,
                )
            if status == 200:
                return meta, b'{"transactions":[]}'
            meta["wire_error"] = "TimeoutError" if status is None else "http_status"
            return meta, b""

        with (
            patch.object(w, "stamp", side_effect=lambda: now),
            patch.object(obs.time, "sleep", side_effect=advance),
            (self.root / "requests.jsonl").open("xb") as out,
        ):
            reason = self.trial.loop(out, transport)
        result = finish(self.trial, now, reason)
        return result, attempts

    def test_replay_rejects_changed_reason(self):
        result, _ = self.simulated_transport()
        result["reason"] = "finished"
        (self.root / "summary.json").write_bytes(encode(result, pretty=True))
        with self.assertRaisesRegex(ValueError, "Incomplete evidence"):
            self.verify(self.model)

    def test_replay_checks_transport_order(self):
        result, _ = self.simulated_transport()
        path = self.root / "requests.jsonl"
        requests = list(map(json.loads, path.read_bytes().splitlines()))
        requests[0]["meta"]["wire_finished"]["mono_ns"] -= NS
        path.write_bytes(b"".join(map(encode, requests)))
        result["ledger"] = digest(path)
        (self.root / "summary.json").write_bytes(encode(result, pretty=True))
        with self.assertRaisesRegex(ValueError, "Request clock"):
            self.verify(self.model)

    def test_backoff_and_terminal_access_denied(self):
        result, calls = self.simulated_transport()
        self.assertEqual(len(calls), 5)
        self.assertGreaterEqual(calls[2] - calls[1], 17 * NS)
        self.assertGreaterEqual(calls[3] - calls[2], 8 * NS)
        self.assertEqual(result["summary"]["errors"], {"transport": 4})
        self.assertEqual(result["reason"], "access_denied")
        self.assertEqual(self.verify(self.model), result)


if __name__ == "__main__":
    unittest.main()
