"""Contract tests with local pages and injected failures. Never send an HTTP request."""

from __future__ import annotations

import base64
import csv
import gzip
import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

from collector.core import demo, pages, plan, store, transport, worker

API = "local-test-value"
A = "0:" + "A" * 64
B = "0:" + "B" * 64
C = "0:" + "C" * 64
T = 1798781324


def pin(n):
    return base64.b64encode(n.to_bytes(32, "big")).decode()


def transaction(i=1, account=A):
    return dict(
        account=account,
        now=T,
        finality="finalized",
        emulated=False,
        hash=pin(i),
        lt=str(i),
        prev_trans_hash=pin(i - 1),
        prev_trans_lt=str(i - 1),
        account_state_before={"hash": pin(1000 + i - 1)},
        account_state_after={"hash": pin(1000 + i)},
    )


def success(work, count=1):
    raw = json.dumps(
        {
            "transactions": [
                transaction(i + 1, work.job.account)
                for i in range(work.offset, work.offset + count)
            ]
        }
    ).encode()
    return transport.Response(200, len(raw), pages.page(work, raw))


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "part.sqlite3"
        self.plan = plan.Plan((plan.Job(A, T, T + 15),), 1, 2, 100, 64)
        self.log = []

    def collect(self, request=success, path=None, config=None, shard=1, stop=None, **options):
        return worker.run(
            config or self.plan,
            shard,
            path or self.out,
            request,
            stop or threading.Event(),
            log=self.log.append,
            **options,
        )

    def test_plan_is_stable_and_disjoint(self):
        config = self.root / "plan.toml"
        roster = self.root / "accounts.example.csv"
        roster.write_text("account\n" + A + "\n" + B + "\n" + C + "\n")
        config.write_bytes(demo.CONFIG.read_bytes())
        p = plan.load(config)
        roster.write_text("account\n" + C.lower() + "\n" + A + "\n" + B + "\n")
        q = replace(plan.load(config), threads=8, requests_per_second=2, limit_mib=256)
        self.assertEqual(p.fingerprint, q.fingerprint)
        self.assertFalse(set(p.part(1)) & set(q.part(2)))
        self.assertEqual(set(p.part(1) + q.part(2)), set(p.jobs))
        self.assertNotEqual(p.fingerprint, replace(p, shards=1).fingerprint)
        roster.write_text("account\n" + A + "\n" + A.lower() + "\n")
        with self.assertRaises(plan.ArchiveError):
            plan.load(config)

    def test_per_account_intervals_and_utc(self):
        config = self.root / "plan.toml"
        base = demo.CONFIG.read_text().splitlines()
        config.write_text("\n".join(line for line in base if "_utc" not in line))
        with (self.root / "accounts.example.csv").open("w") as stream:
            csv.writer(stream).writerows(
                [
                    ["account", "start_utc", "end_utc"],
                    [A, plan.utc(T), plan.utc(T + 15)],
                    [B, plan.utc(T + 1), plan.utc(T + 81)],
                ]
            )
        loaded = plan.load(config)
        self.assertEqual(sorted(j.end - j.start for j in loaded.jobs), [15, 80])
        for arg in ("2027-01-01", "xyz", "2027-01-01T10:00:00+02:00", "2027-01-01T10:00:00.01Z"):
            with self.assertRaises(plan.ArchiveError):
                plan.timestamp(arg)
        with self.assertRaises(plan.ArchiveError):
            plan.load(demo.CONFIG).part(0)
        config.write_text(config.read_text() + '\nkey = "do not store"\n')
        with self.assertRaises(plan.ArchiveError):
            plan.load(config)

    def test_bounds_and_predecessors(self):
        job = self.plan.jobs[0]
        self.assertEqual(parse_qs(urlsplit(job.path(0)).query)["end_utime"], [str(T + 14)])
        work = pages.Work(job)
        for kwargs in (
            {"now": T + 15},
            {"now": T - 1},
            {"account": B},
            {"emulated": True},
            {"lt": True},
            {"finality": "pending"},
            {"hash": "bad"},
            {"hash": "я" * 44},
            {"account_state_after": None},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(plan.ArchiveError):
                pages.validate(work, {"transactions": [transaction() | kwargs]})
        for row in (
            transaction(1),
            transaction(3),
            transaction(2) | {"account_state_before": {"hash": pin(123)}},
        ):
            with self.assertRaises(plan.ArchiveError):
                pages.validate(work, {"transactions": [transaction(), row]})
        for raw in (
            b'{"transactions":[],"transactions":[]}',
            b'{"transactions":NaN}',
            b'{"ok":false,"transactions":[]}',
            b"not-json",
        ):
            with self.assertRaises(plan.ArchiveError):
                pages.page(work, raw)

    def test_full_page_requires_terminal_read_and_resumes(self):
        seen = []
        stop = threading.Event()

        def fetch(work):
            seen.append(work.offset)
            if not work.offset:
                stop.set()
                return success(work, plan.PAGE_SIZE)
            return success(work, 0)

        self.assertEqual(self.collect(fetch, stop=stop), 130)
        self.assertFalse(store.inspect(self.out, self.plan, check=True)["complete"])
        self.assertEqual(self.collect(fetch), 0)
        self.assertEqual(self.collect(fetch), 0)
        self.assertEqual(seen, [0, plan.PAGE_SIZE])
        self.assertEqual(
            store.inspect(self.out, self.plan, check=True)["transactions"], plan.PAGE_SIZE
        )
        with self.assertRaises(plan.ArchiveError):
            store.export_page(self.plan, self.out, A, self.root / "truncated.json")

    def test_broken_seam_is_not_accepted(self):
        def fetch(work):
            if work.offset == 0:
                return success(work, plan.PAGE_SIZE)
            corrupt = success(pages.Work(work.job), 1).data
            return transport.Response(200, 1, pages.page(work, pages.unpack(corrupt.payload)))

        self.assertEqual(self.collect(fetch), 2)
        self.assertFalse(store.inspect(self.out, self.plan, check=True)["complete"])
        self.assertEqual(self.collect(), 0)
        self.assertTrue(store.inspect(self.out, self.plan, check=True)["complete"])

    def test_abort_resume_and_retry_after(self):
        stop = threading.Event()

        def throttle(_):
            stop.set()
            return transport.Response(429, wait=88)

        self.assertEqual(self.collect(throttle, stop=stop, now=lambda: T + 50), 130)
        with store.reader(self.out) as con:
            self.assertEqual(
                con.execute("select retry_at,probe from meta").fetchone(), (T + 138, A)
            )
        self.assertEqual(self.collect(now=lambda: T + 150), 0)
        self.assertTrue(store.inspect(self.out, self.plan, check=True)["complete"])
        self.assertEqual(transport.retry_after("12"), 12)
        self.assertEqual(transport.retry_after("bad"), 0)
        self.assertGreaterEqual(worker._delay(429, 1, 1), 15)

    def test_transient_failure_waits_then_reuses_cursor(self):
        offsets = []

        def fetch(work):
            offsets.append(work.offset)
            return transport.Response(0) if len(offsets) == 1 else success(work)

        with patch.object(worker, "_delay", return_value=0):
            self.assertEqual(self.collect(fetch), 0)
        self.assertEqual(offsets, [0, 0])

    def test_key_fails_closed(self):
        for status in (401, 403):
            self.log.clear()
            self.assertEqual(
                self.collect(lambda _, status=status: transport.Response(status)), worker.KEY_EXIT
            )
            self.assertEqual(sum("ОШИБКА TONCENTER_API_KEY" in message for message in self.log), 3)
            self.assertEqual(store.inspect(self.out, self.plan, check=True)["pages"], 0)
        self.assertEqual(self.collect(), 0)

    def test_corruption_and_wrong_plan(self):
        self.assertEqual(self.collect(), 0)
        changed = replace(self.plan, jobs=(plan.Job(A, T + 1, T + 16),))
        with self.assertRaises(plan.ArchiveError):
            self.collect(config=changed)
        with closing(sqlite3.connect(self.out)) as con, con:
            con.execute("UPDATE pages SET sha256='wrong'")
        with self.assertRaises(plan.ArchiveError):
            self.collect()
        with self.assertRaises(plan.ArchiveError):
            store.read_page(self.plan, self.out, A)

    def test_quiet_prefix_does_not_prove_coverage(self):
        windows = (plan.Job(A, T - 3, T + 15), plan.Job(B, T, T + 15))
        config = replace(self.plan, jobs=windows)
        self.assertEqual(self.collect(config=config), 0)
        factory = store.read_page(config, self.out, A)
        master = store.read_page(config, self.out, B)
        store.check_forecast_window(factory, master, 15)
        self.assertEqual(master.checksum, plan.digest(master.raw))
        with self.assertRaises(plan.ArchiveError):
            store.check_forecast_window(factory, master, 80)
        # Identical bytes can belong to a longer, genuinely observed window.
        longer = replace(master, job=plan.Job(B, T - 1, T + 80))
        store.check_forecast_window(factory, longer, 80)
        with self.assertRaises(plan.ArchiveError):
            store.check_forecast_window(factory, longer, 15)
        with self.assertRaises(plan.ArchiveError):
            store.check_forecast_window(factory, replace(master, source="demo"), 15)
        with self.assertRaises(plan.ArchiveError):
            store.check_forecast_window(factory, replace(master, count=0), 15)
        with self.assertRaises(plan.ArchiveError):
            store.check_forecast_window(replace(factory, job=plan.Job(A, T, T + 16)), master, 15)

    def test_read_page_rejects_another_plan_or_address(self):
        self.assertEqual(self.collect(), 0)
        changed = replace(self.plan, jobs=(plan.Job(A, T, T + 80),))
        with self.assertRaises(plan.ArchiveError):
            store.read_page(changed, self.out, A)
        with self.assertRaises(plan.ArchiveError):
            store.read_page(self.plan, self.out, B)

    def test_limits_and_single_writer(self):
        with patch.object(worker.shutil, "disk_usage", return_value=MagicMock(free=0)):
            self.assertEqual(self.collect(), worker.LIMIT_EXIT)
        with store.lock(self.out), self.assertRaises(plan.ArchiveError):
            self.collect()
        self.assertEqual(self.collect(), 0)
        with store.reader(self.out) as con:
            self.assertEqual(
                store.identity(con, self.plan)[-1], success(pages.Work(self.plan.jobs[0])).wire
            )

    def test_concurrent_pool(self):
        barrier = threading.Barrier(2, timeout=3)
        seen = []

        def fetch(work):
            seen.append(work.job.account)
            barrier.wait()
            return success(work)

        p = replace(self.plan, jobs=tuple(plan.Job(a, T, T + 15) for a in (A, B)))
        self.assertEqual(self.collect(fetch, config=p), 0)
        self.assertCountEqual(seen, [A, B])
        self.assertEqual(store.inspect(self.out, p, check=True)["done"], 2)

    def test_merge_and_missing_shards(self):
        p = replace(plan.load(demo.CONFIG), requests_per_second=100)
        one, two, target = [self.root / x for x in ("a.db", "b.db", "union.db")]
        self.assertEqual(self.collect(config=p, path=one), 0)
        self.assertEqual(self.collect(config=p, path=two, shard=2), 0)
        for parts in ([one], [one, one]):
            with self.assertRaises(plan.ArchiveError):
                store.merge(p, parts, target)
            self.assertFalse(target.exists())
        incomplete = store.merge(p, [two], self.root / "partial.db", partial=True)
        self.assertFalse(incomplete["complete"])
        self.assertEqual(incomplete["done"], 1)
        full = store.merge(p, [two, one], target)
        self.assertTrue(full["complete"])
        self.assertEqual(full["transactions"], 2)
        with self.assertRaises(plan.ArchiveError):
            store.merge(p, [two, one], target)

    def test_no_network_and_separate_demo_provenance(self):
        with patch("socket.socket", side_effect=AssertionError):
            folder = self.root / "demo"
            self.assertEqual(
                demo.run(folder, threading.Event(), self.log.append)["network_requests"], 0
            )
            for name in ("factory", "first"):
                self.assertEqual(
                    (folder / (name + ".json")).read_bytes(),
                    gzip.decompress((demo.SAMPLE / (name + ".bin")).read_bytes()),
                )
        config = plan.load(demo.CONFIG)
        self.assertEqual(self.collect(config=config), 0)
        with self.assertRaises(plan.ArchiveError):
            store.merge(config, [self.out, folder / "part-002.sqlite3"], self.root / "bad.db")

    @patch.object(transport.http.client, "HTTPSConnection")
    def test_header_only_no_redirect_or_echo(self, connect):
        response = connect.return_value.getresponse.return_value
        response.status = 302
        response.getheader.return_value = None
        work = pages.Work(self.plan.jobs[0])
        self.assertEqual(transport.fetch(work, API).status, 302)
        call = connect.return_value.request.call_args
        self.assertEqual(call.args[0], "GET")
        self.assertNotIn(API, call.args[1])
        self.assertEqual(call.kwargs["headers"]["X-API-Key"], API)
        self.assertEqual(connect.call_count, 1)
        response.status = 200
        response.length = 0
        response.headers.get_content_type.return_value = "application/json"
        response.read.return_value = json.dumps({"transactions": [], "echo": API}).encode()
        with self.assertRaises(plan.ArchiveError) as err:
            transport.fetch(work, API)
        self.assertNotIn(API, str(err.exception))
        response.read.return_value = b'{"code":401,"error":"denied"}'
        self.assertEqual(transport.fetch(work, API).status, 401)
        response.read.return_value = b'{"ok":false,"code":503}'
        self.assertEqual(transport.fetch(work, API).status, 503)
        response.read.return_value = b'{"error":"forbidden","code":"403"}'
        self.assertEqual(transport.fetch(work, API).status, 403)
        response.read.return_value = b'{"transactions":[]}'
        self.assertEqual(transport.fetch(work, API).data.count, 0)
        connect.return_value.getresponse.side_effect = TimeoutError
        self.assertEqual(transport.fetch(work, API).status, 0)

    def test_initialization_rolls_back(self):
        with closing(sqlite3.connect(self.out)) as con:
            with self.assertRaises(plan.ArchiveError):
                store.init(con, self.plan, 1, "unsupported")
            self.assertEqual(con.execute("select count(*) from sqlite_master").fetchone()[0], 0)
        self.assertEqual(self.collect(), 0)

    def test_no_new_work_on_unclosed_intervals(self):
        with self.assertRaises(plan.ArchiveError):
            self.collect(now=lambda: T + 14)
        self.assertFalse(self.out.exists())

    def test_archived_gzip_through_https_parser(self):
        with patch.object(transport.http.client, "HTTPSConnection") as connect:
            reply = connect.return_value.getresponse.return_value
            reply.status = 200
            reply.length = 0
            reply.headers.get_content_type.return_value = "application/json"
            reply.getheader.side_effect = lambda name: (
                "gzip" if name == "Content-Encoding" else None
            )
            raw = (demo.SAMPLE / "factory.bin").read_bytes()
            reply.read.return_value = raw
            job = next(j for j in plan.load(demo.CONFIG).jobs if j.account.startswith("0:2691"))
            response = transport.fetch(pages.Work(job), API)
            self.assertEqual(response.status, 200)
            self.assertEqual(response.wire, len(raw))
            self.assertEqual(pages.unpack(response.data.payload), gzip.decompress(raw))
