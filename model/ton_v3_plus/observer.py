"""Bounded read-only Uranus observation. No auth, keys, orders or background service."""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import time
from collections import Counter, defaultdict
from pathlib import Path

import ton_watch_protocol as w
from ton_v2 import journal, market, release
from tonml.core import digest, encode, iso, read, require

from . import engine, portable

io = w.io
NS = w.NS
SAFE = {"execution_allowed": False, "trading_signal": False, "live_validated": False}
SCHEMA = "ton-plus-observation-1"


def journal_path(root, n):
    return root / "pages" / f"{n:06}.bin"


def score_path(root, n):
    return root / "scores" / f"{n:06}.json"


def drift(t, start):
    return abs(w.utc(t) - w.utc_mono(t, start))


def verify_score(model, row, inputs):
    # Re-run the exact same pair(s) and apply the original time gate.
    replay = portable.timeout(
        journal.attach(model._model(inputs), row["local_inference_ns"])
    )
    require(
        encode(replay) == encode(row)
        and row["matched_expected_sha256"]
        and not row["execution_allowed"],
        "Score does not reproduce",
    )


class Trial:
    def __init__(self, root, cfg, model):
        self.root = root
        self.opening = cfg["start"]
        self.end = cfg["end_ns"]
        self.model = model
        self.schedule = w.Schedule(w.utc(self.opening), self.end, True)
        self.factory = {}
        self.accepted = defaultdict(list)
        self.count = 0
        self.next_get = 0
        self.total = 0
        self.failures = 0
        self.status = Counter()
        self.times = []
        self.timely = set()
        self.first_good = {}
        self.accepted_good = {}
        self.consistent = set()
        self.assessments = {}
        self.rejected = 0
        self.stop = None

    def request(self, job, start):
        a, b, limit = self.schedule.bounds(job, w.utc(start))
        return {
            "kind": job.kind,
            "account": job.account,
            "query_from": a,
            "query_to_exclusive": b,
            "limit": limit,
        }

    def parse(self, job, asked, received, meta, raw):
        self.total += len(raw)
        self.count += 1
        self.status[str(meta.get("status"))] += 1
        wait, self.failures = w.backoff(meta, self.failures)
        self.next_get = max(
            w.mono(meta.get("get_started", asked)) + io.GAP,
            w.mono(received) + (wait or 0),
        )
        summary, q = self.schedule.observe(job, meta, raw, w.utc(received))
        entry = {
            "n": self.count,
            "job": dataclasses.asdict(job),
            "asked": asked,
            "received": received,
            "meta": meta,
            "size": len(raw),
            "sha": io.sha(raw),
            "parsed": summary,
            "backoff_ns": wait,
        }
        if wait is None:
            self.stop = "access_denied"
        if job.kind == "factory":
            for addr in summary.get("discovered", []):
                self.factory[addr] = (journal_path(self.root, self.count), entry["sha"])
        return entry, q

    def predict(self, entry, q, expected=None):
        n = entry["n"]
        a = q["jetton"]
        factory, fsha = self.factory[a]
        pair = (factory, journal_path(self.root, n), (fsha, entry["sha"]))
        items = [*self.accepted[a], pair]
        file = score_path(self.root, n)
        if expected is not None and "score" in expected:
            recorded = expected["score"]
            row = read(file, recorded["sha"])
            verify_score(self.model, row, items)
            ack = recorded["ack"]
        else:
            try:
                row = self.model(items)
                # Discovery can include the second before the session opened.
                if not row["v3_plus"]["weights_precede_launch"]:
                    raise release.Reject("Launch predates release")
            except release.Reject:
                self.rejected += 1
                entry["rejected"] = True
                return
            require(expected is None, "Missing prediction receipt")
            raw = encode(row)
            io.publish_once(file, raw)
            require(file.read_bytes() == raw, "Prediction readback")
            ack = w.stamp()
        t = q["t0"]
        require(
            row["t0"] == t
            and row["token_sha256"] == market.token(a)
            and row["v3_plus"]["weights_precede_launch"]
            and w.mono(ack) - w.mono(entry["received"]) >= row["local_inference_ns"],
            "Stale or mismatched score",
        )
        clock = w.timing(t, self.opening, entry["asked"], ack, self.end)
        entry["score"] = {"sha": digest(file), "ack": ack, **clock}
        self.accepted[a].append(pair)
        self.schedule.delivered[a] += 1
        self.times.append(row["local_inference_ns"])
        state = row["status"]
        if state == "conflict":
            # The model checks levels and profiles as well as prefix and chain.
            self.schedule.conflicts.add(a)
        accepted = (
            clock["timely"]
            and not row["over_budget"]
            and state in ("observed", "consistent")
            and a not in self.schedule.conflicts
        )
        confirmed = accepted and state == "consistent" and a in self.timely
        if accepted:
            self.timely.add(a)
            self.first_good.setdefault(a, file.name)
        if confirmed:
            self.consistent.add(a)
            self.accepted_good.setdefault(a, file.name)
        decision = row["v3_plus"]["policy"]["state"] if accepted else "abstain"
        self.assessments[market.token(a)] = {
            "t0": t,
            "status": state,
            "reads": len(items),
            "policy": decision,
            "last_on_time": bool(accepted),
            "last_consistent_on_time": bool(confirmed),
            "age_seconds": (w.utc(ack) - t * NS) / NS,
            "file": file.name,
            "prefix": row.get("prefix_sha256"),
            "chain": row.get("chain_sha256"),
        }
        if expected is None:
            print(
                iso(t),
                market.token(a)[:12],
                state,
                entry["job"]["offset"],
                decision,
                "локально",
                round(row["local_inference_ns"] / 1e6, 2),
                "мс",
                "до +20" if clock["timely"] else "поздно",
                flush=True,
            )

    def progress(self):
        return {
            **self.schedule.progress(),
            "parsed_launches": len(self.schedule.scored),
            "scored": len(self.assessments),
            "raw_rejected": self.rejected,
        }

    def report(self, stop):
        self.schedule.expire(w.utc(stop))
        conflicts = self.schedule.conflicts
        result = {
            **self.progress(),
            "requests": self.count,
            "wire_bytes": self.total,
            "responses": dict(self.status),
            "clock_and_budget": len(self.timely - conflicts),
            "two_consistent_by_20": len(self.consistent - conflicts),
            "latency": journal.summary_ms(self.times),
            "scores": self.assessments,
        }
        for a in self.accepted:
            if market.token(a) in self.assessments:
                current = self.assessments[market.token(a)]
                current["first_ontime_file"] = (
                    self.first_good.get(a) if a not in conflicts else None
                )
                current["confirmed_ontime_file"] = (
                    self.accepted_good.get(a) if a not in conflicts else None
                )
                current["had_conflict"] = a in conflicts
                if a in conflicts:
                    current.update(
                        policy="abstain",
                        last_on_time=False,
                        last_consistent_on_time=False,
                    )
                self.assessments[market.token(a)]["confirmed_in_time"] = (
                    a in self.consistent - conflicts
                )
                self.assessments[market.token(a)]["any_in_time"] = (
                    a in self.timely - conflicts
                )
        return result

    def loop(self, log, transport):
        once = w.mono(self.opening) + 60 * NS
        while not self.stop:
            now = w.stamp()
            if self.total + io.MAX_BODY + 1 > w.LIMIT:
                return "size_limit"
            if drift(now, self.opening) > w.DRIFT:
                return "clock_drift"
            end = max(w.utc(now), w.utc_mono(now, self.opening))
            if end + w.GRACE >= self.end:
                return "finished"
            if w.mono(now) >= once:
                print(
                    "Uranus",
                    self.progress(),
                    "запросов",
                    self.count,
                    flush=True,
                )
                once += 60 * NS
            job = (
                self.schedule.choose(w.utc(now))
                if w.mono(now) >= self.next_get
                else None
            )
            if not job:
                time.sleep(0.025 if self.schedule.pending else 0.15)
                continue
            request = self.request(job, now)
            url = io.request_url(
                job.account,
                request["query_from"],
                request["query_to_exclusive"],
                request["limit"],
            )
            budget = min(io.HTTP_BUDGET, job.deadline - end)
            if budget <= 0:
                return "clock_drift"
            response, raw = transport(url, budget)
            received = w.stamp()
            entry, payload = self.parse(
                job, now, received, {**request, **response}, raw
            )
            if raw:
                io.publish_once(journal_path(self.root, self.count), raw)
            if payload is not None:
                self.predict(entry, payload)
            io.append(log, entry)
        return self.stop


def observe(root, seconds):
    require(type(seconds) is int and 30 <= seconds <= 7200, "Use 30 to 7200 seconds")
    os.umask(0o077)
    root = Path(root).absolute()
    require(
        root.resolve() == root and not root.exists(), "New output directory required"
    )
    model = engine.load()
    opened = root / "open.json"
    ledger = root / "requests.jsonl"
    with io.exclusive_reader():
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        (root / "pages").mkdir()
        (root / "scores").mkdir()
        start = w.stamp()
        cfg = {
            "schema": SCHEMA,
            "start": start,
            "end_ns": w.utc(start) + seconds * NS,
            "revision": model._model.stamp,
            "observer": digest(__file__),
            "dependency": w.version(),
            **SAFE,
        }
        io.publish_once(opened, encode(cfg))
        session = Trial(root, cfg, model)
        print("TON V3+ · без сделок · до", iso(session.end // NS), flush=True)

        def interrupt(_sig, _frame):
            session.stop = "interrupted"

        prev = {k: signal.signal(k, interrupt) for k in (signal.SIGINT, signal.SIGTERM)}
        try:
            with ledger.open("xb") as file:
                reason = session.loop(file, io.http_transport(time))
        finally:
            for k, fn in prev.items():
                signal.signal(k, fn)
        finish = w.stamp()
        result = {
            "open": digest(opened),
            "ledger": digest(ledger),
            "finished": finish,
            "reason": reason,
            "summary": session.report(finish),
            **SAFE,
        }
        io.publish_once(root / "summary.json", encode(result, pretty=True))
        return result


def verify(root):
    root = Path(root).absolute()
    require(root.resolve() == root, "Indirect observation directory")
    result = read(root / "summary.json")
    cfg = read(root / "open.json", result["open"])
    model = portable.load()
    ledger = root / "requests.jsonl"
    require(
        digest(ledger) == result["ledger"]
        and cfg["schema"] == SCHEMA
        and 30 * NS <= cfg["end_ns"] - w.utc(cfg["start"]) <= 7200 * NS
        and cfg["revision"] == model._model.stamp
        and cfg["observer"] == digest(__file__)
        and cfg["dependency"] == w.version()
        and all(result[k] == cfg[k] == v for k, v in SAFE.items()),
        "Observation evidence changed",
    )
    session = Trial(root, cfg, model)
    prior = w.mono(cfg["start"])
    with ledger.open("rb") as file:
        for record in map(json.loads, file):
            now, received = record["asked"], record["received"]
            meta = record["meta"]
            # Network failures may have no headers or body receipt.
            timeline = [
                w.mono(now),
                *(
                    w.mono(meta[k])
                    for k in ("get_started", "headers", "receipt")
                    if k in meta
                ),
                w.mono(meta["wire_finished"]),
                w.mono(received),
            ]
            require(
                session.stop is None
                and session.total + io.MAX_BODY + 1 <= w.LIMIT
                and max(session.next_get, prior) <= w.mono(now)
                and timeline == sorted(timeline)
                and max(w.utc(now), w.utc_mono(now, session.opening)) + w.GRACE
                < session.end
                and drift(now, cfg["start"]) <= w.DRIFT,
                "Request clock",
            )
            job = session.schedule.choose(w.utc(now))
            require(
                job is not None and dataclasses.asdict(job) == record["job"],
                "Schedule drift",
            )
            expected = session.request(job, now)
            require(all(meta[k] == v for k, v in expected.items()), "Query changed")
            raw = (
                journal_path(root, session.count + 1).read_bytes()
                if record["size"]
                else b""
            )
            entry, q = session.parse(job, now, received, meta, raw)
            if q is not None:
                session.predict(entry, q, record)
            require(encode(record) == encode(entry), "Observation changed")
            prior = w.mono(entry.get("score", {}).get("ack", received))
    finish = result["finished"]
    reasons = {
        "interrupted": True,
        "size_limit": session.total + io.MAX_BODY + 1 > w.LIMIT,
        "clock_drift": drift(finish, session.opening) > w.DRIFT,
        "finished": max(w.utc(finish), w.utc_mono(finish, session.opening)) + w.GRACE
        >= session.end,
    }
    if session.stop:
        reasons = {session.stop: True}
    require(
        reasons.get(result["reason"], False)
        and w.mono(finish) >= prior
        and session.report(finish) == result["summary"],
        "Incomplete evidence",
    )
    return result
