"""Shared, bounded shadow reader for ages 15 and 80. The original trial stays replayable.

This is an optional sensor. One client, one backoff timer and one overall
response budget. Age-80 reads only use gaps in the main polling schedule.
Both measurements are observational and cannot sign or submit a transaction.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import os
import signal
import time
from collections import Counter
from pathlib import Path

from ton_v2 import journal, market
from tonml.core import digest, encode, iso, read, require

from . import distribution_replay, engine, grid, observer, second
from . import quantiles as dist

w, io = observer.w, observer.io
NS = w.NS
OFFSETS = (80, 82, 84)
MAIN_RESERVE = max(io.GAP, io.HTTP_BUDGET + second.LIMIT + w.GRACE)
SCHEMA = "age80-paired-1"
SUB = "age80"


def config():
    return {
        "schema": SCHEMA,
        "code": digest(__file__),
        "observation": digest(observer.__file__),
        "grid": grid.RULE,
        "grid_code": digest(grid.__file__),
        "distribution": distribution_replay.PIN,
        "display": digest(dist.__file__),
        "offsets": list(OFFSETS),
        "deadline": 85,
        "age": 80,
        "budget": second.LIMIT,
        **observer.SAFE,
    }


def clock(t0, start, asked, ack, stop):
    # Same 5-second [decision, entry) interval, shifted by exactly 65 seconds.
    out = w.timing(t0 + 65, start, asked, ack, stop)
    out["after80_ms"] = out.pop("after15_ms")
    return out


def original_input(launch, tape, ordered):
    end = launch["activation_utc"] + 15
    prefix = w.early.make_prefix(
        launch, [v for v in tape if v["event_utc"] < end], w.feed.FACTORY
    )
    prefix.update(schema=io.earliness.CLIPPED, through_utc_exclusive=end)
    ids = [w.early._identity(tx) for tx in ordered if tx["now"] < end]
    return [io.sha(encode(prefix)), io.sha(encode(ids))]


class Evaluator:
    def __init__(self):
        self.forest = distribution_replay.load()
        self.grid = grid.load()
        self.adapter = dist.Session(self.forest).adapter
        gc.collect()

    def evaluate(self, paths, checks, raw, meta, identity, t0):
        batch = io.decode_body(raw, meta)
        ordered = w.feed.idx.chain(batch, meta["account"])
        chain = io.sha(
            encode([(int(v["lt"]), w.feed.idx.hexhash(v["hash"])) for v in ordered])
        )
        launch, tape, files = second.ingest(self.adapter, *paths, checks)
        a = grid.evaluate(self.grid, launch, tape)
        b = dist.evaluate(self.forest, launch, tape, 2000)
        require(
            a["token_sha256"] == b["token_sha256"] == identity
            and a["activation_utc"] == b["activation_utc"] == t0
            and b["model_precedes_launch"]
            and a["training_and_rule_before_launch"]
            and a["reason"] == b["reason"]
            and a.get("group") == b.get("group")
            and not (a["execution_allowed"] or b["execution_allowed"]),
            "Mismatched age-80 read",
        )
        return {
            "token": identity,
            "t0": t0,
            "chain": chain,
            "tape_sha256": io.sha(encode(tape)),
            "input15": original_input(launch, tape, ordered),
            "files_sha256": files,
            "n": len(ordered),
            "grid": a,
            "distribution": b,
            **observer.SAFE,
        }


def timed(row, ns):
    require(type(ns) is int and ns >= 0, "Bad timing")
    result = {**row, "local_inference_ns": ns, "over_budget": ns > second.LIMIT}
    if ns > second.LIMIT:
        for name in ("grid", "distribution"):
            result[name] = {
                "reason": "local_timeout",
                "by_nanoton": None,
                **observer.SAFE,
            }
    return result


class Extra:
    """An independently replayable age-80 ledger, derived only from prior primary activations."""

    def __init__(self, root, cfg, model):
        self.root = root / SUB
        self.primary = root
        self.end = cfg["end_ns"]
        self.start = cfg["start"]
        self.factory = {}
        self.jobs = []
        self.entries = {}
        self.count = 0
        self.size = 0
        self.model = model
        self.timings = []
        self.failed = Counter()
        self.order = 0
        self.backoff = 0
        self.next_get = 0
        self.last = w.mono(self.start)
        self.denied = False
        self.consumed = 0

    def begin(self, asked):
        require(
            not self.denied
            and w.mono(asked) >= max(self.next_get, self.last)
            and max(w.utc(asked), w.utc_mono(asked, self.start)) + w.GRACE < self.end
            and observer.drift(asked, self.start) <= w.DRIFT
            and self.consumed + io.MAX_BODY + 1 <= w.LIMIT,
            "Shared read clock",
        )

    def commit(self, row):
        r = row["meta"]
        seq = [
            w.mono(row["asked"]),
            *(w.mono(r[k]) for k in ("get_started", "headers", "receipt") if k in r),
            w.mono(r["wire_finished"]),
            w.mono(row["received"]),
        ]
        if "score" in row:
            seq.append(w.mono(row["score"]["ack"]))
        require(seq == sorted(seq), "Clock order")
        delay, self.backoff = w.backoff(r, self.backoff)
        self.next_get = max(
            w.mono(r.get("get_started", row["asked"])) + io.GAP,
            w.mono(row["received"]) + (delay or 0),
        )
        self.consumed += row["size"]
        self.last = seq[-1]
        self.denied = delay is None

    def remember(self, primary):
        require(primary["n"] == self.order + 1, "Missing primary request")
        self.order += 1
        self.commit(primary)
        parsed = primary["parsed"]
        for account in parsed.get("discovered", []):
            self.factory[account] = (
                observer.journal_path(self.primary, self.order),
                primary["sha"],
            )
        if "activation" in parsed:
            t = parsed["activation"]
            a = primary["job"]["account"]
            require(a in self.factory and a not in self.entries, "Missing factory")
            self.entries[a] = {
                "t0": t,
                "seen": 0,
                "valid": 0,
                "ack": None,
                "file": None,
                "confirmed": None,
                "conflict": False,
                "reason": "no_valid_read",
                "first": None,
                "chain": None,
                "fingerprint": None,
                "input15": None,
                "cross": "unavailable",
            }
            for offset in OFFSETS:
                self.jobs.append((t + offset, t, a))
        if "chain_sha256" in parsed:
            data = self.entries[primary["job"]["account"]]
            data["input15"] = [parsed["prefix_sha256"], parsed["chain_sha256"]]
            conflicting = False
            if "score" in primary:
                previous = read(
                    observer.score_path(self.primary, self.order),
                    primary["score"]["sha"],
                )
                conflicting = previous["status"] == "conflict"
            if parsed.get("changed") or conflicting:
                data["cross"] = "changed"

    def due(self, ns):
        self.jobs = [
            q for q in self.jobs if ns + w.GRACE < min((q[1] + 85) * NS, self.end)
        ]
        if not self.jobs:
            return None
        # Reserve the main 15-20 second decisions including the request spacing before them.
        if any(
            (v["t0"] + 15) * NS - MAIN_RESERVE <= ns < (v["t0"] + 20) * NS
            for v in self.entries.values()
        ):
            return None
        ready = [q for q in self.jobs if q[0] * NS <= ns]
        if not ready:
            return None
        q = min(ready, key=lambda v: (self.entries[v[2]]["valid"] >= 2, v))
        self.jobs.remove(q)
        return q

    @staticmethod
    def request(q):
        _, t, a = q
        return {
            "kind": "score80",
            "account": a,
            "query_from": t,
            "query_to_exclusive": t + 80,
            "limit": 1000,
        }

    def parse(self, q, asked, received, meta, raw, *, prior=None):
        due, t0, a = q
        self.count += 1
        self.size += len(raw)
        digest_raw = io.sha(raw)
        user = market.token(a)
        entry = {
            "n": self.count,
            "after_primary": self.order,
            "asked": asked,
            "received": received,
            "offset": due - t0,
            "meta": meta,
            "size": len(raw),
            "sha": digest_raw,
        }
        state = self.entries[a]
        state["seen"] += 1
        require(
            all(meta[k] == v for k, v in self.request(q).items()),
            "Unexpected age-80 query",
        )
        if meta.get("status") != 200 or meta.get("wire_error") is not None:
            entry["error"] = "transport"
        else:
            factory, fsha = self.factory[a]
            page = observer.journal_path(self.root, self.count)
            clock_start = time.perf_counter_ns()
            try:
                payload = self.model.evaluate(
                    (factory, page), (fsha, digest_raw), raw, meta, user, t0
                )
                fingerprint = io.sha(
                    encode(
                        {
                            k: payload[k]
                            for k in (
                                "chain",
                                "tape_sha256",
                                "input15",
                                "grid",
                                "distribution",
                            )
                        }
                    )
                )
            except Exception:  # noqa: BLE001 - malformed public pages never escape into the log
                entry["error"] = "invalid_input"
            else:
                ns = time.perf_counter_ns() - clock_start
                target = observer.score_path(self.root, self.count)
                if prior is not None:
                    require("score" in prior, "Missing age-80 receipt")
                    proof = prior["score"]
                    row = read(target, proof["sha"])
                    require(
                        encode(row)
                        == encode(timed(payload, row["local_inference_ns"])),
                        "Changed age-80 forecast",
                    )
                    ack = proof["ack"]
                else:
                    row = timed(payload, ns)
                    encoded = encode(row)
                    io.publish_once(target, encoded)
                    require(
                        target.read_bytes() == encoded, "Changed age-80 publication"
                    )
                    ack = w.stamp()
                ns = row["local_inference_ns"]
                require(w.mono(ack) - w.mono(received) >= ns, "Late receipt")
                proof = clock(t0, self.start, asked, ack, self.end)
                entry["score"] = {"sha": digest(target), "ack": ack, **proof}
                self.timings.append(ns)
                if state["input15"] is not None and state["cross"] != "changed":
                    state["cross"] = (
                        "matched" if row["input15"] == state["input15"] else "changed"
                    )
                if state["cross"] == "changed" or (
                    state["fingerprint"] is not None
                    and state["fingerprint"] != fingerprint
                ):
                    state["conflict"] = True
                    state.update(
                        valid=0,
                        reason="cross_prefix_changed"
                        if state["cross"] == "changed"
                        else "observation_changed",
                        confirmed=None,
                        first=None,
                        file=None,
                        ack=None,
                    )
                state["chain"] = row["chain"]
                state["fingerprint"] = fingerprint
                if not state["conflict"]:
                    if proof["timely"] and not row["over_budget"]:
                        state["valid"] += 1
                        if state["first"] is None:
                            state["first"] = target.name
                        elif state["confirmed"] is None:
                            state["confirmed"] = target.name
                    selected = state["confirmed"] or state["first"]
                    if not selected or selected == target.name:
                        state.update(
                            file=target.name,
                            ack=proof["after80_ms"],
                            reason=row["grid"]["reason"],
                        )
                if prior is None:
                    print(
                        iso(t0),
                        user[:12],
                        "+80 с",
                        state["reason"] or "оценка",
                        f"{ns / 1e6:.2f} мс",
                        "до +85" if proof["timely"] else "поздно",
                        flush=True,
                    )
        if "error" in entry:
            self.failed[entry["error"]] += 1
        self.commit(entry)
        return entry

    def report(self, finish):
        summaries = {}
        for account, state in self.entries.items():
            first = state["confirmed"] or state["first"]
            item = {**state}
            if first:
                evaluated = read(self.root / "scores" / first)
                item["reason"] = evaluated["grid"]["reason"]
                item["file"] = first
            item["full_opportunity"] = (state["t0"] + 85) * NS <= min(
                self.end, w.utc(finish), w.utc_mono(finish, self.start)
            )
            item["eligible"] = bool(first and item["reason"] is None)
            summaries[market.token(account)] = item
        return {
            "requests": self.count,
            "bytes": self.size,
            "total_wire_bytes": self.consumed,
            "errors": dict(self.failed),
            "activations": len(self.entries),
            "complete_opportunities": sum(
                x["full_opportunity"] for x in summaries.values()
            ),
            "one_by_85": sum(bool(x["first"]) for x in summaries.values()),
            "two_by_85": sum(bool(x["confirmed"]) for x in summaries.values()),
            "two_by_85_complete": sum(
                bool(x["confirmed"] and x["full_opportunity"])
                for x in summaries.values()
            ),
            "one_by_85_complete": sum(
                bool(x["first"] and x["full_opportunity"]) for x in summaries.values()
            ),
            "two_with_forecast": sum(
                bool(x["confirmed"] and x["eligible"]) for x in summaries.values()
            ),
            "changed": sum(x["conflict"] for x in summaries.values()),
            "paired_inputs_matched": sum(
                x["cross"] == "matched" and not x["conflict"]
                for x in summaries.values()
            ),
            "latency": journal.summary_ms(self.timings),
            "scores": summaries,
            **observer.SAFE,
        }


def request(item, transport, budget):
    url = io.request_url(
        item["account"], item["query_from"], item["query_to_exclusive"], item["limit"]
    )
    response, raw = transport(url, budget)
    return w.stamp(), {**item, **response}, raw


def loop(primary, extra, p_log, x_log, transport):
    once = w.mono(extra.start) + 60 * NS
    while not primary.stop:
        now = w.stamp()
        if extra.consumed + io.MAX_BODY + 1 > w.LIMIT:
            return "size_limit"
        if observer.drift(now, extra.start) > w.DRIFT:
            return "clock_drift"
        until = max(w.utc(now), w.utc_mono(now, extra.start))
        if until + w.GRACE >= extra.end:
            return "finished"
        if w.mono(now) >= once:
            print(
                "Uranus",
                primary.progress(),
                "запросов",
                primary.count,
                "на +80 с",
                extra.count,
                "ошибки +80 с",
                dict(extra.failed),
                flush=True,
            )
            once += 60 * NS
        available = w.mono(now) >= max(primary.next_get, extra.next_get)
        job = primary.schedule.choose(w.utc(now)) if available else None
        if job is not None:
            extra.begin(now)
            item = primary.request(job, now)
            budget = min(io.HTTP_BUDGET, job.deadline - until)
            if budget <= 0:
                return "clock_drift"
            received, meta, raw = request(item, transport, budget)
            entry, payload = primary.parse(job, now, received, meta, raw)
            if raw:
                io.publish_once(observer.journal_path(primary.root, primary.count), raw)
            if payload is not None:
                primary.predict(entry, payload)
            io.append(p_log, entry)
            extra.remember(entry)
        else:
            q = extra.due(w.utc(now)) if available else None
            if q is None:
                time.sleep(0.025 if primary.schedule.pending or extra.jobs else 0.15)
                continue
            extra.begin(now)
            budget = min(io.HTTP_BUDGET, min((q[1] + 85) * NS, extra.end) - until)
            if budget <= 0:
                return "clock_drift"
            received, meta, raw = request(extra.request(q), transport, budget)
            if raw:
                io.publish_once(observer.journal_path(extra.root, extra.count + 1), raw)
            entry = extra.parse(q, now, received, meta, raw)
            io.append(x_log, entry)
        if extra.denied:
            return "access_denied"
    return primary.stop


def observe(root, seconds):
    require(type(seconds) is int and 30 <= seconds <= 7200, "Observation seconds")
    os.umask(0o077)
    root = Path(root).absolute()
    require(
        root.resolve() == root and not root.exists(), "New output directory required"
    )
    model = engine.load()
    aux = Evaluator()
    with io.exclusive_reader():
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        (root / SUB).mkdir()
        for d in (root, root / SUB):
            (d / "pages").mkdir()
            (d / "scores").mkdir()
        start = w.stamp()
        cfg = {
            "schema": observer.SCHEMA,
            "start": start,
            "end_ns": w.utc(start) + seconds * NS,
            "revision": model._model.stamp,
            "observer": digest(observer.__file__),
            "dependency": w.version(),
            "paired": config(),
            **observer.SAFE,
        }
        opened = root / "open.json"
        io.publish_once(opened, encode(cfg))
        primary = observer.Trial(root, cfg, model)
        extra = Extra(root, cfg, aux)
        print(
            "TON V3+ · +15 и +80 с · без сделок · до", iso(extra.end // NS), flush=True
        )

        def interrupt(_sig, _frame):
            primary.stop = "interrupted"

        prev = {k: signal.signal(k, interrupt) for k in (signal.SIGINT, signal.SIGTERM)}
        main_log = root / "requests.jsonl"
        extra_log = root / SUB / "requests.jsonl"
        try:
            with main_log.open("xb") as p_log, extra_log.open("xb") as x_log:
                reason = loop(primary, extra, p_log, x_log, io.http_transport(time))
        finally:
            for k, fn in prev.items():
                signal.signal(k, fn)
        finish = w.stamp()
        # Shared caps and access errors can interrupt the primary between its own reads.
        early = reason
        if (reason == "size_limit" and primary.total + io.MAX_BODY + 1 <= w.LIMIT) or (
            reason == "access_denied" and not primary.stop
        ):
            early = "interrupted"
        first = {
            "open": digest(opened),
            "ledger": digest(main_log),
            "finished": finish,
            "reason": early,
            "summary": primary.report(finish),
            **observer.SAFE,
        }
        io.publish_once(root / "summary.json", encode(first, pretty=True))
        result = {
            "primary": digest(root / "summary.json"),
            "ledger": digest(extra_log),
            "reason": reason,
            "summary": extra.report(finish),
            **observer.SAFE,
        }
        io.publish_once(root / SUB / "summary.json", encode(result, pretty=True))
        return {**first, "reason": reason, "age80": result}


def verify(root):
    root = Path(root).absolute()
    first = observer.verify(root)
    cfg = read(root / "open.json", first["open"])
    require(cfg.get("paired") == config(), "Different paired observation")
    target = read(root / SUB / "summary.json")
    ledger = root / SUB / "requests.jsonl"
    require(
        target["primary"] == digest(root / "summary.json")
        and target["ledger"] == digest(ledger),
        "Changed shared ledger",
    )
    aux = Extra(root, cfg, Evaluator())
    primary = observer.Trial(root, cfg, None)
    items = list(map(json.loads, ledger.read_bytes().splitlines()))
    commands = list(
        map(json.loads, (root / "requests.jsonl").read_bytes().splitlines())
    )
    offset = 0
    for i in range(len(commands) + 1):
        if i:
            a = commands[i - 1]
            aux.begin(a["asked"])
            job = primary.schedule.choose(w.utc(a["asked"]))
            require(
                job is not None and dataclasses.asdict(job) == a["job"],
                "Primary timeline changed",
            )
            raw = observer.journal_path(root, i).read_bytes() if a["size"] else b""
            primary.parse(job, a["asked"], a["received"], a["meta"], raw)
            if "score" in a:
                primary.schedule.delivered[job.account] += 1
            aux.remember(a)
        while offset < len(items) and items[offset]["after_primary"] == i:
            row = items[offset]
            aux.begin(row["asked"])
            require(
                primary.next_get <= w.mono(row["asked"])
                and primary.schedule.choose(w.utc(row["asked"])) is None,
                "Age-80 read preempted primary",
            )
            q = aux.due(w.utc(row["asked"]))
            require(q is not None, "Unscheduled age-80 sample")
            raw = (
                observer.journal_path(aux.root, aux.count + 1).read_bytes()
                if row["size"]
                else b""
            )
            result = aux.parse(
                q, row["asked"], row["received"], row["meta"], raw, prior=row
            )
            require(encode(row) == encode(result), "Changed age-80 response")
            offset += 1
    finish = first["finished"]
    require(
        offset == len(items) and w.mono(finish) >= aux.last, "Incomplete age-80 ledger"
    )
    if aux.denied:
        reason = "access_denied"
    elif aux.consumed + io.MAX_BODY + 1 > w.LIMIT:
        reason = "size_limit"
    else:
        reason = first["reason"]
    report = {
        "primary": digest(root / "summary.json"),
        "ledger": digest(ledger),
        "reason": reason,
        "summary": aux.report(finish),
        **observer.SAFE,
    }
    require(encode(report) == encode(target), "Incorrect observation summary")
    return {**first, "reason": reason, "age80": report}
