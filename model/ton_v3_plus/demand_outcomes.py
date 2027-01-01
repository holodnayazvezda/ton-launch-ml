"""Follow up a completed paired session using public, read-only transaction pages.

The forecasts are reconstructed and pinned BEFORE any follow-up GET. No
assumption is made that the supplemental score was issued live. An unsuccessful
query, an unavailable prefix or a mismatch is never counted as zero demand.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time

from tonml.core import encode, iso, read, require

from . import observer, paired, review

w, io = observer.w, observer.io
NS = w.NS
AGE = 1025
END = 245
TRIES = 3
WAIT_LIMIT = 60 * NS
SCHEMA = "ton-plus-demand-check-1"
SAFE = {
    **observer.SAFE,
    "orders": 0,
    "payouts_measured": False,
    "index_complete_proven": False,
    "forecast_issued_live": False,
}
METHODS = ("probability", "process_probability", "blended_probability")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_session(source):
    require((source / paired.SUB).is_dir(), "A closed dual session is required")
    from . import review_demand

    evidence = paired.verify(source)
    require(evidence["reason"] in ("finished", "interrupted"), "Unclosed session")
    data = review.summarize(source, evidence)
    data = review_demand.attach(source, evidence, data)
    records = review_demand.recover(source, evidence, data)
    targets = []
    for item in data["launches"]:
        token = item["token_sha256"]
        second = item["age80"]
        if second["by_nanoton"] is None:
            continue
        launch, _, chain = records[token]
        q = second["demand_replay"]
        require(
            q["offline_replay"]
            and not (q["live"] or q["execution_allowed"] or q["used_in_policy"])
            and q["age_from"] == 85
            and q["age_until_exclusive"] == END
            and all(0 <= q[k] <= 1 for k in METHODS)
            and iso(launch["activation_utc"]) == item["utc"],
            "Mismatched recovered demand",
        )
        targets.append(
            {
                "token_sha256": token,
                "t0": launch["activation_utc"],
                "prefix_chain": chain,
                "receipt": second["sha256"],
                "forecast": {
                    k: q[k]
                    for k in (*METHODS, "fit", "process_fit", "weights_precede_launch")
                },
            }
        )
    require(
        len(targets) == len(records) == data["confirmed_forecasts80"]
        and {t["token_sha256"] for t in targets} == records.keys(),
        "Missing or extra launch",
    )
    plan = {
        "schema": SCHEMA,
        "activations": data["activations"],
        "ledgers": [data["ledger15"], data["ledger80"]],
        "targets": targets,
        "ready_at": max((t["t0"] + AGE for t in targets), default=0),
        **SAFE,
    }
    return plan, records


def same_location(source, dest):
    return source == dest or source in dest.parents or dest in source.parents


def request(target, launch):
    t0 = target["t0"]
    return {
        "kind": "check_external_demand",
        "account": launch["account"],
        "query_from": t0,
        "query_to_exclusive": t0 + END,
        "limit": 1000,
    }


def _proof(meta, body, start, token):
    return {
        "token_sha256": token,
        "started": start,
        "ended": meta["wire_finished"],
        "encoding": meta.get("encoding"),
        "status": meta.get("status"),
        "ok": meta.get("status") == 200 and meta.get("wire_error") is None,
        "error": meta.get("wire_error") is not None,
        "retry_after": meta.get("retry_after"),
        "bytes": len(body),
        "sha256": sha(body),
    }


def path(folder, i):
    return folder / "pages" / f"{i:06d}.bin"


def download(plan, records, dest, transport):
    # All endpoints and query clocks are derived from the verified old log.
    proofs = []
    total = 0
    due = 0
    failures = 0

    def collect():
        nonlocal due, failures, total
        for t in plan["targets"]:
            token = t["token_sha256"]
            launch = records[token][0]
            job = request(t, launch)
            url = io.request_url(
                launch["account"], job["query_from"], job["query_to_exclusive"], 1000
            )
            for _ in range(2):
                for _ in range(TRIES):
                    if (
                        total + io.MAX_BODY + 1 > w.LIMIT
                        or len(proofs) >= io.MAX_REQUESTS
                    ):
                        return "size_limit"
                    while (delay := due - time.monotonic_ns()) > 0:
                        time.sleep(delay / NS)
                    start = w.stamp()
                    require(
                        w.utc(start) >= plan["ready_at"] * NS,
                        "Too early to query closed window",
                    )
                    meta, body = transport(url, io.HTTP_BUDGET)
                    item = _proof(meta, body, start, token)
                    total += len(body)
                    if item["ok"]:
                        io.publish_once(path(dest, len(proofs) + 1), body)
                    proofs.append(item)
                    pause, failures = w.backoff(meta, failures)
                    if pause is None:
                        return "access_denied"
                    if pause > WAIT_LIMIT:
                        return "long_backoff"
                    due = w.mono(meta["wire_finished"]) + max(io.GAP, pause)
                    if item["ok"]:
                        break
                else:
                    return "transport"
        return "finished"

    try:
        reason = collect()
    except KeyboardInterrupt:
        reason = "interrupted"
    return {
        "schema": SCHEMA,
        "plan": sha(encode(plan)),
        "requests": proofs,
        "stop": reason,
        **SAFE,
    }


def _verify_pages(folder, plan, records, log):
    require(
        log["schema"] == SCHEMA
        and log["plan"] == sha(encode(plan))
        and all(log[k] == v for k, v in SAFE.items())
        and log["stop"]
        in (
            "finished",
            "interrupted",
            "transport",
            "access_denied",
            "long_backoff",
            "size_limit",
        )
        and len(log["requests"]) <= io.MAX_REQUESTS,
        "Wrong demand receipt",
    )
    groups = {t["token_sha256"]: [] for t in plan["targets"]}
    pos = total = previous = attempts = failures = 0
    terminal = None
    opening = None
    for i, proof in enumerate(log["requests"], 1):
        require(terminal is None and pos < len(plan["targets"]), "Extra follow-up")
        t = plan["targets"][pos]
        token = t["token_sha256"]
        started = proof["started"]
        ended = proof["ended"]
        count = proof["bytes"]
        if opening is None:
            opening = started
        attempts += 1
        require(
            proof["token_sha256"] == token
            and attempts <= TRIES
            and w.mono(started) >= previous
            and w.mono(ended) >= w.mono(started)
            and w.utc(ended) >= w.utc(started) >= plan["ready_at"] * NS
            and type(count) is int
            and 0 <= count <= io.MAX_BODY + 1
            and observer.drift(started, opening) <= w.DRIFT
            and observer.drift(ended, opening) <= w.DRIFT
            and type(proof["error"]) is bool
            and proof["ok"] is (proof["status"] == 200 and not proof["error"]),
            "Wrong confirmation order, time or size",
        )
        pause, failures = w.backoff(
            {
                "status": proof["status"],
                "wire_error": "failed" if proof["error"] else None,
                "retry_after": proof["retry_after"],
                "wire_finished": ended,
            },
            failures,
        )
        if pause is None:
            terminal = "access_denied"
        elif pause > WAIT_LIMIT:
            terminal = "long_backoff"
        elif attempts == TRIES and not proof["ok"]:
            terminal = "transport"
        previous = w.mono(ended) + max(io.GAP, pause or 0)
        total += count
        require(total <= w.LIMIT, "Follow-up byte limit")
        if not proof["ok"]:
            continue
        attempts = 0
        file = path(folder, i)
        require(
            proof["status"] == 200
            and file.resolve() == file
            and file.is_file()
            and file.stat().st_size == count,
            "Changed reply",
        )
        body = file.read_bytes()
        require(sha(body) == proof["sha256"], "Follow-up bytes changed")
        groups[token].append((body, proof))
        if len(groups[token]) == 2:
            pos += 1
    if log["stop"] == "finished":
        require(
            pos == len(plan["targets"]) and terminal is None, "Incomplete follow-up"
        )
    elif log["stop"] == "size_limit":
        require(
            total + io.MAX_BODY + 1 > w.LIMIT
            or len(log["requests"]) >= io.MAX_REQUESTS,
            "Unexpected limit",
        )
    elif log["stop"] != "interrupted":
        require(log["stop"] == terminal, "Wrong failure code")
    return groups


def metrics(rows):
    if not rows:
        return {"n": 0, "hits": 0, "observed": None, "methods": None}
    hits = [int(r["outcome"]["external_buys"] > 0) for r in rows]
    methods = {}
    for name in METHODS:
        p = [r["forecast"][name] for r in rows]
        methods[name] = {
            "mean": math.fsum(p) / len(rows),
            "brier": math.fsum((prob - y) ** 2 for prob, y in zip(p, hits, strict=True))
            / len(rows),
        }
    return {
        "n": len(rows),
        "hits": sum(hits),
        "observed": sum(hits) / len(rows),
        "methods": methods,
    }


def _classify(launch, tape, chain, pages):
    from . import settled_demand

    return settled_demand.inspect(launch, tape, chain, pages)


def report(folder, plan, records, *, collected=False):
    require(folder.resolve() == folder and folder.is_dir(), "No such follow-up")
    for name in ("plan.json", "receipts.json", "complete.json"):
        file = folder / name
        require(
            file.resolve() == file
            and file.is_file()
            and file.stat().st_size <= io.MAX_BODY,
            "Changed metadata",
        )
    require(
        (folder / "plan.json").read_bytes() == encode(plan),
        "Forecast or session changed",
    )
    raw = (folder / "receipts.json").read_bytes()
    receipt = json.loads(raw)
    require(
        sha(raw) == read(folder / "complete.json")["receipt_sha256"], "Changed ledger"
    )
    replies = _verify_pages(folder, plan, records, receipt)
    rows = []
    for t in plan["targets"]:
        token = t["token_sha256"]
        launch, tape, chain = records[token]
        pair = replies[token]
        info = None
        reason = "incomplete"
        if len(pair) == 2:
            try:
                meta = request(t, launch)
                pages = [
                    io.decode_body(body, {**proof, **meta}) for body, proof in pair
                ]
                info = _classify(launch, tape, chain, pages)
            except (ValueError, TypeError, KeyError, IndexError, *w.PARSE_ERRORS):
                reason = "invalid_or_inconsistent"
            else:
                reason = None
        rows.append({**t, "outcome": info, "missing": reason})
    closed = [r for r in rows if r["outcome"] is not None]
    prior = [r for r in closed if r["forecast"]["weights_precede_launch"]]
    return {
        "schema": SCHEMA,
        "ledger": sha(raw),
        "ready": True,
        "stop": receipt["stop"],
        "activations": plan["activations"],
        "confirmed80": len(rows),
        "missing": len(rows) - len(closed),
        "all_replayed": metrics(closed),
        "prior_weights": metrics(prior),
        "rows": rows,
        "network_requests": len(receipt["requests"]) if collected else 0,
        "archived_requests": len(receipt["requests"]),
        **SAFE,
    }


def run(source, dest, collect=False):
    require(not same_location(source, dest), "Use separate sibling folders")
    plan, records = load_session(source)
    if collect:
        if time.time_ns() < plan["ready_at"] * NS:
            return {
                "schema": SCHEMA,
                "ready": False,
                "retry_utc": iso(plan["ready_at"]),
                "network_requests": 0,
                **SAFE,
            }
        require(not dest.exists() and dest.resolve() == dest, "Expected a new folder")
        reader = io.exclusive_reader() if plan["targets"] else contextlib.nullcontext()
        with reader:
            dest.mkdir(mode=0o700, parents=True, exist_ok=False)
            (dest / "pages").mkdir(mode=0o700)
            io.publish_once(dest / "plan.json", encode(plan))
            transport = io.http_transport(time) if plan["targets"] else None
            log = download(plan, records, dest, transport)
            raw = encode(log)
            io.publish_once(dest / "receipts.json", raw)
            io.publish_once(
                dest / "complete.json", encode({"receipt_sha256": sha(raw)})
            )
    return report(dest, plan, records, collected=collect)


def describe(q):
    if not q["ready"]:
        yield f"История ещё не закрыта. Повторите после {q['retry_utc']}. Запросов не было."
        return
    yield f"Остановка · {q['stop']} · активаций {q['activations']} · с двумя подтверждениями +80 с {q['confirmed80']} · без результата {q['missing']}"
    yield "Спрос · хотя бы одна исполненная покупка с другого адреса в [85, 245) с."
    for row in q["rows"]:
        p = row["forecast"]
        outcome = row["outcome"]
        label = (
            "нет подтверждения"
            if outcome is None
            else f"покупок {outcome['external_buys']}"
        )
        mode = (
            "веса уже были готовы"
            if p["weights_precede_launch"]
            else "веса появились позже"
        )
        yield f"{iso(row['t0'])} · {row['token_sha256'][:12]} · смесь {p['blended_probability']:.2%} · {label} · {mode}"
    for key, title in (
        ("prior_weights", "Только с заранее готовыми весами"),
        ("all_replayed", "Все проверенные примеры"),
    ):
        m = q[key]
        if not m["n"]:
            yield f"{title} · нет примеров."
        else:
            scores = m["methods"]
            yield f"{title} · спрос у {m['hits']} из {m['n']} · ошибка Брайера регрессии {scores['probability']['brier']:.5f}, смеси {scores['blended_probability']['brier']:.5f}."
    yield "Спрос пересчитан по первым 80 секундам. В исходном журнале этого прогноза не было."
    yield "Два совпавших ответа не доказывают полноту индекса. Доход и исполнение ордера не оцениваются."
