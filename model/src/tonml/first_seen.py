"""Bounded read-only history of launch accounts. Network access only with --toncenter.

Store the previous transaction link, index hash, amounts and times, with hashed account
identifiers. The original response and its message contents never go to disk.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import time
from collections import Counter
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .core import HOME, digest, encode, read, require, save, utc
from .inference import decode
from .mark_plan import SOURCE_DIRS
from .mark_runtime import SPLITS, TABLES
from .public_reader import exclusive_reader
from .verify import lines, table

ROOT = HOME / "participants"
PLAN = "c7b68d6a06e4a56d83110ea73b9dd4fc2422b912afedb2df08a890d275044910"
API = "https://toncenter.com/api/v3/transactions"
PAUSE = 2.0
LIMIT = 1_000_000
EARLY_END = utc("2026-11-28")
LATE_START = utc("2026-12-13")
LATEST = utc("2026-12-28")
LEDGER = ROOT / "requests.jsonl"
FINISHED = ROOT / "origins.json"


def plan():
    doc = read(ROOT / "plan.json", PLAN)
    require(doc["inputs"] == digest(TABLES / "index.json"), "Changed participant cohort")
    return doc


def tag(a):
    require(type(a) is str and re.fullmatch(r"(?:0|-1):[0-9A-Fa-f]{64}", a), "Invalid address")
    return hashlib.sha256(a.upper().encode()).hexdigest()


def roster():
    """Only origin addresses and Factory cutoffs from immutable on-chain inputs. No future movements."""
    plan()
    index = read(TABLES / "index.json")
    target = {}
    seen = set()
    for k in ("development", *SPLITS):
        path = TABLES / (k + "_features.csv")
        require(index["files"][path.name] == digest(path), "Unexpected prelaunch table")
        for r in table(path):
            a = r["jetton"]
            require(a not in target, "Repeated launch")
            target[a] = int(r["factory_utc"])
    owners = {}

    def add(l):
        a = l["account"]
        if a not in target:
            return
        t = target[a]
        require(
            t <= l["activation_utc"]
            and ("factory_tx" not in l or t == l["factory_tx"]["chain_utc"])
            and a not in seen
            and t < LATEST,
            "Inconsistent deployment",
        )
        seen.add(a)
        key = l["request_sender"].upper()
        owner = tag(key)
        if owner in owners:
            t = min(t, owners[owner][1])
        owners[owner] = (key, t)

    for name, folder in zip(("jun_jul", "aug_nov"), SOURCE_DIRS, strict=True):
        doc = read(folder / "manifest.json", index["sha256_sources"][name])
        require(doc["files"]["launches.jsonl"] == digest(folder / "launches.jsonl"), "Bad launch list")
        for l in lines(folder / "launches.jsonl"):
            add(l)
    for k in ("dec13", "dec24"):
        path = TABLES / (k + "_prefixes.jsonl")
        require(digest(path) == index["files"][path.name], "Wrong launch selection")
        for p in lines(path):
            add(p["launch"])
    require(seen == set(target), "Lost launch history")
    return dict(sorted(owners.items()))


def intervals(t):
    require(1 < t < LATEST and (t < EARLY_END or t >= LATE_START), "Invalid prelaunch time")
    rows = [(1, min(t, EARLY_END))]
    if t > LATE_START:
        rows.append((LATE_START, t))
    return rows


def txhash(value):
    out = base64.b64decode(value, validate=True)
    require(len(out) == 32, "Invalid transaction reference")
    return out.hex()


def project(data, account, start, stop):
    owner = tag(account)
    rows = data["transactions"]
    require(type(rows) is list and len(rows) <= 1, "Non-unique first response")
    if not rows:
        return dict(status="empty")
    r = rows[0]
    t = r["now"]
    require(
        owner == tag(r["account"])
        and type(t) is int
        and start <= t < stop
        and r["finality"] == "finalized"
        and r["emulated"] is False
        and int(r["lt"]) > 0,
        "Invalid source transaction",
    )
    prev = int(r["prev_trans_lt"])
    h = txhash(r["prev_trans_hash"])
    require((prev == 0) == (h == "0" * 64) and 0 <= prev < int(r["lt"]), "Invalid predecessor")
    item = dict(timestamp=t, hash=txhash(r["hash"]), lt=int(r["lt"]), prev_lt=prev, prev_hash=h)
    if prev != 0:
        return dict(status="previous_missing", **item)
    msg = r.get("in_msg") or {}
    amount = None
    if msg.get("source") and msg.get("value") is not None and not msg.get("bounced"):
        require(tag(msg["destination"]) == owner, "Transfer for a different account")
        amount = int(msg["value"])
        require(0 <= amount < 2**120, "Invalid amount")
    return dict(status="first", amount=amount, **item)


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def get(opener, account, start, stop):
    args = dict(account=account, sort="asc", limit=1, offset=0, start_utime=start, end_utime=stop - 1)
    req = Request(
        API + "?" + urlencode(args),
        headers={
            "User-Agent": "TON-ML-History-Research/1.0",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        },
    )
    with opener.open(req, timeout=22) as response:
        require(
            response.status == 200
            and response.headers.get_content_type() == "application/json"
            and response.headers.get("Content-Encoding", "identity").lower() == "identity",
            "Unexpected response",
        )
        raw = response.read(LIMIT + 1)
    require(0 < len(raw) <= LIMIT, "Invalid response length")
    return dict(
        result=project(decode(raw), account, start, stop),
        bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def prior(log):
    done = {}
    ready = 0
    traffic = 0
    for i, r in enumerate(log, 1):
        require(
            r["seq"] == i
            and r["start_ns"] >= ready
            and r["end_ns"] >= r["start_ns"]
            and r["ready_ns"] >= r["start_ns"] + int(PAUSE * 1e9),
            "Bad request chronology",
        )
        ready = r["ready_ns"]
        k = r["owner"], r["start"], r["stop"]
        require(k not in done, "Attempted to overwrite a valid response")
        if "result" in r:
            require(
                0 < r["bytes"] <= LIMIT
                and r["result"]["status"] in ("first", "previous_missing", "empty"),
                "Invalid evidence",
            )
            done[k] = r["result"]
            traffic += r["bytes"]
        elif r.get("denied"):
            raise ValueError("Access denied. Collection stopped")
    return done, ready, traffic


def audit(log, owners):
    records, _, traffic = prior(log)
    entries = {}
    for owner, cutoff in owners.items():
        for start, stop in intervals(cutoff):
            result = records.pop((owner, start, stop))
            if result["status"] != "empty":
                break
        if result["status"] == "first":
            require(
                0 < result["timestamp"] < cutoff
                and result["prev_lt"] == 0
                and result["prev_hash"] == "0" * 64,
                "Unverified first activity",
            )
        entries[owner] = result
    require(not records, "Unexpected accounts in first-transaction archive")
    return dict(
        plan=PLAN,
        requests=len(log),
        responses=sum("result" in r for r in log),
        bytes=traffic,
        status=dict(Counter(r["status"] for r in entries.values())),
        cutoffs=owners,
        entries=entries,
    )


def verify():
    plan()
    obj = read(FINISHED)
    require(obj["ledger"] == digest(LEDGER), "Unexpected account log")
    out = audit(lines(LEDGER), obj["cutoffs"])
    require(dict(**out, ledger=digest(LEDGER)) == obj, "Changed creator history")
    return obj


def collect(maximum):
    require(1 <= maximum <= 5500, "Invalid GET budget")
    if FINISHED.exists():
        return verify()
    owners = roster()
    require(len(owners) <= 4000, "Unexpected owner count")
    dates = {a: t for a, (_, t) in owners.items()}
    require(ROOT.resolve() == ROOT and LEDGER.resolve() == LEDGER, "Refusing redirected archive")
    logs = lines(LEDGER) if LEDGER.is_file() else []
    done, ready, traffic = prior(logs)
    print("Creators", len(owners), "complete requests", len(done), flush=True)
    opener = build_opener(LocalOnly)
    failures = 0
    with exclusive_reader(), LEDGER.open("ab") as ledger:
        for i, (owner, (account, t)) in enumerate(owners.items(), 1):
            for start, stop in intervals(t):
                k = owner, start, stop
                while k not in done:
                    require(
                        maximum > 0 and len(logs) < 6000 and traffic < 150_000_000,
                        "GET budget used. Resume manually.",
                    )
                    while time.time_ns() < ready:
                        time.sleep(max(0, (ready - time.time_ns()) / 1e9))
                    begin = time.time_ns()
                    maximum -= 1
                    item = dict(owner=owner, start=start, stop=stop, seq=len(logs) + 1, start_ns=begin)
                    delay = 0
                    try:
                        response = get(opener, account, start, stop)
                    except (HTTPError, URLError, TimeoutError, HTTPException, OSError) as exc:
                        code = exc.code if isinstance(exc, HTTPError) else None
                        failures += 1
                        delay = min(180, 3 * 2 ** (failures - 1))
                        if code == 429:
                            limit = exc.headers.get("Retry-After", "")
                            delay = max(delay, 120, int(limit) if limit.isdigit() else 0)
                        item.update(
                            error=type(exc).__name__,
                            http=code,
                            denied=code is not None and code not in (408, 429, 500, 502, 503, 504),
                        )
                    else:
                        item.update(**response)
                        done[k] = response["result"]
                        traffic += response["bytes"]
                        failures = 0
                    end = time.time_ns()
                    ready = max(end + delay * 10**9, begin + int(PAUSE * 10**9))
                    item.update(end_ns=end, ready_ns=ready)
                    ledger.write(encode(item))
                    ledger.flush()
                    logs.append(item)
                    if "error" in item:
                        print("Transient or denied", len(logs), item["error"], item["http"], flush=True)
                        require(not item["denied"] and failures < 6, "Stopped after failed read")
                if done[k]["status"] != "empty":
                    break
            if i % 100 == 0 or i in (1, 5, 10) or i == len(owners):
                print(
                    "Verified",
                    i,
                    "of",
                    len(owners),
                    "GET attempts",
                    len(logs),
                    "response bytes",
                    traffic,
                    flush=True,
                )
    result = audit(logs, dates)
    save(FINISHED, dict(**result, ledger=digest(LEDGER)))
    return verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toncenter", action="store_true")
    parser.add_argument("--max-requests", default=500, type=int)
    args = parser.parse_args()
    res = collect(args.max_requests) if args.toncenter else verify()
    print("Verified", res["status"], "GET attempts", res["requests"], "bytes", res["bytes"])
