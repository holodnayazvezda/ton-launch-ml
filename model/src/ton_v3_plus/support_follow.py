"""One sealed hour per group. No tuning. Forecasting uses numerical prefix states only."""

import argparse
import gzip
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import cash_data, cash_report, flow_fit
from . import support_design as d
from . import support_study as s
from .sources import HOME, check_write

PIN = "22d97bbe18a5c8def06a129c40da2048edc08d0460a0c62140856acd1a61404a"


def phase(sample):
    spec = read(d.PLAN, s.PLAN)
    if sample == "smoke":
        return (
            "late",
            read(HOME / "forward/protocol.json")["before"],
            HOME / "forward/before.json",
        )
    if sample == "extra":
        return "extra", [spec["future"]["extra"]], HOME / "extension_hour/after.json"
    return "future", [spec["future"]["first"]], HOME / "forward/after.json"


def capture(sample):
    from ton_v2 import holdout

    from . import forward, late, support_source

    group, slots, parent = phase(sample)
    master = read(parent)
    raw = cash_data.OUT / (group + ".json.gz")
    packed = json.loads(gzip.decompress(raw.read_bytes()))
    if sample == "smoke":
        require(digest(raw) == cash_report.LATE, "Historical cash")
    else:
        require(
            packed["source"] == digest(parent) and slots == packed["slots"][-1:],
            "Different cash archive",
        )
    rule = read(d.PREDICTION, PIN)
    states = {}
    for slot in slots:
        info = master["windows"][slot]
        if info["state"] != "sealed":
            require(info["state"] == "empty", "Unusable hour")
            continue
        root = forward.W.directory(slot)
        data, _ = forward.W.verified_seal(root, info["commit"])
        if sample != "smoke":
            require(
                all(
                    o["factory_tx"]["chain_utc"] * 10**9 > rule["time_ns"]
                    for o in data.observations
                ),
                "Projection registered too late",
            )
        a = support_source.states(
            (early, view) for o, early, view in holdout.stream(root, data)
        )
        require(not states.keys() & a.keys(), "Duplicate")
        states.update(a)
    data = late.windows({"windows": {k: master["windows"][k] for k in slots}})
    cases = support_source.align(states, data)
    if sample == "smoke":
        joined = []
        for name, sha in late.PINS.items():
            prior = read(HOME / name, sha)
            if name == "forward/before.json":
                joined.extend(data)
            else:
                file = (
                    "earlier_439.jsonl"
                    if name == "earlier_439.json"
                    else "bridge/checked.jsonl"
                )
                joined.extend(late.rows(HOME / file, prior["archive"]))
        joined.sort(key=lambda r: (r["t0"], r["token"]))
        mapping = {r["token"]: i for i, r in enumerate(joined)}
        ids = [mapping[r["token"]] for r in data]
    else:
        ids = list(range(packed["total"] - len(data), packed["total"]))
    affected = {q: r for q, r in zip(ids, data, strict=True)}
    for r in packed["rows"]:
        rec = affected.get(r["id"])
        if rec is not None:
            k = str(s.partition.SIZES[r["j"]])
            require(
                rec["t0"] == r["t"]
                and rec["fee"] == r["fee"]
                and rec["scores"][k]["law"] == r["law"],
                "Misaligned late head",
            )
    out = {
        "time": PIN,
        "sample": sample,
        "slots": slots,
        "parent": digest(parent),
        "cash": digest(raw),
        "ids": ids,
        "states": cases,
        "code": digest(__file__),
        "execution_allowed": False,
        "promotion": False,
    }
    return check_write(d.OUT / sample / "inputs.json", encode(out, pretty=True))


def replay(sample):
    require(s.lock(True) == PIN, "Different weights")
    group, slots, parent = phase(sample)
    source = d.OUT / sample / "inputs.json"
    payload = read(source)
    raw = cash_data.OUT / (group + ".json.gz")
    require(
        payload["time"] == PIN
        and payload["sample"] == sample
        and payload["slots"] == slots
        and payload["cash"] == digest(raw)
        and payload["parent"] == digest(parent)
        and payload["code"] == digest(__file__),
        "Changed archive",
    )
    packed = json.loads(gzip.decompress(raw.read_bytes()))
    require(len(payload["ids"]) == len(set(payload["ids"])), "Repeat profile")
    states = dict(zip(payload["ids"], payload["states"], strict=True))
    ref, _, _ = cash_report.load(group, False)
    use = np.isin(ref["id"], list(states))
    subset = {k: x[use] for k, x in ref.items()}
    rows = [r for r in packed["rows"] if r["id"] in states]
    values, floors, supported = s.c.parameters(rows, cash_data.model()[1], states)
    s.baseline(values, subset)
    result = s.summarize(subset, values, s.truth(rows), floors, supported, False, False)
    return {
        "protocol": PIN,
        "inputs": digest(source),
        "sample": sample,
        "total": len(states),
        "metrics": result,
        "execution_allowed": False,
        "promotion": False,
    }


def run(sample, verify):
    output = d.OUT / sample / "report.json"
    if not verify:
        print(capture(sample))
    doc = replay(sample)
    if verify:
        flow_fit.close(doc, read(output))
        print("verified", digest(output))
    else:
        print(check_write(output, encode(doc, pretty=True)))
    a = doc["metrics"]["all"]
    print(
        sample,
        doc["total"],
        a["n"],
        a.get("inside_gap"),
        [z["crps"] for z in a.get("arms", {}).values()],
    )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    p = argparse.ArgumentParser()
    p.add_argument("sample", choices=("first", "extra", "smoke"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.sample, args.verify)
