"""Two non-overlapping post-fit challenges. Never rebuild a historical table from test labels."""

import argparse
import gzip
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import cash_report, flow_fit, support_follow
from . import law_design as d
from . import law_math as m
from . import law_study as s
from .sources import check_write

PIN = "5a00a68ee1da8e80eff6e0d22898536111e47903d7a83af19efd265beef31cd3"


def run(sample, verify):
    spec, z, data = s.input_data()
    require(s.lock(spec, z, data, True) == PIN, "Updated conditional law")
    group, slots, parent = support_follow.phase(sample)
    source = support_follow.d.OUT / sample
    a = read(source / "inputs.json")
    b = read(source / "report.json")
    require(
        b["inputs"] == digest(source / "inputs.json")
        and a["slots"] == slots
        and a["parent"] == digest(parent)
        and a["time"] == support_follow.PIN
        and a["sample"] == sample,
        "Source receipt",
    )
    raw = cash_report.OUT / (group + ".json.gz")
    require(digest(raw) == a["cash"], "Changed cash evidence")
    states = dict(zip(a["ids"], a["states"], strict=True))
    ref, _, _ = cash_report.load(group, False)
    use = np.isin(ref["id"], list(states))
    subset = {k: x[use] for k, x in ref.items()}
    if sample != "smoke":
        require(
            slots == [spec["future"][sample]]
            and np.all(subset["t"] > read(d.FREEZE)["time_ns"] // 10**9),
            "Source clock",
        )
    rows = [
        r
        for r in json.loads(gzip.decompress(raw.read_bytes()))["rows"]
        if r["id"] in states
    ]
    values = m.evaluate(rows, states, s.pools(z, data, spec["cutoff"]))
    s.baseline(values, subset)
    result = s.summarize(subset, values, rolling=False, intervals=False)
    require(result["all"]["n"] == b["metrics"]["all"]["n"], "Lost cases")
    doc = {
        "model": PIN,
        "total": len(states),
        "metrics": result,
        "code": digest(__file__),
        "sample": sample,
        "inputs": digest(source / "inputs.json"),
        "promotion": False,
        "execution_allowed": False,
    }
    out = d.OUT / (sample + ".json")
    if verify:
        flow_fit.close(doc, read(out))
        print("verified", digest(out))
    else:
        print(check_write(out, encode(doc, pretty=True)))
    a = result["all"]
    print(
        sample,
        len(states),
        a["n"],
        [v["point"]["crps"] for v in a.get("arms", {}).values()],
    )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    p = argparse.ArgumentParser()
    p.add_argument("sample", choices=("first", "extra", "smoke"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.sample, args.verify)
