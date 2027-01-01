"""Verify the shipped +15 depth estimator against all 2,008 matrix forecasts."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require

from . import (
    anchor_export,
    anchor_math,
    anchor_study,
    anchor_view,
    cash_curve,
    cash_data,
    law_math,
    law_study,
    partition,
    resolution,
)
from .sources import check_write

OUT = anchor_view.OUT / "parity.json"
TARGETS = (-10000, -2000, 0, 500, 2000, 10000)


def check():
    spec, z, states, code = anchor_study.lock(True)
    require(
        code == anchor_view.PIN
        and anchor_export.build()
        == json.loads(
            gzip.decompress((anchor_view.OUT / "depth.json.gz").read_bytes())
        ),
        "Archived depth feature changed",
    )
    bundle, ns = anchor_view.load()
    plans, tables = cash_data.load()
    require(ns > plans["time_ns"], "Chronology")
    pools = law_study.pools(z, states, spec["cutoff"])
    rows, _ = resolution.late_rows()
    grouped = defaultdict(list)
    for r in rows:
        state = states["late"][r["id"]]
        b = anchor_view.bucket(state)
        require(law_math.bucket(state) == b and state[4] == r["fee"], "Depth inputs")
        grouped[r["j"], r["fee"], b].append(r)

    seen, nq, npred = 0, 0, 0
    for (j, fee, b), block in sorted(grouped.items()):
        stake = partition.SIZES[j]
        table = tables[str(stake)]
        fast = bundle[str(stake)]
        nt = pools[j]["nt"]
        edges = np.searchsorted(nt, np.array(TARGETS, dtype=np.int64) * stake // 10000)
        for start in range(0, len(block), 24):
            sample = block[start : start + 24]
            law = np.array([r["law"] for r in sample])
            target = np.array([cash_curve.masses(r["risk"], r["plus"]) for r in sample])
            # Neither the payout nor the reference ROI is needed for the depth law.
            dist, _, shifts = anchor_math.build(
                pools[j], stake, fee, b, law, target, np.zeros(len(sample))
            )
            p = dist[2]
            cdf = np.cumsum(p, axis=1)
            for i, r in enumerate(sample):
                base = table.forecast(fee, r["law"], r["risk"], r["plus"], 2000)
                expected = float(p[i] @ nt) / stake
                require(abs(expected - base["mean_capped_roi"]) < 1e-10, "Mean drift")
                expected_q = [
                    int(nt[np.searchsorted(cdf[i], level)]) for level in (0.1, 0.5, 0.9)
                ]
                for bp, offset in zip(TARGETS, edges, strict=True):
                    result = fast.summary(
                        fee, b, r["law"], dict(base, net_target_bps=bp)
                    )
                    require(
                        result["quantiles_nanoton"] == expected_q
                        and abs(result["shift"] + shifts[i, 0]) < 1e-10
                        and abs(result["p_reach_net"] - float(p[i, offset:].sum()))
                        < 1e-10
                        and not result["execution_allowed"]
                        and not result["used_in_policy"],
                        "Portable payout mismatch",
                    )
                    npred += 1
                seen += 1
                nq += 3
    require(seen == 2008 and nq == 6024 and npred == 12048, "Coverage")
    return {
        "fit": code,
        "predictor": digest(anchor_view.__file__),
        "comparison": digest(__file__),
        "profiles": seen,
        "quantiles": nq,
        "thresholds_bps": list(TARGETS),
        "probabilities": npred,
        "max_allowed_error": 1e-10,
        "exact_integer_quantiles": True,
        "execution_allowed": False,
    }


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        output = check()
    if args.verify:
        require(output == read(OUT), "Evidence mismatch")
        print("verified", digest(OUT))
    else:
        print(check_write(OUT, encode(output, pretty=True)))
    print(output)
