"""One prospective fate, one pre-defined score, all candidate results retained."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from hashlib import sha256

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require

from . import demand_check, grid, ordinal_core
from . import reserve_design as d
from . import reserve_fit as fit
from .sources import check_write

PIN = "e8baa9d5b9e278882f3c6910e95747b4b54e55d876881b3ecbbde137394bbc51"


def verify():
    model = read(d.MODEL, PIN)
    spec = read(d.RULE, fit.PLAN)
    require(
        model["code"] == digest(fit.__file__)
        and model["plan"] == fit.PLAN
        and model["inputs"] == fit.INPUT
        and model["engine"] == digest(ordinal_core.__file__)
        and model["time_ns"] < spec["future"]["start"] * 10**9
        and spec["grid"] == grid.RULE
        and not model["promotion"]
        and not model["execution_allowed"],
        "Reserve predictions",
    )
    return model


def evaluate(model, train, rows, head, *, archived):
    keep = [i for i, row in enumerate(rows) if row["label"] is not None]
    valid = [rows[i] for i in keep]
    retained = [head[i] for i in keep]
    out = {"n": len(rows), "valid": len(keep), "predictions": len(head)}
    require(len(rows) == len(head), "Incomplete predictions")
    if not valid:
        return out
    c = demand_check.Compare(valid, archived, {r["g"] for r in train})
    obs = np.asarray([r["label"] for r in valid], float)
    pnl = np.array([r["net"] / 1e9 for r in valid])
    positive = (pnl > 0).astype(float)
    ref = np.array([r["independent"] for r in retained], float)
    controls = np.array([r["constant"] for r in retained], float)
    samples = {}
    for k in ("constant", "independent", "pooled", "series", "profit"):
        if k == "profit":
            prob = np.array([r[k] for r in retained])
            stats = {}
        else:
            p = np.array([r[k] for r in retained], float)
            binary = (p - obs) ** 2
            prob = p[:, 3]
            stats = {
                "vs_independent": c.compare(binary[:, 3], (ref[:, 3] - obs[:, 3]) ** 2),
                "vs_constant": c.compare(
                    binary[:, 3], (controls[:, 3] - obs[:, 3]) ** 2
                ),
                "by_threshold": dict(zip(d.BASE, binary.mean(0).tolist(), strict=True)),
                "crossings": int((np.diff(p, axis=1) > 0).any(1).sum()),
            }
        stats.update(
            {
                "ap_reserve": demand_check.precision(obs[:, 3], prob),
                "ap_true_positive": demand_check.precision(positive, prob),
                "predicted_average": float(prob.mean()),
            }
        )
        if k != "constant":
            chosen = prob >= model["thresholds"][k]
            yes = demand_check.group(valid, obs[:, 3], prob, chosen)
            yes["cut"] = model["thresholds"][k]
            yes["total_ton"] = float(pnl[chosen].sum())
            yes["net20"] = int((pnl[chosen] >= 0.2).sum())
            stats.update(
                upper=yes, lower=demand_check.group(valid, obs[:, 3], prob, ~chosen)
            )
        samples[k] = stats
    out.update(
        hits=obs.sum(0).astype(int).tolist(),
        outcomes_positive=int(positive.sum()),
        results=samples,
    )
    return out


def assess(sample, refit):
    params = verify()
    train, rows = fit.input_rows()
    if refit:
        rebased, _ = fit.freeze(params["time_ns"])
        require(rebased == params, "Changed training")
    if sample == "record":
        raw = gzip.decompress(d.HEAD.read_bytes())
        require(sha256(raw).hexdigest() == params["predictions"], "Late predictions")
        head = json.loads(raw)
        output = d.REPORT
        check = fit.INPUT
    else:
        folder = d.OUT / ("post" if sample == "future" else "smoke")
        tab = folder / "inputs.json.gz"
        q = json.loads(gzip.decompress(tab.read_bytes()))
        require(
            q["fit"] == PIN
            and q["sample"] == sample
            and (
                sample == "smoke"
                or q["slots"] == read(d.RULE, fit.PLAN)["future"]["slots"]
            ),
            "Different input",
        )
        rows = q["rows"]
        parent = grid.load()[0]
        head = [
            fit.predict(params["params"], parent, r["x"], r["series"]) for r in rows
        ]
        require(sha256(encode(head)).hexdigest() == q["forecasts"], "Prospective drift")
        check = digest(tab)
        output = d.OUT / ("future.json" if sample == "future" else "smoke/report.json")
    with threadpool_limits(limits=1):
        result = evaluate(params, train, rows, head, archived=sample == "record")
    return output, {
        "fit": PIN,
        "code": digest(__file__),
        "sample": sample,
        "metrics": result,
        "inputs": check,
        "execution_allowed": False,
        "promotion": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", choices=("record", "future", "smoke"))
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    file, report = assess(args.sample, args.refit)
    b = encode(report, pretty=True)
    if args.verify:
        require(file.read_bytes() == b, "Report drift")
        print("verified", digest(file))
    else:
        print(check_write(file, b))
    for k, s in report["metrics"].get("results", {}).items():
        upper = s.get("upper", {})
        print(
            k,
            s.get("vs_constant", {}).get("model"),
            s["ap_reserve"],
            s["ap_true_positive"],
            upper.get("hits"),
            upper.get("n"),
            upper.get("total_ton"),
        )


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("Offline only")

    sys.addaudithook(offline)
    main()
