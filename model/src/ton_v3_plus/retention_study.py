"""Paired, fee-specific risk comparison against V3. No new scores are fitted."""

from __future__ import annotations

import argparse
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require, utc

from . import demand_check, flow_fit, resolution
from . import flow_design as f
from . import retention_design as d
from .sources import HOME, check_write

PLAN = "89d896268c9b857b3d79b9033f9542a50be90261d198e109c537a4bf2057719e"
INDEX = "6deda245a1790825ca1be5657e1e9aad6b95d6e4fb8c16d120a80d2222a9ce9c"


def link():
    require(d.register() == PLAN, "Bad precommit")
    pairs = read(d.INDEX, INDEX)
    require(
        pairs["plan"] == PLAN
        and pairs["flow"] == f.EARLY["test"]
        and pairs["late_digest"] == digest(HOME / "late.json"),
        "Unbound paired data",
    )
    source = flow_fit.evidence()["data"]["15"]["test"]
    old, new = resolution.late_rows()

    def sample(rows):
        return {r["id"]: r for r in rows if r["j"] == 2 and r["fee"] == 300}

    a, b = sample(old), sample(new)
    keep = []
    ids = set()
    rows = set()
    creators = {}
    for i, k in pairs["matches"]:
        p = source[i]
        rec = a[k]
        require(
            p["t0"] == rec["t"] == b[k]["t"]
            and corpus.END <= rec["t"] < utc("2027-01-01")
            and rec["net"] == min(p["net"], 10**9)
            and (rec["net"] <= -200_000_000) == p["y"]["loss20"]
            and k not in ids
            and i not in rows
            and creators.setdefault(p["g"], rec["group"]) == rec["group"],
            "Different forecast or labels",
        )
        keep.append((p, rec, b[k]))
        ids.add(k)
        rows.add(i)
    require(
        len(ids) == len(rows) == len(keep) == 465
        and len(source) == 615
        and len(a) == 473
        and len(creators) == len(set(creators.values()))
        and all(a[k]["t"] >= utc("2027-01-01") for k in set(a) - ids),
        "Unexpected overlap",
    )
    return keep


def summarize(kept, y, models, sel):
    use = [t[0] for t, v in zip(kept, sel, strict=True) if v]
    if not use:
        return {"n": 0}
    actual = y[sel]
    reference = models["v3"][sel]
    loss = (reference - actual) ** 2
    view = demand_check.Compare(use, True, set())
    out = {
        "n": len(use),
        "creators": len(view.groups),
        "losses": int(actual.sum()),
        "arms": {},
    }
    for name, p in models.items():
        fit = p[sel]
        score = (fit - actual) ** 2
        diff = score - loss
        delta = view.compare(score, loss)
        for k in ("prior_creator_n", "prior_creator_delta", "unseen_creator_delta"):
            del delta[k]
        g = np.bincount(view.index, weights=diff)
        keep = ~np.isin(view.index, np.argsort(g, kind="stable")[:10])
        safe = np.clip(fit, 1e-15, 1 - 1e-15)
        out["arms"][name] = {
            "vs_v3": delta,
            "brier": float(score.mean()),
            "predicted": float(fit.mean()),
            "actual": float(actual.mean()),
            "ap": demand_check.precision(actual, fit),
            "log_loss": float(
                -np.mean(actual * np.log(safe) + (1 - actual) * np.log1p(-safe))
            ),
            "equal_issuer_delta": float(np.mean(g / view.counts)),
            "without_best_10_delta": demand_check.avg(diff[keep]),
        }
    return out


def evaluate():
    data = link()
    rows = [r[0] for r in data]
    params = read(f.MODEL)["params"]["15"]["loss20"]
    models = {
        "v3": np.asarray([r[1]["risk"] for r in data]),
        "base": flow_fit.predict(params["base"], rows),
        "retained": flow_fit.predict(params["retained"], rows),
    }
    models["half"] = (models["v3"] + models["retained"]) / 2
    output = {
        "plan": PLAN,
        "pairs": INDEX,
        "algorithm": digest(__file__),
        "execution_allowed": False,
        "promotion": False,
    }
    for version, j in (("current", 1), ("corrected", 2)):
        y = np.asarray([r[j]["net"] <= -200_000_000 for r in data], float)
        buyers = np.asarray([r["f"]["no_buyers"] == 0 for r in rows], bool)
        output[version] = {
            k: summarize(data, y, models, sel)
            for k, sel in (("all", y >= 0), ("buyers", buyers), ("no_buyers", ~buyers))
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        output = evaluate()
    if args.verify:
        flow_fit.close(output, read(d.RESULT))
        print("verified", digest(d.RESULT))
    else:
        print(check_write(d.RESULT, encode(output, pretty=True)))
    for v in ("current", "corrected"):
        z = output[v]["all"]
        print(v, z["n"], z["losses"])
        for k, a in z["arms"].items():
            print(
                k,
                *[
                    round(a[name], 6)
                    for name in (
                        "brier",
                        "ap",
                        "equal_issuer_delta",
                        "without_best_10_delta",
                    )
                ],
                a["vs_v3"]["ci95"],
            )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    main()
