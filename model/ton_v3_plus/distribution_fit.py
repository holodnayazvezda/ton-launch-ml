"""One CPU forest fit. User-side refitting needs only the portable training data."""

from __future__ import annotations

import gzip
import json
import sys
import time
from hashlib import sha256

from tonml.core import digest, encode, iso, read, require

from . import distribution as serve
from . import partition
from .sources import check_write

PLAN = "6e885d0cfdf2be3432131855212c6da930ec6c09160fefacad04049e77207645"


def new_tree(cfg, group, x, y, rng):
    import numpy as np
    from sklearn.tree import ExtraTreeRegressor

    g = rng.permutation(np.unique(group))
    structure = np.flatnonzero(np.isin(group, g[: len(g) // 2]))
    estimate = np.flatnonzero(np.isin(group, g[len(g) // 2 :]))
    require(
        len(structure) + len(estimate) == len(x)
        and not set(group[structure]) & set(group[estimate]),
        "Issuer leakage",
    )
    reg = ExtraTreeRegressor(
        splitter="random",
        criterion="squared_error",
        max_features=cfg["max_features"],
        min_samples_leaf=cfg["min_samples_leaf"],
        max_depth=cfg["depth"],
        random_state=int(rng.integers(2**30)),
    )
    reg.fit(x[structure], y[structure])
    tree = reg.tree_
    path = reg.decision_path(x[estimate]).tocsc()
    parents = {}
    for i in range(tree.node_count):
        if tree.feature[i] >= 0:
            parents[int(tree.children_left[i])] = i
            parents[int(tree.children_right[i])] = i
    records = []
    backoff = 0
    for i in range(tree.node_count):
        if tree.feature[i] >= 0:
            records.append(
                [
                    int(tree.feature[i]),
                    float(tree.threshold[i]),
                    int(tree.children_left[i]),
                    int(tree.children_right[i]),
                ]
            )
            continue
        node = i
        while path.indptr[node + 1] - path.indptr[node] < cfg["min_neighbors"]:
            node = parents[node]
        backoff += int(i != node)
        members = estimate[path.indices[path.indptr[node] : path.indptr[node + 1]]]
        require(
            len(members) >= cfg["min_neighbors"] and set(members) <= set(estimate),
            "Label source",
        )
        records.append([-1, sorted(members.tolist())])
    # Compare every training traversal with the native tree, not just leaves with responses.
    leaves = reg.apply(x)
    for v, want in zip(x, leaves, strict=True):
        row = serve.inputs(v)
        node = 0
        while records[node][0] >= 0:
            f, t, l, r = records[node]
            node = l if row[f] <= t else r
        require(node == want, "Portable/native traversal mismatch")
    return records, backoff


def train(cfg, features, groups, states):
    import numpy as np
    from threadpoolctl import threadpool_limits

    x = np.array(features, dtype=np.float64)
    group = np.array(groups, dtype=np.int32)
    y = np.array(
        [
            [
                y
                for (net, mask), size in zip(row, partition.SIZES, strict=True)
                for y in (net / size, *[int((mask >> j) & 1) for j in range(6)])
            ]
            for row in states
        ],
        float,
    )
    require(
        x.shape == (847, 8)
        and y.shape == (847, 28)
        and len(group) == len(x)
        and sorted(set(groups)) == list(range(524))
        and np.isfinite(x).all(),
        "Input drift",
    )
    rng = np.random.default_rng(cfg["seed"])
    trees = []
    n = 0
    with threadpool_limits(limits=1):
        for _ in range(cfg["count"]):
            t, backoff = new_tree(cfg, group, x, y, rng)
            trees.append(t)
            n += backoff
    model = {
        "view": serve.VIEW,
        "config": cfg,
        "issuer_count": len(set(groups)),
        "group": groups,
        "trees": trees,
        "states": states,
        "order": [serve.indices(states, j) for j in range(4)],
        "fields": partition.FIELDS,
        "sizes": partition.SIZES,
        "backoff_leaves": n,
    }
    serve.validate_support(model)
    return model


def compact(r):
    from . import ordinal_fit

    result = []
    for stake in partition.SIZES:
        lab = r["sizes"][str(stake)]["pre_entry"]
        y, _ = ordinal_fit.target(stake, lab)
        code = sum(int(y[k]) << i for i, k in enumerate(partition.FIELDS))
        result.append([min(stake, lab["stressed"]), code])
    return result


def estimate():
    import numpy as np
    import sklearn

    from ton_v2 import corpus

    from . import distribution_design as d
    from . import ordinal_design as od
    from . import second_view

    sys.addaudithook(corpus.offline)
    require(d.lock() == PLAN, "Modified plan")
    plan = read(d.PLAN, PLAN)
    require(digest(od.TRAIN) == plan["train_sha"], "Unpinned input")
    second_view.verify()
    raw = list(map(json.loads, od.TRAIN.read_bytes().splitlines()))
    require(
        len({r["token"] for r in raw}) == 847
        and all(
            iso(r["t0"])[:10] == r["day"]
            and "2026-12-13" <= r["day"] < "2026-12-28"
            and r["fee_bps"] == 300
            for r in raw
        ),
        "Training boundary",
    )
    ids = {}
    groups = [ids.setdefault(v["issuer"], len(ids)) for v in raw]
    states = [compact(r) for r in raw]
    features = [r["features"] for r in raw]
    model = train(plan["tree"], features, groups, states)
    raw_model = encode(model)
    version = check_write(d.MODEL, gzip.compress(raw_model, mtime=0))
    now = read(d.RECEIPT)["time_ns"] if d.RECEIPT.exists() else time.time_ns()
    require(
        plan["time_ns"] <= now < plan["additional_hours"]["start"] * 10**9, "Late fit"
    )
    receipt = {
        "time_ns": now,
        "time_utc": iso(now // 10**9),
        "plan": PLAN,
        "train_end_latest_plus245": iso(max(r["t0"] for r in raw) + 245),
        "code": digest(__file__),
        "serving": digest(serve.__file__),
        "source": plan["train_sha"],
        "sha256": version,
        "payload": sha256(raw_model).hexdigest(),
        "features": sha256(encode(features)).hexdigest(),
        "issuer_count": model["issuer_count"],
        "cases": len(features),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "backoff_leaves": model["backoff_leaves"],
        "native_routes_checked": len(features) * len(model["trees"]),
        "execution_allowed": False,
        "promotion": False,
    }
    print(check_write(d.RECEIPT, encode(receipt, pretty=True)), receipt)


if __name__ == "__main__":
    estimate()
