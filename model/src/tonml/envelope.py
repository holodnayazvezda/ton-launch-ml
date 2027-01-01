"""Bounds on hypothetical outcomes from unresolved peer orders, priced in TON.

The probabilities refer to evidence under a conditional response model.
There is no statement about actual execution, and no wallet integration.
"""

from __future__ import annotations

import math
import struct
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from . import strict_probability as r
from .core import HOME, TON, digest, encode, iso, read, require
from .market import market_inputs
from .serving import boundary

BASE = HOME / "envelope"
PLAN = "980427cb7975e413bac5840c066b8cf11c2825f1bbaeb5bc32e14b98d3b3717b"
BLOCKED = "1c6ed33c57b8cc290698885fa7d57c7e24162c1a2b3c72709debddbc40d1eabb"
SEAL = "096fcb0531274c83854bb9790691da1f899970791220c2986256fdda15f99fdd"
PAIRS = tuple((a, b) for a in range(4) for b in range(a, 4))
CLASSES = ("miss", "unsupported", *(f"lo{a}_hi{b}" for a, b in PAIRS))
K = len(CLASSES)
TARGETS = ("positive_low", "positive_high", "up20_low", "up20_high", "down20_low", "down20_high")
TAGS = ("bucket", "ridge", "forest", "hybrid", "memory", "tandem")
TREES = 64
NAMES = (*TARGETS, "unsupported", "miss")


def design():
    spec = read(BASE / "plan.json", PLAN)
    fix = read(BASE / "feasibility.json", BLOCKED)
    require(
        fix["plan"] == PLAN
        and not fix["execution_allowed"]
        and spec["schema"] == "ton-envelope-v1"
        and spec["cost"] == r.COST
        and spec["stake"] == TON
        and spec["bps"] == r.CAP
        and spec["clock"] == [60, 65, 245]
        and tuple(spec["events"]) == TARGETS
        and tuple(spec["methods"]) == TAGS
        and not spec["execution_allowed"]
        and spec["forest"]
        == dict(trees=TREES, seed=6721, structure=0.55, depth=10, leaf=32, shrink=8, variables=0.5)
        and spec["maturity"] == 1025
        and spec["sources"]["reliability"] == r.SEAL,
        "Unregistered response distribution",
    )
    return spec


def category(value):
    require(type(value) is int, "Bounds must be integer nanotons")
    return 0 if 5 * value <= -TON else 1 if value <= 0 else 2 if 5 * value < TON else 3


def label(point):
    lo, hi = point["low_nt"], point["high_nt"]
    if point["status"] == "unknown":
        require(lo is hi is None, "Unsupported path has invented cash")
        return 1
    require(type(lo) is type(hi) is int and lo <= hi, "Invalid cash interval")
    if point["status"] == "miss":
        require(lo == hi == 0, "Miss must have no turnover")
        return 0
    require(
        point["status"] in ("bounded", "strict") and (point["status"] != "strict" or lo == hi),
        "Unrecognized bound status",
    )
    return 2 + PAIRS.index((category(lo), category(hi)))


def target(z):
    require(type(z) is int and 0 <= z < K, "Unknown response state")
    if z == 0:
        return (0, 0, 0, 0, 0, 0, 0, 1)
    if z == 1:
        return (0, 1, 0, 1, 0, 1, 1, 0)
    lo, hi = PAIRS[z - 2]
    return tuple(map(int, (lo >= 2, hi >= 2, lo >= 3, hi >= 3, hi == 0, lo == 0, False, False)))


MATRIX = tuple(target(z) for z in range(K))


def valid(q):
    require(
        len(q) == K
        and all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in q)
        and abs(math.fsum(q) - 1) < 1e-10,
        "Bad interval distribution",
    )
    return q


def summarize(q):
    valid(q)
    rates = {
        key: min(1.0, math.fsum(v for v, y in zip(q, MATRIX, strict=True) if y[i]))
        for i, key in enumerate(NAMES)
    }
    for k in ("positive", "up20", "down20"):
        require(
            rates[k + "_low"] <= rates[k + "_high"] and rates[k + "_high"] <= 1 - rates["miss"] + 1e-12,
            "Incorrect interval",
        )
    require(
        rates["up20_low"] <= rates["positive_low"]
        and rates["up20_high"] <= rates["positive_high"]
        and rates["positive_low"] + rates["down20_high"] <= 1 + 1e-12
        and rates["positive_high"] + rates["down20_low"] <= 1 + 1e-12,
        "Inconsistent signs",
    )
    return rates


def validate(model):
    require(
        model["plan"] == PLAN
        and model["blocked_plan"] == BLOCKED
        and model["execution_allowed"] is False
        and 0 < model["n"] <= 14315
        and model["latest"] <= model["cutoff"] <= r.FINAL
        and len(model["buckets"]) == 12,
        "Unexpected interval model",
    )
    q = valid(model["blocked"])
    require(sum(q[2:]) == 0 and 0 < q[0] < 1, "Impossible blocked probabilities")
    for p in model["buckets"]:
        valid(p)
    n = len(r.FEATURES)
    linear = model["ridge"]
    require(
        len(linear["center"]) == len(linear["sd"]) == n
        and len(linear["bias"]) == len(linear["weights"]) == K
        and all(len(w) == n and all(math.isfinite(x) for x in w) for w in linear["weights"])
        and all(math.isfinite(v) for v in linear["bias"] + linear["center"])
        and all(math.isfinite(v) and v > 0 for v in linear["sd"]),
        "Malformed response layer",
    )
    for key in ("forest", "memory"):
        if key == "memory" and key not in model:
            continue
        require(len(model[key]) == TREES, "Changed tree count")
        for tree in model[key]:
            queue = [(0, 0)]
            seen = set()
            while queue:
                idx, depth = queue.pop()
                require(
                    type(idx) is int and 0 <= idx < len(tree) and idx not in seen and depth <= 10,
                    "Bad branch",
                )
                seen.add(idx)
                node = tree[idx]
                if len(node) == K:
                    valid(node)
                else:
                    require(
                        len(node) == 4
                        and type(node[0]) is int
                        and 0 <= node[0] < n + 16 * (key == "memory")
                        and math.isfinite(node[1]),
                        "Invalid node",
                    )
                    queue.extend([(i, depth + 1) for i in node[2:]])
            require(len(seen) == len(tree), "Unreachable node")
    return model


def ridge(linear, raw):
    x = r.normalize(raw, linear["center"], linear["sd"])
    z = [
        b + math.fsum(coeff * v for coeff, v in zip(row, x, strict=True))
        for b, row in zip(linear["bias"], linear["weights"], strict=True)
    ]
    scale = max(z)
    p = [math.exp(max(-500, v - scale)) for v in z]
    total = math.fsum(p)
    return valid([v / total for v in p])


def f32(raw):
    fmt = "<" + str(len(raw)) + "f"
    return struct.unpack(fmt, struct.pack(fmt, *raw))


def leaf(tree, z):
    i = 0
    for _ in range(11):
        node = tree[i]
        if len(node) == K:
            return node
        i = node[2] if z[node[0]] <= node[1] else node[3]
    raise ValueError("Too many branches")


def combine(vectors):
    return valid([math.fsum(col) / len(vectors) for col in zip(*vectors, strict=True)])


def forest(trees, raw):
    z = f32(raw)
    return combine([leaf(tree, z) for tree in trees])


def rates(obs, model, memory=None):
    if obs["blocked"]:
        return {t: model["blocked"] for t in (TAGS if memory is not None else TAGS[:4])}
    raw = obs["raw"]
    values = dict(
        bucket=model["buckets"][obs["slot"]],
        ridge=ridge(model["ridge"], raw),
        forest=forest(model["forest"], raw),
    )
    values["hybrid"] = combine([values["ridge"], values["forest"]])
    if memory is not None:
        require(len(memory) == 16 and "memory" in model, "Undated participant inputs")
        values["memory"] = forest(model["memory"], raw + tuple(memory))
        values["tandem"] = combine([values["hybrid"], values["memory"]])
    return values


def release(root=None):
    folder = BASE if root is None else Path(root).resolve()
    require(folder != BASE or SEAL, "No response study released")
    meta = read(folder / "seal.json", SEAL if folder == BASE else None)
    require(
        meta["plan"] == PLAN
        and meta["blocked_plan"] == BLOCKED
        and meta["execution_allowed"] is False
        and meta["candidate"] == "hybrid",
        "Invalid response publication",
    )
    return folder, meta


def report(root=None):
    base, meta = release(root)
    return read(base / "report.json", meta["report"])


def immutable(value):
    if isinstance(value, dict):
        return MappingProxyType({k: immutable(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(immutable, value))
    return value


def load(root=None):
    import gzip

    from .inference import decode

    design()
    base, meta = release(root)
    path = base / "model.json.gz"
    require(digest(path) == meta["file"], "Changed model bytes")
    with gzip.open(path, "rb") as f:
        raw = f.read(8_000_001)
    require(len(raw) <= 8_000_000 and sha256(raw).hexdigest() == meta["model"], "Changed response model")
    model = validate(decode(raw))
    require(
        model["cutoff"] == r.FINAL and model["n"] == 14315 and "memory" not in model,
        "Not the released model",
    )
    return MappingProxyType(
        dict(model=immutable(model), pin=meta["model"], accepted=meta["selected"] == "hybrid")
    )


def forecast(prefix, bundle):
    boundary(prefix)
    x = market_inputs(prefix)
    state = r.entry_model.state(prefix)
    model = bundle["model"]
    require(x["t0"] >= model["cutoff"] and model["plan"] == PLAN, "Premature response forecast")
    result = dict(
        jetton=x["jetton"],
        t0=x["t0"],
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        approach="hybrid",
        model_sha256=bundle["pin"],
        accepted=bundle["accepted"],
        decision=iso(x["t0"] + 60),
        version=SEAL,
        amount_nanoton=TON,
        cap_bps=r.CAP,
        cost_nanoton=r.COST,
        entry_age=65,
        exit_age=245,
        execution_allowed=False,
        verified_on_chain=False,
    )
    if x["graduated_60s"] or x["no_entry"] or not r.entry_model.c.eligible(state, TON):
        return dict(result, status="unavailable", probabilities=None)
    obs = r.before(x, state)
    q = rates(obs, model)
    return dict(
        result,
        status="ok",
        probabilities=summarize(q["hybrid"]),
        hist=list(q["hybrid"]),
        comparison=summarize(q["bucket"]),
        snapshot_passes=obs["visible"],
        blocked=obs["blocked"],
    )
