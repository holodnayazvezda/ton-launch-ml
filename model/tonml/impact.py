"""Prediction on joint TON counterfactual price-limit patterns.

Forecasts refer to what the response audit can establish. An unsupported
branch is part of every upper rate and of none of the lower rates. No wallet
or post-decision data are needed to run a released model.
"""

from __future__ import annotations

import gzip
import math
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from . import envelope as base
from .core import HOME, TON, digest, encode, iso, read, require
from .inference import decode
from .market import market_inputs
from .serving import boundary

BASE = HOME / "impact"
PLAN = "f9dc94af01cba677e1fa041308bf1cfcd7001cae2ca319fdaaef3295951ae13a"
SEAL = "0b128234394098b2abd497c6d2b77070f2e587953d74ccbc87b6839687b0cfc9"
SIZES = (100_000_000, 250_000_000, 500_000_000, TON, 2 * TON, 5 * TON, 10 * TON, 25 * TON)
CAPS = (200, 500, 1000)
LIMITS = tuple((10000 + b, 10000) for b in CAPS)
ANCHOR = SIZES.index(TON)
NAMES = base.NAMES
N = len(NAMES)
D = N * len(CAPS)
K = base.K
TAGS = ("bucket", "logit", "forest", "joint")
COST = base.r.COST
TREES = 48
SEED = 16391
SHRINK = 6.0
REGIMES = tuple(4 * l + h for l in range(4) for h in range(4 - l))
LINEAR = len(base.r.FEATURES) + 5
SPLIT = len(base.r.FEATURES) + 2 * len(SIZES)
MAX_BYTES = 90_000_000


def design():
    d = read(BASE / "plan.json", PLAN)
    tree = d["forest"]
    require(
        d["schema"] == "ton-conditional-impact-v1"
        and d["execution_allowed"] is False
        and d["sources"]["anchor"] == base.SEAL
        and d["sources"]["states"] == base.r.entry_model.c.TAPE_SHA
        and d["clock"] == [60, 65, 245]
        and d["cost"] == COST
        and tuple(d["amounts"]) == SIZES
        and tuple(d["bps"]) == CAPS
        and tuple(d["methods"]) == TAGS
        and tuple(d["primary"] + d["secondary"]) == NAMES
        and (
            tree["trees"],
            tree["seed"],
            tree["shrink"],
            tree["depth"],
            tree["leaf"],
            tree["variables"],
            tree["structure"],
        )
        == (TREES, SEED, SHRINK, 10, 36, 0.5, 0.55),
        "Incorrect impact protocol",
    )
    return d


def triplet(code):
    require(type(code) is int and 0 <= code < K**3, "Invalid joint response")
    return code // (K * K), (code // K) % K, code % K


@lru_cache(maxsize=K**3, typed=True)
def targets(code):
    a, b, c = triplet(code)
    values = tuple(base.MATRIX[j] for j in (a, b, c))
    for v, w in zip(values, values[1:]):
        require(all(v[k] <= w[k] for k in (1, 3, 5, 6)) and v[7] >= w[7], "Non-nested joint response")
    return values[0] + values[1] + values[2]


def pattern(items):
    a, b, c = items
    require(all(type(j) is int and 0 <= j < K for j in (a, b, c)), "Bad response bin")
    ix = (a * K + b) * K + c
    targets(ix)
    return ix


SUPPORT = tuple(sorted({pattern((0,) * j + (k,) * (3 - j)) for k in range(K) for j in range(3)}))
OPEN = pattern((1, 1, 1))


@lru_cache(maxsize=4 * K**3, typed=True)
def compatible(code, blocked):
    require(type(blocked) is int and 0 <= blocked <= 3, "Invalid number of blocked limits")
    targets(code)
    return code == OPEN or all(x == 0 for x in triplet(code)[:blocked])


def ratecheck(q, regime):
    eps = 1e-10
    require(
        regime in REGIMES
        and len(q) == D
        and all(type(v) in (float, int) and math.isfinite(v) and -eps <= v <= 1 + eps for v in q),
        "Bad joint probabilities",
    )
    for j in range(3):
        start = j * N
        a, b, c, d, e, f, u, no = q[start : start + N]
        require(
            c <= a + eps
            and c <= d + eps
            and a <= b + eps
            and d <= b + eps
            and e <= f + eps
            and a + f + no <= 1 + eps
            and b + e + no <= 1 + eps
            and u <= min(b - a, d - c, f - e) + eps,
            "Incoherent endpoint estimates",
        )
        if j < regime // 4:
            require(
                abs(u + no - 1) <= eps
                and max(a, c, e) < eps
                and max(abs(x - u) for x in (b, d, f)) <= eps,
                "Blocked limit received a known purchase",
            )
        if j:
            require(
                all(q[start - N + i] <= q[start + i] + eps for i in (1, 3, 5, 6))
                and q[start + 7] <= q[start - 1] + eps,
                "Increasing refusal under a weaker limit",
            )
    return tuple(min(1.0, max(0.0, v)) for v in q)


def project(entries, prior=None, weight=0.0):
    """Average compact trajectory counts. Each count represents a whole launch."""
    acc = [0.0] * D if prior is None else [weight * z for z in prior]
    total = weight
    for code, w in entries:
        require(type(w) in (int, float) and w > 0 and math.isfinite(w), "Bad pattern weight")
        total += w
        for j in positives(code):
            acc[j] += w
    require(total > 0 and math.isfinite(total), "Empty trajectory distribution")
    return tuple(z / total for z in acc)


@lru_cache(maxsize=K**3, typed=True)
def positives(code):
    return tuple(j for j, y in enumerate(targets(code)) if y)


def context(s, obs):
    """Only fields from before the decision. Recompute the three conditions for every size."""
    rows = []
    groups = []
    for z in SIZES:
        ok, x, y, credit, limits = base.r.entry_model.context(s, z, LIMITS)
        if not ok:
            rows.append(None)
            groups.extend((-1, -1))
            continue
        units = base.r.entry_model.units(s["parameters"], (x, y), credit)
        require(units > 0, "Invalid decision quote")
        blocked = sum(b for _, _, b in limits)
        visible = sum(v for _, v, _ in limits)
        r = 4 * blocked + visible
        require(
            r in REGIMES
            and all(
                ((j < blocked) == b and (j >= 3 - visible) == v and (units >= needed) == v)
                for j, (needed, v, b) in enumerate(limits)
            ),
            "Inconsistent cap regime",
        )
        margin = tuple(
            base.r.compress(10000 * math.log(units * y * (10000 + b) / (x * z * 10000))) for b in CAPS
        )
        groups.extend((blocked, visible))
        rows.append(dict(group=r, limits=limits, extra=(blocked, visible) + margin))
    anchor = rows[ANCHOR]
    require(
        anchor
        and tuple(anchor["limits"][1][1:]) == (obs["visible"], obs["blocked"])
        and len(obs["raw"]) == len(base.r.FEATURES),
        "Wrong 1 TON inputs",
    )
    return dict(
        offers=rows, raw=tuple(obs["raw"]), slot=obs["slot"] % 6, split=tuple(obs["raw"]) + tuple(groups)
    )


def linear_input(x, j):
    return x["raw"] + x["offers"][j]["extra"]


def dot(u, v):
    if hasattr(math, "sumprod"):
        return math.sumprod(u, v)
    return math.fsum(a * b for a, b in zip(u, v, strict=True))


def logit(head, values, regime):
    v = base.r.normalize(values, head["center"], head["sd"])
    a = [i for i, code in enumerate(head["codes"]) if compatible(code, regime // 4)]
    z = [head["bias"][i] + dot(v, head["weights"][i]) for i in a]
    offset = max(z)
    return project(
        (head["codes"][i], math.exp(max(-500, s - offset))) for s, i in zip(z, a, strict=True)
    )


def leaf(nodes, v):
    i = 0
    for _ in range(11):
        node = nodes[i]
        if len(node) == 1:
            return node[0]
        i = node[2] if v[node[0]] <= node[1] else node[3]
    raise ValueError("Over-deep tree")


def tree_rates(tree, leafdata, j, r):
    prior = tree["prior"][j][str(r)]
    items = leafdata.get(str(j * 16 + r))
    return prior if items is None else project(items, prior, SHRINK)


def rates(x, model, *, cache=None):
    """A cache, if passed, is private to a single fitted forest."""
    v = base.f32(x["split"])
    leaves = [(tree, leaf(tree["nodes"], v)) for tree in model["forest"]]
    result = []
    for j, offer in enumerate(x["offers"]):
        if offer is None:
            result.append(None)
            continue
        r = offer["group"]
        bucket = model["bucket"][j][str(r)][x["slot"]]
        linear = logit(model["logit"][j], linear_input(x, j), r)
        vectors = []
        for tree, t in leaves:
            if cache is None:
                z = tree_rates(tree, t, j, r)
            else:
                key = (id(t), j, r)
                z = cache.get(key)
                if z is None:
                    z = tree_rates(tree, t, j, r)
                    cache[key] = z
            vectors.append(z)
        forest = tuple(math.fsum(col) / TREES for col in zip(*vectors, strict=True))
        joint = tuple((a + b) * 0.5 for a, b in zip(linear, forest, strict=True))
        result.append(
            {k: ratecheck(z, r) for k, z in zip(TAGS, (bucket, linear, forest, joint), strict=True)}
        )
    return result


def validate(model):
    require(
        model["plan"] == PLAN
        and model["execution_allowed"] is False
        and type(model["n"]) is int
        and model["n"] > 0
        and type(model["cutoff"]) is type(model["latest"]) is int
        and model["latest"] <= model["cutoff"] <= base.r.FINAL
        and len(model["logit"]) == len(model["bucket"]) == len(SIZES)
        and len(model["forest"]) == TREES,
        "Invalid impact model",
    )

    def good(v, n):
        return len(v) == n and all(type(x) in (float, int) and math.isfinite(x) for x in v)

    for h in model["logit"]:
        size = len(h["codes"])
        require(
            list(h["codes"]) == sorted(set(h["codes"]))
            and set(SUPPORT).issubset(h["codes"])
            and len(h["weights"]) == size
            and good(h["bias"], size)
            and good(h["center"], LINEAR)
            and good(h["sd"], LINEAR)
            and min(h["sd"]) > 0
            and all(good(v, LINEAR) for v in h["weights"])
            and 0 < h["samples"] <= model["n"]
            and 0 <= h["gap"] < 1e-5
            and math.isfinite(h["loss"])
            and h["loss"] > 0,
            "Invalid masked classifier",
        )
        for code in h["codes"]:
            targets(code)
    groups = set(map(str, REGIMES))
    for table in model["bucket"]:
        require(
            set(table) == groups and all(len(v) == 6 for v in table.values()), "Missing regime control"
        )
        for key, items in table.items():
            for z in items:
                ratecheck(z, int(key))
    for tree in model["forest"]:
        require(len(tree["prior"]) == len(SIZES), "Unknown response sizes")
        for table in tree["prior"]:
            require(set(table) == groups, "Incomplete tree prior")
            for key, prior in table.items():
                ratecheck(prior, int(key))
        nodes = tree["nodes"]
        require(1 <= len(nodes) <= 2047, "Tree dimensions")
        reached = {0: 0}
        for i, node in enumerate(nodes):
            require(i in reached and reached[i] <= 10, "Unreachable or too deep")
            if len(node) == 1:
                for key, entries in node[0].items():
                    j, r = divmod(int(key), 16)
                    require(
                        0 <= j < len(SIZES)
                        and r in REGIMES
                        and key == str(j * 16 + r)
                        and 0 < len(entries) <= K**3
                        and [p[0] for p in entries] == sorted({p[0] for p in entries})
                        and all(
                            compatible(code, r // 4)
                            and type(w) in (int, float)
                            and 0 < w <= 2 * model["n"]
                            for code, w in entries
                        ),
                        "Invalid response counts",
                    )
            else:
                feature, cut, l, h = node
                require(
                    type(feature) is int
                    and 0 <= feature < SPLIT
                    and math.isfinite(cut)
                    and type(l) is type(h) is int
                    and i < l < h < len(nodes)
                    and l not in reached
                    and h not in reached,
                    "Bad routing",
                )
                reached[l] = reached[h] = reached[i] + 1
    return model


def release(root=None):
    root = BASE if root is None else Path(root).resolve()
    design()
    require(root != BASE or SEAL, "No released impact model")
    meta = read(root / "seal.json", SEAL if root == BASE else None)
    require(
        meta["plan"] == PLAN
        and meta["candidate"] == "joint"
        and type(meta["passed"]) is bool
        and meta["execution_allowed"] is False,
        "Untrusted impact experiment",
    )
    return root, meta


def report(root=None):
    root, meta = release(root)
    return read(root / "report.json", meta["report"])


def load(root=None):
    root, meta = release(root)
    path = root / "model.json.gz"
    require(
        path.is_file() and not path.is_symlink() and digest(path) == meta["file"], "Changed model file"
    )
    with gzip.open(path, "rb") as f:
        raw = f.read(MAX_BYTES + 1)
    require(
        len(raw) <= MAX_BYTES and sha256(raw).hexdigest() == meta["model"], "Changed impact coefficients"
    )
    model = validate(decode(raw))
    require(model["n"] == 14315 and model["cutoff"] == base.r.FINAL, "Wrong release cutoff")
    return MappingProxyType(dict(model=base.immutable(model), pin=meta["model"], passed=meta["passed"]))


def forecast(prefix, bundle):
    require("study" not in bundle["model"], "Use the API for this model's response definition")
    return _forecast(prefix, bundle)


def _forecast(prefix, bundle):
    boundary(prefix)
    a = market_inputs(prefix)
    s = base.r.entry_model.state(prefix)
    model = bundle["model"]
    require(a["t0"] >= model["cutoff"] and model["plan"] == PLAN, "Earlier than model cutoff")
    record = dict(
        jetton=a["jetton"],
        t0=a["t0"],
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        approach="joint",
        model_sha256=bundle["pin"],
        decision=iso(a["t0"] + 60),
        version=SEAL,
        passed=bundle["passed"],
        cost_nanoton=COST,
        entry_age=65,
        exit_age=245,
        execution_allowed=False,
        verified_on_chain=False,
        mode="conditional_response",
    )
    if a["graduated_60s"] or a["no_entry"] or not base.r.entry_model.c.eligible(s, TON):
        return dict(record, status="unavailable", amounts=[])
    x = context(s, base.r.before(a, s))
    estimates = rates(x, model)
    results = []
    for z, o, q in zip(SIZES, x["offers"], estimates, strict=True):
        if o is None:
            results.append(dict(amount_nanoton=z, status="unavailable", limits=[]))
            continue
        limits = []
        for i, (b, (units, visible, blocked)) in enumerate(zip(CAPS, o["limits"], strict=True)):
            p = dict(zip(NAMES, q["joint"][N * i : N * (i + 1)], strict=True))
            limits.append(
                dict(
                    cap_bps=b,
                    min_out_raw=units,
                    snapshot_passes=visible,
                    blocked=blocked,
                    probabilities=p,
                )
            )
        results.append(dict(amount_nanoton=z, status="ok", limits=limits))
    return dict(record, status="ok", amounts=results)
