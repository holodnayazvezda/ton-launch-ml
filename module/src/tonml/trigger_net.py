"""First-minute distribution for a pre-specified two-exit policy under the payout sensitivity.

No order transport. Prediction uses only the minute prefix and an earlier participant snapshot.
"""

from __future__ import annotations

import math
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from . import envelope as v
from . import price_net as pn
from .core import END, HOME, TON, digest, encode, read, require

PLAN = "551d8427878d63dce57c316b9c6dae20d19691779c60aa7443695b895f8ef8f7"
SEAL = "0cd86fff91dc8bb5585198269ea3c88b9789b2440dfc7918c63bdff45244381c"
BASE = HOME / "trigger_net"
SCENARIO = "3ba2179f9ca7a5b326d29d761abb593863f7014e6ef2fd99f968a7294265a0fb"
FIXED = "7ed91a80cc2a86fe73e716ac19b22de0c2dce5998d25fd51d08d0b61a38afc8d"
AGE = (60, 65, 120, 125, 245)
COST = 6_967_256
CAP = 500
TAGS = ("tree", "softmax", "bucket", "rate")
FIT = TAGS[:2]
HEADS = (1.0, 0.25, 0.25)
SEEDS = (29101, 29203, 29311)
HIDDEN = 24
COLUMNS = tuple(v.r.FEATURES) + tuple(pn.mem.columns("experience"))
D = len(COLUMNS)
K = v.K
# 0 is refusal, 1 unknown, the remaining ten states are lexicographic lower / upper pairs.
SPLITS = (
    ((0,), tuple(range(1, 12))),
    ((1,), tuple(range(2, 12))),
    (tuple(range(2, 9)), (9, 10, 11)),
    ((2, 3, 4, 5), (6, 7, 8)),
    ((9, 10), (11,)),
    ((2, 3), (4, 5)),
    ((2,), (3,)),
    ((4,), (5,)),
    ((6,), (7, 8)),
    ((7,), (8,)),
    ((9,), (10,)),
)
PATHS = tuple(
    tuple((j, int(k in right)) for j, (left, right) in enumerate(SPLITS) if k in left or k in right)
    for k in range(K)
)


def design():
    doc = read(BASE / "plan.json", PLAN)
    refs = dict(
        payout=SCENARIO,
        clock=FIXED,
        response=v.SEAL,
        features=v.r.SEAL,
        memory=pn.mem.SEAL,
        timeline=pn.SEAL,
    )
    require(
        doc["schema"] == "ton-trigger-net-1"
        and doc["execution_allowed"] is False
        and doc["conditional_only"] is True
        and doc["amount"] == TON
        and tuple(doc["clock"]) == AGE
        and doc["cost"] == COST == pn.COST
        and doc["cap_bps"] == CAP == pn.CAP
        and doc["purge"] == END
        and tuple(doc["methods"]) == TAGS
        and doc["inputs"] == refs
        and D == 56
        and K == 12
        and doc["params"]
        == dict(
            hidden=HIDDEN,
            seeds=list(SEEDS),
            heads=list(HEADS),
            step=0.005,
            ridge=0.001,
            batch=384,
            epochs=28,
        ),
        "Invalid exit network protocol",
    )
    return doc


def row(obs, memory):
    raw = tuple(obs["raw"]) + tuple(memory)
    require(
        len(raw) == D
        and all(math.isfinite(x) for x in raw)
        and type(obs["blocked"]) is bool
        and type(obs["visible"]) is bool
        and type(obs["slot"]) is int
        and 0 <= obs["slot"] < 12,
        "Expected complete minute and memory",
    )
    return raw


def sigmoid(x):
    y = math.exp(-abs(x))
    return y / (1 + y) if x < 0 else 1 / (1 + y)


def joint(tag, logits):
    require(
        tag in FIT and len(logits) == K - int(tag == "tree") and all(math.isfinite(z) for z in logits),
        "Wrong terminal distribution",
    )
    if tag == "softmax":
        peak = max(logits)
        val = [math.exp(z - peak) for z in logits]
        total = math.fsum(val)
        return v.valid([z / total for z in val])
    # Compute both tails directly. Avoid forming 1 - sigmoid for large positive logits.
    tails = [(sigmoid(-z), sigmoid(z)) for z in logits]
    return v.valid([math.prod(tails[index][take] for index, take in path) for path in PATHS])


def raw(tag, x, fit):
    h = [
        math.tanh(math.fsum(a * b for a, b in zip(w, x, strict=True)) + bias)
        for w, bias in zip(fit["hidden"], fit["bias"], strict=True)
    ]
    return [
        math.fsum(a * b for a, b in zip(w, h, strict=True))
        + math.fsum(a * b for a, b in zip(s, x, strict=True))
        + intercept
        for w, s, intercept in zip(fit["out"], fit["skip"], fit["offset"], strict=True)
    ]


def predict(x, slot, blocked, model):
    require(
        type(blocked) is bool and type(slot) is int and 0 <= slot < 12 and len(x) == D, "Missing context"
    )
    meta = model["meta"]
    if blocked:
        return {tag: list(meta["blocked"]) for tag in TAGS}
    z = v.r.normalize(x, meta["center"], meta["scale"])
    result = dict(bucket=list(meta["buckets"][slot]), rate=list(meta["prior"]))
    for tag in FIT:
        dist = [joint(tag, raw(tag, z, fit)) for fit in model[tag]]
        require(len(dist) == len(SEEDS), "Incomplete ensemble")
        result[tag] = v.valid([math.fsum(p) / len(dist) for p in zip(*dist, strict=True)])
    return result


def validated(model):
    m = model["meta"]
    require(
        m["plan"] == PLAN
        and m["execution_allowed"] is False
        and m["conditional_only"] is True
        and m["latest"] <= m["cutoff"] <= pn.domain.FINAL
        and m["n"] >= m["n_active"] > 0
        and tuple(m["columns"]) == COLUMNS
        and len(m["center"]) == len(m["scale"]) == D
        and all(type(a) in (float, int) and math.isfinite(a) for a in (*m["center"], *m["scale"]))
        and min(m["scale"]) > 0
        and len(m["buckets"]) == 12,
        "Invalid network normalization",
    )
    require(not any(m["blocked"][2:]) and set(model) == {"meta", *FIT}, "Invalid response support")
    for p in (m["blocked"], m["prior"], *m["buckets"]):
        v.valid(p)
    for tag in FIT:
        n = K - int(tag == "tree")
        for seed, net in zip(SEEDS, model[tag], strict=True):
            require(
                seed == net["seed"]
                and net["tag"] == tag
                and set(net) == {"tag", "seed", "hidden", "bias", "out", "offset", "skip"},
                "Invalid model branch",
            )
            for name, size, width in (
                ("hidden", HIDDEN, D),
                ("bias", HIDDEN, 0),
                ("skip", n, D),
                ("out", n, HIDDEN),
                ("offset", n, 0),
            ):
                vals = net[name]
                require(
                    len(vals) == size and (not width or all(len(a) == width for a in vals)),
                    "Wrong projection size",
                )
                flat = vals if not width else (p for xs in vals for p in xs)
                require(
                    all(type(a) in (int, float) and math.isfinite(a) for a in flat), "Non-finite model"
                )
    return model


def release(root=None):
    design()
    root = BASE if root is None else Path(root).resolve()
    require(root != BASE or SEAL, "Unpublished exit network")
    meta = read(root / "seal.json", SEAL if root == BASE else None)
    require(
        meta["plan"] == PLAN
        and meta["execution_allowed"] is False
        and meta["conditional_only"] is True
        and type(meta["passed"]) is bool,
        "Invalid trigger release",
    )
    return root, meta


def report(root=None):
    folder, meta = release(root)
    return read(folder / "report.json", meta["report"])


def load(*, root=None, history=None, expected=None, reference=None):
    folder, meta = release(root)
    model = validated(read(folder / "model.json", meta["model"]))
    require(
        model["meta"]["n"] == 14315 and model["meta"]["cutoff"] == pn.domain.FINAL,
        "Expected the final training window",
    )
    if reference is not None:
        require(
            history is expected is None
            and reference.tag == "memory"
            and reference.references["release"] == pn.SEAL,
            "Expected the certified participant ledger",
        )
    else:
        reference = pn.load("memory", history=history, expected=expected)
    return MappingProxyType(
        dict(
            version=digest(folder / "seal.json"),
            weight=meta["model"],
            meta=meta["passed"],
            model=v.immutable(model),
            reference=reference,
        )
    )


def forecast(prefix, bundle):
    ref = bundle["reference"]
    check = pn.forecast(prefix, ref)
    require(
        check["version"] == pn.SEAL
        and check["method"] == "memory"
        and check["prefix_sha256"] == sha256(encode(prefix)).hexdigest()
        and check["t0"] >= bundle["model"]["meta"]["cutoff"]
        and check["execution_allowed"] is False
        and check["cost_nanoton"] == COST
        and check["cap_bps"] == CAP
        and check["amount_nanoton"] == TON,
        "Misaligned participant context",
    )
    doc = {
        k: check[k]
        for k in (
            "jetton",
            "t0",
            "prefix_sha256",
            "history_sha256",
            "decision",
            "amount_nanoton",
            "cost_nanoton",
            "cap_bps",
            "age_entry",
            "status",
        )
    }
    doc.update(
        execution_allowed=False,
        verified_on_chain=False,
        mode="two_exit_payout",
        conditional_only=True,
        trigger_age=AGE[2],
        threshold_nanoton=TON // 5,
        exit_ages=list(AGE[3:]),
        model_sha256=bundle["weight"],
        version=bundle["version"],
        historical_checks_passed=bundle["meta"],
    )
    if check["status"] != "ok":
        return dict(doc, reason=check["reason"], probabilities=None)
    identity = pn.people.interaction(
        dict(prefix["launch"], account=check["jetton"]),
        [dict(e, account=e["account"].upper()) for e in prefix["events"]],
    )
    extra, flags = ref.history.describe(identity)
    require(
        check["support"] == flags and check["history"]["until"] == ref.history.until, "Changed snapshot"
    )
    state = v.r.entry_model.state(prefix)
    obs = v.r.before(v.market_inputs(prefix), state)
    x = row(obs, extra["experience"])
    probs = predict(x, obs["slot"], obs["blocked"], bundle["model"])
    minimum, visible, blocked = v.r.entry_model.context(state, TON, ((105, 100),))[-1][0]
    return dict(
        doc,
        min_out_raw=minimum,
        snapshot_passes=visible,
        blocked=blocked,
        context=check["history"],
        probabilities={k: v.summarize(probs[k]) for k in TAGS},
        classes={k: dict(zip(v.CLASSES, probs[k], strict=True)) for k in FIT},
    )
