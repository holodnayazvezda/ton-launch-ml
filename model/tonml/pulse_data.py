"""Join the signed tape and price archive without adding a future state as a predictor."""

from __future__ import annotations

from hashlib import sha256

from . import domain, microtime
from . import domain_data as ds
from . import multihead_data as history
from . import pulse as p
from .core import END, encode, iso, require, utc
from .score import compress


def build_extras(tape, row):
    wallets = p.actor_values(tape, row)
    actors = tuple(compress(v) for v in wallets.values())
    channels = microtime.channels(tape)
    features = dict(
        score=(),
        actors=actors,
        pulse=actors + p.time_filters(channels),
        scrambled=actors + p.time_filters(channels, scramble=True),
    )
    require(all(len(v) + p.CORE == len(p.names(k)) for k, v in features.items()), "Bad demand joins")
    first = {}
    for t, q, w in tape:
        if w and q > 0:
            first.setdefault(w, t)
    flags = dict(
        buyers=len(first),
        recent=bool(wallets["other_fresh_15_count"]),
        fast=bool(wallets["other_fast_exit_share"]),
    )
    return features, flags


def load():
    plan = p.design()
    report, records = p.second_data.load()
    rows = ds.load()
    sig = ds.signature(rows)
    require(
        report["n"] == len(rows) == 22923 and sig == plan["sealed"]["domain_signature"],
        "Unexpected pulse archive",
    )
    prefix_sha = sha256()
    empty_channels = p.time_filters([[0.0] * 60] * len(p.CHANNELS))
    for row, (a, t, version, tape) in zip(rows, records, strict=True):
        require(
            (row["jetton"], row["t0"], row["domain"]) == (a, t, version)
            and t + (END if version == "v31" else 1800) == row["available"]
            and row["available"] <= domain.FINAL
            and not (utc("2026-11-28") <= t < utc("2026-12-13")),
            "Unaligned historical launch",
        )
        if tape:
            features, flags = build_extras(tape, row)
        else:
            actors = p.extra_values("actors", tape, row)
            features = dict(
                score=(), actors=actors, pulse=actors + empty_channels, scrambled=actors + empty_channels
            )
            flags = dict(buyers=0, recent=False, fast=False)
        row["demand"] = features
        row["strata"] = flags
        prefix_sha.update(encode([a, t, features, flags]))
    signature = dict(
        study=p.PLAN,
        market=sig,
        tape=p.second_data.SEAL,
        demand=prefix_sha.hexdigest(),
        execution_allowed=False,
    )
    return rows, signature


def folds(rows):
    for name, start, train, test, control in history.folds(rows):
        require(
            all(
                r["t0"] + (END if r["domain"] == "v31" else 1800) <= r["available"] <= start
                for r in train
            )
            and all(r["t0"] >= start and r["domain"] == "v31" for r in test),
            "Maturity violation in demand estimator",
        )
        yield name, start, train, test, control


def meta(train, start, tag, control):
    info = ds.metadata(train, "flow", start)
    require(
        info["keys_sha256"] == control["keys_sha256"] and start == control["cutoff"],
        "Demand cohort differs from flow",
    )
    cols = p.names(tag)
    raw = [r["demand"][tag] for r in train]
    means, scales = domain.normalize(raw)
    require(len(means) == len(cols) - p.CORE, "Different pulse scaling")
    info.update(
        tag=tag,
        plan=p.PLAN,
        base=domain.SEAL,
        columns=list(cols),
        seeds=list(p.SEEDS),
        primary={k: control[k] for k in ("center", "scale")},
        extra=dict(center=means, scale=scales),
        extra_sha256=sha256(b"".join(map(encode, raw))).hexdigest(),
    )
    return info


def progress(name, model, held):
    return dict(
        period=name,
        cutoff=iso(model["cutoff"]),
        last_label=iso(model["latest_available"]),
        train=model["fit_n"],
        valid=held,
        tag=model["tag"],
        study=model["plan"],
        membership=model["keys_sha256"],
        features=model["extra_sha256"],
        seeds=model["seeds"],
        history=[m["training"] for m in model["members"]],
        execution_allowed=False,
    )
