"""UTC-aligned issuer and buyer history for the same seven pulse windows."""

from __future__ import annotations

from hashlib import sha256

from . import domain, pulse_data
from . import domain_data as ds
from . import participants as people
from . import pulse as p
from . import pulse_memory as mem
from .core import END, TON, digest, encode, read, require
from .verify import table


def requests():
    doc = mem.design()
    manifest = read(people.TABLES / "index.json", doc["inputs"]["tables"])
    result = {}
    for phase in ("development", *people.SPLITS):
        path = people.TABLES / f"{phase}_features.csv"
        require(manifest["files"][path.name] == digest(path), "Changed Factory request times")
        for r in table(path):
            a = r["jetton"]
            require(a not in result, "Duplicate Factory request")
            result[a] = (int(r["t0"]), int(r["factory_utc"]))
    require(len(result) == 14329, "Missing Factory requests")
    return result


def marks(rows, events):
    selected = {r["jetton"]: r for r in rows if r["domain"] == "v31"}
    pairs = []
    labels = []
    for i, interaction in enumerate(events):
        r = selected.pop(interaction["jetton"], None)
        if r is None:
            continue
        require(
            r["eligible"]
            and r["t0"] == interaction["t0"]
            and r["period"] == interaction["period"]
            and r["available"] == r["t0"] + END <= domain.FINAL,
            "Bad memory label",
        )
        net = r["nets"][-1]
        up = int(net is not None and 5 * net >= TON)
        risk = int(net is None or 5 * net <= -TON)
        pairs.append(mem.prior_row(interaction, up, risk))
        labels.append([i, up, risk])
    require(not selected and len(pairs) == 14315, "Incomplete memory inventory")
    return pairs, labels


def load():
    spec = mem.design()
    rows = ds.load()
    sig = ds.signature(rows)
    require(sig == spec["inputs"]["domain_signature"], "Unpaired pulse comparison")
    events = people.interactions()
    clock = requests()
    by_id = {e["jetton"]: e for e in events}
    pairs, labels = marks(rows, events)
    history = mem.Timeline(pairs)
    inputs = sha256()
    for r in rows:
        a = r["jetton"]
        if r["domain"] != "v31":
            require(a not in by_id, "Mixed participant versions")
            r["memory"] = None
            continue
        t0, factory = clock[a]
        cut = mem.midnight(t0)
        require(
            cut < factory <= t0 == r["t0"] and not mem.BLIND[0] <= t0 < mem.BLIND[1],
            "Unknown or late prior state",
        )
        record = by_id[a]
        features, flags = history.advance(cut).describe(record)
        r.update(memory=features, identity=record, flags=flags, prior_cut=cut, factory_time=factory)
        inputs.update(encode([a, t0, factory, cut, features, flags]))
    signature = dict(
        study=mem.PLAN,
        data=sig,
        features=inputs.hexdigest(),
        participants=spec["inputs"]["interactions"],
        execution_allowed=False,
    )
    return rows, signature, pairs, labels


def folds(rows):
    yield from pulse_data.folds(rows)


def raw(row, tag):
    return None if row["memory"] is None else row["memory"][tag]


def meta(train, start, tag, control):
    info = ds.metadata(train, "flow", start)
    require(
        info["keys_sha256"] == control["keys_sha256"] and start == control["cutoff"],
        "Unmatched fit chronology",
    )
    values = [raw(r, tag) for r in train]
    matrix = []
    for r, v in zip(train, values, strict=True):
        if r["domain"] == "v31":
            require(
                v is not None
                and r["prior_cut"] < r["factory_time"] <= r["t0"]
                and r["t0"] + END <= r["available"] <= start,
                "Missing or immature participant row",
            )
            matrix.append(v)
        else:
            require(
                v is None and r["domain"] in domain.LEGACY and r["t0"] + 1800 <= r["available"] <= start,
                "Old launch used a new account graph",
            )
    center, sd = domain.normalize(matrix)
    require(
        len(center) == len(mem.columns(tag)) and len(matrix) == info["domains"]["v31"],
        "Changed history dimensions",
    )
    info.update(
        tag=tag,
        plan=mem.PLAN,
        base=domain.SEAL,
        columns=list(p.BASE_NAMES + mem.columns(tag)),
        seeds=list(p.SEEDS),
        primary={k: control[k] for k in ("center", "scale")},
        extra=dict(center=center, scale=sd),
        offline_only=True,
        extra_sha256=sha256(b"".join(map(encode, values))).hexdigest(),
    )
    return info
