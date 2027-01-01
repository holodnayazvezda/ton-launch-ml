from __future__ import annotations

import gzip
import json
from hashlib import sha256

from model.engine.common import manifest
from model.engine.common.artifacts import digest, read, require
from model.engine.early import distribution as curve
from model.engine.early import tables as cash_fit
from model.engine.late import probabilities as partition

PIN = "463ee9c327927351e63181378a8b2decc262712a1af6fdca6a23b8e9e5bd5d78"
OUT = cash_fit.OUT


def model():
    spec = read(OUT / "design.json", curve.PLAN)
    proof = read(cash_fit.RECEIPT, PIN)
    require(
        proof["plan"] == curve.PLAN
        and proof["version"] == manifest.EARLY_BUNDLE
        and proof["code"] == digest(cash_fit.__file__)
        and proof["forecast"] == digest(curve.__file__)
        and proof["latest"] <= proof["cutoff"]
        and spec["time_ns"] <= proof["time_ns"] < spec["future"]["start"] * 10**9
        and not (proof["promotion"] or proof["execution_allowed"])
        and spec["strength"] == curve.STRENGTH,
        "Cash release",
    )
    packed = cash_fit.MODEL.read_bytes()
    require(sha256(packed).hexdigest() == proof["data"], "Cash model")
    raw = gzip.decompress(packed)
    require(sha256(raw).hexdigest() == proof["unpacked"], "Cash evidence")
    atoms = json.loads(raw)
    require(
        tuple(map(int, atoms)) == tuple(map(int, sorted(map(str, partition.SIZES))))
        and sum(len(r) for r in atoms.values()) == 46491,
        "Historical training universe",
    )
    return proof, atoms


def load():
    proof, data = model()
    tables = {str(k): curve.Table(k, data[str(k)]) for k in partition.SIZES}
    require(
        all(list(t.pool) == proof["n"][k]["classes"] for k, t in tables.items()),
        "Different classes",
    )
    return proof, tables


def predict(bundle, epoch, fee, inputs, target_bps):
    receipt, tables = bundle
    require(
        type(epoch) is int
        and epoch >= receipt["cutoff"]
        and set(inputs) == set(tables),
        "Activation or sizes",
    )
    out = {}
    for k, t in tables.items():
        v = inputs[k]
        out[k] = None if v is None else t.forecast(fee, *v, target_bps)
    return {
        "fit": PIN,
        "version": manifest.EARLY_BUNDLE,
        "clock": [15, 20, 80],
        "weights_precede_launch": epoch * 10**9 >= receipt["time_ns"],
        "by_nanoton": out,
        "net_target_bps": target_bps,
        "fee_bps": fee,
        "used_in_policy": False,
        "trading_signal": False,
        "execution_allowed": False,
        "research_only": True,
        "network_required": False,
        "cap_pct": 100,
    }
