"""Historical targets, immutable reference logits and mature network samples."""

from __future__ import annotations

from hashlib import sha256

from . import domain as u
from . import domain_data as ds
from . import multihead as net
from . import price_data as pd
from . import size_curve_data as size
from .core import TON, encode, iso, read, require
from .ladder_check import compare


def join(source):
    raw = size.training(size.observation(source))
    require(
        tuple(net.sc.SIZES[:4]) == net.m.SIZES and all(raw.pop("offered")[:4]), "Unregistered amount"
    )
    raw["nets"] = raw["nets"][:4]
    mark = raw["nets"][-1]
    raw["aux"] = (
        int(source["x"]["active"]),
        source["y"]["cap_500"],
        source["y"]["peak_20"],
        int(mark is None or mark * 5 <= -TON),
    )
    require(all(v in (0, 1) for v in raw["aux"]), "Wrong auxiliary targets")
    return raw


def load():
    net.design()
    rows = [join(s) for s in pd.load("plus_all")]
    require(
        len(rows) == 22923 and sum(x["domain"] == "v31" for x in rows) == 14315, "Wrong network universe"
    )
    return rows


def controls():
    info = read(u.BASE / "seal.json", u.SEAL)
    history = read(u.BASE / "fits/flow/history.json", info["files"]["fits/flow/history.json"])
    require("final" not in history, "Repeated final calibration")
    history["final"] = u.load("flow")[0]
    return history


def folds(rows):
    control = controls()
    for name, start, fit, test in ds.folds(rows):
        model = u.validate(control.pop(name))
        actual = ds.metadata(fit, "flow", start)
        compare({k: model[k] for k in actual}, actual)
        yield name, start, fit, test, model
    require(not control, "Unpaired neural control")


def meta(fit, cutoff, tag, base):
    net.shapes(tag)
    doc = ds.metadata(fit, "flow", cutoff)
    require(
        doc["keys_sha256"] == base["keys_sha256"] and cutoff == base["cutoff"],
        "Mismatched first-stage training cutoffs",
    )
    return dict(
        **{k: v for k, v in doc.items() if k not in ("tag", "plan")},
        tag=tag,
        plan=net.PLAN,
        base=u.SEAL,
        baseline_sha256=sha256(encode(base, pretty=True)).hexdigest(),
        seeds=list(net.SEEDS),
    )


def progress(name, model, held):
    return dict(
        period=name,
        cutoff=iso(model["cutoff"]),
        last_label=iso(model["latest_available"]),
        train=model["fit_n"],
        valid=held,
        tag=model["tag"],
        study=model["plan"],
        baseline=model["baseline_sha256"],
        membership=model["keys_sha256"],
        seeds=model["seeds"],
        history=[m["training"] for m in model["members"]],
        execution_allowed=False,
    )
