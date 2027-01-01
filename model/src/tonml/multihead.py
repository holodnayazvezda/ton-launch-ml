"""Local multi-task, conditional ordinal networks. No HTTP, pickle or wallet."""

from __future__ import annotations

import math
from hashlib import sha256
from pathlib import Path

from . import domain as flow
from . import entry_model
from . import ladder as m
from . import scenario_curve as c
from . import size_curve as sc
from .core import HOME, encode, iso, read, require
from .market import market_inputs
from .score import logistic
from .serving import boundary

BASE = HOME / "multihead"
PLAN = "fa78a2d10dd834e615c8abd32888ce908f8e886bb45cea9561ffd39d4f651e69"
SEAL = "c84d178d2e36f9be7253293b7849aa3c576ac7915a5556a3a113ef87fe101501"
TAGS = ("plain", "shared", "residual")
AUX = ("activity", "cap_500", "peak_20", "loss20_or_missing")
SEEDS = (32110, 91127)
HIDDEN = 24
COLUMNS = sc.COLUMNS
WIDTH = len(COLUMNS) + len(flow.LEGACY)
STAGES = len(m.LEVELS)


def design():
    doc = read(BASE / "plan.json", PLAN)
    refs = doc["inputs"]
    require(
        doc["clock"] == [60, 65, 245]
        and doc["cost"] == m.COST
        and refs["flow"] == flow.SEAL
        and refs["ladder"] == m.PLAN
        and refs["size"] == sc.SEAL
        and refs["curve"] == sc.p.FROZEN
        and tuple(refs["columns"]) == COLUMNS
        and tuple(doc["amounts"]) == m.SIZES
        and tuple(doc["levels"]) == m.LEVELS
        and tuple(doc["variants"]) == TAGS
        and tuple(doc["aux"]) == AUX
        and tuple(doc["fit"]["seeds"]) == SEEDS
        and doc["fit"]["hidden"] == HIDDEN
        and doc["execution_allowed"] is False,
        "Wrong multi-task experiment",
    )
    return doc


def features(x, base, *, source="v31"):
    require(source in ("v31", *flow.LEGACY), "Unknown source contract")
    z = m.normalize(flow.vector(x, COLUMNS), base["center"], base["scale"])
    return (*z, *(float(g == source) for g in flow.LEGACY))


def prior(z, base, source="v31"):
    """Frozen ordinal logits before movement offsets, one per conditional event."""
    raw = z[: len(COLUMNS)]

    def dot(v):
        return math.fsum(a * b for a, b in zip(raw, v, strict=True))

    common = dot(base["common"])
    shifts = [0.0] * STAGES
    if source != "v31":
        extra = base["auxiliary"][source]
        common += dot(extra["slope"])
        shifts = extra["intercept"]
    return tuple(
        step["intercept"] + common + dot(step["deviation"]) + shifts[j]
        for j, step in enumerate(base["steps"])
    )


def shapes(tag):
    require(tag in TAGS, "Bad multi-task model")
    n = STAGES if tag == "plain" else STAGES + len(AUX)
    return dict(
        hidden=(HIDDEN, WIDTH),
        bias=(HIDDEN,),
        output=(n, HIDDEN),
        skip=(n, WIDTH),
        intercept=(n,),
        slope=(STAGES,),
    )


def validate(model):
    tag = model["tag"]
    dims = shapes(tag)
    require(
        model["plan"] == PLAN
        and model["base"] == flow.SEAL
        and not model["execution_allowed"]
        and model["factory"] == m.FACTORY
        and model["latest_available"] <= model["cutoff"] <= flow.FINAL
        and model["fit_n"] == sum(model["domains"].values())
        and tuple(model["columns"]) == COLUMNS
        and tuple(model["seeds"]) == SEEDS,
        "Wrong network registration",
    )
    for seed, member in zip(SEEDS, model["members"], strict=True):
        require(
            member["seed"] == seed
            and set(member["parameters"]) == set(dims)
            and member["training"][-1]["epoch"] == 32
            and all(math.isfinite(q["loss"]) and q["loss"] > 0 for q in member["training"]),
            "Missing training checkpoints",
        )
        for key, d in dims.items():
            v = member["parameters"][key]
            require(len(v) == d[0], "Bad projection shape")
            rows = [v] if len(d) == 1 else v
            require(
                all(
                    len(row) == d[-1] and all(type(a) in (float, int) and math.isfinite(a) for a in row)
                    for row in rows
                ),
                "Invalid projection values",
            )
    return model


def project(parameters, z):
    def dot(x, y):
        return math.fsum(a * b for a, b in zip(x, y, strict=True))

    hidden = [
        math.tanh(dot(w, z) + b) for w, b in zip(parameters["hidden"], parameters["bias"], strict=True)
    ]
    return [
        b + dot(skip, z) + dot(w, hidden)
        for w, b, skip in zip(
            parameters["output"], parameters["intercept"], parameters["skip"], strict=True
        )
    ]


def offsets(model, x, base):
    require(
        x["t0"] >= base["cutoff"] == model["cutoff"] and not x["no_entry"] and not x["graduated_60s"],
        "Unready or invalid network observation",
    )
    z = features(x, base)
    residual = model["tag"] == "residual"
    intercept = prior(z, base) if residual else [0] * STAGES
    result = []
    for member in model["members"]:
        parameters = member["parameters"]
        linear = project(parameters, z)
        weights = []
        for j, s in enumerate(base["steps"]):
            slope = s["barrier"] if residual else -1.0
            weights.append((intercept[j] + linear[j], slope + parameters["slope"][j]))
        result.append(weights)
    return result


def rates(x, size, components):
    moves = m.barriers(x, size)
    all_values = []
    for member in components:
        cumulative = 1.0
        scores = []
        for (bias, slope), change in zip(member, moves, strict=True):
            cumulative *= logistic(bias + slope * change)
            scores.append(cumulative)
        all_values.append(scores)
    estimates = [math.fsum(row) / len(all_values) for row in zip(*all_values, strict=True)]
    require(
        len(all_values) == len(SEEDS)
        and all(1 >= v > 0 for v in estimates)
        and sorted(estimates, reverse=True) == estimates,
        "Bad neural probabilities",
    )
    return dict(zip(m.LEVELS, estimates, strict=True)), all_values


def release(root=None):
    base = BASE if root is None else Path(root)
    require(root is not None or SEAL, "No multi-task release")
    manifest = read(base / "seal.json", SEAL if root is None else None)
    require(manifest["plan"] == PLAN and not manifest["execution_allowed"], "Incorrect experiment lock")
    return base, manifest


def report(root=None):
    folder, meta = release(root)
    return read(folder / "report.json", meta["report"])


def load(tag=None, *, root=None):
    design()
    folder, meta = release(root)
    name = tag or meta["candidate"]
    require(name in TAGS, "Unknown network")
    pin = meta["files"][f"fits/{name}/model.json"]
    model = validate(read(folder / "fits" / name / "model.json", pin))
    base, sha = flow.load("flow")
    require(
        model["tag"] == name
        and model["fit_n"] == base["fit_n"] == 22923
        and model["cutoff"] == base["cutoff"] == flow.FINAL
        and sha256(encode(base)).hexdigest() == sha
        and model["baseline_sha256"] == sha256(encode(base, pretty=True)).hexdigest(),
        "Wrong baseline parameters",
    )
    return dict(model=model, flow=base, pin=pin, base_pin=sha, accepted=meta["selected"] == name)


def forecast(prefix, bundle, *, amounts=m.SIZES):
    boundary(prefix)
    features_ = market_inputs(prefix)
    state = entry_model.state(prefix)
    model = bundle["model"]
    require(
        features_["t0"] >= model["cutoff"]
        and sha256(encode(model, pretty=True)).hexdigest() == bundle["pin"]
        and sha256(encode(bundle["flow"])).hexdigest() == bundle["base_pin"]
        and sha256(encode(bundle["flow"], pretty=True)).hexdigest() == model["baseline_sha256"],
        "Changed network inputs",
    )
    require(0 < len(amounts) == len(set(amounts)) <= len(m.SIZES), "Specify distinct registered sizes")
    for amt in amounts:
        m.check_size(amt)
    result = dict(
        jetton=features_["jetton"],
        t0=features_["t0"],
        decision=iso(features_["t0"] + 60),
        model_sha256=bundle["pin"],
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        method=model["tag"],
        accepted=bundle["accepted"],
        age_entry=65,
        age_exit=245,
        fit_n=model["fit_n"],
        training_cutoff=iso(model["cutoff"]),
        seeds=list(SEEDS),
        cost_nanoton=m.COST,
        stake_unit="nanoton",
        execution_allowed=False,
        verified_on_chain=False,
        amounts=[],
    )
    if not c.eligible(state, m.SIZES[0]):
        return dict(result, status="unavailable")
    components = offsets(model, features_, bundle["flow"])
    for amt in amounts:
        row = dict(amount_nanoton=amt, eligible=c.eligible(state, amt), probabilities=None)
        if row["eligible"]:
            scored, raw = rates(features_, amt, components)
            row["probabilities"] = scored
            row["seed_spread"] = {level: abs(raw[0][j] - raw[1][j]) for j, level in enumerate(m.LEVELS)}
        result["amounts"].append(row)
    return dict(result, status="ok")
