"""Small residual model on top of the original quote head. Standard library only at inference."""

from __future__ import annotations

import math
from pathlib import Path

from .barriers import market_key
from .core import END, HOME, OBSERVE, digest, iso, read, require, utc
from .mark_plan import ALERT, COST, HOLD, LAG, STAKE
from .mark_runtime import CURRENT, LATEST, load_model, quote
from .market import market_inputs
from .score import compress, logistic, logit
from .serving import annotate

ROOT = HOME / "adaptive"
RELEASE = ROOT / "release"
PLAN = "5e2efc2ecb2cc94d83c65146ba512392c5216c450270a94f727c1ac6ad923365"
DOMINANT = "300/623076923"
INITIAL = utc("2026-12-28")
MAX_ROWS = 4096
HEADS = {"win": "p_positive_mark", "active": "p_activity", "loss_or_missing": "p_loss20_or_unavailable"}
COLUMNS = tuple(HEADS.values()) + (
    "fresh_over_credit",
    "pressure",
    "late_pressure",
    "off_peak",
    "buyers",
    "largest_share",
)
WEIGHTS = (2.0, 20.0, 5.0)


def plan():
    doc = read(ROOT / "plan.json", PLAN)
    require(
        doc["base_sha256"] == digest(CURRENT / "model.json")
        and doc["recent_sha256"] == digest(LATEST / "model.json")
        and doc["maturity"] == END
        and doc["stake_nanoton"] == STAKE
        and doc["extra_cost_nanoton"] == COST
        and doc["clock"] == [OBSERVE, OBSERVE + LAG, OBSERVE + LAG + HOLD],
        "Changed adaptive protocol",
    )
    return doc


def design(x, prior):
    """Fixed, numeric-only transformation. No labels or history lookups here."""

    def value(key):
        a = float(x[key])
        require(math.isfinite(a), "Non-finite market information")
        return a

    credit = value("required_credit_ton")
    fresh = min(100.0, value("late_fresh_spend_ton") / credit) if credit > 0 else 0.0
    z = [logit(float(prior[k])) for k in HEADS.values()]
    z.append(compress(fresh))
    z.extend(compress(value(k)) for k in COLUMNS[4:])
    key = market_key({k: value(k) for k in ("base_fee_bps", "reserve_ton", "raised_ton")})
    return dict(
        group=key,
        values=z,
        jetton=x["jetton"],
        t0=int(x["t0"]),
        prior={k: float(prior[k]) for k in HEADS.values()},
        eligible=not (int(x["graduated_60s"]) or int(x["no_entry"])),
        value=float(prior["estimated_capped_net_ton"]),
    )


def history(rows, cutoff):
    """Only mature outcomes in the past. One example per contract including empty first minutes."""
    mature = sorted(
        (r for r in rows if r["t0"] + END <= cutoff and r.get("eligible_for_fit", True)),
        key=lambda r: (r["t0"], r["jetton"]),
    )
    require(len(mature) == len({r["jetton"] for r in mature}), "Repeated training contract")
    return mature[-MAX_ROWS:]


def centered(row, model):
    return [
        max(-4.0, min(4.0, (x - m) / s))
        for x, m, s in zip(row["values"], model["center"], model["scale"], strict=True)
    ]


def score(row, model):
    require(
        row["t0"] >= model["cutoff"] and (not model["n"] or model["last_available"] <= model["cutoff"]),
        "Input predates residual training",
    )
    z = centered(row, model)
    probs = {}
    for target, key in HEADS.items():
        h = model["heads"][target]
        p = row["prior"][key]
        if h["fitted"]:
            change = math.fsum(
                [
                    h["intercept"],
                    h["groups"].get(row["group"], 0.0),
                    *(w * v for w, v in zip(h["weights"], z, strict=True)),
                ]
            )
            p = logistic(logit(p) + change)
        require(0 <= p <= 1 and math.isfinite(p), "Bad adjusted probability")
        probs[key] = p
    probs["p_positive_mark"] = min(probs["p_positive_mark"], probs["p_activity"])
    probs["p_loss20_or_unavailable"] = min(
        1.0 - probs["p_positive_mark"], probs["p_loss20_or_unavailable"]
    )
    watch = row["eligible"] and probs["p_positive_mark"] >= ALERT
    return dict(
        **probs,
        watch=bool(watch),
        value_gate=bool(watch and row["value"] > 0),
        estimated_capped_net_ton=row["value"],
    )


def load(folder=None):
    out = Path(folder or RELEASE)
    config = plan()
    info = read(out / "fit.json")
    model = read(out / "model.json", info["model_sha256"])
    require(
        config["base_sha256"] == model["source"] == info["source"]
        and model["plan"] == info["plan"] == PLAN
        and info["inference_sha256"] == digest(Path(__file__)),
        "Adaptive inputs or model changed",
    )
    require(
        model["cutoff"] == info["cutoff"] >= INITIAL
        and model["n"] == sum(model["groups"].values())
        and 0 < model["n"] <= MAX_ROWS
        and model["last_available"] <= model["cutoff"]
        and tuple(model["columns"]) == COLUMNS
        and set(model["heads"]) == set(HEADS),
        "Adaptive chronology error",
    )
    for path in ("training.jsonl", "training_keys.jsonl"):
        require(digest(out / path) == info["files"][path], "Calibration history changed")
    return (load_model(), model), info["model_sha256"]


def predict(payload, bundle, sha):
    base, model = bundle
    original = annotate(payload, quote(payload, *base))
    x = market_inputs(payload)
    require(x["t0"] >= model["cutoff"], "Activation before adaptive cutoff")
    group = market_key(x)
    result = {
        **original,
        "model": "quote_adaptive_v1",
        "model_sha256": sha,
        "valid_from": iso(model["cutoff"]),
        "base_model_sha256": base[1],
        "adaptation": {
            "n": model["n"],
            "group": group,
            "group_n": model["groups"].get(group, 0),
            "latest_label_available": iso(model["last_available"]),
            "original": {k: original[k] for k in HEADS.values()},
            "value_head": "unchanged",
            "use": "diagnostic_only",
        },
    }
    if original["p_positive_mark"] is not None:
        curr = score(design(x, original), model)
        result.update({k: curr[k] for k in HEADS.values()})
        result["status"] = (
            "watch_positive_estimate" if curr["value_gate"] else "watch" if curr["watch"] else "skip"
        )
    return result
