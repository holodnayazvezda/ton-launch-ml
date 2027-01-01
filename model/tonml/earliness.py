"""First-k-second quote probabilities for a fixed entry at +65 and exit at +245.

Inputs must explicitly state their exclusive observation boundary. A prefix clipped
from a longer recording has its own schema, so it cannot masquerade as a short feed.
Scoring uses only the standard library and sealed leaf statistics.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
from hashlib import sha256

from . import inference as wire
from . import price as p
from .core import END, HOME, TON, digest, encode, iso, read, require
from .mark_plan import COST
from .market import FACTORY, FULL, market_features
from .serving import boundary

BASE = HOME / "earliness"
PLAN = "32a67a05d04f9dfd523d93e6dba2be5cde2fdcb83691f5790f5c9de20809c344"
RELEASE = "29a6a5c9fe04e1ba191b01a090670d1b221ee8a0a07d97565b1bfd7c329b49fe"
AGES = (15, 30, 45, 50, 55, 60)
DELAYS = (5, 10, 15)
LEVELS = (0, 20, 50, 100, 300)
TIMINGS = ("relative", "absolute")
EARLY = "ton-uranus-v3.1-early-v1"
CLIPPED = "ton-uranus-v3.1-cut-v1"
ENTRY = 65
EXIT = 245
LIMIT = 32_000_000


def key(age, timing):
    require(type(age) is int and age in AGES and timing in TIMINGS, "Invalid forecast age or timing")
    return "current_60" if age == 60 else f"{timing}_{age}"


NAMES = tuple(dict.fromkeys(key(age, timing) for age in AGES for timing in TIMINGS))


def design():
    doc = read(BASE / "plan.json", PLAN)
    obs, targets = doc["inputs"], doc["targets"]
    require(
        doc["schema"] == "ton-earliness-v1"
        and obs["factory"] == FACTORY
        and tuple(obs["minute_features"]) == FULL
        and obs["cutoff"] == p.CUTOFF
        and obs["base_plan"] == p.PLAN
        and obs["label_age"] == END
        and tuple(doc["observation_ages"]) == AGES
        and tuple(doc["delay_seconds"]) == DELAYS
        and tuple(targets["levels"]) == LEVELS
        and targets["stake_nanoton"] == TON
        and targets["fixed_cost"] == COST
        and (targets["entry_age"], targets["exit_age"]) == (ENTRY, EXIT),
        "Wrong early study contract",
    )
    return doc


def _header(payload):
    wire._exact(payload, wire.ROOT_FIELDS)
    require(
        payload["schema"] in (wire.SCHEMA, EARLY, CLIPPED)
        and payload["network"] == "ton-mainnet"
        and payload["quote"] == "TON"
        and wire._address(payload["factory"]) == FACTORY
        and type(payload["events"]) is list,
        "Expected v3.1 TON observations",
    )
    launch = wire._validate_contract(payload["launch"])
    k = wire._amount(payload["through_utc_exclusive"]) - launch["activation_utc"]
    require(
        1 <= k <= 60 and (payload["schema"] == wire.SCHEMA) == (k == 60),
        "Use the minute schema only for an entire minute and the early or cut schema otherwise",
    )
    return launch, k


def truncate(payload, age):
    """Project a historical record using event time only, before reading any retained event details.

    Only the kept prefix is validated as a candidate forecast. Later content is intentionally
    not validated as a complete record. An invalid or partial retained prefix is rejected.
    """
    require(type(age) is int and age in AGES, "Choose a supported observation age")
    launch, available = _header(payload)
    require(age <= available, "Cannot extend an incomplete prefix")
    stop = launch["activation_utc"] + age
    selected = []
    for event in payload["events"]:
        require(isinstance(event, dict), "Malformed event")
        if (
            wire._amount(
                event.get("event_utc"), launch["activation_utc"], launch["activation_utc"] + available
            )
            < stop
        ):
            selected.append(dict(event))
    result = {
        **payload,
        "schema": CLIPPED if age < available else payload["schema"],
        "launch": {**launch, "parameters": dict(launch["parameters"])},
        "through_utc_exclusive": stop,
        "events": selected,
    }
    _validated(result)
    return result


def _validated(payload):
    launch, age = _header(payload)
    require(age in AGES, "Choose an observed age from " + str(AGES))
    start = launch["activation_utc"]
    require(
        all(
            type(e) is dict and type(e.get("event_utc")) is int and start <= e["event_utc"] < start + age
            for e in payload["events"]
        ),
        "Event falls outside the stated prefix",
    )
    return launch, wire._verified_events(launch, payload["events"]), age


def inputs(launch, events, age, timing):
    """Internal, already validated real-time events. No state at or after age may be present."""
    key(age, timing)
    require(
        all(
            type(e["age_seconds"]) is int
            and 0 <= e["age_seconds"] < age
            and e["event_utc"] == launch["activation_utc"] + e["age_seconds"]
            for e in events
        ),
        "Wrong prefix event time",
    )
    visible = events
    if timing == "relative" and age < 60:
        visible = [{**e, "age_seconds": 60 * e["age_seconds"] // age} for e in events]
    # The market feature extractor only sees the filtered observations. Calendar time stays intact.
    x = market_features(launch, visible)
    endpoint = events[-1] if events else {}
    s = endpoint.get("circulating_supply_raw", 0)
    r = endpoint.get("raised_funds_nanoton", 0)
    available = not (x["graduated_60s"] or x["no_entry"])
    can_buy = not x["graduated_60s"] and p.curve._buy(launch["parameters"], s, r, TON)[2] is None
    return x, available, can_buy


def features(payload, *, timing="relative"):
    launch, events, age = _validated(payload)
    return inputs(launch, events, age, timing)


def ordered(values):
    return len(values) == len(LEVELS) and all(v >= w for v, w in itertools.pairwise(values))


def _tree(tree, n, pseudo):
    reached = {0}
    total = 0
    hits = [0] * len(LEVELS)
    require(type(tree) is list and 0 < len(tree) <= 8191, "Unrecognized tree")
    for j, node in enumerate(tree):
        require(j in reached and type(node) is list and len(node) in (1, 4), "Invalid branch")
        if len(node) == 4:
            col, threshold, left, right = node
            require(
                type(col) is int
                and 0 <= col < len(FULL)
                and math.isfinite(threshold)
                and type(left) is type(right) is int
                and j < left < right < len(tree)
                and left not in reached
                and right not in reached,
                "Inconsistent geometry",
            )
            reached.update((left, right))
        else:
            count, *positive = node[0]
            require(
                type(count) is int
                and count >= 0
                and ordered(positive)
                and all(type(v) is int and 0 <= v <= count for v in positive),
                "Bad nested leaf statistics",
            )
            for k, v in enumerate(positive):
                hits[k] += v
            total += count
    require(total == n - n // 2, "Changed estimation support")
    prior = [(v + 0.5) / (total + 1) for v in hits]
    compiled = []
    for node in tree:
        if len(node) == 4:
            compiled.append(node)
        else:
            count, *positive = node[0]
            prob = tuple(
                (v + pseudo * w) / (count + pseudo) for v, w in zip(positive, prior, strict=True)
            )
            compiled.append([(prob, tuple(v > 0 for v in positive))])
    return compiled


def prepare(model, recipe):
    n = model["fit_n"]
    hits = model["hits"]
    require(
        model["name"] in NAMES
        and type(n) is int
        and n > 0
        and model["latest_label"] <= model["cutoff"]
        and len(model["trees"]) == recipe["trees"]
        and ordered(hits)
        and all(type(q) is int and 0 <= q <= n for q in hits),
        "Wrong prefix forest metadata",
    )
    return {
        **model,
        "trees": [_tree(tree, n, recipe["prior_equivalent_cases"]) for tree in model["trees"]],
    }


def score(model, z):
    # Sequential summation matches the original vectorized accumulation order.
    sums = [0.0] * len(LEVELS)
    direct = [0] * len(LEVELS)
    trees = model["trees"]
    for tree in trees:
        values, hits = p.leaf(tree, z)
        for j, q in enumerate(values):
            sums[j] += q
            direct[j] += hits[j]
    predictions = [v / len(trees) for v in sums]
    require(
        ordered(predictions) and 0 < predictions[-1] <= predictions[0] < 1, "Bad nested probabilities"
    )
    return predictions, direct


def release():
    require(RELEASE, "No locked early release")
    ref = read(BASE / "release.json", RELEASE)
    require(ref["plan"] == PLAN and ref["execution_allowed"] is False, "Wrong earliness release")
    return ref


def report():
    ref = release()
    card = read(BASE / "report.json", ref["files"]["report.json"])
    require(
        card["plan"] == PLAN
        and card["execution_allowed"] is False
        and card["common_test"] == ref["common_test"],
        "Changed prefix results",
    )
    return card


def load():
    spec = design()
    doc = release()
    file = BASE / "models.json.gz"
    require(
        file.is_file() and not file.is_symlink() and file.stat().st_size <= LIMIT, "Wrong model file"
    )
    with gzip.open(file, "rb") as stream:
        raw = stream.read(LIMIT + 1)
    sha = sha256(raw).hexdigest()
    require(len(raw) <= LIMIT and sha == doc["models_sha256"], "Changed prefix model")
    bundle = json.loads(raw)
    masters = frozenset(bundle["masters"])
    require(
        bundle["plan"] == PLAN
        and bundle["factory"] == FACTORY
        and bundle["execution_allowed"] is False
        and len(masters) == len(bundle["masters"]) == spec["inputs"]["n_archive"]
        and all(isinstance(s, str) and s.startswith(FACTORY[:4]) and len(s) == 66 for s in masters)
        and set(bundle["models"]) == set(NAMES),
        "Bad model family",
    )
    models = {}
    for name, value in bundle["models"].items():
        require(
            value["name"] == name
            and value["cutoff"] == p.CUTOFF
            and value["forest_sha256"] == doc["forests"][name]
            and value["fit_n"] == doc["fit_n"][name],
            "Different forest clock or signature",
        )
        models[name] = prepare(value, spec["training"])
    return models, masters, sha


def forecast(prefix, bundle, *, timing="relative"):
    """Read exactly one explicitly closed natural or clipped prefix. No implicit dropping of events."""
    boundary(prefix)
    launch, events, age = _validated(prefix)
    x, ref, offered = inputs(launch, events, age, timing)
    models, masters, sha = bundle
    model = models[key(age, timing)]
    require(x["t0"] >= model["cutoff"] and x["jetton"] not in masters, "Need a launch outside training")
    output = {
        "eligible": ref and offered,
        "reference_eligible": ref,
        "one_ton_available_now": offered,
        "status": "unavailable",
        "execution_allowed": False,
        "verified_on_chain": False,
        "timely_delivery_verified": False,
        "jetton": x["jetton"],
        "activated": iso(x["t0"]),
        "age_seconds": age,
        "observed_before": iso(x["t0"] + age),
        "events_observed": len(events),
        "seconds_to_entry": ENTRY - age,
        "entry_age": ENTRY,
        "exit_age": EXIT,
        "stake_nanoton": TON,
        "fixed_cost_nanoton": COST,
        "basis": "conditional_curve_mark_before_migration",
        "prefix_origin": "truncated_for_comparison" if prefix["schema"] == CLIPPED else "as_supplied",
        "timing": timing,
        "model": model["name"],
        "models_sha256": sha,
        "forest_sha256": model["forest_sha256"],
        "fit_n": model["fit_n"],
        "prefix_sha256": sha256(encode(prefix)).hexdigest(),
        "training_cutoff": iso(model["cutoff"]),
        "levels": [],
    }
    if not output["eligible"]:
        output["reason"] = "already_migrated" if x["graduated_60s"] else "no_current_curve_room"
        return output
    values, direct = score(model, p.inputs(x))
    output["status"] = "ok"
    for level, q, count, trees in zip(LEVELS, values, model["hits"], direct, strict=True):
        output["levels"].append(
            {
                "gain_pct": level,
                "p": q,
                "hits": count,
                "supporting_trees": trees,
                "trees": len(model["trees"]),
                "thin": count < 25 or 5 * trees < len(model["trees"]),
            }
        )
    return output


def compare(prefix, bundle, *, ages=None, timing="relative"):
    """Return one grouped result for a supplied feed; lower cutoffs are annotated historical cuts."""
    boundary(prefix)
    _, available = _header(prefix)
    if ages is None:
        ages = [k for k in AGES if k <= available]
    require(
        type(ages) in (list, tuple)
        and 0 < len(ages) <= len(AGES)
        and all(type(k) is int and k in AGES and k <= available for k in ages)
        and list(ages) == sorted(set(ages)),
        "Choose distinct increasing ages no later than supplied history",
    )
    require(timing in (*TIMINGS, "both"), "Wrong timing")
    records = []
    for k in ages:
        short = truncate(prefix, k) if k < available else prefix
        for mode in (TIMINGS if k < 60 else TIMINGS[:1]) if timing == "both" else (timing,):
            records.append(forecast(short, bundle, timing=mode))
    return {"jetton": records[0]["jetton"], "execution_allowed": False, "observations": records}


def verify(*, full=False):
    models, masters, sha = load()
    doc = release()
    report()
    if full:
        for name, checksum in doc["files"].items():
            require(digest(BASE / name) == checksum, "Changed earliness study file " + name)
    return {
        "models_sha256": sha,
        "models": len(models),
        "training_universe": len(masters),
        "common_test": doc["common_test"],
        "execution_allowed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Verify all historical replay files")
    args = parser.parse_args()
    print(encode(verify(full=args.full)).decode(), end="")


if __name__ == "__main__":
    main()
