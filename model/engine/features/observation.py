from __future__ import annotations

from model.engine.chain import events as wire
from model.engine.chain.addresses import boundary
from model.engine.common.artifacts import TON, require
from model.engine.features.market import FACTORY, market_features
from model.engine.pricing import scenarios as scenario_curve

AGES = (15, 30, 45, 50, 55, 60)
TIMINGS = ("relative", "absolute")
EARLY = "ton-uranus-v3.1-early-v1"
CLIPPED = "ton-uranus-v3.1-cut-v1"


def key(age, timing):
    require(
        type(age) is int and age in AGES and timing in TIMINGS,
        "Invalid forecast age or timing",
    )
    return "current_60" if age == 60 else f"{timing}_{age}"


NAMES = tuple(dict.fromkeys(key(age, timing) for age in AGES for timing in TIMINGS))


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
                event.get("event_utc"),
                launch["activation_utc"],
                launch["activation_utc"] + available,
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
            type(e) is dict
            and type(e.get("event_utc")) is int
            and start <= e["event_utc"] < start + age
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
    can_buy = (
        not x["graduated_60s"]
        and scenario_curve._buy(launch["parameters"], s, r, TON)[2] is None
    )
    return x, available, can_buy
