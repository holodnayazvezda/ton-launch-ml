"""An offline, four-size forecast from the first 30 seconds. No order transport."""

from __future__ import annotations

import math
from dataclasses import dataclass
from hashlib import sha256

from . import lab_amount_network as api
from . import lab_entry_model as m
from .core import HOME, TON, digest, encode, read, require

BASE = HOME / "lab_amount_model"
PLAN = "98553d8465e9dfc90b1ab3846d59b70c19b074f690f2ce53fac758fbc22af16d"
TRAIN = "f2a3b81a3c2336a0c9e33a3ec99126034ecafea78af485f0cb8ee7bb4b0cd7a7"
ENTRY = "c1a05fc88852e6b245277aefeeba961632b4eee0450b0e800daefacffdf6faf0"
AGE = 30
CLOCK = m.CLOCKS[AGE]


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["training"] == TRAIN
        and spec["entry"] == ENTRY
        and spec["network_code"] == digest(api.__file__)
        and spec["quote_code"] == digest(api.prices.__file__)
        and spec["entry_code"] == digest(m.__file__)
        and spec["age"] == AGE
        and tuple(spec["clock"]) == CLOCK
        and tuple(spec["amounts"]) == api.AMOUNTS
        and spec["cutoff"] == m.CUTOFF
        and spec["pair"] == api.net.COST
        and spec["cap_bps"] == api.net.CAP
        and spec["network_requests"] == 0
        and spec["execution_allowed"] is False,
        "Unsupported early price model",
    )
    return spec


@dataclass(frozen=True)
class Kit:
    version: str
    model: object
    entry: m.Kit


def validate(model):
    common = model["common"]
    require(
        common["latest"] <= common["cutoff"] == m.CUTOFF
        and common["execution_allowed"] is False
        and common["n"] == 14318
        and tuple(w["seed"] for w in model["nets"]) == api.net.SEEDS
        and set(model["arms"]) == set(api.KEYS)
        and len(model["shared"]["beta"]) == 44
        and len(model["shared"]["intercept"]) == len(api.KEYS),
        "Wrong final market model",
    )

    def check_scale(meta):
        require(
            len(meta["center"]) == len(meta["scale"]) == api.net.D
            and min(meta["scale"]) > 0
            and all(math.isfinite(x) for x in (*meta["center"], *meta["scale"])),
            "Invalid normalizer",
        )

    check_scale(common)
    for arm in model["arms"].values():
        check_scale(arm["market"])
        check_scale(arm["cash"])
        for name in ("separate", "signed"):
            head = arm[name]
            require(
                len(head["beta"]) == api.net.D
                and len(head["intercept"]) == 1
                and all(math.isfinite(x) for x in (*head["intercept"], *head["beta"])),
                "Invalid head",
            )
    require(
        sum(v["market"]["n"] for v in model["arms"].values()) == common["active"],
        "Wrong activation count",
    )


def load(expected, *, history=None, history_sha=None):
    spec = design()
    require(type(expected) is str and len(expected) == 64, "Supply an external amount model seal")
    seal = read(BASE / "seal.json", expected)
    require(
        seal["code"] == digest(__file__)
        and seal["plan"] == PLAN
        and seal["training"] == TRAIN
        and seal["entry"] == ENTRY
        and seal["execution_allowed"] is False
        and seal["cutoff"] == spec["cutoff"],
        "Unexpected size model release",
    )
    model = read(BASE / "weights.json", seal["weights"])
    validate(model)
    entry = m.load(ENTRY, history=history, history_sha=history_sha)
    ref = entry.models["participants"]["30"]["signed"]
    cash = model["arms"][str(TON)]["signed"]
    require(
        all(tuple(cash[k]) == tuple(ref[k]) for k in ("beta", "intercept")),
        "One-TON signed model drift",
    )
    return Kit(expected, api.net.pn.frozen(model), entry)


def forecast(payload, kit):
    launch, prefix, anchor = m.observation(payload, AGE)
    t0 = launch["activation_utc"]
    doc = {
        "version": kit.version,
        "execution_allowed": False,
        "delivery_verified": False,
        "conditional_payout": True,
        "jetton": launch["account"],
        "t0": t0,
        "age": AGE,
        "through_utc_exclusive": t0 + AGE,
        "clock_seconds": list(CLOCK),
        "prefix_sha256": sha256(encode(prefix)).hexdigest(),
        "entry_utc": t0 + CLOCK[1],
        "train_until": m.CUTOFF,
        "cap_bps": api.net.CAP,
        "pair_cost_nanoton": api.net.COST,
        "history_status": "not_used",
        "history_until": None,
        "history_sha256": None,
        "profiles": {},
    }
    cells = api.prices.project(prefix)
    require(api.prices.observation(cells[str(TON)]) == anchor, "Entry projection changed for 1 TON")
    memory = None
    if any(v is not None and not v["blocked"] for v in cells.values()):
        snapshot = m.ledger_at(kit.entry, t0)
        if snapshot is None:
            doc["history_status"] = "no_valid_snapshot"
        else:
            identity = m.people._wire_identity(prefix)
            require(
                identity["t0"] == t0 and identity["jetton"] == doc["jetton"],
                "Inconsistent participant scope",
            )
            memory = m.people._experience(identity, snapshot)[0]
            doc.update(
                history_status="ok", history_sha256=snapshot.pin, history_until=snapshot.until
            )
    for size, z in zip(api.AMOUNTS, api.KEYS, strict=True):
        cell = cells[z]
        row = {
            "stake_nanoton": size,
            "status": "unavailable",
            "visible_now": None,
            "quoted_out_raw": None,
            "min_out_raw": None,
            "stationary_result_nanoton": None,
            "p_confirmed_up20": None,
            "p_confirmed_down20": None,
            "p_confirmed_positive": None,
            "p_possible_up20": None,
            "p_unsupported": None,
            "p_refusal": None,
            "positive_cash_weight_share": None,
            "raw_mark_before_limits": None,
        }
        if cell is not None:
            y = api.predict(cell, size, kit.model, memory)
            row.update(
                status="blocked" if cell["blocked"] else "ok",
                visible_now=cell["visible"],
                quoted_out_raw=str(cell["quoted_out"]),
                min_out_raw=str(cell["min_out"]),
                stationary_result_nanoton=cell["net"],
                p_confirmed_up20=y["network"],
                p_confirmed_down20=y["severe"],
                p_confirmed_positive=y["positive"],
                p_possible_up20=y["possible"],
                p_unsupported=y["unsupported"],
                p_refusal=y["refused"],
            )
            if cell["blocked"]:
                row["raw_mark_before_limits"] = False
            elif y["signed"] is not None:
                row.update(
                    positive_cash_weight_share=y["signed"], raw_mark_before_limits=y["signed"] > 0.5
                )
        doc["profiles"][z] = row
    return doc
