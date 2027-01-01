"""Participant ledger known before activation. Requires a separate historical archive."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from hashlib import sha256
from pathlib import Path

from . import domain, entry_model, ladder, mixture, multihead
from . import participants as people
from . import pulse as p
from . import scenario_curve as curve
from .core import END, TON, digest, encode, iso, read, require, utc
from .market import market_inputs
from .score import compress
from .serving import boundary

BASE = p.BASE / "memory"
PLAN = "c73a0b19bf0b84f0a4a213a74ef3d543f99c0d2f38e90f22c8811cac257bfb50"
SEAL = "f868fc0af29a11dfa8e331eced9da36cc87e45675013f5a9ad4caea1005eab7f"
DAY = 86400
TRAIL = 60 * DAY
RECENT = 7 * DAY
LAG = 60
BLIND = (utc("2026-11-28"), utc("2026-12-13"))
TAGS = ("topology", "experience", "recent")
CANDIDATES = (*TAGS, "vote")
NETWORK = people.NETWORK
STRUCTURAL = tuple(k for k in NETWORK if "_prior_win" not in k and "_prior_risk" not in k)
SHORT = tuple("week_" + k for k in NETWORK) + ("week_count", "week_share", "week_up", "week_loss")


def design():
    doc = read(BASE / "plan.json", PLAN)
    src = doc["inputs"]
    require(
        doc["schema"] == "ton-pulse-memory-1"
        and not doc["execution_allowed"]
        and src["parent"] == p.SEAL
        and src["nnet"] == multihead.SEAL
        and src["mix"] == mixture.SEAL
        and src["flow"] == domain.SEAL
        and src["interactions"] == digest(people.PROOF)
        and src["tables"] == digest(people.TABLES / "index.json")
        and doc["times"]
        == dict(
            clocks=[60, 65, 245], maturity=END, prior_lag=LAG, trail=TRAIL // DAY, recent=RECENT // DAY
        )
        and doc["stake"] == TON
        and tuple(doc["levels"]) == p.LEVELS
        and doc["cost"] == ladder.COST
        and tuple(doc["variants"]) == TAGS
        and people.TRAIL == TRAIL
        and people.MAX_BUYERS == 24
        and len(STRUCTURAL) == 12
        and len(NETWORK) == 16,
        "Unregistered participant memory",
    )
    return doc


def columns(tag):
    require(tag in TAGS, "Unknown memory study")
    return STRUCTURAL if tag == "topology" else NETWORK if tag == "experience" else NETWORK + SHORT


def midnight(t):
    require(type(t) is int and t > DAY, "Bad activation time")
    return (t - LAG) // DAY * DAY


def prior_row(x, win, loss):
    require(
        type(win) is type(loss) is int and 0 <= win <= 1 and 0 <= loss <= 1 and win + loss <= 1,
        "Bad archived role targets",
    )
    return x, dict(t0=x["t0"], period=x["period"], eligible=True, win=win, loss=loss)


class Timeline:
    """Only mature launches are added. UTC ties see exactly the same state."""

    def __init__(self, rows):
        self.rows = tuple(rows)
        self.times = tuple(r["t0"] for r, y in self.rows)
        require(
            tuple(sorted(self.times)) == self.times
            and len(self.times) == len({r["jetton"] for r, y in self.rows}),
            "Repeated or disordered participants",
        )
        self.long = people.Memory()
        self.short = people.Memory()
        self.end = 0
        self.until = 0

    def advance(self, until):
        require(
            type(until) is int
            and 0 < until <= domain.FINAL
            and until % DAY == 0
            and until >= self.until,
            "Invalid memory date",
        )
        if until == self.until:
            return self
        end = bisect_right(self.times, until - END)
        start = max(self.end, bisect_left(self.times, until - TRAIL))
        weekly = bisect_left(self.times, until - RECENT)
        self.long.advance(until, self.rows[start:end])
        self.short = people.Memory()
        self.short.advance(until, self.rows[weekly:end])
        self.end = end
        self.until = until
        require(
            len(self.long.items) == end - bisect_left(self.times, until - TRAIL)
            and len(self.short.items) == end - weekly
            and (end == 0 or self.times[end - 1] + END <= until),
            "Wrong historical risk set",
        )
        return self

    def describe(self, x):
        require(0 < self.until <= midnight(x["t0"]), "Participant data are too recent")
        broad = self.long.design(x)
        quick = self.short.design(x)
        totals = self.short.totals
        n = totals["n"]
        market = (
            n,
            n / max(1, self.long.totals["n"]),
            (totals["win"] + 1) / (n + 20),
            (totals["loss"] + 3) / (n + 20),
        )
        combined = {**broad, **dict(zip(SHORT, (*quick.values(), *market), strict=True))}
        extra = {tag: tuple(compress(combined[k]) for k in columns(tag)) for tag in TAGS}
        flags = dict(
            known=broad["issuer_count"] > 0,
            buyer_seen=broad["buyer_ever_share"] > 0,
            buyers=x["external"],
            truncated=len(x["buyers"]) < x["external"],
        )
        return extra, flags

    def context(self):
        require(self.until, "No participant history")
        excluded = max(0, min(self.until, BLIND[1]) - max(self.until - TRAIL, BLIND[0]))
        return dict(
            until=self.until,
            history_utc=iso(self.until),
            n=len(self.long.items),
            week=len(self.short.items),
            excluded_days=excluded // DAY,
            last_available=max((r["t0"] + END for r, y in self.long.items), default=None),
        )


def scale(raw, meta):
    center, sd = meta["extra"]["center"], meta["extra"]["scale"]
    if raw is None:
        return (0.0,) * len(center)
    require(all(math.isfinite(x) for x in raw), "Invalid participant input")
    return tuple(
        0.4 * max(-6, min(6, (x - mu) / sig)) for x, mu, sig in zip(raw, center, sd, strict=True)
    )


def validate(model):
    tag = model["tag"]
    width = p.CORE + len(columns(tag))
    require(
        model["plan"] == PLAN
        and model["base"] == domain.SEAL
        and model["execution_allowed"] is False
        and model["offline_only"] is True
        and model["factory"] == ladder.FACTORY
        and model["latest_available"] <= model["cutoff"] <= domain.FINAL
        and model["fit_n"] == sum(model["domains"].values())
        and tuple(model["columns"]) == p.BASE_NAMES + columns(tag)
        and tuple(model["seeds"]) == p.SEEDS,
        "Invalid participant estimator registration",
    )
    for k, n in (("primary", len(multihead.COLUMNS)), ("extra", len(columns(tag)))):
        check = model[k]
        require(
            len(check["center"]) == len(check["scale"]) == n
            and all(math.isfinite(x) for x in check["center"])
            and all(math.isfinite(x) and x > 0 for x in check["scale"]),
            "Invalid participant scaler",
        )
    dims = p.shapes(width)
    for member, seed in zip(model["members"], p.SEEDS, strict=True):
        params = member["parameters"]
        require(
            set(params) == set(dims)
            and member["seed"] == seed
            and [q["epoch"] for q in member["training"]] == [1, 4, 8, 16, 28]
            and all(
                math.isfinite(q["loss"])
                and q["loss"] > 0
                and math.isfinite(q["peak_gradient"])
                and q["peak_gradient"] >= 0
                for q in member["training"]
            ),
            "Bad participant model trace",
        )
        for key, shape in dims.items():
            value = params[key]
            rows = [value] if len(shape) == 1 else value
            require(
                len(value) == shape[0]
                and all(
                    len(row) == shape[-1]
                    and all(type(v) in (float, int) and math.isfinite(v) for v in row)
                    for row in rows
                ),
                "Malformed memory projections",
            )
    return model


def components(model, x, extra):
    require(
        x["t0"] >= model["cutoff"]
        and not x["no_entry"]
        and not x["graduated_60s"]
        and extra is not None,
        "Participant input unavailable",
    )
    z = multihead.features(x, model["primary"]) + scale(extra, model)
    return [p.project(member["parameters"], z) for member in model["members"]]


def release(root=None):
    folder = BASE if root is None else Path(root).resolve()
    require(folder != BASE or SEAL, "No participant release")
    doc = read(folder / "seal.json", SEAL if folder == BASE else None)
    require(
        doc["plan"] == PLAN and doc["execution_allowed"] is False and doc["offline_only"] is True,
        "Unregistered memory conclusions",
    )
    return folder, doc


def report(root=None):
    folder, meta = release(root)
    return read(folder / "report.json", meta["report"])


def load(tag=None, *, root=None):
    """Build the latest full-day snapshot from the separate anonymized local interaction ledger."""
    design()
    folder, meta = release(root)
    choice = tag or meta["candidate"]
    require(choice in CANDIDATES, "Unknown participant model")
    trained = "experience" if choice == "vote" else choice
    pin = meta["files"][f"fits/{trained}/model.json"]
    model = validate(read(folder / "fits" / trained / "model.json", pin))
    require(
        model["tag"] == trained and model["fit_n"] == 22923 and model["cutoff"] == domain.FINAL,
        "Unexpected final participant fit",
    )
    history_pin = meta["files"]["fits/marks.json"]
    marks = read(folder / "fits" / "marks.json", history_pin)
    known = people.interactions()
    require(
        len(marks) == 14315 and all(type(i) is int and 0 <= i < len(known) for i, _, _ in marks),
        "Partial participant marks",
    )
    timeline = Timeline([prior_row(known[i], win, loss) for i, win, loss in marks])
    timeline.advance(domain.FINAL)
    return dict(
        model=model,
        pin=pin,
        method=choice,
        history=timeline,
        history_pin=history_pin,
        plain=multihead.load("plain") if choice == "vote" else None,
        accepted=meta["selected"] == choice,
    )


def pins(bundle):
    refs = design()["inputs"]
    return dict(
        model=bundle["pin"],
        history=bundle["history_pin"],
        participants=refs["interactions"],
        plain=bundle["plain"]["pin"] if bundle["method"] == "vote" else None,
    )


def forecast(prefix, bundle, *, amounts=(TON,)):
    """Offline replay using a dated history snapshot. Never treat unavailable history as zero."""
    boundary(prefix)
    x = market_inputs(prefix)
    state = entry_model.state(prefix)
    model = bundle["model"]
    method = bundle["method"]
    require(
        sha256(encode(model, pretty=True)).hexdigest() == bundle["pin"]
        and ("experience" if method == "vote" else method) == model["tag"]
        and x["t0"] >= model["cutoff"],
        "Changed model or missing history",
    )
    require(
        0 < len(amounts) == len(set(amounts)) <= len(ladder.SIZES), "Distinct registered sizes required"
    )
    for amt in amounts:
        ladder.check_size(amt)
    result = dict(
        jetton=x["jetton"],
        t0=x["t0"],
        decision=iso(x["t0"] + 60),
        method=method,
        accepted=bundle["accepted"],
        model_sha256=bundle["pin"],
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        history_sha256=bundle["history_pin"],
        training_cutoff=iso(model["cutoff"]),
        age_entry=65,
        age_exit=245,
        cost_nanoton=ladder.COST,
        fit_n=model["fit_n"],
        offline_only=True,
        execution_allowed=False,
        verified_on_chain=False,
        amounts=[],
    )
    if not curve.eligible(state, ladder.SIZES[0]):
        return dict(result, status="unavailable")
    timeline = bundle.get("history")
    if timeline is None:
        return dict(result, status="missing_history")
    require(timeline.until == model["cutoff"], "Changed local role ledger")
    if midnight(x["t0"]) < timeline.until:
        # A launch in the first sixty seconds of a UTC day only sees the preceding snapshot.
        timeline = Timeline(timeline.rows).advance(midnight(x["t0"]))
    context = timeline.context()
    age = x["t0"] - context["until"]
    result["history"] = dict(**context, age_seconds=age, stale=context["until"] < midnight(x["t0"]))
    if age < 0 or context["until"] > midnight(x["t0"]) or age > 2 * DAY:
        return dict(result, status="history_out_of_range")
    identity = people.interaction(
        dict(prefix["launch"], account=x["jetton"]),
        [dict(e, account=e["account"].upper()) for e in prefix["events"]],
    )
    require(
        identity["t0"] == x["t0"] and identity["jetton"].upper() == x["jetton"],
        "Mismatched participant first minute",
    )
    extra, flags = timeline.describe(identity)
    result["support"] = flags
    heads = components(model, x, extra[model["tag"]])
    if method == "vote":
        require(bundle["plain"]["model"]["tag"] == "plain", "Incorrect vote reference")
        other = multihead.forecast(prefix, bundle["plain"], amounts=amounts)
        result["plain_sha256"] = bundle["plain"]["pin"]
    for i, amt in enumerate(amounts):
        ok = curve.eligible(state, amt)
        rates = None
        if ok:
            rates, _ = p.rates(x, amt, heads)
            if method == "vote":
                rates = p.combine(rates, other["amounts"][i]["probabilities"])
        result["amounts"].append(dict(amount_nanoton=amt, eligible=ok, probabilities=rates))
    return dict(result, status="ok")
