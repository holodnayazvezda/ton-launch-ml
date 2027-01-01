"""One resident, read-only Uranus 3.1 session. Supply raw pages, never events or scores.

The declared end time is an external assertion, not a proof of completeness.
Use one Session per serial caller. No I/O is needed after construction.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from time import perf_counter_ns
from typing import Literal

from ton_v2 import market, release

from ton_v3_plus import cash_view, partition, payoff_view, route_view, second

Age = Literal[15, 80]
SIZES = partition.SIZES
_CLOCKS = {15: (15, 20, 80), 80: (80, 85, 245)}


@dataclass(frozen=True, slots=True)
class CurveScenario:
    """Conditional ordinary sales, given admission. Quantiles include write-offs."""

    status: str
    lower_nt: int
    sale_fraction: float | None
    flat_nt: int | None
    exit_all_nt: int | None
    projected_quantiles_nanoton: tuple[int, int, int]
    projected_mass_at_minimum: float
    projected_p_loss20: float
    moved_mass: float


@dataclass(frozen=True, slots=True)
class OrdinaryExit:
    """Conditional correction on the same curve. Mass at minimum includes relocated weight."""

    lower_nt: int
    quantiles_nanoton: tuple[int, int, int]
    incompatible_quantiles: tuple[str, ...]
    p_loss20: float
    mass_at_minimum: float
    moved_mass: float


@dataclass(frozen=True, slots=True)
class Depth:
    """Net q10/q50/q90 conditional on reserve depth, preserving cash mean and bands."""

    quantiles_nanoton: tuple[int, int, int]
    bucket: int
    fee_bucket_n: int
    ordinary_exit: OrdinaryExit | None = None


@dataclass(frozen=True, slots=True)
class Cash:
    """The +15 distribution. Quantiles are net P/L, not final balances."""

    p_net20: float
    quantiles_nanoton: tuple[int, int, int]
    same_fee_hits: int
    same_fee_n: int
    curve_scenario: CurveScenario | None = None
    depth: Depth | None = None


@dataclass(frozen=True, slots=True)
class SingleBuy:
    """A hypothetical additional external purchase, not a proposed order."""

    status: str
    flat_net_nt: int | None
    break_even_nt: int | None
    payment_plus20_nt: int | None


@dataclass(frozen=True, slots=True)
class Grid:
    """Age +80. Nominal 20% is not cash net 20%."""

    p_nominal20: float
    p_loss_known_joint: float
    on_boundary: tuple[str, ...]
    single_buy: SingleBuy | None


@dataclass(frozen=True, slots=True)
class Payoff:
    given_win: float | None
    given_nonwin_cost: float | None
    break_even_probability_at_same_severities: float | None
    sensitivity_excluding_unknown: float | None
    positive_samples: int
    effective_positives: float | None


@dataclass(frozen=True, slots=True)
class Demand:
    """Probability of at least one executed buy from another address."""

    probability: float
    age_from: int
    age_until_exclusive: int
    training_precedes_launch: bool
    process_probability: float
    blended_probability: float
    process_precedes_launch: bool
    observed_trades: int
    process_at_least_2: float
    process_at_least_3: float
    process_at_least_5: float
    process_at_least_10: float


@dataclass(frozen=True, slots=True)
class Route:
    """Experimental path via the one-TON reserve target, never a grid input."""

    external: float
    creator_only: float
    sufficient_given_external: float
    sufficient_given_creator_only: float
    p_sufficient_1ton: float
    weights_precede_launch: bool


@dataclass(frozen=True, slots=True)
class SizeSensitivity:
    """Different threshold per stake. The alternative is separate from the grid."""

    required_credit_nt: int
    p_flow: float
    p_positive: float
    compatible_with_grid: bool
    weights_precede_launch: bool


@dataclass(frozen=True, slots=True)
class Profile:
    """Keep the +15 selection score separate from the reconstructed cash mean."""

    stake_nanoton: int
    reason: str | None
    p_positive: float | None = None
    p_loss20: float | None = None
    p_miss: float | None = None
    p_writeoff: float | None = None
    mean_capped_roi: float | None = None
    cash: Cash | None = None
    grid: Grid | None = None
    payoff: Payoff | None = None
    p_positive_via_reserve: float | None = None
    size_sensitivity: SizeSensitivity | None = None
    policy_capped_roi: float | None = None
    policy_coherent: bool | None = None
    marginals_consistent: bool | None = None

    @property
    def available(self) -> bool:
        return self.reason is None


@dataclass(frozen=True, slots=True)
class Forecast:
    """Clock = observation end, simulated entry, simulated exit in seconds."""

    clock: tuple[int, int, int]
    profiles: tuple[Profile, ...]
    reason: str | None
    token_sha256: str | None = None
    activation_utc: int | None = None
    fee_bps: int | None = None
    coverage_warning: str | None = None
    policy_state: str | None = None
    policy_reason: str | None = None
    group: str | None = None
    demand: Demand | None = None
    cash_weights_precede_launch: bool | None = None
    support_precedes_launch: bool | None = None
    grid_rule_precedes_launch: bool | None = None
    payoff_precedes_launch: bool | None = None
    depth_precedes_launch: bool | None = None
    bounded_precedes_launch: bool | None = None
    route: Route | None = None
    policy_source: str | None = None
    policy_stake_nanoton: int | None = None
    policy_weights_precede_launch: bool | None = None
    plus_weights_precede_launch: bool | None = None
    input_completeness_verified: Literal[False] = field(default=False, init=False)
    trading_signal: Literal[False] = field(default=False, init=False)
    execution_allowed: Literal[False] = field(default=False, init=False)
    research_only: Literal[True] = field(default=True, init=False)

    @property
    def available(self) -> bool:
        return self.reason is None

    def as_dict(self) -> dict:
        out = asdict(self)
        out["available"] = self.available
        for item, q in zip(out["profiles"], self.profiles, strict=True):
            item["available"] = q.available
        return out


@dataclass(slots=True)
class _Request:
    """Keep checks local to one invocation even if the engine masks exceptions."""

    raw: bytes = field(repr=False)
    age: Age
    until: int
    token: str | None = field(repr=False)
    failure: str = "invalid_evidence"

    def require(self, ok: bool, code: str) -> None:
        if not ok:
            self.failure = code
            raise ValueError(code)


class _Memory:
    """Instance-local byte port of ton_efficient_local._read_pair.

    Reuse the release's page, chain, genesis, time and curve checks verbatim.
    Bytes are immutable, so the file descriptor checks do not apply.
    """

    def __init__(self, engine):
        self._engine = engine
        self._decode = engine._decode

    def _read_pair(self, factory, request: _Request, expected, first):
        prefix = request.raw
        local = self._engine.local
        pattern = self._engine.pattern
        feed = first.probe.feed
        blobs = (factory, prefix)
        local._need(
            all(type(b) is bytes and 0 < len(b) <= first.probe.MAX_BODY for b in blobs),
            "Raw page size/type",
        )
        pins = tuple(sha256(b).hexdigest() for b in blobs)
        request.require(expected is None or expected == pins, "page_checksum_mismatch")
        factories = local._page(factory, feed.idx, feed.FACTORY)
        rows = local._page(prefix, feed.idx)
        pair = feed.factory_candidates(factories).get(rows[0]["account"])
        local._need(pair is not None, "Factory launch")
        t0 = rows[0]["now"]
        request.require(request.until == t0 + request.age, "cutoff_mismatch")
        if request.token is not None:
            request.require(
                type(request.token) is str
                and market.token(rows[0]["account"]) == request.token,
                "token_mismatch",
            )
        issued = pattern.ISSUED_NS
        if request.age == 15:
            issued = max(issued, release.core.published.ISSUED_NS)
        request.require(t0 * 10**9 >= issued, "before_base_release")
        local._window(pair[0]["factory_tx"]["chain_utc"], t0, pattern.ISSUED_NS)
        return (
            pair,
            rows,
            {
                "source": "memory",
                "files_sha256": {"factory": pins[0], "prefix": pins[1]},
                "matched_expected_sha256": expected is not None,
                **dict.fromkeys(pattern.CHECKS, False),
            },
        )


def _memory(adapter):
    engine, first = adapter
    return _Memory(engine), first


def _skip(age: Age, reason: str) -> Forecast:
    return Forecast(_CLOCKS[age], tuple(Profile(k, reason) for k in SIZES), reason)


def _early_profile(row, selection, k: int) -> Profile:
    key = str(k)
    v = row["cash15"]["by_nanoton"][key]
    if v is None:
        return Profile(k, row["profiles"][key]["status"])
    score = selection["by_nanoton"][key]
    original = row["v3_plus"]["by_nanoton"][key]
    return Profile(
        k,
        None,
        p_positive=v["p_positive"],
        p_loss20=v["p_loss20"],
        p_miss=v["p_ordinary_miss"],
        p_writeoff=v["p_writeoff"],
        mean_capped_roi=v["mean_capped_roi"],
        policy_capped_roi=score["expected_capped_roi"],
        policy_coherent=score["coherent"],
        marginals_consistent=original["marginals_consistent"],
        cash=Cash(
            v["p_net20"],
            tuple(v["quantiles_nanoton"]),
            v["same_fee_hits"],
            v["same_fee_n"],
            _scenario(v.get("curve_scenario")),
            _depth(v.get("depth")),
        ),
    )


def _depth(q):
    if q is None:
        return None
    b = q.get("ordinary_exit")
    projected = (
        OrdinaryExit(
            b["lower_nt"],
            tuple(b["quantiles_nanoton"]),
            tuple(b["incompatible_quantiles"]),
            b["p_loss20"],
            b["mass_at_minimum"],
            b["moved_mass"],
        )
        if b
        else None
    )
    return Depth(
        tuple(q["quantiles_nanoton"]), q["bucket"], q["fee_bucket_n"], projected
    )


def _scenario(q):
    if q is None:
        return None
    return CurveScenario(
        q["status"],
        q["lower_nt"],
        q.get("sale_fraction"),
        q.get("flat_nt"),
        q.get("exit_all_nt"),
        tuple(q["projected_quantiles_nanoton"]),
        q["projected_mass_at_minimum"],
        q["projected_p_loss20"],
        q["moved_mass"],
    )


def _size_sensitivity(route, k):
    payload = (route or {}).get("size_sensitivity")
    if not payload:
        return None
    info = payload["by_nanoton"][str(k)]
    if not info["supported"]:
        return None
    return SizeSensitivity(
        info["required_credit_nt"],
        info["p_flow"],
        info["p_positive"],
        info["compatible_with_grid"],
        payload["weights_precede_launch"],
    )


def _late_profile(row, k: int) -> Profile:
    g = row["by_nanoton"][str(k)]
    s = g["single_buy_scenario"]
    h = (
        None
        if s is None
        else SingleBuy(
            s["status"],
            s["flat_net_nt"],
            s["break_even_nt"],
            s.get("payment_plus20_nt"),
        )
    )
    p = row["payoff"][str(k)]
    return Profile(
        k,
        None,
        p_positive=g["positive"],
        size_sensitivity=_size_sensitivity(row.get("route"), k),
        p_positive_via_reserve=row["route"]["by_nanoton"][str(k)]
        if row.get("route")
        else None,
        p_loss20=g["loss20"],
        p_miss=g["miss"],
        p_writeoff=g["unresolved"],
        mean_capped_roi=p["mean"],
        grid=Grid(g["nominal20"], g["loss_known_joint"], tuple(g["on_boundary"]), h),
        payoff=Payoff(
            p["given_win"],
            p["given_nonwin_cost"],
            p["break_even_probability_at_same_severities"],
            p["sensitivity_excluding_unknown"],
            p["positive_samples"],
            p["effective_positives"],
        ),
    )


def _early(row) -> Forecast:
    panel, cash = row["v3_plus"], row["cash15"]
    policy = panel["policy"]
    source = panel["policy_source"]
    selection = row["v3"] if source == "v3" else panel
    # Forward the original decision, including ties and abstentions. Never
    # choose a stake from the independently reconstructed cash distribution.
    if source not in ("v3", "plus") or selection["policy"] != policy:
        raise RuntimeError("Selection and published policy disagree")
    info = panel["diagnostics"] or {}
    if cash is None:
        reason = policy["reason"] or row["status"]
        profiles = _skip(15, reason).profiles
    else:
        profiles = tuple(_early_profile(row, selection, k) for k in SIZES)
        reason = None if any(q.available for q in profiles) else "no_available_profile"
    stake = policy["stake_nanoton"]
    if policy["state"] == "watch":
        if type(stake) is not int or not any(
            q.available
            and q.stake_nanoton == stake
            and q.policy_coherent
            and q.policy_capped_roi is not None
            and q.policy_capped_roi > 0
            for q in profiles
        ):
            raise RuntimeError("Missing or unusable watch profile")
    elif policy["state"] not in ("skip", "abstain") or stake is not None:
        raise RuntimeError("Unexpected policy state or stake")
    return Forecast(
        _CLOCKS[15],
        profiles,
        reason,
        row["token_sha256"],
        row["t0"],
        info.get("fee_bps"),
        coverage_warning=info.get("coverage_warning"),
        policy_state=policy["state"],
        policy_reason=policy["reason"],
        policy_source=source,
        policy_stake_nanoton=stake,
        policy_weights_precede_launch=selection["weights_precede_launch"],
        plus_weights_precede_launch=panel["weights_precede_launch"],
        cash_weights_precede_launch=cash["weights_precede_launch"] if cash else None,
        support_precedes_launch=cash.get("support_precedes_launch") if cash else None,
        depth_precedes_launch=cash.get("depth_precedes_launch") if cash else None,
        bounded_precedes_launch=cash.get("bounded_precedes_launch") if cash else None,
    )


def _late(row) -> Forecast:
    reason = row["reason"]
    demand = None
    via = None
    if reason is None:
        if r := row.get("route"):
            via = Route(
                r["external"],
                r["creator_only"],
                r["sufficient_given_external"],
                r["sufficient_given_creator_only"],
                r["p_sufficient_1ton"],
                r["weights_precede_launch"],
            )
        profiles = tuple(_late_profile(row, k) for k in SIZES)
        d = row["demand"]
        demand = Demand(
            d["probability"],
            d["age_from"],
            d["age_until_exclusive"],
            d["training_precedes_launch"],
            d["process_probability"],
            d["blended_probability"],
            d["process_precedes_launch"],
            d["observed_trades"],
            d["process_at_least_2"],
            d["process_at_least_3"],
            d["process_at_least_5"],
            d["process_at_least_10"],
        )
    else:
        profiles = _skip(80, reason).profiles
    return Forecast(
        _CLOCKS[80],
        profiles,
        reason,
        row["token_sha256"],
        row["activation_utc"],
        row["fee_bps"],
        group=row.get("group"),
        demand=demand,
        route=via,
        grid_rule_precedes_launch=row["training_and_rule_before_launch"],
        payoff_precedes_launch=row["combination_precedes_launch"],
    )


class Session:
    """Load both pinned engines once. A call emits four diagnostics, never orders."""

    def __init__(self) -> None:
        if tuple(market.SIZES) != SIZES:
            raise RuntimeError("Incompatible stake grids")
        self._early = cash_view.Session()
        self._late = route_view.Session(payoff_view.load())
        self._early._model._adapter = _memory(self._early._model._adapter)
        self._late.adapter = _memory(self._late.adapter)

    def forecast(
        self,
        factory: bytes,
        master: bytes,
        *,
        age: Age,
        covered_until_utc_exclusive: int,
        expected_pages: tuple[str, str] | None = None,
        expected_token_sha256: str | None = None,
    ) -> Forecast:
        """Score one finalized prefix [activation, activation+age) from raw JSON or gzip.

        The caller supplies the observation cut from acquisition, never the last
        transaction time. SHA-256 pins refer to raw bytes in Factory, master order.
        """
        start = perf_counter_ns()
        if type(age) is not int or age not in _CLOCKS:
            raise ValueError("age must be 15 or 80")
        if type(covered_until_utc_exclusive) is not int:
            return _skip(age, "invalid_cutoff")
        if expected_pages is not None and (
            type(expected_pages) is not tuple
            or len(expected_pages) != 2
            or not all(
                type(v) is str and re.fullmatch("[0-9a-f]{64}", v)
                for v in expected_pages
            )
        ):
            return _skip(age, "invalid_page_pins")
        request = _Request(
            master, age, covered_until_utc_exclusive, expected_token_sha256
        )
        engine = self._early if age == 15 else self._late
        try:
            row = engine.one(factory, request, expected_pages)
        except ValueError:
            return _skip(age, request.failure)
        if row["over_budget"]:
            return _skip(age, "local_timeout")
        section = row["cash15"] if age == 15 else row
        if (
            row["execution_allowed"] is not False
            or row["trading_signal"] is not False
            or (section and tuple(section["clock"]) != _CLOCKS[age])
        ):
            raise RuntimeError("Incompatible offline release")
        result = _early(row) if age == 15 else _late(row)
        if perf_counter_ns() - start > second.LIMIT:
            return _skip(age, "local_timeout")
        return result
