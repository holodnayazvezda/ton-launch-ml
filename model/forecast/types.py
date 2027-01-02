"""Immutable forecast values and their public JSON representation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

Age = Literal[1, 15, 80]
CLOCKS = {1: (1, 6, 66), 15: (15, 20, 80), 80: (80, 85, 245)}


def observation_age(age: Age | None) -> Age:
    """Combined replay needs 15 seconds. Reject bool and float dictionary aliases."""
    if age is None:
        return 15
    if type(age) is not int or age not in CLOCKS:
        raise ValueError("age must be 1, 15 or 80")
    return age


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
    p_net20: float | None = None
    policy_win_score: float | None = None
    policy_loss20: float | None = None
    policy_writeoff: float | None = None
    policy_priced_loss20: float | None = None

    @property
    def available(self) -> bool:
        return self.reason is None


@dataclass(frozen=True, slots=True)
class ExitEstimates:
    """Net outcomes for the selected exit only. The 20% gain is part of the positive mass."""

    p_positive: float
    p_net20: float
    p_loss20: float
    p_miss: float
    p_writeoff: float


@dataclass(frozen=True, slots=True)
class Proposal:
    """An offline simulation. Decision scores and cash estimates have different meanings."""

    stake_nanoton: int
    entry_age_seconds: int
    exit_age_seconds: int
    win_score: float
    loss20_score: float
    capped_roi: float
    estimates_at_exit: ExitEstimates


@dataclass(frozen=True, slots=True)
class Forecast:
    """Clock describes the profiles. The selected exit is always in proposal."""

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
    proposal: Proposal | None = None
    opening: Forecast | None = None
    issuer_history: bool | None = None
    model_cutoff_utc: int | None = None
    input_completeness_verified: Literal[False] = field(default=False, init=False)
    trading_signal: Literal[False] = field(default=False, init=False)
    execution_allowed: Literal[False] = field(default=False, init=False)
    research_only: Literal[True] = field(default=True, init=False)

    @property
    def available(self) -> bool:
        return self.reason is None

    def as_dict(self) -> dict:
        payload = asdict(self)
        for stage, record in ((self, payload), (self.opening, payload["opening"])):
            if stage is not None:
                record["available"] = stage.available
                for item, profile in zip(
                    record["profiles"], stage.profiles, strict=True
                ):
                    item["available"] = profile.available
        return payload
