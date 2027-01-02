"""Convert engine output to the public profiles and a single offline proposal."""

from __future__ import annotations

from model.engine.common.manifest import FROZEN_UTC
from model.engine.late.probabilities import SIZES
from model.engine.pricing.execution import token

from .types import (
    CLOCKS,
    Age,
    Cash,
    CurveScenario,
    Demand,
    Depth,
    ExitEstimates,
    Forecast,
    Grid,
    OrdinaryExit,
    Payoff,
    Profile,
    Proposal,
    Route,
    SingleBuy,
    SizeSensitivity,
)


def unavailable(age: Age, reason: str) -> Forecast:
    return Forecast(
        CLOCKS[age],
        tuple(Profile(stake_nanoton, reason) for stake_nanoton in SIZES),
        reason,
    )


def _early_profile(row, decision, index: int) -> Profile:
    stake_nanoton = SIZES[index]
    key = str(stake_nanoton)
    cash_profile = row["cash15"]["by_nanoton"][key]
    if cash_profile is None:
        return Profile(stake_nanoton, row["profiles"][key]["status"])
    roi, win, _ = map(float, decision.reference[index])
    loss, writeoff, priced_loss = map(float, decision.adverse[index])
    probability_profile = row["v3_plus"]["by_nanoton"][key]
    return Profile(
        stake_nanoton,
        None,
        p_positive=cash_profile["p_positive"],
        p_loss20=cash_profile["p_loss20"],
        p_miss=cash_profile["p_ordinary_miss"],
        p_writeoff=cash_profile["p_writeoff"],
        mean_capped_roi=cash_profile["mean_capped_roi"],
        p_net20=cash_profile["p_net20"],
        policy_capped_roi=roi,
        policy_win_score=win,
        policy_loss20=loss,
        policy_writeoff=writeoff,
        policy_priced_loss20=priced_loss,
        policy_coherent=bool(decision.coherent[index]),
        marginals_consistent=probability_profile["marginals_consistent"],
        cash=Cash(
            cash_profile["p_net20"],
            tuple(cash_profile["quantiles_nanoton"]),
            cash_profile["same_fee_hits"],
            cash_profile["same_fee_n"],
            _scenario(cash_profile.get("curve_scenario")),
            _depth(cash_profile.get("depth")),
        ),
    )


def _depth(depth) -> Depth | None:
    if depth is None:
        return None
    ordinary_exit = depth.get("ordinary_exit")
    projected_exit = (
        OrdinaryExit(
            ordinary_exit["lower_nt"],
            tuple(ordinary_exit["quantiles_nanoton"]),
            tuple(ordinary_exit["incompatible_quantiles"]),
            ordinary_exit["p_loss20"],
            ordinary_exit["mass_at_minimum"],
            ordinary_exit["moved_mass"],
        )
        if ordinary_exit
        else None
    )
    return Depth(
        tuple(depth["quantiles_nanoton"]),
        depth["bucket"],
        depth["fee_bucket_n"],
        projected_exit,
    )


def _scenario(scenario) -> CurveScenario | None:
    if scenario is None:
        return None
    return CurveScenario(
        scenario["status"],
        scenario["lower_nt"],
        scenario.get("sale_fraction"),
        scenario.get("flat_nt"),
        scenario.get("exit_all_nt"),
        tuple(scenario["projected_quantiles_nanoton"]),
        scenario["projected_mass_at_minimum"],
        scenario["projected_p_loss20"],
        scenario["moved_mass"],
    )


def _size_sensitivity(route, stake_nanoton: int) -> SizeSensitivity | None:
    payload = (route or {}).get("size_sensitivity")
    if not payload:
        return None
    sensitivity = payload["by_nanoton"][str(stake_nanoton)]
    if not sensitivity["supported"]:
        return None
    return SizeSensitivity(
        sensitivity["required_credit_nt"],
        sensitivity["p_flow"],
        sensitivity["p_positive"],
        sensitivity["compatible_with_grid"],
        payload["weights_precede_launch"],
    )


def _late_profile(row, stake_nanoton: int) -> Profile:
    key = str(stake_nanoton)
    route = row.get("route")
    probabilities = row["by_nanoton"][key]
    buy_scenario = probabilities["single_buy_scenario"]
    single_buy = (
        None
        if buy_scenario is None
        else SingleBuy(
            buy_scenario["status"],
            buy_scenario["flat_net_nt"],
            buy_scenario["break_even_nt"],
            buy_scenario.get("payment_plus20_nt"),
        )
    )
    payoff = row["payoff"][key]
    return Profile(
        stake_nanoton,
        None,
        p_positive=probabilities["positive"],
        size_sensitivity=_size_sensitivity(route, stake_nanoton),
        p_positive_via_reserve=route["by_nanoton"][key] if route else None,
        p_loss20=probabilities["loss20"],
        p_miss=probabilities["miss"],
        p_writeoff=probabilities["unresolved"],
        mean_capped_roi=payoff["mean"],
        grid=Grid(
            probabilities["nominal20"],
            probabilities["loss_known_joint"],
            tuple(probabilities["on_boundary"]),
            single_buy,
        ),
        payoff=Payoff(
            payoff["given_win"],
            payoff["given_nonwin_cost"],
            payoff["break_even_probability_at_same_severities"],
            payoff["sensitivity_excluding_unknown"],
            payoff["positive_samples"],
            payoff["effective_positives"],
        ),
    )


def _skip_reason(profiles: tuple[Profile, ...]) -> str:
    available = [p for p in profiles if p.available]
    if not available:
        return "no_eligible_stake"
    coherent = [p for p in available if p.policy_coherent]
    if not coherent:
        return "incoherent_reference"
    if not any(p.policy_capped_roi > 0 for p in coherent):
        return "nonpositive_estimate"
    return "insufficient_win_score"


def _policy(profiles, proposal, age, activation, cutoff):
    return dict(
        policy_state="watch" if proposal else "skip",
        policy_reason=None if proposal else _skip_reason(profiles),
        policy_source="opening" if age == 1 else "adaptive_exit",
        policy_stake_nanoton=proposal.stake_nanoton if proposal else None,
        policy_weights_precede_launch=activation > FROZEN_UTC,
        proposal=proposal,
        model_cutoff_utc=cutoff,
    )


def opening_forecast(launch, prediction, cutoff) -> Forecast:
    profiles = []
    proposal = None
    for index, stake in enumerate(SIZES):
        if not prediction.eligible[index]:
            profiles.append(Profile(stake, "unavailable_quote"))
            continue
        roi, win, loss, gain, miss, writeoff = map(float, prediction.raw[index])
        profiles.append(
            Profile(
                stake,
                None,
                p_positive=win,
                p_loss20=loss,
                p_miss=miss,
                mean_capped_roi=roi,
                p_writeoff=writeoff,
                p_net20=gain,
                policy_capped_roi=roi,
                policy_win_score=win,
                policy_coherent=True,
                policy_loss20=loss,
                policy_writeoff=writeoff,
                policy_priced_loss20=loss - writeoff,
            )
        )
        if prediction.chosen == index:
            proposal = Proposal(
                stake,
                CLOCKS[1][1],
                CLOCKS[1][2],
                win,
                loss,
                roi,
                ExitEstimates(win, gain, loss, miss, writeoff),
            )
    profiles = tuple(profiles)
    activation = launch["activation_utc"]
    return Forecast(
        CLOCKS[1],
        profiles,
        None,
        token(launch["account"]),
        activation,
        prediction.fee,
        issuer_history=prediction.repeat,
        **_policy(profiles, proposal, 1, activation, cutoff),
    )


def exit_forecast(row, decision, cutoff) -> Forecast:
    panel, cash = row["v3_plus"], row["cash15"]
    diagnostics = panel["diagnostics"]
    profiles = tuple(_early_profile(row, decision, i) for i in range(len(SIZES)))
    proposal = None
    if decision.chosen >= 0:
        roi, win, loss = map(float, decision.exit_scores)
        miss, writeoff, priced_loss, _, small_gain, gain = map(
            float, decision.distribution
        )
        estimates = ExitEstimates(
            small_gain + gain, gain, writeoff + priced_loss, miss, writeoff
        )
        proposal = Proposal(
            SIZES[decision.chosen],
            CLOCKS[15][1],
            decision.exit_age,
            win,
            loss,
            roi,
            estimates,
        )
    return Forecast(
        CLOCKS[15],
        profiles,
        None,
        row["token_sha256"],
        row["t0"],
        diagnostics["fee_bps"],
        coverage_warning=diagnostics.get("coverage_warning"),
        plus_weights_precede_launch=panel["weights_precede_launch"],
        cash_weights_precede_launch=cash["weights_precede_launch"],
        support_precedes_launch=cash.get("support_precedes_launch"),
        depth_precedes_launch=cash.get("depth_precedes_launch"),
        bounded_precedes_launch=cash.get("bounded_precedes_launch"),
        **_policy(profiles, proposal, 15, row["t0"], cutoff),
    )


def late_forecast(row) -> Forecast:
    reason = row["reason"]
    demand = None
    reserve_route = None
    if reason is None:
        if route_values := row.get("route"):
            reserve_route = Route(
                route_values["external"],
                route_values["creator_only"],
                route_values["sufficient_given_external"],
                route_values["sufficient_given_creator_only"],
                route_values["p_sufficient_1ton"],
                route_values["weights_precede_launch"],
            )
        profiles = tuple(_late_profile(row, stake_nanoton) for stake_nanoton in SIZES)
        demand_values = row["demand"]
        demand = Demand(
            demand_values["probability"],
            demand_values["age_from"],
            demand_values["age_until_exclusive"],
            demand_values["training_precedes_launch"],
            demand_values["process_probability"],
            demand_values["blended_probability"],
            demand_values["process_precedes_launch"],
            demand_values["observed_trades"],
            demand_values["process_at_least_2"],
            demand_values["process_at_least_3"],
            demand_values["process_at_least_5"],
            demand_values["process_at_least_10"],
        )
    else:
        profiles = unavailable(80, reason).profiles
    return Forecast(
        CLOCKS[80],
        profiles,
        reason,
        row["token_sha256"],
        row["activation_utc"],
        row["fee_bps"],
        group=row.get("group"),
        demand=demand,
        route=reserve_route,
        grid_rule_precedes_launch=row["training_and_rule_before_launch"],
        payoff_precedes_launch=row["combination_precedes_launch"],
    )
