"""Convert engine output to the same public schema for both observation windows."""

from __future__ import annotations

from model.engine.late.probabilities import SIZES

from .types import (
    CLOCKS,
    Age,
    Cash,
    CurveScenario,
    Demand,
    Depth,
    Forecast,
    Grid,
    OrdinaryExit,
    Payoff,
    Profile,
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


def _early_profile(row, selection, stake_nanoton: int) -> Profile:
    key = str(stake_nanoton)
    cash_profile = row["cash15"]["by_nanoton"][key]
    if cash_profile is None:
        return Profile(stake_nanoton, row["profiles"][key]["status"])
    policy_profile = selection["by_nanoton"][key]
    probability_profile = row["v3_plus"]["by_nanoton"][key]
    return Profile(
        stake_nanoton,
        None,
        p_positive=cash_profile["p_positive"],
        p_loss20=cash_profile["p_loss20"],
        p_miss=cash_profile["p_ordinary_miss"],
        p_writeoff=cash_profile["p_writeoff"],
        mean_capped_roi=cash_profile["mean_capped_roi"],
        policy_capped_roi=policy_profile["expected_capped_roi"],
        policy_coherent=policy_profile["coherent"],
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


def _depth(depth):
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


def _scenario(scenario):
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


def _size_sensitivity(route, stake_nanoton):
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
    probabilities = row["by_nanoton"][str(stake_nanoton)]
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
    payoff = row["payoff"][str(stake_nanoton)]
    return Profile(
        stake_nanoton,
        None,
        p_positive=probabilities["positive"],
        size_sensitivity=_size_sensitivity(row.get("route"), stake_nanoton),
        p_positive_via_reserve=row["route"]["by_nanoton"][str(stake_nanoton)]
        if row.get("route")
        else None,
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


def early_forecast(row) -> Forecast:
    probability_panel, cash = row["v3_plus"], row["cash15"]
    policy = probability_panel["policy"]
    policy_source = probability_panel["policy_source"]
    policy_panel = row["v3"] if policy_source == "v3" else probability_panel
    # Forward the original decision, including ties and abstentions. Never
    # choose a stake from the independently reconstructed cash distribution.
    if policy_source not in ("v3", "plus") or policy_panel["policy"] != policy:
        raise RuntimeError("Selection and published policy disagree")
    diagnostics = probability_panel["diagnostics"] or {}
    if cash is None:
        reason = policy["reason"] or row["status"]
        profiles = unavailable(15, reason).profiles
    else:
        profiles = tuple(
            _early_profile(row, policy_panel, stake_nanoton) for stake_nanoton in SIZES
        )
        reason = (
            None
            if any(profile.available for profile in profiles)
            else "no_available_profile"
        )
    stake = policy["stake_nanoton"]
    if policy["state"] == "watch":
        if type(stake) is not int or not any(
            profile.available
            and profile.stake_nanoton == stake
            and profile.policy_coherent
            and profile.policy_capped_roi is not None
            and profile.policy_capped_roi > 0
            for profile in profiles
        ):
            raise RuntimeError("Missing or unusable watch profile")
    elif policy["state"] not in ("skip", "abstain") or stake is not None:
        raise RuntimeError("Unexpected policy state or stake")
    return Forecast(
        CLOCKS[15],
        profiles,
        reason,
        row["token_sha256"],
        row["t0"],
        diagnostics.get("fee_bps"),
        coverage_warning=diagnostics.get("coverage_warning"),
        policy_state=policy["state"],
        policy_reason=policy["reason"],
        policy_source=policy_source,
        policy_stake_nanoton=stake,
        policy_weights_precede_launch=policy_panel["weights_precede_launch"],
        plus_weights_precede_launch=probability_panel["weights_precede_launch"],
        cash_weights_precede_launch=cash["weights_precede_launch"] if cash else None,
        support_precedes_launch=cash.get("support_precedes_launch") if cash else None,
        depth_precedes_launch=cash.get("depth_precedes_launch") if cash else None,
        bounded_precedes_launch=cash.get("bounded_precedes_launch") if cash else None,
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
