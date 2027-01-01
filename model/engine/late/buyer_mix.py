"""Age-80 path to a positive cash result. No calls for post-entry events."""

import math

from model.engine.common.artifacts import require
from model.engine.late import arrivals as arrivals_view
from model.engine.late import probabilities


def infer(operator, sample_weights, events):
    """Combine external and creator-only demand without double-counting buyers."""
    external = arrivals_view.probability(operator["other"], events)
    any_buyer = arrivals_view.probability(operator["any"], events)
    require(
        0 <= external <= any_buyer + 1e-12 and any_buyer <= 1,
        "Impossible purchase mixture",
    )
    any_buyer = max(external, any_buyer)
    creator_only = any_buyer - external
    masses = [
        math.fsum(map(sample_weights.__getitem__, indices))
        for indices in operator["classes"]
    ]
    no_buy, creator_miss, creator_hit, external_miss, external_hit = masses
    creator_mass = creator_miss + creator_hit
    external_mass = external_miss + external_hit
    require(
        abs(math.fsum(masses) - 1) < 1e-10
        and min(no_buy, creator_mass, external_mass) > 0
        and min(masses) >= 0,
        "Role support",
    )
    given_external = external_hit / external_mass
    given_creator = creator_hit / creator_mass
    sufficient = external * given_external + creator_only * given_creator
    require(0 <= sufficient <= any_buyer + 1e-12, "Invalid hurdle probability")
    return {
        "external": external,
        "creator_only": creator_only,
        "sufficient_given_external": given_external,
        "sufficient_given_creator_only": given_creator,
        "p_sufficient_1ton": sufficient,
        "by_nanoton": {
            str(stake): low + (high - low) * sufficient
            for stake, (low, high) in zip(
                probabilities.SIZES, operator["conversion"], strict=True
            )
        },
    }
