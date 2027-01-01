from dataclasses import asdict, dataclass

from model.engine.chain import validation as dex

FEE_DENOMINATOR = 10_000


@dataclass(frozen=True)
class CurveParameters:
    alpha: int
    beta: int
    on_sell_supply: int
    raising_funds: int
    base_fee_bps: int

    def __post_init__(self):
        dex.require(
            all(type(value) is int for value in asdict(self).values())
            and 0 < self.on_sell_supply < self.alpha
            and self.beta > 0
            and self.raising_funds > 0
            and 0 <= self.base_fee_bps < FEE_DENOMINATOR,
            "invalid Uranus curve parameters",
        )


@dataclass(frozen=True)
class CurveState:
    supply: int
    raised_funds: int
    graduated: bool = False


def storage_curve(data):
    cell = data.begin_parse()
    initialized, migrated = cell.load_bool(), cell.load_bool()
    config = cell.load_ref().begin_parse()
    base_fee_bps = cell.load_uint(16)
    graduated = cell.load_bool()
    alpha, beta, on_sell_supply = (cell.load_coins() for _ in range(3))
    raised, current_supply, max_supply, creator_fees, static_partner_fees = (
        cell.load_coins() for _ in range(5)
    )
    dex.require(
        cell.remaining_bits == 16 and cell.remaining_refs == 1,
        "unsupported v3.1 curve data layout",
    )
    config.load_address()  # Creator.
    config.load_address()  # Controller.
    config.load_ref()  # Metadata.
    raising_funds, liquidity_supply = config.load_coins(), config.load_coins()
    config.load_uint(128)  # Launch seed.
    dex.require(
        config.remaining_bits == config.remaining_refs == 0
        and on_sell_supply + liquidity_supply == max_supply,
        "Meme config and supply allocation disagree",
    )
    params = CurveParameters(alpha, beta, on_sell_supply, raising_funds, base_fee_bps)
    return (
        params,
        CurveState(current_supply, raised, graduated),
        initialized,
        migrated,
        (creator_fees, static_partner_fees),
    )
