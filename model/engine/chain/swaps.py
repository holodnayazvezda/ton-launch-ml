from dataclasses import dataclass

from model.engine.chain import validation as dex

BUY_EVENT = 0xA0AA6BC2
SELL_EVENT = 0x3AB0FCCC
BUY_REQUEST = 0x94826557
SELL_REQUEST = 0x646AD424
FEE_NAMES = ("creator", "protocol", "partner", "referrer")


@dataclass(frozen=True)
class Trade:
    side: str
    trader: str
    amount_in: int
    amount_out: int
    fees_nanoton: dict
    circulating_supply_raw: int
    raised_funds_nanoton: int
    graduated: bool | None

    @property
    def quote_nanoton(self):
        return self.amount_in if self.side == "buy" else self.amount_out

    @property
    def jetton_raw(self):
        return self.amount_out if self.side == "buy" else self.amount_in


def event_trade(body):
    """Decode the exact field layout published for v3.1, including inline fees."""
    source = body.begin_parse()
    operation = source.load_uint(32)
    dex.require(
        operation in (BUY_EVENT, SELL_EVENT), "not a documented Uranus trade event"
    )
    buying = operation == BUY_EVENT
    trader = dex.raw_address(source.load_address())
    amount_in, amount_out = source.load_coins(), source.load_coins()
    fees = {name: source.load_coins() for name in FEE_NAMES}
    supply, raised = source.load_coins(), source.load_coins()
    graduated = source.load_bool() if buying else None
    dex.require(
        trader is not None and min(amount_in, amount_out) > 0,
        "trade event does not identify a trader and positive amounts",
    )
    dex.require(
        source.remaining_bits == source.remaining_refs == 0,
        "unsupported trailing fields in Uranus trade event",
    )
    return Trade(
        "buy" if buying else "sell",
        trader,
        amount_in,
        amount_out,
        fees,
        supply,
        raised,
        graduated,
    )
