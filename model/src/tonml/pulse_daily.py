from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from . import participants as people


@dataclass(frozen=True, slots=True)
class _Ledger:
    """Keep the original participant transform, without exposing its mutable training state."""

    pending_cutoff: int
    span: int
    pin: str
    items: tuple
    totals: MappingProxyType
    as_creator: MappingProxyType
    as_buyer: MappingProxyType
    repeated: MappingProxyType
    co: MappingProxyType

    @classmethod
    def build(cls, until, span, rows, pin):
        state = people.Memory()
        state.advance(until, (m.history() for m in rows if m.t0 >= until - span))

        def roles(table):
            return MappingProxyType({k: MappingProxyType(v) for k, v in table.items()})

        return cls(
            state.pending_cutoff,
            span,
            pin,
            tuple((MappingProxyType(x), MappingProxyType(y)) for x, y in state.items),
            MappingProxyType(state.totals),
            roles(state.as_creator),
            roles(state.as_buyer),
            MappingProxyType(state.repeated),
            MappingProxyType(state.co),
        )

    def design(self, x):
        return people.Memory.design(self, x)

    def __deepcopy__(self, memo):
        # A copied batch can safely share the same immutable ledger.
        return self
