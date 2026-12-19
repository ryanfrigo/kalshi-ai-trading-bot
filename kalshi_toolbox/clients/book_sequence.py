"""Track message continuity for one acknowledged order book subscription.

See https://docs.kalshi.com/websockets/orderbook-updates. A gap invalidates
every market sharing the sequence. A replacement repairs one book at a time.
This tracks transport order only. It does not price or validate book levels.
"""

from dataclasses import dataclass, field
from enum import Enum, auto


class Step(Enum):
    CURRENT = auto()
    GAP = auto()
    INVALID = auto()
    REPEATED = auto()


@dataclass
class BookSequence:
    members: set[str]
    last: int | None = None
    covered: set[str] = field(default_factory=set)

    @property
    def complete(self) -> bool:
        return len(self.members) == len(self.covered)

    def remove(self, tickers: list[str]) -> None:
        self.members.difference_update(tickers)
        self.covered.difference_update(tickers)

    def advance(self, seq: object) -> Step:
        """Include sequenced control responses when checking for missing frames."""
        if type(seq) is not int or seq < 1:
            self.covered.clear()
            return Step.INVALID
        if self.last is not None and seq <= self.last:
            return Step.REPEATED
        gap = self.last is not None and seq != self.last + 1
        self.last = seq
        if gap:
            self.covered.clear()
        return Step.GAP if gap else Step.CURRENT

    def accepts(self, ticker: str, *, snapshot: bool) -> bool:
        """Call only after advancing the sequence for a known, identified market."""
        if ticker not in self.members:
            return False
        if snapshot:
            self.covered.add(ticker)
        return ticker in self.covered
