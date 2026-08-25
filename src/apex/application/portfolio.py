"""Portfolio: what the account looks like right now.

The seam between the broker's view of the world and the risk manager's. The
broker reports positions in their own quote currencies; the risk manager needs
one currency and a handful of derived figures. This is where the conversion
happens, once, with rates — and where it fails loudly when a rate is missing
rather than adding a JPY notional to a USD one.

It also carries the state that must survive a restart: the equity high-water
mark, the session's starting equity, and the run of consecutive losses. Those
come from the database, not from the broker, because the broker has never heard
of them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal

from apex.domain.account import AccountSnapshot
from apex.domain.money import Money
from apex.domain.order import Position
from apex.domain.risk import RiskState
from apex.errors import DomainError
from apex.ports.broker import BrokerPort
from apex.ports.rates import RateSource, convert

__all__ = ["Portfolio", "SessionState"]


@dataclass(frozen=True, slots=True)
class SessionState:
    """The parts of risk state the broker cannot tell us.

    Loaded from :class:`~apex.storage.models.EngineStateRow` at startup and
    written back as it changes. Every field here is a reason the engine cannot
    simply be restarted into a clean slate.

    Args:
        peak_equity: The high-water mark. Re-seeding this from current equity on
            startup disarms the drawdown breaker exactly when a crash has just
            caused the restart, which is the worst possible moment.
        day_start_equity: Equity at the open of the venue's session.
        day_realised_pnl: Banked P&L today. Negative is a loss.
        consecutive_losses: Losers in a row.
        trading_day: The venue's session date as ``YYYY-MM-DD``. Not the UTC
            date: a daily limit that rolls at UTC midnight resets in the middle
            of the New York session.
    """

    peak_equity: Money
    day_start_equity: Money
    day_realised_pnl: Money
    consecutive_losses: int = 0
    trading_day: str = ""

    def with_equity(self, equity: Money) -> SessionState:
        """Raise the high-water mark if this is a new high. Never lower it."""
        if equity.currency != self.peak_equity.currency:
            raise DomainError(
                f"equity is in {equity.currency} but the peak is in "
                f"{self.peak_equity.currency}"
            )
        if equity.amount <= self.peak_equity.amount:
            return self
        return SessionState(
            peak_equity=equity,
            day_start_equity=self.day_start_equity,
            day_realised_pnl=self.day_realised_pnl,
            consecutive_losses=self.consecutive_losses,
            trading_day=self.trading_day,
        )

    def rolled_to(self, trading_day: str, equity: Money) -> SessionState:
        """Start a new session: reset the daily counters, keep the peak.

        The peak deliberately survives. A drawdown does not stop mattering
        because the clock passed midnight.
        """
        return SessionState(
            peak_equity=self.peak_equity,
            day_start_equity=equity,
            day_realised_pnl=Money(Decimal(0), equity.currency),
            consecutive_losses=self.consecutive_losses,
            trading_day=trading_day,
        )


@dataclass(slots=True)
class Portfolio:
    """A cached view of account and positions, refreshed once per cycle.

    Cached deliberately. Every risk check within a cycle must see the same
    account state: a manager that re-read equity between two checks could
    approve a trade against a figure that has already moved, and two positions
    sized against different equities are two different risk decisions dressed as
    one.

    Args:
        broker: Where the truth lives.
        rates: Converts position notionals into the account currency.
        account_currency: What the account is denominated in.
    """

    broker: BrokerPort
    rates: RateSource
    account_currency: str
    _snapshot: AccountSnapshot | None = field(default=None, init=False)
    _positions: tuple[Position, ...] = field(default_factory=tuple, init=False)

    async def refresh(self) -> None:
        """Pull account and positions from the broker.

        Both, in one place, so they describe the same instant. Fetching them
        separately at different points in a cycle produces an equity figure that
        does not match the positions it is supposed to include.
        """
        self._snapshot = await self.broker.account()
        self._positions = tuple(await self.broker.positions())

    def attribute(self, author_of: Callable[[Position], str]) -> None:
        """Stamp each held position with the strategy that opened it.

        A venue returns a ticket, a size and a price; who asked for the trade is
        ours to know. Anything downstream that reasons per strategy — a
        strategy-managed exit, a per-strategy position cap — sees nothing
        without this, and sees it as "no strategy" rather than as an error.
        """
        self._positions = tuple(
            position if position.strategy else replace(position, strategy=author_of(position))
            for position in self._positions
        )

    @property
    def snapshot(self) -> AccountSnapshot:
        if self._snapshot is None:
            raise DomainError(
                "portfolio has not been refreshed; call refresh() before reading it. "
                "Sizing against a stale or absent account figure is how a position "
                "gets built on numbers from a previous cycle."
            )
        return self._snapshot

    @property
    def positions(self) -> tuple[Position, ...]:
        return self._positions

    @property
    def equity(self) -> Money:
        return self.snapshot.equity

    def position_for(self, symbol: str) -> Position | None:
        for position in self._positions:
            if position.instrument.symbol == symbol:
                return position
        return None

    def open_notional(self, at: datetime, *, prices: dict[str, Decimal] | None = None) -> Money:
        """Total notional of open positions, in the account currency.

        Args:
            at: The instant to price the conversion at.
            prices: Current prices per symbol. Falls back to entry price where a
                current one is not available, which understates the exposure of
                a position that has run — acceptable, and noted, because the
                alternative is refusing to report exposure at all.

        Raises:
            DomainError: if a currency cannot be converted. Adding a JPY
                notional to a USD one at face value is wrong by two orders of
                magnitude, so this refuses rather than approximating.
        """
        total = Money(Decimal(0), self.account_currency)
        for position in self._positions:
            price = (prices or {}).get(position.instrument.symbol, position.entry_price)
            notional = Money(
                position.quantity * price, position.instrument.quote_currency
            )
            total = total + convert(notional, self.account_currency, self.rates, at)
        return total

    def to_risk_state(
        self,
        session: SessionState,
        *,
        at: datetime,
        prices: dict[str, Decimal] | None = None,
    ) -> RiskState:
        """Assemble everything the risk manager needs into one value.

        The conversion point between "what the broker says" and "what the rules
        are evaluated against". Keeping it in one method means there is a single
        place where a unit mismatch could be introduced, and it is checked.
        """
        snapshot = self.snapshot
        return RiskState(
            equity=snapshot.equity,
            peak_equity=session.peak_equity,
            day_start_equity=session.day_start_equity,
            day_realised_pnl=session.day_realised_pnl,
            free_margin_ratio=snapshot.free_margin_ratio,
            consecutive_losses=session.consecutive_losses,
            open_positions=self._positions,
            open_notional=self.open_notional(at, prices=prices),
        )
