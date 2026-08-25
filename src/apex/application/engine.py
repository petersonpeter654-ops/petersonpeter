"""The engine cycle.

One class, one method that matters: :meth:`Engine.run_cycle`. Everything the
system does to a market happens inside it, in a fixed order, and that order is
the design.

**Manage before you open.** Existing positions are looked after first, every
cycle, before any new proposal is considered. If a cycle fails partway through,
the failure lands on the part that was about to add risk rather than the part
that was about to reduce it.

**Reconcile before you trade.** A cycle that cannot confirm its position list
matches the broker's does not trade. Every risk check is computed from that
list, so a wrong list makes every check wrong in the same direction.

**One clock, one market view.** The cycle timestamps itself once and builds
every :class:`~apex.domain.market.MarketView` against that instant. Two
strategies evaluated microseconds apart would otherwise see different markets
and produce signals that cannot be compared or ranked.

The engine holds only ports. It has never heard of OANDA, PostgreSQL or FastAPI,
which is what lets the backtest runner drive this exact code with different
adapters underneath.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal

from apex.application.filters import EventFilter
from apex.application.portfolio import Portfolio, SessionState
from apex.application.reconciler import Reconciler, ReconciliationReport
from apex.application.trade_manager import ActionKind, PositionAction, TradeManager
from apex.domain.instrument import Instrument, InstrumentRegistry, default_registry
from apex.domain.market import MarketView
from apex.domain.money import Money
from apex.domain.order import OrderRequest, Position, new_client_order_id
from apex.domain.risk import RiskDecision, RiskManager, VetoReason
from apex.domain.signal import Signal, sort_by_score
from apex.domain.strategies.base import ExitAware, Strategy
from apex.domain.types import OrderType, Timeframe
from apex.errors import (
    InsufficientDataError,
    OrderRejectedError,
    ReconciliationError,
    TransientError,
)
from apex.infra.logging import get_logger
from apex.ports.broker import BrokerPort
from apex.ports.calendar import CalendarPort
from apex.ports.clock import Clock
from apex.ports.market_data import MarketDataPort
from apex.ports.notifier import Notification, NotifierPort, Severity
from apex.ports.rates import RateSource

__all__ = ["CycleResult", "Engine", "EngineConfig"]

log = get_logger(__name__)

# How many submitted orders to remember the context of. One book holds a handful
# of positions at a time, so this is generous by two orders of magnitude and
# exists only so a process that runs for months cannot grow a map without end.
_SUBMISSION_LIMIT = 256


@dataclass(frozen=True, slots=True)
class Submission:
    """What we know about an order that the venue will not report back.

    A venue answers with a ticket, a size and a price. Which strategy asked for
    the trade, and how much money the risk manager decided was at stake, exist
    only here — and both are needed later: the first by a strategy that manages
    its own exit, the second by every statistic quoted in R.

    Attributes:
        strategy: The strategy that proposed the order.
        initial_risk: Money at risk to the stop at entry, in the account
            currency, as the risk manager sized it. ``None`` when the decision
            carried no figure, which keeps R undefined rather than invented.
    """

    strategy: str
    initial_risk: Money | None = None


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """What this engine trades and how it behaves.

    Args:
        name: Identifier used in logs, notifications and every stored row.
            "forex", "crypto", "stocks".
        instruments: The universe. For equities this is refreshed by the
            screener between cycles rather than fixed here.
        account_currency: What the account is denominated in.
        history_bars: Bars fetched per timeframe per instrument. Must exceed the
            longest strategy warmup; recursive indicators need considerably more
            than their period — see
            :func:`~apex.domain.indicators.base.warmup_bars`.
        max_new_positions_per_cycle: How many entries one cycle may open. One by
            default. A cycle that opens five positions at once has taken five
            correlated bets on a single market condition, and the risk manager's
            per-trade limit does not see that.
        dry_run: Evaluate and log everything, submit nothing. The only safe way
            to watch a new configuration against a live feed.
    """

    name: str
    instruments: tuple[Instrument, ...]
    registry: InstrumentRegistry = field(default_factory=default_registry)
    """Contract specifications, for rebuilding a position read back from the
    database. A position rehydrated against a guessed tick size is a position
    sized against the wrong risk."""
    account_currency: str = "USD"
    history_bars: int = 500
    max_new_positions_per_cycle: int = 1
    dry_run: bool = False


@dataclass(slots=True)
class CycleResult:
    """What one cycle did. Returned rather than logged so it can be asserted on."""

    at: datetime
    evaluated: int = 0
    signals: tuple[Signal, ...] = field(default_factory=tuple)
    submitted: tuple[OrderRequest, ...] = field(default_factory=tuple)
    refusals: tuple[tuple[Signal, RiskDecision], ...] = field(default_factory=tuple)
    actions: tuple[PositionAction, ...] = field(default_factory=tuple)
    skipped: dict[str, str] = field(default_factory=dict)
    reconciliation: ReconciliationReport | None = None
    halted: str = ""

    @property
    def traded(self) -> bool:
        return bool(self.submitted)

    def __str__(self) -> str:
        if self.halted:
            return f"cycle at {self.at.isoformat()} halted: {self.halted}"
        return (
            f"cycle at {self.at.isoformat()}: {self.evaluated} evaluated, "
            f"{len(self.signals)} signals, {len(self.submitted)} submitted, "
            f"{len(self.actions)} position actions"
        )


class Engine:
    """Runs one asset class against one broker.

    Three of these run in production — forex, crypto, stocks — each with its own
    broker, calendar and instrument set. They share no state. An engine that
    halts takes nothing else down with it, which is the point of running them
    separately rather than as one loop over three universes.
    """

    def __init__(
        self,
        config: EngineConfig,
        *,
        broker: BrokerPort,
        data: MarketDataPort,
        calendar: CalendarPort,
        clock: Clock,
        rates: RateSource,
        risk: RiskManager,
        strategies: Sequence[Strategy],
        trade_manager: TradeManager | None = None,
        reconciler: Reconciler | None = None,
        notifier: NotifierPort | None = None,
        event_filter: EventFilter | None = None,
    ) -> None:
        self.config = config
        self.broker = broker
        self.data = data
        self.calendar = calendar
        self.clock = clock
        self.risk = risk
        self.strategies = tuple(strategies)
        self.trade_manager = trade_manager or TradeManager()
        self.reconciler = reconciler or Reconciler()
        self.notifier = notifier
        # Optional, and absent means "no calendar configured" rather than "no
        # events exist". Wire apex.adapters.events.NoEvents explicitly for a
        # market that genuinely has none, so the decision is visible.
        self.event_filter = event_filter
        # Who opened each open position, keyed by the venue's id. A broker
        # cannot answer this — MT5 returns a ticket and the comment we sent — so
        # it comes from our own records, refreshed by the runner each cycle.
        # Empty is safe: nothing is attributed and positions are managed exactly
        # as they were before.
        self.position_attribution: dict[str, str] = {}
        # What this process knows about each order it has submitted, keyed by
        # the client order id. MT5 echoes that id back in the position's
        # comment, which makes it the one field on a venue position that leads
        # back to what we decided — and therefore what seeds the map above. Our
        # own records cannot seed it alone: nothing writes an author or a risk
        # figure onto a position row until something has resolved one, and the
        # broker never does.
        self.order_authorship: dict[str, Submission] = {}
        # Set from the dashboard, and separate from `config.dry_run` so the two
        # cannot be confused: the config value is what this engine was started
        # with, this is what an operator has done to it since. Either one being
        # true stops orders leaving.
        self.orders_held = False
        self.portfolio = Portfolio(
            broker=broker, rates=rates, account_currency=config.account_currency
        )
        self._log = log.bind(engine=config.name)

    # ── Startup ─────────────────────────────────────────────────────────────

    async def adopt_venue_quantities(self) -> None:
        """Replace the registry's volume grid with the one the venue publishes.

        Called once, after the broker connects and before the first cycle, which
        is the earliest the answer exists: the grid is a property of the account,
        and until there is a session there is no account to ask.

        The registry states one unit for a forex pair. That is true at a venue
        dealing in units and wrong by three orders of magnitude at one dealing in
        0.01 lots of a 100,000 contract, and the risk manager believes it either
        way — sizing 800 units of EUR_USD, approving it, and handing the broker
        an order that rounds to zero lots. The refusal then arrives as a return
        code, seconds after the setup that justified it, instead of as
        ``SIZE_BELOW_MINIMUM`` with a reason before the order was built.

        Only the volume grid is taken. Tick size, pip size and the currency pair
        stay as the registry states them: those are stated deliberately, and a
        specification inferred from a vendor payload is what mis-sizes a JPY
        position.

        Errors are not caught. An instrument whose specification cannot be read
        is one the engine cannot size, and starting anyway would mean discovering
        that on the first signal.
        """
        aligned: list[Instrument] = []
        for instrument in self.config.instruments:
            grid = await self.broker.quantity_grid(instrument)
            if grid.matches(instrument):
                aligned.append(instrument)
                continue
            self._log.info(
                "venue_quantity_grid_adopted",
                symbol=instrument.symbol,
                min_quantity=f"{instrument.min_quantity} -> {grid.minimum}",
                quantity_step=f"{instrument.quantity_step} -> {grid.step}",
                max_quantity=f"{instrument.max_quantity} -> {grid.maximum}",
            )
            aligned.append(
                replace(
                    instrument,
                    min_quantity=grid.minimum,
                    quantity_step=grid.step,
                    max_quantity=grid.maximum,
                )
            )
        self.config = replace(self.config, instruments=tuple(aligned))

    # ── The cycle ───────────────────────────────────────────────────────────

    async def run_cycle(self, session: SessionState) -> CycleResult:
        """Do one pass: reconcile, manage, then look for something new.

        Args:
            session: Restart-surviving state — the equity peak, the day's
                counters. Loaded from the database by the caller, because the
                engine holds no repository and the broker has never heard of it.

        Returns:
            A record of what happened, including everything it decided *not* to
            do and why. The refusals are the useful half: "why is the system not
            trading" is asked far more often than "why did this trade lose".
        """
        now = self.clock.now()
        result = CycleResult(at=now)

        await self.portfolio.refresh()
        self.portfolio.attribute(self.author_of)

        # Reconciliation is not done here. It needs the database's view of what
        # is open, which the engine deliberately does not hold — see reconcile().
        # The caller runs it at startup and on a schedule, and stops calling
        # run_cycle if it fails.
        views = await self._load_views(now, result)
        result.actions = tuple(await self._manage_open_positions(views, now))

        if not self._may_open(result):
            return result

        proposals = self._collect_signals(views, result)
        result.signals = proposals
        await self._act_on_signals(proposals, session, now, result)
        return result

    async def reconcile(self, local_positions: Sequence[Position]) -> ReconciliationReport:
        """Compare the broker against what the database says we hold.

        Run at startup and periodically after — by the caller, which owns the
        repositories. The engine takes the local list as an argument for the
        same reason it takes ports rather than a database: it must be drivable
        by the backtest runner, which has no database at all.

        Raises:
            ReconciliationError: if the two disagree. Fail-safe and deliberate:
                trading on a position list known to be wrong is how one bad
                trade becomes several. A human resolves it.
        """
        await self.portfolio.refresh()
        self.portfolio.attribute(self.author_of)
        report = self.reconciler.reconcile(
            broker_positions=list(self.portfolio.positions),
            local_positions=list(local_positions),
        )
        if not report.is_clean:
            await self._notify(
                Severity.CRITICAL,
                f"{self.config.name} failed reconciliation",
                report.summary(),
            )
            raise ReconciliationError(
                f"{self.config.name}: {report.summary()}. Trading is halted until "
                "this is resolved; every risk check is computed from the position "
                "list, so acting on one known to be wrong compounds the error."
            )
        return report

    # ── Steps ───────────────────────────────────────────────────────────────

    async def _load_views(self, now: datetime, result: CycleResult) -> dict[str, MarketView]:
        """Fetch bars and build a point-in-time view per instrument.

        Every view is built against the same ``now``, so two strategies cannot
        see different markets within one cycle. Instruments whose market is shut
        or whose data is missing are skipped with a recorded reason rather than
        silently omitted.
        """
        timeframes = self._required_timeframes()
        views: dict[str, MarketView] = {}

        for instrument in self.config.instruments:
            if not self.calendar.is_open(instrument, now):
                result.skipped[instrument.symbol] = "market closed"
                continue
            try:
                series = {
                    timeframe: await self.data.recent(
                        instrument, timeframe, self.config.history_bars
                    )
                    for timeframe in timeframes
                }
                quote = await self.data.quote(instrument)
            except TransientError as error:
                # A feed hiccup on one instrument must not stop the cycle; the
                # others still have positions that need managing.
                result.skipped[instrument.symbol] = f"data unavailable: {error}"
                self._log.warning("data_unavailable", symbol=instrument.symbol, error=str(error))
                continue
            views[instrument.symbol] = MarketView.at(instrument, now, series, quote)
        return views

    def _required_timeframes(self) -> tuple[Timeframe, ...]:
        """The union of what every strategy declared, shortest first.

        Fetched once for all of them. A strategy that reads a timeframe it did
        not declare gets an error from the view rather than an empty series.
        """
        needed: set[Timeframe] = set()
        for strategy in self.strategies:
            needed.update(strategy.timeframes)
        return tuple(sorted(needed, key=lambda tf: tf.rank))

    async def _manage_open_positions(
        self, views: dict[str, MarketView], now: datetime
    ) -> list[PositionAction]:
        """Look after what is already open. Runs before anything new is considered."""
        applied: list[PositionAction] = []
        for position in self.portfolio.positions:
            view = views.get(position.instrument.symbol)
            if view is None:
                continue
            remaining = self.calendar.seconds_until_close(position.instrument, now)
            for action in self.trade_manager.plan(
                position,
                view,
                now=now,
                seconds_until_close=remaining,
                strategy_exit=self._strategy_exit(position, view),
            ):
                if await self._apply(action):
                    applied.append(action)
        return applied

    def _remember_author(self, order: OrderRequest, decision: RiskDecision) -> None:
        """Note what we decided about an order, by the id the venue echoes.

        Bounded, because a long-lived process submits without limit and this is
        a convenience for positions currently held, not a history. The oldest
        entries go first; anything old enough to be dropped has either been
        resolved onto a position row already or belongs to an order that never
        became a position.
        """
        if not order.tag and decision.risk_amount is None:
            return
        self.order_authorship[order.client_order_id] = Submission(
            strategy=order.tag, initial_risk=decision.risk_amount
        )
        while len(self.order_authorship) > _SUBMISSION_LIMIT:
            self.order_authorship.pop(next(iter(self.order_authorship)))

    def author_of(self, position: Position) -> str:
        """Which strategy opened this position, by the best evidence available.

        In order: what the broker itself reports (simulated fills carry it),
        then our own persisted records, then this process's memory of what it
        submitted. Empty when nothing knows, which leaves the position managed
        exactly as an unattributed one — held to its stop.
        """
        remembered = self.order_authorship.get(position.client_order_id)
        return (
            position.strategy
            or self.position_attribution.get(
                position.broker_position_id or position.position_id, ""
            )
            or (remembered.strategy if remembered else "")
        )

    def risk_of(self, position: Position) -> Money | None:
        """What was at stake when this position was opened.

        The broker reports a ticket and a price, never a risk figure, so a
        position read back from MT5 arrives with none — and a trade without one
        has no R multiple, which is the unit every statistic here is quoted in.
        This recovers the number the risk manager actually sized the trade with,
        rather than re-deriving it from the stop: a stop that has since moved
        would make the same trade look better than it was.
        """
        if position.initial_risk is not None:
            return position.initial_risk
        remembered = self.order_authorship.get(position.client_order_id)
        return remembered.initial_risk if remembered else None

    def _strategy_exit(self, position: Position, view: MarketView) -> str | None:
        """Ask the strategy that opened this position whether it still wants it.

        Only strategies implementing :class:`~apex.domain.strategies.base.ExitAware`
        are asked; every other position is managed exactly as before. A raising
        strategy is not allowed to take the cycle down with it — the position is
        simply held, which is what would have happened without the hook.
        """
        owner = self.author_of(position)
        if not owner:
            return None
        for strategy in self.strategies:
            if strategy.name != owner:
                continue
            if not isinstance(strategy, ExitAware):
                return None
            try:
                return strategy.wants_exit(view, position.direction)
            except Exception as error:  # pragma: no cover - defensive
                self._log.warning(
                    "strategy_exit_failed",
                    strategy=strategy.name,
                    symbol=position.instrument.symbol,
                    error=str(error),
                )
                return None
        return None

    async def _apply(self, action: PositionAction) -> bool:
        if self.config.dry_run:
            self._log.info("dry_run_action", action=str(action))
            return True
        try:
            if action.kind is ActionKind.CLOSE:
                await self.broker.close_position(action.position_id)
            else:
                await self.broker.modify_position(
                    action.position_id, stop_loss=action.new_stop
                )
        except TransientError as error:
            # Worth a warning rather than a halt: the next cycle retries, and a
            # stop that failed to tighten is still a stop.
            self._log.warning("action_failed", action=str(action), error=str(error))
            return False
        return True

    def _may_open(self, result: CycleResult) -> bool:
        """Whether this cycle is allowed to open anything at all.

        Separate from the per-signal risk check so a blocked cycle records one
        reason rather than repeating the same refusal per instrument.
        """
        if not self.strategies:
            result.halted = "no strategies configured"
            return False
        return True

    def _collect_signals(
        self, views: dict[str, MarketView], result: CycleResult
    ) -> tuple[Signal, ...]:
        """Run every strategy over every open market.

        A strategy that raises is skipped, not fatal. One misbehaving strategy
        should not stop the others from managing their own positions, and a
        strategy that cannot evaluate is indistinguishable from one that found
        nothing.
        """
        found: list[Signal] = []
        for symbol, view in views.items():
            for strategy in self.strategies:
                result.evaluated += 1
                try:
                    signal = strategy.evaluate(view)
                except InsufficientDataError as error:
                    result.skipped[f"{symbol}:{strategy.name}"] = f"warming up: {error}"
                    continue
                # A strategy that raises is skipped, never fatal: one broken
                # strategy must not stop the others, and an unevaluable
                # strategy is indistinguishable from one that found nothing.
                except Exception as error:
                    self._log.exception(
                        "strategy_failed", symbol=symbol, strategy=strategy.name
                    )
                    result.skipped[f"{symbol}:{strategy.name}"] = f"error: {error}"
                    continue
                if signal is not None:
                    found.append(signal)
        return tuple(sort_by_score(found))

    async def _act_on_signals(
        self,
        proposals: tuple[Signal, ...],
        session: SessionState,
        now: datetime,
        result: CycleResult,
    ) -> None:
        """Risk-check the best proposals and submit what survives.

        Best first, because the per-cycle entry cap means the ranking decides
        which trade is taken. Evaluating in arrival order would let a mediocre
        setup consume the cycle's only slot.
        """
        opened = 0
        refusals: list[tuple[Signal, RiskDecision]] = []
        submitted: list[OrderRequest] = []

        prices = {
            position.instrument.symbol: position.entry_price
            for position in self.portfolio.positions
        }

        for signal in proposals:
            if opened >= self.config.max_new_positions_per_cycle:
                break

            # Checked before sizing rather than after. A blackout is a statement
            # about whether a fill is obtainable at all, so there is nothing for
            # the risk manager to weigh it against.
            if self.event_filter is not None:
                verdict = self.event_filter.check(signal.instrument, now)
                if not verdict.allowed:
                    result.skipped[f"{signal.instrument.symbol}:event"] = str(verdict)
                    self._log.info(
                        "signal_blocked_by_event",
                        symbol=signal.instrument.symbol,
                        detail=verdict.reason,
                    )
                    continue

            state = self.portfolio.to_risk_state(session, at=now, prices=prices)
            decision = self.risk.evaluate(
                signal, state, quote_to_account=self._rate_for(signal, now)
            )
            if not decision.approved:
                refusals.append((signal, decision))
                self._log.info(
                    "signal_refused",
                    symbol=signal.instrument.symbol,
                    strategy=signal.strategy,
                    reason=str(decision.reason),
                    detail=decision.detail,
                )
                continue

            order = self._build_order(signal, decision)
            self._remember_author(order, decision)
            if not self.config.dry_run and not self.orders_held:
                try:
                    await self.broker.submit(order)
                except TransientError as error:
                    # A connection failure during submit does not mean the order
                    # failed. It means the answer was lost: MT5 returns 10031
                    # after the request may already have reached the server, and
                    # treating that as a rejection is how a live fill ends up
                    # with no local record — the position exists at the venue
                    # while every risk check downstream is computed without it,
                    # and reconciliation halts the engine on the discrepancy.
                    # BrokerPort documents the resolution: ask the venue.
                    if await self._reached_the_venue(order):
                        self._log.warning(
                            "submit_uncertain_but_filled",
                            symbol=signal.instrument.symbol,
                            client_order_id=order.client_order_id,
                            error=str(error),
                        )
                        submitted.append(order)
                        opened += 1
                        continue
                    self._log.warning(
                        "submit_failed", symbol=signal.instrument.symbol, error=str(error)
                    )
                    continue
                except OrderRejectedError as error:
                    # The venue understood the order and refused it. Deterministic,
                    # so retrying is pointless — but it is a fact about ONE
                    # instrument, and letting it out of here made it a fact about
                    # the engine: the runner counts an escaped exception as a cycle
                    # failure and halts the whole book after five. A single symbol
                    # the account is not permitted to trade would therefore stop
                    # every other symbol from trading within about a minute.
                    #
                    # Refused, recorded and loud, then on to the next signal. This
                    # is not swallowed: it lands in the cycle's refusals and in the
                    # log every time it happens, which is what an operator needs to
                    # see a symbol that can never fill.
                    self._log.warning(
                        "order_rejected",
                        symbol=signal.instrument.symbol,
                        strategy=signal.strategy,
                        error=str(error),
                    )
                    refusals.append(
                        (signal, RiskDecision.refuse(VetoReason.VENUE_REFUSED, str(error)))
                    )
                    continue
            submitted.append(order)
            opened += 1

        result.refusals = tuple(refusals)
        result.submitted = tuple(submitted)

    async def _reached_the_venue(self, order: OrderRequest) -> bool:
        """Did an order whose acknowledgement was lost actually land?

        Asked only after a transient failure, and answered by the venue rather
        than assumed. A false negative here duplicates a live position on the
        next cycle; a false positive records an order that does not exist. The
        lookup is by client order id, which on MT5 lives in the comment field
        and is a check rather than a guarantee — so an error while checking is
        treated as "did not land", the same answer as before this existed.
        """
        try:
            return await self.broker.find_order(order.client_order_id) is not None
        except Exception as error:  # pragma: no cover - the fallback is the old behaviour
            self._log.warning(
                "submit_verification_failed",
                client_order_id=order.client_order_id,
                error=str(error),
            )
            return False

    def _rate_for(self, signal: Signal, now: datetime) -> Decimal | None:
        quote = signal.instrument.quote_currency
        if quote == self.config.account_currency:
            return None
        try:
            return self.portfolio.rates.rate(quote, self.config.account_currency, now)
        # Any failure here becomes MISSING_RATE at the risk manager, which is
        # the correct outcome and a clearer message than whatever the rate
        # source raised.
        except Exception:
            return None

    @staticmethod
    def _build_order(signal: Signal, decision: RiskDecision) -> OrderRequest:
        """Turn an approved proposal into a submittable order.

        The quantity comes from the decision, never from the signal — the signal
        has no quantity to take. The bracket comes from the signal, because that
        is the strategy's thesis about where it is wrong.
        """
        if decision.quantity is None:  # pragma: no cover - guarded by RiskDecision
            raise ValueError("approved decision carried no quantity")
        return OrderRequest(
            instrument=signal.instrument,
            side=signal.direction.entry_side,
            quantity=decision.quantity,
            order_type=signal.order_type,
            client_order_id=new_client_order_id(),
            limit_price=signal.limit_price if signal.order_type is OrderType.LIMIT else None,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profits[0].price if signal.take_profits else None,
            tag=signal.strategy,
        )

    async def _notify(self, severity: Severity, title: str, body: str) -> None:
        if self.notifier is None:
            return
        await self.notifier.notify(
            Notification(
                severity=severity,
                title=title,
                body=body,
                engine=self.config.name,
                created_at=self.clock.now(),
            )
        )


def refusal_counts(result: CycleResult) -> dict[VetoReason, int]:
    """Group a cycle's refusals by reason.

    The answer to "why is nothing being traded", which is the question that
    actually gets asked.
    """
    counts: dict[VetoReason, int] = {}
    for _, decision in result.refusals:
        if decision.reason is not None:
            counts[decision.reason] = counts.get(decision.reason, 0) + 1
    return counts
