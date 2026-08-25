"""End-to-end tests for the engine cycle.

These drive the real :class:`~apex.application.engine.Engine` against the real
:class:`~apex.adapters.brokers.simulated.SimulatedBroker` and the real risk
manager. Nothing is mocked except the market data feed, which is a fixture
because it is the one thing a test has to invent.

That matters more than test coverage: this is the same code path production
runs. If the engine and the backtest diverged, they would diverge here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from apex.adapters.brokers.simulated import SimulatedBroker, SlippageModel, Spread
from apex.adapters.calendars import CryptoCalendar
from apex.adapters.rates import FixedRates
from apex.application.engine import Engine, EngineConfig, refusal_counts
from apex.application.portfolio import SessionState
from apex.application.trade_manager import ManagementPolicy, TradeManager
from apex.domain.bar import Bar, BarSeries, Quote
from apex.domain.instrument import Instrument, default_registry
from apex.domain.market import MarketView
from apex.domain.money import Money
from apex.domain.order import OrderRequest, Position
from apex.domain.risk import (
    RiskDecision,
    RiskLimits,
    RiskManager,
    RiskState,
    VetoReason,
)
from apex.domain.signal import Score, ScoreComponent, Signal, TakeProfit
from apex.domain.types import Direction, OrderSide, Timeframe
from apex.errors import DataUnavailableError, OrderRejectedError, ReconciliationError
from apex.infra.clock import SimulatedClock
from apex.ports.broker import QuantityGrid

REGISTRY = default_registry()
BTC = REGISTRY.get("BTC_USD")
START = datetime(2026, 1, 15, 0, 0, tzinfo=UTC)


def bars(count: int, *, price: str = "100000.00", step: str = "0") -> BarSeries:
    base = Decimal(price)
    increment = Decimal(step)
    made = [
        Bar(
            timestamp=START + Timeframe.H1.duration * i,
            timeframe=Timeframe.H1,
            open=base + increment * i,
            high=base + increment * i + Decimal("50.00"),
            low=base + increment * i - Decimal("50.00"),
            close=base + increment * i,
            volume=Decimal(10),
        )
        for i in range(count)
    ]
    return BarSeries("BTC_USD", Timeframe.H1, made)


class FakeFeed:
    """A market data adapter over a fixed series.

    Deliberately not a mock. It satisfies the port, so the engine cannot tell it
    from a real feed, and it can be made to fail the way a real one does.
    """

    name = "fake"

    def __init__(self, series: BarSeries, *, fail_for: set[str] | None = None) -> None:
        self.series = series
        self.fail_for = fail_for or set()
        self.requests = 0

    async def recent(
        self, instrument: Instrument, timeframe: Timeframe, count: int
    ) -> BarSeries:
        self.requests += 1
        if instrument.symbol in self.fail_for:
            raise DataUnavailableError(f"{instrument.symbol} feed is down")
        del timeframe
        return self.series.tail(count)

    async def history(
        self, instrument: Instrument, timeframe: Timeframe, start: datetime, end: datetime
    ) -> BarSeries:
        del instrument, timeframe, start, end
        return self.series

    async def quote(self, instrument: Instrument) -> Quote:
        last = self.series.last
        return Quote(
            symbol=instrument.symbol,
            timestamp=last.end_time,
            bid=last.close - Decimal("5.00"),
            ask=last.close + Decimal("5.00"),
        )

    async def latest_bar_time(
        self, instrument: Instrument, timeframe: Timeframe
    ) -> datetime | None:
        del instrument, timeframe
        return self.series.last.timestamp


class AlwaysBuys:
    """A strategy that proposes a long on every evaluation.

    Useful precisely because it is unreasonable: it isolates the engine and the
    risk manager, which is what these tests are about.
    """

    name = "always_buys"
    timeframes = (Timeframe.H1,)
    warmup_bars = 20

    def __init__(self, *, quality: float = 85.0, stop_distance: str = "5000.00") -> None:
        self.quality = quality
        self.stop_distance = Decimal(stop_distance)
        self.calls = 0

    def evaluate(self, view: MarketView) -> Signal | None:
        self.calls += 1
        price = view.reference_price
        return Signal(
            instrument=view.instrument,
            direction=Direction.LONG,
            strategy=self.name,
            timeframe=Timeframe.H1,
            created_at=view.as_of,
            entry=price,
            stop_loss=price - self.stop_distance,
            score=Score.of(ScoreComponent("evidence", self.quality, 100.0)),
            take_profits=(TakeProfit(price=price + self.stop_distance * 3),),
        )


class NeverTrades:
    name = "never_trades"
    timeframes = (Timeframe.H1,)
    warmup_bars = 20

    def evaluate(self, view: MarketView) -> Signal | None:
        del view
        return None


class Exploding:
    name = "exploding"
    timeframes = (Timeframe.H1,)
    warmup_bars = 20

    def evaluate(self, view: MarketView) -> Signal | None:
        del view
        raise RuntimeError("indicator blew up")


def build(
    *,
    strategies: Sequence[object] | None = None,
    limits: RiskLimits | None = None,
    feed: FakeFeed | None = None,
    dry_run: bool = False,
    policy: ManagementPolicy | None = None,
) -> tuple[Engine, SimulatedBroker, SimulatedClock]:
    clock = SimulatedClock(START + Timeframe.H1.duration * 40)
    broker = SimulatedBroker(
        REGISTRY,
        clock,
        starting_balance=Money(Decimal(100_000), "USD"),
        spreads={"BTC_USD": Spread(basis_points=Decimal(1))},
        slippage=SlippageModel(volatility_multiple=Decimal(0)),
    )
    engine = Engine(
        EngineConfig(
            name="crypto",
            instruments=(BTC,),
            account_currency="USD",
            history_bars=100,
            dry_run=dry_run,
        ),
        broker=broker,
        data=feed or FakeFeed(bars(40)),
        calendar=CryptoCalendar(),
        clock=clock,
        rates=FixedRates(),
        risk=RiskManager(limits or RiskLimits()),
        strategies=strategies if strategies is not None else [AlwaysBuys()],  # type: ignore[arg-type]
        trade_manager=TradeManager(policy or ManagementPolicy()),
    )
    return engine, broker, clock


def session(*, equity: str = "100000") -> SessionState:
    amount = Money(Decimal(equity), "USD")
    return SessionState(
        peak_equity=amount,
        day_start_equity=amount,
        day_realised_pnl=Money(Decimal(0), "USD"),
    )


class TestHappyPath:
    async def test_a_cycle_evaluates_and_submits(self) -> None:
        engine, _, _ = build()
        result = await engine.run_cycle(session())
        assert result.evaluated == 1
        assert len(result.signals) == 1
        assert len(result.submitted) == 1
        assert not result.halted

    async def test_the_submitted_order_carries_the_risk_managers_size(self) -> None:
        """Never the strategy's — a Signal has no quantity to take."""
        engine, _, _ = build(limits=RiskLimits(risk_per_trade=Decimal("0.01")))
        result = await engine.run_cycle(session())
        order = result.submitted[0]
        # 1% of 100,000 is 1,000 USD; a 5,000 stop distance buys 0.2 BTC.
        assert order.quantity == Decimal("0.2")

    async def test_the_order_carries_the_strategys_bracket(self) -> None:
        """Size is the risk manager's; where the thesis is wrong is the
        strategy's."""
        engine, _, _ = build()
        order = (await engine.run_cycle(session())).submitted[0]
        assert order.stop_loss is not None
        assert order.take_profit is not None
        assert order.tag == "always_buys"

    async def test_a_submitted_order_becomes_a_position_on_the_next_bar(self) -> None:
        """The engine and the broker agreeing about the queue: an order is
        submitted during the cycle and fills when the market next prints."""
        engine, broker, _ = build()
        result = await engine.run_cycle(session())
        assert not await broker.positions()

        state = await broker.find_order(result.submitted[0].client_order_id)
        assert state is not None

        broker.on_bar(BTC, bars(41).bars[-1])
        held = await broker.positions()
        assert len(held) == 1
        assert held[0].quantity == result.submitted[0].quantity


class TestRefusals:
    async def test_a_weak_signal_is_refused_and_the_reason_is_recorded(self) -> None:
        engine, _, _ = build(
            strategies=[AlwaysBuys(quality=30.0)], limits=RiskLimits(min_score=70.0)
        )
        result = await engine.run_cycle(session())
        assert not result.submitted
        assert refusal_counts(result) == {VetoReason.LOW_SCORE: 1}

    async def test_refusals_carry_enough_detail_to_answer_why_nothing_traded(self) -> None:
        """The question that actually gets asked."""
        engine, _, _ = build(
            strategies=[AlwaysBuys(quality=30.0)], limits=RiskLimits(min_score=70.0)
        )
        result = await engine.run_cycle(session())
        _, decision = result.refusals[0]
        assert "below the minimum" in decision.detail

    async def test_a_drawn_down_account_refuses_before_it_evaluates_quality(self) -> None:
        engine, _, _ = build(limits=RiskLimits(max_drawdown=Decimal("0.05")))
        drawn_down = SessionState(
            peak_equity=Money(Decimal(200_000), "USD"),
            day_start_equity=Money(Decimal(100_000), "USD"),
            day_realised_pnl=Money(Decimal(0), "USD"),
        )
        result = await engine.run_cycle(drawn_down)
        assert refusal_counts(result) == {VetoReason.DRAWDOWN_LIMIT: 1}


class TestCycleDiscipline:
    async def test_only_one_position_is_opened_per_cycle_by_default(self) -> None:
        """Opening several at once is several correlated bets on one market
        condition, and the per-trade risk limit does not see that."""
        engine, _, _ = build(strategies=[AlwaysBuys(), AlwaysBuys(quality=90.0)])
        result = await engine.run_cycle(session())
        assert result.evaluated == 2
        assert len(result.signals) == 2
        assert len(result.submitted) == 1

    async def test_the_best_signal_is_the_one_taken(self) -> None:
        """The per-cycle cap makes ranking decide which trade happens, so
        evaluating in arrival order would let a mediocre setup take the slot."""
        engine, _, _ = build(
            strategies=[AlwaysBuys(quality=60.0), AlwaysBuys(quality=95.0)]
        )
        result = await engine.run_cycle(session())
        assert result.signals[0].score.total == pytest.approx(95.0)
        assert len(result.submitted) == 1

    async def test_a_second_cycle_does_not_double_the_position(self) -> None:
        """The duplicate-position veto doing its job across cycles."""
        engine, broker, _ = build()
        await engine.run_cycle(session())
        broker.on_bar(BTC, bars(41).bars[-1])
        result = await engine.run_cycle(session())
        assert not result.submitted
        assert refusal_counts(result) == {VetoReason.DUPLICATE_POSITION: 1}

    async def test_a_strategy_that_finds_nothing_is_normal(self) -> None:
        engine, _, _ = build(strategies=[NeverTrades()])
        result = await engine.run_cycle(session())
        assert result.evaluated == 1
        assert not result.signals
        assert not result.halted

    async def test_no_strategies_halts_the_cycle_rather_than_looping_silently(self) -> None:
        engine, _, _ = build(strategies=[])
        result = await engine.run_cycle(session())
        assert result.halted == "no strategies configured"


class TestResilience:
    async def test_a_strategy_that_raises_does_not_stop_the_cycle(self) -> None:
        """One broken strategy must not stop the others from managing their own
        positions."""
        engine, _, _ = build(strategies=[Exploding(), AlwaysBuys()])
        result = await engine.run_cycle(session())
        assert len(result.submitted) == 1
        assert any("error" in reason for reason in result.skipped.values())

    async def test_a_feed_failure_skips_that_instrument_with_a_reason(self) -> None:
        """The other instruments still have positions that need managing."""
        engine, _, _ = build(feed=FakeFeed(bars(40), fail_for={"BTC_USD"}))
        result = await engine.run_cycle(session())
        assert result.skipped["BTC_USD"].startswith("data unavailable")
        assert not result.submitted

    async def test_a_closed_market_is_skipped_not_traded(self) -> None:
        from apex.adapters.calendars import EquityCalendar
        from apex.domain.instrument import equity

        clock = SimulatedClock(datetime(2026, 1, 17, 12, 0, tzinfo=UTC))
        broker = SimulatedBroker(
            REGISTRY, clock, starting_balance=Money(Decimal(100_000), "USD")
        )
        aapl = equity("AAPL")
        engine = Engine(
            EngineConfig(name="stocks", instruments=(aapl,)),
            broker=broker,
            data=FakeFeed(bars(40)),
            calendar=EquityCalendar(),
            clock=clock,
            rates=FixedRates(),
            risk=RiskManager(),
            strategies=[AlwaysBuys()],
        )
        result = await engine.run_cycle(session())
        assert result.skipped["AAPL"] == "market closed"
        assert result.evaluated == 0


class TestDryRun:
    async def test_a_dry_run_decides_everything_and_submits_nothing(self) -> None:
        """The only safe way to watch a new configuration against a live feed."""
        engine, broker, _ = build(dry_run=True)
        result = await engine.run_cycle(session())
        assert len(result.submitted) == 1
        assert not await broker.positions()


class TestReconciliation:
    async def test_a_clean_comparison_passes(self) -> None:
        engine, _, _ = build()
        report = await engine.reconcile([])
        assert report.is_clean

    async def test_a_mismatch_raises_rather_than_trading_on(self) -> None:
        """Fail-safe and deliberate. Every risk check is computed from the
        position list, so acting on one known to be wrong compounds the error."""
        engine, broker, _ = build()
        await engine.run_cycle(session())
        broker.on_bar(BTC, bars(41).bars[-1])
        with pytest.raises(ReconciliationError, match="Trading is halted"):
            await engine.reconcile([])


class TestPositionManagement:
    async def test_open_positions_are_managed_before_anything_new_is_opened(self) -> None:
        """If a cycle fails partway, the failure lands on the part that was about
        to add risk rather than the part about to reduce it."""
        engine, broker, clock = build(
            policy=ManagementPolicy(breakeven_at_r=Decimal(1), trail_atr_multiple=None)
        )
        await engine.run_cycle(session())
        broker.on_bar(BTC, bars(41).bars[-1])

        # A climb to roughly 2.4R: past the breakeven trigger, but deliberately
        # short of the take-profit at ~115,000, which would close the position
        # before there was anything left to manage.
        run_up = bars(60, price="100000.00", step="200.00")
        engine.data = FakeFeed(run_up)
        clock.advance_by(timedelta(hours=20))
        broker.on_bar(BTC, run_up.bars[-1])

        result = await engine.run_cycle(session())
        assert result.actions
        assert result.actions[0].kind.value == "move_stop"


class TestVenueQuantityGrid:
    """The volume grid the engine sizes against is the venue's, not the registry's.

    The registry states one unit for a forex pair. At an MT5 account dealing in
    0.01 lots of a 100,000 contract the floor is 1,000 units, and the difference
    is not caught by anything downstream: the risk manager approves 800 units,
    the adapter rounds them to zero lots, and the venue refuses an order that
    should never have been built.
    """

    async def test_the_engine_adopts_the_grid_the_broker_publishes(self) -> None:
        engine, _, _ = build()

        class LotBroker:
            """A venue dealing in 0.01 lots of a 100,000 contract."""

            async def quantity_grid(self, instrument: Instrument) -> QuantityGrid:
                return QuantityGrid(
                    minimum=Decimal(1000), step=Decimal(1000), maximum=Decimal(20_000_000)
                )

        engine.broker = LotBroker()  # type: ignore[assignment]
        await engine.adopt_venue_quantities()

        adopted = engine.config.instruments[0]
        assert adopted.min_quantity == Decimal(1000)
        assert adopted.quantity_step == Decimal(1000)
        assert adopted.max_quantity == Decimal(20_000_000)
        # Only the grid. A tick size inferred from a vendor payload is what
        # mis-prices a stop, and the registry states it deliberately.
        assert adopted.tick_size == BTC.tick_size
        assert adopted.symbol == BTC.symbol

    async def test_an_unchanged_grid_leaves_the_instrument_alone(self) -> None:
        """The simulated broker deals in the registry's own units."""
        engine, _, _ = build()
        before = engine.config.instruments

        await engine.adopt_venue_quantities()

        assert engine.config.instruments == before

    async def test_a_size_below_the_venue_floor_is_refused_with_a_reason(self) -> None:
        """The point of adopting the grid early.

        Sized against the venue's floor the shortfall is a refusal carrying the
        reason; sized against the registry's it is an approval, and the refusal
        arrives from the venue as a return code after the setup has passed.
        """
        engine, _, _ = build(
            limits=RiskLimits(risk_per_trade=Decimal("0.0001"), min_reward_risk=Decimal(1))
        )

        class LotBroker:
            async def quantity_grid(self, instrument: Instrument) -> QuantityGrid:
                return QuantityGrid(minimum=Decimal(1000), step=Decimal(1000))

        engine.broker = LotBroker()  # type: ignore[assignment]
        await engine.adopt_venue_quantities()
        engine.broker = engine.portfolio.broker

        result = await engine.run_cycle(session(equity="1000"))

        assert refusal_counts(result) == {VetoReason.SIZE_BELOW_MINIMUM: 1}
        _, decision = result.refusals[0]
        # The number in the message is the venue's floor, so the reason a
        # human reads is the reason the order would actually have failed.
        assert "below the contract minimum of 1000" in (decision.detail or "")
        assert not result.submitted


class TestLostAcknowledgement:
    """A submit that fails transiently may still have reached the venue.

    MT5 returns 10031 — "no connection to the trade server" — after the request
    may already have been transmitted. Treating that as a rejection is how a
    live fill ends up with no local record: the position exists at the broker
    while every risk check is computed without it, and reconciliation then
    halts the engine on the discrepancy. Observed live on 2026-08-23.
    """

    async def test_an_order_that_landed_is_recorded_despite_the_error(self) -> None:
        engine, _, _ = build()

        class LostAckBroker:
            """Reports a dropped connection, but the order did land."""

            def __init__(self) -> None:
                self.lookups: list[str] = []

            async def find_order(self, client_order_id: str) -> object:
                self.lookups.append(client_order_id)
                return object()          # the venue has it

        broker = LostAckBroker()
        engine.broker = broker  # type: ignore[assignment]
        order = SimpleNamespace(client_order_id="apex-abc")
        assert await engine._reached_the_venue(order) is True  # type: ignore[arg-type]
        assert broker.lookups == ["apex-abc"]

    async def test_an_order_that_never_landed_is_not_recorded(self) -> None:
        engine, _, _ = build()

        class NoOrderBroker:
            async def find_order(self, client_order_id: str) -> None:
                return None

        engine.broker = NoOrderBroker()  # type: ignore[assignment]
        order = SimpleNamespace(client_order_id="apex-xyz")
        assert await engine._reached_the_venue(order) is False  # type: ignore[arg-type]

    async def test_a_failure_while_checking_is_treated_as_not_landed(self) -> None:
        # The safe direction: same answer the engine gave before this existed.
        engine, _, _ = build()

        class BrokenBroker:
            async def find_order(self, client_order_id: str) -> None:
                raise RuntimeError("bridge down")

        engine.broker = BrokenBroker()  # type: ignore[assignment]
        order = SimpleNamespace(client_order_id="apex-boom")
        assert await engine._reached_the_venue(order) is False  # type: ignore[arg-type]


class TestAuthorship:
    """A venue position carries no author; the strategy exit needs one.

    MT5 reports a ticket and the comment we sent, and nothing else that leads
    back to a strategy. Observed live on 2026-08-24: a `regime_trend` position
    was opened, stored with an empty ``strategy``, and its exit — a close below
    the average, which is the entire rule — matched nothing and would have let
    the position ride to a stop 17% away.
    """

    async def test_an_order_is_remembered_by_the_id_the_venue_echoes(self) -> None:
        engine, _, _ = build()
        await engine.run_cycle(session())

        remembered = list(engine.order_authorship.values())
        assert [item.strategy for item in remembered] == ["always_buys"]
        # The risk manager's own figure, not one re-derived from the stop.
        assert remembered[0].initial_risk is not None
        assert remembered[0].initial_risk.amount > 0

    async def test_a_position_with_no_author_is_recovered_from_the_order(self) -> None:
        engine, _, _ = build()
        await engine.run_cycle(session())
        client_order_id = next(iter(engine.order_authorship))

        # What MT5 hands back: a ticket, a comment, and no author.
        anonymous = Position(
            position_id="3126705439",
            instrument=BTC,
            direction=Direction.LONG,
            quantity=Decimal("0.13"),
            entry_price=Decimal("77649.13"),
            opened_at=START,
            broker_position_id="3126705439",
            client_order_id=client_order_id,
        )

        assert engine.author_of(anonymous) == "always_buys"

    async def test_a_position_nothing_knows_about_stays_unattributed(self) -> None:
        # Empty is the safe answer: the position is managed exactly as it was
        # before any of this existed, rather than attributed to a guess.
        engine, _, _ = build()
        orphan = Position(
            position_id="999",
            instrument=BTC,
            direction=Direction.LONG,
            quantity=Decimal("0.13"),
            entry_price=Decimal("77649.13"),
            opened_at=START,
            broker_position_id="999",
            client_order_id="apex-not-ours",
        )

        assert engine.author_of(orphan) == ""

    async def test_what_the_broker_reports_wins_over_this_processs_memory(self) -> None:
        engine, _, _ = build()
        await engine.run_cycle(session())
        client_order_id = next(iter(engine.order_authorship))
        held = Position(
            position_id="1",
            instrument=BTC,
            direction=Direction.LONG,
            quantity=Decimal("0.13"),
            entry_price=Decimal("77649.13"),
            opened_at=START,
            strategy="from_the_broker",
            broker_position_id="1",
            client_order_id=client_order_id,
        )

        assert engine.author_of(held) == "from_the_broker"

    async def test_the_map_does_not_grow_without_end(self) -> None:
        engine, _, _ = build()
        for index in range(300):
            engine._remember_author(
                OrderRequest(
                    instrument=BTC,
                    side=OrderSide.BUY,
                    quantity=Decimal("0.01"),
                    client_order_id=f"apex-{index:04d}",
                    tag="always_buys",
                ),
                RiskDecision(approved=True, quantity=Decimal("0.01")),
            )

        assert len(engine.order_authorship) == 256
        # The newest survive: those are the ones a live position can still need.
        assert "apex-0299" in engine.order_authorship
        assert "apex-0000" not in engine.order_authorship


class TestRiskAttribution:
    """A position read back from a venue carries no risk figure.

    MT5 reports a ticket, a size and a price. What the risk manager decided was
    at stake exists only in our own decision — and without it a closed trade has
    no R multiple, which is the unit expectancy is measured in. The recovered
    2026-08-23 trade shows the cost of the gap: +$186.56 recorded, 0.00R.
    """

    @staticmethod
    def _anonymous(client_order_id: str) -> Position:
        """A position as MT5 hands it back: no author, no risk."""
        return Position(
            position_id="3126705439",
            instrument=BTC,
            direction=Direction.LONG,
            quantity=Decimal("0.13"),
            entry_price=Decimal("77649.13"),
            opened_at=START,
            broker_position_id="3126705439",
            client_order_id=client_order_id,
        )

    async def test_the_risk_manager_s_figure_is_recovered(self) -> None:
        engine, _, _ = build()
        await engine.run_cycle(session())
        client_order_id = next(iter(engine.order_authorship))

        risk = engine.risk_of(self._anonymous(client_order_id))

        assert risk is not None
        assert risk == engine.order_authorship[client_order_id].initial_risk

    async def test_what_the_position_already_carries_wins(self) -> None:
        # A broker that reports risk itself is believed over our memory of it.
        engine, _, _ = build()
        await engine.run_cycle(session())
        client_order_id = next(iter(engine.order_authorship))
        held = replace(
            self._anonymous(client_order_id),
            initial_risk=Money(Decimal("250"), "USD"),
        )

        assert engine.risk_of(held) == Money(Decimal("250"), "USD")

    async def test_an_unknown_position_has_no_risk_rather_than_a_guess(self) -> None:
        # None keeps R undefined. A figure derived from the current stop would
        # make a trade whose stop has moved to breakeven look infinitely good.
        engine, _, _ = build()

        assert engine.risk_of(self._anonymous("apex-not-ours")) is None


class TestAVenueRefusal:
    """A rejection is a fact about one instrument, not about the engine.

    `OrderRejectedError` is deliberately not transient — the venue understood
    the order and refused it, so retrying is pointless. But letting it escape
    the cycle made a per-symbol fact into a per-book one: the runner counts an
    escaped exception as a cycle failure and halts after five. Wiring one
    instrument the account may not trade — SOL, XRP, BNB and BCH are all
    `trade_mode: DISABLED` on this Exness account — would stop BTC and ETH from
    trading within about a minute.
    """

    class RefusingBroker:
        """Accepts nothing, the way a venue treats a disabled symbol."""

        def __init__(self, inner: object) -> None:
            self._inner = inner
            self.attempts = 0

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        async def submit(self, order: object) -> None:
            self.attempts += 1
            raise OrderRejectedError("MT5 refused BTC_USD: trading is disabled")

    async def test_the_cycle_survives_a_refusal(self) -> None:
        engine, broker, _ = build()
        engine.broker = self.RefusingBroker(broker)  # type: ignore[assignment]

        result = await engine.run_cycle(session())

        assert result.submitted == ()
        assert engine.broker.attempts == 1  # type: ignore[union-attr]

    async def test_the_refusal_is_recorded_rather_than_swallowed(self) -> None:
        engine, broker, _ = build()
        engine.broker = self.RefusingBroker(broker)  # type: ignore[assignment]

        result = await engine.run_cycle(session())

        assert refusal_counts(result) == {VetoReason.VENUE_REFUSED: 1}

    async def test_nothing_is_opened_on_a_refusal(self) -> None:
        # The counter that decides whether the cycle's slot was used must not
        # advance: an order the venue never accepted opened nothing.
        engine, broker, _ = build()
        engine.broker = self.RefusingBroker(broker)  # type: ignore[assignment]

        await engine.run_cycle(session())
        await engine.portfolio.refresh()

        assert list(engine.portfolio.positions) == []


class TestPerStrategyAllocation:
    """One strategy must not be able to take the whole book.

    Slots go to whoever signals first, so a strategy that holds for months takes
    every one and the strategies beside it never trade. That is fine when the
    incumbent is known to be best; it is useless when running them together is
    how you find out. Observed live on 2026-08-24: regime_trend held all four
    slots while tsmom and donchian, wired the same day, had never opened a
    position.
    """

    @staticmethod
    def _held(strategy: str, symbol: str = "BTC_USD") -> Position:
        return Position(
            position_id=f"{strategy}-{symbol}",
            instrument=REGISTRY.get(symbol),
            direction=Direction.LONG,
            quantity=Decimal("0.01"),
            entry_price=Decimal("70000"),
            opened_at=START,
            strategy=strategy,
            broker_position_id=f"{strategy}-{symbol}",
        )

    def _decide(self, limits: RiskLimits, held: list[Position]) -> RiskDecision:
        manager = RiskManager(limits)
        signal = Signal(
            instrument=BTC,
            direction=Direction.LONG,
            strategy="always_buys",
            timeframe=Timeframe.H1,
            created_at=START,
            entry=Decimal("100000"),
            stop_loss=Decimal("95000"),
            score=Score.of(ScoreComponent("evidence", 90.0, 100.0)),
        )
        amount = Money(Decimal("100000"), "USD")
        state = RiskState(
            equity=amount,
            peak_equity=amount,
            day_start_equity=amount,
            day_realised_pnl=Money(Decimal(0), "USD"),
            open_positions=tuple(held),
        )
        return manager.evaluate(signal, state)

    def test_a_strategy_at_its_cap_is_refused(self) -> None:
        limits = RiskLimits(
            max_open_positions=4,
            max_positions_per_symbol=2,
            max_positions_per_strategy=2,
        )
        held = [self._held("always_buys"), self._held("always_buys", "ETH_USD")]

        decision = self._decide(limits, held)

        assert not decision.approved
        assert decision.reason is VetoReason.STRATEGY_ALLOCATION

    def test_another_strategy_holding_them_does_not_block_it(self) -> None:
        # The whole point: a full book is not the same as this strategy's share
        # of it being full.
        limits = RiskLimits(
            max_open_positions=4,
            max_positions_per_symbol=2,
            max_positions_per_strategy=2,
        )
        held = [self._held("regime_trend"), self._held("regime_trend", "ETH_USD")]

        assert self._decide(limits, held).approved

    def test_no_cap_leaves_behaviour_unchanged(self) -> None:
        limits = RiskLimits(
            max_open_positions=4,
            max_positions_per_symbol=2,
            max_positions_per_strategy=None,
        )
        held = [self._held("always_buys"), self._held("always_buys", "ETH_USD")]

        assert self._decide(limits, held).approved
