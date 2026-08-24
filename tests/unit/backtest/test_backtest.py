"""Tests for the backtest runner, replay feed and report.

The tests that matter most are the ones about *lookahead*, because a backtest
that sees the future still runs, still produces a curve, and produces a good
one. Nothing downstream would notice.

The parity test at the end is the load-bearing one for the whole design: the
runner and a hand-driven engine must reach identical state, because they are
supposed to be the same code.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.adapters.brokers.simulated import SimulatedBroker, SlippageModel, Spread
from apex.adapters.calendars import CryptoCalendar
from apex.adapters.rates import FixedRates
from apex.application.engine import Engine, EngineConfig
from apex.application.portfolio import SessionState
from apex.application.trade_manager import ManagementPolicy, TradeManager
from apex.backtest import (
    BacktestRunner,
    EquityPoint,
    ReplayFeed,
    build_report,
    buy_and_hold,
    resample,
)
from apex.domain.bar import Bar, BarSeries
from apex.domain.instrument import default_registry
from apex.domain.market import MarketView
from apex.domain.money import Money
from apex.domain.order import Trade
from apex.domain.risk import RiskLimits, RiskManager
from apex.domain.signal import Score, ScoreComponent, Signal, TakeProfit
from apex.domain.types import Direction, ExitReason, Timeframe
from apex.errors import DataUnavailableError, DomainError
from apex.infra.clock import SimulatedClock

REGISTRY = default_registry()
BTC = REGISTRY.get("BTC_USD")
START = datetime(2026, 1, 15, 0, 0, tzinfo=UTC)


def series(
    count: int,
    *,
    price: str = "100000.00",
    step: str = "0",
    timeframe: Timeframe = Timeframe.H1,
    symbol: str = "BTC_USD",
    wick: str = "100.00",
) -> BarSeries:
    base = Decimal(price)
    increment = Decimal(step)
    reach = Decimal(wick)
    bars = [
        Bar(
            timestamp=START + timeframe.duration * i,
            timeframe=timeframe,
            open=base + increment * i,
            high=base + increment * i + reach,
            low=base + increment * i - reach,
            close=base + increment * i,
            volume=Decimal(10),
        )
        for i in range(count)
    ]
    return BarSeries(symbol, timeframe, bars)


class BuyOnce:
    """Proposes a single long, on the bar at ``trigger_index`` and no other."""

    name = "buy_once"
    timeframes = (Timeframe.H1,)
    warmup_bars = 5

    def __init__(self, *, trigger_index: int = 10, stop: str = "3000.00") -> None:
        self.trigger_index = trigger_index
        self.stop = Decimal(stop)
        self.seen: list[Decimal] = []

    def evaluate(self, view: MarketView) -> Signal | None:
        bars = view.bars(Timeframe.H1)
        self.seen.append(bars.last.close)
        if len(bars) != self.trigger_index + 1:
            return None
        price = bars.last.close
        return Signal(
            instrument=view.instrument,
            direction=Direction.LONG,
            strategy=self.name,
            timeframe=Timeframe.H1,
            created_at=view.as_of,
            entry=price,
            stop_loss=price - self.stop,
            score=Score.of(ScoreComponent("evidence", 90.0, 100.0)),
            take_profits=(TakeProfit(price=price + self.stop * 3),),
        )


def build(
    history: BarSeries, *, strategy: object | None = None, policy: ManagementPolicy | None = None
) -> tuple[BacktestRunner, SimulatedBroker, SimulatedClock, ReplayFeed]:
    clock = SimulatedClock(START)
    feed = ReplayFeed({"BTC_USD": {Timeframe.H1: history}}, clock)
    broker = SimulatedBroker(
        REGISTRY,
        clock,
        starting_balance=Money(Decimal(100_000), "USD"),
        spreads={"BTC_USD": Spread(basis_points=Decimal(1))},
        slippage=SlippageModel(volatility_multiple=Decimal(0)),
    )
    engine = Engine(
        EngineConfig(name="crypto", instruments=(BTC,), history_bars=200),
        broker=broker,
        data=feed,
        calendar=CryptoCalendar(),
        clock=clock,
        rates=FixedRates(),
        risk=RiskManager(RiskLimits()),
        strategies=[strategy or BuyOnce()],  # type: ignore[list-item]
        trade_manager=TradeManager(
            policy or ManagementPolicy(breakeven_at_r=None, trail_atr_multiple=None)
        ),
    )
    runner = BacktestRunner(engine, broker=broker, feed=feed, clock=clock)
    return runner, broker, clock, feed


class TestReplayFeedLookahead:
    async def test_it_serves_only_bars_that_have_closed(self) -> None:
        """The guarantee the whole backtest rests on."""
        clock = SimulatedClock(START + timedelta(hours=10))
        feed = ReplayFeed({"BTC_USD": {Timeframe.H1: series(50)}}, clock)
        visible = await feed.recent(BTC, Timeframe.H1, 100)
        assert len(visible) == 10
        assert visible.last.end_time <= clock.now()

    async def test_a_bar_still_in_progress_is_withheld(self) -> None:
        """At 10:30 the 10:00 hourly bar has not closed, and its high and low
        have not all happened yet."""
        clock = SimulatedClock(START + timedelta(hours=10, minutes=30))
        feed = ReplayFeed({"BTC_USD": {Timeframe.H1: series(50)}}, clock)
        visible = await feed.recent(BTC, Timeframe.H1, 100)
        assert visible.last.timestamp == START + timedelta(hours=9)

    async def test_the_visible_window_grows_as_the_clock_advances(self) -> None:
        clock = SimulatedClock(START + timedelta(hours=5))
        feed = ReplayFeed({"BTC_USD": {Timeframe.H1: series(50)}}, clock)
        assert len(await feed.recent(BTC, Timeframe.H1, 100)) == 5
        clock.advance_by(timedelta(hours=20))
        assert len(await feed.recent(BTC, Timeframe.H1, 100)) == 25

    async def test_a_synthetic_quote_is_stamped_with_the_bar_it_came_from(self) -> None:
        """So anything checking staleness sees the truth rather than 'now'."""
        clock = SimulatedClock(START + timedelta(hours=10))
        feed = ReplayFeed(
            {"BTC_USD": {Timeframe.H1: series(50)}}, clock, spread=Decimal("10.00")
        )
        quote = await feed.quote(BTC)
        assert quote.timestamp == START + timedelta(hours=10)
        assert quote.ask - quote.bid == Decimal("10.00")

    async def test_an_unloaded_timeframe_raises_rather_than_fabricating(self) -> None:
        clock = SimulatedClock(START + timedelta(hours=10))
        feed = ReplayFeed({"BTC_USD": {Timeframe.H1: series(50)}}, clock)
        with pytest.raises(DataUnavailableError, match="cannot fabricate"):
            await feed.recent(BTC, Timeframe.H4, 10)

    def test_a_misfiled_series_is_refused(self) -> None:
        """Serving one instrument's bars as another's is undetectable downstream."""
        clock = SimulatedClock(START)
        with pytest.raises(DomainError, match="would be served as another"):
            ReplayFeed({"ETH_USD": {Timeframe.H1: series(10)}}, clock)

    def test_a_series_filed_under_the_wrong_timeframe_is_refused(self) -> None:
        clock = SimulatedClock(START)
        with pytest.raises(DomainError, match="is filed under"):
            ReplayFeed({"BTC_USD": {Timeframe.H4: series(10)}}, clock)


class TestResample:
    def test_it_aggregates_open_high_low_close_correctly(self) -> None:
        hourly = series(8, price="100.00", step="10.00", wick="5.00")
        four_hourly = resample(hourly, Timeframe.H4)
        assert len(four_hourly) == 2
        first = four_hourly.bars[0]
        assert first.open == Decimal("100.00")   # first bar's open
        assert first.close == Decimal("130.00")  # last bar's close
        assert first.high == Decimal("135.00")   # highest high in the bucket
        assert first.low == Decimal("95.00")     # lowest low in the bucket
        assert first.volume == Decimal(40)       # volumes summed

    def test_a_partial_bucket_is_dropped(self) -> None:
        """An H4 bar built from three H1 bars is not an H4 bar, and a strategy
        reading it would act on an interval that has not closed."""
        assert len(resample(series(7), Timeframe.H4)) == 1

    def test_the_result_is_stamped_with_the_bucket_open(self) -> None:
        four_hourly = resample(series(8), Timeframe.H4)
        assert four_hourly.bars[0].timestamp == START
        assert four_hourly.bars[1].timestamp == START + timedelta(hours=4)

    def test_it_refuses_to_resample_downwards(self) -> None:
        with pytest.raises(DomainError, match="must be longer"):
            resample(series(10), Timeframe.M5)

    def test_every_supported_timeframe_divides_evenly_into_every_longer_one(self) -> None:
        """Which is why the uneven-division guard in resample() is unreachable
        today. It stays as a guard because adding a timeframe that breaks the
        property — a 90-minute bar, say — would otherwise produce aggregates
        covering inconsistent intervals with no error."""
        ordered = sorted(Timeframe, key=lambda tf: tf.seconds)
        for i, shorter in enumerate(ordered):
            for longer in ordered[i + 1 :]:
                assert longer.seconds % shorter.seconds == 0, f"{shorter} into {longer}"


class TestRunnerWiring:
    def test_mismatched_clocks_are_refused(self) -> None:
        """Three components disagreeing about the time is the exact shape of a
        lookahead bug, and it produces no error on its own."""
        runner, broker, _, feed = build(series(30))
        other = SimulatedClock(START)
        with pytest.raises(DomainError, match="must share one clock"):
            BacktestRunner(runner.engine, broker=broker, feed=feed, clock=other)

    async def test_an_empty_range_raises_rather_than_reporting_a_flat_curve(self) -> None:
        runner, _, _, _ = build(series(30))
        with pytest.raises(DomainError, match="no bars in the requested range"):
            await runner.run(start=START + timedelta(days=365))

    async def test_history_for_an_unconfigured_instrument_is_refused(self) -> None:
        """Feeding it would move the account against something no risk limit covers."""
        clock = SimulatedClock(START)
        feed = ReplayFeed(
            {
                "BTC_USD": {Timeframe.H1: series(20)},
                "ETH_USD": {Timeframe.H1: series(20, symbol="ETH_USD")},
            },
            clock,
        )
        broker = SimulatedBroker(
            REGISTRY, clock, starting_balance=Money(Decimal(100_000), "USD")
        )
        engine = Engine(
            EngineConfig(name="crypto", instruments=(BTC,)),
            broker=broker,
            data=feed,
            calendar=CryptoCalendar(),
            clock=clock,
            rates=FixedRates(),
            risk=RiskManager(),
            strategies=[BuyOnce()],
        )
        runner = BacktestRunner(engine, broker=broker, feed=feed, clock=clock)
        with pytest.raises(DomainError, match="not configured to trade"):
            await runner.run()


class TestRunning:
    async def test_a_run_produces_a_trade_and_a_curve(self) -> None:
        runner, _, _, _ = build(series(40, step="100.00"))
        result = await runner.run(warmup_bars=5)
        assert result.trades
        assert len(result.curve) > 30
        assert result.cycles > 0

    async def test_the_clock_reaches_every_bar_close(self) -> None:
        runner, _, clock, _ = build(series(30))
        await runner.run()
        assert clock.now() == START + timedelta(hours=30)

    async def test_warmup_bars_are_stepped_through_without_trading(self) -> None:
        """The engine must not evaluate a strategy before it has history."""
        strategy = BuyOnce(trigger_index=2)
        runner, _, _, _ = build(series(30), strategy=strategy)
        result = await runner.run(warmup_bars=10)
        assert result.cycles == 20
        assert not result.trades

    async def test_open_positions_are_closed_at_the_end_by_default(self) -> None:
        """A run ending on a large unrealised profit would otherwise report it as
        banked, on a curve that ends at a number never actually taken."""
        runner, broker, _, _ = build(series(40, step="100.00"))
        result = await runner.run(warmup_bars=5)
        assert not await broker.positions()
        assert result.trades

    async def test_positions_can_be_carried_for_a_walk_forward_segment(self) -> None:
        runner, broker, _, _ = build(series(20, step="100.00"))
        await runner.run(warmup_bars=5, close_at_end=False)
        assert await broker.positions()

    async def test_a_start_and_end_bound_the_run(self) -> None:
        runner, _, clock, _ = build(series(50))
        await runner.run(end=START + timedelta(hours=20))
        assert clock.now() <= START + timedelta(hours=21)


class TestDiagnosingAnEmptyRun:
    """An empty result looks identical whether nothing was found, everything was
    vetoed, or the data never loaded. These are the three."""

    async def test_no_signals_is_reported_as_no_setups(self) -> None:
        class Silent:
            name = "silent"
            timeframes = (Timeframe.H1,)
            warmup_bars = 1

            def evaluate(self, view: MarketView) -> Signal | None:
                del view
                return None

        runner, _, _, _ = build(series(30), strategy=Silent())
        result = await runner.run()
        assert not result.trades
        assert "found no setups" in result.why_no_trades()

    async def test_signals_that_were_all_refused_say_so_with_the_reason(self) -> None:
        clock = SimulatedClock(START)
        feed = ReplayFeed({"BTC_USD": {Timeframe.H1: series(30)}}, clock)
        broker = SimulatedBroker(
            REGISTRY, clock, starting_balance=Money(Decimal(100_000), "USD")
        )
        engine = Engine(
            EngineConfig(name="crypto", instruments=(BTC,)),
            broker=broker,
            data=feed,
            calendar=CryptoCalendar(),
            clock=clock,
            rates=FixedRates(),
            risk=RiskManager(RiskLimits(min_score=99.0)),
            strategies=[BuyOnce(trigger_index=10)],
        )
        runner = BacktestRunner(engine, broker=broker, feed=feed, clock=clock)
        result = await runner.run()
        assert "all were refused" in result.why_no_trades()
        assert "low_score" in result.why_no_trades()

    async def test_a_run_with_trades_says_so(self) -> None:
        runner, _, _, _ = build(series(40, step="100.00"))
        result = await runner.run(warmup_bars=5)
        assert "trades were taken" in result.why_no_trades()


class TestReport:
    def _trade(
        self,
        *,
        identifier: str = "t1",
        pnl: str = "100",
        opened: int = 0,
        risk: str = "50",
        reason: ExitReason = ExitReason.TAKE_PROFIT,
    ) -> Trade:
        return Trade(
            trade_id=identifier,
            position_id=identifier,
            instrument=BTC,
            direction=Direction.LONG,
            quantity=Decimal(1),
            entry_price=Decimal("100000.00"),
            exit_price=Decimal("100100.00"),
            opened_at=START + timedelta(hours=opened),
            closed_at=START + timedelta(hours=opened + 1),
            exit_reason=reason,
            pnl=Money(Decimal(pnl), "USD"),
            initial_risk=Money(Decimal(risk), "USD"),
            strategy="test",
        )

    def _curve(self, values: list[str], *, hours: int = 1) -> list[EquityPoint]:
        return [
            EquityPoint(at=START + timedelta(hours=i * hours), equity=Money(Decimal(v), "USD"))
            for i, v in enumerate(values)
        ]

    def test_drawdown_is_measured_on_equity_not_on_closed_trades(self) -> None:
        """A drawdown that happens entirely in open positions never appears in
        the trade list, and that is the drawdown that ends accounts."""
        curve = self._curve(["100000", "120000", "90000", "110000"])
        report = build_report([], curve, starting_equity=Money(Decimal(100_000), "USD"))
        assert report.max_drawdown == Decimal("0.25")
        assert report.max_drawdown_at == START + timedelta(hours=2)

    def test_profit_factor_is_undefined_with_no_losses_not_infinite(self) -> None:
        """A run with no losers has an undefined ratio, not an excellent one."""
        trades = [self._trade(identifier=f"t{i}", pnl="100") for i in range(3)]
        report = build_report(
            trades, self._curve(["100000", "100300"]),
            starting_equity=Money(Decimal(100_000), "USD"),
        )
        assert report.profit_factor is None
        assert any("undefined rather than excellent" in note for note in report.caveats())

    def test_cagr_is_withheld_for_a_run_shorter_than_a_year(self) -> None:
        """Annualising six weeks multiplies its noise by eight and presents the
        result as a rate."""
        report = build_report(
            [], self._curve(["100000", "150000"]),
            starting_equity=Money(Decimal(100_000), "USD"),
        )
        assert report.cagr is None
        assert report.total_return == Decimal("0.5")
        assert any("no annualised return" in note for note in report.caveats())

    def test_a_small_sample_is_flagged_as_not_significant(self) -> None:
        trades = [self._trade(identifier=f"t{i}") for i in range(5)]
        report = build_report(
            trades, self._curve(["100000", "100500"]),
            starting_equity=Money(Decimal(100_000), "USD"),
        )
        assert not report.is_significant
        assert any("confidence intervals wider" in note for note in report.caveats())

    def test_scratches_are_excluded_from_the_win_rate(self) -> None:
        """Counting a breakeven as a loss understates good risk management;
        counting it as a win overstates constant scratching. It is neither."""
        trades = [
            self._trade(identifier="w", pnl="100"),
            self._trade(identifier="l", pnl="-100"),
            self._trade(identifier="s", pnl="0"),
        ]
        report = build_report(
            trades, self._curve(["100000", "100000"]),
            starting_equity=Money(Decimal(100_000), "USD"),
        )
        assert report.scratches == 1
        assert report.win_rate == Decimal("0.5")

    def test_win_and_loss_sizes_are_reported_separately(self) -> None:
        """A 40% win rate is excellent at 3R wins against 1R losses and fatal the
        other way round, and expectancy alone cannot tell them apart."""
        trades = [
            self._trade(identifier="w", pnl="150", risk="50"),
            self._trade(identifier="l", pnl="-50", risk="50"),
        ]
        report = build_report(
            trades, self._curve(["100000", "100100"]),
            starting_equity=Money(Decimal(100_000), "USD"),
        )
        assert report.average_win_r == Decimal(3)
        assert report.average_loss_r == Decimal(-1)

    def test_the_longest_losing_streak_is_counted_in_close_order(self) -> None:
        """A 55% win rate says nothing about whether eleven losses came in a row."""
        trades = [
            self._trade(identifier="a", pnl="-100", opened=0),
            self._trade(identifier="b", pnl="-100", opened=1),
            self._trade(identifier="c", pnl="-100", opened=2),
            self._trade(identifier="d", pnl="100", opened=3),
            self._trade(identifier="e", pnl="-100", opened=4),
        ]
        report = build_report(
            trades, self._curve(["100000", "99700"]),
            starting_equity=Money(Decimal(100_000), "USD"),
        )
        assert report.longest_losing_streak == 3

    def test_mixed_currencies_are_refused(self) -> None:
        trade = Trade(
            trade_id="jpy",
            position_id="jpy",
            instrument=REGISTRY.get("USD_JPY"),
            direction=Direction.LONG,
            quantity=Decimal(1000),
            entry_price=Decimal("150.000"),
            exit_price=Decimal("151.000"),
            opened_at=START,
            closed_at=START + timedelta(hours=1),
            exit_reason=ExitReason.TAKE_PROFIT,
            pnl=Money(Decimal(1000), "JPY"),
        )
        with pytest.raises(DomainError, match="convert before reporting"):
            build_report(
                [trade], self._curve(["100000"]),
                starting_equity=Money(Decimal(100_000), "USD"),
            )

    def test_exit_reasons_are_counted(self) -> None:
        trades = [
            self._trade(identifier="a", reason=ExitReason.STOP_LOSS),
            self._trade(identifier="b", reason=ExitReason.STOP_LOSS),
            self._trade(identifier="c", reason=ExitReason.TAKE_PROFIT),
        ]
        report = build_report(
            trades, self._curve(["100000", "100100"]),
            starting_equity=Money(Decimal(100_000), "USD"),
        )
        assert report.by_exit_reason[ExitReason.STOP_LOSS] == 2


class TestParity:
    """The load-bearing test for the whole architecture.

    The runner is supposed to be a loop around the same engine the live process
    drives. If it has quietly become a second implementation, the two will
    diverge here — and nowhere else, because nothing else compares them.
    """

    async def test_the_runner_and_a_hand_driven_engine_agree_exactly(self) -> None:
        history = series(30, step="150.00")

        runner, runner_broker, _, _ = build(history)
        automatic = await runner.run(warmup_bars=5)

        # The same thing, driven by hand: advance the clock, feed the bar, run
        # the cycle. Whatever the runner does beyond this is bookkeeping.
        manual_runner, manual_broker, manual_clock, manual_feed = build(history)
        engine = manual_runner.engine
        session = SessionState(
            peak_equity=manual_broker.balance,
            day_start_equity=manual_broker.balance,
            day_realised_pnl=Money(Decimal(0), "USD"),
        )
        for index, moment in enumerate(manual_feed.timeline(Timeframe.H1)):
            manual_clock.advance_to(moment + Timeframe.H1.duration)
            for symbol, bar in manual_feed.bars_at(moment, Timeframe.H1).items():
                assert symbol == "BTC_USD"
                manual_broker.on_bar(BTC, bar)
            if index < 5:
                continue
            await engine.run_cycle(session)
            session = session.with_equity(manual_broker.snapshot().equity)
        for position in await manual_broker.positions():
            await manual_broker.close_position(position.position_id)

        assert len(automatic.trades) == len(manual_broker.trades)
        for expected, actual in zip(automatic.trades, manual_broker.trades, strict=True):
            assert expected.entry_price == actual.entry_price
            assert expected.exit_price == actual.exit_price
            assert expected.exit_reason is actual.exit_reason
            assert expected.net_pnl == actual.net_pnl
        assert runner_broker.balance == manual_broker.balance

    async def test_a_strategy_only_ever_sees_closed_bars(self) -> None:
        """Recorded from inside the strategy: every price it was shown must have
        come from a bar whose interval had ended."""
        strategy = BuyOnce(trigger_index=999)
        runner, _, _, _ = build(series(20), strategy=strategy)
        await runner.run()
        closes = [bar.close for bar in series(20).bars]
        assert strategy.seen == closes[: len(strategy.seen)]


# ── buy-and-hold benchmark ──────────────────────────────────────────────────


class TestBuyAndHold:
    """The benchmark exists to stop a run being judged against zero."""

    @staticmethod
    def _closes(values):
        return [Decimal(str(v)) for v in values]

    def test_a_series_that_doubles_over_two_years_reports_its_return(self):
        bench = buy_and_hold(self._closes([100, 150, 200]), timedelta(days=730))
        assert bench is not None
        assert bench.total_return == Decimal(1)

    def test_drawdown_is_measured_peak_to_trough_not_first_to_last(self):
        # Ends where it started, but halved on the way. A first-to-last measure
        # would call this riskless.
        bench = buy_and_hold(self._closes([100, 200, 100, 200]), timedelta(days=730))
        assert bench is not None
        assert bench.total_return == Decimal(1)
        assert bench.max_drawdown == Decimal("0.5")

    def test_calmar_is_annual_return_over_worst_drawdown(self):
        bench = buy_and_hold(self._closes([100, 50, 400]), timedelta(days=730))
        assert bench is not None
        assert bench.cagr is not None and bench.calmar is not None
        assert bench.calmar == bench.cagr / bench.max_drawdown

    def test_a_run_under_a_year_gets_no_annualised_figure(self):
        # Annualising a short window multiplies its noise and presents it as a
        # rate; the report refuses rather than flatter it.
        bench = buy_and_hold(self._closes([100, 120]), timedelta(days=30))
        assert bench is not None
        assert bench.cagr is None
        assert bench.calmar is None

    def test_a_series_that_never_falls_has_no_calmar(self):
        bench = buy_and_hold(self._closes([100, 110, 120]), timedelta(days=730))
        assert bench is not None
        assert bench.max_drawdown == Decimal(0)
        assert bench.calmar is None

    def test_too_few_closes_or_a_worthless_open_is_not_a_benchmark(self):
        assert buy_and_hold([], timedelta(days=730)) is None
        assert buy_and_hold(self._closes([100]), timedelta(days=730)) is None
        assert buy_and_hold(self._closes([0, 100]), timedelta(days=730)) is None
