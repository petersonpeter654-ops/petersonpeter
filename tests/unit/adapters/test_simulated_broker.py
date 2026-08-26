"""Tests for the simulated broker, its costs and its fill model.

Almost every test here is a claim about *pessimism*. A backtest engine is only
useful if its errors point the wrong way for the strategy, so each ambiguity —
which of two levels was hit first, where a gap fills, which way a price rounds —
is asserted to resolve against the position.

If one of these ever "fails" because the answer looks unfairly harsh, that is
the test doing its job.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from apex.adapters.brokers.simulated import (
    BasisPointsCommission,
    FillModel,
    FinancingModel,
    FixedRates,
    NoCommission,
    PerShareCommission,
    PerUnitCommission,
    SimulatedBroker,
    SlippageModel,
    Spread,
    default_spread_for,
)
from apex.domain.bar import Bar
from apex.domain.instrument import default_registry, equity
from apex.domain.money import Money
from apex.domain.order import OrderRequest
from apex.domain.types import (
    Direction,
    ExitReason,
    OrderSide,
    OrderStatus,
    OrderType,
    Timeframe,
)
from apex.errors import (
    BrokerConstraintError,
    DomainError,
    InvalidOrderError,
    OrderRejectedError,
)
from apex.infra.clock import SimulatedClock
from apex.ports.broker import BrokerPort

REGISTRY = default_registry()
EURUSD = REGISTRY.get("EUR_USD")
USDJPY = REGISTRY.get("USD_JPY")
BTC = REGISTRY.get("BTC_USD")
AAPL = equity("AAPL")

START = datetime(2026, 1, 15, 0, 0, tzinfo=UTC)
NO_SLIP = SlippageModel(volatility_multiple=Decimal(0))
TIGHT = Spread(pips=Decimal(0))


def bar(
    o: str, h: str, low: str, c: str, *, index: int = 0, timeframe: Timeframe = Timeframe.H1
) -> Bar:
    return Bar(
        timestamp=START + timeframe.duration * index,
        timeframe=timeframe,
        open=Decimal(o),
        high=Decimal(h),
        low=Decimal(low),
        close=Decimal(c),
        volume=Decimal(1000),
    )


class TestSpread:
    def test_a_spread_needs_exactly_one_definition(self) -> None:
        with pytest.raises(DomainError, match="not both and not neither"):
            Spread()
        with pytest.raises(DomainError, match="not both and not neither"):
            Spread(pips=Decimal(1), basis_points=Decimal(5))

    def test_pips_convert_through_the_instruments_own_pip_size(self) -> None:
        """The regression guard. A stored pip value mis-sized every JPY position
        in the previous system; deriving it from the instrument cannot."""
        spread = Spread(pips=Decimal(2))
        assert spread.width(EURUSD, Decimal("1.10000")) == Decimal("0.00020")
        assert spread.width(USDJPY, Decimal("150.000")) == Decimal("0.020")

    def test_a_pip_spread_is_refused_for_an_instrument_with_no_pips(self) -> None:
        """Guessing a pip size for a stock produces a cost wrong by orders of
        magnitude."""
        with pytest.raises(DomainError, match="no pip convention"):
            Spread(pips=Decimal(1)).width(AAPL, Decimal("100"))

    def test_basis_points_scale_with_price(self) -> None:
        spread = Spread(basis_points=Decimal(10))
        assert spread.width(BTC, Decimal(100_000)) == Decimal(100)
        assert spread.width(BTC, Decimal(50_000)) == Decimal(50)

    def test_defaults_exist_so_an_unconfigured_instrument_costs_too_much(self) -> None:
        """A silent zero spread is worse than a bad one: only the second shows
        up in the result."""
        assert default_spread_for(EURUSD).width(EURUSD, Decimal("1.1")) > 0
        assert default_spread_for(BTC).width(BTC, Decimal(100_000)) > 0
        assert default_spread_for(AAPL).width(AAPL, Decimal(100)) > 0


class TestCommission:
    def test_per_million_is_charged_per_side(self) -> None:
        charge = PerUnitCommission(per_million=Decimal(35)).charge(
            EURUSD, Decimal(100_000), Decimal("1.10")
        )
        assert charge == Money(Decimal("3.5"), "USD")

    def test_per_share_enforces_its_minimum(self) -> None:
        """The minimum is what makes tiny equity positions uneconomic. Omitting
        it is how a backtest concludes that trading 12 shares is profitable."""
        model = PerShareCommission(per_share=Decimal("0.005"), minimum=Decimal("1.00"))
        assert model.charge(AAPL, Decimal(10), Decimal(100)) == Money(Decimal(1), "USD")
        assert model.charge(AAPL, Decimal(1000), Decimal(100)) == Money(Decimal(5), "USD")

    def test_basis_points_are_taken_on_notional(self) -> None:
        charge = BasisPointsCommission(basis_points=Decimal(10)).charge(
            BTC, Decimal(1), Decimal(100_000)
        )
        assert charge == Money(Decimal(100), "USD")

    def test_commission_is_always_positive_regardless_of_side(self) -> None:
        """The sign belongs to whatever debits it, not to the charge."""
        model = PerUnitCommission()
        assert model.charge(EURUSD, Decimal(-100_000), Decimal("1.1")).amount > 0


class TestFinancing:
    def _charge(self, days: int, *, weekday_start: int = 0) -> Decimal:
        model = FinancingModel(long_rate_annual=Decimal("0.05"), triple_swap_weekday=None)
        start = datetime(2026, 1, 12, 12, 0, tzinfo=UTC) + timedelta(days=weekday_start)
        return model.charge(
            EURUSD,
            Decimal(100_000),
            Decimal(1),
            Direction.LONG,
            from_time=start,
            to_time=start + timedelta(days=days),
        ).amount

    def test_an_intraday_position_pays_nothing(self) -> None:
        """Financing is billed per rollover crossed, not per hour elapsed.
        Prorating makes intraday strategies look expensive and overnight ones cheap."""
        assert self._charge(0) == Decimal(0)

    def test_each_night_held_costs_a_day(self) -> None:
        one_night = self._charge(1)
        assert one_night == pytest.approx(Decimal(100_000) * Decimal("0.05") / 365)
        assert self._charge(3) == pytest.approx(one_night * 3)

    def test_wednesday_is_charged_triple_for_the_weekend(self) -> None:
        """Spot FX settles T+2, so Wednesday's trade settles Friday and carries
        three days. Missing it gives every midweek hold a free ride."""
        model = FinancingModel(long_rate_annual=Decimal("0.05"), triple_swap_weekday=2)
        tuesday = datetime(2026, 1, 13, 12, 0, tzinfo=UTC)
        over_wednesday = model.charge(
            EURUSD,
            Decimal(100_000),
            Decimal(1),
            Direction.LONG,
            from_time=tuesday,
            to_time=tuesday + timedelta(days=1),
        )
        thursday = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
        over_friday = model.charge(
            EURUSD,
            Decimal(100_000),
            Decimal(1),
            Direction.LONG,
            from_time=thursday,
            to_time=thursday + timedelta(days=1),
        )
        assert over_wednesday.amount == over_friday.amount * 3

    def test_a_short_can_earn_carry(self) -> None:
        model = FinancingModel(short_rate_annual=Decimal("-0.02"), triple_swap_weekday=None)
        charge = model.charge(
            EURUSD,
            Decimal(100_000),
            Decimal(1),
            Direction.SHORT,
            from_time=START,
            to_time=START + timedelta(days=1),
        )
        assert charge.amount < 0

    def test_a_reversed_window_is_refused(self) -> None:
        with pytest.raises(DomainError, match=r"ends .* before it starts"):
            FinancingModel().charge(
                EURUSD,
                Decimal(1),
                Decimal(1),
                Direction.LONG,
                from_time=START,
                to_time=START - timedelta(days=1),
            )


class TestMarketFills:
    def setup_method(self) -> None:
        self.model = FillModel(spread=Spread(pips=Decimal(2)), slippage=NO_SLIP)

    def test_a_buy_pays_the_ask(self) -> None:
        price = self.model.market_fill(EURUSD, bar("1.10000", "1.10500", "1.09500", "1.10200"),
                                       OrderSide.BUY)
        assert price == Decimal("1.10010")

    def test_a_sell_receives_the_bid(self) -> None:
        price = self.model.market_fill(EURUSD, bar("1.10000", "1.10500", "1.09500", "1.10200"),
                                       OrderSide.SELL)
        assert price == Decimal("1.09990")

    def test_a_round_trip_pays_the_full_spread(self) -> None:
        candle = bar("1.10000", "1.10500", "1.09500", "1.10200")
        bought = self.model.market_fill(EURUSD, candle, OrderSide.BUY)
        sold = self.model.market_fill(EURUSD, candle, OrderSide.SELL)
        assert bought - sold == Decimal("0.00020")

    def test_fills_land_at_the_open_not_the_close(self) -> None:
        """The lookahead that matters. A strategy that read a bar's close to
        decide cannot also execute at it — that is one bar of free edge on
        every trade."""
        candle = bar("1.10000", "1.12000", "1.09000", "1.11000")
        assert self.model.market_fill(EURUSD, candle, OrderSide.BUY) == Decimal("1.10010")

    def test_slippage_is_adverse_on_both_sides(self) -> None:
        slipping = FillModel(
            spread=TIGHT, slippage=SlippageModel(pips=Decimal(3), volatility_multiple=Decimal(0))
        )
        candle = bar("1.10000", "1.10500", "1.09500", "1.10200")
        assert slipping.market_fill(EURUSD, candle, OrderSide.BUY) == Decimal("1.10030")
        assert slipping.market_fill(EURUSD, candle, OrderSide.SELL) == Decimal("1.09970")

    def test_slippage_scales_with_the_bars_range(self) -> None:
        """A market order into a bar that moved 200 pips does not fill like one
        into a bar that moved 5."""
        model = FillModel(spread=TIGHT, slippage=SlippageModel(volatility_multiple=Decimal("0.1")))
        calm = model.market_fill(EURUSD, bar("1.1000", "1.1010", "1.0990", "1.1000"), OrderSide.BUY)
        wild = model.market_fill(EURUSD, bar("1.1000", "1.1200", "1.0800", "1.1000"), OrderSide.BUY)
        assert wild > calm

    def test_rounding_never_favours_the_trade(self) -> None:
        """A fraction of a tick per fill compounds into a real number over a few
        thousand trades."""
        model = FillModel(
            spread=Spread(pips=Decimal("0.3")), slippage=NO_SLIP
        )
        candle = bar("1.10000", "1.10500", "1.09500", "1.10200")
        assert model.market_fill(EURUSD, candle, OrderSide.BUY) >= Decimal("1.10001")
        assert model.market_fill(EURUSD, candle, OrderSide.SELL) <= Decimal("1.09999")


class TestLimitFills:
    def setup_method(self) -> None:
        self.model = FillModel(spread=Spread(pips=Decimal(2)), slippage=NO_SLIP)

    def test_a_limit_that_price_never_reached_does_not_fill(self) -> None:
        candle = bar("1.10000", "1.10500", "1.09800", "1.10200")
        assert self.model.limit_fill(EURUSD, candle, OrderSide.BUY, Decimal("1.09000")) is None

    def test_a_buy_limit_needs_the_ask_to_touch_it_not_the_mid(self) -> None:
        """The most common way a mean-reversion backtest becomes fiction: filling
        limit orders at prices where only the mid traded, never the ask."""
        # Mid reached 1.09900 exactly; with a 1-pip half spread the ask bottomed
        # at 1.09910, so a limit at 1.09900 did not trade.
        candle = bar("1.10000", "1.10100", "1.09900", "1.10000")
        assert self.model.limit_fill(EURUSD, candle, OrderSide.BUY, Decimal("1.09900")) is None
        assert self.model.limit_fill(EURUSD, candle, OrderSide.BUY, Decimal("1.10000")) is not None

    def test_a_filled_limit_fills_at_its_price(self) -> None:
        candle = bar("1.10000", "1.10100", "1.09000", "1.10000")
        assert self.model.limit_fill(
            EURUSD, candle, OrderSide.BUY, Decimal("1.09500")
        ) == Decimal("1.09500")

    def test_a_gap_past_a_limit_fills_at_the_open_which_is_better(self) -> None:
        """The one favourable case that is real: the open genuinely printed there."""
        candle = bar("1.09000", "1.09500", "1.08800", "1.09200")
        price = self.model.limit_fill(EURUSD, candle, OrderSide.BUY, Decimal("1.09500"))
        assert price is not None
        assert price < Decimal("1.09500")

    def test_a_sell_limit_mirrors_the_buy(self) -> None:
        candle = bar("1.10000", "1.11000", "1.09900", "1.10000")
        assert self.model.limit_fill(
            EURUSD, candle, OrderSide.SELL, Decimal("1.10500")
        ) == Decimal("1.10500")


class TestStopEntryFills:
    def setup_method(self) -> None:
        self.model = FillModel(spread=Spread(pips=Decimal(2)), slippage=NO_SLIP)

    def test_a_breakout_that_never_triggered_does_not_fill(self) -> None:
        candle = bar("1.10000", "1.10400", "1.09800", "1.10200")
        assert self.model.stop_entry_fill(EURUSD, candle, OrderSide.BUY, Decimal("1.11000")) is None

    def test_a_triggered_breakout_fills_worse_than_its_trigger(self) -> None:
        """A stop guarantees execution, not price."""
        candle = bar("1.10000", "1.10800", "1.09800", "1.10600")
        price = self.model.stop_entry_fill(EURUSD, candle, OrderSide.BUY, Decimal("1.10500"))
        assert price is not None
        assert price > Decimal("1.10500")

    def test_a_gap_past_a_breakout_fills_at_the_open(self) -> None:
        candle = bar("1.11000", "1.11500", "1.10900", "1.11200")
        price = self.model.stop_entry_fill(EURUSD, candle, OrderSide.BUY, Decimal("1.10500"))
        assert price is not None
        assert price >= Decimal("1.11000")


class TestExitResolution:
    """The intrabar ambiguity. A bar has four prices and no path."""

    def setup_method(self) -> None:
        self.model = FillModel(spread=TIGHT, slippage=NO_SLIP)

    def _resolve(self, candle: Bar, direction: Direction, stop: str, target: str) -> object:
        return self.model.resolve_exit(
            EURUSD,
            candle,
            direction,
            stop_loss=Decimal(stop),
            take_profit=Decimal(target),
        )

    def test_when_both_levels_are_in_range_the_stop_wins(self) -> None:
        """The single most important assumption in the whole simulator. The true
        answer depends on the path within the bar, which is not recoverable;
        choosing the stop is the choice that cannot inflate a result."""
        candle = bar("1.10000", "1.11000", "1.09000", "1.10500")
        fill = self._resolve(candle, Direction.LONG, "1.09500", "1.10800")
        assert fill is not None
        assert fill.reason is ExitReason.STOP_LOSS  # type: ignore[attr-defined]

    def test_the_same_rule_applies_to_shorts(self) -> None:
        candle = bar("1.10000", "1.11000", "1.09000", "1.10500")
        fill = self._resolve(candle, Direction.SHORT, "1.10500", "1.09200")
        assert fill is not None
        assert fill.reason is ExitReason.STOP_LOSS  # type: ignore[attr-defined]

    def test_a_gap_through_a_stop_fills_at_the_open_not_the_stop(self) -> None:
        """There was no trade at the stop price. The difference is the gap, and
        it is the difference between a 1R loss and a 4R one."""
        candle = bar("1.08000", "1.08500", "1.07500", "1.08200")
        fill = self._resolve(candle, Direction.LONG, "1.09500", "1.11000")
        assert fill is not None
        assert fill.reason is ExitReason.GAP_THROUGH_STOP  # type: ignore[attr-defined]
        assert fill.price == Decimal("1.08000")  # type: ignore[attr-defined]

    def test_a_gap_through_a_stop_is_distinguished_from_a_clean_stop(self) -> None:
        """Two different facts about execution quality. Reporting both as
        STOP_LOSS hides how much of a loss was slippage the system could not avoid."""
        clean = bar("1.10000", "1.10200", "1.09400", "1.09600")
        fill = self._resolve(clean, Direction.LONG, "1.09500", "1.11000")
        assert fill is not None
        assert fill.reason is ExitReason.STOP_LOSS  # type: ignore[attr-defined]

    def test_a_gap_through_a_target_fills_at_the_open(self) -> None:
        candle = bar("1.12000", "1.12500", "1.11800", "1.12200")
        fill = self._resolve(candle, Direction.LONG, "1.09500", "1.11000")
        assert fill is not None
        assert fill.reason is ExitReason.TAKE_PROFIT  # type: ignore[attr-defined]
        assert fill.price == Decimal("1.12000")  # type: ignore[attr-defined]

    def test_an_untouched_bracket_leaves_the_position_open(self) -> None:
        candle = bar("1.10000", "1.10200", "1.09800", "1.10100")
        assert self._resolve(candle, Direction.LONG, "1.09500", "1.11000") is None

    def test_a_position_with_no_bracket_is_never_exited(self) -> None:
        candle = bar("1.10000", "1.90000", "0.10000", "1.10100")
        assert (
            self.model.resolve_exit(
                EURUSD, candle, Direction.LONG, stop_loss=None, take_profit=None
            )
            is None
        )

    def test_the_exit_pays_half_a_spread(self) -> None:
        """Closing a long sells into the bid. A round trip pays a full spread."""
        model = FillModel(spread=Spread(pips=Decimal(2)), slippage=NO_SLIP)
        candle = bar("1.10000", "1.10200", "1.09400", "1.09600")
        fill = model.resolve_exit(
            EURUSD, candle, Direction.LONG, stop_loss=Decimal("1.09500"), take_profit=None
        )
        assert fill is not None
        assert fill.price == Decimal("1.09490")


class TestBrokerConformance:
    def _broker(self, **kwargs: object) -> SimulatedBroker:
        return SimulatedBroker(
            REGISTRY,
            SimulatedClock(START),
            starting_balance=Money(Decimal(10_000), "USD"),
            slippage=NO_SLIP,
            spreads={"EUR_USD": TIGHT},
            **kwargs,  # type: ignore[arg-type]
        )

    def test_it_satisfies_the_broker_port(self) -> None:
        """What makes backtest and live the same code path: the engine has
        nothing to branch on."""
        assert isinstance(self._broker(), BrokerPort)

    def test_a_zero_starting_balance_is_refused(self) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            SimulatedBroker(
                REGISTRY, SimulatedClock(START), starting_balance=Money(Decimal(0), "USD")
            )

    async def test_it_reports_its_own_instruments(self) -> None:
        broker = self._broker()
        symbols = {i.symbol for i in await broker.instruments()}
        assert "EUR_USD" in symbols


class TestBrokerLifecycle:
    def setup_method(self) -> None:
        self.clock = SimulatedClock(START)
        self.broker = SimulatedBroker(
            REGISTRY,
            self.clock,
            starting_balance=Money(Decimal(10_000), "USD"),
            slippage=NO_SLIP,
            spreads={"EUR_USD": TIGHT},
        )

    async def _buy(self, *, stop: str | None = "1.09000", target: str | None = None) -> str:
        ack = await self.broker.submit(
            OrderRequest(
                instrument=EURUSD,
                side=OrderSide.BUY,
                quantity=Decimal(10_000),
                order_type=OrderType.MARKET,
                stop_loss=None if stop is None else Decimal(stop),
                take_profit=None if target is None else Decimal(target),
            )
        )
        return ack.client_order_id

    async def test_an_order_does_not_fill_until_the_next_bar(self) -> None:
        """The queue is the honest model. Filling at submission means filling at
        a price the strategy already used to decide."""
        await self._buy()
        assert not await self.broker.positions()
        self.broker.on_bar(EURUSD, bar("1.10000", "1.10500", "1.09500", "1.10200"))
        assert len(await self.broker.positions()) == 1

    async def test_the_fill_lands_at_the_bars_open(self) -> None:
        await self._buy()
        self.broker.on_bar(EURUSD, bar("1.10000", "1.10500", "1.09500", "1.10200"))
        position = (await self.broker.positions())[0]
        assert position.entry_price == Decimal("1.10000")

    async def test_a_repeated_client_order_id_does_not_open_a_second_position(self) -> None:
        """Idempotency. A retry after a timeout must not double the size."""
        order = OrderRequest(
            instrument=EURUSD,
            side=OrderSide.BUY,
            quantity=Decimal(10_000),
            order_type=OrderType.MARKET,
            client_order_id="apex-fixed",
        )
        await self.broker.submit(order)
        second = await self.broker.submit(order)
        assert "duplicate" in second.reason
        self.broker.on_bar(EURUSD, bar("1.10000", "1.10500", "1.09500", "1.10200"))
        assert len(await self.broker.positions()) == 1

    async def test_an_order_can_be_looked_up_by_client_id_after_a_timeout(self) -> None:
        client_id = await self._buy()
        state = await self.broker.find_order(client_id)
        assert state is not None
        assert state.status is OrderStatus.SUBMITTED
        assert await self.broker.find_order("never-sent") is None

    async def test_a_stop_can_be_hit_on_the_same_bar_the_entry_fills(self) -> None:
        """Pretending otherwise grants every trade one bar of immunity, which is
        exactly the bar most likely to stop it out."""
        await self._buy(stop="1.09600")
        self.broker.on_bar(EURUSD, bar("1.10000", "1.10100", "1.09000", "1.09200"))
        assert not await self.broker.positions()
        assert self.broker.trades[0].exit_reason is ExitReason.STOP_LOSS

    async def test_a_closed_trade_records_its_excursions(self) -> None:
        """A trade that ran 2R in profit before stopping out is a management
        problem, and net P&L alone cannot show that."""
        await self._buy(stop="1.09000")
        self.broker.on_bar(EURUSD, bar("1.10000", "1.10800", "1.09900", "1.10500"))
        self.broker.on_bar(
            EURUSD, bar("1.10500", "1.10600", "1.08900", "1.09000", index=1)
        )
        trade = self.broker.trades[0]
        assert trade.max_favourable_excursion == Decimal("0.00800")
        assert trade.max_adverse_excursion is not None
        assert trade.max_adverse_excursion < 0

    async def test_an_unknown_instrument_is_rejected(self) -> None:
        stranger = equity("ZZZZ")
        with pytest.raises(OrderRejectedError, match="not a registered instrument"):
            await self.broker.submit(
                OrderRequest(
                    instrument=stranger, side=OrderSide.BUY, quantity=Decimal(1)
                )
            )

    async def test_an_undersized_order_never_reaches_the_venue(self) -> None:
        """Caught by the order itself. The broker repeats the check as defence in
        depth, but the domain is where a size below the contract minimum stops."""
        with pytest.raises(InvalidOrderError):
            OrderRequest(
                instrument=EURUSD, side=OrderSide.BUY, quantity=EURUSD.min_quantity / 2
            )

    async def test_a_reduce_only_order_with_nothing_to_reduce_is_rejected(self) -> None:
        with pytest.raises(OrderRejectedError, match="no position to reduce"):
            await self.broker.submit(
                OrderRequest(
                    instrument=EURUSD,
                    side=OrderSide.SELL,
                    quantity=Decimal(10_000),
                    reduce_only=True,
                )
            )

    async def test_a_position_can_be_closed_on_demand(self) -> None:
        await self._buy()
        self.broker.on_bar(EURUSD, bar("1.10000", "1.10500", "1.09500", "1.10200"))
        position = (await self.broker.positions())[0]
        await self.broker.close_position(position.position_id)
        assert not await self.broker.positions()
        assert self.broker.trades[0].exit_reason is ExitReason.MANUAL

    async def test_a_partial_close_is_refused_rather_than_approximated(self) -> None:
        await self._buy()
        self.broker.on_bar(EURUSD, bar("1.10000", "1.10500", "1.09500", "1.10200"))
        position = (await self.broker.positions())[0]
        with pytest.raises(BrokerConstraintError, match="partial closes"):
            await self.broker.close_position(position.position_id, quantity=Decimal(5_000))

    async def test_a_stop_can_be_moved(self) -> None:
        await self._buy()
        self.broker.on_bar(EURUSD, bar("1.10000", "1.10500", "1.09500", "1.10200"))
        position = (await self.broker.positions())[0]
        assert await self.broker.modify_position(
            position.position_id, stop_loss=Decimal("1.10000")
        )
        assert not await self.broker.modify_position("no-such-position")

    async def test_a_working_order_can_be_cancelled(self) -> None:
        ack = await self.broker.submit(
            OrderRequest(
                instrument=EURUSD,
                side=OrderSide.BUY,
                quantity=Decimal(10_000),
                order_type=OrderType.LIMIT,
                limit_price=Decimal("1.00000"),
            )
        )
        assert await self.broker.cancel(ack.broker_order_id)
        self.broker.on_bar(EURUSD, bar("1.10000", "1.10500", "0.99000", "1.10200"))
        assert not await self.broker.positions()


class TestAccounting:
    def setup_method(self) -> None:
        self.clock = SimulatedClock(START)
        self.broker = SimulatedBroker(
            REGISTRY,
            self.clock,
            starting_balance=Money(Decimal(10_000), "USD"),
            slippage=NO_SLIP,
            spreads={"EUR_USD": TIGHT},
        )

    async def test_a_winning_trade_increases_the_balance(self) -> None:
        await self.broker.submit(
            OrderRequest(
                instrument=EURUSD,
                side=OrderSide.BUY,
                quantity=Decimal(10_000),
                take_profit=Decimal("1.10500"),
            )
        )
        self.broker.on_bar(EURUSD, bar("1.10000", "1.10600", "1.09900", "1.10500"))
        assert self.broker.balance.amount == Decimal(10_050)

    async def test_equity_moves_with_an_open_position_while_balance_does_not(self) -> None:
        """A drawdown that happens entirely in open positions is invisible in
        balance alone — and that is the drawdown a breaker exists to catch."""
        await self.broker.submit(
            OrderRequest(instrument=EURUSD, side=OrderSide.BUY, quantity=Decimal(10_000))
        )
        self.broker.on_bar(EURUSD, bar("1.10000", "1.10500", "1.08900", "1.09000"))
        snapshot = self.broker.snapshot()
        assert snapshot.balance.amount == Decimal(10_000)
        assert snapshot.equity.amount == Decimal(9_900)
        assert snapshot.unrealised_pnl.amount == Decimal(-100)

    async def test_commission_is_deducted_on_both_sides(self) -> None:
        broker = SimulatedBroker(
            REGISTRY,
            self.clock,
            starting_balance=Money(Decimal(10_000), "USD"),
            slippage=NO_SLIP,
            spreads={"EUR_USD": TIGHT},
            commission=PerUnitCommission(per_million=Decimal(100)),
        )
        await broker.submit(
            OrderRequest(
                instrument=EURUSD,
                side=OrderSide.BUY,
                quantity=Decimal(1_000_000),
                take_profit=Decimal("1.10100"),
            )
        )
        broker.on_bar(EURUSD, bar("1.10000", "1.10200", "1.09900", "1.10100"))
        trade = broker.trades[0]
        assert trade.commission is not None
        assert trade.commission.amount == Decimal(200)
        assert trade.net_pnl.amount == trade.pnl.amount - Decimal(200)

    async def test_a_missing_conversion_rate_raises_rather_than_assuming_one(self) -> None:
        """Assuming 1.0 makes a JPY result wrong by about two orders of magnitude —
        the same class of bug as the stored pip value in the previous system."""
        broker = SimulatedBroker(
            REGISTRY,
            self.clock,
            starting_balance=Money(Decimal(10_000), "USD"),
            slippage=NO_SLIP,
            spreads={"USD_JPY": Spread(pips=Decimal(0))},
        )
        await broker.submit(
            OrderRequest(instrument=USDJPY, side=OrderSide.BUY, quantity=Decimal(10_000))
        )
        broker.on_bar(
            USDJPY,
            Bar(
                timestamp=START,
                timeframe=Timeframe.H1,
                open=Decimal("150.000"),
                high=Decimal("150.500"),
                low=Decimal("149.500"),
                close=Decimal("150.200"),
            ),
        )
        with pytest.raises(DomainError, match="no rate configured"):
            broker.snapshot()

    async def test_a_configured_rate_converts_quote_pnl_into_the_account(self) -> None:
        broker = SimulatedBroker(
            REGISTRY,
            self.clock,
            starting_balance=Money(Decimal(10_000), "USD"),
            slippage=NO_SLIP,
            spreads={"USD_JPY": Spread(pips=Decimal(0))},
            rates=FixedRates({("JPY", "USD"): Decimal("0.0066")}),
            commission=NoCommission(),
        )
        await broker.submit(
            OrderRequest(
                instrument=USDJPY,
                side=OrderSide.BUY,
                quantity=Decimal(10_000),
                take_profit=Decimal("150.500"),
            )
        )
        broker.on_bar(
            USDJPY,
            Bar(
                timestamp=START,
                timeframe=Timeframe.H1,
                open=Decimal("150.000"),
                high=Decimal("150.600"),
                low=Decimal("149.900"),
                close=Decimal("150.500"),
            ),
        )
        # 0.5 JPY per unit on 10,000 units is 5,000 JPY, or 33 USD.
        assert broker.trades[0].pnl.currency == "USD"
        assert broker.trades[0].pnl.amount == Decimal(33)

    def test_the_inverse_rate_is_derived(self) -> None:
        rates = FixedRates({("EUR", "USD"): Decimal("1.10")})
        assert rates.rate("EUR", "USD", START) == Decimal("1.10")
        assert rates.rate("USD", "EUR", START) == pytest.approx(Decimal(1) / Decimal("1.10"))
        assert rates.rate("USD", "USD", START) == Decimal(1)

    def test_a_non_positive_rate_is_refused(self) -> None:
        with pytest.raises(DomainError, match="must be positive"):
            FixedRates({("EUR", "USD"): Decimal(0)})


class TestATargetBehindTheFill:
    """A target is computed against the price the strategy saw, not the fill.

    Spread and slippage move the fill, and on a pair quoted around 1.15 a close
    target is a rounding step away from ending up behind it. The position then
    refused to exist — `DomainError: short position at 1.15 cannot have
    take-profit 1.15 on the losing side` — which ended 260 backtest cells
    outright rather than skipping one trade.

    The target is dropped rather than the trade refused, because by this point
    the fill has happened: at a venue there would be a live position either way,
    and a target on the losing side of it is worse than none.
    """

    def _broker(self, spread: Spread) -> SimulatedBroker:
        return SimulatedBroker(
            REGISTRY,
            SimulatedClock(START),
            starting_balance=Money(Decimal(10_000), "USD"),
            slippage=NO_SLIP,
            spreads={"EUR_USD": spread},
        )

    async def _open(self, broker: SimulatedBroker, target: str) -> None:
        await broker.submit(
            OrderRequest(
                instrument=EURUSD,
                side=OrderSide.BUY,
                quantity=Decimal(10_000),
                order_type=OrderType.MARKET,
                stop_loss=Decimal("1.09000"),
                take_profit=Decimal(target),
            )
        )
        broker.on_bar(EURUSD, bar("1.10000", "1.10100", "1.09900", "1.10000"))

    async def test_a_fill_through_the_target_opens_without_one(self) -> None:
        # A wide spread pushes the buy fill above a target only two pips away.
        broker = self._broker(Spread(basis_points=Decimal(50)))

        await self._open(broker, "1.10020")

        held = await broker.positions()
        assert len(held) == 1
        assert held[0].take_profit is None
        assert held[0].stop_loss == Decimal("1.09000")

    async def test_a_target_beyond_the_fill_is_kept(self) -> None:
        broker = self._broker(Spread(basis_points=Decimal(1)))

        await self._open(broker, "1.15000")

        held = await broker.positions()
        assert held[0].take_profit == Decimal("1.15000")
