"""Tests for the command line, and specifically for the one command that trades.

``apex smoke-test`` exists to be run against a real venue, and with
``--place-order`` it really does submit. That makes its refusals load-bearing in
a way the rest of the CLI's are not: everything else here either changes nothing
or is already gated by the mode. So what is tested is the gates, the ordering,
and the fact that the read-only form stays read-only.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest

from apex.config.schema import (
    AppConfig,
    BrokerConfig,
    BrokerKind,
    EngineConfig,
    EngineKind,
    Environment,
    RiskConfig,
    StrategyConfig,
    TradingMode,
)

NOW = datetime(2026, 8, 15, 12, 0, tzinfo=UTC)


def make_app(mode: TradingMode, *, kind: BrokerKind = BrokerKind.MT5) -> AppConfig:
    return AppConfig(
        environment=Environment.DEV,
        mode=mode,
        engines={
            "forex": EngineConfig(
                kind=EngineKind.FOREX,
                enabled=True,
                broker=BrokerConfig(kind=kind, credentials_ref="EXNESS_DEMO"),
                calendar="fx",
                instruments=("EUR_USD",),
                risk=RiskConfig(
                    risk_per_trade_pct=Decimal("0.25"),
                    max_risk_per_trade_pct=Decimal("0.5"),
                    max_daily_drawdown_pct=Decimal("3.0"),
                    max_weekly_drawdown_pct=Decimal("6.0"),
                    max_total_exposure_pct=Decimal("1.0"),
                ),
                strategies=(StrategyConfig(id="trend_pullback", enabled=True),),
            )
        },
    )


def args(**overrides: Any) -> argparse.Namespace:
    base: dict[str, Any] = {"config": None, "engine": "forex", "place_order": False}
    return argparse.Namespace(**{**base, **overrides})


class TestSmokeTestRefusals:
    """The three answers that must come before anything is built.

    Each returns non-zero without constructing a broker, so a refusal cannot be
    followed by a connection to the thing being refused.
    """

    async def test_a_funded_account_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """There is no version of "smoke test" that should place its first
        exploratory order with real money."""
        from apex import cli

        monkeypatch.setattr(cli, "load", lambda _: make_app(TradingMode.LIVE))

        assert await cli.cmd_smoke_test(args(place_order=True)) == 1
        assert "refusing" in capsys.readouterr().out

    async def test_paper_mode_is_refused_as_pointless_rather_than_dangerous(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Paper substitutes the simulator, so a pass would prove nothing about
        the venue — which is the only thing this command exists to prove."""
        from apex import cli

        monkeypatch.setattr(cli, "load", lambda _: make_app(TradingMode.PAPER))

        assert await cli.cmd_smoke_test(args()) == 1
        assert "contacts no venue" in capsys.readouterr().out

    async def test_an_unknown_engine_names_the_ones_that_exist(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from apex import cli

        monkeypatch.setattr(cli, "load", lambda _: make_app(TradingMode.DEMO))

        assert await cli.cmd_smoke_test(args(engine="crypto")) == 1
        output = capsys.readouterr().out
        assert "crypto" in output
        assert "forex" in output


class FakeBroker:
    """Records what the smoke test asked of a broker, and answers plausibly."""

    def __init__(self) -> None:
        self.submitted: list[Any] = []
        self.looked_up: list[str] = []
        self.closed: list[str] = []
        self.connected = False

    async def connect(self) -> None:
        self.connected = True

    async def close(self) -> None:
        self.connected = False

    async def account(self) -> Any:
        from apex.domain.account import AccountSnapshot
        from apex.domain.money import Money

        return AccountSnapshot(
            account_id="476178639",
            currency="USD",
            balance=Money(Decimal(10_000), "USD"),
            equity=Money(Decimal(10_000), "USD"),
            margin_used=Money(Decimal(0), "USD"),
            margin_available=Money(Decimal(10_000), "USD"),
            as_of=NOW,
            open_position_count=0,
        )

    async def submit(self, order: Any) -> Any:
        from apex.domain.order import OrderAck
        from apex.domain.types import OrderStatus

        self.submitted.append(order)
        return OrderAck(
            broker_order_id="1",
            client_order_id=order.client_order_id,
            status=OrderStatus.FILLED,
            submitted_at=NOW,
        )

    async def find_order(self, client_order_id: str) -> Any:
        from apex.domain.order import OrderState
        from apex.domain.types import OrderStatus

        self.looked_up.append(client_order_id)
        return OrderState(
            broker_order_id="1",
            client_order_id=client_order_id,
            status=OrderStatus.FILLED,
            filled_quantity=Decimal(1000),
            average_price=None,
        )

    async def quantity_grid(self, instrument: Any) -> Any:
        """0.01-lot steps of a 100,000 contract, as MT5 reports for EURUSDm.

        Deliberately not the registry's one unit: the smoke test must ask the
        broker, and a version that read the instrument instead would submit an
        order this venue rounds to zero lots.
        """
        from apex.ports.broker import QuantityGrid

        return QuantityGrid(minimum=Decimal(1000), step=Decimal(1000), maximum=Decimal(20_000_000))

    async def positions(self) -> list[Any]:
        return []

    async def close_position(self, position_id: str) -> Any:
        self.closed.append(position_id)
        return None


class FakeData:
    async def recent(self, instrument: Any, timeframe: Any, count: int) -> Any:
        from apex.domain.bar import Bar, BarSeries

        bars = [
            Bar(
                timestamp=NOW,
                timeframe=timeframe,
                open=Decimal("1.15"),
                high=Decimal("1.16"),
                low=Decimal("1.14"),
                close=Decimal("1.155"),
                volume=Decimal(100),
            )
        ]
        return BarSeries(instrument.symbol, timeframe, bars)

    async def quote(self, instrument: Any) -> Any:
        from apex.domain.bar import Quote

        return Quote(
            instrument.symbol, bid=Decimal("1.15"), ask=Decimal("1.1502"), timestamp=NOW
        )


class FakeEngine:
    def __init__(self, broker: FakeBroker) -> None:
        from apex.domain.instrument import default_registry

        self.broker = broker
        self.data = FakeData()

        class Config:
            instruments = (default_registry().get("EUR_USD"),)

        self.config = Config()


class TestSmokeTestBehaviour:
    def _patch(self, monkeypatch: pytest.MonkeyPatch, mode: TradingMode) -> FakeBroker:
        from apex import cli
        from apex.application import factory

        broker = FakeBroker()
        monkeypatch.setattr(cli, "load", lambda _: make_app(mode))
        monkeypatch.setattr(
            factory, "build_engine", lambda *a, **k: FakeEngine(broker)
        )
        return broker

    async def test_without_the_flag_nothing_reaches_the_order_book(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The default has to be safe: this command is run for the first time
        against an account nobody has connected to before."""
        from apex import cli

        broker = self._patch(monkeypatch, TradingMode.DEMO)

        assert await cli.cmd_smoke_test(args(place_order=False)) == 0
        assert broker.submitted == []
        assert broker.looked_up == []

    async def test_with_the_flag_it_submits_looks_up_and_closes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The lookup is the point of the exercise. MT5 has no client-order-id
        field, so the id travels in a comment and the lookup is a scan — if that
        misses, every retry path in the system is a duplicate-order path."""
        from apex import cli

        broker = self._patch(monkeypatch, TradingMode.DEMO)

        assert await cli.cmd_smoke_test(args(place_order=True)) == 0
        assert len(broker.submitted) == 1
        # Looked up by the id it was submitted with, not by the broker's.
        assert broker.looked_up == [broker.submitted[0].client_order_id]

    async def test_the_order_is_the_smallest_the_venue_allows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """What is being tested is submission, lookup and closing. A larger
        order tests the same three things and risks a worse fill.

        The floor comes from the broker, not the registry. The registry states
        one unit for EUR_USD — true where a venue deals in units, and rounded to
        zero lots at one dealing in 0.01 lots of a 100,000 contract, which is
        how this test first failed against a real MT5 account."""
        from apex import cli
        from apex.domain.instrument import default_registry

        broker = self._patch(monkeypatch, TradingMode.DEMO)

        await cli.cmd_smoke_test(args(place_order=True))

        instrument = default_registry().get("EUR_USD")
        assert broker.submitted[0].quantity == (await broker.quantity_grid(instrument)).minimum
        assert broker.submitted[0].quantity > instrument.min_quantity
