"""Tests for building engines from configuration.

Mostly about one decision: which broker a mode gets. That decision is worth its
own file because it is the only place in the system where a configuration
mistake reaches a funded account, and because it is invisible — the engine that
results looks identical either way, and only the fills differ.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from apex.adapters.brokers.simulated import SimulatedBroker
from apex.application.factory import build_engine, build_engines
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
from apex.domain.instrument import default_registry
from apex.errors import ConfigError, ConfigNotFoundError
from apex.infra.clock import LiveClock
from apex.storage.database import Database

REGISTRY = default_registry()


def make_engine(**overrides: Any) -> EngineConfig:
    base: dict[str, Any] = {
        "kind": EngineKind.FOREX,
        "enabled": True,
        "broker": BrokerConfig(kind=BrokerKind.SIMULATED, credentials_ref="SIM"),
        "calendar": "fx",
        "instruments": ("EUR_USD",),
        "strategies": (StrategyConfig(id="trend_pullback"),),
        "risk": RiskConfig(
            risk_per_trade_pct=Decimal("0.5"),
            max_risk_per_trade_pct=Decimal("1.0"),
            max_daily_drawdown_pct=Decimal("3.0"),
            max_weekly_drawdown_pct=Decimal("6.0"),
            max_total_exposure_pct=Decimal("2.0"),
        ),
    }
    return EngineConfig(**{**base, **overrides})


def make_app(**overrides: Any) -> AppConfig:
    base: dict[str, Any] = {
        "environment": Environment.DEV,
        "mode": TradingMode.PAPER,
        "engines": {"forex": make_engine()},
    }
    return AppConfig(**{**base, **overrides})


def build(config: AppConfig, name: str = "forex") -> Any:
    return build_engine(
        name,
        config.engines[name],
        config=config,
        database=Database("sqlite+aiosqlite:///:memory:"),
        clock=LiveClock(),
        registry=REGISTRY,
    )


class TestTheModeDecidesTheBroker:
    def test_paper_mode_builds_the_simulator(self) -> None:
        engine = build(make_app())
        assert isinstance(engine.broker, SimulatedBroker)

    def test_paper_mode_substitutes_even_when_a_real_broker_is_named(self) -> None:
        """Belt and braces over the validator, and the check that matters: the
        cost of getting this wrong is unbounded and one-directional."""
        config = make_app(
            engines={
                "forex": make_engine(
                    broker=BrokerConfig(
                        kind=BrokerKind.OANDA, credentials_ref="OANDA_LIVE"
                    )
                )
            }
        )
        engine = build(config)
        assert isinstance(engine.broker, SimulatedBroker)

    def test_paper_mode_needs_no_credentials(self) -> None:
        """A dry run must work on a laptop with an empty environment, or nobody
        will run one."""
        config = make_app(
            engines={
                "forex": make_engine(
                    broker=BrokerConfig(
                        kind=BrokerKind.OANDA, credentials_ref="ABSENT_ENTIRELY"
                    )
                )
            }
        )
        assert build(config) is not None

    def test_demo_mode_builds_the_real_adapter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The point of the whole three-mode change: reaching a broker's demo
        account no longer requires declaring the run live."""
        monkeypatch.setenv("APEX_OANDA_PRACTICE_API_KEY", "never-logged")
        monkeypatch.setenv("APEX_OANDA_PRACTICE_ACCOUNT_ID", "101-001-0000000-001")
        config = make_app(
            mode=TradingMode.DEMO,
            engines={
                "forex": make_engine(
                    broker=BrokerConfig(
                        kind=BrokerKind.OANDA, credentials_ref="OANDA_PRACTICE"
                    )
                )
            },
        )
        engine = build(config)
        assert not isinstance(engine.broker, SimulatedBroker)
        assert engine.broker.practice is True

    def test_live_mode_points_at_the_funded_endpoint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_OANDA_LIVE_API_KEY", "never-logged")
        monkeypatch.setenv("APEX_OANDA_LIVE_ACCOUNT_ID", "001-001-0000000-001")
        config = make_app(
            mode=TradingMode.LIVE,
            engines={
                "forex": make_engine(
                    broker=BrokerConfig(kind=BrokerKind.OANDA, credentials_ref="OANDA_LIVE")
                )
            },
        )
        engine = build(config)
        assert engine.broker.practice is False

    def test_a_venue_mode_without_credentials_refuses_to_start(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rather than starting and failing on the first order, by which time the
        engine has been reported healthy for however long."""
        monkeypatch.delenv("APEX_OANDA_PRACTICE_API_KEY", raising=False)
        config = make_app(
            mode=TradingMode.DEMO,
            engines={
                "forex": make_engine(
                    broker=BrokerConfig(
                        kind=BrokerKind.OANDA, credentials_ref="OANDA_PRACTICE"
                    )
                )
            },
        )
        with pytest.raises(ConfigNotFoundError, match="APEX_OANDA_PRACTICE_API_KEY"):
            build(config)


class TestDryRun:
    def test_a_substituted_broker_runs_dry(self) -> None:
        """The config asked for OANDA and got the simulator. Submitting into that
        would record fills nobody asked for against a venue that never saw them."""
        config = make_app(
            engines={
                "forex": make_engine(
                    broker=BrokerConfig(kind=BrokerKind.OANDA, credentials_ref="X_REF")
                )
            }
        )
        assert build(config).config.dry_run is True

    def test_an_explicitly_simulated_engine_does_not(self) -> None:
        """Someone who asked for the simulator wants it to fill."""
        assert build(make_app()).config.dry_run is False

    def test_demo_mode_submits_for_real(self) -> None:
        """A demo run that submitted nothing would be a paper run with extra
        steps, and would never surface a rejection."""
        import os

        os.environ.setdefault("APEX_OANDA_PRACTICE_API_KEY", "never-logged")
        os.environ.setdefault("APEX_OANDA_PRACTICE_ACCOUNT_ID", "101-001-0000000-001")
        config = make_app(
            mode=TradingMode.DEMO,
            engines={
                "forex": make_engine(
                    broker=BrokerConfig(
                        kind=BrokerKind.OANDA, credentials_ref="OANDA_PRACTICE"
                    )
                )
            },
        )
        assert build(config).config.dry_run is False


class TestRefusals:
    def test_an_unknown_instrument_names_itself(self) -> None:
        config = make_app(engines={"forex": make_engine(instruments=("EUR_ZZZ",))})
        with pytest.raises(ConfigError, match="EUR_ZZZ"):
            build(config)

    def test_an_unknown_strategy_names_the_known_ones(self) -> None:
        config = make_app(
            engines={"forex": make_engine(strategies=(StrategyConfig(id="magic"),))}
        )
        with pytest.raises(ConfigError, match="magic"):
            build(config)

    def test_an_engine_with_no_enabled_strategy_refuses(self) -> None:
        """It would run a loop that can never produce a signal, and look healthy
        doing it.

        The schema stops this for *enabled* engines, so the case reaching the
        factory is a disabled one being built explicitly. The guard is kept
        because the factory is the last thing standing between a config and a
        running loop, and it should not depend on a validator elsewhere having
        already run."""
        config = make_app(
            engines={
                "forex": make_engine(
                    enabled=False,
                    strategies=(StrategyConfig(id="trend_pullback", enabled=False),),
                )
            }
        )
        with pytest.raises(ConfigError, match="no enabled strategy"):
            build(config)


class TestRiskConversion:
    def test_percent_becomes_a_fraction(self) -> None:
        """The hundredfold error: 0.5 means half a percent, and handing it
        straight to the risk manager risks fifty percent of the account on every
        trade — producing valid orders the broker accepts without comment."""
        engine = build(make_app())
        assert engine.risk.limits.risk_per_trade == Decimal("0.005")


class TestBuildingSeveralEngines:
    def test_disabled_engines_are_skipped_entirely(self) -> None:
        """A built-but-idle engine still holds a broker connection, and a
        connection nobody watches is one nobody notices dropping."""
        config = make_app(engines={"forex": make_engine(enabled=False)})
        assert build_engines(
            config,
            database=Database("sqlite+aiosqlite:///:memory:"),
            clock=LiveClock(),
            registry=REGISTRY,
        ) == {}
