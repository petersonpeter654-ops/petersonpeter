"""Tests for configuration schema, validators and loading.

The validators here encode safety invariants. Each test names the failure it
prevents, because a validator whose purpose has been forgotten is a validator
someone will eventually delete for being inconvenient.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from apex.config.loader import load_config
from apex.config.schema import (
    AppConfig,
    BridgeConfig,
    BrokerConfig,
    BrokerKind,
    EngineConfig,
    EngineKind,
    Environment,
    RiskConfig,
    StrategyConfig,
    TradingMode,
)
from apex.errors import ConfigNotFoundError, ConfigValidationError


def make_risk(**overrides: Any) -> RiskConfig:
    base: dict[str, Any] = {
        "risk_per_trade_pct": Decimal("0.5"),
        "max_risk_per_trade_pct": Decimal("1.0"),
        "max_daily_drawdown_pct": Decimal("3.0"),
        "max_weekly_drawdown_pct": Decimal("6.0"),
        "max_total_exposure_pct": Decimal("2.0"),
    }
    return RiskConfig(**{**base, **overrides})


def make_engine(**overrides: Any) -> EngineConfig:
    base: dict[str, Any] = {
        "kind": EngineKind.FOREX,
        "enabled": False,
        "broker": BrokerConfig(kind=BrokerKind.SIMULATED, credentials_ref="SIM"),
        "calendar": "fx",
        "instruments": ("EUR_USD",),
        "risk": make_risk(),
    }
    return EngineConfig(**{**base, **overrides})


def make_app(**overrides: Any) -> AppConfig:
    base: dict[str, Any] = {
        "environment": Environment.DEV,
        "mode": TradingMode.PAPER,
        "engines": {"forex": make_engine()},
    }
    return AppConfig(**{**base, **overrides})


class TestStrictness:
    def test_unknown_key_is_rejected(self) -> None:
        """A typo'd key must fail, not silently leave the default in force.

        `max_daily_drawdown` instead of `max_daily_drawdown_pct` would otherwise
        leave the operator believing they set a limit they did not set.
        """
        with pytest.raises(ValidationError, match="max_daily_drawdown"):
            RiskConfig(max_daily_drawdown=Decimal("3.0"))  # type: ignore[call-arg]

    def test_config_is_immutable(self) -> None:
        """Nothing writes to configuration at runtime."""
        risk = make_risk()
        with pytest.raises(ValidationError):
            risk.risk_per_trade_pct = Decimal("99")  # type: ignore[misc]


class TestRiskInvariants:
    def test_weekly_drawdown_must_exceed_daily(self) -> None:
        """Otherwise the weekly breaker can never fire and is dead config."""
        with pytest.raises(ValidationError, match="must exceed"):
            make_risk(
                max_daily_drawdown_pct=Decimal("5.0"),
                max_weekly_drawdown_pct=Decimal("5.0"),
            )

    def test_risk_ceiling_must_not_undercut_base_risk(self) -> None:
        """A ceiling below the base figure rejects every ordinary trade."""
        with pytest.raises(ValidationError, match="below"):
            make_risk(
                risk_per_trade_pct=Decimal("1.0"),
                max_risk_per_trade_pct=Decimal("0.5"),
            )

    def test_total_exposure_must_fit_one_trade(self) -> None:
        """Otherwise no position could ever open."""
        with pytest.raises(ValidationError, match="no trade"):
            make_risk(
                max_risk_per_trade_pct=Decimal("2.0"),
                max_total_exposure_pct=Decimal("1.0"),
            )

    def test_zero_risk_per_trade_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            make_risk(risk_per_trade_pct=Decimal("0"))

    def test_risk_above_one_hundred_percent_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            make_risk(risk_per_trade_pct=Decimal("150"))


class TestEngineInvariants:
    def test_forex_engine_requires_explicit_instruments(self) -> None:
        """Only the stocks engine may derive a universe from a screener."""
        with pytest.raises(ValidationError, match="explicit instruments"):
            make_engine(kind=EngineKind.FOREX, instruments=())

    def test_stocks_engine_may_omit_instruments(self) -> None:
        engine = make_engine(kind=EngineKind.STOCKS, calendar="nyse", instruments=())
        assert engine.instruments == ()

    def test_enabled_engine_needs_an_enabled_strategy(self) -> None:
        """An enabled engine with no strategy runs a loop that cannot signal."""
        with pytest.raises(ValidationError, match="no enabled strategy"):
            make_engine(enabled=True, strategies=())

    def test_enabled_engine_with_only_disabled_strategies_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="no enabled strategy"):
            make_engine(
                enabled=True,
                strategies=(StrategyConfig(id="trend_follow", enabled=False),),
            )

    def test_strategy_id_must_be_snake_case(self) -> None:
        with pytest.raises(ValidationError):
            StrategyConfig(id="TrendFollow")


class TestBrokerConfig:
    def test_credentials_ref_must_be_upper_snake(self) -> None:
        with pytest.raises(ValidationError):
            BrokerConfig(kind=BrokerKind.OANDA, credentials_ref="oanda-practice")

    def test_backoff_ceiling_must_not_undercut_floor(self) -> None:
        with pytest.raises(ValidationError, match="below"):
            BrokerConfig(
                kind=BrokerKind.OANDA,
                credentials_ref="OANDA_PRACTICE",
                backoff_initial_seconds=10.0,
                backoff_max_seconds=5.0,
            )

    def test_mt5_may_name_a_wine_bridge(self) -> None:
        """The Linux transport: the vendor package is Windows-only, so a terminal
        under Wine is reached over a socket instead."""
        broker = BrokerConfig(
            kind=BrokerKind.MT5,
            credentials_ref="EXNESS_DEMO",
            bridge=BridgeConfig(port=18814),
        )
        assert broker.bridge is not None
        assert (broker.bridge.host, broker.bridge.port) == ("localhost", 18814)

    def test_a_bridge_on_a_broker_that_has_no_terminal_is_refused(self) -> None:
        """Every other adapter speaks HTTP to a documented endpoint. Accepting
        the key silently would leave an operator believing a transport had been
        chosen when nothing read it."""
        with pytest.raises(ValidationError, match="no terminal to bridge to"):
            BrokerConfig(
                kind=BrokerKind.OANDA,
                credentials_ref="OANDA_PRACTICE",
                bridge=BridgeConfig(port=18814),
            )

    def test_a_bridge_port_outside_the_range_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            BridgeConfig(port=0)


class TestTradingModes:
    """Three modes, because there are two independent questions.

    Does the run reach a venue, and is the account funded. A single flag could
    only answer one, and the answer it gave made demo trading unrepresentable:
    the only way to reach a broker's demo account was to declare the run live.
    """

    def test_paper_reaches_nothing(self) -> None:
        assert not TradingMode.PAPER.reaches_a_venue
        assert not TradingMode.PAPER.is_funded

    def test_demo_reaches_a_venue_without_real_money(self) -> None:
        """The mode that did not exist, and the reason for the change."""
        assert TradingMode.DEMO.reaches_a_venue
        assert not TradingMode.DEMO.is_funded

    def test_only_live_is_funded(self) -> None:
        assert TradingMode.LIVE.reaches_a_venue
        assert TradingMode.LIVE.is_funded

    def test_there_is_no_per_engine_endpoint_override(self) -> None:
        """The old `practice` flag was a second source of truth for a fact with
        one answer per run, and the disagreement it permitted was a dashboard
        reporting paper while a funded account traded."""
        with pytest.raises(ValidationError):
            BrokerConfig(
                kind=BrokerKind.OANDA,
                credentials_ref="OANDA_LIVE",
                practice=False,  # type: ignore[call-arg]
            )

    def test_a_demo_run_may_name_a_real_broker(self) -> None:
        """What the old schema could not express at all."""
        engine = make_engine(
            enabled=True,
            strategies=(StrategyConfig(id="s1"),),
            broker=BrokerConfig(kind=BrokerKind.OANDA, credentials_ref="OANDA_PRACTICE"),
        )
        assert make_app(mode=TradingMode.DEMO, engines={"forex": engine})

    def test_a_venue_mode_rejects_the_simulated_broker(self) -> None:
        """Invented fills would land in the same trades table as real ones and be
        indistinguishable afterwards."""
        engine = make_engine(
            enabled=True,
            strategies=(StrategyConfig(id="s1"),),
            broker=BrokerConfig(kind=BrokerKind.SIMULATED, credentials_ref="SIM"),
        )
        with pytest.raises(ValidationError, match="simulated broker"):
            make_app(mode=TradingMode.DEMO, engines={"forex": engine})

    def test_paper_mode_may_name_a_real_broker(self) -> None:
        """Deliberate: it is how one config file serves a dry run and a demo run
        without an engine block changing. The factory substitutes."""
        engine = make_engine(
            enabled=True,
            strategies=(StrategyConfig(id="s1"),),
            broker=BrokerConfig(kind=BrokerKind.OANDA, credentials_ref="OANDA_LIVE"),
        )
        assert make_app(mode=TradingMode.PAPER, engines={"forex": engine})

    def test_disabled_engines_are_not_checked(self) -> None:
        """A disabled engine never connects."""
        engine = make_engine(
            enabled=False,
            broker=BrokerConfig(kind=BrokerKind.SIMULATED, credentials_ref="SIM"),
        )
        assert make_app(mode=TradingMode.LIVE, engines={"forex": engine})


class TestEngineKeyRouting:
    def test_key_must_match_kind(self) -> None:
        """The key routes commands and state; disagreement misroutes both."""
        with pytest.raises(ValidationError, match="does not match its kind"):
            make_app(engines={"stocks": make_engine(kind=EngineKind.FOREX)})


class TestProductionHardening:
    def test_wildcard_cors_rejected_in_production(self) -> None:
        """These endpoints start and stop live trading."""
        with pytest.raises(ValidationError, match=r"cors_origins contains"):
            make_app(
                environment=Environment.PROD,
                web={"cors_origins": ("*",)},
            )

    def test_wildcard_cors_allowed_in_dev(self) -> None:
        assert make_app(environment=Environment.DEV, web={"cors_origins": ("*",)})

    def test_sql_echo_rejected_in_production(self) -> None:
        """echo_sql logs bound parameters, including the database password."""
        with pytest.raises(ValidationError, match="echo_sql"):
            make_app(
                environment=Environment.PROD,
                database={"echo_sql": True},
            )

    def test_open_bind_without_cors_rejected_in_production(self) -> None:
        with pytest.raises(ValidationError, match="all interfaces"):
            make_app(
                environment=Environment.PROD,
                web={"host": "0.0.0.0", "cors_origins": ()},
            )


class TestLoader:
    def test_loads_the_shipped_config(self) -> None:
        """The committed config must always be valid — it is the reference."""
        config = load_config(Path("config/config.yaml"))
        assert config.environment is Environment.DEV
        assert config.mode is TradingMode.PAPER
        assert set(config.engines) == {"forex", "stocks", "crypto"}

    def test_missing_file_names_the_path(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigNotFoundError, match="not found"):
            load_config(tmp_path / "absent.yaml")

    def test_invalid_yaml_is_reported_clearly(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.yaml"
        path.write_text("environment: [unclosed\n", encoding="utf-8")
        with pytest.raises(ConfigValidationError, match="not valid YAML"):
            load_config(path)

    def test_empty_file_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")
        with pytest.raises(ConfigValidationError, match="empty"):
            load_config(path)

    def test_non_mapping_root_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "list.yaml"
        path.write_text("- one\n- two\n", encoding="utf-8")
        with pytest.raises(ConfigValidationError, match="mapping"):
            load_config(path)

    def test_validation_errors_name_the_field(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text(
            yaml.safe_dump({"environment": "dev", "mode": "sideways"}), encoding="utf-8"
        )
        with pytest.raises(ConfigValidationError, match="mode"):
            load_config(path)

    def test_env_override_applies(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "c.yaml"
        path.write_text(yaml.safe_dump({"environment": "dev", "mode": "paper"}), encoding="utf-8")
        monkeypatch.setenv("APEX_LOG_LEVEL", "DEBUG")
        monkeypatch.setenv("APEX_WEB_PORT", "9999")

        config = load_config(path)
        assert config.logging.level == "DEBUG"
        assert config.web.port == 9999

    def test_env_override_coerces_booleans(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "c.yaml"
        path.write_text(yaml.safe_dump({"environment": "dev", "mode": "paper"}), encoding="utf-8")
        monkeypatch.setenv("APEX_LOG_JSON", "true")
        assert load_config(path).logging.json_output is True

    def test_yaml_cannot_construct_python_objects(self, tmp_path: Path) -> None:
        """safe_load, not load: a config file is not a code execution vector."""
        path = tmp_path / "evil.yaml"
        path.write_text("!!python/object/apply:os.system ['echo pwned']\n", encoding="utf-8")
        with pytest.raises(ConfigValidationError):
            load_config(path)
