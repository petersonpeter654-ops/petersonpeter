"""Building engines from configuration.

The one place that knows which concrete adapter goes with which config value.
Everything else in this system holds ports, which is what has let it be built
and tested without a broker existing — but something, once, has to decide that
``kind: oanda`` means :class:`~apex.adapters.brokers.oanda.OandaBroker`.

Two rules hold here:

**Nothing is guessed.** An unknown broker kind, an unknown calendar id, an
unknown strategy id, a missing credential — each raises with the name of what is
missing. The alternative is an engine that starts, looks healthy, and trades
against a default nobody chose.

**Paper mode cannot reach a real broker.** ``mode: paper`` substitutes the
simulated broker regardless of what the engine's broker section says. That is
belt and braces over the config validator, and it is the check that matters:
the failure mode of getting it wrong is unbounded and one-directional.

**Which endpoint follows from the mode alone.** ``demo`` targets the venue's
practice environment, ``live`` its real one. No engine can opt out, because the
per-engine flag that used to allow it was a second source of truth for a fact
that has exactly one answer per run.
"""

from __future__ import annotations

from decimal import Decimal

from apex.adapters.brokers.simulated import SimulatedBroker
from apex.adapters.calendars import CryptoCalendar, EquityCalendar, ForexCalendar
from apex.adapters.data.stored import StoredData
from apex.adapters.events import NoEvents, StaticEventSource
from apex.adapters.rates import FixedRates
from apex.application.engine import Engine
from apex.application.engine import EngineConfig as CycleConfig
from apex.application.filters import EventFilter
from apex.application.trade_manager import ManagementPolicy, TradeManager
from apex.config.schema import (
    AppConfig,
    BrokerKind,
    EngineConfig,
    EngineKind,
    TradingMode,
)
from apex.config.secrets import resolve_broker_credentials
from apex.domain.instrument import Instrument, InstrumentRegistry, default_registry, equity
from apex.domain.money import Money
from apex.domain.risk import RiskLimits, RiskManager
from apex.domain.strategies import (
    Breakout,
    CandleRangeTheory,
    ChartPatterns,
    DonchianBreakout,
    MeanReversion,
    PurePriceAction,
    RegimeTrend,
    Rsi2Pullback,
    SmartMoneyReversal,
    Strategy,
    TimeSeriesMomentum,
    TrendPullback,
)
from apex.errors import ConfigError
from apex.infra.logging import get_logger
from apex.ports.broker import BrokerPort
from apex.ports.calendar import CalendarPort
from apex.ports.clock import Clock
from apex.ports.market_data import MarketDataPort
from apex.storage.database import Database

__all__ = ["build_engine", "build_engines"]

log = get_logger(__name__)

# Keyed by each strategy's own ``name``, so the id in a config file, the id in
# a stored signal row and the id in a backtest report are one string.
#
# The five below the line are research strategies. Registering them makes them
# *buildable*; nothing here enables one. An engine constructs only the ids its
# config lists, so a strategy absent from every engine's `strategies:` block is
# never instantiated. They were previously reachable only from the backtest
# CLI, which meant a measurement taken on one could not be acted on without a
# code change — the measurement and the thing measured were in different
# programs.
STRATEGIES: dict[str, type] = {
    "trend_pullback": TrendPullback,
    "breakout": Breakout,
    "regime_trend": RegimeTrend,
    # Daily-timeframe rules from the trend-following literature rather than
    # this book. The engine fetches each declared timeframe from the venue
    # directly, so these need no resampling — but note they are the first
    # strategies here whose warmup is counted in DAYS.
    "tsmom": TimeSeriesMomentum,
    "donchian": DonchianBreakout,
    "mean_reversion": MeanReversion,
    # ── research; measured, not enabled ──────────────────────────────────
    "smc_reversal": SmartMoneyReversal,
    "pure_price_action": PurePriceAction,
    "crt": CandleRangeTheory,
    "chart_patterns": ChartPatterns,
    "rsi2_pullback": Rsi2Pullback,
}

CALENDARS: dict[str, type] = {
    "fx": ForexCalendar,
    "forex": ForexCalendar,
    "nyse": EquityCalendar,
    "us_equity": EquityCalendar,
    "crypto": CryptoCalendar,
}


def build_engines(
    config: AppConfig,
    *,
    database: Database,
    clock: Clock,
    registry: InstrumentRegistry | None = None,
) -> dict[str, Engine]:
    """Construct every enabled engine.

    Disabled engines are skipped rather than built and left idle: an engine
    object that exists but never runs still holds a broker connection, and a
    connection nobody is watching is a connection nobody notices dropping.
    """
    known = registry or default_registry()
    engines: dict[str, Engine] = {}
    for name, engine_config in config.engines.items():
        if not engine_config.enabled:
            log.info("engine_disabled", engine=name)
            continue
        engines[name] = build_engine(
            name,
            engine_config,
            config=config,
            database=database,
            clock=clock,
            registry=known,
        )
    return engines


def build_engine(
    name: str,
    engine_config: EngineConfig,
    *,
    config: AppConfig,
    database: Database,
    clock: Clock,
    registry: InstrumentRegistry,
) -> Engine:
    """Construct one engine and everything it holds."""
    instruments = _instruments(engine_config, registry)
    broker = _broker(
        engine_config,
        config=config,
        clock=clock,
        registry=registry,
        instruments=instruments,
    )
    data = _market_data(
        engine_config,
        config=config,
        database=database,
        clock=clock,
        broker=broker,
    )

    return Engine(
        CycleConfig(
            name=name,
            instruments=instruments,
            # The SAME registry the instruments were resolved against, not a
            # fresh default. The runner reconciles through `config.registry`,
            # and a default one has never heard of an equity — so a stocks
            # engine holding JPM failed to start on a position it had opened
            # itself, with `unknown instrument JPM` from a registry that was
            # never told about it.
            registry=registry,
            account_currency="USD",
            history_bars=_history_bars(engine_config),
            # Either the whole process is on paper, or this one engine is.
            dry_run=engine_config.dry_run
            or (
                config.mode is TradingMode.PAPER
                and engine_config.broker.kind is not BrokerKind.SIMULATED
            ),
        ),
        broker=broker,
        data=data,
        calendar=_calendar(engine_config),
        clock=clock,
        rates=FixedRates(),
        risk=RiskManager(_limits(engine_config)),
        strategies=_strategies(engine_config),
        trade_manager=TradeManager(ManagementPolicy()),
        event_filter=_event_filter(engine_config),
    )


# ── Pieces ──────────────────────────────────────────────────────────────────


def _instruments(
    engine_config: EngineConfig, registry: InstrumentRegistry
) -> tuple[Instrument, ...]:
    """Resolve the configured universe against known contracts.

    Raises:
        ConfigError: naming every unknown symbol at once. Failing on the first
            means fixing them one restart at a time.
    """
    resolved: list[Instrument] = []
    unknown: list[str] = []
    for symbol in engine_config.instruments:
        instrument = registry.find(symbol)
        if instrument is None and engine_config.kind is EngineKind.STOCKS:
            # Equities are absent from the registry by design — the universe
            # changes with listings, so the screener discovers them rather than
            # anyone enumerating them. A placeholder is safe HERE and only here,
            # because `adopt_venue_quantities` replaces the volume grid with the
            # venue's own before the first cycle: nothing is sized on a guessed
            # contract. Every other engine still fails loudly.
            instrument = equity(symbol)
            registry.register(instrument)
        if instrument is None:
            unknown.append(symbol)
        else:
            resolved.append(instrument)
    if unknown:
        raise ConfigError(
            f"{engine_config.kind} engine names instruments the registry does not "
            f"know: {sorted(unknown)}. Add them to the registry rather than "
            "letting the adapter guess a contract specification."
        )
    if not resolved and engine_config.kind is not EngineKind.STOCKS:
        raise ConfigError(
            f"{engine_config.kind} engine resolved no instruments; it would run a "
            "loop that can never produce a signal"
        )
    return tuple(resolved)


def _broker(
    engine_config: EngineConfig,
    *,
    config: AppConfig,
    clock: Clock,
    registry: InstrumentRegistry,
    instruments: tuple[Instrument, ...] = (),
) -> BrokerPort:
    """Build the broker: simulated in paper mode, the real thing otherwise.

    The substitution is deliberate and unconditional. ``mode: paper`` with
    ``kind: oanda`` is not a contradiction to be resolved — it is how one config
    file serves both a dry run and a demo run without an engine block changing.
    Paper always wins, because the safe reading of an ambiguity is the one that
    cannot lose money.

    In demo and live mode the configured adapter is built for real. The only
    difference between them is which endpoint it points at, and that comes from
    the mode rather than from anything an engine can set.
    """
    kind = engine_config.broker.kind

    if config.mode is TradingMode.PAPER or kind is BrokerKind.SIMULATED:
        if kind is not BrokerKind.SIMULATED:
            log.warning(
                "paper_mode_substituting_simulated_broker",
                configured=str(kind),
                reason="mode is paper; a real broker will not be contacted",
            )
        return SimulatedBroker(
            registry,
            clock,
            starting_balance=Money(Decimal(100_000), "USD"),
        )

    # The single fact every adapter needs, derived once. `demo` is the venue's
    # practice environment; `live` is the funded one.
    practice = not config.mode.is_funded
    credentials = resolve_broker_credentials(kind, engine_config.broker.credentials_ref)

    if kind is BrokerKind.OANDA:
        from apex.adapters.brokers.oanda import OandaBroker

        return OandaBroker(
            account_id=credentials.account_id or "",
            access_token=(credentials.api_key.reveal() if credentials.api_key else ""),
            registry=registry,
            clock=clock,
            practice=practice,
        )
    if kind is BrokerKind.ALPACA:
        from apex.adapters.brokers.alpaca import AlpacaBroker

        return AlpacaBroker(
            api_key=(credentials.api_key.reveal() if credentials.api_key else ""),
            api_secret=(credentials.api_secret.reveal() if credentials.api_secret else ""),
            registry=registry,
            clock=clock,
            paper=practice,
        )
    if kind is BrokerKind.MT5:
        from apex.adapters.brokers.mt5 import Mt5Broker
        from apex.adapters.brokers.mt5_bridge import BridgeAddress

        bridge_config = engine_config.broker.bridge
        return Mt5Broker(
            login=int(credentials.login or 0),
            password=(credentials.api_secret.reveal() if credentials.api_secret else ""),
            server=credentials.server or "",
            registry=registry,
            clock=clock,
            # Only the engine's own universe. Resolving the whole registry would
            # refuse to start a majors-only engine because the account has no
            # silver.
            symbols=[instrument.symbol for instrument in instruments],
            symbol_suffix=engine_config.broker.symbol_suffix,
            symbol_overrides=engine_config.broker.symbol_overrides,
            # A transport choice, not a venue choice: the bridge reaches a
            # terminal under Wine from a Linux host. Absent on Windows.
            bridge=(
                BridgeAddress(host=bridge_config.host, port=bridge_config.port)
                if bridge_config is not None
                else None
            ),
            # MT5 has no practice endpoint to point at — demo and live differ
            # only by which server the credentials name. So the mode is passed
            # as an expectation and checked against what the account reports,
            # which is the one authoritative answer available.
            expect_demo_account=practice,
        )
    raise ConfigError(f"no broker adapter is registered for {kind!r}")


def _market_data(
    engine_config: EngineConfig,
    *,
    config: AppConfig,
    database: Database,
    clock: Clock,
    broker: BrokerPort,
) -> MarketDataPort:
    """Choose the data feed.

    A real broker doubles as its own feed, which keeps candles and fills coming
    from one source — two sources disagree about where a bar closed, and the
    disagreement surfaces as a stop that looks like it should have been hit.
    Paper mode reads stored bars, so a paper run is reproducible.
    """
    if config.mode is TradingMode.PAPER or engine_config.broker.kind is BrokerKind.SIMULATED:
        return StoredData(database, clock)
    if hasattr(broker, "recent"):
        return broker  # type: ignore[return-value]
    raise ConfigError(
        f"{engine_config.broker.kind} broker provides no market data and no "
        "separate feed is configured"
    )


def _calendar(engine_config: EngineConfig) -> CalendarPort:
    calendar = CALENDARS.get(engine_config.calendar.strip().lower())
    if calendar is None:
        raise ConfigError(
            f"unknown calendar {engine_config.calendar!r}. Known: "
            f"{sorted(CALENDARS)}. Defaulting to an always-open calendar would "
            "send orders into a closed venue."
        )
    result: CalendarPort = calendar()
    return result


def _strategies(engine_config: EngineConfig) -> list[Strategy]:
    """Instantiate the enabled strategies.

    An unknown id raises. A typo that silently produced no strategy would give
    an engine that runs forever and never proposes anything, which looks
    identical to a quiet market.
    """
    built: list[Strategy] = []
    for entry in engine_config.strategies:
        if not entry.enabled:
            continue
        factory = STRATEGIES.get(entry.id)
        if factory is None:
            raise ConfigError(
                f"unknown strategy {entry.id!r}. Known: {sorted(STRATEGIES)}."
            )
        built.append(factory())
    if not built:
        raise ConfigError(
            f"{engine_config.kind} engine has no enabled strategy; it would run a "
            "loop that can never produce a signal"
        )
    return built


PERCENT = Decimal(100)
"""Config states risk in percent; the domain works in fractions.

The single most dangerous conversion in this file. ``risk_per_trade_pct: 0.5``
means half a percent, and handing 0.5 straight to
:class:`~apex.domain.risk.RiskLimits` would risk *fifty* percent of the account
on every trade — a hundredfold error that produces valid orders the broker
accepts without comment. It is done in one place, named, and tested.
"""


def _limits(engine_config: EngineConfig) -> RiskLimits:
    """Map the risk section onto domain limits.

    Field by field rather than by unpacking, so a rename on either side fails
    here at startup instead of silently leaving a default in force.

    Two config fields deliberately do **not** map. ``max_total_exposure_pct``
    measures risk as a share of equity, while
    :attr:`~apex.domain.risk.RiskLimits.max_total_exposure` is a *notional*
    multiple of it — 5% and 5x differ by a factor of a hundred, in the direction
    that permits more. They are left at their domain defaults rather than
    translated by guesswork, and the same goes for the correlation settings,
    which the domain expresses as a currency-concentration count instead.
    """
    risk = engine_config.risk
    return RiskLimits(
        risk_per_trade=risk.risk_per_trade_pct / PERCENT,
        max_daily_loss=risk.max_daily_drawdown_pct / PERCENT,
        max_drawdown=risk.max_weekly_drawdown_pct / PERCENT,
        max_open_positions=risk.max_concurrent_positions,
        max_positions_per_symbol=risk.max_positions_per_instrument,
        max_positions_per_currency=risk.max_positions_per_currency,
        max_positions_per_strategy=risk.max_positions_per_strategy,
        minimum_lot_risk_cap=(
            None
            if risk.minimum_lot_risk_cap_pct is None
            else risk.minimum_lot_risk_cap_pct / PERCENT
        ),
        max_consecutive_losses=risk.consecutive_loss_trigger,
        min_reward_risk=risk.min_reward_risk,
        min_score=risk.min_score,
        target_exposure=risk.target_exposure,
    )


def _event_filter(engine_config: EngineConfig) -> EventFilter:
    """Crypto has no economic calendar; everything else gets an empty one.

    Empty rather than absent, and named rather than ``None``: a system wired
    with no filter looks identical whether that was a decision or an oversight.
    A real calendar is loaded into the source; the wiring does not change.
    """
    if engine_config.kind is EngineKind.CRYPTO:
        return EventFilter(NoEvents())
    return EventFilter(StaticEventSource())


def _history_bars(engine_config: EngineConfig) -> int:
    """Enough history for the hungriest strategy, plus headroom.

    Taken from the strategies rather than configured, because getting it wrong
    is invisible: a recursive indicator computed over too little history returns
    a number rather than an error, and that number differs from the one the
    backtest saw.
    """
    warmups: list[int] = [
        int(STRATEGIES[entry.id]().warmup_bars)
        for entry in engine_config.strategies
        if entry.enabled and entry.id in STRATEGIES
    ]
    return max([*warmups, 200]) + 100
