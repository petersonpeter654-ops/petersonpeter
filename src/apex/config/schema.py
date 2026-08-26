"""Configuration schema.

Configuration is *data*, validated once at startup and frozen thereafter.
Nothing in this system writes to its own configuration at runtime — which is a
deliberate constraint, not an oversight. A system that rewrites its own
parameters while trading cannot be reasoned about, cannot be reproduced from a
config file, and cannot have a backtest attributed to a known parameter set.

Two hard rules:

**Secrets never appear here.** Every field in this schema comes from YAML, which
is committed. Credentials come from the environment and are resolved separately
(see :mod:`apex.config.secrets`). A ``password`` field on a model in this file
would be a bug.

**Invariants are validators, not documentation.** "Weekly drawdown must exceed
daily" is enforced by :meth:`RiskConfig._check_drawdown_ordering`, so a config
that violates it cannot start. Writing it in a comment and hoping is how the
previous system ended up with a drawdown breaker that never fired.
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "AppConfig",
    "BridgeConfig",
    "BrokerConfig",
    "BrokerKind",
    "DatabaseConfig",
    "EngineConfig",
    "EngineKind",
    "Environment",
    "GapPolicy",
    "LoggingConfig",
    "RiskConfig",
    "StrategyConfig",
    "TradingMode",
    "WebConfig",
]

# Percentages are Decimal throughout: they multiply account equity to produce
# money, and float rounding in a position-sizing path is not acceptable.
Percent = Annotated[Decimal, Field(ge=Decimal(0), le=Decimal(100))]
PositivePercent = Annotated[Decimal, Field(gt=Decimal(0), le=Decimal(100))]


class Frozen(BaseModel):
    """Base for every config model: immutable, strict, no unknown keys.

    ``extra="forbid"`` matters more than it looks. A typo'd key in YAML —
    ``max_daily_drawdown`` where the schema says ``max_daily_drawdown_pct`` —
    would otherwise be silently ignored, leaving the default in force. The
    operator believes they set a 3% limit; the system is running on 5%.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=False)


class Environment(StrEnum):
    """Deployment environment. Gates several safety checks."""

    DEV = "dev"
    STAGING = "staging"
    PROD = "prod"


class TradingMode(StrEnum):
    """How far an order travels.

    Three modes, because there are two independent questions and a single flag
    could only answer one of them: *does this reach a venue at all*, and *is the
    account behind it funded*. Collapsing them made demo trading unrepresentable
    — the only way to reach a broker's demo account was to declare the run live,
    which is exactly the declaration that should be hard to make.

    ``paper``
        Nothing leaves the process. The simulated broker fills against stored
        bars, so a run is reproducible and costs nothing.

    ``demo``
        A real adapter against a real venue, on an unfunded account. Orders are
        genuinely submitted; the fills are the venue's, not ours. This is where
        a strategy earns the right to be considered.

    ``live``
        The same, with real money.

    There is no default anywhere in this system. ``mode`` must be stated
    explicitly in config, because the failure mode of a wrong default is
    unbounded and one-directional.
    """

    PAPER = "paper"
    DEMO = "demo"
    LIVE = "live"

    @property
    def reaches_a_venue(self) -> bool:
        """Whether a real broker adapter is constructed at all."""
        return self is not TradingMode.PAPER

    @property
    def is_funded(self) -> bool:
        """Whether the account behind the adapter holds real money.

        The one question worth asking in a conditional. Everything else about a
        mode is presentation.
        """
        return self is TradingMode.LIVE


class BrokerKind(StrEnum):
    OANDA = "oanda"
    ALPACA = "alpaca"
    MT5 = "mt5"
    SIMULATED = "simulated"


class EngineKind(StrEnum):
    FOREX = "forex"
    STOCKS = "stocks"
    CRYPTO = "crypto"
    METALS = "metals"
    """Spot metals. Their own kind rather than forex, because they are quoted
    like currency pairs and behave like neither: contract sizes differ by two
    orders of magnitude between gold and copper, and the venue's minimum ticket
    for gold is a large fraction of a small account while copper's is trivial.
    Treating them as FX hid that."""


class GapPolicy(StrEnum):
    """How an engine treats the risk of price gapping through a stop.

    Equities gap overnight and through halts; a stop loss is not a guarantee of
    the loss you will take. Forex gaps over the weekend. Crypto trades
    continuously and gaps least.

    ``IGNORE``      — size as if the stop always fills at its price.
    ``WIDEN_STOP``  — size against a stop distance inflated by a gap factor,
                      so a gapped fill still lands near the intended risk.
    ``FLAT_BY_CLOSE`` — never hold through the gap; positions close before the
                      session ends. The only policy that removes the risk
                      rather than pricing it.
    """

    IGNORE = "ignore"
    WIDEN_STOP = "widen_stop"
    FLAT_BY_CLOSE = "flat_by_close"


class LoggingConfig(Frozen):
    level: str = "INFO"
    json_output: bool = False


class DatabaseConfig(Frozen):
    """Database connection settings.

    The URL itself is a secret (it carries a password) and is supplied via the
    ``APEX_DATABASE_URL`` environment variable, not here.
    """

    pool_size: int = Field(default=10, ge=1, le=100)
    max_overflow: int = Field(default=5, ge=0, le=100)
    pool_timeout_seconds: float = Field(default=30.0, gt=0)
    echo_sql: bool = False
    """Log every statement. Useful in dev, ruinous in prod — it logs bound
    parameters, which include everything the system knows."""


class WebConfig(Frozen):
    """Web control plane settings."""

    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)

    cors_origins: tuple[str, ...] = ()
    """Explicit allowed origins. A wildcard is rejected outright — see
    :meth:`AppConfig._check_production_hardening`. These endpoints start and
    stop live trading; ``*`` next to that is not acceptable at any stage."""

    registration_open: bool = True
    """Whether new accounts may self-register. Turn off once the intended users
    have accounts; an open registration form on a trading system is an invitation."""

    require_email_verification: bool = True

    access_token_ttl_minutes: int = Field(default=60, ge=5, le=1440)
    refresh_token_ttl_days: int = Field(default=30, ge=1, le=365)

    login_max_attempts: int = Field(default=5, ge=1, le=50)
    """Failed attempts before an account is locked out. Keyed on the *account*,
    not the source IP: IP-keyed lockouts are bypassed with a proxy and let an
    attacker lock a legitimate operator out of their own trading system."""

    login_lockout_minutes: int = Field(default=15, ge=1, le=1440)
    control_actions_per_minute: int = Field(default=10, ge=1, le=600)

    session_idle_timeout_minutes: int = Field(default=240, ge=5)


class RiskConfig(Frozen):
    """Risk limits for one engine.

    Every field is a *limit*, never a target. The risk manager is the sole
    consumer; no strategy or engine reads these directly, because a limit that
    two components interpret independently is a limit that will eventually be
    interpreted two different ways.
    """

    risk_per_trade_pct: PositivePercent = Decimal("0.5")
    max_risk_per_trade_pct: PositivePercent = Decimal("1.0")
    """Ceiling after any score-based or confidence-based uplift. The uplift path
    is where over-sizing bugs hide, so the ceiling is enforced separately from
    the base figure."""

    max_concurrent_positions: int = Field(default=2, ge=1, le=50)
    max_positions_per_instrument: int = Field(default=1, ge=1, le=10)

    # None keeps stop-based sizing, which is what every strategy sized from a
    # stop expects. Set it only for a strategy whose exit is a condition rather
    # than a price: its stop is a distant backstop, and dividing by that
    # distance produces a position too small to be the strategy.
    target_exposure: Decimal | None = None
    max_daily_drawdown_pct: PositivePercent = Decimal("3.0")
    max_weekly_drawdown_pct: PositivePercent = Decimal("6.0")

    max_total_exposure_pct: PositivePercent = Decimal("5.0")
    """Combined risk across all open positions, before correlation adjustment."""

    # The domain's one real correlation control, and until now the only limit
    # that was never configurable. It defaults to 3, which is right for an FX
    # book where four "different" pairs can all be one bet on the dollar — and
    # wrong for a crypto book where every instrument is USD-quoted and three
    # positions is the whole capacity.
    max_positions_per_currency: int = Field(default=3, ge=1, le=50)
    # None means no cap. Set it below max_concurrent_positions to keep a
    # slot open for a strategy that has not signalled yet.
    max_positions_per_strategy: int | None = Field(default=None, ge=1, le=50)
    # Off by default. Set it to let a small account trade the venue's
    # minimum lot while a stop-out on that lot stays survivable.
    minimum_lot_risk_cap_pct: Decimal | None = Field(default=None, ge=1, le=50)
    correlation_threshold: Decimal = Field(default=Decimal("0.75"), ge=0, le=1)
    max_correlated_risk_pct: PositivePercent = Decimal("1.5")
    """Total risk permitted across instruments correlated above the threshold.
    Prevents five positions that are economically one position."""

    max_sector_exposure_pct: PositivePercent | None = None
    """Equities only. Five tech names are one bet; this caps it."""

    consecutive_loss_trigger: int = Field(default=3, ge=1, le=20)
    consecutive_loss_size_factor: Decimal = Field(default=Decimal("0.5"), gt=0, le=1)
    consecutive_loss_recovery_trades: int = Field(default=5, ge=1, le=50)

    gap_policy: GapPolicy = GapPolicy.IGNORE
    gap_stop_multiplier: Decimal = Field(default=Decimal("1.5"), ge=1, le=10)
    """Stop-distance inflation used when ``gap_policy`` is ``WIDEN_STOP``."""

    pdt_enabled: bool = False
    """US equities on a margin account under $25k: at most three day trades in
    any rolling five business days. A hard regulatory limit, so it is a risk
    rule rather than something the strategy is trusted to respect."""

    pdt_max_day_trades: int = Field(default=3, ge=0, le=100)

    min_reward_risk: Decimal = Field(default=Decimal("1.5"), gt=0, le=100)
    """Reject signals whose first target is closer than this multiple of the
    stop distance. Checked after costs, not before."""

    min_score: float = Field(default=55.0, ge=0, le=100)
    """Reject signals scoring below this out of 100.

    The default matches :class:`~apex.domain.risk.limits.RiskLimits`, so an
    engine that does not set it keeps the behaviour it had when this was not
    configurable. It is exposed because the gate needs to be *measurable*: a
    threshold that can only be changed by editing the domain layer cannot be
    compared against itself on a live engine, and a full-history backtest
    across every strategy and instrument found it removes roughly a third of
    all trades while making expectancy worse, not better.

    Setting this to 0 disables the gate. Do that deliberately — it is a
    loosening, and it roughly doubles trade frequency.
    """

    @model_validator(mode="after")
    def _check_drawdown_ordering(self) -> Self:
        if self.max_weekly_drawdown_pct <= self.max_daily_drawdown_pct:
            raise ValueError(
                f"max_weekly_drawdown_pct ({self.max_weekly_drawdown_pct}) must exceed "
                f"max_daily_drawdown_pct ({self.max_daily_drawdown_pct}); otherwise the "
                "weekly breaker can never fire before the daily one and is dead config."
            )
        return self

    @model_validator(mode="after")
    def _check_risk_ordering(self) -> Self:
        if self.max_risk_per_trade_pct < self.risk_per_trade_pct:
            raise ValueError(
                f"max_risk_per_trade_pct ({self.max_risk_per_trade_pct}) is below "
                f"risk_per_trade_pct ({self.risk_per_trade_pct}); the ceiling would "
                "reject every ordinary trade."
            )
        return self

    @model_validator(mode="after")
    def _check_exposure_covers_one_trade(self) -> Self:
        if self.max_total_exposure_pct < self.max_risk_per_trade_pct:
            raise ValueError(
                f"max_total_exposure_pct ({self.max_total_exposure_pct}) is below "
                f"max_risk_per_trade_pct ({self.max_risk_per_trade_pct}); no trade "
                "could ever open."
            )
        return self


class BridgeConfig(Frozen):
    """Where an ``mt5linux`` server is listening, for MT5 under Wine.

    MT5's vendor package is Windows-only, so a Linux host reaches a terminal
    through a bridge process inside the Wine prefix. Setting this switches the
    adapter's transport and nothing else — same terminal, same account, same
    orders. See :mod:`apex.adapters.brokers.mt5_bridge`.

    The port is the identity of the terminal behind it. Two engines trading
    different accounts need two bridges on two ports, and pointing both at one
    port gives them the same account while the config still reads as two.
    """

    host: str = Field(default="localhost", min_length=1)
    port: int = Field(ge=1, le=65535)


class BrokerConfig(Frozen):
    """Which broker an engine trades through.

    Credentials are resolved from the environment by key, never stored here.
    ``credentials_ref`` names the prefix, e.g. ``"OANDA_PRACTICE"`` resolves
    ``APEX_OANDA_PRACTICE_API_KEY`` and friends.
    """

    kind: BrokerKind
    credentials_ref: str = Field(min_length=1, pattern=r"^[A-Z][A-Z0-9_]*$")

    # There is deliberately no `practice` field. Which endpoint to contact
    # follows from the global trading mode and nothing else. A per-engine flag
    # that could disagree with the mode is not a second safeguard, it is a second
    # source of truth — and the failure it produced was a dashboard reporting
    # paper while a funded account traded.

    symbol_suffix: str | None = Field(default=None, max_length=6)
    """Account-type suffix on venue symbol names, e.g. ``"m"`` or ``".raw"``.

    MT5 only. The same euro contract is ``EURUSD`` on one Exness account and
    ``EURUSDm`` on another, and the two have different contract sizes. Leaving
    this unset lets the adapter infer it from the symbols the terminal publishes,
    which is convenient for a first connection and should be pinned before
    trading: an inferred suffix is a guess, and it is logged as one."""

    symbol_overrides: dict[str, str] = Field(default_factory=dict)
    """Canonical → venue symbol, for names no rule will produce.

    Trusted absolutely, so it is validated against the venue's published list at
    startup rather than at order time."""

    bridge: BridgeConfig | None = None
    """MT5 only: reach the terminal through a Wine bridge instead of the vendor
    package. Absent means the package, which needs a Windows host."""

    request_timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    max_retries: int = Field(default=3, ge=0, le=10)
    backoff_initial_seconds: float = Field(default=2.0, gt=0)
    backoff_max_seconds: float = Field(default=64.0, gt=0)

    @model_validator(mode="after")
    def _check_bridge_is_mt5_only(self) -> Self:
        # Every other adapter here speaks HTTP to a documented endpoint and has
        # no terminal to bridge to. Accepting the key silently would leave an
        # operator believing a transport had been chosen when nothing read it.
        if self.bridge is not None and self.kind is not BrokerKind.MT5:
            raise ValueError(
                f"broker.bridge is for MT5 under Wine, but this broker is "
                f"{self.kind.value!r}, which has no terminal to bridge to."
            )
        return self

    @model_validator(mode="after")
    def _check_backoff(self) -> Self:
        if self.backoff_max_seconds < self.backoff_initial_seconds:
            raise ValueError(
                f"backoff_max_seconds ({self.backoff_max_seconds}) is below "
                f"backoff_initial_seconds ({self.backoff_initial_seconds})."
            )
        return self


class StrategyConfig(Frozen):
    """One strategy, as enabled for one engine.

    ``params`` is intentionally opaque here: each strategy validates its own
    parameters against its own model when it is constructed. Putting every
    strategy's parameters in this schema would couple config to the strategy
    registry and make adding a strategy a config-schema change.
    """

    id: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    enabled: bool = True
    instruments: tuple[str, ...] = ()
    """Instruments this strategy may trade. Empty means the engine's full
    universe."""

    params: dict[str, object] = Field(default_factory=dict)


class EngineConfig(Frozen):
    """One trading engine."""

    kind: EngineKind
    enabled: bool = False
    """Defaults to off. An engine starts trading only when someone says so."""

    dry_run: bool = False
    """Decide everything, submit nothing.

    The engine scores, sizes and records exactly as it would live, and stops at
    the order. This is how a new book is watched before it is trusted with an
    account — without the global ``mode: paper``, which would silence every
    other engine in the same file.
    """

    broker: BrokerConfig
    calendar: str = Field(min_length=1)
    """Trading calendar id, e.g. ``"fx"``, ``"nyse"``, ``"crypto"``."""

    instruments: tuple[str, ...] = ()
    """Fixed universe. Empty means the engine uses a screener instead — valid
    for equities, an error for forex and crypto (checked at startup)."""

    loop_interval_seconds: float = Field(default=15.0, gt=0, le=3600)
    """How often the engine wakes to evaluate. Not the bar interval — the engine
    re-evaluates on a schedule and acts only on closed bars."""

    heartbeat_timeout_seconds: float = Field(default=90.0, gt=0)
    """Silence beyond this marks the engine unhealthy in the web UI and to the
    supervisor."""

    max_spread_ratio: Decimal = Field(default=Decimal("0.25"), gt=0, le=10)
    """Reject entries when the spread exceeds this fraction of the intended stop
    distance. Expressed as a ratio rather than in pips so one number covers
    EURUSD, gold and BTC — an absolute pip cap is meaningless across instruments
    with different tick sizes, and hardcoded per-instrument pip values were a
    direct cause of mis-sizing in the previous system."""

    risk: RiskConfig
    strategies: tuple[StrategyConfig, ...] = ()

    @model_validator(mode="after")
    def _check_universe_source(self) -> Self:
        if self.kind is not EngineKind.STOCKS and not self.instruments:
            raise ValueError(
                f"{self.kind} engine needs an explicit instruments list; only the "
                "stocks engine may derive its universe from a screener."
            )
        return self

    @model_validator(mode="after")
    def _check_enabled_engine_has_strategies(self) -> Self:
        if self.enabled and not any(s.enabled for s in self.strategies):
            raise ValueError(
                f"{self.kind} engine is enabled but has no enabled strategy; it "
                "would run a loop that can never produce a signal."
            )
        return self


class AppConfig(Frozen):
    """Root configuration object.

    Loaded once at startup by :func:`apex.config.loader.load_config`, then
    passed down explicitly. There is no global accessor and no module-level
    singleton: anything that needs config declares that in its signature, which
    keeps it testable and keeps the dependency visible.
    """

    environment: Environment
    mode: TradingMode
    logging: LoggingConfig = LoggingConfig()
    database: DatabaseConfig = DatabaseConfig()
    web: WebConfig = WebConfig()
    engines: dict[str, EngineConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_engine_keys_match_kind(self) -> Self:
        for name, engine in self.engines.items():
            if name != engine.kind.value:
                raise ValueError(
                    f"engine key {name!r} does not match its kind {engine.kind.value!r}; "
                    "the key is used for routing and must agree."
                )
        return self

    @model_validator(mode="after")
    def _check_mode_matches_brokers(self) -> Self:
        """A mode that reaches a venue must not be wired to the simulator.

        The remaining half of what the old practice flag guarded, and the half
        that could not be made structural. Paper mode substituting the simulator
        for a configured broker is safe and deliberate — it is how one config
        file serves a dry run and a demo run. The reverse is not: an engine in
        demo or live mode holding the simulated broker writes invented fills into
        the same trades table as real ones, and nothing downstream distinguishes
        them afterwards.
        """
        if not self.mode.reaches_a_venue:
            return self
        offenders = [
            name
            for name, engine in self.engines.items()
            if engine.enabled and engine.broker.kind is BrokerKind.SIMULATED
        ]
        if offenders:
            raise ValueError(
                f"mode is {self.mode.value!r} but these enabled engines use the "
                f"simulated broker: {', '.join(sorted(offenders))}. Their invented "
                "fills would be recorded alongside real ones and be "
                "indistinguishable afterwards. Name a real broker, or set mode to "
                "'paper'."
            )
        return self

    @model_validator(mode="after")
    def _check_production_hardening(self) -> Self:
        if self.environment is not Environment.PROD:
            return self

        if "*" in self.web.cors_origins:
            raise ValueError(
                "web.cors_origins contains '*' in production. These endpoints start "
                "and stop live trading; list explicit origins."
            )
        if self.database.echo_sql:
            raise ValueError(
                "database.echo_sql is on in production; it logs every bound "
                "parameter, including credentials passed to the database."
            )
        if self.web.host == "0.0.0.0" and not self.web.cors_origins:
            raise ValueError(
                "web.host binds all interfaces in production with no CORS origins "
                "configured. Bind to a loopback or private address behind a reverse "
                "proxy, or declare the origins explicitly."
            )
        return self
