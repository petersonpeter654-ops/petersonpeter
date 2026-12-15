"""The command line: how this system is actually started.

Few commands, deliberately:

* ``apex init-db`` — create the schema. Wraps Alembic so there is one way to do
  it rather than two that can disagree.
* ``apex trade`` — the trader loop: runs the engines against a live market.
* ``apex web`` — the dashboard and control plane.
* ``apex fetch`` — download real candles into the database.
* ``apex backtest`` — replay a strategy over stored or generated data.
* ``apex check`` — validate configuration and connectivity without starting
  anything. What to run before a deploy, and after one.
* ``apex smoke-test`` — prove one adapter against a real demo account. The only
  command here that talks to a venue without the trader running.

Nothing here holds trading logic. It resolves configuration, builds adapters,
and hands them to code that was already tested without it — which is why the
whole system could be built and verified before this file existed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any

from apex.config.loader import load_config
from apex.config.schema import AppConfig, Environment, TradingMode
from apex.domain.bar import BarSeries
from apex.infra.clock import LiveClock
from apex.infra.logging import configure_logging, get_logger
from apex.storage.database import Database, configure

__all__ = ["main"]

log = get_logger(__name__)

DEFAULT_DATABASE_URL = "sqlite:///./apex.db"
"""Where development stores state when nothing else is configured.

SQLite, so a first run needs no container. Production sets
``APEX_DATABASE_URL`` to PostgreSQL — see the note in
:class:`~apex.storage.fields.AmountField` for why the two differ in more than speed.
"""


def database_url() -> str:
    return os.environ.get("APEX_DATABASE_URL", "").strip() or DEFAULT_DATABASE_URL


def load(config_path: str | None) -> AppConfig:
    path = Path(config_path or "config/config.yaml")
    if not path.exists():
        raise SystemExit(f"no configuration at {path}. Copy config/config.yaml.")
    return load_config(path)


# ── Commands ────────────────────────────────────────────────────────────────


def cmd_init_db(args: argparse.Namespace) -> int:
    """Create or update the schema.

    A thin wrapper over ``manage.py migrate``, and thin on purpose: there is one
    way to build this schema rather than two that can drift apart. Anyone who
    knows Django can run the underlying command directly and get exactly this.

    Through migrations rather than a create-everything shortcut even in
    development, so the version stamp exists from the first run. A database built
    without one cannot be migrated later without being stamped by hand, and that
    hand-stamping is where a production upgrade goes wrong.

    Synchronous, and it has to be: Django's migration machinery is synchronous
    throughout, and running it inside an event loop is refused outright.
    """
    from apex.storage.database import migrate

    url = database_url()
    os.environ["APEX_DATABASE_URL"] = url
    migrate()
    print(f"schema is up to date at {_safe(url)}")
    del args
    return 0


async def cmd_check(args: argparse.Namespace) -> int:
    """Validate configuration and connectivity, changing nothing.

    Run before a deploy and after one. It answers the two questions that make a
    start fail: does the config parse, and does the database answer.
    """
    config = load(args.config)
    print(f"config      ok — environment={config.environment}, mode={config.mode}")

    if config.mode.is_funded and config.environment is not Environment.PROD:
        print("warning     mode is live outside a production environment")
    elif config.mode.reaches_a_venue:
        print("note        demo mode — a real venue is contacted, with no real money")

    database = Database(database_url())
    try:
        reachable = await database.ping()
        print(f"database    {'ok' if reachable else 'UNREACHABLE'} — {_safe(database_url())}")
        if not reachable:
            return 1
        from apex.storage.database import require_schema

        try:
            await require_schema(database)
            print("schema      ok")
        except Exception as error:
            print(f"schema      MISSING — {error}")
            return 1
    finally:
        await database.close()

    print(f"engines     {len(config.engines)} configured: {', '.join(config.engines) or 'none'}")
    return 0


async def cmd_smoke_test(args: argparse.Namespace) -> int:
    """Prove one adapter against a real venue, one step at a time.

    Every other test in this system runs against a fake, which verifies
    *translation* and cannot verify that the vendor still sends the shapes
    assumed. This is the one that can. It is the first item on the pre-live
    checklist, and the failure it exists to catch is the one that only appears
    on a real connection: a field renamed, a symbol suffixed, an order accepted
    and then invisible to the lookup meant to find it.

    The order is deliberate. Each step depends on the last, so the first failure
    is the informative one — an account that reports the wrong trade mode stops
    the run before a symbol is resolved, and a symbol that will not resolve
    stops it before an order is sent.

    Refuses to run against a funded account. There is no version of "smoke test"
    that should place its first exploratory order with real money.
    """
    from apex.application.factory import build_engine
    from apex.domain.instrument import default_registry
    from apex.domain.order import OrderRequest
    from apex.domain.types import OrderSide, OrderType, Timeframe

    config = load(args.config)
    configure_logging(level=config.logging.level, json_output=config.logging.json_output)

    if config.mode.is_funded:
        print("refusing to smoke-test a live account — set mode: demo")
        return 1
    if not config.mode.reaches_a_venue:
        print(f"mode is {config.mode}, which contacts no venue; there is nothing to test")
        return 1

    name = args.engine
    engine_config = config.engines.get(name)
    if engine_config is None:
        print(f"no engine named {name!r}; configured: {', '.join(config.engines) or 'none'}")
        return 1

    clock = LiveClock()
    default_registry()
    database = Database(database_url())
    broker: Any | None = None
    failures = 0

    def step(label: str, outcome: str, *, ok: bool) -> None:
        nonlocal failures
        if not ok:
            failures += 1
        print(f"  {'ok  ' if ok else 'FAIL'}  {label:22s} {outcome}")

    try:
        engine = build_engine(
            name,
            engine_config,
            config=config,
            database=database,
            clock=clock,
            registry=default_registry(),
        )
        broker = engine.broker
        print(f"smoke test — engine={name} broker={engine_config.broker.kind} mode={config.mode}")

        await broker.connect()
        # connect() verifies the account's own trade mode against the config and
        # resolves the symbol map, so reaching here has already proved both.
        step("connect", "terminal reachable, account mode matches config", ok=True)

        account = await broker.account()
        step(
            "account",
            f"{account.equity} equity, {account.balance} balance",
            ok=account.equity.amount > 0,
        )

        instrument = engine.config.instruments[0]
        bars = await engine.data.recent(instrument, Timeframe.H1, count=10)
        step(
            "market data",
            f"{len(bars)} {instrument.symbol} H1 bars, last close {bars[-1].close}"
            if len(bars)
            else "no bars returned",
            ok=len(bars) > 0,
        )

        quote = await engine.data.quote(instrument)
        step("quote", f"{quote.bid}/{quote.ask}", ok=quote.ask > quote.bid)

        if not args.place_order:
            print("\norder placement skipped — pass --place-order to submit one")
            print(f"{'PASSED' if not failures else 'FAILED'}: {failures} failure(s)")
            return 1 if failures else 0

        # The smallest order the venue will take, at market, with no stop. Size
        # is the point of the exercise only insofar as it must be non-zero: what
        # is being tested is submission, lookup and cancellation, and a larger
        # order tests the same three things while risking a worse fill.
        #
        # Asked of the broker, not read off the instrument. The registry states
        # one unit for a forex pair, which is true at a venue dealing in units
        # and rounds to zero lots at one dealing in 0.01 lots of a 100,000
        # contract — where this test would fail on its own size before it ever
        # reached the order book.
        quantity = (await broker.quantity_grid(instrument)).minimum
        request = OrderRequest(
            instrument=instrument,
            side=OrderSide.BUY,
            quantity=quantity,
            order_type=OrderType.MARKET,
            client_order_id=f"smoke-{clock.now():%Y%m%d%H%M%S}",
        )
        ack = await broker.submit(request)
        step("submit", f"{ack.status} — broker id {ack.broker_order_id}", ok=True)

        # The part fakes cannot prove. MT5 has no client-order-id field, so the
        # id travels in the comment and the lookup is a scan — if this misses,
        # every retry path in the system is a duplicate-order path.
        found = await broker.find_order(request.client_order_id)
        step(
            "find by client id",
            f"found {found.broker_order_id}" if found else "NOT FOUND — retries would duplicate",
            ok=found is not None,
        )

        positions = await broker.positions()
        opened = [p for p in positions if p.instrument.symbol == instrument.symbol]
        for position in opened:
            await broker.close_position(position.position_id)
        step(
            "close",
            f"closed {len(opened)} position(s)" if opened else "nothing left open",
            ok=True,
        )

        print(f"\n{'PASSED' if not failures else 'FAILED'}: {failures} failure(s)")
        return 1 if failures else 0
    finally:
        # Building the engine can fail before a broker exists, and a NameError
        # in cleanup would replace the error worth reading.
        if broker is not None:
            with contextlib.suppress(Exception):
                await broker.close()
        await database.close()


async def cmd_web(args: argparse.Namespace) -> int:
    """Serve the dashboard."""
    # The dashboard reads the config to show what each engine is. It must be the
    # file this process was STARTED with — `APEX_CONFIG_PATH` in .env points at
    # the shipped template, where every engine is disabled, so a dashboard that
    # consulted it reported three disabled engines while the trader beside it
    # was live.
    os.environ["APEX_ACTIVE_CONFIG"] = str(args.config)

    import uvicorn

    config = load(args.config)
    configure_logging(level=config.logging.level, json_output=config.logging.json_output)

    # Django's ASGI application, served by uvicorn. `manage.py runserver` works
    # too and is what a Django developer will reach for in development; this
    # exists so that one command starts the dashboard in production with the
    # same logging configuration as the trader.
    from apex.asgi import application

    server = uvicorn.Server(
        uvicorn.Config(
            application,
            host=args.host or config.web.host,
            port=args.port or config.web.port,
            log_level=config.logging.level.lower(),
            access_log=False,
        )
    )
    await server.serve()
    return 0


async def cmd_fetch(args: argparse.Namespace) -> int:
    """Download candles into the ``bars`` table.

    Resumable by construction: it starts from the last bar already stored rather
    than from the requested date, so an interrupted run is continued by running
    it again. Writes go through an upsert, so the overlap that resuming creates
    replaces rather than duplicates — and a duplicated bar double-counts in
    every indicator that reads it.
    """
    from apex.adapters.data.oanda import OandaData, default_backfill_start
    from apex.config.secrets import require_env
    from apex.domain.instrument import default_registry, equity
    from apex.domain.types import Timeframe
    from apex.errors import InvalidInstrumentError
    from apex.storage.repositories import BarRepository

    registry = default_registry()
    # Equities are deliberately absent from the registry — the universe is
    # discovered by the screener, not enumerated. A fetch has no screener, so a
    # ticker it has never heard of is synthesised the same way `backtest` does
    # it, rather than refused. Without this, research data could only ever
    # cover the instruments someone had hard-coded.
    try:
        instrument = registry.get(args.symbol)
    except InvalidInstrumentError:
        instrument = equity(args.symbol)
        registry.register(instrument)
    timeframe = Timeframe.parse(args.timeframe)
    # Through the Clock even here. This is the one place a wall-clock reading
    # legitimately enters the system, and taking it from the same abstraction
    # everything else uses keeps the rule absolute rather than nearly absolute.
    now = LiveClock().now()

    feed = OandaData(
        access_token=require_env(
            f"APEX_{args.credentials}_API_KEY", context="apex fetch"
        ),
        practice=not args.live,
    )
    database = Database(database_url())

    try:
        resume_from = await database.run(
            lambda: BarRepository().latest_timestamp(instrument.symbol, timeframe)
        )
        if args.days:
            requested = now - timedelta(days=args.days)
        else:
            requested = default_backfill_start(timeframe, now=now)
        # Resume from one interval past the last stored bar, or from the
        # requested start if that is later. Re-requesting the stored bar itself
        # would be harmless but wasteful over a long backfill.
        start = max(resume_from + timeframe.duration, requested) if resume_from else requested

        if resume_from is not None:
            print(f"resuming from {resume_from.isoformat()}")
        print(f"fetching {instrument.symbol} {timeframe} from {start.date()} to {now.date()}")

        written = 0
        pages = 0
        async for page in feed.pages(instrument, timeframe, start, now):
            written += await database.run(
                partial(BarRepository().upsert, instrument.symbol, page, source="oanda")
            )
            pages += 1
            print(f"  page {pages}: {len(page)} bars to {page[-1].timestamp.date()}", flush=True)

        total = await database.run(
            lambda: BarRepository().count(instrument.symbol, timeframe)
        )
        print(f"wrote {written} bars over {pages} pages; {total} stored in total")
    finally:
        await database.close()
    return 0


async def cmd_trade(args: argparse.Namespace) -> int:
    """Run the engines.

    This is the process that actually trades. It is separate from ``apex web``
    on purpose: a crashed dashboard must not take the trader down, and a slow
    web request must not delay a risk check. The two share only the database.
    """
    from apex.application.factory import build_engines
    from apex.application.runner import EngineRunner, RunnerOptions, TraderSupervisor
    from apex.storage.database import require_schema

    config = load(args.config)
    configure_logging(level=config.logging.level, json_output=config.logging.json_output)
    clock = LiveClock()
    database = Database(database_url())

    try:
        # Before anything connects. An engine that starts trading against an
        # empty schema records nothing, so its positions exist only at the
        # broker — and the reconciler that would notice reads the same database.
        await require_schema(database)

        engines = build_engines(config, database=database, clock=clock)
        if not engines:
            print("no engine is enabled in config.yaml; nothing to run")
            return 1

        print(f"mode={config.mode}  engines={', '.join(engines)}")
        if config.mode is TradingMode.PAPER:
            print("paper mode — no real broker will be contacted")
        elif config.mode is TradingMode.DEMO:
            print("demo mode — orders are really submitted, to unfunded accounts")
        else:
            print("LIVE mode — orders are submitted with real money")

        supervisor = TraderSupervisor(
            {
                name: EngineRunner(
                    engine,
                    database=database,
                    clock=clock,
                    options=RunnerOptions(
                        interval=timedelta(
                            seconds=config.engines[name].loop_interval_seconds
                        ),
                        worker=args.worker,
                    ),
                )
                for name, engine in engines.items()
            }
        )
        try:
            results = await supervisor.run(max_iterations=args.cycles or None)
        finally:
            await supervisor.stop_all("shutdown")

        for name, stats in results.items():
            state = f"HALTED: {stats.halted}" if stats.halted else "stopped cleanly"
            print(
                f"  {name}: {stats.cycles} cycles, "
                f"{stats.commands_handled} commands, {state}"
            )
    finally:
        await database.close()
    return 0


async def cmd_reconcile(args: argparse.Namespace) -> int:
    """Report — and optionally resolve — a disagreement with the broker.

    :meth:`~apex.application.engine.Engine.reconcile` halts the engine when the
    position list disagrees with the venue and says a human resolves it. This is
    what a human resolves it with. Without it the only route was editing the
    database by hand, which is how an operator turns a stale row into a wrong
    position.

    Reports by default and changes nothing. ``--adopt`` takes the broker as the
    truth, because it is: the venue holds the position, our record is a claim
    about it. Only one direction is automatic — closing a local record the
    broker does not have. A position the broker holds and we do not is left
    alone and reported loudly, since adopting one silently would invent an entry
    price, a stop and a strategy for a live trade.
    """
    from apex.application.factory import build_engine
    from apex.application.reconciler import DiscrepancyKind
    from apex.domain.instrument import default_registry
    from apex.infra.clock import LiveClock
    from apex.storage.mappers import row_to_position
    from apex.storage.repositories import PositionRepository

    config = load(args.config)
    configure_logging(level=config.logging.level, json_output=config.logging.json_output)

    # Injected, not the wall clock: the architecture test forbids the
    # latter, and a closed-at stamped from a different clock than the
    # rest of the ledger is a record nobody can line up afterwards.
    clock = LiveClock()
    registry = default_registry()
    database = Database(database_url())
    try:
        engines = [(n, e) for n, e in config.engines.items() if e.enabled]
        if args.engine:
            engines = [(n, e) for n, e in engines if n == args.engine]
        if not engines:
            print("no enabled engine matched")
            return 1

        exit_code = 0
        for engine_name, engine_config in engines:
            engine = build_engine(
                engine_name,
                engine_config,
                config=config,
                database=database,
                clock=clock,
                registry=registry,
            )
            await engine.broker.connect()
            rows = await database.run(
                lambda name=engine_name: PositionRepository().open_positions(engine=name)
            )
            # The reconciler compares domain positions, not storage rows.
            local = [row_to_position(row, registry) for row in rows]
            await engine.portfolio.refresh()
            report = engine.reconciler.reconcile(
                broker_positions=list(engine.portfolio.positions),
                local_positions=list(local),
            )
            print(f"\n{engine_name}: {report.summary()}")
            if report.is_clean:
                continue

            for item in report.discrepancies:
                print(f"  {item}")
                if item.kind is not DiscrepancyKind.MISSING_AT_BROKER:
                    # The broker holds something we do not. Never adopted
                    # automatically: there is no honest entry price or stop to
                    # invent for it, and a wrong one makes every later risk
                    # check wrong in the same direction.
                    print("    -> not resolvable here; the venue holds a position we "
                          "have no record of. Close it at the venue or add it by hand.")
                    exit_code = 1
                    continue
                if not args.adopt:
                    print("    -> would close our record (re-run with --adopt)")
                    exit_code = 1
                    continue
                await database.run(
                    lambda pid=item.position_id: PositionRepository().close(
                        pid, closed_at=clock.now()
                    )
                )
                print(f"    -> closed local record {item.position_id}")
        return exit_code
    finally:
        await database.close()


def _history_needed(strategies: list[Any], source: Any) -> int:
    """How many H1 bars to hand a strategy so its own timeframe is populated.

    The feed stores H1 and resamples upward, but ``warmup_bars`` is expressed in
    the strategy's OWN timeframe — so a daily strategy asking for 253 bars was
    given 303 hourly ones, which resample to about thirteen days. It then found
    no setups, across every cycle, and looked exactly like a strategy with no
    edge. Scaling by the timeframe is the difference between testing a rule and
    testing nothing.
    """
    needed = 400
    for strategy in strategies:
        for timeframe in strategy.timeframes:
            ratio = max(1, int(timeframe.duration / source.duration))
            needed = max(needed, strategy.warmup_bars * ratio + 50)
    return needed


async def cmd_backtest(args: argparse.Namespace) -> int:
    """Replay a strategy over generated data.

    With ``--source db`` this reads real candles fetched by ``apex fetch``.
    With the default synthetic source it is a smoke test and nothing more: a
    random walk contains no edge to find, so any result is noise and must never
    be quoted as evidence about a strategy.
    """
    # Logging only. This command builds its own risk limits and engine config
    # from the arguments below, so honouring the rest of the file would change
    # what the run measures; the level is the part a caller can set safely.
    config = load(args.config)
    configure_logging(level=config.logging.level, json_output=config.logging.json_output)

    from random import Random

    from apex.adapters.brokers.simulated import (
        BasisPointsCommission,
        NoCommission,
        SimulatedBroker,
        SlippageModel,
        Spread,
    )
    from apex.adapters.calendars import CryptoCalendar
    from apex.adapters.cross_rates import DbCrossRates
    from apex.adapters.rates import SeriesRates
    from apex.application.engine import Engine, EngineConfig
    from apex.application.trade_manager import ManagementPolicy, TradeManager
    from apex.backtest import (
        MINIMUM_PERMUTATIONS,
        BacktestResult,
        BacktestRunner,
        ReplayFeed,
        buy_and_hold,
        permutation_test,
        permute,
        resample,
    )
    from apex.domain.instrument import default_registry
    from apex.domain.money import Money
    from apex.domain.risk import RiskLimits, RiskManager
    from apex.domain.strategies import Breakout, MeanReversion, Strategy, TrendPullback
    from apex.domain.strategies.base import ExitAware
    from apex.domain.strategies.chart_patterns import ChartPatterns
    from apex.domain.strategies.chart_patterns_v2 import ChartPatternsV2
    from apex.domain.strategies.crt import CandleRangeTheory
    from apex.domain.strategies.crt_v2 import CrtV2
    from apex.domain.strategies.liquidity import LiquiditySweep
    from apex.domain.strategies.pure_price_action import PurePriceAction
    from apex.domain.strategies.pure_price_action_v2 import PurePriceActionV2
    from apex.domain.strategies.random_forest import RandomForestSignals
    from apex.domain.strategies.range_rules import (
        AdxTrend,
        BollingerReversion,
        MacdCross,
    )
    from apex.domain.strategies.regime_trend import RegimeTrend
    from apex.domain.strategies.rsi_pullback import Rsi2Pullback
    from apex.domain.strategies.smc import SmartMoneyReversal
    from apex.domain.strategies.smc_v2 import SmcV2
    from apex.domain.strategies.time_series_momentum import (
        DonchianBreakout,
        TimeSeriesMomentum,
    )
    from apex.domain.types import Timeframe
    from apex.errors import InvalidInstrumentError
    from apex.infra.clock import SimulatedClock

    registry = default_registry()
    # Equities are not enumerated — the universe is thousands of tickers that
    # change with listings, so the screener discovers them and calls equity().
    # A backtest has no screener, so a ticker the registry has never heard of is
    # built from that same constructor rather than being an error.
    try:
        instrument = registry.get(args.symbol)
    except InvalidInstrumentError:
        from apex.domain.instrument import equity

        instrument = equity(args.symbol)
        registry.register(instrument)
    database: Database | None = None

    # Which stored series to replay. Everything longer is resampled from it.
    source = Timeframe.parse(args.source_timeframe)

    # Checked before any work: each permutation costs a full backtest, and a
    # count too low to express a useful p-value should not be discovered an
    # hour later by the statistic refusing to compute.
    if args.permutations and args.permutations < MINIMUM_PERMUTATIONS:
        print(
            f"--permutations {args.permutations} can report no p-value below "
            f"{1 / (args.permutations + 1):.2f}. Use at least {MINIMUM_PERMUTATIONS} "
            "for p<0.05, or 99 for p<0.01."
        )
        return 1

    if args.source == "db":
        from apex.storage.repositories import BarRepository

        database = Database(database_url())
        # ``skip_recent`` moves the window back through history so a run can be
        # scored on bars that played no part in choosing it. Without it every
        # backtest ends at the last stored bar, every window overlaps every
        # other, and "out of sample" is not available at any price.
        wanted = args.bars + args.skip_recent
        bars = await database.run(
            lambda: BarRepository().recent(instrument.symbol, source, wanted)
        )
        if args.skip_recent:
            bars = bars[: len(bars) - args.skip_recent]
        if len(bars) < args.warmup + 50:
            await database.close()
            print(
                f"only {len(bars)} stored {source} bars for {instrument.symbol}; need at "
                f"least {args.warmup + 50}. Run: apex fetch --symbol "
                f"{instrument.symbol} --timeframe {source}"
            )
            return 1
    else:
        bars = _synthetic_series(instrument.symbol, args.bars, seed=args.seed)

    available: dict[str, list[Strategy]] = {
        "trend": [TrendPullback()],
        "breakout": [Breakout()],
        "reversion": [MeanReversion()],
        "smc": [SmartMoneyReversal()],
        "purepa": [PurePriceAction()],
        "crt": [CandleRangeTheory()],
        "patterns": [ChartPatterns()],
        "rsi2": [Rsi2Pullback()],
        "regime": [RegimeTrend()],
        # From the literature rather than this book: twelve-month time-series
        # momentum (Moskowitz, Ooi & Pedersen 2012) and the classic Donchian
        # channel. Both trade daily bars.
        # Shaped for a market that ranges rather than drifts: two
        # counter-trend, all three taking both sides.
        "bollinger": [BollingerReversion()],
        "macd": [MacdCross()],
        "adx_trend": [AdxTrend()],
        "tsmom": [TimeSeriesMomentum()],
        "donchian": [DonchianBreakout()],
        # Priority order, and the order matters. The engine evaluates strategies
        # as listed, and only one position per symbol is allowed, so the first
        # to find a setup takes the slot. Regime is first because it is the one
        # that holds for months; trend_pullback then works the gaps, which are
        # exactly the stretches where regime is flat and the slot is free.
        "regime+trend": [RegimeTrend(), TrendPullback()],
        "purepa2": [PurePriceActionV2()],
        "liquidity": [LiquiditySweep()],
        "smc2": [SmcV2()],
        "crt2": [CrtV2()],
        "patterns2": [ChartPatternsV2()],
        "rf": [RandomForestSignals()],
        "all": [TrendPullback(), Breakout(), MeanReversion()],
    }
    strategies = available[args.strategy]

    # Everything from the bars onward, as one callable. The permutation null is
    # only evidence if it is produced by the same machinery as the real run, so
    # there is one construction path and both go through it.
    async def _replay(replay_bars: BarSeries, *, quiet: bool = False) -> BacktestResult:
        start = replay_bars.first.timestamp
        clock = SimulatedClock(start)
        # Two of the three strategies read a higher timeframe for context. The feed
        # refuses to fabricate one it was not given, so it is built here — from the
        # same H1 bars, which keeps the two consistent by construction.
        # The source, plus every longer timeframe resampled from it. Built from the
        # same bars, which keeps them consistent by construction. A strategy that
        # declares a timeframe the feed does not carry raises rather than quietly
        # reading nothing — so replaying from D1 makes an H1 strategy fail loudly
        # instead of silently finding no setups.
        series = {source: replay_bars}
        for longer in (Timeframe.H4, Timeframe.D1):
            if longer.seconds > source.seconds:
                series[longer] = resample(replay_bars, longer)
        feed = ReplayFeed({instrument.symbol: series}, clock)
        # One rate source, shared. The engine converts risk with it and the broker
        # converts realised P&L with it; two sources would let a trade be sized
        # against one rate and settled against another.
        # SeriesRates reads the conversion off the instrument's own price, which is
        # only defined when one leg is the account currency. A cross has neither, so
        # its missing leg is read from stored majors instead of being assumed.
        if "USD" in (instrument.base_currency, instrument.quote_currency):
            rates = SeriesRates(instrument.base_currency, instrument.quote_currency, replay_bars)
        else:
            rates = DbCrossRates(timeframe=source.name)
            if not quiet:
                print(f"  cross pair: conversion legs from stored majors ({rates})")
        broker = SimulatedBroker(
            registry,
            clock,
            rates=rates,
            starting_balance=Money(Decimal(args.balance), "USD"),
            spreads={instrument.symbol: Spread(basis_points=Decimal(str(args.spread_bps)))},
            # Spread alone understates a venue that also bills per fill, and the
            # report says so on every run that leaves this at zero. Charged per
            # side on notional, which is the crypto exchange convention.
            commission=(
                NoCommission()
                if not args.commission_bps
                else BasisPointsCommission(Decimal(str(args.commission_bps)))
            ),
            slippage=SlippageModel(volatility_multiple=Decimal("0.05")),
        )

        engine = Engine(
            # Derived, not fixed: a strategy whose warmup exceeds the history fetched
            # each cycle silently never fires, which looks identical to a strategy
            # that found no setups. The slow regime filter needs 800 bars and a
            # hardcoded 400 gave it zero signals across 31,100 cycles.
            EngineConfig(
                name="backtest",
                instruments=(instrument,),
                history_bars=_history_needed(strategies, source),
            ),
            broker=broker,
            data=feed,
            calendar=CryptoCalendar(),
            clock=clock,
            # The instrument's own series carries its rate, which is what a
            # JPY-quoted pair needs to express risk in a USD account.
            rates=rates,
            risk=RiskManager(
                RiskLimits(
                    min_score=args.min_score,
                    min_reward_risk=Decimal(str(args.min_reward)),
                    minimum_lot_risk_cap=(
                        None
                        if args.min_lot_risk_cap is None
                        else Decimal(str(args.min_lot_risk_cap))
                    ),
                    max_drawdown=Decimal(str(args.max_drawdown)),
                    target_exposure=(
                        Decimal(str(args.target_exposure))
                        if args.target_exposure is not None
                        else None
                    ),
                )
            ),
            strategies=strategies,
            # A strategy that declares its own exit is not managed toward one. The
            # default policy moves the stop to breakeven at 1R and then trails it
            # two ATR behind, which fires long before a slow regime actually ends —
            # measured as 37 of 39 exits being the stop rather than the rule.
            trade_manager=TradeManager(
                ManagementPolicy(breakeven_at_r=None, trail_atr_multiple=None)
                if any(isinstance(s, ExitAware) for s in strategies)
                else ManagementPolicy()
            ),
        )
        runner = BacktestRunner(
            engine, broker=broker, feed=feed, clock=clock, base_timeframe=source
        )
        return await runner.run(warmup_bars=args.warmup)

    result = await _replay(bars)

    null: list[Decimal] = []
    if args.permutations:
        # Seeded off --seed so a p-value is reproducible. Run before the
        # database closes: a cross pair reads its conversion legs from stored
        # majors on every replay, permuted ones included.
        shuffler = Random(args.seed)
        for _ in range(args.permutations):
            shuffled = await _replay(permute(bars, shuffler), quiet=True)
            null.append(shuffled.report.total_return)

    if database is not None:
        await database.close()

    print()
    # "stored", not "real": --source db says where the bars came from, not
    # whether they came from a market. A seeded database looks identical here,
    # and calling that real would be the report lying about its own inputs.
    label = "stored" if args.source == "db" else "synthetic"
    print(
        f"  {instrument.symbol} · {len(bars)} H1 bars ({label}) · {args.strategy}"
    )
    print("  " + "─" * 60)
    print(f"  {result.report.summary()}")
    # What holding it would have paid over the same bars. Printed next to the
    # strategy's own line because a return is not a result on its own: the
    # question is whether the trading beat owning the instrument, and a report
    # that only compares against zero cannot answer it.
    benchmark = buy_and_hold([b.close for b in bars], result.report.span)
    if benchmark is not None:
        print(f"  {benchmark.summary()}")
        if result.report.calmar is not None:
            print(f"  strategy    Calmar {result.report.calmar:.2f}")
        if benchmark.total_return > result.report.total_return:
            print(
                f"  ! buy & hold returned {benchmark.total_return:.2%} against the "
                f"strategy's {result.report.total_return:.2%} — this run did not beat "
                "owning the instrument"
            )
    if null:
        # Beating buy-and-hold says the trading was worth doing; beating this
        # says the trading was reading the market at all. A rule with no edge
        # clears the first about as often as the drift allows and the second
        # one time in twenty.
        outcome = permutation_test(result.report.total_return, null)
        print(f"  {outcome.summary()}")
        if not outcome.is_significant:
            print(
                f"  ! {outcome.p_value:.1%} of shuffled runs did this well or better — "
                "this result is not distinguishable from luck on its own data"
            )
        if outcome.null_mean > 0:
            print(
                f"  ! the null averages {outcome.null_mean:+.2%} on unpredictable bars; "
                "a costed strategy should lose there, so check the harness before "
                "reading the p-value"
            )
    print(f"  cycles run          {result.cycles}")
    print(f"  signals generated   {result.signals}")
    print(f"  {result.why_no_trades()}")
    if result.refusals:
        print("  refused by risk control:")
        for reason, count in sorted(result.refusals.items(), key=lambda item: -item[1]):
            print(f"    {reason:<28} {count}")
    for caveat in result.report.caveats():
        print(f"  ! {caveat}")
    if args.source != "db":
        print(
            "  ! synthetic random-walk data — no edge exists in it to find, so this "
            "result says nothing about the strategy"
        )
    if result.report.commission.amount == 0 and result.report.financing.amount == 0:
        print(
            "  ! no commission or financing modelled — spread only. Add a "
            "commission model before treating any result as a net figure"
        )
    print()
    return 0


def _synthetic_series(symbol: str, count: int, *, seed: int) -> BarSeries:
    """A random walk with volatility clustering, for smoke-testing only.

    Deliberately not a market model. It produces trends, ranges and the
    occasional gap so that every branch of the pipeline is exercised; it does
    not reproduce fat tails, session effects, or any of the properties a
    strategy would actually be exploiting.
    """
    import random

    from apex.domain.bar import Bar, BarSeries
    from apex.domain.types import Timeframe

    rng = random.Random(seed)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    price = Decimal(100_000)
    volatility = Decimal("0.004")
    bars: list[Bar] = []

    for i in range(count):
        # Volatility clusters: quiet periods and violent ones, which is the one
        # property that matters for exercising the risk and filter paths.
        volatility = max(
            Decimal("0.001"),
            min(Decimal("0.02"), volatility * Decimal(str(rng.uniform(0.92, 1.09)))),
        )
        drift = Decimal(str(rng.gauss(0, 1))) * volatility
        close = max(Decimal(1), price * (Decimal(1) + drift))
        wick = price * volatility * Decimal(str(rng.uniform(0.3, 1.2)))
        high = max(price, close) + wick
        low = max(Decimal("0.01"), min(price, close) - wick)
        bars.append(
            Bar(
                timestamp=start + Timeframe.H1.duration * i,
                timeframe=Timeframe.H1,
                open=price.quantize(Decimal("0.01")),
                high=high.quantize(Decimal("0.01")),
                low=low.quantize(Decimal("0.01")),
                close=close.quantize(Decimal("0.01")),
                volume=Decimal(rng.randint(50, 500)),
            )
        )
        price = close

    return BarSeries(symbol, Timeframe.H1, bars)


def _safe(url: str) -> str:
    """Hide a password before printing a connection string."""
    if "@" not in url:
        return url
    scheme, _, rest = url.partition("://")
    _, _, host = rest.rpartition("@")
    return f"{scheme}://***@{host}"


# ── Wiring ──────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="apex", description="Apex trading system")
    parser.add_argument("--config", help="path to config.yaml", default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init-db", help="create or upgrade the database schema")
    subparsers.add_parser("check", help="validate config and connectivity, change nothing")

    trade = subparsers.add_parser("trade", help="run the engines against a live market")
    trade.add_argument(
        "--cycles", type=int, default=0, help="stop after N cycles; 0 runs forever"
    )
    trade.add_argument("--worker", default="trader", help="name used when claiming commands")

    smoke = subparsers.add_parser(
        "smoke-test", help="prove one adapter against a real demo account"
    )
    smoke.add_argument("--engine", default="forex", help="which configured engine to test")
    smoke.add_argument(
        "--place-order",
        action="store_true",
        help="also submit, look up and close one minimum-size order. Everything "
        "before this is read-only; this is the part that reaches the venue's "
        "order book, and it is opt-in for that reason.",
    )

    web = subparsers.add_parser("web", help="serve the dashboard")
    web.add_argument("--host", default=None)
    web.add_argument("--port", type=int, default=None)

    reconcile = subparsers.add_parser(
        "reconcile", help="compare local positions against the broker, and resolve"
    )
    reconcile.add_argument("--engine", default=None, help="limit to one engine")
    reconcile.add_argument(
        "--adopt",
        action="store_true",
        help=(
            "take the broker as the truth and close local records it does not "
            "have. Without this the command only reports."
        ),
    )

    backtest = subparsers.add_parser("backtest", help="replay a strategy")
    backtest.add_argument("--symbol", default="BTC_USD")
    backtest.add_argument("--bars", type=int, default=2000)
    backtest.add_argument("--warmup", type=int, default=300)
    backtest.add_argument("--balance", type=int, default=100_000)
    backtest.add_argument("--seed", type=int, default=7)
    backtest.add_argument(
        "--min-reward",
        type=float,
        default=1.5,
        help=(
            "reward-to-risk a signal must offer. The default is the live policy, "
            "which forbids the high-strike-rate/sub-1R family outright — lower it "
            "to measure that family rather than to trade it."
        ),
    )
    backtest.add_argument(
        "--spread-bps",
        type=float,
        default=2.0,
        help=(
            "full spread across a round trip, in basis points of price: bars "
            "are mid, a buy fills at mid + half and a sell at mid - half. "
            "CORRECTED 2026-08-30 -- this previously read \"EURUSDm quotes "
            "about 8 points, which is ~6.9bp\", which divided pips where it "
            "should have divided points. Eight MT5 points is 0.8 pips = "
            "0.00008, and on EURUSD at 1.16 that is 0.69bp, not 6.9. "
            "Confirmed against the live demo feed: EURUSDm quotes 0.8 pips. "
            "The 2.0 default is therefore about 3x the real major spread -- "
            "conservative, which is the right direction, but it was described "
            "as optimistic and it is not. Anyone who took the 6.9 figure from "
            "this text and passed it in charged TEN times the true spread. "
            "NOTE this is one constant for the whole run and cannot express "
            "hour-of-day widening, which is what decides any strategy trading "
            "the 17:00 New York rollover."
        ),
    )
    backtest.add_argument(
        "--min-score",
        type=float,
        default=55.0,
        help=(
            "score a signal must reach to be traded. The default is the live "
            "limit; lowering it answers whether the score predicts anything, by "
            "trading the setups it would otherwise have refused."
        ),
    )
    backtest.add_argument(
        "--strategy",
        default="all",
        choices=[
            "all",
            "trend",
            "breakout",
            "reversion",
            "smc",
            "purepa",
            "crt",
            "patterns",
            "rsi2",
            "regime",
            "regime+trend",
            "purepa2",
            "liquidity",
            "smc2",
            "crt2",
            "patterns2",
            "tsmom",
            "donchian",
            "bollinger",
            "macd",
            "adx_trend",
            "rf",
        ],
    )
    backtest.add_argument(
        "--commission-bps",
        type=float,
        default=0.0,
        metavar="BPS",
        help=(
            "commission per side, in basis points of notional, charged on top of "
            "the spread. Zero by default, which is correct for a venue that bills "
            "entirely through the spread and wrong for one that does not — the "
            "report flags every run that leaves it there. 10 is a typical crypto "
            "taker fee"
        ),
    )
    backtest.add_argument(
        "--permutations",
        type=int,
        default=0,
        metavar="N",
        help=(
            "score the run against N replays of its own bars in shuffled order. "
            "The shuffle keeps the return distribution, the volatility and the "
            "calendar and destroys only the sequence, so a strategy that still "
            "scores was never reading a trend. 19 is the fewest that can reach "
            "p<0.05; 99 for p<0.01. Costs one full backtest per permutation"
        ),
    )
    backtest.add_argument(
        "--min-lot-risk-cap",
        type=float,
        default=None,
        help=(
            "let an account too small for its target size take the venue's "
            "minimum lot, while a stop-out on that lot costs no more than this "
            "fraction of equity. Off by default"
        ),
    )
    backtest.add_argument(
        "--source-timeframe",
        default="H1",
        help=(
            "the stored timeframe to replay. Longer timeframes are resampled "
            "from it, so a daily strategy replayed from H1 spends a year of "
            "hourly bars on warmup; --source-timeframe D1 spends 253 daily ones"
        ),
    )
    backtest.add_argument(
        "--max-drawdown",
        type=float,
        default=0.15,
        help=(
            "fraction below the equity high-water mark that stops new trades. "
            "The default is the live policy. A strategy whose own validated "
            "drawdown exceeds it is locked out after its first bad run rather "
            "than measured, so raise it to measure — not to trade."
        ),
    )
    backtest.add_argument(
        "--skip-recent",
        type=int,
        default=0,
        help=(
            "end the run this many bars before the latest stored bar. Use it to "
            "score a strategy on a window that had no part in selecting it; "
            "0 (the default) ends at the most recent bar."
        ),
    )
    backtest.add_argument(
        "--target-exposure",
        type=float,
        default=None,
        help=(
            "hold this multiple of equity as notional instead of sizing from the "
            "stop. For a strategy whose exit is a condition rather than a price, "
            "the stop is a distant backstop and sizing against it produces a "
            "position too small to be the strategy. Omit to keep stop-based sizing."
        ),
    )
    backtest.add_argument(
        "--source",
        default="synthetic",
        choices=["synthetic", "db"],
        help="db reads real bars fetched by 'apex fetch'",
    )

    fetch = subparsers.add_parser("fetch", help="download candles into the database")
    fetch.add_argument("--symbol", default="EUR_USD")
    fetch.add_argument("--timeframe", default="H1")
    fetch.add_argument("--days", type=int, default=0, help="0 uses a default per timeframe")
    fetch.add_argument("--credentials", default="OANDA_PRACTICE")
    fetch.add_argument("--live", action="store_true", help="use the live environment")
    return parser


def main(argv: list[str] | None = None) -> int:
    # Before anything that might import a model. Django populates its app
    # registry at import time and refuses to define a model class before setup,
    # so an entry point that is not manage.py has to do this first — and doing
    # it here means every command gets it without having to remember.
    configure()

    args = build_parser().parse_args(argv)
    asynchronous = {
        "trade": cmd_trade,
        "fetch": cmd_fetch,
        "check": cmd_check,
        "smoke-test": cmd_smoke_test,
        "web": cmd_web,
        "backtest": cmd_backtest,
        "reconcile": cmd_reconcile,
    }
    try:
        if args.command == "init-db":
            return cmd_init_db(args)
        return asyncio.run(asynchronous[args.command](args))
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        # One line, not a traceback. An operator running this at 3am needs the
        # sentence, and the traceback is in the log.
        log.exception("command_failed", command=args.command)
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
