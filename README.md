# Apex

A multi-engine algorithmic trading system. Three independent engines — forex,
equities and crypto — each with its own broker, calendar and instrument
universe, sharing one risk model and one web control plane.

Built on the premise that **the edge is in execution, risk control and cost
modelling, not in the setup**. The strategies here are deliberately
conventional. What is not conventional is the amount of machinery devoted to
making sure a backtest cannot lie, a position cannot be sized wrongly, and a
stop cannot be widened.

---

**New here?** [Tutorial: the whole lifecycle](#tutorial-the-whole-lifecycle) is
the complete path — install, connect an account, choose which engines trade,
start, watch, stop — with a troubleshooting table at the end.

## Status

Live on an Exness **demo** account (476178639), two engines running under a
watchdog that restarts them and survives reboot. **Nothing has been traded with
real money.**

| | |
|---|---|
| Tests | 1,378 passing |
| Linting | `ruff` clean |
| Python | 3.12+ |

### What is running, as of 2026-08-25

| engine | state | instruments | strategies | size |
|---|---|---|---|---|
| **crypto** | live, real orders | `ETH_USD` (+4 altcoins armed but `trade_mode: DISABLED` at the venue) | `regime_trend`, `trend_pullback`, `tsmom`, `donchian` | 2 slots × 0.5× equity |
| **stocks** | live, real orders | 10 US names | `regime_trend`, `tsmom`, `donchian` | 3 slots × 0.10× equity |
| **forex** | disabled | — | — | — |

BTC was removed from the crypto book on 2026-08-25 — not on performance (it is
the better instrument) but because its 0.01 minimum lot is $807 of notional,
which sets the account floor at ~$3,200. ETH's floor is ~$250.

### What the research says

Read this before adding anything. Roughly 2,400 backtest cells across six
independent tests, and the only thing that has ever survived a walk-forward is
`regime_trend` on crypto — and it is 2/5 on wider testing.

| tested | cells | result |
|---|---|---|
| crypto, 7 coins × 14 strategies × 5 windows | 490 | 0 clean sweeps; SOL failed its own 8-window retest at 6/8 |
| US stocks, 17 strategies × 10 symbols | 810 | 137 windows beat buy-and-hold against **405 expected by chance** |
| overnight effect, every tradeable CFD | 89 | mean edge −7.06 bp/day against 25.83 bp of cost |
| cross-sectional momentum, 70 names | 8 parameter sets | 16/32 windows — exactly a coin flip |
| metals, literature rules on daily bars | 48 | gold's own Calmar (2.67) beats both rules |
| counter-trend family at a workable RR gate | 200 | `rsi2`: 63.9% win rate, −$120,495 |

The mechanism behind every equity and metals failure is the same: those assets
drift upward with shallow drawdowns, and every strategy here is a trend or
downside-protection rule that needs violent drawdowns to pay. BTC's benchmark
drawdown is 52%; gold's is 18%; AAPL just goes up.

**Buy-and-hold beat 83% of everything tested.** If a strategy shows a profit,
check it against the benchmark column on `/strategies` before believing it.

---

## Tutorial: the whole lifecycle

Everything below is a complete path from a fresh checkout to a running system
and back to a clean stop. Read it once in order; after that, the four commands
in "Daily operation" are all you need.

### 1. Install

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
cd ~/newpro
uv sync --all-extras          # --all-extras: broker SDKs AND the dev group
uv run apex init-db           # create or upgrade the database schema
```

### 2. Prove it works without touching a broker

```bash
uv run apex backtest                                      # the decision pipeline
uv run apex --config config/demo.yaml trade --cycles 5    # five loop iterations
```

`config/demo.yaml` is paper mode against the simulated broker: no credentials,
no venue, nothing at risk. If those two commands work, the machinery is sound
and everything after this is configuration.

### 3. Give it an account

Credentials never appear in a config file. The config names a **reference**, and
the reference resolves to environment variables in `.env`:

```bash
# .env — git-ignored, never committed
APEX_EXNESS_DEMO_LOGIN=476178639
APEX_EXNESS_DEMO_PASSWORD=your-password
APEX_EXNESS_DEMO_SERVER=Exness-MT5Trial9
```

The engine points at the reference by name:

```yaml
    broker:
      kind: mt5
      credentials_ref: EXNESS_DEMO     # -> APEX_EXNESS_DEMO_*
      symbol_suffix: "m"               # Exness suffixes every symbol
```

Verify before anything trades. Neither command places an order:

```bash
uv run apex --config config/exness-demo.yaml check        # config + connectivity
uv run apex --config config/exness-demo.yaml smoke-test   # one adapter, for real
```

`smoke-test` asks the venue what kind of account this is and **refuses to
continue if the config says `demo` and the account is real.** The account type
is never taken from the file.

### 4. Decide which engines trade

This is the part to be deliberate about. Three switches, from least to most
cautious.

**To disable an engine** — it is not built, holds no broker connection, and logs
`engine_disabled` at startup:

```yaml
engines:
  forex:
    enabled: false
```

**To activate an engine in observation mode** — it evaluates, scores, sizes,
refuses and records exactly as it would live, and stops at the order. Per
engine, so the book beside it keeps trading for real. This is how a new book
should always start:

```yaml
  stocks:
    enabled: true
    dry_run: true
```

**To activate an engine for real orders:**

```yaml
  crypto:
    enabled: true
    dry_run: false
```

**To put the whole process on paper regardless of the above** — every engine
gets the simulated broker, because the safe reading of an ambiguity is the one
that cannot lose money:

```yaml
mode: paper       # paper | demo | live
```

An enabled engine also needs at least one enabled strategy and (except for
`kind: stocks`) at least one instrument. The config validator refuses anything
else at startup rather than looping forever without proposing a trade.

After any change, restart — see step 6.

> **`APEX_MODE` in the environment overrides `mode:` in the file.** If an engine
> unexpectedly logs `paper_mode_substituting_simulated_broker`, that variable is
> why. `apex-up` unsets it before launching for this reason.

### 5. Start the project

Four processes come up in order — the Wine-hosted MT5 terminal, the rpyc bridge
to it, the dashboard, the trader — each verified before the next starts:

```bash
./apex-up               # start everything, then stream the trader log
./apex-up --detach      # start everything and return to the shell
./apex-up --no-trade    # everything except the trader
```

Under the watchdog, which is how it normally runs, use `botctl` instead. It
writes the enable flag that permits the watchdog to restart the stack, and for
apex that flag is persistent, so the stack comes back after a reboot:

```bash
botctl start apex
```

**Confirm it is actually up and armed:**

```bash
./apex-up --status
cat ~/.botctl/apex.enabled            # must print: persistent
grep -c "cycle_failed\|halted" run/trader.log     # must print: 0
```

### 6. Watch it

```bash
tail -f run/trader.log                              # decisions, refusals, fills
grep -v signal_refused run/trader.log | tail -20    # the interesting lines only
```

The dashboard is at **http://127.0.0.1:8080**. No account exists until you make
one: register at `/register`, and the first account registered becomes admin.
`/strategies` is the page that answers whether any of this is working — it puts
each strategy beside what simply holding the same instrument would have
returned.

### 7. Stop the project

```bash
botctl stop apex        # disarm + stop: the watchdog will NOT restart it
./apex-up --stop        # stop trader + dashboard only; watchdog WILL restart
```

**Use `botctl stop` before running any script that talks to MT5.** Two clients
cannot share one terminal — the second takes the session, and the trader starts
reading *"MT5 returned no account information"* and halts after five cycles.
`./apex-up --stop` does not disarm, so the watchdog brings the trader back
within about thirty seconds, straight into the collision.

```bash
botctl stop apex
... run your script ...
botctl start apex
cat ~/.botctl/apex.enabled     # persistent
```

The MT5 terminal and bridge are deliberately left running by `--stop`: they are
shared and slow to restart. A reboot clears everything.

### 8. Shut down completely

```bash
botctl stop apex
pkill -f mt5linux ; pkill wineserver      # terminal and bridge too
```

### Daily operation, once set up

```bash
botctl status                       # what is armed and running
./apex-up --status                  # the four processes
grep -v signal_refused run/trader.log | tail        # what it has been doing
tail bot_logs/apex_regime_exit.log  # positions that closed, with R and reason
```

### When something is wrong

| symptom | cause | fix |
|---|---|---|
| `MT5 returned no account information`, then a halt | a second client took the MT5 session | stop the other client; `botctl stop apex && botctl start apex` |
| `engine_disabled` for an engine you wanted | `enabled: false` | set it true, restart |
| `paper_mode_substituting_simulated_broker` | `APEX_MODE` set in the environment | `unset APEX_MODE`, restart |
| every signal `low_score` | `min_score` unset, defaulting to 55 | set it explicitly for that engine |
| every signal `size_below_minimum` | account below the venue's lot floor | fund it, or set `minimum_lot_risk_cap_pct` |
| every signal `max_positions` | the book is simply full | nothing — this is normal |
| `unknown_instrument_in_fills` | a symbol was removed while it still had open positions | re-add it, let the ledger record the closes, then remove |
| engine halts on `N missing_at_broker` | positions closed outside the engine | restart: the ledger records the closes at startup and clears it |
| stack gone after a reboot | never armed with `botctl start` | `botctl start apex` |

---

## Running the program

### Install

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
cd newpro
uv sync --all-extras          # --all-extras also installs the broker SDKs
```

`uv sync --extra brokers` alone drops the dev group; use `--all-extras`.

### See it working in two minutes

```bash
uv run apex init-db                                   # create the schema
uv run apex backtest                                  # the decision pipeline
uv run apex --config config/demo.yaml trade --cycles 5   # the trader loop
uv run apex --config config/demo.yaml web             # the dashboard
```

`config/demo.yaml` is a working paper-mode configuration: one engine, two
strategies, the simulated broker, no credentials. **`config/config.yaml` will
not start a trader as shipped** — every engine there is `enabled: false` with an
empty strategy list, which is the correct default for a system that can place
live orders, and the config validator refuses an enabled engine with no enabled
strategy rather than looping forever without proposing anything.

### Starting everything at once

The four pieces above — terminal, bridge, dashboard, trader — come up together
with one command:

```bash
./apex-up                # start everything, then stream the trader
./apex-up --detach       # start everything and return to the shell
./apex-up --status       # report what is running, change nothing
./apex-up --stop         # stop the trader and the dashboard
./apex-up --no-trade     # everything except the trader
```

It is idempotent: a piece already up is left alone. Two MT5 terminals on one
prefix corrupt each other's state, and two traders on one account both act on
the same signal, so the process table is checked as well as the pidfiles — a
trader started by hand is found and reported rather than duplicated.

The order is the point. The terminal must reach `authorized` before the bridge
is worth starting, the bridge must listen before the adapter can connect, and
the read-only smoke test must pass before a loop is allowed to place orders. A
failure at any step stops the sequence there and says which one.

Three defaults it applies, each of which is a bug it is there to prevent:

- **`APEX_MODE` is dropped from the environment.** `.env` sets it to `paper` for
  the default config, and left in place it silently overrides `mode: demo` — the
  trader runs, logs cycles, and never contacts the venue. That failure looks
  exactly like a quiet market until you notice no orders exist.
- **The demo account gets its own ledger**, `apex-exness.db`. The equity history
  in `apex.db` belongs to a simulated $100,000 book, and the drawdown breaker
  measures against the peak it finds there: a $10,000 account inherits a 90%
  drawdown it never had, and every entry is refused for it.
- **Postgres is used only if it is listening.** Otherwise SQLite, so a first run
  needs no container, and the fallback is announced rather than silent.

Logs land in `run/`; state in `run/*.pid`. Override with `APEX_UP_CONFIG`,
`APEX_UP_DB_FILE`, `APEX_UP_BRIDGE_PORT`, `APEX_UP_WINEPREFIX`, `APEX_UP_WORKER`.

### The full walkthrough

#### 1. Create the database

```bash
uv run apex init-db
```

SQLite at `./apex.db` by default, so a first run needs no container. A thin
wrapper over `python manage.py migrate` — thin so that there is one way to build
this schema rather than two that can drift, and so anyone who knows Django can
run the underlying command and get exactly the same thing.

Through migrations rather than a create-everything shortcut even in development,
so the version stamp exists from the first run: a database built without one
cannot be migrated later without being stamped by hand.

**Already have a database from before this system used Django?** Do not run
this — it will refuse, and rebuilding would throw away the equity history the
drawdown breaker measures against. See
[Upgrading a database from before Django](#upgrading-a-database-from-before-django).

For PostgreSQL:

```bash
docker compose up -d
export APEX_DATABASE_URL=postgresql://apex:apex@localhost:5432/apex
uv run apex init-db
```

#### 2. Check the wiring

```bash
uv run apex --config config/demo.yaml check
```

```
config      ok — environment=dev, mode=paper
database    ok — sqlite:///./apex.db
schema      ok
engines     1 configured: forex
```

Changes nothing, exits non-zero on failure. Run it before a deploy and after
one — it answers the two questions that make a start fail.

#### 3. Watch the decision pipeline

```bash
uv run apex backtest --bars 3000
```

```
  BTC_USD · 3000 H1 bars (synthetic) · all
  ────────────────────────────────────────────────────────────
  17 trades over 112 days
  return -1.84%, max drawdown 6.53%, win rate 47.1%
  cycles run          2700
  signals generated   104
  refused by risk control:
    duplicate_position           48
    low_score                    36
    opposing_position             3
  ! synthetic random-walk data — no edge exists in it to find, so this
    result says nothing about the strategy
```

Three strategies proposed 104 setups; risk control refused 87 with named
reasons; 17 became trades. **The return figure means nothing** — the data is a
random walk with no edge in it. It proves the pipeline runs and nothing more.

| Flag | Default | |
|---|---|---|
| `--symbol` | `BTC_USD` | any registered instrument |
| `--bars` | `2000` | H1 bars to replay |
| `--warmup` | `300` | bars stepped through before trading is allowed |
| `--strategy` | `all` | `all`, `trend`, `breakout`, `reversion` |
| `--source` | `synthetic` | `db` reads real bars fetched below |
| `--balance` | `100000` | starting equity |

#### 4. Run the trader

```bash
uv run apex --config config/demo.yaml trade --cycles 5
```

```
mode=paper  engines=forex
paper mode — no real broker will be contacted
  forex: 5 cycles, 0 commands, stopped cleanly
```

Each iteration, in this order:

1. **Drain the command queue.** An operator who pressed "pause" wants it
   honoured before the next entry, not after it.
2. **Reconcile** on a schedule. Disagreement with the broker halts the engine.
3. **Run one cycle**, which manages open positions before considering new ones.
4. **Persist** signals accepted and refused, the account snapshot, position
   changes and the equity peak — in one transaction.
5. **Sleep** until the next tick.

`--cycles 0` (the default) runs forever. `--worker NAME` identifies the process
when claiming commands, so two traders during a deploy cannot both execute the
same one.

**A failing cycle does not stop the loop.** It is logged and counted; five in a
row halt the engine with a critical notification. An engine that exits on the
first transient error is down every time a venue hiccups, and the positions it
was managing are then unmanaged.

#### 5. Run the dashboard

In a second terminal:

```bash
uv run apex --config config/demo.yaml web
```

Then at `http://127.0.0.1:8080`:

1. **Register.** The first account becomes an administrator; every later account
   starts as a **viewer** and has to be promoted deliberately. Someone has to be
   able to act on a fresh deployment, and an open registration form that grants
   control of a trading system is not a registration form.
2. **Sign in.**
3. **Overview** shows engine status and last heartbeat, open positions,
   unacknowledged alerts, and — the part that gets used most — **why nothing
   traded**, as a count of risk-control refusals by reason.
4. **Control** (operator role or above) starts, stops, pauses and resumes
   engines, and flattens positions. Pausing is not stopping: a paused engine
   keeps managing open positions and only stops opening new ones. Flattening
   everything requires typing `FLATTEN` — a dialog gets dismissed by reflex.
5. **Admin** at `/admin`, for the admin role only. See [The admin](#the-admin).

An account can also be made from the command line, which is what a deployment
with no browser in front of it does:

```bash
uv run python manage.py createsuperuser --email you@example.com
```

#### 6. Watch them talk to each other

With both running, press **pause** on the control page. The trader picks it up
on its next cycle:

```
[info] command  engine=forex kind=pause_engine
```

and the command row moves to `completed`, stamped with the worker that claimed
it and the user who asked:

```bash
$ sqlite3 apex.db "select kind, status, claimed_by from commands"
pause_engine|completed|trader
```

**The web process never touches a broker.** It writes a row; the trader claims
and executes it. A web request cannot block on a venue, a crashed web process
cannot leave a half-sent order, and every action records who asked and when.

`trade` and `web` are separate processes sharing only the database — a crashed
dashboard cannot take the trader down, and a slow web request cannot delay a
risk check.

### Backtesting on real market data

```bash
export APEX_OANDA_PRACTICE_API_KEY=your-practice-token
export APEX_OANDA_PRACTICE_ACCOUNT_ID=101-004-xxxxxxx-001

uv run apex fetch --symbol EUR_USD --timeframe H1 --days 365
uv run apex backtest --source db --symbol EUR_USD --bars 8000 --warmup 400
```

A practice token is enough — OANDA serves the same candles to both
environments. `fetch` **resumes from the last stored bar**, not the requested
date, so an interrupted backfill continues by running the same command again;
the overlap that creates is absorbed by an upsert rather than duplicating.

Omitting `--days` picks a span scaled to the timeframe: 30 days for M1, three
years for H1, ten for D1. Two years of M1 is 750,000 candles and 150 requests.

### Command reference

| Command | What it does |
|---|---|
| `apex init-db` | Create or upgrade the schema |
| `apex check` | Validate config and connectivity, change nothing |
| `apex smoke-test` | Prove one adapter against a real demo account |
| `apex backtest` | Replay strategies over synthetic or stored data |
| `apex fetch` | Download candles into the database |
| `apex trade` | Run the engines |
| `apex web` | Serve the dashboard |

Every command takes `--config PATH`, defaulting to `config/config.yaml`.

Schema and account work goes through Django directly, because that is where a
Django developer will look for it:

| Command | What it does |
|---|---|
| `manage.py migrate` | What `apex init-db` wraps |
| `manage.py makemigrations apex` | After changing a model |
| `manage.py createsuperuser` | The first account, without a browser |
| `manage.py changepassword EMAIL` | Reset a password |
| `manage.py adopt_legacy_database` | Take over a pre-Django database — see [Upgrading](#upgrading-a-database-from-before-django) |
| `manage.py shell` | A REPL with the models loaded |

### Environment variables

| Variable | Purpose |
|---|---|
| `APEX_DATABASE_URL` | Connection string. Defaults to `sqlite:///./apex.db` |
| `APEX_OANDA_PRACTICE_API_KEY` | OANDA token, for `fetch` and the forex engine |
| `APEX_OANDA_PRACTICE_ACCOUNT_ID` | OANDA account |
| `APEX_ALPACA_PAPER_API_KEY` / `_API_SECRET` | Alpaca, for the equities engine |
| `APEX_EXNESS_DEMO_LOGIN` / `_PASSWORD` / `_SERVER` | MetaTrader 5 |

Names follow `APEX_{credentials_ref}_{FIELD}`, where `credentials_ref` is the
value in the engine's `broker` block. One deployment can hold several accounts
of the same broker by giving each its own ref.

Copy `.env.example` and fill it in. Credentials never go in a config file — the
schema has nowhere to put them, by design.

### Connecting an MT5 broker (Exness)

Exness is reached through the MT5 adapter, and three things are worth knowing
before you try.

**The vendor package only runs on Windows.** `MetaTrader5` drives a *running*
terminal over IPC — no headless mode, no REST — and is published for Windows
only. Wherever it runs, the terminal has to be open, logged in, and "Algo
Trading" enabled. Everything else — `apex web`, the database, backtests — runs
wherever you like; the two processes share only a database.

On Linux, the terminal runs under Wine and is reached over a bridge instead:

```yaml
broker:
  kind: mt5
  credentials_ref: EXNESS_DEMO
  bridge:
    host: localhost
    port: 18814
```

`mt5linux` runs an RPyC server *inside* the Wine prefix, where a Windows Python
can import the real package, and hands back an object with the vendor module's
method names and constants. The adapter cannot tell the difference, which is the
whole point — but it is a transport, not a simulator: the terminal is real, the
account is real, and an order sent through it reaches the venue exactly as one
sent from Windows would.

Install it with `uv sync --extra mt5-bridge`, and start both halves before the
trader — the terminal alone is not enough:

```bash
export WINEPREFIX=~/.wine3 DISPLAY=:0
wine "C:\Program Files\MetaTrader 5\terminal64.exe" /portable &
wine "C:\users\$USER\AppData\Local\Programs\Python\Python310\python.exe" \
     -m mt5linux -p 18814 &
```

One prefix, one terminal, one account, one port. Two engines that must trade
different accounts need two bridges, because the port *is* the account — and
pointing both at one port gives them the same one while the config still reads
as two.

Calls are serialised onto the bridge's socket. An RPyC connection is one socket
carrying request and response frames, and the adapter dispatches through a
thread pool; without the lock two calls in flight could return each other's
answers. It costs concurrency the terminal never had — MT5 serialises on one IPC
channel regardless.

**Use `mode: demo`.** `paper` substitutes the simulator and never contacts a
venue; `live` is real money. Demo is the one that submits real orders to an
unfunded account.

MT5 is the one venue where demo and live are not different endpoints — they are
different *servers*, named by `APEX_..._SERVER`, and a typo there is caught by
nothing: the login succeeds and the only difference is whose money moves. So the
adapter asks the account directly at connect time and compares
`ACCOUNT_TRADE_MODE` against the configured mode. A `demo` run against a funded
account stops before a symbol is resolved, let alone an order sent — and a `live`
run against a demo account stops too, because months of results that mean nothing
is its own kind of failure.

**Symbols are renamed per account.** The domain says `EUR_USD`; the account says
`EURUSD`, `EURUSDm` or `EURUSD.raw`, and the suffix selects a different contract
with a different contract size. The adapter builds the mapping at connect time
from the symbols the terminal actually publishes, refuses to guess when the match
is ambiguous, and cross-checks every mapped symbol's base and quote currency
against the instrument before trading it — which is what stops `BTC_USD`
resolving to `BTCUSDT`. Inference is a convenience; pin it for live trading:

```yaml
mode: demo

broker:
  kind: mt5
  credentials_ref: EXNESS_DEMO
  symbol_suffix: "m"          # inferred and logged if omitted
  symbol_overrides:           # for names no rule will produce
    BTC_USD: BTCUSD.pro
```

Instruments stay canonical (`BTC_USD`) everywhere above the adapter. Anything
listed must be visible in Market Watch, or startup names it and stops.

---

---

## Adding a broker account

Credentials never live in the config. The config names a **reference**; the
reference resolves to environment variables, which live in `.env` (git-ignored).

**1. Put the credentials in `.env`.** The variable names are
`APEX_<REFERENCE>_*`, upper case:

```bash
# .env — never committed
APEX_EXNESS_DEMO_LOGIN=476178639
APEX_EXNESS_DEMO_PASSWORD=...
APEX_EXNESS_DEMO_SERVER=Exness-MT5Trial9
```

Per broker kind, the required variables are:

| broker | variables |
|---|---|
| `mt5` | `_LOGIN`, `_PASSWORD`, `_SERVER` |
| `oanda` | `_API_KEY`, `_ACCOUNT_ID` |
| `alpaca` | `_API_KEY`, `_API_SECRET` |
| `simulated` | none (`_ACCOUNT_ID` optional) |

**2. Point an engine at the reference** in `config/exness-demo.yaml`:

```yaml
  crypto:
    broker:
      kind: mt5
      credentials_ref: EXNESS_DEMO      # -> APEX_EXNESS_DEMO_LOGIN, etc.
      symbol_suffix: "m"                # Exness suffixes every symbol
      bridge:
        host: localhost
        port: 18814
```

**3. Verify before trading.** `check` validates config and connectivity and
changes nothing; `smoke-test` proves one adapter against the real account:

```bash
uv run apex --config config/exness-demo.yaml check
uv run apex --config config/exness-demo.yaml smoke-test
```

Both refuse to proceed if `mode: demo` is set and the account reports itself as
real — the account type is verified at the venue, not taken from the config.

**To add a second account**, add a second reference (`APEX_EXNESS_LIVE_LOGIN`,
…) and give an engine `credentials_ref: EXNESS_LIVE`. Engines are independent:
each carries its own broker, credentials, calendar, instruments and risk state,
so two engines can trade two accounts in one process.

---

## Choosing which engines trade

Three switches, in increasing order of caution.

**`enabled`** — whether the engine is built at all. A disabled engine holds no
broker connection and logs `engine_disabled` at startup.

```yaml
engines:
  forex:
    enabled: false      # not built, not connected, not running
  crypto:
    enabled: true       # live
```

**`dry_run`** — the engine decides everything and submits nothing. It scores,
sizes, refuses and records exactly as it would live, and stops at the order.
This is how a new book is watched before it is trusted with an account, and it
is **per engine**, so the book beside it keeps trading for real:

```yaml
  stocks:
    enabled: true
    dry_run: true       # evaluates and records; places no orders
```

**`mode`** at the top of the file — the whole process. `mode: paper` substitutes
the simulated broker for every engine regardless of what each says, because the
safe reading of an ambiguity is the one that cannot lose money:

```yaml
mode: demo    # paper | demo | live
```

Note `APEX_MODE` in the environment overrides this file, which is why `apex-up`
unsets it before launching. If an engine unexpectedly reports
`paper_mode_substituting_simulated_broker`, that variable is why.

After changing any of these, restart the stack:

```bash
./apex-up --stop && ./apex-up --detach
```

If the watchdog is managing apex, use `botctl` instead — see below.


---

## Operating it day to day

The stack is four processes: a Wine-hosted MT5 terminal, an rpyc bridge to it,
the trader, and the dashboard. `./apex-up` brings all four up in order and
verifies each before starting the next.

```bash
./apex-up              # start everything, then stream the trader log
./apex-up --detach     # same, without holding the terminal
./apex-up --status     # what is up
./apex-up --stop       # stop trader + dashboard; leaves terminal and bridge
```

**Under the watchdog**, which is how it normally runs, use `botctl` instead —
it writes the enable flag that lets the watchdog restart the stack:

```bash
botctl start apex      # arm + start; survives reboot
botctl stop apex       # disarm + stop
botctl status
```

**`apex-up --stop` does not disarm.** The watchdog will restart the stack within
about 30 seconds, which is what you want normally and is a trap when you are
about to run a script that needs the MT5 session. Two clients cannot share one
terminal: the second takes the session and the trader starts reading *"MT5
returned no account information"*, halting after five cycles. Before any script
that touches the bridge:

```bash
botctl stop apex       # not ./apex-up --stop
... run the script ...
botctl start apex
cat ~/.botctl/apex.enabled     # must say "persistent"
```

### The dashboard

`http://127.0.0.1:8080`, started by `apex-up`. **No account exists until you
create one** — register at `/register`, and the first account registered becomes
admin.

| page | what it answers |
|---|---|
| `/` | account, engines, what is open |
| `/positions` `/trades` | the record |
| `/strategies` | **each strategy against what holding the same instrument would have returned** |
| `/signals` | proposals *including refusals* — "why is nothing trading" |
| `/equity` `/health` | curve, heartbeats |
| `/control` | pause an engine, flatten everything |

Bound to localhost deliberately: `/control/flatten` closes every open position,
so a network-reachable dashboard is a network-reachable kill switch. To reach it
elsewhere, tunnel rather than rebind:

```bash
ssh -L 8080:127.0.0.1:8080 user@host
```

### Traps worth knowing

**Removing an instrument that still has open positions deadlocks the engine.**
Its symbol stops resolving, so its closing deals are skipped as
`unknown_instrument_in_fills`, the records never close, and reconciliation halts
at startup on a mismatch — which only fill-recording could clear, and a halted
engine no longer records fills. Close the positions, let the ledger write them,
*then* remove the symbol.

**MT5 returns nothing rather than what it has** when asked for more bars than
its max-bars setting, or when a symbol was selected moments ago. A symbol with
seven years of history reads as empty. Requests must walk a ladder — see
`tools_export_mt5_bars.py`.

**Minimum lots set the account floor.** A minimum lot is a fixed notional, so on
a small account it is leverage rather than a small position. ETH's 0.10 lot is
~$250; at `target_exposure: 0.5` that needs ~$500 of equity, or ~$250 with
`minimum_lot_risk_cap` allowing the minimum while a stop-out stays survivable.
Below that the risk manager refuses, and the refusal is correct.


## Architecture

Dependencies run one way only:

```
web · storage        Django: views, templates, models, migrations, admin
      ↓
   backtest
      ↓
  application        engine cycle, portfolio, reconciler, trade manager, ledger
      ↓
   adapters          brokers, market data, calendars, event sources
      ↓
    ports            protocols — the only thing the layers above name
      ↓
   domain            pure trading logic. stdlib only.
```

`tests/unit/test_architecture.py` walks the AST of every module and fails the
build on a violation. It enforces five rules:

- **The domain imports nothing but stdlib** (plus `pydantic`, `apex.errors`,
  `apex.timeutil`). No database, no HTTP, no clock.
- **Vendor SDKs appear only under `adapters/`.** Swapping a broker touches one
  directory.
- **Django appears only under `storage/` and `web/`.** The same rule, for the
  framework. Everything below was built and tested before a database existed and
  has to stay runnable that way — a QuerySet in the risk manager would mean the
  engine could no longer be driven by a fixture, and that testability is what
  everything else here rests on.
- **Ports declare no implementations.** A port that imports its vendor has
  stopped being an abstraction.
- **Nothing calls the wall clock** outside `infra/clock.py`. Everything reads
  time from an injected `Clock`.

### Why it is shaped this way

**Backtest/live parity is structural, not aspirational.** The backtest runner
contains no trading logic — it advances a clock and calls the same
`Engine.run_cycle` the live process calls, on the same class, with the same risk
manager. There is no `if backtest:` anywhere, because there is nothing to branch
on: the difference is entirely in which adapters were constructed. A test drives
the engine by hand and asserts it reaches byte-identical state to the runner.

**Lookahead is impossible by construction, not by convention.** A `MarketView`
cannot contain a bar that has not closed — the constructor rejects it. Every
data read goes through the same truncation. Swing highs carry a `confirmed_at`
timestamp, because a swing is not visible until the bars that confirm it exist,
and a backtest that ignores that gap produces beautiful equity curves and loses
money live.

**Money is `Decimal`, statistics are `float`, and the boundary is policed.**
`to_decimal()` rejects a float outright. Indicators compute in float because
they are statistics; the one sanctioned crossing back is
`Instrument.to_price()`, which lands the value on the tick grid.

---

## The parts

### `domain/` — pure trading logic

| Module | What it holds |
|---|---|
| `money`, `types` | `Decimal` arithmetic, `Direction` vs `OrderSide`, timeframes with alignment |
| `instrument` | Contract specs. **Pip values are computed, never stored** |
| `bar`, `market` | Bars stamped with their *open* time; the point-in-time guarantee |
| `signal` | Ratio-based scoring, bounded at 100 by arithmetic rather than convention |
| `order` | Order → fill → position → trade lifecycle |
| `indicators/` | ATR, ADX, RSI, EMA/SMA, MACD, Bollinger, VWAP, swings, Fibonacci |
| `scoring/` | Reusable evidence components and scorecards |
| `strategies/` | Trend pullback, breakout, mean reversion |
| `risk/` | The sole sizing and veto authority |

### `application/` — orchestration

The cycle order is the design: **manage open positions before opening anything
new**, so a mid-cycle failure lands on the part that was about to add risk
rather than the part about to reduce it. One clock reading per cycle, so two
strategies cannot see different markets and produce signals that cannot be
ranked.

`Reconciler` compares our position record against the broker's. **Disagreement
halts trading** — every risk check is computed from that list, so a wrong list
makes every check wrong in the same direction.

`TradeManager` produces a *plan* — a list of intended actions — rather than
calling the broker. Every stop it proposes is discarded if it would widen.

`TradeLedger` drains executions from the venue and turns them into history:
fills, closed trades, closed positions, and the two risk counters the daily-loss
limit and consecutive-loss throttle are computed from. It runs *before*
reconciliation on every tick and at startup, so a stop that fired while the
process was down is recorded as the trade it was rather than surfacing as a
disagreement. Recording is idempotent — fills are re-fetched from an overlapping
window and deduplicated on the venue's own identifier, because losing one costs
a trade while repeating one costs nothing.

### `adapters/` — the outside world

Brokers: `simulated` (written first, the only venue whose behaviour is fully
known), `oanda`, `alpaca`, `mt5`. Data: `oanda`, `stored`. Calendars: forex,
US equity, crypto. Every one translates completely at its boundary — vendor
exceptions become this system's error taxonomy, vendor units become base-asset
units, and a missing field becomes `None` rather than zero.

### `storage/` — the Django app

Models, migrations, repositories and the admin, laid out where a Django
developer expects them.

**Every query in the system lives in `repositories.py`.** Nothing above it
writes a QuerySet — not tidiness, but what makes the query set auditable: a
stray `.filter()` in a view is how an unindexed scan over the bars table reaches
production, and how the dashboard comes to answer a question differently from
the report that answers it too.

**Two field types carry guarantees Django's stock ones do not.** `AmountField`
stores text on SQLite, because Django's `DecimalField` lands in a NUMERIC-affinity
column there and `1.10005` stops being `1.10005`; it also refuses a `float`
outright. `UTCTimestampField` refuses a naive datetime, where Django would warn
and store it under a guessed timezone. Nullable variants are separate types, so
"absent" and "zero" stay different facts to the type checker.

`database.py` is the async boundary. Django has no async transaction, so a unit
of work is a **synchronous function** run on a worker thread:

```python
def _persist() -> None:
    SignalRepository().add(row)
    AccountRepository().add(snapshot)

await database.run(_persist)
```

Everything inside is ordinary blocking Django that can be stepped through or
pasted into `manage.py shell`. Nothing inside may `await` — which is the point:
an `await` in the middle of a transaction is how a unit of work ends up half
applied.

### `web/` — the control plane

Django views and templates, server-rendered HTML, **no JavaScript and no build
step**. That is not minimalism for its own sake: this dashboard gets opened from
a phone during an incident, and a page that works before a bundle loads is a
page that works.

Sessions, CSRF, password hashing and the login flow are Django's rather than
hand-written — that was most of the point of the move. `UserRow` is a real
`AUTH_USER_MODEL` with `password` and `last_login` mapped by `db_column` onto the
existing `password_hash` and `last_login_at`, so the schema did not move and the
column names still say what they mean.

**Everything that acts is gated on one property.** `user.can_operate` is where
the boundary between looking and acting lives, so a template, a view and the
admin cannot disagree about where it is. Staff and superuser status are derived
from the role rather than stored, for the same reason: a second flag is a second
source of truth, and the two drift the first time someone is demoted in one
place and not the other.

**The web process never touches a broker.** Every operator action writes a row
to a command queue with a 10-minute expiry; the trader claims it on its next
cycle. A web request cannot block on a venue, a crashed web process cannot leave
a half-sent order, and every action records who asked and when.

---

## Configuration and secrets

Structure lives in `config/config.yaml` and is committed. **Credentials never
go there** — the schema has nowhere to put them, by design. They come from the
environment, named `APEX_{REF}_{FIELD}`:

```bash
APEX_DATABASE_URL=postgresql://apex:...@localhost/apex
APEX_OANDA_PRACTICE_API_KEY=...
APEX_OANDA_PRACTICE_ACCOUNT_ID=...
```

See `.env.example`. `mode` has no default and must be stated explicitly, because
the failure mode of a wrong default is unbounded and one-directional:

| Mode | Broker | Account | What it is for |
|---|---|---|---|
| `paper` | simulated, fed by stored bars | none | Reproducible dry runs. Nothing leaves the process. |
| `demo` | the configured adapter | the venue's practice account | Real submission, real rejections, no money. |
| `live` | the configured adapter | funded | The real thing. |

Three modes rather than a boolean because there are two independent questions —
does the run reach a venue, and is the account funded — and a single flag could
only answer one of them.

Which endpoint an adapter contacts follows from `mode` and nothing else. There is
deliberately no per-engine override: the flag that used to allow one was a second
source of truth for a fact with one answer per run, and the disagreement it
permitted was a dashboard reporting paper while a funded account traded.

Two consequences worth knowing. `mode: paper` with `kind: oanda` is legal and
substitutes the simulator — that is how one config file serves both a dry run and
a demo run without an engine block changing. The reverse is rejected: an engine
in `demo` or `live` mode may not use the simulated broker, because its invented
fills would land in the same trades table as real ones and be indistinguishable
afterwards.

### Database

PostgreSQL in production, SQLite for development and tests:

```bash
docker compose up -d
export APEX_DATABASE_URL=postgresql://apex:apex@localhost:5432/apex
uv run apex init-db
```

Money columns are `NUMERIC(28,12)` on PostgreSQL and **text** on SQLite —
SQLite's `NUMERIC` affinity is a 64-bit float, and 1.10005 stops being 1.10005.
The consequence is stated rather than hidden: amount columns cannot be ordered
or summed in SQL on SQLite, so repositories aggregate in Python.

---

## Development

```bash
uv run pytest              # 1,192 tests
uv run ruff check .
uv run mypy                # strict, src and tests
```

Tests are type-checked too. They are the executable specification of every
invariant here, and an untyped test can assert against a value nobody checked.

**Every test is named for the production failure it prevents.** If a test name
does not explain why the behaviour matters, it is not finished.

### Schema changes

```bash
uv run python manage.py makemigrations apex   # then read what it wrote
uv run apex init-db                           # or: manage.py migrate
```

The integration suite builds its database by applying the real migration rather
than by creating tables from the models, so a model changed without a migration
fails there rather than at deploy.

### The admin

```bash
uv run python manage.py createsuperuser --email you@example.com
```

At `/admin`, for the **admin role only**. Staff status is derived from the role
rather than stored, so there is no second flag to drift out of agreement with
it: an operator runs the trading controls at `/control` and is bounced from the
admin, and nobody has to remember to keep two fields in step.

**The defaults are inverted from Django's: everything is read-only unless there
is a reason it should not be.**

| | Tables | Why |
|---|---|---|
| Read-only | trades, fills, signals, positions, orders, account snapshots, risk events | History. Editing it in a form makes every report downstream a fiction, and the edit leaves no trace of itself. Deletion is off for the same reason. |
| Editable | instruments, engine state, commands | Operational. Queuing a command is exactly what the control panel does. |
| Acknowledge only | notifications | An alert can be marked seen; its text cannot be rewritten. |
| Absent | bars | Django's admin cannot register a model with a composite primary key, and that key on `(symbol, timeframe, timestamp)` is what makes a duplicate candle impossible at the storage layer. Worth more than a browsable table of millions of rows. |

Read-only means read-only at the server, not a hidden button: the add pages
return **403**, and the Add button is absent from the UI as well.

The user form has **no password field**, deliberately — anything typed there
would be written straight into the hash column as plaintext. Use
`manage.py changepassword`, which hashes.

`EngineStateRow.peak_equity` is editable and is worth a warning: lowering it
disarms the drawdown breaker precisely as effectively as the bug this system was
built to prevent. It is there because after a genuine deposit there is no other
way to correct it.

---

## Upgrading a database from before Django

This system used SQLAlchemy and Alembic before it used Django. The schema was
the same on both sides of that move — same tables, same columns, same
constraints — so an existing database is **adopted, not rebuilt**.

Rebuilding is worse than it sounds. The database holds the equity curve the
drawdown breaker measures against, the refusal history that answers "why is
nothing trading", and the trade record every performance figure is computed
from. Dropping it to save an afternoon throws away the only evidence of what the
system has done.

```bash
cp apex.db apex.db.backup                                  # first, always
uv run python manage.py adopt_legacy_database --dry-run    # says what it would do
uv run python manage.py adopt_legacy_database
```

```
schema matches the models
would create fills
would record apex.0001_initial as already applied
would apply Django's own migrations for real
would convert 0 password hash(es)
dry run — nothing was changed
```

Four steps, in order:

1. **Verify, column for column.** If anything has drifted it names the column
   and stops. Faking a migration against a schema that has moved records a state
   the database does not have, and the failure then surfaces on the *next*
   migration rather than this one.
2. **Create only what postdates the database.** A database stamped at an older
   migration is the ordinary case — it simply has not seen the tables added
   since.
3. **Record history.** `apex.0001_initial` is faked, because those tables are
   already there. Django's own migrations are applied for real: sessions,
   permissions and the admin log are genuinely new, and they are what the
   dashboard and the admin run on. `alembic_version` is dropped, because two
   migration histories over one schema is how a deployment applies one twice.
4. **Convert password hashes.** The old hasher wrote
   `$argon2id$v=19$m=65536,t=3,p=4$…`; Django writes the same string with its
   algorithm name in front, `argon2$argon2id$v=19$…`. Same algorithm, same
   parameters, same salt, same digest — **a prefix, not a rehash**, so every
   existing password keeps working and nobody is locked out of the control plane
   by an upgrade.

**Running it twice is refused**, not repeated. That matters more than it looks:
a second pass over an already-converted hash would prefix it twice and lock the
account out permanently, so the command checks for a Django-managed database
before touching anything.

`tests/integration/test_legacy_adoption.py` covers all of it, including a
pre-Django hash signing in successfully afterwards. It builds the legacy shape
*from the current models*, so it cannot pass against a schema that has since
drifted.

---

## Design decisions worth knowing before changing anything

**Scoring is a ratio.** Every component declares points earned *and* available;
the total is `100 × earned / available`. Overflow is arithmetically impossible.
Duplicate component names are rejected, so the same evidence cannot be counted
twice. And **every component must be able to score zero** — a component whose
maximum is guaranteed by the strategy's own entry conditions is a constant, not
a measurement. There is a parametrised test enforcing this.

**Risk and exposure are separate limits.** Risk is what is lost if the stop
fills; exposure is what is at stake if it does not. A tight stop lets a 1% risk
buy several times the account in notional, and it is the notional that gaps over
a weekend. When the exposure cap binds, the position is trimmed and the trim is
recorded.

**Currency concentration, not pair count.** Long EUR_USD, GBP_USD and AUD_USD is
three instruments and one bet: short the dollar. A per-pair limit lets all three
through.

**The fill model resolves every ambiguity against the position.** A bar has four
prices and no path. When a stop and a target are both in range, the stop fills.
A gap fills at the open, not at the level — `GAP_THROUGH_STOP` is a distinct
exit reason from `STOP_LOSS`, because collapsing them hides how much of a loss
was unavoidable slippage. Market orders fill at the *next* bar's open: an order
decided on a bar's close cannot also execute at that close.

**The equity high-water mark survives restarts.** An engine that re-seeds its
peak from current equity on startup believes it is at a new high — so a restart
silently disarms the drawdown breaker at exactly the moment a crash caused the
restart.

**Breakers stop entries, never exits.** A breaker that blocked closing would
trap the account in the conditions it fired for.

**Losing an execution costs a trade; repeating one costs nothing.** So the
ledger asks for fills from *before* the last one it recorded, every time, and
relies on a unique index over the venue's own fill id to collapse the repeats.
An exactly-correct window would be cheaper and would silently drop anything the
venue timestamped while the request was in flight.

**Reaching a venue and risking money are separate questions.** They were once
one flag, and the consequence was that a demo account could only be reached by
declaring the run live — so the declaration that should be hardest to make became
routine. `paper`/`demo`/`live` answers both questions independently, and no
engine can override which endpoint its adapter contacts. Where the venue can be
asked to confirm the answer, it is: MT5 reports `ACCOUNT_TRADE_MODE`, and a
mismatch with the configured mode stops startup.

**Reports refuse to produce figures the data cannot support.** No CAGR below a
year. Profit factor is `None` with no losses, not infinite. Drawdown is measured
on the equity curve, not on closed trades — a drawdown living entirely in open
positions never appears in a trade list, and that is the one that ends accounts.

---

## Known limitations

Stated plainly, because the alternative is finding them in production.

- **The trader loop has only been run in paper mode.** It has never driven a
  real broker, because that needs credentials and a demo account.
- **Exit reasons on recovered trades are inferred, not reported.** No venue says
  *why* a position closed. A fill at or through the stop is recorded as
  `STOP_LOSS` (or `GAP_THROUGH_STOP` when it filled more than a tick beyond it),
  one at the target as `TAKE_PROFIT`, and anything else as `MANUAL` — which
  covers a margin call and a human clicking in the terminal alike, because from
  here those are indistinguishable and claiming otherwise would be an invention.
- **Financing is not separated on recovered trades.** OANDA and MT5 report swap
  alongside commission on the execution, and the ledger sums them into
  `commission` rather than splitting them. The net figure is right; the
  attribution between the two costs is not.
- **No live smoke test has been run against any broker.** The adapters are
  tested against fakes, which verifies translation but not that the vendors
  still send the shapes assumed. `apex smoke-test` is the check; until it has
  been run against each adapter, "the adapter works" means "the adapter
  translates".
- **The MT5 adapter has never sent an order to a real venue.** Everything
  read-only has now been run across the bridge against a live Exness demo —
  account state, symbol resolution for all sixteen instruments, H1 bars, quotes,
  positions, deal history and the client-order-id lookup. Submission, the
  lookup finding an order it has *just* placed, and closing a position have not.
  That is the remaining half of `apex smoke-test`, and it needs an open market.
- **All three adapters assumed vendor shapes that the vendors do not send.**
  Found in MT5 by connecting to a real terminal, then in OANDA and Alpaca by
  auditing every field against the published reference. Every one of them had
  passing tests, because every fake had been written from the same assumption as
  the code:

  | Adapter | Assumed | Actually |
  |---|---|---|
  | MT5 | `account_info().time` | no such field — `account()` raised every call |
  | MT5 | `order_send` result `.time` | no such field — both ack paths raised |
  | MT5 | history bound of 2100 | 32-bit `time_t`; past 2038 returns *empty, reporting success* |
  | OANDA | account summary has a `time` | it has `account` and `lastTransactionID` — `account()` raised every call |
  | OANDA | open positions has a `time` | it does not — `positions()` raised every call |
  | OANDA | `Order.filledUnits` / `.averagePrice` | neither exists — every filled order read back as nothing filled |
  | OANDA | `GET /transactions` returns transactions | it returns page *URLs* — `fills_since` always returned nothing |
  | Alpaca | bars default to a useful window | `start` omitted defaults to *the beginning of today* |
  | Alpaca | listing orders returns them all | `limit` defaults to 50, `direction` to `desc` |

  Two of these — MT5's and OANDA's `account()` — meant those adapters could
  never have completed a single trading cycle, since the engine reads the
  account every time. The quiet ones matter as much: an empty fill history and a
  truncated bar series both look exactly like a market where nothing happened.

  The lesson is not "write more tests". It is that **a fake is only evidence if
  its shape came from the vendor**, and that until an adapter has been run
  against a real endpoint, "tested" means "self-consistent".
- **MT5's `find_order` is the weakest link.** MT5 has no client-order-id field,
  so the id goes in the comment, which the venue does not enforce as unique.
  That makes it a *check before retrying* rather than a guarantee against
  duplicate submission.
- **`FixedRates` does not model currency drift.** Fine for a USD account trading
  USD-quoted instruments; wrong for a book weighted toward crosses.
- **Integration tests run on SQLite only.** The schema is portable and the
  migration is verified, but PostgreSQL-specific behaviour is not yet exercised
  in CI. The `postgres-test` service in `docker-compose.yml` exists for it. This
  matters more than it sounds: amounts are text on SQLite and `numeric` on
  PostgreSQL, so they are the one place the two backends genuinely differ.
- **Database work is serialised onto one thread.** `sync_to_async` runs
  thread-sensitive by default, so every unit of work in a process shares one
  connection and one slow query delays every engine. Accepted deliberately —
  SQLite has exactly one writer anyway, and engines run on a fifteen-second
  cycle — but it is a ceiling, and the fix if it is ever hit is a connection per
  engine rather than a bigger machine.
- **The CLI backtest models spread but not commission or financing.** It says so
  in its own output.
- **Backtests without an economic calendar overstate results.** They fill every
  stop at its exact price, including the ones that really filled sixty pips away
  during a payrolls print — and that error concentrates in the worst trades.
- **Alpaca cannot amend a position's stop.** It attaches stops to bracket
  orders, so moving one means cancel-and-replace. The adapter returns `False`
  and the position keeps the stop it has, which is the safe outcome.

## Before trading real money

1. Smoke-test each adapter against a demo account — `apex smoke-test
   --place-order`, which connects, reads the account, fetches bars and a quote,
   then submits one minimum-size order, reads it back by client order id and
   closes it. Without `--place-order` it stops before the order book, which is
   worth running first.
2. Backfill real history and backtest over it with a commission model
   configured.
3. Run PostgreSQL, not SQLite.
4. Run in `mode: paper` against a live feed for long enough to see a weekend
   rollover, a high-impact release, and a restart.
5. Load a real economic calendar into the event source.
6. Set `registration_open: false` once the intended accounts exist.
7. Only then change `mode` to `live` — and start at a fraction of the intended
   size.
