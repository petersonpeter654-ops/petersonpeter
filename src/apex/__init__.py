"""apex — multi-engine algorithmic trading system.

Layering (imports point downward only):

    L4  web/            FastAPI, HTMX templates, auth        (inbound adapters)
    L3  application/    engines, risk manager, trade manager  (orchestration)
    L2  domain/         bars, signals, strategies, indicators (pure, no I/O)
    L1  ports/          protocols the outside world implements
        adapters/       brokers, market data, calendars       (outbound adapters)
    L0  infra/          db, logging, clock, http

``domain`` imports nothing but the standard library, :mod:`apex.errors` and
:mod:`apex.timeutil`. That is what makes it testable without a broker, a
network or a database, and it is checked by a test rather than trusted.
"""

__version__ = "0.1.0"
