"""Exception taxonomy for the whole system.

This is a leaf module: it imports nothing from ``apex`` and may therefore be
imported by every layer without creating a cycle.

Two orthogonal axes are encoded here:

*Layer* — where the failure originated (config, domain, adapter, application).
    Used for logging, metrics and deciding who is responsible for a fix.

*Recoverability* — whether retrying the identical operation could plausibly
    succeed. Signalled by the :class:`TransientError` marker rather than by the
    class hierarchy, because a single layer produces both kinds. Retry helpers
    look for ``isinstance(exc, TransientError)`` and never guess from the class name.

The rule for raising: choose the most specific class available, always attach a
human-readable message that names the offending value, and never swallow the
original exception — chain it with ``raise ... from exc``.
"""

from __future__ import annotations

__all__ = [
    "AdapterError",
    "ApexError",
    "ApplicationError",
    "BrokerAuthError",
    "BrokerConnectionError",
    "BrokerConstraintError",
    "BrokerError",
    "CalendarError",
    "ConfigError",
    "ConfigNotFoundError",
    "ConfigValidationError",
    "DataUnavailableError",
    "DomainError",
    "EngineHaltedError",
    "InsufficientDataError",
    "InvalidInstrumentError",
    "InvalidOrderError",
    "LookaheadError",
    "MarketDataError",
    "OrderRejectedError",
    "ReconciliationError",
    "StaleDataError",
    "SymbolResolutionError",
    "TransientError",
]


class ApexError(Exception):
    """Base class for every error raised deliberately by this system.

    Catching ``ApexError`` catches all of our own failures while still letting
    genuine programming errors (``TypeError``, ``AttributeError``, ...) escape
    to the top where they belong.
    """


class TransientError(ApexError):
    """Marker for failures where retrying the same operation may succeed.

    Mix this in alongside a layer-specific class::

        class BrokerConnectionError(BrokerError, TransientError): ...

    Retry helpers key off this marker exclusively. If an error is *not*
    ``TransientError``, retrying it is a bug: it will fail identically and burn the
    retry budget that a genuinely recoverable failure needed.
    """


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────


class ConfigError(ApexError):
    """Configuration could not be loaded, parsed or validated."""


class ConfigNotFoundError(ConfigError):
    """A required configuration file or environment variable is absent."""


class ConfigValidationError(ConfigError):
    """Configuration loaded but violates its schema or cross-field invariants."""


# ─────────────────────────────────────────────────────────────────────────────
# Domain — pure logic. These never involve I/O.
# ─────────────────────────────────────────────────────────────────────────────


class DomainError(ApexError):
    """A domain invariant was violated."""


class InvalidInstrumentError(DomainError):
    """An instrument is unknown, or its metadata is internally inconsistent."""


class InvalidOrderError(DomainError):
    """An order request is malformed before it ever reaches a broker.

    Examples: a long order whose stop sits above its entry, a non-positive
    quantity, or a price that is not a multiple of the instrument tick size.
    """


class InsufficientDataError(DomainError):
    """Not enough history to compute a value.

    Raised by indicators and strategies when the supplied window is shorter
    than the lookback they require. This is a normal condition during warmup
    and callers are expected to handle it, not to crash on it.
    """


class LookaheadError(DomainError):
    """Something attempted to read data at or beyond the current timestamp.

    This should be impossible by construction. If it is ever raised, a
    point-in-time guarantee has been broken and every backtest result produced
    by the affected code path is invalid.
    """


# ─────────────────────────────────────────────────────────────────────────────
# Adapters — the boundary with the outside world.
# ─────────────────────────────────────────────────────────────────────────────


class AdapterError(ApexError):
    """A failure originating at an external boundary."""


class BrokerError(AdapterError):
    """A broker interaction failed."""


class BrokerConnectionError(BrokerError, TransientError):
    """Could not reach the broker, or an established connection dropped."""


class BrokerAuthError(BrokerError):
    """Credentials were rejected.

    Deliberately *not* transient: retrying with the same bad credentials will
    fail identically, and repeated attempts can lock the account.
    """


class OrderRejectedError(BrokerError):
    """The broker received the order and refused it.

    Not transient by default. Rejections are usually deterministic (market
    closed, insufficient margin, instrument not tradeable) and resubmitting
    unchanged will be refused again.
    """


class BrokerConstraintError(OrderRejectedError):
    """An order violates a broker-published constraint.

    Covers minimum volume, volume step, maximum volume, stop-distance minimums
    and price tick size. These are knowable *before* submission, so raising
    this at submission time means our pre-flight validation missed a case.
    """


class SymbolResolutionError(BrokerError):
    """A canonical symbol could not be matched to a name the venue publishes.

    Raised at startup rather than at submission. A venue that has never heard of
    ``EUR_USD`` will reject every order for it, and finding that out on the first
    signal wastes the signal; finding it out on the second is worse, because by
    then the first has been logged as a broker fault.

    Also raised when a match is *ambiguous*. Picking one of ``BTCUSD`` and
    ``BTCUSDT`` by rule would eventually pick the wrong one, and the wrong one is
    a different instrument that trades happily.
    """


class MarketDataError(AdapterError):
    """Market data could not be obtained or is unusable."""


class DataUnavailableError(MarketDataError, TransientError):
    """The data source did not return the requested range."""


class StaleDataError(MarketDataError):
    """Data was returned but is too old to act on.

    Not transient: the correct response is to stop trading the affected
    instrument, not to ask again immediately.
    """


class CalendarError(AdapterError):
    """A trading calendar could not answer a question about market hours."""


class StorageError(AdapterError):
    """The database could not be reached, read or written.

    Distinct from a domain error: the data was valid, the persistence of it
    failed. That distinction decides the response — a domain error means stop
    and fix the logic, a storage error means retry or halt and alert.
    """


class SchemaOutOfDateError(StorageError):
    """The database schema is missing something the code expects.

    Raised at startup rather than on first use. An engine that discovers this
    mid-cycle has already placed orders it cannot record.
    """


class ConcurrencyError(StorageError, TransientError):
    """Two writers touched the same row. Retry.

    Expected during a deploy, when the outgoing and incoming trader processes
    briefly overlap and both try to claim the same command.
    """


# ─────────────────────────────────────────────────────────────────────────────
# Application — orchestration failures.
# ─────────────────────────────────────────────────────────────────────────────


class ApplicationError(ApexError):
    """A failure in orchestration rather than in a single component."""


class ReconciliationError(ApplicationError):
    """Local position state disagrees with the broker's.

    Always fail-safe: trading halts until this is resolved. Acting on a
    position list we know to be wrong is how accounts get double-sized.
    """


class EngineHaltedError(ApplicationError):
    """An operation was attempted on an engine that is halted."""
