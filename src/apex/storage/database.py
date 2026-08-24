"""The async boundary.

Everything above this package is async — the engine, the trader loop, the broker
adapters, the ledger — and Django's ORM is synchronous. Django 6 offers ``aget``,
``acreate`` and friends, but it offers **no async transaction**:
``transaction.atomic()`` is sync-only, and there is no plan for it to be
otherwise. That single fact determines the shape of this module.

A unit of work is therefore a **synchronous function**, run inside
``transaction.atomic()`` on a worker thread::

    def _persist() -> None:
        SignalRepository().add(row)
        AccountRepository().add(snapshot)

    await database.run(_persist)

rather than the async context manager it replaces. The difference is not
cosmetic and it is worth understanding: everything inside ``_persist`` is
ordinary blocking Django code that a Django developer can read, step through and
paste into ``manage.py shell``. Nothing inside it may await, and that constraint
is what makes the transaction boundary real — a partially-applied unit of work
is exactly the failure this system cannot tolerate, and an ``await`` in the
middle of one is how it happens.

**Work is serialised onto one thread.** ``sync_to_async`` runs thread-sensitive
by default, meaning every unit of work in a process shares a single executor
thread and therefore a single database connection. The cost is real: one slow
query delays every engine, not just its own. It is accepted deliberately, for
two reasons. SQLite tolerates exactly one writer, so anything else needs a lock
that would serialise it anyway. And a trading process runs a handful of engines
on a fifteen-second cycle, so contention is measured against a budget of
seconds — while the failure mode of getting connection-per-thread wrong is a
transaction applied on a connection that was rolled back on another.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable
from typing import Any

from asgiref.sync import sync_to_async

from apex.errors import SchemaOutOfDateError, StorageError
from apex.infra.logging import get_logger

__all__ = ["Database", "configure", "database_url", "migrate", "require_schema"]

log = get_logger(__name__)

DEFAULT_URL = "sqlite:///./apex.db"
"""Where development stores state when nothing is configured.

The async driver suffixes (``sqlite+aiosqlite``, ``postgresql+asyncpg``) are
still accepted and stripped, because deployments and ``.env`` files written
before Django was adopted use them and silently pointing at a different database
would be the worst possible way to handle that.
"""


def database_url() -> str:
    """The configured database, in the URL form the whole system uses.

    One variable, read in one place. A second Django-shaped variable would give
    a pair that can disagree, and the failure mode of disagreement is a trader
    writing to one database while the dashboard reads another and reports an
    engine that is doing nothing.
    """
    return os.environ.get("APEX_DATABASE_URL", "").strip() or DEFAULT_URL


def configure() -> None:
    """Set Django up, if nothing has already.

    Django populates its app registry at import time and raises if a model is
    defined before ``setup()`` runs. Entry points that are not ``manage.py`` —
    ``apex trade``, ``apex web``, a test session — have to do this themselves,
    and doing it in one idempotent function means none of them has to know the
    settings module's name.
    """
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "apex.settings")
    import django
    from django.apps import apps

    if not apps.ready:
        django.setup()


class Database:
    """Runs units of work against the configured database.

    Deliberately thin. Django owns the connection, the pool and the transaction;
    this exists to put an async face on them and to be the one place that knows
    a unit of work is a function rather than a block.

    Args:
        url: Overrides the configured database. Constructing with an explicit
            url repoints the process, which closes any open connection — so it
            belongs at startup, before the event loop is doing database work.
            From inside async code, wrap the construction in ``sync_to_async``;
            Django refuses to close a live connection from an async context, and
            that refusal is correct rather than inconvenient.
    """

    def __init__(self, url: str | None = None) -> None:
        configure()
        self.url = url or database_url()
        if url is not None:
            self._point_at(url)

    @staticmethod
    def _already_pointed_at(url: str) -> bool:
        """Whether Django is already configured for this database.

        The common case by far: every entry point passes the same url the
        settings module read from the environment. Detecting it matters because
        repointing closes connections, which Django refuses from an async
        context — so without this check, constructing a Database inside any
        async command fails on a database it was already using.
        """
        from django.conf import settings

        from apex.settings import database_from_url

        current = dict(settings.DATABASES.get("default", {}))
        wanted = database_from_url(url)
        return all(current.get(key) == value for key, value in wanted.items())

    def _point_at(self, url: str) -> None:
        """Repoint the default connection.

        Only meaningful before any query has run on it, which is why this is not
        offered as a public method: switching databases underneath live work
        would leave half a unit of work on each.
        """
        from django.conf import settings
        from django.db import connections

        from apex.settings import database_from_url

        if self._already_pointed_at(url):
            return

        settings.DATABASES["default"] = database_from_url(url)
        connections.close_all()

        # Two steps, and both are needed. Dropping the handler's cached settings
        # makes Django re-normalise them — supplying TIME_ZONE, OPTIONS,
        # AUTOCOMMIT and the rest, without which the first query fails on a
        # missing key rather than on anything to do with the database.
        with contextlib.suppress(AttributeError):
            del connections.settings

        # And closing a connection does not discard the object holding it, so a
        # thread that already had one keeps its *old* settings_dict and quietly
        # keeps using the previous database. That is how a migration lands in one
        # file while every query goes to another.
        connections["default"].settings_dict = connections.settings["default"]

    async def run[T](self, work: Callable[[], T]) -> T:
        """Run one unit of work inside a transaction.

        Args:
            work: A **synchronous** callable. Everything it touches commits
                together or not at all. It must not await; see the module
                docstring for why that constraint is load-bearing rather than a
                limitation being apologised for.

        Returns:
            Whatever ``work`` returns.

        Raises:
            Whatever ``work`` raises, after the transaction has rolled back.
        """
        return await sync_to_async(self._atomic)(work)

    def _atomic[T](self, work: Callable[[], T]) -> T:
        from django.db import close_old_connections, transaction

        # Django drops connections that have gone stale or exceeded their
        # lifetime. In a request/response process the framework does this
        # between requests; a trader loop has no requests, so it happens here or
        # not at all — and a connection that died overnight fails on the first
        # query of the morning rather than being replaced.
        close_old_connections()
        with transaction.atomic():
            return work()

    async def ping(self) -> bool:
        """Whether the database answers.

        Returns ``False`` rather than raising: this is a health check, and a
        health check that raises cannot report anything.
        """
        try:
            return await sync_to_async(self._ping)()
        except Exception as error:
            log.warning("database_unreachable", error=str(error))
            return False

    def _ping(self) -> bool:
        from django.db import connection

        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            return cursor.fetchone() is not None

    async def close(self) -> None:
        await sync_to_async(self._close)()

    def _close(self) -> None:
        from django.db import connections

        connections.close_all()

    def __repr__(self) -> str:
        return f"Database({_safe(self.url)})"


def migrate() -> None:
    """Create or update the schema.

    Here rather than in the CLI so that ``django`` stays confined to this
    package — the same rule the vendor SDKs follow, and for the same reason:
    everything above must remain runnable against a fixture.

    Synchronous, and it has to be. Django's migration machinery is synchronous
    throughout and refuses to run inside an event loop.
    """
    from django.core.management import call_command

    configure()
    call_command("migrate", verbosity=1, interactive=False)


async def require_schema(database: Database) -> None:
    """Refuse to start against a database that has not been migrated.

    Checked at startup rather than discovered on the first write. A trader that
    starts, connects to a broker, evaluates a market and *then* fails to record
    what it did has already taken the risk it cannot account for.

    Raises:
        SchemaOutOfDateError: naming the missing tables and the command that
            creates them.
    """
    missing = await sync_to_async(_missing_tables)()
    if missing:
        raise SchemaOutOfDateError(
            f"database at {_safe(database.url)} is missing tables {sorted(missing)}. "
            "Run 'apex init-db' (or 'python manage.py migrate') before starting "
            "the trader."
        )


def _missing_tables() -> set[str]:
    from django.apps import apps
    from django.db import connection

    try:
        existing = set(connection.introspection.table_names())
    except Exception as error:  # pragma: no cover - depends on the backend
        raise StorageError(f"could not read the schema: {type(error).__name__}") from error
    expected = {model._meta.db_table for model in apps.get_app_config("apex").get_models()}
    return expected - existing


def _safe(url: str) -> str:
    """A URL with any password removed, for logs and error messages.

    Connection strings carry credentials and error messages travel further than
    anyone expects — into logs, into tickets, into screenshots.
    """
    if "@" not in url:
        return url
    scheme, _, rest = url.partition("://")
    _, _, host = rest.partition("@")
    return f"{scheme}://***@{host}"


def sqlite_in_use() -> bool:
    from django.db import connection

    vendor: Any = connection.vendor
    return bool(vendor == "sqlite")
