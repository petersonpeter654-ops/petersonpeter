"""Fixtures for tests that need a real database.

SQLite in a temporary file, not in memory. An in-memory SQLite database is
per-connection, so a second connection sees an empty schema — which presents as
a table that exists in one query and not the next. A file is the same database
for every connection, and the whole point of these tests is to exercise the
paths a unit test cannot.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


@pytest.fixture(scope="session")
def _django_schema(tmp_path_factory: pytest.TempPathFactory) -> str:
    """One migrated database for the whole session.

    Built by running the real migration rather than by ``create_all``: the
    migration is what production applies, and a schema created any other way is
    a schema nobody has tested applying.

    Session-scoped rather than per-test because the database cannot be
    repointed safely once work has started. ``sync_to_async`` may hand out a
    different worker thread per test, Django caches one connection per thread,
    and a thread that opened its connection before the switch keeps writing to
    the old file — which presents as a test reading another test's data.
    """
    from django.core.management import call_command

    from apex.storage.database import Database as DjangoDatabase

    path = tmp_path_factory.mktemp("django") / "apex-django.db"
    DjangoDatabase(f"sqlite+aiosqlite:///{path}")
    # Every app, not just ours: the admin, auth and session tables are part of
    # the schema now, and a page that touches one of them fails without them.
    call_command("migrate", verbosity=0, interactive=False)
    return str(path)


@pytest.fixture
async def database(_django_schema: str) -> AsyncIterator[object]:
    """A clean database per test, sharing one schema.

    Emptied rather than recreated. Every table is truncated between tests, so
    isolation is as complete as a fresh file without the connection juggling
    that made a fresh file unreliable.
    """
    from asgiref.sync import sync_to_async
    from django.db import connections

    from apex.storage.database import Database as DjangoDatabase

    database = DjangoDatabase(f"sqlite+aiosqlite:///{_django_schema}")
    # Closed *on the worker thread*, which is the subtle part. Django caches one
    # connection per thread and every unit of work runs on the sync_to_async
    # executor, so a worker that opened its connection under earlier settings —
    # the in-memory default, say — would keep using it and see no tables at all.
    await sync_to_async(connections.close_all)()
    await sync_to_async(_empty_every_table)()
    yield database
    await sync_to_async(_empty_every_table)()


def _empty_every_table() -> None:
    from django.apps import apps
    from django.contrib.sessions.models import Session

    # Deleted rather than dropped, and in reverse dependency order so a foreign
    # key never blocks the cleanup of the table it points at.
    for model in reversed(list(apps.get_app_config("apex").get_models())):
        model._default_manager.all().delete()
    # Sessions outlive their user rows otherwise, and a stale one signs the next
    # test in as somebody who no longer exists.
    Session.objects.all().delete()
