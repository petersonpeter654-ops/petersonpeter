"""Adopting a database built before the move to Django.

The schema did not change across that move, so an existing database is adopted
rather than rebuilt — and rebuilding is worse than it sounds, because the
database holds the equity curve the drawdown breaker measures against and the
trade record every performance figure comes from.

The test that carries the most weight is the password one. Old hashes were
written by hand-rolled argon2 and Django expects the same string with its
algorithm name in front; getting that wrong locks every existing account out of
the control plane, which is exactly the moment somebody needs it.
"""

from __future__ import annotations

# Synchronous throughout, unlike the rest of the integration suite. Adoption is a
# management command run against a stopped system, and Django refuses
# synchronous database work from inside an event loop — which is the right rule
# and the reason these are plain functions.
import sqlite3
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from django.core.management import CommandError, call_command
from django.db import connection

from apex.storage.database import Database

LEGACY_TABLES = [
    "account_snapshots",
    "bars",
    "commands",
    "engine_state",
    "instruments",
    "notifications",
    "orders",
    "positions",
    "risk_events",
    "signals",
    "trades",
    "user_sessions",
    "users",
]
"""The thirteen tables the pre-Django database had. ``fills`` came later."""


def build_legacy(path: Path, *, drop_column: str = "") -> None:
    """Create a database shaped the way the pre-Django one was.

    Built from the current models and then *un*-migrated: the tables Django
    would create, minus the ones added after that database was last stamped,
    plus Alembic's version table. That is the real starting state, and building
    it from the models rather than from a fixture means this test cannot pass
    against a schema that has since drifted.
    """
    from django.apps import apps

    database = Database(f"sqlite:///{path}")
    call_command("migrate", "apex", verbosity=0, interactive=False)

    with connection.cursor() as cursor:
        # Undo the parts that postdate the legacy database.
        cursor.execute("DROP TABLE fills")
        cursor.execute("DROP TABLE django_migrations")
        cursor.execute("CREATE TABLE alembic_version (version_num varchar(32))")
        cursor.execute("INSERT INTO alembic_version VALUES ('3cdb3ada7dc7')")
        if drop_column:
            table, _, column = drop_column.partition(".")
            cursor.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    del apps, database


def add_legacy_user(path: Path, email: str = "old@apex.local") -> str:
    """Insert a user whose password was hashed by the old hand-written code."""
    from argon2 import PasswordHasher

    password = "correct-horse-battery-staple"
    legacy = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4).hash(password)
    assert legacy.startswith("$argon2")

    raw = sqlite3.connect(str(path))
    raw.execute(
        "insert into users (id, email, password_hash, display_name, role, is_active,"
        " failed_login_count, created_at) values (?,?,?,?,?,?,?,datetime('now'))",
        (str(uuid.uuid4()), email, legacy, "Old", "admin", 1, 0),
    )
    raw.commit()
    raw.close()
    return password


@pytest.fixture
def legacy(tmp_path: Path, _django_schema: str) -> Iterator[Path]:
    """A pre-Django database, pointed at for the duration of one test."""
    path = tmp_path / "legacy.db"
    build_legacy(path)
    yield path
    # Put the shared database back, or every test after this one runs against a
    # temporary file that has been deleted.
    Database(f"sqlite:///{_django_schema}")


class TestAdoption:
    def test_it_reports_before_it_changes_anything(self, legacy: Path) -> None:
        """A dry run against a database nobody can afford to lose."""
        call_command("adopt_legacy_database", "--dry-run", verbosity=0)

        tables = set(connection.introspection.table_names())
        assert "fills" not in tables
        assert "alembic_version" in tables

    def test_it_creates_only_the_tables_that_postdate_the_database(
        self, legacy: Path
    ) -> None:
        call_command("adopt_legacy_database", verbosity=0)

        tables = set(connection.introspection.table_names())
        assert "fills" in tables
        for table in LEGACY_TABLES:
            assert table in table and table in tables

    def test_the_old_migration_stamp_is_removed(self, legacy: Path) -> None:
        """Two migration histories over one schema is how a deployment applies
        one of them twice."""
        call_command("adopt_legacy_database", verbosity=0)

        tables = set(connection.introspection.table_names())
        assert "alembic_version" not in tables
        assert "django_migrations" in tables

    def test_the_sessions_and_admin_tables_are_created_for_real(
        self, legacy: Path
    ) -> None:
        call_command("adopt_legacy_database", verbosity=0)

        tables = set(connection.introspection.table_names())
        assert "django_session" in tables
        assert "django_admin_log" in tables

    def test_migrating_again_afterwards_is_a_no_op(self, legacy: Path) -> None:
        """The proof that the faked history matches the schema. If it did not,
        the next real migration would fail on a column it believes it created."""
        call_command("adopt_legacy_database", verbosity=0)
        call_command("migrate", verbosity=0, interactive=False)


class TestPasswordsSurvive:
    def test_a_pre_django_password_still_signs_in(self, legacy: Path) -> None:
        """The one that matters. A prefix, not a rehash — same algorithm, same
        parameters, same salt, same digest — so nobody is locked out by an
        upgrade."""
        password = add_legacy_user(legacy)
        call_command("adopt_legacy_database", verbosity=0)

        def check() -> tuple[bool, bool, str]:
            from apex.storage.models import UserRow

            user = UserRow.objects.get(email="old@apex.local")
            return (
                user.check_password(password),
                user.check_password("wrong"),
                user.password,
            )

        correct, wrong, stored = check()
        assert correct
        assert not wrong
        assert stored.startswith("argon2$argon2id$")

    def test_the_role_and_the_account_survive_unchanged(
        self, legacy: Path
    ) -> None:
        add_legacy_user(legacy)
        call_command("adopt_legacy_database", verbosity=0)

        def read() -> tuple[str, bool, bool]:
            from apex.storage.models import UserRow

            user = UserRow.objects.get(email="old@apex.local")
            return str(user.role), user.can_operate, user.is_staff

        role, can_operate, is_staff = read()
        assert role == "admin"
        assert can_operate
        assert is_staff

    def test_a_second_run_is_refused_rather_than_re_prefixing(
        self, legacy: Path
    ) -> None:
        """The danger this guards against: a second pass over an already
        converted hash would prefix it twice and lock the account out for good.

        The protection is not that conversion is idempotent — it is that the
        command refuses to touch a database Django already manages, which it
        checks before doing anything at all.
        """
        password = add_legacy_user(legacy)
        call_command("adopt_legacy_database", verbosity=0)

        with pytest.raises(CommandError, match="already managed"):
            call_command("adopt_legacy_database", verbosity=0)

        def check() -> tuple[bool, str]:
            from apex.storage.models import UserRow

            user = UserRow.objects.get(email="old@apex.local")
            return user.check_password(password), user.password

        works, stored = check()
        assert works
        assert stored.count("argon2$") == 1


class TestItRefusesRatherThanGuessing:
    def test_a_drifted_schema_is_named_and_stopped(self, tmp_path: Path) -> None:
        """Faking a migration against a schema that has moved records a state the
        database does not have, and the failure surfaces on the *next* migration
        rather than this one."""
        path = tmp_path / "drifted.db"
        build_legacy(path, drop_column="trades.r_multiple")

        with pytest.raises(CommandError, match="r_multiple"):
            call_command("adopt_legacy_database", verbosity=0)

    def test_a_database_django_already_manages_is_refused(
        self, _django_schema: str
    ) -> None:
        Database(f"sqlite:///{_django_schema}")
        with pytest.raises(CommandError, match="already managed"):
            call_command("adopt_legacy_database", verbosity=0)
