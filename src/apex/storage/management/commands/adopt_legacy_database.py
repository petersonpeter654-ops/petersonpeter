"""Adopt a database built before this system moved to Django.

The schema was the same on both sides of that move — same tables, same columns,
same constraints — so an existing database does not need rebuilding. It needs
*adopting*: telling Django that the tables it would have created already exist,
creating the few that postdate it, and converting the one piece of data whose
format genuinely changed.

Rebuilding is the alternative and it is worse than it sounds. A trading
database holds the equity curve the drawdown breaker measures against, the
refusal history that answers "why is nothing trading", and the trade record
every performance figure is computed from. Dropping it to save an afternoon
throws away the only evidence of what the system has done.

Run it once, against a backup first::

    cp apex.db apex.db.backup
    APEX_DATABASE_URL=sqlite:///./apex.db python manage.py adopt_legacy_database --dry-run
    APEX_DATABASE_URL=sqlite:///./apex.db python manage.py adopt_legacy_database

**It refuses rather than guesses.** If a column has moved, it says which one and
stops. A half-adopted database is worse than an un-adopted one, because the
migration history then claims a state the schema does not have.
"""

from __future__ import annotations

from typing import Any

from django.apps import apps
from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError
from django.db import connection

LEGACY_HASH_PREFIX = "$argon2"
"""What the hand-written hasher wrote.

Django's Argon2 hasher stores the same string with its algorithm name in front —
``argon2$argon2id$v=19$...`` where the old code wrote ``$argon2id$v=19$...``.
The difference is a prefix and nothing else: same algorithm, same parameters,
same salt, same digest. Which is why these can be converted rather than reset,
and every existing password keeps working.
"""

DJANGO_PREFIX = "argon2"


class Command(BaseCommand):
    help = "Adopt a pre-Django database instead of rebuilding it."

    def add_arguments(self, parser: Any) -> None:
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Report what would happen and change nothing.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        del args  # Django's signature; this command takes none.
        dry_run: bool = options["dry_run"]
        existing = set(connection.introspection.table_names())

        if "django_migrations" in existing and "alembic_version" not in existing:
            raise CommandError(
                "this database is already managed by Django; there is nothing to "
                "adopt. Run 'migrate' instead."
            )
        if not existing:
            raise CommandError(
                "this database is empty. Adoption is for a database with history "
                "in it; a new one is built by 'apex init-db'."
            )

        self._verify(existing)
        missing = self._missing_tables(existing)

        if dry_run:
            self._report(missing)
            return

        # Deliberately not wrapped in a transaction. SQLite refuses to run its
        # schema editor inside one — foreign key checks cannot be disabled
        # mid-transaction — and Django's own migrate has the same shape for the
        # same reason. Each step is individually safe to repeat, which is the
        # property that matters when a run has to be resumed.
        self._create(missing)
        self._record_history()
        converted = self._convert_password_hashes()
        self._drop_alembic_stamp(existing)

        self.stdout.write(
            self.style.SUCCESS(
                f"adopted: {len(missing)} table(s) created, "
                f"{converted} password hash(es) converted"
            )
        )

    # ── Steps ───────────────────────────────────────────────────────────────

    def _verify(self, existing: set[str]) -> None:
        """Refuse unless every shared table matches column for column.

        The check that makes the rest safe. Faking a migration against a schema
        that has drifted records a state the database does not have, and the
        next real migration then fails on a column it believes it created.
        """
        problems: list[str] = []
        for model in apps.get_app_config("apex").get_models():
            table = model._meta.db_table
            if table not in existing:
                continue
            wanted = {
                str(getattr(field, "column", "") or "")
                for field in model._meta.get_fields()
                if getattr(field, "column", None) is not None
            }
            with connection.cursor() as cursor:
                found = {
                    column.name
                    for column in connection.introspection.get_table_description(
                        cursor, table
                    )
                }
            for column in sorted(wanted - found):
                problems.append(f"{table}.{column} is missing from the database")
            for column in sorted(found - wanted):
                problems.append(f"{table}.{column} exists but no model declares it")

        if problems:
            raise CommandError(
                "this database does not match the current models, so it cannot be "
                "adopted safely:\n  " + "\n  ".join(problems) + "\n"
                "Reconcile the difference by hand, or migrate the data into a "
                "fresh database. A half-adopted schema is worse than either."
            )

    def _missing_tables(self, existing: set[str]) -> list[Any]:
        """Models whose tables postdate this database.

        A database stamped at an older migration is the ordinary case, not an
        error — it simply has not seen the tables added since.
        """
        return [
            model
            for model in apps.get_app_config("apex").get_models()
            if model._meta.db_table not in existing
        ]

    def _create(self, models: list[Any]) -> None:
        with connection.schema_editor() as editor:
            for model in models:
                self.stdout.write(f"creating {model._meta.db_table}")
                editor.create_model(model)

    def _record_history(self) -> None:
        """Tell Django the schema it would have built is already there.

        ``--fake-initial`` on our own app, because those tables exist. The
        contrib apps are applied for real: sessions, permissions and the admin
        log are genuinely new, and they are what the dashboard and the admin
        site run on.
        """
        self.stdout.write("recording apex migrations as already applied")
        call_command("migrate", "apex", fake_initial=True, verbosity=0, interactive=False)
        self.stdout.write("applying Django's own migrations")
        call_command("migrate", verbosity=0, interactive=False)

    def _convert_password_hashes(self) -> int:
        """Move legacy hashes into the format Django reads.

        A prefix, not a rehash. Same algorithm, same parameters, same salt, same
        digest — so every existing password keeps working and nobody is locked
        out of the control plane by an upgrade.
        """
        from apex.storage.models import UserRow

        converted = 0
        for user in UserRow.objects.all():
            if user.password.startswith(LEGACY_HASH_PREFIX):
                user.password = DJANGO_PREFIX + user.password
                user.save(update_fields=["password"])
                converted += 1
        if converted:
            self.stdout.write(f"converted {converted} password hash(es)")
        return converted

    def _drop_alembic_stamp(self, existing: set[str]) -> None:
        """Remove the old migration table.

        Two migration histories over one schema is how a deployment ends up
        applying one of them twice.
        """
        if "alembic_version" not in existing:
            return
        self.stdout.write("dropping alembic_version")
        with connection.cursor() as cursor:
            cursor.execute("DROP TABLE alembic_version")

    def _report(self, missing: list[Any]) -> None:
        self.stdout.write("schema matches the models")
        if missing:
            for model in missing:
                self.stdout.write(f"would create {model._meta.db_table}")
        else:
            self.stdout.write("no tables need creating")
        self.stdout.write("would record apex.0001_initial as already applied")
        self.stdout.write("would apply Django's own migrations for real")

        from apex.storage.models import UserRow

        legacy = sum(
            1
            for password in UserRow.objects.values_list("password", flat=True)
            if str(password).startswith(LEGACY_HASH_PREFIX)
        )
        self.stdout.write(f"would convert {legacy} password hash(es)")
        self.stdout.write(self.style.WARNING("dry run — nothing was changed"))
