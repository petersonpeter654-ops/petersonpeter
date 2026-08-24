"""The Django app.

One app, holding every table. Splitting persistence across several would give
Django several migration histories over one schema, and the ordering between
them is exactly the thing that goes wrong at the worst moment.

The label is ``apex`` rather than the default ``db``, because the label becomes
a prefix on every migration name, every ``makemigrations`` prompt and every
``dumpdata`` argument, and ``db`` says nothing at three in the morning.
"""

from __future__ import annotations

from django.apps import AppConfig

__all__ = ["ApexStorageConfig"]


class ApexStorageConfig(AppConfig):
    name = "apex.storage"
    label = "apex"
    verbose_name = "Apex storage"
    default_auto_field = "django.db.models.BigAutoField"
