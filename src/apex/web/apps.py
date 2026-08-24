"""The web app.

Holds views, forms, templates and static files. No models — persistence lives in
:mod:`apex.storage`, and a second app defining tables would give Django a second
migration history over one schema.
"""

from __future__ import annotations

from django.apps import AppConfig


class ApexWebConfig(AppConfig):
    name = "apex.web"
    label = "apex_web"
    verbose_name = "Apex dashboard"
