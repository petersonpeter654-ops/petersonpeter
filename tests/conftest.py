"""Test-wide setup.

Django has to be configured before any model class is imported — the app
registry is populated at import time, and a model defined before
``django.setup()`` raises rather than waiting. Doing it here means no test file
has to remember, and no test file has to import in a particular order.

The settings module points at whatever ``APEX_DATABASE_URL`` says, and tests
that touch the database override it per test rather than sharing one, so a test
that writes cannot change what another test reads.
"""

from __future__ import annotations

import os

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "apex.settings")
os.environ.setdefault("APEX_DATABASE_URL", "sqlite+aiosqlite:///:memory:")

import django

django.setup()

from django.test.utils import setup_test_environment  # noqa: E402

# Adds "testserver" to ALLOWED_HOSTS and swaps in the locmem mail backend.
# Without it every POST is a 400: CSRF checks the request's origin, which reads
# the host, which is rejected — and a 400 on a form looks like a validation bug
# rather than a configuration one.
setup_test_environment()
