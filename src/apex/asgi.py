"""The ASGI entry point.

Used by ``apex web`` and by any ASGI server pointed at this project. Django is
configured here rather than by the caller so that the two cannot disagree about
which settings module is in force.
"""

from __future__ import annotations

import os

from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "apex.settings")

application = get_asgi_application()
