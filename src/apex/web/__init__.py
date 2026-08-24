"""The dashboard and control plane, as a Django app.

Two processes share this system's database and nothing else: the trader runs
engines, and this serves pages and queues commands. Neither calls the other,
which is what makes either safe to restart while the other is working.

The pages are plain server-rendered HTML with no JavaScript at all. That is
deliberate rather than minimal: this dashboard is opened from a phone during an
incident, and a page that works before a bundle loads is a page that works.
"""

from __future__ import annotations

default_app_config = "apex.web.apps.ApexWebConfig"
