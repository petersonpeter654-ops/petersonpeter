"""Persistence, as a Django app.

Models, migrations, repositories and the admin. Laid out the way a Django
project is laid out, because the reason this system moved onto Django was that
the people maintaining it read Django fluently and everything else slowly — and
a familiar layout is most of that benefit.

The async boundary lives in :mod:`apex.storage.database`. Django's ORM is
synchronous and has no async transaction, so a unit of work is a *synchronous
function* run on a worker thread. Everything above this package stays async and
does not know that.
"""

from __future__ import annotations

default_app_config = "apex.storage.apps.ApexStorageConfig"
