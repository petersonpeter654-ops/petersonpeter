"""The root URL configuration.

Two mounts and nothing else: the admin, and everything an operator uses. The
admin is at a boring, guessable path on purpose — obscuring it is not security,
and a path nobody can remember during an incident is a real cost.
"""

from __future__ import annotations

from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("apex.web.urls")),
]
