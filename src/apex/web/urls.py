"""URLs.

Named, and the names are used everywhere a link is built. A hard-coded path in
a template is a link that breaks silently when the route moves — silently
because a 404 on a dashboard looks like a permissions problem, and that is where
the next hour goes.
"""

from __future__ import annotations

from django.urls import path

from apex.web import views

urlpatterns = [
    path("", views.overview, name="overview"),
    path("positions", views.positions, name="positions"),
    path("trades", views.trades, name="trades"),
    path("strategies", views.strategies, name="strategies"),
    path("signals", views.signals, name="signals"),
    path("equity", views.equity, name="equity"),
    path("health", views.health, name="health"),
    path("api/state.json", views.state_json, name="state-json"),
    path("api/equity.json", views.equity_json, name="equity-json"),
    path("login", views.login, name="login"),
    path("register", views.register, name="register"),
    path("logout", views.logout, name="logout"),
    path("control", views.control, name="control"),
    path(
        "control/engine/<str:engine>/<str:action>",
        views.engine_action,
        name="engine-action",
    ),
    path(
        "control/position/<str:position_id>/close",
        views.close_position,
        name="close-position",
    ),
    path("control/flatten", views.flatten, name="flatten"),
]
