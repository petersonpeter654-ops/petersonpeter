"""The dashboard and control plane, through Django.

The same behaviours the FastAPI suite asserted, against the replacement. The
ones that carry weight are the access boundaries: a viewer must not be able to
queue a command, a control must reach the trader as a *row* rather than as a
broker call, and a login form must not tell an attacker which addresses are
registered.

Django's test client is used rather than raw HTTP, because CSRF is the thing
most easily broken in a rewrite and the client exercises it the way a browser
does — fetch the form, read the token, post it back.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from django.test import Client

from apex.domain.types import Direction
from apex.storage.enums import CommandKind, CommandStatus, EngineStatus, UserRole
from apex.storage.models import CommandRow, EngineStateRow, PositionRow, UserRow
from apex.storage.repositories import CommandRepository

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
STRONG = "correct-horse-battery-staple"


def make_user(email: str, *, role: UserRole = UserRole.VIEWER, active: bool = True) -> UserRow:
    user = UserRow(email=email, display_name=email.split("@")[0], role=role, is_active=active)
    user.set_password(STRONG)
    user.save()
    return user


def signed_in(client: Client, user: UserRow) -> Client:
    client.force_login(user)
    return client


@pytest.fixture
def client(database: object) -> Client:
    """A browser, against a migrated and empty database.

    Depends on the database fixture so that the truncation between tests happens
    before the client is used, not after.
    """
    del database
    return Client()


class TestPasswords:
    def test_a_password_is_never_recoverable_from_its_hash(self, client: Client) -> None:
        del client
        user = make_user("a@example.com")
        assert STRONG not in user.password
        assert user.password.startswith("argon2")

    def test_the_same_password_hashes_differently_every_time(self, client: Client) -> None:
        del client
        first = make_user("a@example.com")
        second = make_user("b@example.com")
        assert first.password != second.password

    def test_verification_accepts_the_right_password_and_rejects_others(
        self, client: Client
    ) -> None:
        del client
        user = make_user("a@example.com")
        assert user.check_password(STRONG)
        assert not user.check_password(STRONG + "!")

    def test_a_corrupt_hash_reads_as_a_wrong_password_not_a_crash(
        self, client: Client
    ) -> None:
        del client
        user = make_user("a@example.com")
        user.password = "not-a-hash"
        assert not user.check_password(STRONG)


class TestRegistration:
    def test_the_first_account_becomes_an_administrator(self, client: Client) -> None:
        """Someone has to be able to act on a fresh deployment."""
        response = client.post(
            "/register",
            {"email": "first@example.com", "display_name": "First",
             "password": STRONG, "confirm": STRONG},
        )
        assert response.status_code == 302
        user = UserRow.objects.get(email="first@example.com")
        assert user.role is UserRole.ADMIN
        assert user.can_operate

    def test_every_later_account_starts_as_a_viewer(self, client: Client) -> None:
        """An open registration form that grants control of a trading system is
        not a registration form."""
        make_user("first@example.com", role=UserRole.ADMIN)
        client.post(
            "/register",
            {"email": "second@example.com", "display_name": "Second",
             "password": STRONG, "confirm": STRONG},
        )
        assert UserRow.objects.get(email="second@example.com").role is UserRole.VIEWER

    def test_a_duplicate_address_is_refused(self, client: Client) -> None:
        make_user("taken@example.com")
        response = client.post(
            "/register",
            {"email": "taken@example.com", "password": STRONG, "confirm": STRONG},
        )
        assert response.status_code == 200
        assert UserRow.objects.filter(email="taken@example.com").count() == 1

    def test_mismatched_passwords_are_refused(self, client: Client) -> None:
        response = client.post(
            "/register",
            {"email": "a@example.com", "password": STRONG, "confirm": STRONG + "x"},
        )
        assert response.status_code == 200
        assert not UserRow.objects.filter(email="a@example.com").exists()

    def test_a_short_password_is_refused(self, client: Client) -> None:
        response = client.post(
            "/register", {"email": "a@example.com", "password": "short", "confirm": "short"}
        )
        assert response.status_code == 200
        assert not UserRow.objects.exists()


class TestLogin:
    def test_correct_credentials_start_a_session(self, client: Client) -> None:
        make_user("a@example.com")
        response = client.post("/login", {"email": "a@example.com", "password": STRONG})
        assert response.status_code == 302
        assert client.session.get("_auth_user_id")

    def test_every_failure_gives_the_same_message(self, client: Client) -> None:
        """Distinguishing them tells an attacker which addresses are registered."""
        make_user("known@example.com")
        unknown = client.post("/login", {"email": "nobody@example.com", "password": STRONG})
        wrong = client.post("/login", {"email": "known@example.com", "password": "wrong-one"})
        assert b"not valid" in unknown.content
        assert b"not valid" in wrong.content

    def test_a_disabled_account_cannot_sign_in_with_the_right_password(
        self, client: Client
    ) -> None:
        make_user("off@example.com", active=False)
        response = client.post("/login", {"email": "off@example.com", "password": STRONG})
        assert response.status_code == 200
        assert not client.session.get("_auth_user_id")

    def test_repeated_failures_lock_the_account(self, client: Client) -> None:
        """Keyed on the account, never the address: address-keyed lockout is
        defeated by a second address and lets an attacker lock someone else out."""
        make_user("a@example.com")
        for _ in range(5):
            client.post("/login", {"email": "a@example.com", "password": "wrong-one"})

        user = UserRow.objects.get(email="a@example.com")
        assert user.locked_until is not None

        # Correct password, still refused while the lock holds.
        client.post("/login", {"email": "a@example.com", "password": STRONG})
        assert not client.session.get("_auth_user_id")

    def test_a_successful_login_clears_the_failure_count(self, client: Client) -> None:
        make_user("a@example.com")
        client.post("/login", {"email": "a@example.com", "password": "wrong-one"})
        client.post("/login", {"email": "a@example.com", "password": STRONG})
        assert UserRow.objects.get(email="a@example.com").failed_login_count == 0

    def test_signing_out_ends_the_session(self, client: Client) -> None:
        signed_in(client, make_user("a@example.com"))
        client.post("/logout")
        assert not client.session.get("_auth_user_id")


class TestHttpSurface:
    def test_the_dashboard_redirects_an_anonymous_browser_to_login(
        self, client: Client
    ) -> None:
        response = client.get("/")
        assert response.status_code == 302
        assert "/login" in response.headers["Location"]

    def test_a_post_without_a_csrf_token_is_refused(self, client: Client) -> None:
        strict = Client(enforce_csrf_checks=True)
        response = strict.post("/login", {"email": "a@example.com", "password": STRONG})
        assert response.status_code == 403

    def test_a_form_posted_exactly_as_rendered_is_accepted(self, client: Client) -> None:
        """The regression that matters. A token rendered empty on a first visit
        makes every form fail for a real browser while tests that read it from
        the response cookie still pass."""
        strict = Client(enforce_csrf_checks=True)
        page = strict.get("/login")
        token = page.context["csrf_token"]
        assert str(token)

        response = strict.post(
            "/login",
            {"email": "a@example.com", "password": STRONG, "csrfmiddlewaretoken": str(token)},
        )
        assert response.status_code != 403

    def test_the_session_cookie_is_not_readable_by_script(self, client: Client) -> None:
        """Asserted on a real sign-in rather than on `force_login`, which sets
        the cookie directly and so proves nothing about what a browser is sent."""
        make_user("a@example.com")
        response = client.post("/login", {"email": "a@example.com", "password": STRONG})
        assert response.cookies["sessionid"]["httponly"]
        assert response.cookies["sessionid"]["samesite"] == "Strict"

    def test_security_headers_are_present(self, client: Client) -> None:
        response = client.get("/login")
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"

    def test_the_health_endpoint_needs_no_login_and_leaks_nothing(
        self, client: Client
    ) -> None:
        """A health check that needs a session cannot be used by the thing that
        restarts the process."""
        response = client.get("/health")
        assert response.status_code == 200
        assert set(response.json()) == {"status"}


class TestAuthorisation:
    def test_a_viewer_cannot_reach_the_control_panel(self, client: Client) -> None:
        signed_in(client, make_user("v@example.com", role=UserRole.VIEWER))
        response = client.get("/control")
        assert response.status_code == 302
        assert "/login" in response.headers["Location"]

    def test_a_viewer_cannot_queue_a_command(self, client: Client) -> None:
        """The boundary that matters: looking versus acting."""
        signed_in(client, make_user("v@example.com", role=UserRole.VIEWER))
        response = client.post("/control/engine/forex/pause")
        assert response.status_code == 302
        assert CommandRow.objects.count() == 0

    def test_a_viewer_can_still_read_the_dashboard(self, client: Client) -> None:
        signed_in(client, make_user("v@example.com", role=UserRole.VIEWER))
        assert client.get("/").status_code == 200
        assert client.get("/positions").status_code == 200
        assert client.get("/trades").status_code == 200

    def test_an_operator_reaches_the_control_panel(self, client: Client) -> None:
        signed_in(client, make_user("o@example.com", role=UserRole.OPERATOR))
        assert client.get("/control").status_code == 200


class TestControlActions:
    def _operator(self, client: Client) -> Client:
        return signed_in(client, make_user("o@example.com", role=UserRole.OPERATOR))

    def test_an_engine_action_queues_a_command_rather_than_calling_a_broker(
        self, client: Client
    ) -> None:
        """The web process and the trader share a database and nothing else,
        which is what makes either safe to restart while the other works."""
        self._operator(client)
        response = client.post("/control/engine/forex/pause")

        assert response.status_code == 302
        command = CommandRow.objects.get()
        assert command.kind is CommandKind.PAUSE_ENGINE
        assert command.engine == "forex"
        assert command.status is CommandStatus.PENDING

    def test_a_queued_command_carries_an_expiry_and_an_author(
        self, client: Client
    ) -> None:
        """"Who flattened the book at 3am" is a question that gets asked."""
        self._operator(client)
        client.post("/control/engine/forex/stop")

        command = CommandRow.objects.get()
        assert command.expires_at is not None
        assert command.requested_by_id is not None

    def test_an_expired_command_is_never_handed_out(self, client: Client) -> None:
        self._operator(client)
        client.post("/control/engine/forex/pause")
        CommandRow.objects.update(expires_at=NOW - timedelta(minutes=1))

        pending = CommandRepository().pending(now=NOW)
        assert pending == []

    def test_an_unknown_engine_action_is_refused(self, client: Client) -> None:
        self._operator(client)
        assert client.post("/control/engine/forex/detonate").status_code == 404
        assert CommandRow.objects.count() == 0

    def test_flattening_everything_requires_typing_the_word(
        self, client: Client
    ) -> None:
        """A confirmation dialog is dismissed by reflex; typing a word is not."""
        self._operator(client)

        refused = client.post("/control/flatten", {"engine": "forex", "confirm": "yes"})
        assert refused.status_code == 400
        assert CommandRow.objects.count() == 0

        accepted = client.post("/control/flatten", {"engine": "forex", "confirm": "FLATTEN"})
        assert accepted.status_code == 302
        assert CommandRow.objects.get().kind is CommandKind.CLOSE_ALL_POSITIONS

    def test_closing_an_unknown_position_is_a_404_not_a_queued_command(
        self, client: Client
    ) -> None:
        self._operator(client)
        response = client.post("/control/position/no-such-id/close")
        assert response.status_code == 404
        assert CommandRow.objects.count() == 0

    def test_closing_an_open_position_queues_it_against_the_right_engine(
        self, client: Client
    ) -> None:
        self._operator(client)
        PositionRow.objects.create(
            id="pos-1",
            engine="crypto",
            symbol="BTC_USD",
            direction=Direction.LONG,
            quantity=Decimal("0.5"),
            entry_price=Decimal(60_000),
            opened_at=NOW,
        )
        response = client.post("/control/position/pos-1/close")

        assert response.status_code == 302
        command = CommandRow.objects.get()
        assert command.engine == "crypto"
        assert command.payload == {"position_id": "pos-1"}


class TestPagesRender:
    """Every page, with data in it.

    A template that renders on an empty database and breaks on a populated one
    is the usual way a dashboard fails, and it fails at exactly the moment
    somebody needs it.
    """

    def test_the_overview_renders_with_engines_and_alerts(self, client: Client) -> None:
        signed_in(client, make_user("a@example.com", role=UserRole.ADMIN))
        EngineStateRow.objects.create(
            engine="forex",
            status=EngineStatus.RUNNING,
            peak_equity=Decimal(100_000),
            currency="USD",
            last_cycle_at=NOW,
        )
        response = client.get("/")
        assert response.status_code == 200
        assert b"forex" in response.content

    def test_the_control_panel_lists_its_actions(self, client: Client) -> None:
        signed_in(client, make_user("o@example.com", role=UserRole.OPERATOR))
        EngineStateRow.objects.create(engine="forex", status=EngineStatus.RUNNING)
        response = client.get("/control")
        assert response.status_code == 200
        assert b"reconcile" in response.content
        assert b"FLATTEN" in response.content

    def test_the_signals_and_equity_pages_render_empty(self, client: Client) -> None:
        signed_in(client, make_user("a@example.com", role=UserRole.ADMIN))
        assert client.get("/signals").status_code == 200
        assert client.get("/equity?engine=forex&days=7").status_code == 200

    def test_an_absurd_day_count_is_clamped_rather_than_scanned(
        self, client: Client
    ) -> None:
        signed_in(client, make_user("a@example.com", role=UserRole.ADMIN))
        assert client.get("/equity?days=99999").status_code == 200


class TestTheAssetsAreActuallyWired:
    """The bug this class exists for was invisible for a whole conversion.

    ``{{ STATIC_URL }}`` renders empty without the ``static`` context processor,
    so the stylesheet link came out as a relative ``app.css`` that 404s on every
    page — and a dashboard with no stylesheet looks like a browser problem for
    an hour before anybody checks a status code.
    """

    def test_the_page_references_an_absolute_static_url(self, client: Client) -> None:
        signed_in(client, make_user("a@example.com"))
        body = client.get("/").content.decode()
        assert 'href="/static/' in body
        assert 'src="/static/' in body

    def test_it_names_a_file_that_exists(self, client: Client) -> None:
        """A link that resolves to nothing is the same failure one step later."""
        from django.contrib.staticfiles import finders

        assert finders.find("css/app.css")
        assert finders.find("js/app.js")

    def test_the_script_is_deferred_so_the_page_renders_first(
        self, client: Client
    ) -> None:
        """The whole basis of the progressive-enhancement claim: content is
        painted from the server's HTML before any script runs."""
        signed_in(client, make_user("a@example.com"))
        body = client.get("/").content.decode()
        assert "app.js" in body
        assert "defer" in body


class TestTheLiveEndpoints:
    """What the page polls between loads.

    Read-only and session-authenticated, like every other page. They exist so a
    stop appears on a screen nobody is touching — not so anything can be driven
    by script.
    """

    def test_state_needs_a_session(self, client: Client) -> None:
        response = client.get("/api/state.json")
        assert response.status_code == 302
        assert "/login" in response.headers["Location"]

    def test_state_reports_engines_positions_and_alerts_together(
        self, client: Client
    ) -> None:
        """One endpoint rather than three: fetched separately they can disagree,
        and a dashboard that contradicts itself is worse than a slow one."""
        signed_in(client, make_user("a@example.com"))
        EngineStateRow.objects.create(
            engine="forex", status=EngineStatus.RUNNING, last_cycle_at=NOW
        )
        payload = client.get("/api/state.json").json()

        assert set(payload) == {"as_of", "engines", "positions", "alerts"}
        assert payload["engines"][0]["engine"] == "forex"
        assert payload["engines"][0]["status"] == "running"

    def test_an_engine_that_has_not_reported_is_marked_stale(
        self, client: Client
    ) -> None:
        """An engine that never reports looks exactly like one running quietly,
        and the difference is the reason anyone opens the page."""
        signed_in(client, make_user("a@example.com"))
        EngineStateRow.objects.create(
            engine="forex", status=EngineStatus.RUNNING, last_cycle_at=NOW
        )
        assert client.get("/api/state.json").json()["engines"][0]["stale"] is True

    def test_amounts_are_strings_not_floats(self, client: Client) -> None:
        """A price that goes through JSON as a float stops being the price. The
        page displays what the database holds."""
        signed_in(client, make_user("a@example.com"))
        PositionRow.objects.create(
            id="pos-1",
            engine="forex",
            symbol="EUR_USD",
            direction=Direction.LONG,
            quantity=Decimal("10000"),
            entry_price=Decimal("1.10005"),
            opened_at=NOW,
        )
        position = client.get("/api/state.json").json()["positions"][0]
        assert position["entry_price"] == "1.10005"
        assert isinstance(position["entry_price"], str)

    def test_the_equity_endpoint_clamps_an_absurd_range(self, client: Client) -> None:
        """An unbounded day count is an unbounded scan reachable from a query
        string."""
        signed_in(client, make_user("a@example.com"))
        assert client.get("/api/equity.json?days=99999").json()["days"] == 365

    def test_neither_endpoint_accepts_a_post(self, client: Client) -> None:
        """They read. Acting on the world is what the forms are for."""
        signed_in(client, make_user("a@example.com"))
        assert client.post("/api/state.json").status_code == 405
        assert client.post("/api/equity.json").status_code == 405


class TestAdminSite:
    def test_an_admin_can_open_it(self, client: Client) -> None:
        """The reason the contrib apps earn their tables."""
        signed_in(client, make_user("a@example.com", role=UserRole.ADMIN))
        assert client.get("/admin/").status_code == 200

    def test_an_operator_cannot(self, client: Client) -> None:
        """Staff access is derived from the role, so there is no second flag to
        drift out of agreement with it."""
        signed_in(client, make_user("o@example.com", role=UserRole.OPERATOR))
        assert client.get("/admin/").status_code == 302

    def test_history_is_read_only(self, client: Client) -> None:
        """Editing a trade in a form makes every report downstream of it a
        fiction."""
        from apex.storage.admin import TradeAdmin

        assert not TradeAdmin.has_add_permission(TradeAdmin, None)  # type: ignore[arg-type]
