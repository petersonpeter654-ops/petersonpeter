"""Tests for secret handling and credential resolution."""

from __future__ import annotations

import pickle

import pytest

from apex.config.schema import BrokerKind
from apex.config.secrets import Secret, resolve_broker_credentials
from apex.errors import ConfigNotFoundError


class TestSecretMasking:
    """A Secret must resist every accidental disclosure path.

    The realistic failure is not an attacker, it is an f-string in a log call.
    """

    def test_repr_is_masked(self) -> None:
        assert repr(Secret("hunter2")) == "Secret(***)"

    def test_str_is_masked(self) -> None:
        assert str(Secret("hunter2")) == "***"

    def test_fstring_is_masked(self) -> None:
        assert f"{Secret('hunter2')}" == "***"

    def test_format_with_spec_is_masked(self) -> None:
        assert format(Secret("hunter2"), ">20") == "***"

    def test_percent_formatting_is_masked(self) -> None:
        assert "%s" % Secret("hunter2") == "***"  # noqa: UP031

    def test_value_never_appears_in_a_container_repr(self) -> None:
        """Logging a dict of config is a common way to leak."""
        assert "hunter2" not in repr({"api_key": Secret("hunter2")})

    def test_reveal_returns_the_value(self) -> None:
        assert Secret("hunter2").reveal() == "hunter2"

    def test_pickling_is_refused(self) -> None:
        """Pickling puts a secret into caches, queues and crash dumps."""
        with pytest.raises(TypeError, match="cannot be serialised"):
            pickle.dumps(Secret("hunter2"))

    def test_empty_secret_is_falsey(self) -> None:
        assert not Secret("")
        assert Secret("x")

    def test_equality_compares_values(self) -> None:
        assert Secret("a") == Secret("a")
        assert Secret("a") != Secret("b")


class TestBrokerCredentialResolution:
    def test_oanda_reads_prefixed_variables(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_OANDA_PRACTICE_API_KEY", "key-123")
        monkeypatch.setenv("APEX_OANDA_PRACTICE_ACCOUNT_ID", "001-004-999")

        creds = resolve_broker_credentials(BrokerKind.OANDA, "OANDA_PRACTICE")

        assert creds.api_key is not None
        assert creds.api_key.reveal() == "key-123"
        assert creds.account_id == "001-004-999"

    def test_alpaca_requires_key_and_secret(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_ALPACA_PAPER_API_KEY", "ak")
        monkeypatch.setenv("APEX_ALPACA_PAPER_API_SECRET", "as")

        creds = resolve_broker_credentials(BrokerKind.ALPACA, "ALPACA_PAPER")

        assert creds.api_secret is not None
        assert creds.api_secret.reveal() == "as"

    def test_mt5_reads_login_password_server(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APEX_MT5_DEMO_LOGIN", "500123")
        monkeypatch.setenv("APEX_MT5_DEMO_PASSWORD", "pw")
        monkeypatch.setenv("APEX_MT5_DEMO_SERVER", "Exness-MT5Trial4")

        creds = resolve_broker_credentials(BrokerKind.MT5, "MT5_DEMO")

        assert creds.login == "500123"
        assert creds.server == "Exness-MT5Trial4"

    def test_simulated_needs_no_credentials(self) -> None:
        creds = resolve_broker_credentials(BrokerKind.SIMULATED, "SIM")
        assert creds.account_id == "simulated"

    def test_missing_variable_names_itself_and_its_purpose(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("APEX_OANDA_PRACTICE_API_KEY", raising=False)
        with pytest.raises(ConfigNotFoundError) as exc:
            resolve_broker_credentials(BrokerKind.OANDA, "OANDA_PRACTICE")

        message = str(exc.value)
        assert "APEX_OANDA_PRACTICE_API_KEY" in message
        assert "oanda" in message

    def test_empty_variable_is_treated_as_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An empty credential otherwise fails confusingly at the broker."""
        monkeypatch.setenv("APEX_OANDA_PRACTICE_API_KEY", "   ")
        monkeypatch.setenv("APEX_OANDA_PRACTICE_ACCOUNT_ID", "001")
        with pytest.raises(ConfigNotFoundError):
            resolve_broker_credentials(BrokerKind.OANDA, "OANDA_PRACTICE")

    def test_credentials_repr_shows_identifiers_but_no_secrets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Account id is an identifier, not a secret — showing it makes
        'connected to the wrong account' visible at a glance."""
        monkeypatch.setenv("APEX_OANDA_PRACTICE_API_KEY", "key-123")
        monkeypatch.setenv("APEX_OANDA_PRACTICE_ACCOUNT_ID", "001-004-999")

        text = repr(resolve_broker_credentials(BrokerKind.OANDA, "OANDA_PRACTICE"))

        assert "001-004-999" in text
        assert "key-123" not in text
