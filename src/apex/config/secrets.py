"""Secret resolution from the environment.

Credentials never appear in YAML, never appear in the config schema, and never
appear in a log line or a traceback. They live in the process environment and
are handed out as :class:`Secret` objects.

:class:`Secret` exists because the usual failure is not malice, it is an
f-string. Someone writes ``log.info("connecting", cfg=broker_cfg)`` and a live
API key lands in stdout, which lands in a container log, which lands in a log
aggregator that a dozen people can read. Wrapping the value means the obvious
mistakes render ``***`` instead: ``repr``, ``str``, ``format`` and JSON
serialisation are all overridden. Reading the real value requires calling
:meth:`Secret.reveal`, which is greppable in review.
"""

from __future__ import annotations

import os
from typing import Any, Final

from apex.config.schema import BrokerKind
from apex.errors import ConfigNotFoundError

__all__ = [
    "BrokerCredentials",
    "Secret",
    "require_env",
    "resolve_broker_credentials",
]

ENV_PREFIX: Final = "APEX_"


class Secret:
    """A string that resists being displayed.

    ``repr``, ``str`` and ``format`` all yield a mask. The real value comes back
    only from :meth:`reveal`.

    This is a speed bump, not a security boundary — the value is in process
    memory and anything determined can reach it. Its job is to make the
    *accidental* disclosure paths fail closed.
    """

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def reveal(self) -> str:
        """Return the underlying value.

        Call at the point of use — building an auth header, opening a
        connection — never to pass around or to store.
        """
        return self._value

    def __bool__(self) -> bool:
        return bool(self._value)

    def __len__(self) -> int:
        return len(self._value)

    def __repr__(self) -> str:
        return "Secret(***)"

    def __str__(self) -> str:
        return "***"

    def __format__(self, _spec: str) -> str:
        return "***"

    def __eq__(self, other: object) -> bool:
        # Compared by value so tests can assert on them, but never ordered and
        # never hashed into a structure that might get serialised.
        if isinstance(other, Secret):
            return self._value == other._value
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._value)

    def __getstate__(self) -> None:
        """Refuse to pickle.

        Pickling is how a secret ends up in a cache, a queue, or a crash dump.
        """
        raise TypeError("Secret objects cannot be serialised")


class BrokerCredentials:
    """Resolved credentials for one broker connection.

    Fields vary by broker; absent ones are ``None``. Validation that the right
    combination is present happens in :func:`resolve_broker_credentials`, so an
    adapter can rely on what it needs being there.
    """

    __slots__ = ("account_id", "api_key", "api_secret", "kind", "login", "ref", "server")

    def __init__(
        self,
        *,
        kind: BrokerKind,
        ref: str,
        api_key: Secret | None = None,
        api_secret: Secret | None = None,
        account_id: str | None = None,
        login: str | None = None,
        server: str | None = None,
    ) -> None:
        self.kind = kind
        self.ref = ref
        self.api_key = api_key
        self.api_secret = api_secret
        self.account_id = account_id
        self.login = login
        self.server = server

    def __repr__(self) -> str:
        # Account id, login and server are identifiers rather than secrets, and
        # showing them makes "wrong account" mistakes visible at a glance.
        return (
            f"BrokerCredentials(kind={self.kind.value}, ref={self.ref!r}, "
            f"account_id={self.account_id!r}, login={self.login!r}, "
            f"server={self.server!r})"
        )


def require_env(name: str, *, context: str) -> str:
    """Read a required environment variable.

    Args:
        name: Full variable name, including the ``APEX_`` prefix.
        context: What needed it, quoted back in the error so the fix is obvious.

    Raises:
        ConfigNotFoundError: if absent or empty. Empty is treated as absent
            because an empty credential produces a confusing auth failure at the
            broker rather than a clear one at startup.
    """
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigNotFoundError(
            f"Environment variable {name} is required for {context} but is unset or empty."
        )
    return value


def _optional_env(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def resolve_broker_credentials(kind: BrokerKind, ref: str) -> BrokerCredentials:
    """Resolve credentials for a broker from the environment.

    Variables are named ``APEX_{ref}_{FIELD}``. A config referencing
    ``credentials_ref: OANDA_PRACTICE`` with ``kind: oanda`` reads
    ``APEX_OANDA_PRACTICE_API_KEY`` and ``APEX_OANDA_PRACTICE_ACCOUNT_ID``.

    The indirection lets one deployment hold several accounts of the same
    broker — a practice and a live OANDA account, say — without the config
    schema knowing anything about which is which.

    Args:
        kind: Which broker, determining the field set required.
        ref: The uppercase reference from ``BrokerConfig.credentials_ref``.

    Raises:
        ConfigNotFoundError: if a required variable is missing.
    """
    base = f"{ENV_PREFIX}{ref}"
    context = f"broker {kind.value!r} (credentials_ref={ref!r})"

    match kind:
        case BrokerKind.OANDA:
            return BrokerCredentials(
                kind=kind,
                ref=ref,
                api_key=Secret(require_env(f"{base}_API_KEY", context=context)),
                account_id=require_env(f"{base}_ACCOUNT_ID", context=context),
            )
        case BrokerKind.ALPACA:
            return BrokerCredentials(
                kind=kind,
                ref=ref,
                api_key=Secret(require_env(f"{base}_API_KEY", context=context)),
                api_secret=Secret(require_env(f"{base}_API_SECRET", context=context)),
            )
        case BrokerKind.MT5:
            return BrokerCredentials(
                kind=kind,
                ref=ref,
                login=require_env(f"{base}_LOGIN", context=context),
                api_secret=Secret(require_env(f"{base}_PASSWORD", context=context)),
                server=require_env(f"{base}_SERVER", context=context),
            )
        case BrokerKind.SIMULATED:
            # No credentials. Accepts an optional account id so simulated runs
            # can be labelled distinctly in the ledger.
            return BrokerCredentials(
                kind=kind,
                ref=ref,
                account_id=_optional_env(f"{base}_ACCOUNT_ID") or "simulated",
            )

    raise ConfigNotFoundError(f"No credential resolver for broker kind {kind!r}")


def redact(value: Any) -> Any:
    """Best-effort masking for values about to be displayed.

    Used by the web layer when echoing configuration back to an operator.
    """
    if isinstance(value, Secret):
        return "***"
    if isinstance(value, BrokerCredentials):
        return repr(value)
    return value
