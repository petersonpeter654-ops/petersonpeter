"""Reaching a Windows-only terminal from a Linux host.

The ``MetaTrader5`` package is a thin wrapper over an IPC channel to a *running*
terminal, and it is published for Windows only — there is no Linux wheel and no
headless mode. That leaves three ways to run an MT5 engine: a Windows host, a
Windows VM, or a terminal under Wine driven from the Linux side over a socket.

This module is the third. ``mt5linux`` runs an RPyC server *inside* the Wine
prefix, where a Windows Python can import the real package, and hands back a
client object whose method names, arguments and constants are the vendor
module's. That is what makes it substitutable: :class:`~apex.adapters.brokers.mt5.Mt5Broker`
holds a module-shaped object, and neither it nor anything above it can tell
which side of the Wine boundary the terminal is on.

**What the bridge does not change.** It is a transport, not a simulator. The
terminal is real, the account is real, and an order sent through it reaches the
venue exactly as one sent from Windows would. The demo/live check in the adapter
is therefore no less load-bearing here — arguably more so, because a bridge is
easy to point at a different prefix than the one intended.

**Why the calls are serialised.** An RPyC classic connection is one socket
carrying request and response frames, and it is not safe to use from several
threads at once: two calls in flight can interleave their frames and return each
other's answers. The adapter dispatches every vendor call through
``asyncio.to_thread``, which is a *pool* — so two engines sharing one bridge, or
one engine whose calls overlap, would do exactly that. The lock below is what
makes the transport safe for the way the adapter uses it. It costs concurrency
the terminal never had anyway: MT5 itself serialises on one IPC channel.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from apex.errors import BrokerConnectionError
from apex.infra.logging import get_logger

__all__ = ["BridgeAddress", "connect_bridge"]

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class BridgeAddress:
    """Where the ``mt5linux`` server is listening.

    A host and a port rather than a URL because that is what the client takes,
    and because the port is the identity of the terminal behind it: one prefix,
    one terminal, one account, one port. Two engines that must trade different
    accounts need two bridges, and pointing both at one port would silently give
    them the same account.
    """

    host: str
    port: int

    def __str__(self) -> str:
        return f"{self.host}:{self.port}"


class _SerialisedClient:
    """One caller at a time onto the bridge's socket.

    Attribute access is passed straight through, so the constants the adapter
    reads off the module — ``TRADE_ACTION_DEAL``, ``ORDER_FILLING_IOC``,
    ``TIMEFRAME_H1`` — are the vendor's own values, untouched. Only callables are
    wrapped, and only to hold the lock for the duration of the call.
    """

    def __init__(self, client: Any) -> None:
        self._client = client
        self._lock = threading.RLock()

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._client, name)
        if not callable(attribute):
            return attribute

        def guarded(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return attribute(*args, **kwargs)

        guarded.__name__ = name
        return guarded


def connect_bridge(address: BridgeAddress, *, timeout: float = 60.0) -> Any:
    """Open a bridge and return a module-shaped client.

    The connection is made here rather than lazily on first call so that a
    terminal that is not running fails at ``connect()`` — where the adapter
    raises a connection error naming the bridge — instead of at the first bar
    request, several layers into a trading cycle.

    Args:
        address: Host and port of the ``mt5linux`` server.
        timeout: Seconds to wait on the RPyC connection. The default is generous
            because a cold Wine terminal is slow to answer, and a bridge that is
            merely starting is not a bridge that is down.

    Raises:
        BrokerConnectionError: if ``mt5linux`` is not installed, or nothing is
            listening. Both are the same fault to the caller — the terminal is
            not reachable — and both are worth distinguishing in the message,
            because the fix for one is a package and for the other a process.
    """
    try:
        from mt5linux import MetaTrader5 as BridgeClient
    except ImportError as error:
        raise BrokerConnectionError(
            "mt5linux is not installed, so the MT5 bridge cannot be opened. It is "
            "the Linux transport for a terminal running under Wine; install it "
            "alongside the terminal, or run this engine on a Windows host and "
            "drop the bridge from the config."
        ) from error

    try:
        client = BridgeClient(host=address.host, port=address.port, timeout=timeout)
    except Exception as error:
        raise BrokerConnectionError(
            f"nothing answered the MT5 bridge at {address}. The Wine terminal and "
            f"its mt5linux server must both be running before an engine starts; "
            f"the terminal alone is not enough, and neither is the port being "
            f"bound by a wineserver whose terminal has died ({error})."
        ) from error

    log.info("mt5_bridge_opened", host=address.host, port=address.port)
    return _SerialisedClient(client)
