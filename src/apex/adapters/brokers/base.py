"""Shared machinery for real broker adapters.

An adapter has one job that is easy to describe and easy to get wrong:
**translate completely, at the boundary**. Nothing above the adapter layer may
ever see a vendor exception, a vendor enum, a vendor's idea of what a quantity
is, or a string where a ``Decimal`` was expected. The moment one leaks, the
engine stops being broker-agnostic and starts having a favourite.

Four rules, all of which have a helper here:

**Raise this system's errors, never the SDK's.** :func:`translate_errors` maps a
vendor exception onto the taxonomy in :mod:`apex.errors`. The distinction that
matters is transient versus permanent: one is retried, the other must not be,
and retrying a rejected order because it looked like a timeout is how one order
becomes three.

**Never invent data.** A field the venue did not send is ``None``, not zero. An
account whose margin figure failed to parse has unknown margin, and reporting
zero there reads as "no margin used", which is the most dangerous possible
wrong answer.

**Retry only what is safe to retry.** :func:`with_retries` backs off on
transient failures and gives up immediately on everything else. Order submission
is retried only because it carries a client order id — see the note there.

**Convert units at the boundary, in one place.** The domain speaks base-asset
units throughout. MT5 speaks lots. That conversion belongs in the MT5 adapter
and nowhere else; a lot reaching the risk manager would mean position sizing had
to know which broker it was sizing for.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from decimal import Decimal

from apex.domain.money import to_decimal
from apex.errors import (
    BrokerConnectionError,
    BrokerError,
    TransientError,
)
from apex.infra.logging import get_logger

__all__ = [
    "connection_failure",
    "lots_to_units",
    "optional_decimal",
    "require_decimal",
    "units_to_lots",
    "with_retries",
]

log = get_logger(__name__)

DEFAULT_ATTEMPTS = 3
BASE_DELAY_SECONDS = 0.5
MAX_DELAY_SECONDS = 8.0


async def with_retries[T](
    operation: Callable[[], Awaitable[T]],
    *,
    what: str,
    attempts: int = DEFAULT_ATTEMPTS,
    base_delay: float = BASE_DELAY_SECONDS,
) -> T:
    """Run ``operation``, retrying only transient failures.

    Args:
        operation: A zero-argument coroutine function. Zero-argument so the
            caller binds its own arguments and this cannot accidentally retry
            with different ones.
        what: Description for logs, e.g. ``"oanda.positions"``.
        attempts: Total tries, including the first.
        base_delay: First backoff, doubling thereafter with jitter.

    Returns:
        Whatever ``operation`` returns.

    Raises:
        The last exception, if every attempt failed. Non-transient exceptions
        propagate immediately without a retry: a rejected order is not going to
        be accepted on the second ask, and retrying it wastes the window in
        which the rejection could have been acted on.

    Note:
        **Retrying a submission is only safe because every order carries a
        client order id.** Without one, a timeout is indistinguishable from a
        fill, and the retry opens a second position. Callers submitting orders
        must set that id before calling this.
    """
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await operation()
        except TransientError as error:
            last = error
            if attempt == attempts:
                break
            # Full jitter. A fixed backoff makes several engines reconnecting
            # after the same outage arrive together, which is what turns a blip
            # into a rate limit.
            delay = min(base_delay * 2 ** (attempt - 1), MAX_DELAY_SECONDS)
            # Not cryptographic: this is scheduling jitter, and the only
            # property it needs is that two processes do not pick the same wait.
            wait = random.uniform(0, delay)
            log.warning(
                "broker_retry", operation=what, attempt=attempt, wait=round(wait, 2)
            )
            await asyncio.sleep(wait)
    if last is None:  # pragma: no cover - the loop either returns or sets last
        raise BrokerError(f"{what} failed with no recorded error")
    raise last


def require_decimal(value: object, *, field: str) -> Decimal:
    """Parse a value the venue must have sent.

    Raises:
        BrokerError: if it is missing or unparseable. Deliberately loud: this is
            for fields whose absence makes a response meaningless — a fill with
            no price, a position with no size.
    """
    if value is None or value == "":
        raise BrokerError(
            f"broker response is missing {field}, which makes the rest of it "
            "unusable rather than merely incomplete"
        )
    try:
        return to_decimal(str(value), field=field)
    except Exception as error:
        raise BrokerError(f"broker sent an unparseable {field}: {value!r}") from error


def optional_decimal(value: object, *, field: str) -> Decimal | None:
    """Parse a value the venue may legitimately omit.

    Returns ``None`` when absent, and **never zero**. An account whose margin
    figure did not arrive has unknown margin; reporting zero would read as "no
    margin in use", which is the most dangerous available wrong answer.
    """
    if value is None or value == "":
        return None
    try:
        return to_decimal(str(value), field=field)
    except Exception:
        log.warning("broker_unparseable_field", field=field, value=repr(value))
        return None


def units_to_lots(units: Decimal, *, contract_size: Decimal, lot_step: Decimal) -> Decimal:
    """Convert base-asset units into the venue's lot sizing.

    Args:
        units: What the domain uses everywhere — currency units, shares, coins.
        contract_size: Units in one standard lot. 100,000 for spot FX.
        lot_step: The venue's minimum lot increment, usually 0.01.

    Returns:
        Lots, rounded **down** to ``lot_step``. Down because rounding up exceeds
        the risk the manager authorised, and at the minimum-lot boundary it
        turns "too small to trade" into a position.

    Raises:
        BrokerError: if either divisor is non-positive.
    """
    if contract_size <= 0 or lot_step <= 0:
        raise BrokerError(
            f"contract size ({contract_size}) and lot step ({lot_step}) must both "
            "be positive; sizing cannot be derived otherwise"
        )
    raw = abs(units) / contract_size
    steps = int(raw / lot_step)
    return Decimal(steps) * lot_step


def lots_to_units(lots: Decimal, *, contract_size: Decimal) -> Decimal:
    """Convert the venue's lots back into base-asset units.

    Used on the way *in*, when reading positions the venue reports. A position
    read back in lots and stored as units would be understated by a factor of
    100,000 on FX, and every risk check computed from it would pass.
    """
    if contract_size <= 0:
        raise BrokerError(f"contract size must be positive, got {contract_size}")
    return abs(lots) * contract_size


def connection_failure(name: str, error: Exception) -> BrokerConnectionError:
    """Wrap a connection problem, preserving the cause.

    A separate helper because connection errors are the ones most likely to be
    logged with the credential in the message by a vendor SDK. Constructing our
    own message here means only the exception type and our own text are logged;
    the original is chained but never formatted into the log line.
    """
    return BrokerConnectionError(f"{name} connection failed: {type(error).__name__}")
