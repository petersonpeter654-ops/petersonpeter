"""Primary keys.

Generated in Python rather than by the database, and UUIDs rather than
sequences. Both choices are about the same thing: a row's identity has to exist
before it is written.

An engine builds a position, a signal and an order in memory and relates them to
each other in one unit of work. With a database-assigned integer, none of them
has an id until it is flushed, so the relationships have to be established in a
second pass — and a second pass is a second chance to write half of one.

The cost is that keys are not ordered, so "the most recent row" is a question
about a timestamp column rather than about the key. That is the honest shape
anyway: insertion order and event order are different things here, and a system
that conflates them reports a fill as having preceded the order that caused it.
"""

from __future__ import annotations

import uuid

__all__ = ["new_id"]


def new_id() -> str:
    """A fresh identifier.

    Stored as text on both backends. PostgreSQL has a native ``uuid`` type and
    it is deliberately not used: the same column then reads differently on
    SQLite, and every test that asserts on an id would be asserting on a
    representation rather than a value.
    """
    return str(uuid.uuid4())
