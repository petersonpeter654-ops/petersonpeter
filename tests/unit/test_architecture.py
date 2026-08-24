"""Architectural constraints, enforced as tests.

The layering described in :mod:`apex` is the load-bearing decision of this
codebase. It is what lets the domain be tested without a broker, a network or a
database, and what makes the backtest run the same code as production.

Layering that is only written down erodes. Someone needs a config value inside a
strategy, imports it, and the strategy is no longer pure — nothing fails, the
tests still pass, and the erosion is invisible until the day a backtest and a
live run disagree. So the rule is checked here by walking the AST of every
module and inspecting what it imports.

If one of these tests fails, the fix is almost never to relax the rule. It is to
pass the thing in as an argument instead of importing it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "apex"

# Third-party packages the pure domain layer may use. Pydantic earns its place
# by being pure validation with no I/O: strategies validate their own parameter
# models. Anything that talks to a socket, a file or a database does not.
DOMAIN_ALLOWED_THIRD_PARTY = frozenset({"pydantic"})

# apex modules the domain may import. errors and timeutil are leaf modules with
# no dependencies of their own.
DOMAIN_ALLOWED_APEX = frozenset({"apex", "apex.errors", "apex.timeutil"})

# Vendor SDKs. These may appear only under adapters/ — the entire point of the
# port/adapter split is that swapping a broker touches one directory.
VENDOR_SDKS = frozenset(
    {
        "oandapyV20",
        "alpaca",
        "MetaTrader5",
        "mt5linux",
        "rpyc",
        "ccxt",
    }
)


def _module_files(package: Path) -> list[Path]:
    return sorted(p for p in package.rglob("*.py") if "__pycache__" not in p.parts)


def _imported_roots(path: Path) -> set[str]:
    """Return every module name imported by ``path``.

    Returns dotted names as written, so callers can match on either the root
    package (``django``) or a specific submodule (``apex.storage.models``).
    Relative imports are resolved to their absolute ``apex.`` equivalent.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()

    parts = path.relative_to(SRC.parent).with_suffix("").parts
    package_parts = list(parts[:-1]) if parts[-1] != "__init__" else list(parts)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package_parts[: len(package_parts) - node.level + 1]
                found.add(".".join([*base, node.module] if node.module else base))
            elif node.module:
                found.add(node.module)
    return found


def _relative(path: Path) -> str:
    return str(path.relative_to(SRC.parent))


def test_domain_is_pure() -> None:
    """The domain layer imports only stdlib, pydantic, and two leaf modules.

    This is the guarantee that makes strategies deterministic and trivially
    testable. A strategy that can reach a database can also produce a different
    answer for the same bars.
    """
    violations: list[str] = []

    for module in _module_files(SRC / "domain"):
        for name in _imported_roots(module):
            root = name.split(".")[0]
            if root != "apex":
                # Standard library is fine; anything else must be allow-listed.
                if root in DOMAIN_ALLOWED_THIRD_PARTY:
                    continue
                if _is_stdlib(root):
                    continue
                violations.append(f"{_relative(module)} imports third-party {name!r}")
            elif name not in DOMAIN_ALLOWED_APEX and not name.startswith("apex.domain"):
                violations.append(f"{_relative(module)} imports {name!r}")

    assert not violations, "domain layer must stay pure:\n  " + "\n  ".join(violations)


def test_ports_declare_no_implementations() -> None:
    """Ports are protocols only — no vendor SDK may appear in them.

    A port that imports its vendor has stopped being an abstraction.
    """
    violations: list[str] = []
    for module in _module_files(SRC / "ports"):
        for name in _imported_roots(module):
            if name.split(".")[0] in VENDOR_SDKS:
                violations.append(f"{_relative(module)} imports vendor SDK {name!r}")
    assert not violations, "ports must not import vendor SDKs:\n  " + "\n  ".join(violations)


def test_vendor_sdks_confined_to_adapters() -> None:
    """MetaTrader5, oandapyV20 and friends appear only under adapters/.

    This is what makes adding or replacing a broker a bounded change. The
    previous system leaked broker imports into engine code, which is why a
    single broker quirk could reach into position sizing.
    """
    violations: list[str] = []
    for module in _module_files(SRC):
        if "adapters" in module.relative_to(SRC).parts:
            continue
        for name in _imported_roots(module):
            if name.split(".")[0] in VENDOR_SDKS:
                violations.append(f"{_relative(module)} imports vendor SDK {name!r}")
    assert not violations, "vendor SDKs belong in adapters/:\n  " + "\n  ".join(violations)


def test_django_is_confined_to_storage_and_web() -> None:
    """The framework may not reach into the trading logic.

    The same rule as the vendor SDKs, for the same reason. Domain, ports,
    adapters, application and backtest were all built and tested before any
    database existed, and they have to stay that way — a QuerySet in the risk
    manager would mean the engine could no longer be run against a fixture, and
    that testability is the property everything else here rests on.

    ``apex.application`` holds a :class:`~apex.storage.database.Database` and
    calls repositories, which is the intended seam: it names the module, not the
    framework.
    """
    allowed = {"storage", "web", "settings.py", "urls.py", "asgi.py"}
    violations: list[str] = []
    for module in _module_files(SRC):
        parts = module.relative_to(SRC).parts
        if parts[0] in allowed:
            continue
        for name in _imported_roots(module):
            if name.split(".")[0] == "django":
                violations.append(f"{_relative(module)} imports {name!r}")
    assert not violations, "django belongs in storage/ and web/:\n  " + "\n  ".join(
        violations
    )


def test_application_does_not_import_web() -> None:
    """Orchestration must not depend on the delivery layer.

    The engines run in a separate process from the web app and must be able to
    run with no web layer present at all.
    """
    violations: list[str] = []
    for module in _module_files(SRC / "application"):
        for name in _imported_roots(module):
            if name.startswith("apex.web"):
                violations.append(f"{_relative(module)} imports {name!r}")
    assert not violations, "application must not import web:\n  " + "\n  ".join(violations)


def test_no_direct_wall_clock_use() -> None:
    """Nothing outside infra/ calls ``datetime.now`` or ``asyncio.sleep``.

    Both must go through the injected :class:`~apex.ports.clock.Clock`. A single
    direct call silently breaks backtest/live parity: the backtest still runs
    and still produces a number, and the number is wrong.
    """
    allowed = {
        SRC / "infra" / "clock.py",
        SRC / "timeutil.py",
        # Retry backoff between failed HTTP calls to a real venue. This is the
        # one kind of waiting with no simulated equivalent: the simulated broker
        # never fails transiently and never retries, so nothing here executes in
        # a backtest and no parity is at stake. Everything else that waits —
        # anything an engine does between cycles — goes through the Clock.
        SRC / "adapters" / "brokers" / "base.py",
    }
    violations: list[str] = []

    for module in _module_files(SRC):
        if module in allowed:
            continue
        tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            attr = node.func.attr
            owner = node.func.value
            owner_name = owner.id if isinstance(owner, ast.Name) else None

            if attr in {"now", "utcnow", "today"} and owner_name == "datetime":
                violations.append(f"{_relative(module)}:{node.lineno} calls datetime.{attr}()")
            elif attr == "sleep" and owner_name == "asyncio":
                violations.append(f"{_relative(module)}:{node.lineno} calls asyncio.sleep()")

    assert not violations, "use the injected Clock, not the wall clock:\n  " + "\n  ".join(
        violations
    )


def _is_stdlib(root: str) -> bool:
    import sys

    return root in sys.stdlib_module_names


@pytest.mark.parametrize(
    "layer",
    [
        "domain",
        "ports",
        "adapters",
        "application",
        "backtest",
        "infra",
        "storage",
        "web",
        "config",
    ],
)
def test_every_layer_exists(layer: str) -> None:
    """Guard against a layer being deleted or renamed without updating these tests."""
    assert (SRC / layer).is_dir(), f"missing layer directory: {layer}"
