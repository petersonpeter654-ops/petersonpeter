"""Configuration loading.

One YAML file describes structure; the environment supplies secrets and a
handful of deployment overrides. Loading happens exactly once, at process
startup, and the result is immutable.

Validation failures are formatted into something an operator can act on. A raw
pydantic ``ValidationError`` on a nested config tree is accurate and nearly
unreadable; at 3am the difference matters.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import ValidationError

from apex.config.schema import AppConfig, Environment, TradingMode
from apex.config.secrets import ENV_PREFIX, Secret, require_env
from apex.errors import ConfigNotFoundError, ConfigValidationError

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "database_url",
    "load_config",
    "session_secret",
]

DEFAULT_CONFIG_PATH: Final = Path("config/config.yaml")

# Deployment knobs that legitimately differ between environments running the
# same config file. Kept to a deliberate minimum: every override here is a way
# for the running system to disagree with the file in version control, so the
# list should stay short and each entry should be justifiable.
_ENV_OVERRIDES: Final[dict[str, tuple[str, ...]]] = {
    f"{ENV_PREFIX}ENVIRONMENT": ("environment",),
    f"{ENV_PREFIX}MODE": ("mode",),
    f"{ENV_PREFIX}LOG_LEVEL": ("logging", "level"),
    f"{ENV_PREFIX}LOG_JSON": ("logging", "json_output"),
    f"{ENV_PREFIX}WEB_HOST": ("web", "host"),
    f"{ENV_PREFIX}WEB_PORT": ("web", "port"),
}

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


def _coerce_scalar(text: str) -> Any:
    """Interpret an environment string as bool or int where unambiguous.

    Environment variables are always strings; the schema expects typed values.
    Anything not clearly a bool or an int is passed through as a string and left
    for pydantic to validate.
    """
    lowered = text.strip().lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    try:
        return int(text)
    except ValueError:
        return text


def _set_path(tree: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    """Assign ``value`` at a nested key path, creating intermediate dicts."""
    node = tree
    for key in path[:-1]:
        existing = node.get(key)
        if not isinstance(existing, dict):
            existing = {}
            node[key] = existing
        node = existing
    node[path[-1]] = value


def _apply_env_overrides(raw: dict[str, Any]) -> list[str]:
    """Apply whitelisted environment overrides. Returns the names applied."""
    applied: list[str] = []
    for env_name, path in _ENV_OVERRIDES.items():
        text = os.environ.get(env_name)
        if text is None or not text.strip():
            continue
        _set_path(raw, path, _coerce_scalar(text))
        applied.append(env_name)
    return applied


def _format_validation_error(exc: ValidationError, source: Path) -> str:
    """Render a pydantic error as an operator-readable report."""
    lines = [f"Configuration in {source} is invalid:", ""]
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        lines.append(f"  {location}")
        lines.append(f"      {error['msg']}")
        if "input" in error and error["input"] is not None:
            shown = repr(error["input"])
            if len(shown) > 120:
                shown = shown[:117] + "..."
            lines.append(f"      got: {shown}")
        lines.append("")
    return "\n".join(lines).rstrip()


def load_config(path: Path | str | None = None) -> AppConfig:
    """Load, override, validate and freeze the application configuration.

    Resolution order for the file: the ``path`` argument, then
    ``APEX_CONFIG_PATH``, then ``config/config.yaml`` relative to the working
    directory.

    Args:
        path: Explicit config file path. Overrides the environment.

    Returns:
        A frozen :class:`AppConfig`.

    Raises:
        ConfigNotFoundError: if the file does not exist.
        ConfigValidationError: if the file is not valid YAML, is not a mapping,
            or fails schema validation.
    """
    resolved = Path(path) if path is not None else _default_config_path()

    if not resolved.is_file():
        raise ConfigNotFoundError(
            f"Configuration file not found: {resolved}. "
            f"Pass a path, set {ENV_PREFIX}CONFIG_PATH, or create "
            f"{DEFAULT_CONFIG_PATH}."
        )

    try:
        text = resolved.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigValidationError(f"Cannot read {resolved}: {exc}") from exc

    try:
        # safe_load, not load: a config file must never be able to construct
        # arbitrary Python objects.
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigValidationError(f"{resolved} is not valid YAML: {exc}") from exc

    if raw is None:
        raise ConfigValidationError(f"{resolved} is empty.")
    if not isinstance(raw, dict):
        raise ConfigValidationError(
            f"{resolved} must contain a mapping at the top level, found {type(raw).__name__}."
        )

    _apply_env_overrides(raw)

    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigValidationError(_format_validation_error(exc, resolved)) from exc


def _default_config_path() -> Path:
    from_env = os.environ.get(f"{ENV_PREFIX}CONFIG_PATH", "").strip()
    return Path(from_env) if from_env else DEFAULT_CONFIG_PATH


def database_url() -> Secret:
    """Return the database URL from ``APEX_DATABASE_URL``.

    Kept out of the schema because it embeds a password. Must be an async
    driver URL — ``postgresql+asyncpg://`` or ``sqlite+aiosqlite://`` — since
    every database call in this system is awaited. A synchronous URL fails at
    first query with an opaque greenlet error, so it is rejected here where the
    message can say what is actually wrong.

    Raises:
        ConfigNotFoundError: if unset.
        ConfigValidationError: if the driver is synchronous.
    """
    url = require_env(f"{ENV_PREFIX}DATABASE_URL", context="the database connection")

    sync_drivers = ("postgresql://", "postgres://", "sqlite://", "mysql://")
    if url.startswith(sync_drivers):
        raise ConfigValidationError(
            f"{ENV_PREFIX}DATABASE_URL uses a synchronous driver. Use "
            "'postgresql+asyncpg://...' or 'sqlite+aiosqlite://...'."
        )
    return Secret(url)


def session_secret(*, environment: Environment) -> Secret:
    """Return the web session signing key from ``APEX_SESSION_SECRET``.

    In development an absent key is generated per process, which is convenient
    and harmless: it only means sessions do not survive a restart. In staging
    and production it is required, because a per-process key means sessions
    break on every deploy and — with more than one web worker — break randomly
    between them.

    Raises:
        ConfigNotFoundError: if unset outside development.
        ConfigValidationError: if set but too short to be a useful signing key.
    """
    name = f"{ENV_PREFIX}SESSION_SECRET"
    value = os.environ.get(name, "").strip()

    if not value:
        if environment is Environment.DEV:
            import secrets as _stdlib_secrets

            return Secret(_stdlib_secrets.token_urlsafe(48))
        raise ConfigNotFoundError(
            f"{name} is required in {environment.value}. Generate one with "
            "`python -c 'import secrets; print(secrets.token_urlsafe(48))'`."
        )

    if len(value) < 32:
        raise ConfigValidationError(
            f"{name} is {len(value)} characters; at least 32 are required for a "
            "session signing key."
        )
    return Secret(value)


def describe(config: AppConfig) -> dict[str, Any]:
    """Summarise configuration for a startup log line.

    Deliberately shallow — enough to confirm what is running, short enough that
    it does not bury the rest of the startup sequence.
    """
    return {
        "environment": config.environment.value,
        "mode": config.mode.value,
        "engines_enabled": sorted(
            name for name, engine in config.engines.items() if engine.enabled
        ),
        "engines_configured": sorted(config.engines),
        "web_bind": f"{config.web.host}:{config.web.port}",
        "live_trading": config.mode is TradingMode.LIVE,
    }
