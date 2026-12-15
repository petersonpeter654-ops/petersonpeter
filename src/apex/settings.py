"""Django settings.

Django needs its configuration before a model class can even be defined, which
makes this the one module that has to be importable and correct before anything
else. It is deliberately thin: everything that varies by deployment already
lives in :mod:`apex.config`, and duplicating it here would create a second place
to look and a second place to be wrong.

Two things are read from the environment rather than stated here, for the same
reason they always are — they are secrets, and this file is committed:

``APEX_DATABASE_URL``
    The same variable the rest of the system uses, in SQLAlchemy's URL form.
    :func:`database_from_url` translates it, so one variable configures both
    while the conversion is in progress and there is never a moment where two
    URLs can disagree about which database is the real one.

``APEX_SECRET_KEY``
    Signs sessions and CSRF tokens. There is a development fallback and it is
    refused outside development, because a signing key that ships in source is
    not a signing key.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import unquote, urlparse

__all__ = ["BASE_DIR", "database_from_url"]

BASE_DIR = Path(__file__).resolve().parent.parent.parent

DEV_SECRET_KEY = "dev-only-not-a-secret-do-not-deploy-with-this"

_ENVIRONMENT = os.environ.get("APEX_ENVIRONMENT", "dev").strip().lower()

SECRET_KEY = os.environ.get("APEX_SECRET_KEY", "").strip() or DEV_SECRET_KEY
if SECRET_KEY == DEV_SECRET_KEY and _ENVIRONMENT == "prod":
    raise RuntimeError(
        "APEX_SECRET_KEY is unset in production. It signs session cookies and "
        "CSRF tokens; a key that ships in source signs nothing."
    )

DEBUG = _ENVIRONMENT == "dev"
"""Never on outside development. Django's debug page renders local variables,
and in this system those include broker credentials on their way to an adapter."""

ALLOWED_HOSTS = [
    host.strip()
    for host in os.environ.get("APEX_ALLOWED_HOSTS", "127.0.0.1,localhost").split(",")
    if host.strip()
]


# ── Database ────────────────────────────────────────────────────────────────


def database_from_url(url: str) -> dict[str, object]:
    """Translate a SQLAlchemy URL into Django's database settings.

    One environment variable configures both stacks. The alternative — a second
    Django-shaped variable — creates a pair that can disagree, and the failure
    mode of disagreement is a trader writing to one database while the dashboard
    reads another and reports an engine that is doing nothing.

    The async driver suffixes (``+asyncpg``, ``+aiosqlite``) are accepted and
    stripped. Django's ORM is synchronous and drives the same databases through
    its own drivers, but a deployment configured before the move to Django still
    has the old form in its environment — and quietly pointing at a different
    database would be the worst available way to handle that.

    Raises:
        ValueError: on a backend with no Django equivalent, rather than falling
            back to SQLite. A silent fallback would start cleanly against an
            empty local file while production data sat untouched.
    """
    parsed = urlparse(url)
    scheme = parsed.scheme.split("+", 1)[0]

    if scheme == "sqlite":
        # sqlite:///./apex.db -> ./apex.db ; sqlite:////abs/path -> /abs/path
        name = url.split("///", 1)[1] if "///" in url else ":memory:"
        return {"ENGINE": "django.db.backends.sqlite3", "NAME": name}

    if scheme in ("postgresql", "postgres"):
        return {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": parsed.path.lstrip("/"),
            "USER": unquote(parsed.username or ""),
            "PASSWORD": unquote(parsed.password or ""),
            "HOST": parsed.hostname or "",
            "PORT": str(parsed.port or ""),
        }

    raise ValueError(
        f"no Django backend for database URL scheme {scheme!r}. Add one rather "
        "than letting this fall back to SQLite, which would start cleanly "
        "against the wrong database."
    )


DATABASES = {
    "default": database_from_url(
        os.environ.get("APEX_DATABASE_URL", "sqlite:///./apex.db")
    )
}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
"""Unused — every table here has an explicit UUID string primary key — but
Django warns on every model without it."""

INSTALLED_APPS = [
    # apex.web is FIRST, and the order is load-bearing. Templates are searched
    # in this order, so this is what lets web/templates/admin/base_site.html
    # override the one django.contrib.admin ships — which is how the admin comes
    # to wear the console's header instead of Django's. Move it back below the
    # contrib apps and the admin silently reverts to looking like Django.
    "apex.web",
    # The admin and the session framework are the reason the contrib apps are
    # here at all. They bring their own tables — sessions, content types,
    # permissions, the admin log — which is a real cost in a schema that was
    # otherwise entirely ours. It buys a working admin site over every model in
    # this system, which is a great deal more than it costs to maintain.
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "apex.storage",
]

AUTH_USER_MODEL = "apex.UserRow"

PASSWORD_HASHERS = [
    # Argon2id first, and the only one that matters: it is what every hash in
    # this database was made with. The rest are listed so that a hash made by an
    # older deployment can still be verified and transparently upgraded on the
    # next successful login, rather than locking someone out.
    "django.contrib.auth.hashers.Argon2PasswordHasher",
    "django.contrib.auth.hashers.PBKDF2PasswordHasher",
    "django.contrib.auth.hashers.ScryptPasswordHasher",
]

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
     "OPTIONS": {"min_length": 12}},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    # Serves CSS and JS under any ASGI server. Django only serves static files
    # itself under `runserver`, so without this the dashboard runs stylesheet-less
    # in production — which is exactly the kind of failure that looks like a
    # browser problem for an hour before anyone checks a status code.
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "apex.urls"
ASGI_APPLICATION = "apex.asgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.template.context_processors.static",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ]
        },
    }
]

STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "staticfiles"

STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {
        # Hashed filenames and compression. The hash is what lets the cache
        # headers be aggressive without a deploy ever serving a stale stylesheet.
        "BACKEND": "whitenoise.storage.CompressedManifestStaticFilesStorage",
    },
}

WHITENOISE_AUTOREFRESH = DEBUG
"""In development, notice an edited file instead of the manifest's copy."""

LOGIN_URL = "/login"
LOGIN_REDIRECT_URL = "/"
LOGOUT_REDIRECT_URL = "/login"

# ── Session and CSRF hardening ──────────────────────────────────────────────
#
# These endpoints start and stop live trading, so the defaults are tightened
# rather than accepted.

SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Strict"
SESSION_EXPIRE_AT_BROWSER_CLOSE = False
SESSION_COOKIE_AGE = 60 * 60 * 4
"""Four hours. Long enough to work through an incident, short enough that a
session left open on a laptop in a coffee shop expires on its own."""

CSRF_COOKIE_HTTPONLY = False
"""Read by the form template, not by script — Django's own pattern. The token
is useless without the session cookie, which is HttpOnly."""
CSRF_COOKIE_SAMESITE = "Strict"

SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "same-origin"
X_FRAME_OPTIONS = "DENY"

if _ENVIRONMENT == "prod":
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_SSL_REDIRECT = True
    SECURE_HSTS_SECONDS = 60 * 60 * 24 * 365
    SECURE_HSTS_INCLUDE_SUBDOMAINS = True

USE_TZ = True
"""Non-negotiable. Every instant in this system is UTC-aware, and a naive
datetime reaching a bar timestamp shifts a candle by the server's offset."""

TIME_ZONE = "UTC"
USE_I18N = False
