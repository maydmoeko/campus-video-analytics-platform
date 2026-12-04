"""Idiomatic Flask 3.x configuration class hierarchy (`[REQ-010-01]`)."""

from __future__ import annotations

from datetime import timedelta
import os
from pathlib import Path
import secrets
from typing import Any

from flask import Flask

from video_analytics.common.paths import get_repo_root
from video_analytics.common.security import decrypt_if_encrypted


class BaseConfig:
    """Shared defaults across Development, Testing, and Production environments."""

    SESSION_COOKIE_NAME = "cva_session"
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = False
    PERMANENT_SESSION_LIFETIME = timedelta(hours=8)
    JSON_SORT_KEYS = False
    MAX_UPLOAD_MB = 512
    MAX_CONTENT_LENGTH = 512 * 1024 * 1024
    TRUSTED_PROXY_COUNT = 0
    ALLOW_LOOPBACK_STREAM = False
    TESTING = False
    DEBUG = False


class DevelopmentConfig(BaseConfig):
    """Local workstation development configuration."""

    ENV_NAME = "development"
    SESSION_COOKIE_SECURE = False


class TestingConfig(BaseConfig):
    """Automated `pytest` configuration."""

    ENV_NAME = "testing"
    TESTING = True
    SESSION_COOKIE_SECURE = False


class ProductionConfig(BaseConfig):
    """Hardened campus GPU server production configuration."""

    ENV_NAME = "production"
    SESSION_COOKIE_SECURE = True


_CONFIG_BY_ENV: dict[str, type[BaseConfig]] = {
    "development": DevelopmentConfig,
    "dev": DevelopmentConfig,
    "testing": TestingConfig,
    "test": TestingConfig,
    "production": ProductionConfig,
    "prod": ProductionConfig,
}


def resolve_config_class(env_name: str | None = None) -> type[BaseConfig]:
    """Return the `BaseConfig` subclass matching `env_name` or `CVA_ENV`/`FLASK_ENV` (fails closed on unknown values)."""
    raw = (
        (env_name or "").strip()
        or os.environ.get("CVA_ENV", "").strip()
        or os.environ.get("FLASK_ENV", "").strip()
        or "development"
    ).lower()
    cfg_cls = _CONFIG_BY_ENV.get(raw)
    if cfg_cls is None:
        valid = ", ".join(sorted(_CONFIG_BY_ENV))
        raise ValueError(
            f"Unrecognized environment {raw!r} from CVA_ENV/FLASK_ENV; expected one of: {valid}."
        )
    return cfg_cls


def _resolve_cookie_secure(overrides: dict[str, Any], *, is_prod: bool) -> bool:
    if "SESSION_COOKIE_SECURE" in overrides:
        return bool(overrides["SESSION_COOKIE_SECURE"])
    raw = os.environ.get("SESSION_COOKIE_SECURE", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return is_prod


def _resolve_secret_key(explicit: str | None = None, *, is_prod: bool = False) -> str:
    if explicit and str(explicit).strip():
        return decrypt_if_encrypted(str(explicit).strip())
    env_key = os.environ.get("FLASK_SECRET_KEY", "").strip()
    if env_key and not env_key.upper().startswith("CHANGE_ME"):
        return decrypt_if_encrypted(env_key)
    if is_prod:
        raise RuntimeError(
            "FLASK_SECRET_KEY must be configured in production mode (cannot auto-generate per worker)."
        )
    return secrets.token_hex(32)


def apply_app_configuration(
    app: Flask, test_config: dict[str, Any] | None = None
) -> tuple[bool, Path]:
    """Populate `app.config` from the resolved `BaseConfig` subclass + env + explicit overrides."""
    pkg_dir = Path(__file__).resolve().parent
    overrides = dict(test_config or {})

    explicit_env = str(overrides.get("CVA_ENV") or "").strip() or None
    if bool(overrides.get("TESTING", False)):
        cfg_cls: type[BaseConfig] = TestingConfig
    else:
        cfg_cls = resolve_config_class(explicit_env)

    app.config.from_object(cfg_cls)

    is_prod = (
        cfg_cls is ProductionConfig
        and not bool(overrides.get("TESTING", False))
        and not bool(overrides.get("DEBUG", False))
    )
    secret_key = _resolve_secret_key(overrides.get("SECRET_KEY"), is_prod=is_prod)
    cookie_secure = _resolve_cookie_secure(overrides, is_prod=is_prod)
    max_upload_mb = int(
        overrides.get("MAX_UPLOAD_MB")
        or os.environ.get("MAX_UPLOAD_MB")
        or cfg_cls.MAX_UPLOAD_MB
    )
    proxy_count = int(
        overrides.get("TRUSTED_PROXY_COUNT")
        if overrides.get("TRUSTED_PROXY_COUNT") is not None
        else os.environ.get("TRUSTED_PROXY_COUNT", "0")
    )

    repo_root = (
        Path(overrides["REPO_ROOT"]).resolve()
        if overrides.get("REPO_ROOT")
        else get_repo_root()
    )

    app.config.update(
        SECRET_KEY=secret_key,
        SESSION_COOKIE_SECURE=cookie_secure,
        MAX_UPLOAD_MB=max_upload_mb,
        MAX_CONTENT_LENGTH=max_upload_mb * 1024 * 1024,
        TRUSTED_PROXY_COUNT=max(0, proxy_count),
        REPO_ROOT=str(repo_root),
    )
    app.config.update(overrides)
    if "MAX_UPLOAD_MB" in overrides and "MAX_CONTENT_LENGTH" not in overrides:
        app.config["MAX_CONTENT_LENGTH"] = int(overrides["MAX_UPLOAD_MB"]) * 1024 * 1024

    return is_prod, repo_root
