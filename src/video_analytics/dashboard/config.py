"""Idiomatic Flask 3.x configuration class hierarchy (`[REQ-010-01]`)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
import os
from pathlib import Path
import secrets
from typing import Any

from flask import Flask

from video_analytics.common.paths import get_repo_root, read_dotenv_values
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
    UI_PROFILE = "seminar2"
    TESTING = False
    DEBUG = False


class DevelopmentConfig(BaseConfig):
    """Local workstation development configuration."""

    ENV_NAME = "development"
    UI_PROFILE = "seminar2"
    SESSION_COOKIE_SECURE = False


class TestingConfig(BaseConfig):
    """Automated `pytest` configuration."""

    ENV_NAME = "testing"
    UI_PROFILE = "full"
    TESTING = True
    SESSION_COOKIE_SECURE = False


class ProductionConfig(BaseConfig):
    """Hardened campus GPU server production configuration."""

    ENV_NAME = "production"
    UI_PROFILE = "seminar2"
    SESSION_COOKIE_SECURE = True


VALID_UI_PROFILES: tuple[str, ...] = ("seminar2", "full")


_CONFIG_BY_ENV: dict[str, type[BaseConfig]] = {
    "development": DevelopmentConfig,
    "dev": DevelopmentConfig,
    "testing": TestingConfig,
    "test": TestingConfig,
    "production": ProductionConfig,
    "prod": ProductionConfig,
}


def resolve_config_class(
    env_name: str | None = None,
    *,
    extra_env: Mapping[str, str | None] | None = None,
) -> type[BaseConfig]:
    """Return the `BaseConfig` subclass matching `env_name` or `CVA_ENV`/`FLASK_ENV` (fails closed on unknown values)."""
    dotenv_cva = str(extra_env.get("CVA_ENV") or "").strip() if extra_env is not None else ""
    dotenv_flask = str(extra_env.get("FLASK_ENV") or "").strip() if extra_env is not None else ""
    raw = (
        (env_name or "").strip()
        or os.environ.get("CVA_ENV", "").strip()
        or os.environ.get("FLASK_ENV", "").strip()
        or dotenv_cva
        or dotenv_flask
        or "development"
    ).lower()
    cfg_cls = _CONFIG_BY_ENV.get(raw)
    if cfg_cls is None:
        valid = ", ".join(sorted(_CONFIG_BY_ENV))
        raise ValueError(
            f"Unrecognized environment {raw!r} from CVA_ENV/FLASK_ENV; expected one of: {valid}."
        )
    return cfg_cls


def _resolve_cookie_secure(
    overrides: dict[str, Any],
    *,
    is_prod: bool,
    extra_env: Mapping[str, str | None] | None = None,
) -> bool:
    if "SESSION_COOKIE_SECURE" in overrides:
        return bool(overrides["SESSION_COOKIE_SECURE"])
    raw = os.environ.get("SESSION_COOKIE_SECURE", "").strip().lower()
    if not raw and extra_env is not None:
        dotenv_cookie = str(extra_env.get("SESSION_COOKIE_SECURE") or "").strip().lower()
        dotenv_env = (
            str(extra_env.get("CVA_ENV") or extra_env.get("FLASK_ENV") or "")
            .strip()
            .lower()
        )
        if (
            not is_prod
            or dotenv_cookie in {"1", "true", "yes", "on"}
            or dotenv_env in {"production", "prod"}
        ):
            raw = dotenv_cookie
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return is_prod


def _resolve_secret_key(
    explicit: str | None = None,
    *,
    is_prod: bool = False,
    extra_env: Mapping[str, str | None] | None = None,
    env_file: Path | None = None,
) -> str:
    if explicit and str(explicit).strip():
        return decrypt_if_encrypted(str(explicit).strip(), env_file=env_file)
    env_key = os.environ.get("FLASK_SECRET_KEY", "").strip()
    if not env_key and extra_env is not None:
        env_key = str(extra_env.get("FLASK_SECRET_KEY") or "").strip()
    if env_key and not env_key.upper().startswith("CHANGE_ME"):
        return decrypt_if_encrypted(env_key, env_file=env_file)
    if is_prod:
        raise RuntimeError(
            "FLASK_SECRET_KEY must be configured in production mode (cannot auto-generate per worker)."
        )
    return secrets.token_hex(32)


def _resolve_ui_profile(
    overrides: Mapping[str, Any],
    *,
    cfg_cls: type[BaseConfig],
    extra_env: Mapping[str, str | None] | None = None,
) -> str:
    explicit = str(
        overrides.get("UI_PROFILE") or overrides.get("CVA_UI_PROFILE") or ""
    ).strip()
    env_val = os.environ.get("CVA_UI_PROFILE", "").strip()
    dotenv_val = (
        str(extra_env.get("CVA_UI_PROFILE") or "").strip()
        if extra_env is not None
        else ""
    )
    resolved = (explicit or env_val or dotenv_val or cfg_cls.UI_PROFILE).lower()
    if resolved not in VALID_UI_PROFILES:
        valid = ", ".join(VALID_UI_PROFILES)
        raise ValueError(
            f"Unrecognized UI_PROFILE {resolved!r}; expected one of: {valid}."
        )
    return resolved


def apply_app_configuration(
    app: Flask, test_config: dict[str, Any] | None = None
) -> tuple[bool, Path]:
    """Populate `app.config` from the resolved `BaseConfig` subclass + env + explicit overrides."""
    overrides = dict(test_config or {})

    repo_root = (
        Path(overrides["REPO_ROOT"]).resolve()
        if overrides.get("REPO_ROOT")
        else get_repo_root()
    )
    env_file = repo_root / ".env"
    dotenv_vals = read_dotenv_values(env_file)

    explicit_env = str(overrides.get("CVA_ENV") or "").strip() or None
    if bool(overrides.get("TESTING", False)):
        cfg_cls: type[BaseConfig] = TestingConfig
    else:
        cfg_cls = resolve_config_class(explicit_env, extra_env=dotenv_vals)

    app.config.from_object(cfg_cls)

    is_prod = (
        cfg_cls is ProductionConfig
        and not bool(overrides.get("TESTING", False))
        and not bool(overrides.get("DEBUG", False))
    )
    secret_key = _resolve_secret_key(
        overrides.get("SECRET_KEY"),
        is_prod=is_prod,
        extra_env=dotenv_vals,
        env_file=env_file,
    )
    cookie_secure = _resolve_cookie_secure(
        overrides, is_prod=is_prod, extra_env=dotenv_vals
    )
    raw_upload_mb = (
        overrides.get("MAX_UPLOAD_MB")
        or os.environ.get("MAX_UPLOAD_MB", "").strip()
        or str(dotenv_vals.get("MAX_UPLOAD_MB") or "").strip()
        or cfg_cls.MAX_UPLOAD_MB
    )
    max_upload_mb = int(raw_upload_mb)
    if overrides.get("TRUSTED_PROXY_COUNT") is not None:
        proxy_count = int(overrides["TRUSTED_PROXY_COUNT"])
    else:
        raw_proxy = (
            os.environ.get("TRUSTED_PROXY_COUNT", "").strip()
            or str(dotenv_vals.get("TRUSTED_PROXY_COUNT") or "").strip()
            or "0"
        )
        proxy_count = int(raw_proxy)

    ui_profile = _resolve_ui_profile(
        overrides, cfg_cls=cfg_cls, extra_env=dotenv_vals
    )

    app.config.update(
        SECRET_KEY=secret_key,
        SESSION_COOKIE_SECURE=cookie_secure,
        MAX_UPLOAD_MB=max_upload_mb,
        MAX_CONTENT_LENGTH=max_upload_mb * 1024 * 1024,
        TRUSTED_PROXY_COUNT=max(0, proxy_count),
        REPO_ROOT=str(repo_root),
        UI_PROFILE=ui_profile,
    )
    app.config.update(overrides)
    app.config["UI_PROFILE"] = _resolve_ui_profile(
        app.config, cfg_cls=cfg_cls, extra_env=dotenv_vals
    )
    if "MAX_UPLOAD_MB" in overrides and "MAX_CONTENT_LENGTH" not in overrides:
        app.config["MAX_CONTENT_LENGTH"] = int(overrides["MAX_UPLOAD_MB"]) * 1024 * 1024

    return is_prod, repo_root
