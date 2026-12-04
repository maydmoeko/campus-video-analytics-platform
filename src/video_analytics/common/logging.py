"""Structured UTC logging with automatic secret and URL credential redaction."""

from __future__ import annotations

import logging
import os
import re
import sys
from datetime import datetime, timezone
from typing import TextIO

from video_analytics.common.paths import get_repo_root, read_dotenv_values

_URL_PASSWORD_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://[^:/@\s]+:)([^@\s]+)(@)")
_ENC_TOKEN_RE = re.compile(r"ENC\([^)\s]*\)")
_ROOT_LOGGER_NAME = "video_analytics"


def redact_sensitive_text(message: str) -> str:
    """Mask embedded URL passwords (`scheme://user:pass@`) and `ENC(...)` tokens."""
    masked = _URL_PASSWORD_RE.sub(r"\1***REDACTED***\3", message)
    return _ENC_TOKEN_RE.sub("ENC(***REDACTED***)", masked)


class _SecretRedactingUTCFormatter(logging.Formatter):
    """Formats log records with ISO-8601 UTC timestamps and redacts secrets."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        return redact_sensitive_text(rendered)


def configure_logging(
    level: str | int | None = None,
    *,
    stream: TextIO | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure the `video_analytics` package logger idempotently."""
    resolved_level = (
        level
        or os.environ.get("LOG_LEVEL", "").strip()
        or str(read_dotenv_values(get_repo_root() / ".env").get("LOG_LEVEL") or "").strip()
        or "INFO"
    )
    if isinstance(resolved_level, str):
        numeric_level = getattr(logging, resolved_level.upper(), logging.INFO)
    else:
        numeric_level = int(resolved_level)

    pkg_logger = logging.getLogger(_ROOT_LOGGER_NAME)
    pkg_logger.setLevel(numeric_level)
    pkg_logger.propagate = False

    if force:
        pkg_logger.handlers.clear()

    if not pkg_logger.handlers:
        handler = logging.StreamHandler(stream or sys.stderr)
        handler.setLevel(numeric_level)
        handler.setFormatter(
            _SecretRedactingUTCFormatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
            )
        )
        pkg_logger.addHandler(handler)

    return pkg_logger


def get_logger(name: str = _ROOT_LOGGER_NAME) -> logging.Logger:
    """Return a child logger under `video_analytics`, ensuring root configuration."""
    root = logging.getLogger(_ROOT_LOGGER_NAME)
    if not root.handlers:
        configure_logging()
    if name == _ROOT_LOGGER_NAME or name.startswith(f"{_ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")

