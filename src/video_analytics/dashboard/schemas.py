"""Typed request payload & query-parameter validation helpers (`[REQ-010-05]`)."""

from __future__ import annotations

from typing import Any

from flask import request


class RequestValidationError(ValueError):
    """Raised when an incoming HTTP JSON body or query parameter fails type/range validation."""


def read_json_object() -> dict[str, Any]:
    """Parse JSON request body as a `dict`, raising `RequestValidationError` if non-object."""
    if not request.data:
        return {}
    data = request.get_json(silent=True)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise RequestValidationError("JSON request payload must be an object.")
    return data


def parse_int(
    payload: dict[str, Any],
    key: str,
    *,
    default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
    allow_none: bool = False,
) -> int | None:
    """Parse `payload[key]` as an integer cleanly (rejects booleans and malformed strings with 400)."""
    raw = payload.get(key)
    if raw is None or raw == "":
        if allow_none:
            return default
        if default is not None:
            return default
        raise RequestValidationError(f"Field {key!r} is required and must be an integer.")
    if isinstance(raw, bool):
        raise RequestValidationError(f"Field {key!r} must be an integer, not boolean.")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise RequestValidationError(f"Field {key!r} must be a valid integer.") from exc
    if minimum is not None and val < minimum:
        raise RequestValidationError(f"Field {key!r} must be >= {minimum}.")
    if maximum is not None and val > maximum:
        raise RequestValidationError(f"Field {key!r} must be <= {maximum}.")
    return val


def parse_float(
    payload: dict[str, Any],
    key: str,
    *,
    default: float | None = None,
    minimum: float | None = None,
    maximum: float | None = None,
    allow_none: bool = False,
) -> float | None:
    """Parse `payload[key]` as a float cleanly."""
    raw = payload.get(key)
    if raw is None or raw == "":
        if allow_none:
            return default
        if default is not None:
            return default
        raise RequestValidationError(f"Field {key!r} is required and must be a number.")
    if isinstance(raw, bool):
        raise RequestValidationError(f"Field {key!r} must be a number, not boolean.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise RequestValidationError(f"Field {key!r} must be a valid number.") from exc
    if minimum is not None and val < minimum:
        raise RequestValidationError(f"Field {key!r} must be >= {minimum}.")
    if maximum is not None and val > maximum:
        raise RequestValidationError(f"Field {key!r} must be <= {maximum}.")
    return val


def parse_bool(payload: dict[str, Any], key: str, *, default: bool = False) -> bool:
    """Parse `payload[key]` as a boolean."""
    if key not in payload or payload[key] is None:
        return default
    raw = payload[key]
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in {0, 1}:
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
    raise RequestValidationError(f"Field {key!r} must be a boolean.")


def query_opt_int(name: str) -> int | None:
    """Parse optional positive integer query parameter."""
    raw = (request.args.get(name) or "").strip()
    return int(raw) if raw.isdigit() else None


def query_int(
    name: str,
    default: int,
    *,
    minimum: int = 1,
    maximum: int | None = None,
) -> int:
    """Parse bounded integer query parameter."""
    raw = (request.args.get(name) or "").strip()
    val = int(raw) if raw.isdigit() else default
    val = max(minimum, val)
    if maximum is not None:
        val = min(maximum, val)
    return val
