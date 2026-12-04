"""Centralized Flask error handlers with JSON/HTML negotiation & path sanitization (`[REQ-010-05]`)."""

from __future__ import annotations

from pathlib import Path

from flask import Flask, Response, current_app, jsonify, render_template, request
from werkzeug.exceptions import (
    Forbidden,
    Gone,
    HTTPException,
    NotFound,
    RequestEntityTooLarge,
    TooManyRequests,
)

from video_analytics.common.config import ConfigValidationError
from video_analytics.common.logging import get_logger
from video_analytics.dashboard.schemas import RequestValidationError

logger = get_logger("dashboard.errors")


class ResourceNotFoundError(LookupError):
    """Raised when a requested entity or file resource does not exist (`404`)."""


class ResourceConflictError(RuntimeError):
    """Raised when an operation conflicts with active resource state (`409`)."""


def wants_json_response() -> bool:
    """Return True when the caller is an `/api/*` endpoint, `/video_feed`, or sent JSON."""
    if request.path.startswith("/api/") or request.path == "/video_feed" or request.is_json:
        return True
    best = request.accept_mimetypes.best_match(["application/json", "text/html"])
    return bool(
        best == "application/json"
        and request.accept_mimetypes[best] > request.accept_mimetypes["text/html"]
    )


def sanitize_error_message(raw_msg: str) -> str:
    """Strip absolute host repository paths from client-facing error messages (`[REQ-010-05]`)."""
    msg = str(raw_msg or "Invalid request.").strip()
    repo_root_raw = current_app.config.get("REPO_ROOT")
    if repo_root_raw:
        root_posix = Path(str(repo_root_raw)).resolve().as_posix()
        root_native = str(Path(str(repo_root_raw)).resolve())
        for prefix in (root_posix + "/", root_posix, root_native + "/", root_native):
            if prefix and prefix in msg:
                msg = msg.replace(prefix, "")
    return msg or "Invalid request."


def register_error_handlers(app: Flask) -> None:
    """Register unified JSON/HTML error handlers across all Flask blueprints."""

    @app.errorhandler(RequestValidationError)
    def _handle_request_validation_error(exc: RequestValidationError) -> tuple[Response, int]:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400

    @app.errorhandler(ConfigValidationError)
    def _handle_config_validation_error(exc: ConfigValidationError) -> tuple[Response, int]:
        return jsonify({"error": sanitize_error_message(str(exc))}), 400

    @app.errorhandler(ResourceNotFoundError)
    def _handle_resource_not_found(exc: ResourceNotFoundError) -> tuple[Response, int] | tuple[str, int]:
        msg = sanitize_error_message(str(exc))
        if wants_json_response():
            return jsonify({"error": msg}), 404
        return render_template("errors/404.html", error_message=msg), 404

    @app.errorhandler(ResourceConflictError)
    def _handle_conflict(exc: ResourceConflictError) -> tuple[Response, int]:
        return jsonify({"error": sanitize_error_message(str(exc))}), 409

    @app.errorhandler(RequestEntityTooLarge)
    def _handle_payload_too_large(_exc: RequestEntityTooLarge) -> tuple[Response, int] | tuple[str, int]:
        max_mb = current_app.config.get("MAX_UPLOAD_MB", 512)
        msg = f"Uploaded payload exceeds the maximum allowed size ({max_mb} MB)."
        if wants_json_response():
            return jsonify({"error": msg}), 413
        return render_template("errors/413.html", error_message=msg), 413

    @app.errorhandler(Forbidden)
    def _handle_forbidden(exc: Forbidden) -> tuple[Response, int] | tuple[str, int]:
        msg = sanitize_error_message(exc.description or "Forbidden.")
        if wants_json_response():
            return jsonify({"error": msg}), 403
        return render_template("errors/403.html", error_message=msg), 403

    @app.errorhandler(NotFound)
    def _handle_not_found(_exc: NotFound) -> tuple[Response, int] | tuple[str, int]:
        msg = "Requested endpoint or page was not found."
        if wants_json_response():
            return jsonify({"error": msg}), 404
        return render_template("errors/404.html", error_message=msg), 404

    @app.errorhandler(Gone)
    def _handle_gone(exc: Gone) -> tuple[Response, int]:
        return jsonify({"error": sanitize_error_message(exc.description or "Gone.")}), 410

    @app.errorhandler(TooManyRequests)
    def _handle_rate_limited(exc: TooManyRequests) -> tuple[Response, int]:
        return jsonify({"error": sanitize_error_message(exc.description or "Too many requests.")}), 429

    @app.errorhandler(Exception)
    def _handle_unexpected_exception(exc: Exception) -> tuple[Response, int] | tuple[str, int]:
        if isinstance(exc, HTTPException):
            code = int(exc.code or 500)
            if wants_json_response():
                return jsonify({"error": sanitize_error_message(exc.description or exc.name)}), code
            return exc.get_response(), code

        logger.exception("Unhandled dashboard exception on %s %s", request.method, request.path)
        msg = "An unexpected internal server error occurred."
        if wants_json_response():
            return jsonify({"error": msg}), 500
        return render_template("errors/500.html", error_message=msg), 500
