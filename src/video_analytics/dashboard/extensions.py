"""Flask extensions, request-scoped DB teardown, static bypass, and security headers (`[REQ-010-04,09]`)."""

from __future__ import annotations

import atexit
from typing import Any
import weakref

from flask import Flask, Response, current_app, g, request
from werkzeug.middleware.proxy_fix import ProxyFix

from video_analytics.dashboard.services.container import ServiceContainer
from video_analytics.dashboard.services.runtime import DashboardRuntime

_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "font-src 'self' data:; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)


def get_container(app: Flask | None = None) -> ServiceContainer:
    """Return the active `ServiceContainer` bound to `app` or `current_app`."""
    target = app or current_app
    return target.extensions["service_container"]


def _register_weak_atexit_shutdown(container: ServiceContainer) -> None:
    ref = weakref.ref(container)

    def _cleanup() -> None:
        inst = ref()
        if inst is not None:
            try:
                inst.shutdown()
            except Exception:
                pass

    atexit.register(_cleanup)


def init_extensions(
    app: Flask,
    container: ServiceContainer,
    *,
    is_prod: bool = False,
) -> None:
    """Bind `ServiceContainer`, request-scoped DB cleanup, static auth bypass, and security headers."""
    from video_analytics.dashboard.auth import (
        BoundedAuthThrottle,
        get_or_create_csrf_token,
        load_logged_in_user,
    )

    proxy_hops = int(app.config.get("TRUSTED_PROXY_COUNT") or 0)
    if proxy_hops > 0:
        app.wsgi_app = ProxyFix(  # type: ignore[method-assign]
            app.wsgi_app,
            x_for=proxy_hops,
            x_proto=proxy_hops,
            x_host=proxy_hops,
        )

    app.extensions["service_container"] = container
    app.extensions["dashboard_runtime"] = DashboardRuntime(container=container)
    app.extensions.setdefault("auth_throttle", BoundedAuthThrottle())
    _register_weak_atexit_shutdown(container)

    @app.before_request
    def _attach_request_user() -> None:
        # Skip DB session & user hydration on static assets & /healthz (`[REQ-010-04]`, `[REQ-011-07]`)
        if (
            request.endpoint == "static"
            or request.path.startswith("/static/")
            or request.path == "/healthz"
        ):
            g.current_user = None
            return
        load_logged_in_user()

    @app.after_request
    def _attach_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        response.headers.setdefault("Content-Security-Policy", _CSP_POLICY)
        if is_prod:
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response

    @app.teardown_appcontext
    def _close_request_db_session(exc: BaseException | None) -> None:
        db_sess = g.pop("db_session", None)
        if db_sess is not None:
            if exc is not None:
                try:
                    db_sess.rollback()
                except Exception:
                    pass
            db_sess.close()

    @app.context_processor
    def _inject_template_globals() -> dict[str, Any]:
        ui_profile = str(current_app.config.get("UI_PROFILE") or "full").strip().lower()
        return {
            "current_user": getattr(g, "current_user", None),
            "csrf_token": get_or_create_csrf_token,
            "host_hw": container.admin.get_host_hardware_summary(),
            "ui_profile": ui_profile,
            "is_seminar2_ui": ui_profile == "seminar2",
        }
