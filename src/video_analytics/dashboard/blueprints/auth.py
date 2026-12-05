"""Domain 0 Authentication Blueprint (`/login`, `/logout`)."""

from __future__ import annotations

from urllib.parse import urlsplit

from flask import (
    Blueprint,
    Response,
    flash,
    g,
    make_response,
    redirect,
    render_template,
    request,
    session as flask_session,
    url_for,
)

from video_analytics.dashboard.auth import (
    authenticate_login_attempt,
    get_or_create_csrf_token,
    login_required,
    verify_csrf,
)
from video_analytics.dashboard.extensions import get_container

auth_bp = Blueprint("auth", __name__)


def _safe_next_url(raw_next: str | None) -> str:
    """Prevent open redirects by allowing only strictly local single-slash relative paths."""
    if not raw_next:
        return url_for("monitor.live_dashboard")
    if any(ch in raw_next for ch in ("\\", "\r", "\n", "\t", "\x00")):
        return url_for("monitor.live_dashboard")
    if "%5c" in raw_next.lower():
        return url_for("monitor.live_dashboard")
    parts = urlsplit(raw_next)
    if (
        parts.scheme
        or parts.netloc
        or not raw_next.startswith("/")
        or raw_next.startswith("//")
        or not parts.path.startswith("/")
        or parts.path.startswith("//")
    ):
        return url_for("monitor.live_dashboard")
    return raw_next


@auth_bp.route("/login", methods=["GET", "POST"])
def login() -> Response | str:
    """Render login page (Light/Dark theme aware) and authenticate Domain 0 users."""
    if getattr(g, "current_user", None) is not None:
        return redirect(url_for("monitor.live_dashboard"))

    error_msg: str | None = None
    next_target = request.args.get("next") or request.form.get("next")

    if request.method == "POST":
        if not verify_csrf():
            return (
                render_template(
                    "auth/login.html", error="Invalid CSRF token.", next_url=next_target
                ),
                403,
            )

        username = request.form.get("username", "")
        password = request.form.get("password", "")
        container = get_container()

        with container.ctx.db_scope() as db_session:
            auth_user, retry_after = authenticate_login_attempt(
                db_session,
                username=username,
                password_plaintext=password,
                client_ip=(request.remote_addr or "").strip() or None,
            )

        if retry_after is not None:
            resp = make_response(
                render_template(
                    "auth/login.html",
                    error=(
                        "Account temporarily locked due to repeated failed attempts. "
                        f"Retry in {retry_after}s."
                    ),
                    next_url=next_target,
                ),
                429,
            )
            resp.headers["Retry-After"] = str(retry_after)
            return resp
        if auth_user is None:
            error_msg = "Invalid username or password."
        else:
            flask_session.clear()
            flask_session.permanent = True
            flask_session["user_id"] = auth_user.user_id
            get_or_create_csrf_token()
            return redirect(_safe_next_url(next_target))

    return render_template("auth/login.html", error=error_msg, next_url=next_target)


@auth_bp.post("/logout")
@login_required
def logout() -> Response:
    """Clear authenticated session and redirect to `/login`."""
    flask_session.clear()
    flash("Signed out cleanly.", "info")
    return redirect(url_for("auth.login"))
