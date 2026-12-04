"""Domain 0 RBAC authentication, password hashing, and CSRF guards (`[REQ-CVA-10]`, `[REQ-010-04]`).

Roles (`storage.models.Role`):
  * `Admin`: Full pipeline, settings, user management, and YOLOv8 training access.
  * `Operator`: Start/stop video streams, update thresholds & virtual counting lines, export CSV.
  * `Viewer`: Read-only live MJPEG stream, real-time counters, historical Chart.js reports, CSV export.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
import functools
import hmac
import os
from pathlib import Path
import secrets
import threading
from typing import Any

from flask import (
    Response,
    current_app,
    g,
    has_app_context,
    jsonify,
    redirect,
    render_template,
    request,
    session as flask_session,
    url_for,
)
from sqlalchemy.orm import Session
from werkzeug.security import check_password_hash, generate_password_hash

from video_analytics.common.paths import get_repo_root, read_dotenv_values
from video_analytics.common.security import decrypt_if_encrypted
from video_analytics.storage.models import User, utcnow
from video_analytics.storage.repositories import AnalyticsRepository

MAX_FAILED_LOGIN_ATTEMPTS = 5
MAX_IP_FAILED_ATTEMPTS = 15
LOCKOUT_DURATION_SECONDS = 900
_MAX_TRACKED_OFFENDER_KEYS = 2048


@dataclass(frozen=True)
class AuthenticatedUser:
    """Immutable authenticated user context attached to `flask.g.current_user`."""

    user_id: int
    username: str
    email: str
    role_name: str

    @property
    def is_admin(self) -> bool:
        return self.role_name == "Admin"

    @property
    def can_operate(self) -> bool:
        return self.role_name in {"Admin", "Operator"}


def ensure_user(
    db_session: Session,
    *,
    username: str,
    email: str,
    password_plaintext: str,
    role_name: str,
) -> User:
    """Create or update an active Domain 0 `User` with a salted `scrypt` password hash."""
    clean_user = username.strip()
    clean_email = email.strip()
    if not clean_user or not clean_email or not password_plaintext:
        raise ValueError("username, email, and password_plaintext must be non-empty.")

    pw_hash = generate_password_hash(password_plaintext)
    return AnalyticsRepository(db_session).upsert_user(
        username=clean_user,
        email=clean_email,
        password_hash=pw_hash,
        role_name=role_name,
    )


def bootstrap_users_from_env(
    db_session: Session,
    *,
    repo_root: str | Path | None = None,
) -> int:
    """Optionally provision initial RBAC users strictly from `.env` variables (zero hardcoded secrets)."""
    created_or_updated = 0
    env_root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    env_file = env_root / ".env"
    dotenv_vals = read_dotenv_values(env_file)

    def _env_or_dotenv(var_name: str, default: str = "") -> str:
        val = os.environ.get(var_name, "").strip()
        if val:
            return val
        raw_dot = dotenv_vals.get(var_name)
        return str(raw_dot).strip() if raw_dot is not None and str(raw_dot).strip() else default

    raw_admin_pw = (
        _env_or_dotenv("DASHBOARD_ADMIN_PASSWORD")
        or _env_or_dotenv("ADMIN_PASSWORD")
    )
    if raw_admin_pw and not raw_admin_pw.upper().startswith("CHANGE_ME"):
        admin_pw = decrypt_if_encrypted(raw_admin_pw, env_file=env_file)
        admin_user = (
            _env_or_dotenv("DASHBOARD_ADMIN_USER")
            or _env_or_dotenv("ADMIN_USERNAME")
            or "admin"
        )
        admin_email = (
            _env_or_dotenv("ADMIN_EMAIL") or f"{admin_user}@ucsy.edu.mm"
        )
        ensure_user(
            db_session,
            username=admin_user,
            email=admin_email,
            password_plaintext=admin_pw,
            role_name="Admin",
        )
        created_or_updated += 1

    extra_specs = (
        ("Operator", "DASHBOARD_OPERATOR_USER", "operator", "DASHBOARD_OPERATOR_PASSWORD"),
        ("Viewer", "DASHBOARD_VIEWER_USER", "viewer", "DASHBOARD_VIEWER_PASSWORD"),
    )
    for role_name, user_env, default_uname, pw_env in extra_specs:
        raw_pw = _env_or_dotenv(pw_env)
        if not raw_pw or raw_pw.upper().startswith("CHANGE_ME"):
            continue
        decrypted_pw = decrypt_if_encrypted(raw_pw, env_file=env_file)
        uname = _env_or_dotenv(user_env, default_uname) or default_uname
        ensure_user(
            db_session,
            username=uname,
            email=f"{uname}@ucsy.edu.mm",
            password_plaintext=decrypted_pw,
            role_name=role_name,
        )
        created_or_updated += 1
    return created_or_updated


class BoundedAuthThrottle:
    """Thread-safe LRU-bounded tracker isolating login lockouts by source IP."""

    def __init__(self, max_entries: int = _MAX_TRACKED_OFFENDER_KEYS) -> None:
        self._max_entries = max(64, int(max_entries))
        self._lock = threading.Lock()
        self._ip_failures: OrderedDict[str, tuple[int, datetime | None, datetime]] = OrderedDict()
        self._user_offenders: OrderedDict[int, set[str]] = OrderedDict()

    def is_ip_rate_limited(self, client_ip: str | None, now: datetime) -> int | None:
        if not client_ip:
            return None
        with self._lock:
            rec = self._ip_failures.get(client_ip)
            if rec is None:
                return None
            _count, locked_until, updated_at = rec
            if locked_until is not None:
                rem = int((locked_until - now).total_seconds())
                if rem > 0:
                    self._ip_failures.move_to_end(client_ip)
                    return max(1, rem)
                del self._ip_failures[client_ip]
                return None
            if (now - updated_at).total_seconds() > LOCKOUT_DURATION_SECONDS:
                del self._ip_failures[client_ip]
                return None
            return None

    def record_ip_failure(
        self, client_ip: str | None, now: datetime, lockout_seconds: int
    ) -> int | None:
        if not client_ip:
            return None
        with self._lock:
            rec = self._ip_failures.get(client_ip)
            if rec is not None and (now - rec[2]).total_seconds() <= LOCKOUT_DURATION_SECONDS:
                count = rec[0] + 1
            else:
                count = 1
            locked_until = None
            retry_after = None
            if count >= MAX_IP_FAILED_ATTEMPTS:
                locked_until = now + timedelta(seconds=lockout_seconds)
                retry_after = int(lockout_seconds)
            self._ip_failures[client_ip] = (count, locked_until, now)
            self._ip_failures.move_to_end(client_ip)
            while len(self._ip_failures) > self._max_entries:
                self._ip_failures.popitem(last=False)
            return retry_after

    def clear_ip(self, client_ip: str | None) -> None:
        if not client_ip:
            return
        with self._lock:
            self._ip_failures.pop(client_ip, None)

    def mark_user_offender(self, user_id: int, client_ip: str | None) -> None:
        if not client_ip:
            return
        with self._lock:
            ips = self._user_offenders.get(user_id)
            if ips is None:
                ips = set()
                self._user_offenders[user_id] = ips
            ips.add(client_ip)
            self._user_offenders.move_to_end(user_id)
            while len(self._user_offenders) > self._max_entries:
                self._user_offenders.popitem(last=False)

    def is_user_locked_for_ip(self, user_id: int, client_ip: str | None) -> bool:
        if not client_ip:
            return True
        with self._lock:
            ips = self._user_offenders.get(user_id)
            return bool(ips and client_ip in ips)

    def clear_user(self, user_id: int) -> None:
        with self._lock:
            self._user_offenders.pop(user_id, None)


_FALLBACK_AUTH_THROTTLE = BoundedAuthThrottle()


def _resolve_throttle() -> BoundedAuthThrottle:
    if has_app_context():
        ext = current_app.extensions.get("auth_throttle")
        if isinstance(ext, BoundedAuthThrottle):
            return ext
    return _FALLBACK_AUTH_THROTTLE


def authenticate_login_attempt(
    db_session: Session,
    *,
    username: str,
    password_plaintext: str,
    client_ip: str | None = None,
    max_attempts: int = MAX_FAILED_LOGIN_ATTEMPTS,
    lockout_seconds: int = LOCKOUT_DURATION_SECONDS,
) -> tuple[AuthenticatedUser | None, int | None]:
    """Verify credentials with IP-scoped HTTP 429 throttling, persistent audit lockout, and `last_login_at`."""
    clean_user = username.strip()
    if not clean_user or not password_plaintext:
        return None, None

    throttle = _resolve_throttle()
    now = utcnow()
    ip_retry = throttle.is_ip_rate_limited(client_ip, now)
    if ip_retry is not None:
        return None, ip_retry

    row = AnalyticsRepository(db_session).get_active_user_with_role_by_username(
        clean_user
    )
    if row is None:
        return None, throttle.record_ip_failure(client_ip, now, lockout_seconds)

    user_obj, role_name = row
    uid = int(user_obj.user_id)
    if user_obj.locked_until is None:
        throttle.clear_user(uid)
    else:
        remaining = int((user_obj.locked_until - now).total_seconds())
        if remaining > 0:
            if throttle.is_user_locked_for_ip(uid, client_ip):
                return None, max(1, remaining)
        else:
            user_obj.failed_login_attempts = 0
            user_obj.locked_until = None
            throttle.clear_user(uid)

    if not check_password_hash(user_obj.password_hash, password_plaintext):
        attempts = int(user_obj.failed_login_attempts or 0) + 1
        user_obj.failed_login_attempts = attempts
        ip_retry_after = throttle.record_ip_failure(client_ip, now, lockout_seconds)
        retry_after: int | None = ip_retry_after
        if attempts >= max_attempts:
            user_obj.locked_until = now + timedelta(seconds=lockout_seconds)
            throttle.mark_user_offender(uid, client_ip)
            retry_after = int(lockout_seconds)
        db_session.flush()
        return None, retry_after

    user_obj.last_login_at = now
    user_obj.failed_login_attempts = 0
    user_obj.locked_until = None
    throttle.clear_user(uid)
    throttle.clear_ip(client_ip)
    db_session.flush()
    return (
        AuthenticatedUser(
            user_id=uid,
            username=user_obj.username,
            email=user_obj.email,
            role_name=str(role_name),
        ),
        None,
    )


def authenticate_credentials(
    db_session: Session,
    *,
    username: str,
    password_plaintext: str,
) -> AuthenticatedUser | None:
    """Verify credentials against active `users` rows and record `last_login_at`."""
    auth_user, _retry_after = authenticate_login_attempt(
        db_session,
        username=username,
        password_plaintext=password_plaintext,
    )
    return auth_user


def get_or_create_csrf_token() -> str:
    """Return session-scoped CSRF token, creating one if absent."""
    token = flask_session.get("csrf_token")
    if not isinstance(token, str) or len(token) < 24:
        token = secrets.token_urlsafe(32)
        flask_session["csrf_token"] = token
    return token


def verify_csrf() -> bool:
    """Constant-time check of `X-CSRF-Token` header or `csrf_token` form field."""
    expected = flask_session.get("csrf_token")
    if not isinstance(expected, str) or not expected:
        return False
    supplied = (
        request.headers.get("X-CSRF-Token")
        or request.form.get("csrf_token")
        or ""
    ).strip()
    if not supplied:
        return False
    return hmac.compare_digest(expected, supplied)


def load_logged_in_user() -> AuthenticatedUser | None:
    """Hydrate `g.current_user` from `flask_session['user_id']` reusing request-scoped `g.db_session`."""
    uid = flask_session.get("user_id")
    if uid is None:
        g.current_user = None
        return None

    container = current_app.extensions["service_container"]
    with container.ctx.db_scope() as db_session:
        row = AnalyticsRepository(db_session).get_active_user_with_role_by_id(int(uid))
        if row is None:
            flask_session.clear()
            g.current_user = None
            return None

        user_obj, role_name = row
        auth_user = AuthenticatedUser(
            user_id=int(user_obj.user_id),
            username=user_obj.username,
            email=user_obj.email,
            role_name=str(role_name),
        )
        g.current_user = auth_user
        return auth_user


def _wants_json_or_stream_error() -> bool:
    return (
        request.path.startswith("/api/")
        or request.path == "/video_feed"
        or request.is_json
    )


def login_required(view_func: Callable[..., Any]) -> Callable[..., Any]:
    """Require an authenticated session (`302 /login` for HTML, `401 JSON` for API/MJPEG)."""

    @functools.wraps(view_func)
    def _wrapped(*args: Any, **kwargs: Any) -> Response | Any:
        user = getattr(g, "current_user", None) or load_logged_in_user()
        if user is None:
            if _wants_json_or_stream_error():
                return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("auth.login", next=request.path))
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and not verify_csrf():
            return jsonify({"error": "Invalid or missing CSRF token."}), 403
        return view_func(*args, **kwargs)

    return _wrapped


def roles_required(
    *allowed_roles: str,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Enforce Domain 0 RBAC (`403 Forbidden` when user role is not in `allowed_roles`)."""
    allowed = frozenset(allowed_roles)

    def _decorator(view_func: Callable[..., Any]) -> Callable[..., Any]:
        @login_required
        @functools.wraps(view_func)
        def _wrapped(*args: Any, **kwargs: Any) -> Response | Any:
            user: AuthenticatedUser = g.current_user
            if user.role_name not in allowed:
                from video_analytics.dashboard.errors import wants_json_response

                if wants_json_response():
                    return (
                        jsonify(
                            {
                                "error": "Forbidden: insufficient role permissions.",
                                "current_role": user.role_name,
                                "required_roles": sorted(allowed),
                            }
                        ),
                        403,
                    )
                return (
                    render_template(
                        "errors/403.html",
                        error_message="Forbidden: insufficient role permissions.",
                    ),
                    403,
                )
            return view_func(*args, **kwargs)

        return _wrapped

    return _decorator
