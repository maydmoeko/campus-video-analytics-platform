"""Domain 0 RBAC authentication, password hashing, and CSRF guards (`[REQ-CVA-10]`).

Roles (`storage.models.Role`):
  * `Admin`: Full pipeline, settings, user management, and GTX 1080 FP32 training access.
  * `Operator`: Start/stop video streams, update thresholds & virtual counting lines, export CSV.
  * `Viewer`: Read-only live MJPEG stream, real-time counters, historical Chart.js reports, CSV export.
"""

from __future__ import annotations

import functools
import hmac
import os
import secrets
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from flask import (
    Response,
    current_app,
    g,
    jsonify,
    redirect,
    request,
    session as flask_session,
    url_for,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from werkzeug.security import check_password_hash, generate_password_hash

from video_analytics.common.security import decrypt_if_encrypted
from video_analytics.storage.models import Role, User, utcnow
from video_analytics.storage.session import session_scope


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

    role = db_session.scalar(select(Role).where(Role.role_name == role_name))
    if role is None:
        raise ValueError(
            f"Role {role_name!r} not found. Seed roles via scripts/seed_db.py first."
        )

    pw_hash = generate_password_hash(password_plaintext)
    existing = db_session.scalar(
        select(User).where(
            func.lower(User.username) == clean_user.lower(),
            User.not_deleted(),
        )
    )
    if existing is None:
        user = User(
            role_id=role.role_id,
            username=clean_user,
            email=clean_email,
            password_hash=pw_hash,
            is_active=True,
        )
        db_session.add(user)
    else:
        existing.role_id = role.role_id
        existing.email = clean_email
        existing.password_hash = pw_hash
        existing.is_active = True
        user = existing

    db_session.flush()
    return user


def bootstrap_users_from_env(db_session: Session) -> int:
    """Optionally provision initial RBAC users strictly from `.env` variables (zero hardcoded secrets).

    Supports `.env.example` `ADMIN_USERNAME` / `ADMIN_EMAIL` / `ADMIN_PASSWORD` as well as
    `DASHBOARD_{ADMIN,OPERATOR,VIEWER}_{USER,PASSWORD}` (plaintext or `ENC(v1$...)`).
    Ignores `CHANGE_ME*` template placeholders automatically.
    """
    created_or_updated = 0

    # 1. Primary Admin bootstrap (.env.example compatibility + DASHBOARD_ADMIN_PASSWORD)
    raw_admin_pw = (
        os.environ.get("DASHBOARD_ADMIN_PASSWORD", "").strip()
        or os.environ.get("ADMIN_PASSWORD", "").strip()
    )
    if raw_admin_pw and not raw_admin_pw.upper().startswith("CHANGE_ME"):
        admin_pw = decrypt_if_encrypted(raw_admin_pw)
        admin_user = (
            os.environ.get("DASHBOARD_ADMIN_USER", "").strip()
            or os.environ.get("ADMIN_USERNAME", "").strip()
            or "admin"
        )
        admin_email = (
            os.environ.get("ADMIN_EMAIL", "").strip() or f"{admin_user}@ucsy.edu.mm"
        )
        ensure_user(
            db_session,
            username=admin_user,
            email=admin_email,
            password_plaintext=admin_pw,
            role_name="Admin",
        )
        created_or_updated += 1

    # 2. Optional Operator & Viewer bootstrap
    extra_specs = (
        ("Operator", "DASHBOARD_OPERATOR_USER", "operator", "DASHBOARD_OPERATOR_PASSWORD"),
        ("Viewer", "DASHBOARD_VIEWER_USER", "viewer", "DASHBOARD_VIEWER_PASSWORD"),
    )
    for role_name, user_env, default_uname, pw_env in extra_specs:
        raw_pw = os.environ.get(pw_env, "").strip()
        if not raw_pw or raw_pw.upper().startswith("CHANGE_ME"):
            continue
        decrypted_pw = decrypt_if_encrypted(raw_pw)
        uname = os.environ.get(user_env, default_uname).strip() or default_uname
        ensure_user(
            db_session,
            username=uname,
            email=f"{uname}@ucsy.edu.mm",
            password_plaintext=decrypted_pw,
            role_name=role_name,
        )
        created_or_updated += 1
    return created_or_updated


MAX_FAILED_LOGIN_ATTEMPTS = 5
MAX_IP_FAILED_ATTEMPTS = 15
LOCKOUT_DURATION_SECONDS = 900
_MAX_TRACKED_OFFENDER_KEYS = 2048


class _BoundedAuthThrottle:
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
            count, locked_until, updated_at = rec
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

    def record_ip_failure(self, client_ip: str | None, now: datetime, lockout_seconds: int) -> int | None:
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


_AUTH_THROTTLE = _BoundedAuthThrottle()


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

    now = utcnow()
    ip_retry = _AUTH_THROTTLE.is_ip_rate_limited(client_ip, now)
    if ip_retry is not None:
        return None, ip_retry

    stmt = (
        select(User, Role.role_name)
        .join(Role, User.role_id == Role.role_id)
        .where(
            func.lower(User.username) == clean_user.lower(),
            User.not_deleted(),
            User.is_active.is_(True),
        )
    )
    row = db_session.execute(stmt).first()
    if row is None:
        return None, _AUTH_THROTTLE.record_ip_failure(client_ip, now, lockout_seconds)

    user_obj, role_name = row
    uid = int(user_obj.user_id)
    if user_obj.locked_until is None:
        _AUTH_THROTTLE.clear_user(uid)
    else:
        remaining = int((user_obj.locked_until - now).total_seconds())
        if remaining > 0:
            if _AUTH_THROTTLE.is_user_locked_for_ip(uid, client_ip):
                return None, max(1, remaining)
        else:
            user_obj.failed_login_attempts = 0
            user_obj.locked_until = None
            _AUTH_THROTTLE.clear_user(uid)

    if not check_password_hash(user_obj.password_hash, password_plaintext):
        attempts = int(user_obj.failed_login_attempts or 0) + 1
        user_obj.failed_login_attempts = attempts
        ip_retry_after = _AUTH_THROTTLE.record_ip_failure(client_ip, now, lockout_seconds)
        retry_after: int | None = ip_retry_after
        if attempts >= max_attempts:
            user_obj.locked_until = now + timedelta(seconds=lockout_seconds)
            _AUTH_THROTTLE.mark_user_offender(uid, client_ip)
            retry_after = int(lockout_seconds)
        db_session.flush()
        return None, retry_after

    user_obj.last_login_at = now
    user_obj.failed_login_attempts = 0
    user_obj.locked_until = None
    _AUTH_THROTTLE.clear_user(uid)
    _AUTH_THROTTLE.clear_ip(client_ip)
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
    """Hydrate `g.current_user` from `flask_session['user_id']` if still active."""
    uid = flask_session.get("user_id")
    if uid is None:
        g.current_user = None
        return None

    runtime = current_app.extensions["dashboard_runtime"]
    with session_scope(runtime.session_factory) as db_session:
        row = db_session.execute(
            select(User, Role.role_name)
            .join(Role, User.role_id == Role.role_id)
            .where(
                User.user_id == int(uid),
                User.not_deleted(),
                User.is_active.is_(True),
            )
        ).first()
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
            return redirect(url_for("views.login", next=request.path))
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and not verify_csrf():
            return jsonify({"error": "Invalid or missing CSRF token."}), 403
        return view_func(*args, **kwargs)

    return _wrapped


def roles_required(*allowed_roles: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Enforce Domain 0 RBAC (`403 Forbidden` when user role is not in `allowed_roles`)."""
    allowed = frozenset(allowed_roles)

    def _decorator(view_func: Callable[..., Any]) -> Callable[..., Any]:
        @login_required
        @functools.wraps(view_func)
        def _wrapped(*args: Any, **kwargs: Any) -> Response | Any:
            user: AuthenticatedUser = g.current_user
            if user.role_name not in allowed:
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
            return view_func(*args, **kwargs)

        return _wrapped

    return _decorator
