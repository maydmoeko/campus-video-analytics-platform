"""Flask application factory (`create_app`) for the Dual Light/Dark Campus Analytics Dashboard.

Usage:
    # Create or update a local user (stored hashed with scrypt in PostgreSQL/SQLite):
    flask --app video_analytics.dashboard.app create-user --username mayd --email mayd@ucsy.edu.mm --role Admin

    # Launch the web dashboard:
    python -m video_analytics.dashboard.app --host 127.0.0.1 --port 5000
"""

from __future__ import annotations

import argparse
import os
import secrets
from pathlib import Path
from typing import Any

import click
from flask import Flask, g, has_request_context, request

from video_analytics.common.logging import configure_logging
from video_analytics.common.security import decrypt_if_encrypted
from video_analytics.dashboard.auth import (
    bootstrap_users_from_env,
    ensure_user,
    get_or_create_csrf_token,
    load_logged_in_user,
)
from video_analytics.dashboard.routes import api_bp, views_bp
from video_analytics.dashboard.services import DashboardRuntime
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    resolve_database_url,
    session_scope,
)


def _is_production_mode(cfg: dict[str, Any]) -> bool:
    """Return True when running outside tests/debug with production mode enabled."""
    if bool(cfg.get("TESTING", False)) or bool(cfg.get("DEBUG", False)):
        return False
    env_mode = (
        os.environ.get("CVA_ENV", "").strip()
        or os.environ.get("FLASK_ENV", "").strip()
    ).lower()
    return env_mode == "production"


def _resolve_cookie_secure(cfg: dict[str, Any], *, is_prod: bool) -> bool:
    """Resolve `SESSION_COOKIE_SECURE` cleanly from config/env (defaults True in prod)."""
    if "SESSION_COOKIE_SECURE" in cfg:
        return bool(cfg["SESSION_COOKIE_SECURE"])
    raw = os.environ.get("SESSION_COOKIE_SECURE", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return is_prod


def _resolve_secret_key(explicit: str | None = None, *, is_prod: bool = False) -> str:
    """Resolve Flask signing key; fail fast in production if missing or placeholder."""
    if explicit and explicit.strip():
        return decrypt_if_encrypted(explicit.strip())
    env_key = os.environ.get("FLASK_SECRET_KEY", "").strip()
    if env_key and not env_key.upper().startswith("CHANGE_ME"):
        return decrypt_if_encrypted(env_key)
    if is_prod:
        raise RuntimeError(
            "FLASK_SECRET_KEY must be configured in production mode (cannot auto-generate per worker)."
        )
    return secrets.token_hex(32)


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Build and configure the Flask Dual Light/Dark Dashboard application."""
    configure_logging()
    pkg_dir = Path(__file__).resolve().parent

    cfg = dict(test_config or {})
    is_prod = _is_production_mode(cfg)
    secret_key = _resolve_secret_key(cfg.get("SECRET_KEY"), is_prod=is_prod)
    cookie_secure = _resolve_cookie_secure(cfg, is_prod=is_prod)

    repo_root = (
        Path(cfg["REPO_ROOT"]).resolve()
        if cfg.get("REPO_ROOT")
        else pkg_dir.parents[2]
    )

    app = Flask(
        __name__,
        template_folder=str(pkg_dir / "templates"),
        static_folder=str(pkg_dir / "static"),
    )

    max_upload_mb = int(cfg.get("MAX_UPLOAD_MB") or os.environ.get("MAX_UPLOAD_MB", "512"))
    show_all_studios = (
        bool(cfg["SHOW_ALL_STUDIOS"])
        if "SHOW_ALL_STUDIOS" in cfg
        else os.environ.get("CVA_SHOW_ALL_STUDIOS", "").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    app.config.from_mapping(
        SECRET_KEY=secret_key,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SECURE=cookie_secure,
        SESSION_COOKIE_SAMESITE="Lax",
        JSON_SORT_KEYS=False,
        MAX_UPLOAD_MB=max_upload_mb,
        MAX_CONTENT_LENGTH=max_upload_mb * 1024 * 1024,
        SHOW_ALL_STUDIOS=show_all_studios,
    )
    app.config.update(cfg)

    resolved_db_url = resolve_database_url(app.config.get("DATABASE_URL"))
    engine = build_engine(resolved_db_url)
    session_factory = build_session_factory(engine)

    runtime = DashboardRuntime(
        engine=engine,
        session_factory=session_factory,
        database_url=resolved_db_url,
        repo_root=repo_root,
        detector_override=app.config.get("DETECTOR_OVERRIDE"),
        pre_annotator_override=app.config.get("PRE_ANNOTATOR_OVERRIDE"),
        capture_source_factory=app.config.get("CAPTURE_SOURCE_FACTORY"),
        allow_loopback_http=bool(app.config.get("ALLOW_LOOPBACK_STREAM", False)),
        max_upload_bytes=int(app.config["MAX_CONTENT_LENGTH"]),
    )
    app.extensions["dashboard_runtime"] = runtime

    with session_scope(session_factory) as db_session:
        bootstrap_users_from_env(db_session)

    @app.before_request
    def _attach_request_user() -> None:
        load_logged_in_user()

    @app.context_processor
    def _inject_template_globals() -> dict[str, Any]:
        studios_q = (
            request.args.get("studios", "").strip().lower()
            if has_request_context()
            else ""
        )
        if studios_q == "all":
            show_all = True
        elif studios_q == "compact":
            show_all = False
        else:
            show_all = bool(app.config.get("SHOW_ALL_STUDIOS", False))
        return {
            "current_user": getattr(g, "current_user", None),
            "csrf_token": get_or_create_csrf_token,
            "show_all_studios": show_all,
            "host_hw": runtime.get_host_hardware_summary(),
        }

    app.register_blueprint(views_bp)
    app.register_blueprint(api_bp)

    @app.cli.command("create-user")
    @click.option("--username", required=True, help="Login username.")
    @click.option("--email", required=True, help="User email address.")
    @click.option(
        "--role",
        "role_name",
        type=click.Choice(["Admin", "Operator", "Viewer"]),
        default="Admin",
        show_default=True,
    )
    @click.password_option(help="Password (prompted securely, never echoed).")
    def _create_user_cli(
        username: str, email: str, role_name: str, password: str
    ) -> None:
        """Create or update a Domain 0 dashboard user securely via interactive prompt."""
        with session_scope(session_factory) as db_session:
            user = ensure_user(
                db_session,
                username=username,
                email=email,
                password_plaintext=password,
                role_name=role_name,
            )
            click.echo(
                f"Provisioned user_id={user.user_id} username={user.username!r} role={role_name!r}"
            )

    return app


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the Campus Video Analytics Flask Web Dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args()

    app = create_app(
        {"DATABASE_URL": args.database_url} if args.database_url else None
    )
    app.run(host=args.host, port=args.port, threaded=True, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
