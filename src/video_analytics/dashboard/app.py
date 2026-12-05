"""Flask 3.x Application Factory (`create_app`) for the Campus Video Analytics Dashboard (`SPEC-010`).

Usage:
    # Operational CLI commands (see `dashboard/cli.py`):
    flask --app video_analytics.dashboard.app create-user --username mayd --email mayd@ucsy.edu.mm --role Admin
    flask --app video_analytics.dashboard.app seed
    flask --app video_analytics.dashboard.app health

    # Production WSGI launch (Waitress / Gunicorn):
    python -m video_analytics.dashboard.wsgi --host 127.0.0.1 --port 5050
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from flask import Flask

from video_analytics.common.logging import configure_logging
from video_analytics.common.paths import get_repo_root
from video_analytics.dashboard.auth import bootstrap_users_from_env
from video_analytics.dashboard.blueprints import register_blueprints
from video_analytics.dashboard.cli import register_cli_commands
from video_analytics.dashboard.config import apply_app_configuration
from video_analytics.dashboard.errors import register_error_handlers
from video_analytics.dashboard.extensions import init_extensions
from video_analytics.dashboard.services.container import ServiceContainer
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    resolve_database_url,
    session_scope,
)


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Build and wire the modular Flask 3.x Campus Analytics application."""
    configure_logging()
    pkg_dir = Path(__file__).resolve().parent

    app = Flask(
        __name__,
        template_folder=str(pkg_dir / "templates"),
        static_folder=str(pkg_dir / "static"),
    )

    is_prod, repo_root = apply_app_configuration(app, test_config)

    db_cfg_override = (
        repo_root / "configs" / "db.yaml" if repo_root != get_repo_root() else None
    )
    resolved_db_url = resolve_database_url(
        app.config.get("DATABASE_URL"),
        db_config_path=db_cfg_override,
    )
    engine = build_engine(resolved_db_url, db_config_path=db_cfg_override)
    session_factory = build_session_factory(engine)

    container = ServiceContainer(
        engine=engine,
        session_factory=session_factory,
        database_url=resolved_db_url,
        repo_root=repo_root,
        detector_override=app.config.get("DETECTOR_OVERRIDE"),
        pre_annotator_override=app.config.get("PRE_ANNOTATOR_OVERRIDE"),
        capture_source_factory=app.config.get("CAPTURE_SOURCE_FACTORY"),
        allow_loopback_http=bool(app.config.get("ALLOW_LOOPBACK_STREAM", False)),
        max_upload_bytes=int(app.config["MAX_CONTENT_LENGTH"]),
        owns_engine=True,
    )

    with session_scope(session_factory) as db_session:
        bootstrap_users_from_env(db_session, repo_root=repo_root)

    init_extensions(app, container, is_prod=is_prod)
    register_error_handlers(app)
    register_blueprints(app)
    register_cli_commands(app)

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the Campus Video Analytics Flask Web Dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args(argv)

    app = create_app(
        {"DATABASE_URL": args.database_url} if args.database_url else None
    )
    try:
        app.run(host=args.host, port=args.port, threaded=True, debug=False)
        return 0
    finally:
        container = app.extensions.get("service_container")
        if container is not None:
            container.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
