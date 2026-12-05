"""Production WSGI entrypoint for Waitress / Gunicorn (`[REQ-010-06]`, `[REQ-011-07]`).

Defaults `CVA_ENV=production` on port `5050` (failing closed if `FLASK_SECRET_KEY` is unset
or if `waitress` is unavailable when `ENV_NAME == "production"`).

Usage:
    waitress-serve --listen=127.0.0.1:5050 --threads=8 --call video_analytics.dashboard.wsgi:create_wsgi_app
    gunicorn --bind 127.0.0.1:5050 --workers 1 --threads 8 "video_analytics.dashboard.wsgi:create_wsgi_app()"
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import os

from flask import Flask

from video_analytics.common.paths import get_repo_root, read_dotenv_values
from video_analytics.dashboard.app import create_app

DEFAULT_WSGI_PORT = 5050


def _resolve_port(
    cli_port: int | None,
    parser: argparse.ArgumentParser,
    *,
    extra_env: Mapping[str, str | None] | None = None,
) -> int:
    if cli_port is not None:
        port = cli_port
    else:
        raw_port = os.environ.get("FLASK_PORT", "").strip()
        if not raw_port and extra_env is not None:
            raw_port = str(extra_env.get("FLASK_PORT") or "").strip()
        if not raw_port:
            port = DEFAULT_WSGI_PORT
        else:
            try:
                port = int(raw_port)
            except ValueError:
                parser.error(
                    f"Invalid FLASK_PORT={raw_port!r}; expected an integer port in 1..65535."
                )
    if not (1 <= port <= 65535):
        parser.error(f"Port must be between 1 and 65535, got {port}.")
    return port


def create_wsgi_app(
    database_url: str | None = None,
    *,
    env_name: str | None = None,
) -> Flask:
    """Build hardened production WSGI Flask application (`CVA_ENV=production` by default)."""
    overrides: dict[str, object] = {}
    if env_name and env_name.strip():
        overrides["CVA_ENV"] = env_name.strip()
    elif not os.environ.get("CVA_ENV", "").strip():
        overrides["CVA_ENV"] = "production"
    if database_url:
        overrides["DATABASE_URL"] = database_url
    return create_app(overrides or None)


def main(argv: list[str] | None = None) -> int:
    """Launch cross-platform Waitress WSGI server on port 5050 (fails closed in production if absent)."""
    dotenv_vals = read_dotenv_values(get_repo_root() / ".env")
    default_host = (
        os.environ.get("FLASK_HOST", "").strip()
        or str(dotenv_vals.get("FLASK_HOST") or "").strip()
        or "127.0.0.1"
    )

    parser = argparse.ArgumentParser(
        description="Serve Campus Video Analytics Dashboard via production WSGI."
    )
    parser.add_argument("--host", default=default_host)
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Bind port (defaults to FLASK_PORT or {DEFAULT_WSGI_PORT}).",
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--env", default=None, help="Optional CVA_ENV override (e.g., production).")
    args = parser.parse_args(argv)
    port = _resolve_port(args.port, parser, extra_env=dotenv_vals)

    wsgi_app = create_wsgi_app(database_url=args.database_url, env_name=args.env)
    try:
        try:
            from waitress import serve
        except ImportError as exc:
            if wsgi_app.config.get("ENV_NAME") == "production":
                raise RuntimeError(
                    "Production WSGI requires 'waitress' when ENV_NAME == 'production'; "
                    "refusing to fall back to Werkzeug's development server. "
                    "Install waitress (`pip install waitress`) or set CVA_ENV=development for local dev."
                ) from exc
            wsgi_app.run(host=args.host, port=port, threaded=True, debug=False)
            return 0

        serve(wsgi_app, host=args.host, port=port, threads=max(2, args.threads))
        return 0
    finally:
        container = wsgi_app.extensions.get("service_container")
        if container is not None:
            container.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
