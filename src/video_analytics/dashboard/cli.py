"""Flask CLI operational commands (`flask create-user`, `db-init`, `seed`, `health`) (`[REQ-010-06]`)."""

from __future__ import annotations

import json

import click
from flask import Flask, current_app

from video_analytics.dashboard.auth import ensure_user
from video_analytics.dashboard.extensions import get_container
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    ensure_database_exists,
    ensure_sqlite_schema_and_views,
    session_scope,
)


def register_cli_commands(app: Flask) -> None:
    """Attach operational and administrative `flask` CLI commands to `app`."""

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
    def create_user_cmd(
        username: str, email: str, role_name: str, password: str
    ) -> None:
        """Create or update a Domain 0 dashboard user securely."""
        container = get_container(current_app)
        with session_scope(container.session_factory) as db_session:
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

    @app.cli.command("db-init")
    @click.option(
        "--create-tables",
        is_flag=True,
        default=False,
        help="Run Base.metadata.create_all() and create v_count_validations view if absent.",
    )
    def db_init_cmd(create_tables: bool) -> None:
        """Ensure target database exists (PostgreSQL) and optionally initialize local tables."""
        container = get_container(current_app)
        created = ensure_database_exists(container.ctx.database_url)
        if create_tables:
            ensure_sqlite_schema_and_views(container.engine)
        click.echo(
            f"Database initialized (dialect={container.engine.dialect.name}, created_db={created})."
        )

    @app.cli.command("seed")
    def seed_cmd() -> None:
        """Idempotently seed default RBAC roles, 6 Campus6 classes, camera, models, and lines."""
        container = get_container(current_app)
        with session_scope(container.session_factory) as db_session:
            res = seed_seminar2_defaults(db_session, repo_root=container.repo_root)
            click.echo(
                f"Seeded roles={list(res.role_names)} camera={res.camera_name!r} "
                f"detector={res.detector_name!r} lines={list(res.line_names)}"
            )

    @app.cli.command("health")
    def health_cmd() -> None:
        """Print workstation hardware, DB dialect, CVAT, and disk health JSON."""
        container = get_container(current_app)
        click.echo(json.dumps(container.admin.get_system_health(), indent=2))
