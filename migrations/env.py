"""Alembic environment for campus-video-analytics-platform.

Database URL: set DATABASE_URL in .env or environment (e.g.
postgresql+psycopg2://user:pass@localhost:5432/campus_monitoring_system)
or fill sqlalchemy.url in alembic.ini. The password never lives in the repo.
"""

import os
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from dotenv import load_dotenv
from sqlalchemy import engine_from_config, pool

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env", override=False)

# Make `video_analytics` importable without `pip install -e .`
sys.path.insert(0, str(REPO_ROOT / "src"))

from video_analytics.storage.models import Base  # noqa: E402
from video_analytics.storage.session import resolve_database_url  # noqa: E402

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

db_url = os.environ.get("DATABASE_URL", "").strip()
if db_url:
    resolved_url = resolve_database_url(db_url)
    # ConfigParser treats % as interpolation, so escape it (URL-encoded passwords).
    config.set_main_option("sqlalchemy.url", resolved_url.replace("%", "%%"))

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
