"""Database engine, URL resolution, PostgreSQL DB bootstrap, and session helpers.

Supports PostgreSQL (primary production database via Alembic) and SQLite
(local development and unit/integration tests with PRAGMA foreign_keys=ON).
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import yaml
from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from video_analytics.common.security import decrypt_secret, is_encrypted_secret

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_SAFE_DB_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_DB_URL = "sqlite:///data/campus_monitoring_system.db"


def _expand_env_placeholders(raw: str) -> str:
    """Expand ${VAR:-default} placeholders using current environment variables."""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default_val = match.group(2) or ""
        val = os.environ.get(var_name)
        return val if val else default_val

    return _ENV_VAR_PATTERN.sub(_replace, raw)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_db_config_path() -> Path:
    return _repo_root() / "configs" / "db.yaml"


def resolve_database_url(
    url: str | None = None,
    *,
    db_config_path: Path | None = None,
) -> str:
    """Resolve database URL from explicit argument, DATABASE_URL env var, or configs/db.yaml.

    For file-backed SQLite URLs, ensures the parent directory exists on disk.
    """
    load_dotenv(_repo_root() / ".env", override=False)

    resolved: str | None = url.strip() if url and url.strip() else None
    if not resolved:
        env_url = os.environ.get("DATABASE_URL", "").strip()
        if env_url:
            resolved = env_url

    if not resolved:
        cfg_path = db_config_path or _default_db_config_path()
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            raw_cfg_url = str((data.get("database") or {}).get("url") or "").strip()
            if raw_cfg_url:
                resolved = _expand_env_placeholders(raw_cfg_url)

    if not resolved:
        resolved = _DEFAULT_DB_URL

    parsed = make_url(resolved)
    if parsed.password and is_encrypted_secret(parsed.password):
        decrypted_pw = decrypt_secret(parsed.password)
        parsed = parsed.set(password=decrypted_pw)
        resolved = parsed.render_as_string(hide_password=False)

    if (
        parsed.get_backend_name() == "sqlite"
        and parsed.database
        and parsed.database != ":memory:"
        and not parsed.database.startswith("file:")
    ):
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)

    return resolved


def ensure_database_exists(
    url: str | None = None,
    *,
    db_config_path: Path | None = None,
) -> bool:
    """Create the target PostgreSQL database if it does not exist yet.

    Returns True if a new PostgreSQL database was created, or False if it
    already existed (or when using SQLite). Never logs credentials.
    """
    resolved = resolve_database_url(url, db_config_path=db_config_path)
    parsed = make_url(resolved)
    if parsed.get_backend_name() != "postgresql" or not parsed.database:
        return False

    target_db = parsed.database
    if not _SAFE_DB_IDENTIFIER.match(target_db):
        raise ValueError(f"Unsafe PostgreSQL database identifier: {target_db!r}")

    admin_url = parsed.set(database="postgres")
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :dbname"),
                {"dbname": target_db},
            ).scalar()
            if exists:
                return False
            conn.execute(text(f'CREATE DATABASE "{target_db}" ENCODING \'UTF8\''))
            return True
    finally:
        admin_engine.dispose()


def build_engine(
    url: str | None = None,
    *,
    echo: bool = False,
    pool_pre_ping: bool = True,
    db_config_path: Path | None = None,
) -> Engine:
    """Create a SQLAlchemy Engine with SQLite foreign-key enforcement when applicable."""
    resolved = resolve_database_url(url, db_config_path=db_config_path)
    engine = create_engine(resolved, echo=echo, pool_pre_ping=pool_pre_ping)

    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Build a configured sessionmaker bound to the given engine."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@contextmanager
def session_scope(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    """Provide a transactional scope around a series of repository operations."""
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
