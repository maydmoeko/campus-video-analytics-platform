"""Database engine, URL resolution, PostgreSQL DB bootstrap, and session helpers.

Supports PostgreSQL (primary production database via Alembic) and SQLite
(local development and unit/integration tests with PRAGMA foreign_keys=ON).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import re

from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker
import yaml

from video_analytics.common.paths import ProjectPaths, get_repo_root, read_dotenv_values
from video_analytics.common.security import decrypt_secret, is_encrypted_secret

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_SAFE_DB_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_DB_URL = "sqlite:///data/campus_monitoring_system.db"
_ALEMBIC_REVISION_CHAIN: tuple[str, ...] = ("0001", "0002", "0003", "0004", "0005", "0006")
EXPECTED_ALEMBIC_HEAD = "0006"


class DatabaseMigrationRequiredError(RuntimeError):
    """Raised when an Alembic-managed database lags behind the application's head revision."""


def verify_alembic_schema_current(
    engine: Engine,
    *,
    expected_head: str = EXPECTED_ALEMBIC_HEAD,
) -> None:
    """Verify that an Alembic-versioned database is migrated to `expected_head` (`[REQ-010-11]`, `[REQ-011-08]`).

    Databases initialized via `Base.metadata.create_all()` without an `alembic_version`
    table (such as isolated unit tests) are skipped cleanly.
    """
    insp = inspect(engine)
    if not insp.has_table("alembic_version"):
        return

    with engine.connect() as conn:
        revs = [
            str(r)
            for r in conn.execute(
                text("SELECT version_num FROM alembic_version")
            ).scalars().all()
            if r is not None
        ]

    if expected_head not in revs:
        current_str = ", ".join(revs) if revs else "none"
        missing_detail = ""
        if len(revs) == 1 and revs[0] in _ALEMBIC_REVISION_CHAIN and expected_head in _ALEMBIC_REVISION_CHAIN:
            cur_idx = _ALEMBIC_REVISION_CHAIN.index(revs[0])
            head_idx = _ALEMBIC_REVISION_CHAIN.index(expected_head)
            if cur_idx < head_idx:
                pending = ", ".join(_ALEMBIC_REVISION_CHAIN[cur_idx + 1 : head_idx + 1])
                missing_detail = f" (missing migrations: {pending})"
        engine.dispose()
        raise DatabaseMigrationRequiredError(
            f"Database schema is at Alembic revision '{current_str}'{missing_detail}, "
            f"but application requires head '{expected_head}'. "
            "Run `make migrate` (or `.venv/bin/alembic upgrade head`) before starting the server."
        )


def ensure_sqlite_schema_and_views(engine: Engine) -> None:
    """Idempotently create all 21 ORM tables and `v_count_validations` view (`[REQ-011-08]`)."""
    from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL

    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        if engine.dialect.name == "sqlite":
            conn.execute(text("DROP VIEW IF EXISTS v_count_validations"))
            conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
        else:
            conn.execute(
                text(
                    COUNT_VALIDATIONS_VIEW_SQL.replace(
                        "CREATE VIEW v_count_validations",
                        "CREATE OR REPLACE VIEW v_count_validations",
                        1,
                    )
                )
            )


def check_database_health(engine: Engine) -> bool:
    """Execute a lightweight constant-time `SELECT 1` probe for `/healthz` (`[REQ-011-07]`)."""
    try:
        with engine.connect() as conn:
            return conn.execute(text("SELECT 1")).scalar() == 1
    except Exception:
        return False


def _expand_env_placeholders(
    raw: str,
    extra_env: dict[str, str | None] | None = None,
) -> str:
    """Expand ${VAR:-default} placeholders using current environment variables."""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default_val = match.group(2) or ""
        val = os.environ.get(var_name)
        if not (val and val.strip()) and extra_env is not None:
            raw_extra = extra_env.get(var_name)
            val = str(raw_extra) if raw_extra is not None else None
        return val.strip() if val and val.strip() else default_val

    return _ENV_VAR_PATTERN.sub(_replace, raw)


def _repo_root() -> Path:
    return get_repo_root()


def _default_db_config_path() -> Path:
    return _repo_root() / "configs" / "db.yaml"


def resolve_database_url(
    url: str | None = None,
    *,
    db_config_path: Path | None = None,
    ensure_sqlite_parent: bool = True,
) -> str:
    """Resolve database URL from explicit argument, DATABASE_URL env var, or configs/db.yaml."""
    repo_root = _repo_root()
    if db_config_path is not None:
        cfg_path = Path(db_config_path).resolve()
        anchor_root = (
            cfg_path.parent.parent
            if cfg_path.parent.name == "configs"
            else cfg_path.parent
        )
    else:
        cfg_path = repo_root / "configs" / "db.yaml"
        anchor_root = repo_root

    env_file = anchor_root / ".env"
    env_file_vals = read_dotenv_values(env_file)

    explicit_arg = bool(url and url.strip())
    resolved: str | None = url.strip() if explicit_arg and url is not None else None
    if not resolved:
        env_url = os.environ.get("DATABASE_URL", "").strip()
        if not env_url:
            env_url = str(env_file_vals.get("DATABASE_URL") or "").strip()
        if env_url:
            resolved = env_url

    if not resolved and cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        db_section = data.get("database") if isinstance(data, dict) else None
        raw_cfg_url = (
            str(db_section.get("url") or "").strip()
            if isinstance(db_section, dict)
            else ""
        )
        if raw_cfg_url:
            resolved = (
                _expand_env_placeholders(raw_cfg_url, extra_env=env_file_vals).strip()
                or None
            )

    if not resolved:
        data_rel = ProjectPaths(anchor_root).data_rel
        resolved = f"sqlite:///{data_rel}/campus_monitoring_system.db"
    elif (
        resolved == _DEFAULT_DB_URL
        and not explicit_arg
        and not os.environ.get("DATABASE_URL", "").strip()
        and not str(env_file_vals.get("DATABASE_URL") or "").strip()
    ):
        data_rel = ProjectPaths(anchor_root).data_rel
        resolved = f"sqlite:///{data_rel}/campus_monitoring_system.db"

    parsed = make_url(resolved)
    if parsed.password and is_encrypted_secret(parsed.password):
        master_key = (
            os.environ.get("APP_MASTER_KEY", "").strip()
            or str(env_file_vals.get("APP_MASTER_KEY") or "").strip()
            or None
        )
        decrypted_pw = decrypt_secret(parsed.password, master_key=master_key)
        parsed = parsed.set(password=decrypted_pw)
        resolved = parsed.render_as_string(hide_password=False)

    if (
        parsed.get_backend_name() == "sqlite"
        and parsed.database
        and parsed.database != ":memory:"
        and not parsed.database.startswith("file:")
    ):
        db_path = Path(parsed.database)
        if not explicit_arg and not db_path.is_absolute():
            db_path = (anchor_root / db_path).resolve()
            parsed = parsed.set(database=db_path.as_posix())
            resolved = parsed.render_as_string(hide_password=False)
        if ensure_sqlite_parent:
            db_path.parent.mkdir(parents=True, exist_ok=True)

    return resolved


def ensure_database_exists(
    url: str | None = None,
    *,
    db_config_path: Path | None = None,
) -> bool:
    """Create the target PostgreSQL database if it does not exist yet."""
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
    """Create a SQLAlchemy Engine with bounded PG pooling and SQLite WAL/FK enforcement."""
    resolved = resolve_database_url(url, db_config_path=db_config_path)
    parsed = make_url(resolved)
    engine_kwargs: dict[str, object] = {
        "echo": echo,
        "pool_pre_ping": pool_pre_ping,
    }
    if parsed.get_backend_name() == "postgresql":
        if db_config_path is not None:
            cfg_path = Path(db_config_path).resolve()
            anchor_root = (
                cfg_path.parent.parent
                if cfg_path.parent.name == "configs"
                else cfg_path.parent
            )
        else:
            anchor_root = _repo_root()
        pool_env = read_dotenv_values(anchor_root / ".env")

        def _pool_int(var_name: str, default: str) -> int:
            raw_val = (
                os.environ.get(var_name, "").strip()
                or str(pool_env.get(var_name) or "").strip()
                or default
            )
            return int(raw_val)

        engine_kwargs.update(
            {
                "pool_size": _pool_int("DB_POOL_SIZE", "10"),
                "max_overflow": _pool_int("DB_MAX_OVERFLOW", "10"),
                "pool_timeout": _pool_int("DB_POOL_TIMEOUT", "15"),
                "pool_recycle": _pool_int("DB_POOL_RECYCLE", "1800"),
            }
        )
    elif parsed.get_backend_name() == "sqlite":
        engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 5.0}

    engine = create_engine(resolved, **engine_kwargs)

    if engine.dialect.name == "sqlite":
        is_file_db = bool(
            parsed.database
            and parsed.database != ":memory:"
            and not parsed.database.startswith("file::memory:")
        )

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            if is_file_db:
                cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


def probe_database_reachability(url: str | None = None) -> tuple[str, bool]:
    """Return `(dialect, reachable)` without creating phantom SQLite files/dirs or raising on bad `.env`."""
    try:
        resolved = resolve_database_url(url, ensure_sqlite_parent=False)
        parsed = make_url(resolved)
        dialect = parsed.get_backend_name()
        if (
            dialect == "sqlite"
            and parsed.database
            and parsed.database != ":memory:"
            and not parsed.database.startswith("file:")
            and not Path(parsed.database).exists()
        ):
            return dialect, False
        probe_eng = build_engine(resolved)
        try:
            return dialect, check_database_health(probe_eng)
        finally:
            probe_eng.dispose()
    except Exception:
        return "unknown", False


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
