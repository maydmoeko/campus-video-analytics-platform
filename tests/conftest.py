"""Shared synthetic-data pytest fixtures for unit and integration suites (`[REQ-011-09]`)."""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import re

from flask import Flask
from flask.testing import FlaskClient
import pytest
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import Session, sessionmaker

from video_analytics.common.paths import ProjectPaths, get_repo_root
from video_analytics.common.security import decrypt_secret, is_encrypted_secret
from video_analytics.dashboard import create_app
from video_analytics.dashboard.auth import ensure_user
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    ensure_sqlite_schema_and_views,
    session_scope,
)

_CSRF_META_RE = re.compile(r'<meta\s+name="csrf-token"\s+content="([^"]+)"')
_ISOLATED_AMBIENT_ENV_VARS: tuple[str, ...] = (
    "APP_MASTER_KEY",
    "DATABASE_URL",
    "DB_POOL_SIZE",
    "DB_MAX_OVERFLOW",
    "DB_POOL_TIMEOUT",
    "DB_POOL_RECYCLE",
    "FLASK_SECRET_KEY",
    "FLASK_HOST",
    "FLASK_PORT",
    "FLASK_DEBUG",
    "FLASK_ENV",
    "CVA_ENV",
    "SESSION_COOKIE_SECURE",
    "TRUSTED_PROXY_COUNT",
    "MAX_UPLOAD_MB",
    "ADMIN_USERNAME",
    "ADMIN_EMAIL",
    "ADMIN_PASSWORD",
    "DASHBOARD_ADMIN_USER",
    "DASHBOARD_ADMIN_PASSWORD",
    "DASHBOARD_OPERATOR_USER",
    "DASHBOARD_OPERATOR_PASSWORD",
    "DASHBOARD_VIEWER_USER",
    "DASHBOARD_VIEWER_PASSWORD",
    "DEFAULT_VIDEO_SOURCE",
    "STREAM_LISTEN_HOST",
    "STREAM_LISTEN_PORT",
    "CAMERA_RTSP_HOST",
    "CAMERA_RTSP_PORT",
    "CAMERA_RTSP_URL",
    "CAMERA_RTSP_USER",
    "CAMERA_RTSP_PASSWORD",
    "CAMERA_ALLOWED_HOSTS",
    "CAMERA_ALLOWED_CIDRS",
    "PI3_RELAY_RTSP_URL",
    "CVAT_POSTGRES_PASSWORD",
    "CVAT_HOST",
    "CVAT_BASE_URL",
    "YOLO_DEVICE",
    "YOLO_PRECISION",
    "LOG_LEVEL",
    "CVA_DATA_DIR",
    "CVA_RAW_VIDEOS_DIR",
    "CVA_RAW_VIDEOS_DIRS",
    "CVA_RAW_UPLOADS_DIR",
    "CVA_INTERIM_DIR",
    "CVA_TRACKING_GT_DIR",
    "CVA_ANNOTATIONS_DIR",
    "CVA_DATASETS_DIR",
    "CVA_ACTIVE_DATASET_DIR",
    "CVA_DATASET_IMAGES_DIR",
    "CVA_DATASET_LABELS_DIR",
    "CVA_DATASET_SPLITS_DIR",
    "CVA_TRAIN_SPLIT_PATH",
    "CVA_VAL_SPLIT_PATH",
    "CVA_TEST_SPLIT_PATH",
    "CVA_DATASET_YAML",
)


def _pre_decrypt_test_database_url_if_needed(
    raw_url: str,
    *,
    master_key: str | None = None,
) -> str:
    """Resolve `ENC(...)` password inside `TEST_DATABASE_URL` before scrubbing `APP_MASTER_KEY`."""
    cleaned = raw_url.strip()
    if not cleaned or "ENC(" not in cleaned:
        return cleaned
    parsed = make_url(cleaned)
    if parsed.password and is_encrypted_secret(parsed.password):
        decrypted_pw = decrypt_secret(parsed.password, master_key=master_key)
        return parsed.set(password=decrypted_pw).render_as_string(hide_password=False)
    return cleaned


@pytest.fixture(autouse=True)
def _isolate_ambient_dotenv_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate pytest from untracked `<repo>/.env` files and ambient workstation env vars."""
    raw_test_db_url = os.environ.get("TEST_DATABASE_URL", "").strip()
    if raw_test_db_url and "ENC(" in raw_test_db_url:
        monkeypatch.setenv(
            "TEST_DATABASE_URL",
            _pre_decrypt_test_database_url_if_needed(raw_test_db_url),
        )
    for var_name in _ISOLATED_AMBIENT_ENV_VARS:
        monkeypatch.delenv(var_name, raising=False)
    monkeypatch.setenv("CVA_IGNORE_DOTENV_FILE", str((get_repo_root() / ".env").resolve()))


def extract_csrf_token(html_text: str) -> str:
    """Extract `<meta name="csrf-token" content="...">` from rendered HTML."""
    match = _CSRF_META_RE.search(html_text)
    assert match is not None, "Expected <meta name='csrf-token'> in HTML response"
    return match.group(1)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return canonical repository root directory."""
    return get_repo_root()


@pytest.fixture()
def sqlite_db_url(tmp_path: Path) -> str:
    """Return an isolated file-backed SQLite URL inside `tmp_path`."""
    return f"sqlite:///{(tmp_path / 'synthetic_test.db').as_posix()}"


@pytest.fixture()
def sqlite_engine(sqlite_db_url: str) -> Iterator[Engine]:
    """Create a SQLite engine with all 21 ORM tables and `v_count_validations` view."""
    engine = build_engine(sqlite_db_url)
    ensure_sqlite_schema_and_views(engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def db_session_factory(sqlite_engine: Engine) -> sessionmaker[Session]:
    """Return a SQLAlchemy `sessionmaker` bound to `sqlite_engine`."""
    return build_session_factory(sqlite_engine)


@pytest.fixture()
def db_session(db_session_factory: sessionmaker[Session]) -> Iterator[Session]:
    """Yield a transactional SQLAlchemy `Session` rolled back/closed on teardown."""
    with session_scope(db_session_factory) as session:
        yield session


@pytest.fixture()
def isolated_workspace(tmp_path: Path, repo_root: Path) -> Path:
    """Stage an isolated workspace copy with `configs/*.yaml` and empty Campus6 directories."""
    ws = tmp_path / "workspace"
    paths = ProjectPaths(ws)
    paths.configs_dir.mkdir(parents=True, exist_ok=True)
    paths.runtime_dir.mkdir(parents=True, exist_ok=True)
    for cfg_file in (repo_root / "configs").glob("*.yaml"):
        (paths.configs_dir / cfg_file.name).write_bytes(cfg_file.read_bytes())

    for sub in ("images", "labels", "splits"):
        (paths.campus6_dir / sub).mkdir(parents=True, exist_ok=True)
    (paths.campus6_dir / "data.yaml").write_text(
        "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
        "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
        encoding="utf-8",
    )
    return ws


@pytest.fixture()
def seeded_db(sqlite_db_url: str, repo_root: Path) -> str:
    """Initialize SQLite schema + views, seed defaults, and create synthetic RBAC accounts."""
    engine = build_engine(sqlite_db_url)
    ensure_sqlite_schema_and_views(engine)
    factory = build_session_factory(engine)
    try:
        with session_scope(factory) as session:
            seed_seminar2_defaults(session, repo_root=repo_root)
            ensure_user(
                session,
                username="synthetic_admin",
                email="synthetic_admin@ucsy.local",
                password_plaintext="SyntheticAdmin!2026",
                role_name="Admin",
            )
            ensure_user(
                session,
                username="synthetic_operator",
                email="synthetic_operator@ucsy.local",
                password_plaintext="SyntheticOperator!2026",
                role_name="Operator",
            )
            ensure_user(
                session,
                username="synthetic_viewer",
                email="synthetic_viewer@ucsy.local",
                password_plaintext="SyntheticViewer!2026",
                role_name="Viewer",
            )
    finally:
        engine.dispose()
    return sqlite_db_url


@pytest.fixture()
def flask_app(seeded_db: str, isolated_workspace: Path) -> Iterator[Flask]:
    """Yield a configured `TESTING` Flask application with clean container teardown."""
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": seeded_db,
            "REPO_ROOT": str(isolated_workspace),
        }
    )
    try:
        yield app
    finally:
        app.extensions["service_container"].shutdown()


@pytest.fixture()
def flask_client(flask_app: Flask) -> FlaskClient:
    """Return an unauthenticated Flask test client."""
    return flask_app.test_client()


@pytest.fixture()
def authenticated_admin_client(flask_client: FlaskClient) -> tuple[FlaskClient, str]:
    """Authenticate as `synthetic_admin` and return `(client, csrf_token)`."""
    login_get = flask_client.get("/login")
    csrf = extract_csrf_token(login_get.get_data(as_text=True))
    login_post = flask_client.post(
        "/login",
        data={
            "username": "synthetic_admin",
            "password": "SyntheticAdmin!2026",
            "csrf_token": csrf,
        },
        follow_redirects=True,
    )
    assert login_post.status_code == 200
    next_csrf = extract_csrf_token(login_post.get_data(as_text=True))
    return flask_client, next_csrf
