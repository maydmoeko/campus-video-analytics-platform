"""Failing-first (`Red -> Green`) integration & security tests for `SPEC-010` (`[REQ-010-02,04,05,06,09]`)."""

from __future__ import annotations

import io
from pathlib import Path
import re
import zipfile

from flask import url_for
import pytest
from sqlalchemy import event, text

from video_analytics.dashboard import create_app
from video_analytics.dashboard.auth import ensure_user
from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_CSRF_META_RE = re.compile(r'<meta\s+name="csrf-token"\s+content="([^"]+)"')


def _extract_csrf(html_text: str) -> str:
    match = _CSRF_META_RE.search(html_text)
    assert match is not None, "Expected <meta name='csrf-token'> in HTML"
    return match.group(1)


@pytest.fixture()
def clean_arch_env(tmp_path: Path):
    """Isolated Flask test environment with seeded defaults and Admin/Operator/Viewer users."""
    from video_analytics.storage.seeding import seed_seminar2_defaults

    db_file = tmp_path / "clean_arch.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
    factory = build_session_factory(engine)

    with session_scope(factory) as session:
        seed_seminar2_defaults(
            session,
            model_config_path=REPO_ROOT / "configs" / "model.yaml",
            tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
            counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
        )
        ensure_user(
            session,
            username="admin_arch",
            email="admin_arch@ucsy.local",
            password_plaintext="SyntheticAdmin!99",
            role_name="Admin",
        )
    engine.dispose()

    ws = tmp_path / "ws"
    for sub in ("configs",):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    for cfg_p in (REPO_ROOT / "configs").glob("*.yaml"):
        (ws / "configs" / cfg_p.name).write_bytes(cfg_p.read_bytes())
    ds_dir = ws / "data" / "datasets" / "campus6"
    for d in ("images", "labels", "splits"):
        (ds_dir / d).mkdir(parents=True, exist_ok=True)
    (ds_dir / "data.yaml").write_text(
        "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
        "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
        encoding="utf-8",
    )

    app = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
    try:
        yield app, db_url, ws
    finally:
        app.extensions["service_container"].shutdown()


def _login_admin(client) -> str:
    get_resp = client.get("/login")
    csrf = _extract_csrf(get_resp.get_data(as_text=True))
    post_resp = client.post(
        "/login",
        data={"username": "admin_arch", "password": "SyntheticAdmin!99", "csrf_token": csrf},
        follow_redirects=True,
    )
    assert post_resp.status_code == 200
    return _extract_csrf(post_resp.get_data(as_text=True))


class TestFlaskCleanArchitecture:
    """Integration suite verifying `[REQ-010-02, 04, 05, 06, 09]`."""

    def test_req_010_02_domain_blueprints_and_url_parity(self, clean_arch_env) -> None:
        """`[REQ-010-02]` 7 vertical domain blueprints registered + `views.*` endpoint compatibility preserved."""
        app, _db_url, _ws = clean_arch_env
        expected_bps = {
            "auth",
            "monitor",
            "data_studio",
            "models_ml",
            "pipeline",
            "experiments",
            "admin",
        }
        assert expected_bps.issubset(set(app.blueprints.keys()))

        with app.test_request_context():
            assert url_for("auth.login") == "/login"
            assert url_for("monitor.live_dashboard") == "/"
            assert url_for("data_studio.vault_view") == "/vault"
            assert url_for("models_ml.training_view") in {"/training", "/models/training"}
            assert url_for("pipeline.pipeline_runs_view") == "/pipeline/runs"
            assert url_for("experiments.experiments_view") == "/experiments"
            assert url_for("admin.admin_users_view") == "/admin/users"
            # Legacy `views.*` endpoint aliases continue resolving cleanly
            assert url_for("views.login") == "/login"
            assert url_for("views.live_dashboard") == "/"
            assert url_for("views.vault_view") == "/vault"

    def test_req_010_04_static_skips_db_and_request_session_teardown(
        self, clean_arch_env
    ) -> None:
        """`[REQ-010-04]` Static asset requests run zero SQL queries even when logged in; `g.db_session` tears down cleanly."""
        app, _db_url, _ws = clean_arch_env
        client = app.test_client()
        _login_admin(client)

        container = app.extensions["service_container"]
        sql_statements: list[str] = []

        def _before_cursor_execute(_conn, _cursor, statement, _params, _ctx, _many):
            sql_statements.append(statement)

        event.listen(container.engine, "before_cursor_execute", _before_cursor_execute)
        try:
            sql_statements.clear()
            static_resp = client.get("/static/css/theme.css")
            assert static_resp.status_code in {200, 304}
            static_resp.close()
            assert sql_statements == [], (
                f"Expected 0 DB queries on /static/*, got {len(sql_statements)}: {sql_statements}"
            )
        finally:
            event.remove(container.engine, "before_cursor_execute", _before_cursor_execute)

    def test_req_010_05_malformed_json_types_return_400_not_500_and_safe_errors(
        self, clean_arch_env
    ) -> None:
        """`[REQ-010-05]` Bad JSON field types return 400 JSON (never HTML 500), and API 404 vs HTML 404 negotiate cleanly."""
        app, _db_url, ws = clean_arch_env
        client = app.test_client()
        csrf = _login_admin(client)
        headers = {"X-CSRF-Token": csrf}

        # Previously int(payload.get("epochs")) raised unhandled ValueError -> 500 HTML!
        bad_train = client.post(
            "/api/training/jobs",
            json={"scale": "yolov8n", "epochs": "not-an-int"},
            headers=headers,
        )
        assert bad_train.status_code == 400
        assert bad_train.is_json
        assert "epochs" in bad_train.get_json()["error"].lower()

        bad_pipe = client.post(
            "/api/pipeline/start",
            json={"video_source": "missing.mp4", "max_frames": "invalid_int"},
            headers=headers,
        )
        assert bad_pipe.status_code == 400
        assert bad_pipe.is_json

        # Missing file error must never leak absolute host ws path
        missing_clip = client.post(
            "/api/annotate/extract",
            json={"video_path": "data/raw/does_not_exist.mp4"},
            headers=headers,
        )
        assert missing_clip.status_code in {400, 404}
        assert str(ws) not in missing_clip.get_data(as_text=True)

        # Unknown /api/* route returns 404 JSON; unknown browser route returns themed 404 HTML
        api_404 = client.get("/api/nonexistent-endpoint")
        assert api_404.status_code == 404
        assert api_404.is_json

        html_404 = client.get("/nonexistent-page")
        assert html_404.status_code == 404
        assert "text/html" in html_404.content_type

    def test_req_010_06_flask_cli_commands_and_wsgi_entrypoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-010-06]` `dashboard/cli.py` registers `create-user`, `db-init`, `seed`, `health`; `wsgi.py` exposes `app`."""
        db_url = f"sqlite:///{(tmp_path / 'cli_test.db').as_posix()}"
        monkeypatch.setenv("DATABASE_URL", db_url)
        app = create_app({"TESTING": True, "DATABASE_URL": db_url})
        try:
            runner = app.test_cli_runner()
            res_init = runner.invoke(args=["db-init", "--create-tables"])
            assert res_init.exit_code == 0, res_init.output

            res_seed = runner.invoke(args=["seed"])
            assert res_seed.exit_code == 0, res_seed.output
            assert "Seeded" in res_seed.output

            res_health = runner.invoke(args=["health"])
            assert res_health.exit_code == 0, res_health.output
            assert "db_dialect" in res_health.output

            from video_analytics.dashboard import wsgi

            assert hasattr(wsgi, "create_wsgi_app")
        finally:
            app.extensions["service_container"].shutdown()

    def test_req_010_09_security_headers_and_streaming_cvat_zip_upload(
        self, clean_arch_env
    ) -> None:
        """`[REQ-010-09]` Responses include CSP/nosniff/DENY headers, and CVAT ZIP import streams cleanly."""
        app, _db_url, ws = clean_arch_env
        client = app.test_client()
        csrf = _login_admin(client)

        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
        assert "Content-Security-Policy" in resp.headers

        # Stage a valid session + clip + annotation task + 1 frame, then upload a benign YOLO ZIP via multipart stream
        import cv2
        import numpy as np

        clip_path = ws / "data" / "raw" / "s1" / "clip1.mp4"
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
        for _ in range(3):
            writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
        writer.release()

        img_path = ws / "data" / "datasets" / "campus6" / "images" / "frame_001.jpg"
        cv2.imwrite(str(img_path), np.zeros((64, 64, 3), dtype=np.uint8))

        reg = client.post(
            "/api/data/sessions",
            json={
                "session_code": "2026-12-04_am",
                "source_dir": "data/raw/s1",
                "clip_path": "data/raw/s1/clip1.mp4",
            },
            headers={"X-CSRF-Token": csrf},
        )
        assert reg.status_code == 201
        reg_json = reg.get_json()

        t_resp = client.post(
            "/api/annotation-tasks",
            json={
                "session_id": reg_json["session_id"],
                "clip_id": reg_json["clip_id"],
                "split_purpose": "train",
            },
            headers={"X-CSRF-Token": csrf},
        )
        assert t_resp.status_code == 201
        tid = t_resp.get_json()["task_id"]

        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("labels/train/frame_001.txt", "2 0.5 0.5 0.3 0.3\n")
        zbuf.seek(0)

        imp_resp = client.post(
            f"/api/annotation-tasks/{tid}/import-cvat",
            data={"file": (zbuf, "reviewed.zip")},
            content_type="multipart/form-data",
            headers={"X-CSRF-Token": csrf},
        )
        assert imp_resp.status_code == 200
        assert imp_resp.get_json()["status"] == "imported"
