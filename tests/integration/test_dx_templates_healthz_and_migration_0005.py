"""Failing-first (`Red -> Green`) integration tests for `SPEC-011` (`[REQ-011-05, 07, 08, 09]`)."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import inspect, text

from video_analytics.dashboard import create_app
from video_analytics.storage.session import build_engine

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_0005_FK_INDEXES: dict[str, set[str]] = {
    "evaluation_runs": {
        "ix_evaluation_runs_dataset_id",
        "ix_evaluation_runs_detector_model_id",
        "ix_evaluation_runs_tracker_model_id",
        "ix_evaluation_runs_training_job_id",
        "ix_evaluation_runs_session_id",
        "ix_evaluation_runs_clip_id",
        "ix_evaluation_runs_config_id",
    },
    "model_versions": {
        "ix_model_versions_training_job_id",
        "ix_model_versions_dataset_id",
        "ix_model_versions_parent_model_id",
    },
    "pipeline_runs": {
        "ix_pipeline_runs_detector_model_id",
        "ix_pipeline_runs_tracker_model_id",
        "ix_pipeline_runs_session_id",
        "ix_pipeline_runs_clip_id",
    },
    "dataset_splits": {
        "ix_dataset_splits_session_id",
        "ix_dataset_splits_clip_id",
        "ix_dataset_splits_annotation_task_id",
    },
}


def _alembic_cfg(db_url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", db_url.replace("%", "%%"))
    return cfg


class TestDxTemplatesHealthzAndMigration0005:
    """Integration suite verifying `[REQ-011-05, 07, 08, 09]`."""

    def test_req_011_05_domain_grouped_templates_render_all_routes(
        self, flask_app, authenticated_admin_client
    ) -> None:
        """`[REQ-011-05]` Zero flat `.html` files in `templates/` root; all domain template subfolders render cleanly."""
        templates_dir = REPO_ROOT / "src" / "video_analytics" / "dashboard" / "templates"
        flat_html = [p.name for p in templates_dir.glob("*.html")]
        assert flat_html == [], f"Expected zero flat .html files in templates/ root, found {flat_html}"

        for sub in (
            "layout",
            "auth",
            "monitor",
            "data_studio",
            "models",
            "pipeline",
            "experiments",
            "admin",
            "errors",
        ):
            assert (templates_dir / sub).is_dir(), f"Missing templates/{sub}/ subfolder"

        client, _csrf = authenticated_admin_client
        for route in (
            "/",
            "/monitor/live",
            "/monitor/events",
            "/reports",
            "/data/sessions",
            "/vault",
            "/annotate",
            "/dataset",
            "/models/training",
            "/models/evaluation",
            "/models/registry",
            "/pipeline/runs",
            "/experiments",
            "/admin/users",
            "/settings",
            "/admin/health",
        ):
            resp = client.get(route)
            assert resp.status_code == 200, f"GET {route} returned {resp.status_code}"

        not_found = client.get("/nonexistent-domain-template-route")
        assert not_found.status_code == 404
        assert "404" in not_found.get_data(as_text=True)

        # Render remaining domain templates: auth/login.html + errors/{403,413,500}.html
        unauth_client = flask_app.test_client()
        login_resp = unauth_client.get("/login")
        assert login_resp.status_code == 200
        csrf_tok = login_resp.get_data(as_text=True).split('name="csrf-token" content="', 1)[1].split('"', 1)[0]
        viewer_login = unauth_client.post(
            "/login",
            data={
                "username": "synthetic_viewer",
                "password": "SyntheticViewer!2026",
                "csrf_token": csrf_tok,
            },
            follow_redirects=True,
        )
        assert viewer_login.status_code == 200
        forbidden_resp = unauth_client.get("/admin/users")
        assert forbidden_resp.status_code == 403
        assert "403" in forbidden_resp.get_data(as_text=True)

        from flask import render_template

        with flask_app.test_request_context("/vault"):
            html_413 = render_template("errors/413.html", error_message="Payload too large")
            html_500 = render_template("errors/500.html", error_message="Internal error")
            assert "413" in html_413 and "500" in html_500

        dataset_html = (templates_dir / "data_studio" / "dataset.html").read_text(encoding="utf-8")
        assert "cva dataset augment-weather" in dataset_html

    def test_req_011_07_wsgi_production_default_and_healthz_endpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-011-07]` `wsgi.create_wsgi_app()` defaults to `CVA_ENV=production` on port `5050` and `/healthz` returns `200`."""
        from video_analytics.dashboard import wsgi

        db_url = f"sqlite:///{(tmp_path / 'wsgi_prod.db').as_posix()}"
        monkeypatch.setenv("DATABASE_URL", db_url)
        monkeypatch.delenv("CVA_ENV", raising=False)
        monkeypatch.delenv("FLASK_ENV", raising=False)
        monkeypatch.delenv("FLASK_SECRET_KEY", raising=False)

        # Without FLASK_SECRET_KEY, unset CVA_ENV in wsgi MUST default to production and fail closed!
        with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
            wsgi.create_wsgi_app()
        assert wsgi.DEFAULT_WSGI_PORT == 5050

        # With FLASK_SECRET_KEY set, wsgi app boots in production mode and serves unauthenticated /healthz
        monkeypatch.setenv("FLASK_SECRET_KEY", "a" * 64)
        app = wsgi.create_wsgi_app()
        try:
            assert app.config["ENV_NAME"] == "production"
            client = app.test_client()
            hz = client.get("/healthz")
            assert hz.status_code == 200
            assert hz.is_json
            body = hz.get_json()
            assert body["status"] == "ok"
            assert body["db"] == "ok"
            assert str(tmp_path) not in hz.get_data(as_text=True)

            # Degraded DB error path returns 503 JSON without leaking internal exceptions
            import video_analytics.dashboard.services.admin_service as admin_svc_mod

            monkeypatch.setattr(admin_svc_mod, "check_database_health", lambda _eng: False)
            hz_deg = client.get("/healthz")
            assert hz_deg.status_code == 503
            assert hz_deg.get_json() == {"status": "degraded", "db": "unavailable"}
        finally:
            app.extensions["service_container"].shutdown()

    def test_req_011_07_wsgi_main_fails_closed_without_waitress_in_production(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-011-07]` `wsgi.main()` fails closed without `waitress` in production (shutting down container), while non-production may fall back to `Flask.run`."""
        import sys
        import types
        from flask import Flask
        from video_analytics.dashboard import wsgi
        from video_analytics.dashboard.services.container import ServiceContainer

        db_url = f"sqlite:///{(tmp_path / 'wsgi_main_guard.db').as_posix()}"
        monkeypatch.setenv("FLASK_SECRET_KEY", "b" * 64)

        shutdown_calls: list[bool] = []
        orig_shutdown = ServiceContainer.shutdown

        def _spy_shutdown(self_container: ServiceContainer) -> None:
            shutdown_calls.append(True)
            orig_shutdown(self_container)

        monkeypatch.setattr(ServiceContainer, "shutdown", _spy_shutdown)

        flask_run_calls: list[tuple[str, int, dict[str, object]]] = []

        def _fake_flask_run(
            _self_app: Flask,
            host: str = "127.0.0.1",
            port: int = 5000,
            **kwargs: object,
        ) -> None:
            flask_run_calls.append((host, port, kwargs))

        monkeypatch.setattr(Flask, "run", _fake_flask_run)

        # 1. Production (unset CVA_ENV -> defaults to production without mutating os.environ) with waitress absent MUST fail closed
        monkeypatch.delenv("CVA_ENV", raising=False)
        monkeypatch.delenv("FLASK_ENV", raising=False)
        monkeypatch.setenv("FLASK_PORT", "")
        monkeypatch.setenv("FLASK_HOST", "")
        monkeypatch.setitem(sys.modules, "waitress", None)

        with pytest.raises(RuntimeError, match=r"(?i)waitress"):
            wsgi.main(["--host", "127.0.0.1", "--port", "5055", "--database-url", db_url])
        assert "CVA_ENV" not in __import__("os").environ, "create_wsgi_app must not pollute global os.environ"
        assert flask_run_calls == [], "Production WSGI must never silently fall back to Werkzeug Flask.run"
        assert len(shutdown_calls) == 1, "ServiceContainer.shutdown() must run before raising RuntimeError"

        # 2. Explicit CVA_ENV=prod alias also resolves ENV_NAME == 'production' and fails closed
        shutdown_calls.clear()
        monkeypatch.setenv("CVA_ENV", "prod")
        with pytest.raises(RuntimeError, match=r"(?i)waitress"):
            wsgi.main(["--host", "127.0.0.1", "--port", "5055", "--database-url", db_url])
        assert flask_run_calls == []
        assert len(shutdown_calls) == 1

        # 3. Non-production CVA_ENV=development may fall back cleanly to Flask.run
        shutdown_calls.clear()
        monkeypatch.setenv("CVA_ENV", "development")
        rc_dev = wsgi.main(["--host", "127.0.0.1", "--port", "5056", "--database-url", db_url])
        assert rc_dev == 0
        assert len(flask_run_calls) == 1
        assert flask_run_calls[0][0] == "127.0.0.1"
        assert flask_run_calls[0][1] == 5056
        assert flask_run_calls[0][2].get("debug") is False
        assert len(shutdown_calls) == 1

        # 4. Production with waitress available dispatches to waitress.serve with clamped threads >= 2
        shutdown_calls.clear()
        flask_run_calls.clear()
        monkeypatch.setenv("CVA_ENV", "production")
        serve_calls: list[tuple[str, int, int]] = []
        fake_waitress = types.ModuleType("waitress")

        def _fake_serve(_app: Flask, *, host: str, port: int, threads: int) -> None:
            serve_calls.append((host, port, threads))

        fake_waitress.serve = _fake_serve  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "waitress", fake_waitress)

        rc_prod = wsgi.main(
            ["--host", "127.0.0.1", "--port", "5057", "--threads", "1", "--database-url", db_url]
        )
        assert rc_prod == 0
        assert serve_calls == [("127.0.0.1", 5057, 2)]
        assert flask_run_calls == []
        assert len(shutdown_calls) == 1

        # 5. Misspelled/unknown CVA_ENV must fail closed rather than downgrading to DevelopmentConfig
        from video_analytics.cli import main as cva_main
        from video_analytics.dashboard.config import resolve_config_class

        with pytest.raises(ValueError, match="CVA_ENV"):
            resolve_config_class("productoin")
        monkeypatch.setenv("CVA_ENV", "productoin")
        monkeypatch.setitem(sys.modules, "waitress", None)
        with pytest.raises(ValueError, match="CVA_ENV"):
            wsgi.main(["--host", "127.0.0.1", "--port", "5058", "--database-url", db_url])
        assert flask_run_calls == []

        # 6. `cva serve --prod` forces production even if CVA_ENV=development is present in os.environ
        shutdown_calls.clear()
        monkeypatch.setenv("CVA_ENV", "development")
        with pytest.raises(RuntimeError, match=r"(?i)waitress"):
            cva_main(["serve", "--prod", "--host", "127.0.0.1", "--port", "5059", "--database-url", db_url])
        assert flask_run_calls == []
        assert len(shutdown_calls) == 1

        # 7. Malformed FLASK_PORT env var must not crash `--help` or explicit `--port`, and empty FLASK_PORT works in `cva serve`
        monkeypatch.setenv("FLASK_PORT", "abc")
        with pytest.raises(SystemExit) as help_exc:
            wsgi.main(["--help"])
        assert help_exc.value.code == 0
        monkeypatch.setenv("FLASK_PORT", "")
        with pytest.raises(SystemExit) as cva_help_exc:
            cva_main(["serve", "--help"])
        assert cva_help_exc.value.code == 0
        monkeypatch.setenv("FLASK_PORT", "abc")
        with pytest.raises(SystemExit) as bad_port_exc:
            wsgi.main(["--database-url", db_url])
        assert bad_port_exc.value.code == 2

    def test_req_011_08_alembic_0005_fk_indexes_downgrade_and_sqlite_view_helper(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-011-08]` Alembic `0005` adds/drops 17 hot FK indexes cleanly and `ensure_sqlite_schema_and_views` builds `v_count_validations`."""
        from video_analytics.storage.session import (
            EXPECTED_ALEMBIC_HEAD,
            DatabaseMigrationRequiredError,
            ensure_sqlite_schema_and_views,
        )

        assert EXPECTED_ALEMBIC_HEAD == "0006"

        # 1. Test ensure_sqlite_schema_and_views & missing-view savepoint safety
        from video_analytics.storage.repositories import AnalyticsRepository
        from video_analytics.storage.session import build_session_factory, session_scope

        fresh_url = f"sqlite:///{(tmp_path / 'fresh_helper.db').as_posix()}"
        fresh_eng = build_engine(fresh_url)
        try:
            ensure_sqlite_schema_and_views(fresh_eng)
            ensure_sqlite_schema_and_views(fresh_eng)  # idempotent on repeat calls
            with fresh_eng.connect() as conn:
                rows = conn.execute(text("SELECT * FROM v_count_validations")).all()
                assert rows == []
            with fresh_eng.begin() as conn:
                conn.execute(text("DROP VIEW IF EXISTS v_count_validations"))
            fac = build_session_factory(fresh_eng)
            with session_scope(fac) as sess:
                repo = AnalyticsRepository(sess)
                assert repo.list_recent_count_validations_view() == []
                assert repo.list_roles() == []
        finally:
            fresh_eng.dispose()

        # 2. Test Alembic upgrade head (0005) -> downgrade 0004 -> upgrade head cycle
        mig_url = f"sqlite:///{(tmp_path / 'mig_0005.db').as_posix()}"
        monkeypatch.setenv("DATABASE_URL", mig_url)
        cfg = _alembic_cfg(mig_url)

        command.upgrade(cfg, "head")
        eng = build_engine(mig_url)
        try:
            insp = inspect(eng)
            for table_name, expected_ix_set in EXPECTED_0005_FK_INDEXES.items():
                actual_ix = {ix["name"] for ix in insp.get_indexes(table_name)}
                missing = expected_ix_set - actual_ix
                assert not missing, f"Missing 0005 FK indexes on {table_name}: {missing}"
        finally:
            eng.dispose()

        # Downgrade to 0004 removes 0005 indexes and blocks app startup with clear guidance
        command.downgrade(cfg, "0004")
        eng_down = build_engine(mig_url)
        try:
            insp_down = inspect(eng_down)
            for table_name, expected_ix_set in EXPECTED_0005_FK_INDEXES.items():
                actual_down = {ix["name"] for ix in insp_down.get_indexes(table_name)}
                assert not (expected_ix_set & actual_down), (
                    f"0005 indexes remained after downgrade on {table_name}: {expected_ix_set & actual_down}"
                )
        finally:
            eng_down.dispose()

        with pytest.raises(DatabaseMigrationRequiredError) as exc_info:
            create_app({"TESTING": True, "DATABASE_URL": mig_url})
        assert "0004" in str(exc_info.value) and "0005" in str(exc_info.value)

        command.upgrade(cfg, "head")

    def test_req_011_09_shared_conftest_fixtures(
        self,
        repo_root: Path,
        isolated_workspace: Path,
        seeded_db: str,
        authenticated_admin_client,
    ) -> None:
        """`[REQ-011-09]` Shared `tests/conftest.py` fixtures provision synthetic DB, workspace, and authenticated client cleanly."""
        assert repo_root == REPO_ROOT.resolve()
        assert (isolated_workspace / "configs" / "model.yaml").is_file()
        assert seeded_db.startswith("sqlite:///")

        client, csrf = authenticated_admin_client
        assert len(csrf) >= 24
        stats_resp = client.get("/api/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.get_json()["camera_name"]
