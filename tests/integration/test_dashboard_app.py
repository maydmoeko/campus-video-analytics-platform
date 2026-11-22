"""[REQ-CVA-10] Integration and API contract tests for the Flask Dual Light/Dark Dashboard.

Verifies:
  1. Unauthenticated guards: HTML pages redirect (302) to /login; /api/* & /video_feed return 401.
  2. Dual Light/Dark theme support: #themeToggleBtn, data-bs-theme bootstrap, and [data-bs-theme="light"|"dark"] CSS tokens.
  3. 3-Role RBAC (Viewer, Operator, Admin) with session authentication + CSRF enforcement.
  4. Live MJPEG /video_feed multipart/x-mixed-replace JPEG frame delivery (\\xff\\xd8...\\xff\\xd9).
  5. /api/stats 3NF JSON telemetry and /api/reports/export.csv downloadable crossing log.
  6. GTX 1080 FP32 settings guard (half=True -> 400) and GPU training mutex (409 Conflict when busy).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import text

from seed_db import seed_seminar2_defaults
from video_analytics.capture.video_source import IterableFrameSource
from video_analytics.dashboard import create_app
from video_analytics.dashboard.auth import ensure_user
from video_analytics.detection.yolo_detector import Detection
from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
T0_UTC = datetime(2022, 5, 17, 10, 27, 24, tzinfo=timezone.utc)
_CSRF_META_RE = re.compile(r'<meta\s+name="csrf-token"\s+content="([^"]+)"')


class _StubDashboardDetector:
    """Deterministic stub detector producing 1 car IN and 1 person OUT crossing."""

    def __init__(self, scripted: list[list[Detection]]) -> None:
        self._scripted = scripted
        self._idx = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        pos = min(self._idx, len(self._scripted) - 1)
        self._idx += 1
        return list(self._scripted[pos])


def _extract_csrf(html_text: str) -> str:
    match = _CSRF_META_RE.search(html_text)
    assert match is not None, "Expected <meta name='csrf-token'> in rendered HTML"
    return match.group(1)


@pytest.fixture()
def dashboard_env(tmp_path: Path):
    """Provision an isolated SQLite DB, seeded defaults, 3 RBAC test accounts, and Flask app."""
    db_file = tmp_path / "test_dashboard_phase4.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
    factory = build_session_factory(engine)

    with session_scope(factory) as session:
        seeded = seed_seminar2_defaults(
            session,
            model_config_path=REPO_ROOT / "configs" / "model.yaml",
            tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
            counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
        )
        ensure_user(
            session,
            username="viewer_test",
            email="viewer@ucsy.local",
            password_plaintext="SyntheticViewerPass!01",
            role_name="Viewer",
        )
        ensure_user(
            session,
            username="operator_test",
            email="operator@ucsy.local",
            password_plaintext="SyntheticOperatorPass!02",
            role_name="Operator",
        )
        ensure_user(
            session,
            username="admin_test",
            email="admin@ucsy.local",
            password_plaintext="SyntheticAdminPass!03",
            role_name="Admin",
        )

    scripted = [
        [
            Detection((300.0, 430.0, 400.0, 510.0), 0.92, 2, "car"),
            Detection((700.0, 340.0, 760.0, 440.0), 0.89, 0, "person"),
        ],
        [
            Detection((300.0, 405.0, 400.0, 485.0), 0.93, 2, "car"),
            Detection((700.0, 360.0, 760.0, 460.0), 0.90, 0, "person"),
        ],
        [
            Detection((300.0, 365.0, 400.0, 445.0), 0.95, 2, "car"),
            Detection((700.0, 385.0, 760.0, 485.0), 0.91, 0, "person"),
        ],
    ]
    detector = _StubDashboardDetector(scripted)

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": db_url,
            "DETECTOR_OVERRIDE": detector,
        }
    )

    # Pre-populate 1 completed run (car IN=1, person OUT=1 + live JPEG frame)
    runtime = app.extensions["dashboard_runtime"]
    frames = [np.full((720, 1280, 3), 32, dtype=np.uint8) for _ in range(len(scripted))]
    runtime.orchestrator.run_source(
        IterableFrameSource(frames, fps=25.0),
        source_uri="data/raw/video_records/2022-05-17_pm/dashboard_seed.mp4",
        recorded_start_at=T0_UTC,
    )

    yield app, seeded

    runtime.shutdown()
    with engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS v_count_validations"))
    Base.metadata.drop_all(engine)
    engine.dispose()


def _login(client, username: str, password: str) -> str:
    login_page = client.get("/login")
    assert login_page.status_code == 200
    csrf = _extract_csrf(login_page.get_data(as_text=True))
    resp = client.post(
        "/login",
        data={"username": username, "password": password, "csrf_token": csrf},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return _extract_csrf(resp.get_data(as_text=True))


class TestDashboardRBACAndStreaming:
    """[REQ-CVA-10] End-to-end RBAC, dual Light/Dark theme, MJPEG, stats, and CSV verification."""

    def test_req_cva_10_unauthenticated_redirects_and_api_401(
        self, dashboard_env
    ) -> None:
        """[REQ-CVA-10] Unauthenticated HTML requests redirect (302) and API/stream return 401."""
        app, _seeded = dashboard_env
        client = app.test_client()

        for html_route in ("/", "/reports", "/training", "/settings"):
            resp = client.get(html_route)
            assert resp.status_code == 302
            assert "/login" in resp.headers["Location"]

        for api_route in (
            "/api/stats",
            "/api/events",
            "/api/reports/export.csv",
            "/video_feed",
        ):
            resp = client.get(api_route)
            assert resp.status_code == 401

        login_resp = client.get("/login")
        assert login_resp.status_code == 200
        login_html = login_resp.get_data(as_text=True)
        assert 'id="themeToggleBtn"' in login_html
        assert "cva-theme" in login_html

    def test_req_cva_10_rbac_stats_mjpeg_and_csv(self, dashboard_env) -> None:
        """[REQ-CVA-10] Verify Viewer/Operator/Admin RBAC, Light+Dark theme CSS, MJPEG, stats, CSV, and 409 lock."""
        app, _seeded = dashboard_env
        runtime = app.extensions["dashboard_runtime"]

        # ------------------------------------------------------------------
        # 1. VIEWER: Read-only access + Light/Dark theme + MJPEG + Stats + CSV
        # ------------------------------------------------------------------
        viewer_client = app.test_client()
        viewer_csrf = _login(
            viewer_client, "viewer_test", "SyntheticViewerPass!01"
        )

        # Viewer accesses Monitor routes (200) and receives 403 on Admin routes ([REQ-RCA-06])
        for page in ("/", "/monitor/live", "/monitor/events", "/reports"):
            r_page = viewer_client.get(page)
            assert r_page.status_code == 200
            html = r_page.get_data(as_text=True)
            assert 'id="themeToggleBtn"' in html
            assert "data-bs-theme" in html
        for admin_only_page in ("/training", "/settings", "/dataset"):
            assert viewer_client.get(admin_only_page).status_code == 403

        css_resp = viewer_client.get("/static/css/theme.css")
        assert css_resp.status_code == 200
        css_text = css_resp.get_data(as_text=True)
        assert '[data-bs-theme="light"]' in css_text
        assert '[data-bs-theme="dark"]' in css_text

        stats_resp = viewer_client.get("/api/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.get_json()
        assert stats["total_in"] == 1
        assert stats["total_out"] == 1
        assert stats["counts_by_class"]["car"] == {"IN": 1, "OUT": 0}
        assert stats["counts_by_class"]["person"] == {"IN": 0, "OUT": 1}
        assert len(stats["hourly_counts"]) >= 1
        assert stats["fps"] > 0.0

        # MJPEG stream check (read single multipart frame cleanly)
        mjpeg_resp = viewer_client.get("/video_feed?single=1")
        assert mjpeg_resp.status_code == 200
        assert "multipart/x-mixed-replace" in mjpeg_resp.content_type
        raw_mjpeg = mjpeg_resp.data
        assert b"--frame" in raw_mjpeg
        assert b"\xff\xd8" in raw_mjpeg and b"\xff\xd9" in raw_mjpeg

        # CSV export check
        csv_resp = viewer_client.get("/api/reports/export.csv")
        assert csv_resp.status_code == 200
        assert "text/csv" in csv_resp.content_type
        csv_body = csv_resp.get_data(as_text=True)
        assert "event_id,event_timestamp_utc,camera_name,line_name,class_name,direction" in csv_body
        assert "car,IN" in csv_body
        assert "person,OUT" in csv_body

        # Viewer MUST receive 403 Forbidden on mutating Operator/Admin endpoints
        assert (
            viewer_client.post(
                "/api/settings",
                json={"conf_threshold": 0.30, "iou_threshold": 0.45, "half": False},
                headers={"X-CSRF-Token": viewer_csrf},
            ).status_code
            == 403
        )
        assert (
            viewer_client.post(
                "/api/train",
                json={"scale": "yolov8s", "epochs": 2, "dry_run": True},
                headers={"X-CSRF-Token": viewer_csrf},
            ).status_code
            == 403
        )

        # ------------------------------------------------------------------
        # 2. OPERATOR: Pipeline operational control allowed (200), Admin Settings & Training forbidden (403)
        # ------------------------------------------------------------------
        op_client = app.test_client()
        op_csrf = _login(
            op_client, "operator_test", "SyntheticOperatorPass!02"
        )

        op_line_resp = op_client.post(
            "/api/pipeline/lines",
            json={
                "lines": [
                    {
                        "name": "main_gate_line",
                        "in_direction": "negative",
                        "coordinates": [{"x": 150, "y": 420}, {"x": 1130, "y": 420}],
                    }
                ]
            },
            headers={"X-CSRF-Token": op_csrf},
        )
        assert op_line_resp.status_code == 200

        assert (
            op_client.post(
                "/api/settings",
                json={"conf_threshold": 0.35, "iou_threshold": 0.50, "half": False},
                headers={"X-CSRF-Token": op_csrf},
            ).status_code
            == 403
        )
        assert (
            op_client.post(
                "/api/train",
                json={"scale": "yolov8s", "epochs": 2, "dry_run": True},
                headers={"X-CSRF-Token": op_csrf},
            ).status_code
            == 403
        )

        # ------------------------------------------------------------------
        # 3. ADMIN: GTX 1080 FP32 guard (400), dry-run train (202), & 409 GPU lock
        # ------------------------------------------------------------------
        admin_client = app.test_client()
        admin_csrf = _login(
            admin_client, "admin_test", "SyntheticAdminPass!03"
        )

        fp16_resp = admin_client.post(
            "/api/settings",
            json={"conf_threshold": 0.30, "iou_threshold": 0.45, "half": True},
            headers={"X-CSRF-Token": admin_csrf},
        )
        assert fp16_resp.status_code == 400
        assert "FP32" in fp16_resp.get_json()["error"]

        # Simulate busy GTX 1080 training job -> 409 Conflict
        assert runtime.training_lock.acquire(blocking=False) is True
        try:
            busy_resp = admin_client.post(
                "/api/train",
                json={"scale": "yolov8s", "epochs": 2, "dry_run": True},
                headers={"X-CSRF-Token": admin_csrf},
            )
            assert busy_resp.status_code == 409
        finally:
            runtime.training_lock.release()

        train_resp = admin_client.post(
            "/api/train",
            json={"scale": "yolov8s", "epochs": 3, "dry_run": True, "synchronous": True},
            headers={"X-CSRF-Token": admin_csrf},
        )
        assert train_resp.status_code in (200, 202)
        assert train_resp.get_json()["status"] in ("completed", "started")

    def test_req_cva_15_bright_white_sidebar_shell_and_dataset_studio_routes(
        self, dashboard_env
    ) -> None:
        """[REQ-CVA-15] Verify Bright-White default theme, sidebar '/' search shell, and /dataset Studio routes."""
        app, _seeded = dashboard_env

        # 1. Unauthenticated guards on new Dataset Studio endpoints
        anon_client = app.test_client()
        assert anon_client.get("/dataset").status_code == 302
        assert anon_client.get("/api/dataset/profile").status_code == 401

        # 2. Authenticated Viewer inspects Bright-White Minimalist Sidebar Shell & Dataset Studio
        viewer_client = app.test_client()
        _login(viewer_client, "viewer_test", "SyntheticViewerPass!01")

        home_resp = viewer_client.get("/")
        assert home_resp.status_code == 200
        home_html = home_resp.get_data(as_text=True)
        # Default primary theme MUST be Bright-White Light Mode (data-bs-theme="light")
        assert 'data-bs-theme="light"' in home_html
        assert 'class="cva-app-body"' in home_html
        assert 'id="cvaSidebar"' in home_html
        assert 'id="cvaWorkspace"' in home_html
        assert 'id="sidebarSearchInput"' in home_html
        assert "All OK" in home_html or "cva-status-pill" in home_html

        shell_css = viewer_client.get("/static/css/theme.css").get_data(as_text=True)
        assert "body.cva-app-body" in shell_css
        assert "overflow: hidden" in shell_css
        assert "overflow-y: auto" in shell_css

        # Viewer receives 403 on Admin-only Dataset Studio ([REQ-RCA-06])
        assert viewer_client.get("/dataset").status_code == 403
        assert viewer_client.get("/api/dataset/profile").status_code == 403

        # 3. Authenticated Admin inspects Dataset Studio & Version Freeze Gate
        admin_client = app.test_client()
        _login(admin_client, "admin_test", "SyntheticAdminPass!03")
        ds_resp = admin_client.get("/dataset")
        assert ds_resp.status_code == 200
        ds_html = ds_resp.get_data(as_text=True)
        assert "Dataset Studio" in ds_html
        assert "Three Cautions" in ds_html
        assert "Health Check" in ds_html

        prof_resp = admin_client.get("/api/dataset/profile")
        assert prof_resp.status_code == 200
        prof_json = prof_resp.get_json()
        assert "splits" in prof_json
        assert "menus_reference" in prof_json
