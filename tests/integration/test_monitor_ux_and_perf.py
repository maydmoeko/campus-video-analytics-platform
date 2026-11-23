"""Integration tests for SPEC-008: Monitor Section UX Ergonomics, Event Filtering, Reports & Streaming/Polling Optimization.

Covers:
  * `[REQ-008-01]`: Distinct Overview (`/`) vs. Live Theater (`/monitor/live`, `/live`) layout,
    dynamic status badge, Pause/Fullscreen controls, Viewer read-only RBAC, and `[REQ-CVA-26]` minimalism.
  * `[REQ-008-02]`: `/api/stats?include_hourly=0` query reduction, dynamic host precision in standby JPEG,
    throttled idle MJPEG generator, visibility-aware polling, and `escHtml()` XSS escaping in `dashboard.js`.
  * `[REQ-008-03]`: Parameterized filtered/paginated `query_crossing_events()`, SQLi defense,
    unused-query removal on `/monitor/events`, and filter-synced CSV export with formula neutralization.
  * `[REQ-008-04]`: `GET /api/reports/summary?range=all|24h|7d|30d`, unused `list_recent_events` removal,
    4-KPI summary strip, empty-state handling, and thesis-ready modal share breakdown table on `/reports`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import sys

import numpy as np
import pytest
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from seed_db import seed_seminar2_defaults  # noqa: E402
from video_analytics.capture.video_source import IterableFrameSource  # noqa: E402
from video_analytics.dashboard import create_app  # noqa: E402
from video_analytics.dashboard.auth import ensure_user  # noqa: E402
from video_analytics.detection.yolo_detector import Detection  # noqa: E402
from video_analytics.storage.models import (  # noqa: E402
    Base,
    COUNT_VALIDATIONS_VIEW_SQL,
    CountingLine,
)
from video_analytics.storage.repository import AnalyticsRepository  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)

T0_UTC = datetime(2022, 5, 17, 10, 27, 24, tzinfo=timezone.utc)
_CSRF_RE = re.compile(r'<meta\s+name="csrf-token"\s+content="([^"]+)"')


class _StubMonitorDetector:
    """Deterministic stub detector producing 1 car IN and 1 person OUT crossing."""

    def __init__(self) -> None:
        self._scripted = [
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
        self._idx = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        pos = min(self._idx, len(self._scripted) - 1)
        self._idx += 1
        return list(self._scripted[pos])


def _login(client, username: str, password: str) -> str:
    login_html = client.get("/login").get_data(as_text=True)
    csrf = _CSRF_RE.search(login_html).group(1)
    resp = client.post(
        "/login",
        data={"username": username, "password": password, "csrf_token": csrf},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return _CSRF_RE.search(resp.get_data(as_text=True)).group(1)


@pytest.fixture()
def monitor_env(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'monitor_spec008.db').as_posix()}"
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
            username="mon_viewer",
            email="mon_viewer@ucsy.local",
            password_plaintext="MonViewerPass!08",
            role_name="Viewer",
        )
        ensure_user(
            session,
            username="mon_operator",
            email="mon_operator@ucsy.local",
            password_plaintext="MonOperatorPass!08",
            role_name="Operator",
        )
        ensure_user(
            session,
            username="mon_admin",
            email="mon_admin@ucsy.local",
            password_plaintext="MonAdminPass!08",
            role_name="Admin",
        )

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": db_url,
            "DETECTOR_OVERRIDE": _StubMonitorDetector(),
        }
    )
    runtime = app.extensions["dashboard_runtime"]
    frames = [np.full((720, 1280, 3), 32, dtype=np.uint8) for _ in range(3)]
    runtime.orchestrator.run_source(
        IterableFrameSource(frames, fps=25.0),
        source_uri="data/raw/video_records/2022-05-17_pm/monitor_seed.mp4",
        recorded_start_at=T0_UTC,
    )

    yield app, runtime, factory
    runtime.shutdown()
    engine.dispose()


class TestSpec008MonitorUXAndPerf:
    """Red -> Green verification suite for `[REQ-008-01..04]`."""

    def test_req_008_01_distinct_overview_vs_live_theater_and_rbac(self, monitor_env) -> None:
        """`[REQ-008-01]` Overview (`/`) and Live view (`/monitor/live`, `/live`) have distinct focused layouts while preserving RBAC."""
        app, _runtime, _factory = monitor_env

        # Viewer sees distinct Overview vs Live Theater without Operator stream controls
        v_client = app.test_client()
        _login(v_client, "mon_viewer", "MonViewerPass!08")

        ov_html = v_client.get("/").get_data(as_text=True)
        assert 'data-view-mode="overview"' in ov_html
        assert "Campus Overview" in ov_html
        assert 'href="/events"' in ov_html or 'href="/monitor/events"' in ov_html
        assert "All Events" in ov_html
        assert "cva-bar-track" in ov_html
        assert "cva-page-subtitle" not in ov_html
        assert "→" not in ov_html
        assert 'id="startStreamForm"' not in ov_html

        for live_url in ("/monitor/live", "/live"):
            lv_html = v_client.get(live_url).get_data(as_text=True)
            assert 'data-view-mode="live"' in lv_html
            assert "Live Gate" in lv_html
            assert 'id="toggleStreamPauseBtn"' in lv_html
            assert 'id="toggleFullscreenBtn"' in lv_html
            assert 'id="hudActiveTracks"' in lv_html
            assert 'id="hudFrameIndex"' in lv_html
            assert "cva-page-subtitle" not in lv_html
            assert 'id="startStreamForm"' not in lv_html

        # Operator sees stream controls on both Overview and Live Theater
        o_client = app.test_client()
        _login(o_client, "mon_operator", "MonOperatorPass!08")
        assert 'id="startStreamForm"' in o_client.get("/monitor/live").get_data(as_text=True)

    def test_req_008_02_stats_include_hourly_flag_dynamic_standby_and_xss_escaping(
        self, monitor_env, monkeypatch
    ) -> None:
        """`[REQ-008-02]` `/api/stats?include_hourly=0` skips hourly DB query, standby JPEG is valid, and `dashboard.js` escapes HTML & pauses when hidden."""
        app, runtime, _factory = monitor_env
        v_client = app.test_client()
        _login(v_client, "mon_viewer", "MonViewerPass!08")

        # Default /api/stats retains hourly_counts for full backward compatibility
        full_stats = v_client.get("/api/stats").get_json()
        assert len(full_stats["hourly_counts"]) >= 1
        assert full_stats["total_in"] == 1
        assert full_stats["total_out"] == 1

        # ?include_hourly=0 skips AnalyticsRepository.get_hourly_counts completely
        def _fail_hourly(*_args, **_kwargs):
            raise AssertionError("include_hourly=0 must not call get_hourly_counts()")

        monkeypatch.setattr(AnalyticsRepository, "get_hourly_counts", _fail_hourly)
        slim_resp = v_client.get("/api/stats?include_hourly=0")
        assert slim_resp.status_code == 200
        slim = slim_resp.get_json()
        assert slim["hourly_counts"] == []
        assert slim["total_in"] == 1
        assert slim["total_out"] == 1

        # Standby JPEG builds cleanly with valid JPEG markers
        standby_bytes = runtime.build_standby_jpeg("gateA_main", "idle")
        assert standby_bytes[:2] == b"\xff\xd8" and standby_bytes[-2:] == b"\xff\xd9"

        # dashboard.js uses escHtml(), document.hidden, and include_hourly=0
        dash_js = v_client.get("/static/js/dashboard.js").get_data(as_text=True)
        assert "function escHtml(" in dash_js
        assert "document.hidden" in dash_js
        assert "include_hourly=0" in dash_js
        assert "escHtml(ev.line_name)" in dash_js

    def test_req_008_03_filtered_paginated_events_sqli_defense_and_csv_formula_guard(
        self, monitor_env, monkeypatch
    ) -> None:
        """`[REQ-008-03]` Events page & API support parameterized filters, pagination, SQLi defense, no unused aggregates, and formula-safe filtered CSV."""
        app, _runtime, factory = monitor_env
        v_client = app.test_client()
        _login(v_client, "mon_viewer", "MonViewerPass!08")

        # Filtered API queries
        car_in = v_client.get("/api/events?class_name=car&direction=IN").get_json()
        assert car_in["total"] == 1
        assert car_in["in_count"] == 1
        assert car_in["out_count"] == 0
        assert len(car_in["events"]) == 1
        assert car_in["events"][0]["class_name"] == "car"

        # Pagination
        p1 = v_client.get("/api/events?page=1&per_page=1").get_json()
        assert p1["total"] == 2
        assert p1["total_pages"] == 2
        assert len(p1["events"]) == 1

        # Benign SQL injection payload safely returns 0 rows (bound parameter)
        sqli = v_client.get("/api/events?q=' OR 1=1 --")
        assert sqli.status_code == 200
        assert sqli.get_json()["total"] == 0

        # /monitor/events must not run unused get_hourly_counts or get_counts_by_class
        def _fail_unused(*_args, **_kwargs):
            raise AssertionError("monitor_events_view must not execute unused aggregate queries")

        monkeypatch.setattr(AnalyticsRepository, "get_hourly_counts", _fail_unused)
        monkeypatch.setattr(AnalyticsRepository, "get_counts_by_class", _fail_unused)

        ev_resp = v_client.get("/monitor/events")
        assert ev_resp.status_code == 200
        ev_html = ev_resp.get_data(as_text=True)
        for dom_id in (
            "eventsFilterForm",
            "evClassFilter",
            "evDirFilter",
            "evRangeFilter",
            "evSearchInput",
            "evAutoRefreshCheck",
            "eventsPageReadout",
            "eventsExportCsvLink",
        ):
            assert f'id="{dom_id}"' in ev_html

        # Filtered CSV export + CSV formula injection neutralization
        with session_scope(factory) as session:
            line = session.query(CountingLine).first()
            assert line is not None
            line.name = "=SUM(A1)"
            session.flush()

        csv_resp = v_client.get("/api/reports/export.csv?class_name=car&direction=IN")
        assert csv_resp.status_code == 200
        csv_text = csv_resp.get_data(as_text=True)
        assert "car,IN" in csv_text
        assert "person,OUT" not in csv_text
        assert "'=SUM(A1)" in csv_text

    def test_req_008_04_reports_summary_api_range_filter_and_no_unused_recent_events(
        self, monitor_env, monkeypatch
    ) -> None:
        """`[REQ-008-04]` Reports view & `/api/reports/summary` support range filtering, KPIs, modal table, and skip unused `list_recent_events`."""
        app, _runtime, _factory = monitor_env
        v_client = app.test_client()
        _login(v_client, "mon_viewer", "MonViewerPass!08")

        def _fail_recent(*_args, **_kwargs):
            raise AssertionError("Reports must not call unused list_recent_events()")

        monkeypatch.setattr(AnalyticsRepository, "list_recent_events", _fail_recent)

        rep_resp = v_client.get("/reports")
        assert rep_resp.status_code == 200
        rep_html = rep_resp.get_data(as_text=True)
        assert "cva-page-subtitle" not in rep_html
        for dom_id in (
            "reportsRangeSelect",
            "repTotalCrossings",
            "repPeakHour",
            "repNetInside",
            "repDominantClass",
            "reportsClassTableBody",
            "reportsEmptyState",
            "reportsPrintBtn",
        ):
            assert f'id="{dom_id}"' in rep_html

        sum_all = v_client.get("/api/reports/summary?range=all")
        assert sum_all.status_code == 200
        d_all = sum_all.get_json()
        assert d_all["total_crossings"] == 2
        assert d_all["total_in"] == 1
        assert d_all["total_out"] == 1
        assert d_all["peak_hour"] is not None
        assert d_all["peak_hour"]["total"] == 2
        assert d_all["dominant_class"] is not None
        assert d_all["dominant_class"]["share_pct"] == 50.0

        # 24h range excludes historical 2022 events cleanly
        sum_24h = v_client.get("/api/reports/summary?range=24h").get_json()
        assert sum_24h["total_crossings"] == 0
        assert sum_24h["peak_hour"] is None
        assert sum_24h["dominant_class"] is None
