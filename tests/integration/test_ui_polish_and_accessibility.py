"""Phase 3 Offline UI Resiliency, Accessibility, Clean Accent & Seminar 2 Sidebar tests (`[REQ-UI-01..04]`)."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import sys

import pytest
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from seed_db import seed_seminar2_defaults  # noqa: E402
from video_analytics.dashboard import create_app  # noqa: E402
from video_analytics.dashboard.auth import ensure_user  # noqa: E402
from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)

_CSRF_RE = re.compile(r'<meta\s+name="csrf-token"\s+content="([^"]+)"')
_SIDEBAR_BLOCK_RE = re.compile(r'<aside\s+id="cvaSidebar"[^>]*>(.*?)</aside>', re.DOTALL)


class _DomA11yParser(HTMLParser):
    """Lightweight HTML parser auditing form labels, button accessible names, and `<h1>` count."""

    def __init__(self) -> None:
        super().__init__()
        self.labels_for: set[str] = set()
        self.controls: list[tuple[str, dict[str, str]]] = []
        self.buttons: list[tuple[dict[str, str], str]] = []
        self._in_button = False
        self._cur_btn_attrs: dict[str, str] = {}
        self._cur_btn_chunks: list[str] = []
        self.h1_count = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t == "label" and attr_map.get("for"):
            self.labels_for.add(attr_map["for"])
        if t in {"input", "select", "textarea"}:
            self.controls.append((t, attr_map))
        if t == "button":
            self._in_button = True
            self._cur_btn_attrs = attr_map
            self._cur_btn_chunks = []
        if t == "h1":
            self.h1_count += 1

    def handle_data(self, data: str) -> None:
        if self._in_button:
            self._cur_btn_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "button" and self._in_button:
            text_content = " ".join("".join(self._cur_btn_chunks).split())
            self.buttons.append((self._cur_btn_attrs, text_content))
            self._in_button = False


def _login_admin(client, csrf_page_html: str | None = None) -> None:
    if csrf_page_html is None:
        csrf_page_html = client.get("/login").get_data(as_text=True)
    m = _CSRF_RE.search(csrf_page_html)
    assert m is not None
    resp = client.post(
        "/login",
        data={
            "username": "ui_admin",
            "password": "UiAdminPass!99",
            "csrf_token": m.group(1),
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200


@pytest.fixture()
def ui_app(tmp_path: Path):
    ws = tmp_path / "ws"
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    (ws / "data" / "datasets" / "campus6").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")
    db_url = f"sqlite:///{(tmp_path / 'ui_p3.db').as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
    factory = build_session_factory(engine)
    with session_scope(factory) as session:
        seed_seminar2_defaults(
            session,
            model_config_path=ws / "configs" / "model.yaml",
            tracking_config_path=ws / "configs" / "tracking.yaml",
            counting_lines_config_path=ws / "configs" / "counting_lines.yaml",
        )
        ensure_user(
            session,
            username="ui_admin",
            email="ui_admin@ucsy.edu.mm",
            password_plaintext="UiAdminPass!99",
            role_name="Admin",
        )
        ensure_user(
            session,
            username="ui_viewer",
            email="ui_viewer@ucsy.edu.mm",
            password_plaintext="UiViewerPass!99",
            role_name="Viewer",
        )

    app = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
    yield app
    app.extensions["dashboard_runtime"].shutdown()
    engine.dispose()


_ADMIN_PAGES = (
    "/",
    "/monitor/live",
    "/monitor/events",
    "/reports",
    "/data/sessions",
    "/vault",
    "/dataset",
    "/annotate",
    "/training",
    "/models/evaluation",
    "/models/registry",
    "/pipeline/runs",
    "/pipeline/lines",
    "/pipeline/sources",
    "/experiments",
    "/admin/users",
    "/admin/health",
    "/settings",
)


class TestPhase3OfflineUIAndSeminarSidebar:
    def test_req_ui_01_zero_cdn_calls_and_vendored_assets_served(self, ui_app) -> None:
        """`[REQ-UI-01]` Eliminate external `cdn.jsdelivr.net` calls and serve vendored Bootstrap/Chart.js locally."""
        client = ui_app.test_client()
        login_html = client.get("/login").get_data(as_text=True)
        assert "cdn.jsdelivr.net" not in login_html
        assert "/static/vendor/bootstrap.min.css" in login_html

        _login_admin(client, login_html)
        for route in _ADMIN_PAGES:
            resp = client.get(route)
            assert resp.status_code == 200, f"Route {route} failed: {resp.status_code}"
            html = resp.get_data(as_text=True)
            assert "cdn.jsdelivr.net" not in html, f"External CDN left in {route}"

        for asset in (
            "/static/vendor/bootstrap.min.css",
            "/static/vendor/bootstrap.bundle.min.js",
            "/static/vendor/chart.umd.min.js",
        ):
            a_resp = client.get(asset)
            assert a_resp.status_code == 200, f"Missing vendored static asset {asset}"
            assert len(a_resp.data) > 20_000

    def test_req_ui_02_every_form_control_and_button_is_labeled_with_single_h1(self, ui_app) -> None:
        """`[REQ-UI-02]` Every visible input/select and icon button has an accessible name and single `<h1>` per page."""
        client = ui_app.test_client()
        _login_admin(client)

        for route in ("/login",) + _ADMIN_PAGES:
            if route == "/login":
                anon = ui_app.test_client()
                html = anon.get("/login").get_data(as_text=True)
            else:
                html = client.get(route).get_data(as_text=True)
            parser = _DomA11yParser()
            parser.feed(html)
            assert parser.h1_count == 1, f"{route} has {parser.h1_count} <h1> elements (expected 1)"

            for tag, attrs in parser.controls:
                if attrs.get("type", "").lower() == "hidden":
                    continue
                cid = attrs.get("id", "")
                has_label = bool(cid and cid in parser.labels_for)
                has_aria = bool(attrs.get("aria-label") or attrs.get("aria-labelledby"))
                assert has_label or has_aria, f"Unlabeled <{tag}> in {route}: {attrs}"

            for btn_attrs, text_content in parser.buttons:
                has_aria = bool(btn_attrs.get("aria-label") or btn_attrs.get("aria-labelledby"))
                is_descriptive = bool(text_content) and text_content not in {"0", "+", "×"}
                assert has_aria or is_descriptive, f"Inaccessible button in {route}: attrs={btn_attrs}, text={text_content!r}"

    def test_req_ui_03_no_emojis_no_arrows_flat_accent_canvas_css_and_mobile_toggle(self, ui_app) -> None:
        """`[REQ-UI-03]` Remove emojis/arrows, fix `#annotationPreviewCanvas` CSS, demote `Annotation Studio` CTA, and add mobile nav toggle."""
        client = ui_app.test_client()
        login_html = client.get("/login").get_data(as_text=True)
        for bad in ("🌙", "☀", "⚡", "Sign In →"):
            assert bad not in login_html

        _login_admin(client, login_html)
        live_html = client.get("/").get_data(as_text=True)
        for bad in ("🌙", "☀", "⚡", "→"):
            assert bad not in live_html
        assert 'id="sidebarToggleBtn"' in live_html
        # Annotation Studio button in header must NOT steal primary dark CTA styling from Stream
        assert 'class="cva-btn-charcoal" title="Annotation Studio"' not in live_html
        assert 'title="Annotation Studio"' in live_html

        ann_html = client.get("/annotate").get_data(as_text=True)
        assert "Auto-Label (COCO)" in ann_html
        assert "Batch Auto-Label" in ann_html
        assert "Build Splits" in ann_html
        assert "Stride ×" in ann_html

        css = client.get("/static/css/theme.css").get_data(as_text=True)
        assert "#annotationPreviewCanvas" in css
        assert ".cva-sidebar.open" in css

        dash_js = client.get("/static/js/dashboard.js").get_data(as_text=True)
        for bad in ("🌙", "☀", "⚡"):
            assert bad not in dash_js
        assert "sidebarToggleBtn" in dash_js

    def test_req_ui_04_full_6group_sidebar_always_visible_without_toggle_buttons(self, ui_app) -> None:
        """`[REQ-UI-04]` Show the full 6-group sidebar directly for Admin with zero toggle buttons while preserving Viewer RBAC."""
        client = ui_app.test_client()
        _login_admin(client)

        home_html = client.get("/").get_data(as_text=True)
        sidebar = _SIDEBAR_BLOCK_RE.search(home_html).group(1)
        assert "Show all studios" not in sidebar
        assert "Compact sidebar" not in sidebar
        assert "studios=all" not in sidebar
        assert "studios=compact" not in sidebar
        for expected in (
            "Live view",
            "Events",
            "Reports",
            "Data Vault",
            "Annotation",
            "Training",
            "Runs",
            "Counting lines",
            "Sources",
            "E1–E4 Benchmarks",
            "Users and roles",
            "System health",
        ):
            assert expected in sidebar

        # Every studio route remains 200 OK for Admin
        for studio_url in ("/vault", "/dataset", "/annotate", "/training", "/models/evaluation", "/models/registry", "/pipeline/sources", "/settings"):
            assert client.get(studio_url).status_code == 200

        # Viewer still sees only Monitor links (strict RBAC preserved)
        v_client = ui_app.test_client()
        v_csrf = _CSRF_RE.search(v_client.get("/login").get_data(as_text=True)).group(1)
        assert v_client.post(
            "/login",
            data={"username": "ui_viewer", "password": "UiViewerPass!99", "csrf_token": v_csrf},
            follow_redirects=True,
        ).status_code == 200
        v_sidebar = _SIDEBAR_BLOCK_RE.search(v_client.get("/").get_data(as_text=True)).group(1)
        assert "Live view" in v_sidebar
        assert "Data Vault" not in v_sidebar
        assert "Show all studios" not in v_sidebar

    def test_req_rca_07_pipeline_views_return_200_when_pipeline_runs_populated(self, ui_app) -> None:
        """`[REQ-RCA-07]` Prevent HTTP 500 AttributeError on /pipeline/runs, /pipeline/lines, /pipeline/sources when PipelineRun rows exist."""
        from datetime import datetime, timezone
        from video_analytics.storage.models import Camera, ModelVersion, PipelineRun

        runtime = ui_app.extensions["dashboard_runtime"]
        with session_scope(runtime.session_factory) as session:
            cam = session.query(Camera).first()
            det = session.query(ModelVersion).filter_by(kind="detector").first()
            assert cam is not None and det is not None
            run = PipelineRun(
                camera_id=int(cam.camera_id),
                detector_model_id=int(det.model_id),
                source_uri="data/raw/video_records/sample_clip.mp4",
                recorded_start_at=datetime.now(timezone.utc),
                status="completed",
                finished_at=datetime.now(timezone.utc),
                params={"frames_processed": 245, "avg_fps": 28.4},
            )
            session.add(run)
            legacy_run = PipelineRun(
                camera_id=int(cam.camera_id),
                detector_model_id=int(det.model_id),
                source_uri="data/raw/video_records/running_clip.mp4",
                recorded_start_at=datetime.now(timezone.utc),
                status="running",
                finished_at=None,
                params=None,
            )
            session.add(legacy_run)

        client = ui_app.test_client()
        _login_admin(client)

        for route in ("/pipeline/runs", "/pipeline/lines", "/pipeline/sources"):
            resp = client.get(route)
            assert resp.status_code == 200, f"Route {route} returned {resp.status_code}"

        runs_html = client.get("/pipeline/runs").get_data(as_text=True)
        assert "245" in runs_html
        assert "28.4" in runs_html
        assert "data/raw/video_records/sample_clip.mp4" in runs_html
        assert "data/raw/video_records/running_clip.mp4" in runs_html

        api_resp = client.get("/api/pipeline/runs")
        assert api_resp.status_code == 200
        api_runs = api_resp.get_json()["runs"]
        assert len(api_runs) >= 2
        completed_row = next(
            r for r in api_runs if r["source_uri"] == "data/raw/video_records/sample_clip.mp4"
        )
        assert completed_row["frames_processed"] == 245
        assert completed_row["avg_fps"] == 28.4
        assert completed_row["finished_at"] is not None
        assert completed_row["ended_at"] == completed_row["finished_at"]
        running_row = next(
            r for r in api_runs if r["source_uri"] == "data/raw/video_records/running_clip.mp4"
        )
        assert running_row["frames_processed"] is None
        assert running_row["avg_fps"] is None
        assert running_row["finished_at"] is None

    def test_req_ui_05_custom_select_dropdowns_never_cover_inputs(self, ui_app) -> None:
        """`[REQ-UI-05]` Every screen's `<select>` uses `.form-select` enhanced by a floating non-overlapping dropdown."""
        client = ui_app.test_client()
        _login_admin(client)

        select_count = 0
        for route in _ADMIN_PAGES:
            html = client.get(route).get_data(as_text=True)
            parser = _DomA11yParser()
            parser.feed(html)
            for tag, attrs in parser.controls:
                if tag != "select":
                    continue
                select_count += 1
                classes = set((attrs.get("class") or "").split())
                assert "form-select" in classes, (
                    f"<select> in {route} missing 'form-select' class required for global dropdown enhancement: {attrs}"
                )
        assert select_count >= 20, f"Expected >=20 <select> controls across screens, found {select_count}"

        css = client.get("/static/css/theme.css").get_data(as_text=True)
        for token in (
            ".cva-select",
            ".cva-select-native",
            ".cva-select-trigger",
            ".cva-select-menu",
            ".cva-select-option",
            "position: fixed",
        ):
            assert token in css, f"Missing custom select style token {token!r} in theme.css"

        dash_js = client.get("/static/js/dashboard.js").get_data(as_text=True)
        for token in (
            "initCustomSelects",
            "cva-select-trigger",
            "cva-select-menu",
            "cva-select-option",
            'role", "listbox"',
            "rect.bottom +",
            "rect.top -",
        ):
            assert token in dash_js, f"Missing custom select JS implementation token {token!r} in dashboard.js"

