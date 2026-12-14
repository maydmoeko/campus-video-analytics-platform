"""TDD integration tests for SPEC-017 Wave 1 (`[REQ-017-01]` – `[REQ-017-04]`).

Covers:
  * `[REQ-017-01]`: Training epoch curves `chartColors` scope fix, `list` SVG icon, single selected
    frozen dataset option, non-flickering log polling with error backoff, no forced page reload.
  * `[REQ-017-02]`: Annotator queue split (`train`/`val`/`test`/`buffer`) and provenance
    (`human`/`bulk_accepted`/`auto`) badges + filter chips + refresh after Build Splits.
  * `[REQ-017-03]`: Count-Event CSV Import UI in `/annotate` wired to `/api/annotate/count-events/import`
    with atomic 400 validation and per-clip class/direction summary.
  * `[REQ-017-04]`: Annotator Undo/Redo, zoom/pan controls, dynamic cursors, post-draw class-switch
    safety, unsaved-edit confirmation + `beforeunload`, and image-load staleness + `onerror` handling.
"""

from __future__ import annotations

from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
import re
import shutil

import cv2
import numpy as np
import pytest
from sqlalchemy import text

from tests.conftest import extract_csrf_token
from video_analytics.dashboard import create_app
from video_analytics.dashboard.auth import ensure_user
from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL, Dataset
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _StrictA11yParser(HTMLParser):
    """Verify single `<h1>`, labeled form controls, and accessible button names."""

    def __init__(self) -> None:
        super().__init__()
        self.h1_count = 0
        self.labels_for: set[str] = set()
        self.controls: list[tuple[str, dict[str, str]]] = []
        self.buttons: list[tuple[dict[str, str], str]] = []
        self._in_btn = False
        self._btn_attrs: dict[str, str] = {}
        self._btn_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t == "h1":
            self.h1_count += 1
        elif t == "label" and amap.get("for"):
            self.labels_for.add(amap["for"])
        elif t in {"input", "select", "textarea"}:
            self.controls.append((t, amap))
        elif t == "button":
            self._in_btn = True
            self._btn_attrs = amap
            self._btn_chunks = []

    def handle_data(self, data: str) -> None:
        if self._in_btn:
            self._btn_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "button" and self._in_btn:
            self.buttons.append((self._btn_attrs, " ".join("".join(self._btn_chunks).split())))
            self._in_btn = False


def _assert_page_a11y_clean(html: str, route: str) -> None:
    for bad in ("🌙", "☀", "⚡", "→"):
        assert bad not in html, f"Disallowed character {bad!r} found in {route}"
    parser = _StrictA11yParser()
    parser.feed(html)
    assert parser.h1_count == 1, f"{route} has {parser.h1_count} <h1> elements"
    for tag, attrs in parser.controls:
        if attrs.get("type", "").lower() == "hidden":
            continue
        cid = attrs.get("id", "")
        has_label = bool(cid and cid in parser.labels_for)
        has_aria = bool(attrs.get("aria-label") or attrs.get("aria-labelledby"))
        assert has_label or has_aria, f"Unlabeled <{tag}> in {route}: {attrs}"
    for attrs, text_content in parser.buttons:
        has_aria = bool(attrs.get("aria-label") or attrs.get("aria-labelledby"))
        is_descriptive = bool(text_content) and text_content not in {"0", "+", "-", "×"}
        assert has_aria or is_descriptive, f"Inaccessible button in {route}: attrs={attrs}, text={text_content!r}"


def _write_synthetic_clip(dst: Path, *, fps: float = 15.0, frames: int = 12) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (320, 180))
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((180, 320, 3), 75, dtype=np.uint8)
            cv2.rectangle(img, (20 + i * 8, 60), (70 + i * 8, 130), (40, 180, 220), -1)
            writer.write(img)
    finally:
        writer.release()


def _login_admin(client) -> str:
    page = client.get("/login")
    assert page.status_code == 200
    csrf = extract_csrf_token(page.get_data(as_text=True))
    resp = client.post(
        "/login",
        data={
            "username": "ux_admin",
            "password": "SyntheticUxAdmin!2026",
            "csrf_token": csrf,
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return extract_csrf_token(resp.get_data(as_text=True))


@pytest.fixture()
def wave1_app(tmp_path: Path):
    ws = tmp_path / "ws"
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    (ws / "data" / "datasets" / "campus6" / "images").mkdir(parents=True, exist_ok=True)
    (ws / "data" / "datasets" / "campus6" / "labels").mkdir(parents=True, exist_ok=True)
    (ws / "data" / "datasets" / "campus6" / "splits").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")
    (ws / "models" / "weights").mkdir(parents=True, exist_ok=True)
    (ws / "models" / "weights" / "yolov8s.pt").write_bytes(b"synthetic-weights")

    clip_rel = "data/datasets/video_records/2026-12-14_am/gateA_clip01.mp4"
    _write_synthetic_clip(ws / clip_rel, fps=10.0, frames=20)

    db_url = f"sqlite:///{(tmp_path / 'wave1.db').as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
    factory = build_session_factory(engine)

    with session_scope(factory) as session:
        seed_seminar2_defaults(session, repo_root=ws)
        ensure_user(
            session,
            username="ux_admin",
            email="ux_admin@ucsy.local",
            password_plaintext="SyntheticUxAdmin!2026",
            role_name="Admin",
        )
        # Seed two frozen datasets to verify single selected option in /training
        session.add(
            Dataset(
                name="campus6_v1",
                version="v1.0",
                data_yaml_path="data/datasets/campus6/data.yaml",
                status="frozen",
                manifest_sha256="a" * 64,
            )
        )
        session.add(
            Dataset(
                name="campus6_v2",
                version="v2.0",
                data_yaml_path="data/datasets/campus6/data.yaml",
                status="frozen",
                manifest_sha256="b" * 64,
            )
        )

    app = create_app(
        {
            "TESTING": True,
            "UI_PROFILE": "seminar2",
            "DATABASE_URL": db_url,
            "REPO_ROOT": str(ws),
        }
    )
    try:
        yield app, ws, clip_rel
    finally:
        app.extensions["service_container"].shutdown()
        engine.dispose()


class TestSpec017Wave1:
    """TDD verification for SPEC-017 Wave 1 (`[REQ-017-01]` – `[REQ-017-04]`)."""

    def test_req_017_01_training_curves_scope_list_icon_single_selected_and_polling(
        self, wave1_app
    ) -> None:
        """`[REQ-017-01]` Fix P0 Training chartColors crash, list icon, single selected frozen option, and non-flickering polling."""
        app, _ws, _clip = wave1_app
        client = app.test_client()
        _login_admin(client)

        train_html = client.get("/training").get_data(as_text=True)
        _assert_page_a11y_clean(train_html, "/training")

        # 1. `list` icon must render real list lines, never the fallback <circle cx="12" cy="12" r="8"/>
        log_header_match = re.search(
            r'id="trainingLogCard".*?id="trainingLogTitle"', train_html, re.DOTALL
        )
        assert log_header_match is not None
        assert '<circle cx="12" cy="12" r="8"/>' not in log_header_match.group(0)

        # 2. Only ONE <option ... selected> inside #trainDatasetSelect even with 2 frozen datasets
        ds_select_match = re.search(
            r'<select[^>]*id="trainDatasetSelect"[^>]*>(.*?)</select>',
            train_html,
            re.DOTALL,
        )
        assert ds_select_match is not None
        selected_options = re.findall(r"<option\b[^>]*\bselected\b", ds_select_match.group(1))
        assert len(selected_options) == 1, f"Expected 1 selected dataset option, got {len(selected_options)}"

        # 3. dashboard.js must hoist chartColors() outside initReportsCharts() so loadJobCurves() never throws ReferenceError
        dash_js = client.get("/static/js/dashboard.js").get_data(as_text=True)
        idx_chart_colors = dash_js.index("function chartColors()")
        idx_init_reports = dash_js.index("function initReportsCharts()")
        assert idx_chart_colors < idx_init_reports, (
            "chartColors() must be defined in shared IIFE scope before initReportsCharts()"
        )

        # 4. Non-flickering log refresh + backoff polling + no forced reload in pollJobs
        poll_block = dash_js[dash_js.index("function startTrainingJobPolling()"):dash_js.index("const initTrainBadge")]
        assert "window.location.reload()" not in poll_block
        assert "if (!resp.ok) return;" not in poll_block
        assert "loadJobLogs(activeLogJobId, { silent: true })" in poll_block

    def test_req_017_02_annotator_split_and_provenance_queue_filters(self, wave1_app) -> None:
        """`[REQ-017-02]` Annotator renders split & provenance badges and M1 review filter chips."""
        app, _ws, _clip = wave1_app
        client = app.test_client()
        _login_admin(client)

        ann_html = client.get("/annotate").get_data(as_text=True)
        _assert_page_a11y_clean(ann_html, "/annotate")

        for expected in (
            'id="activeFrameSplitBadge"',
            'data-frame-filter="needs_review"',
            'data-frame-filter="val_test"',
            'data-frame-filter="auto"',
            'data-frame-filter="bulk_accepted"',
            'id="filterCountNeedsReview"',
            'id="filterCountValTest"',
        ):
            assert expected in ann_html, f"Missing {expected} in annotate.html"

        ann_js = client.get("/static/js/annotator.js").get_data(as_text=True)
        assert 'currentFilter === "needs_review"' in ann_js
        assert 'currentFilter === "val_test"' in ann_js
        assert 'currentFilter === "bulk_accepted"' in ann_js
        assert 'currentFilter === "auto"' in ann_js
        assert "fr.split" in ann_js
        # Build Splits must refreshFrames() so split badges sync immediately
        fin_block = ann_js[ann_js.index('"/api/annotate/finalize"'):ann_js.index('const createTaskForm')]
        assert "await refreshFrames()" in fin_block

    def test_req_017_03_count_event_csv_import_ui_and_atomic_endpoint(self, wave1_app) -> None:
        """`[REQ-017-03]` Count-Event CSV import UI renders in /annotate and integrates with atomic backend import."""
        app, _ws, clip_rel = wave1_app
        client = app.test_client()
        csrf = _login_admin(client)

        ann_html = client.get("/annotate").get_data(as_text=True)
        _assert_page_a11y_clean(ann_html, "/annotate")

        for expected in (
            'id="countEventsDetails"',
            'id="countEventImportForm"',
            'id="countEventClipSelect"',
            'id="countEventFileInput"',
            'id="countEventImportBtn"',
            "clip_id,t_sec,line_id,class,direction",
        ):
            assert expected in ann_html, f"Missing Count-Event import UI element: {expected}"

        ann_js = client.get("/static/js/annotator.js").get_data(as_text=True)
        assert '"/api/annotate/count-events/import"' in ann_js
        assert "countEventImportForm" in ann_js
        assert "class_direction_counts" in ann_js or "class_counts" in ann_js

        # Sample frames first so clip_id + clip_duration_s exist, then verify atomic valid/invalid CSV import
        ext_resp = client.post(
            "/api/annotate/extract",
            json={"video_path": clip_rel, "sample_fps": 2.0, "condition": "day"},
            headers={"X-CSRF-Token": csrf},
        )
        assert ext_resp.status_code == 200
        frames_resp = client.get("/api/annotate/frames")
        assert frames_resp.status_code == 200
        clip_id = frames_resp.get_json()["frames"][0]["clip_id"]
        assert clip_id

        # Invalid CSV must fail atomically with 400
        bad_csv = b"clip_id,t_sec,line_id,class,direction\n" + f"{clip_id},0.5,1,person,SIDEWAYS\n".encode()
        bad_resp = client.post(
            "/api/annotate/count-events/import",
            data={"clip_id": clip_id, "file": (BytesIO(bad_csv), "bad.csv")},
            headers={"X-CSRF-Token": csrf},
            content_type="multipart/form-data",
        )
        assert bad_resp.status_code == 400

        # Valid CSV imports cleanly with 200 and appears in GET /api/annotate/count-events
        good_csv = (
            b"clip_id,t_sec,line_id,class,direction\n"
            + f"{clip_id},0.5,1,person,IN\n".encode()
            + f"{clip_id},1.0,1,car,OUT\n".encode()
        )
        good_resp = client.post(
            "/api/annotate/count-events/import",
            data={"clip_id": clip_id, "file": (BytesIO(good_csv), "events.csv")},
            headers={"X-CSRF-Token": csrf},
            content_type="multipart/form-data",
        )
        assert good_resp.status_code == 200
        summary_resp = client.get("/api/annotate/count-events")
        assert summary_resp.status_code == 200
        events = summary_resp.get_json()["events"]
        assert len(events) == 1
        assert events[0]["clip_id"] == clip_id
        assert events[0]["event_count"] == 2

    def test_req_017_04_annotator_undo_redo_zoom_guards_and_class_safety(self, wave1_app) -> None:
        """`[REQ-017-04]` Annotator provides Undo/Redo, zoom/pan, dynamic cursors, safe class switching, dirty guard, and image staleness checks."""
        app, _ws, _clip = wave1_app
        client = app.test_client()
        _login_admin(client)

        ann_html = client.get("/annotate").get_data(as_text=True)
        for expected in (
            'id="undoBoxBtn"',
            'id="redoBoxBtn"',
            'id="zoomOutCanvasBtn"',
            'id="zoomResetCanvasBtn"',
            'id="zoomInCanvasBtn"',
        ):
            assert expected in ann_html, f"Missing canvas ergonomics control: {expected}"

        ann_js = client.get("/static/js/annotator.js").get_data(as_text=True)
        # Undo / Redo + shortcuts
        assert "undoStack" in ann_js and "redoStack" in ann_js
        assert "pushUndoSnapshot" in ann_js
        # Post-draw class reassignment bug fixed: drawing new box clears selectedBoxIdx
        finish_block = ann_js[ann_js.index("function finishPointerDrag"):ann_js.index("canvas.addEventListener(\"pointerup\"")]
        assert "selectedBoxIdx = -1" in finish_block
        assert "selectedBoxIdx = draftBoxes.length - 1" not in finish_block
        # Dynamic resize/move hover cursors
        assert "nwse-resize" in ann_js and "nesw-resize" in ann_js
        # Zoom / pan state
        assert "zoomLevel" in ann_js and "panX" in ann_js
        # Unsaved-edit beforeunload + frame switch guard
        assert "beforeunload" in ann_js
        assert "confirmDiscardDirty" in ann_js
        # Image-load staleness token + onerror fallback
        assert "imageLoadToken" in ann_js
        assert "img.onerror" in ann_js
