"""Integration tests for M5: 6-Group Sidebar, 3-Role RBAC Matrix & Canvas Retirement (`[REQ-MLC-06]`, `[REQ-RCA-06]`)."""

from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlalchemy import text

from seed_db import seed_seminar2_defaults
from video_analytics.dashboard import create_app
from video_analytics.dashboard.auth import ensure_user
from video_analytics.detection.yolo_detector import Detection
from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_CSRF_META_RE = re.compile(r'<meta\s+name="csrf-token"\s+content="([^"]+)"')
_SIDEBAR_BLOCK_RE = re.compile(r'<aside\s+id="cvaSidebar"[^>]*>(.*?)</aside>', re.DOTALL)


class _StubM5Detector:
    """Deterministic FP32 detector stub for CVAT task prelabeling via HTTP."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        return [
            Detection((0.20 * w, 0.35 * h, 0.45 * w, 0.65 * h), 0.92, 2, "car"),
            Detection((0.62 * w, 0.40 * h, 0.72 * w, 0.68 * h), 0.87, 0, "person"),
        ]


def _extract_csrf(html_text: str) -> str:
    m = _CSRF_META_RE.search(html_text)
    assert m is not None
    return m.group(1)


def _login(client, username: str, password: str) -> str:
    page = client.get("/login")
    assert page.status_code == 200
    csrf = _extract_csrf(page.get_data(as_text=True))
    resp = client.post(
        "/login",
        data={"username": username, "password": password, "csrf_token": csrf},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return _extract_csrf(resp.get_data(as_text=True))


def _write_clip(dst: Path, frames: int = 4) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (640, 360))
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((360, 640, 3), 40 + i * 10, dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()


@pytest.fixture()
def rbac6_env(tmp_path: Path):
    import shutil

    tmp_repo = tmp_path / "workspace"
    shutil.copytree(REPO_ROOT / "configs", tmp_repo / "configs")
    (tmp_repo / "data" / "datasets" / "campus6" / "images").mkdir(parents=True, exist_ok=True)
    (tmp_repo / "data" / "datasets" / "campus6" / "labels").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "README.md", tmp_repo / "data" / "README.md")
    (tmp_repo / "models" / "weights").mkdir(parents=True, exist_ok=True)
    (tmp_repo / "models" / "weights" / "yolov8s.pt").write_bytes(b"fp32-weights")

    clip_rel = "data/raw/video_records/2026-11-15_am/clip01.mp4"
    _write_clip(tmp_repo / clip_rel, frames=4)

    db_file = tmp_path / "m5_rbac6.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
    factory = build_session_factory(engine)

    with session_scope(factory) as session:
        seeded = seed_seminar2_defaults(
            session,
            model_config_path=tmp_repo / "configs" / "model.yaml",
            tracking_config_path=tmp_repo / "configs" / "tracking.yaml",
            counting_lines_config_path=tmp_repo / "configs" / "counting_lines.yaml",
        )
        ensure_user(
            session,
            username="viewer6",
            email="viewer6@ucsy.local",
            password_plaintext="SyntheticViewerPass!06",
            role_name="Viewer",
        )
        ensure_user(
            session,
            username="operator6",
            email="operator6@ucsy.local",
            password_plaintext="SyntheticOperatorPass!06",
            role_name="Operator",
        )
        ensure_user(
            session,
            username="admin6",
            email="admin6@ucsy.local",
            password_plaintext="SyntheticAdminPass!06",
            role_name="Admin",
        )
        repo = AnalyticsRepository(session)
        repo.record_evaluation_run(
            experiment_code="E3",
            detector_model_id=seeded.detector_model_id,
            tracker_model_id=seeded.tracker_model_id,
            clip_ref=clip_rel,
            split_name="test",
            precision=0.91,
            recall=0.88,
            f1_score=0.89,
            map_50=0.87,
            map_50_95=0.58,
            mota=81.5,
            idf1=83.2,
            id_switch_rate=0.45,
            avg_fps=31.0,
            latency_ms=32.2,
            latency_p50_ms=30.0,
            latency_p95_ms=38.0,
            latency_p99_ms=42.0,
            config_hash="e3hash0011",
        )

    stub = _StubM5Detector()
    app = create_app(
        {
            "TESTING": True,
            "SHOW_ALL_STUDIOS": True,
            "DATABASE_URL": db_url,
            "REPO_ROOT": str(tmp_repo),
            "DETECTOR_OVERRIDE": stub,
            "PRE_ANNOTATOR_OVERRIDE": stub,
        }
    )

    yield app, tmp_repo, factory, clip_rel

    app.extensions["dashboard_runtime"].shutdown()
    engine.dispose()


class TestSixGroupSidebarAndRBAC:
    """Verify `[REQ-MLC-06]` 6-group IA + 3-role RBAC + `[REQ-RCA-06]` canvas retirement."""

    def test_req_mlc_06_viewer_operator_admin_six_group_isolation(self, rbac6_env) -> None:
        app, _tmp_repo, _factory, _clip_rel = rbac6_env

        # 1. VIEWER: strictly Monitor ONLY (`Overview`, `Live view`, `Events`, `Reports`)
        v_client = app.test_client()
        v_csrf = _login(v_client, "viewer6", "SyntheticViewerPass!06")
        v_headers = {"X-CSRF-Token": v_csrf}

        for monitor_url in ("/", "/monitor/live", "/monitor/events", "/reports"):
            assert v_client.get(monitor_url).status_code == 200, f"Viewer blocked on {monitor_url}"

        v_sidebar = _SIDEBAR_BLOCK_RE.search(v_client.get("/").get_data(as_text=True)).group(1)
        for label in ("Overview", "Live view", "Events", "Reports"):
            assert label in v_sidebar
        for forbidden_label in ("Videos and frames", "Datasets", "Training", "Pipeline", "Experiments", "Users and roles", "Settings"):
            assert forbidden_label not in v_sidebar

        for blocked_get in (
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
            "/api/dataset/profile",
            "/api/datasets",
            "/api/annotation-tasks",
            "/api/training/jobs",
            "/api/models/versions",
            "/api/experiments",
            "/api/experiments/export.csv",
            "/api/experiments/export.tex",
            "/api/pipeline/runs",
            "/api/admin/health",
        ):
            assert v_client.get(blocked_get).status_code == 403, f"Expected 403 for Viewer on {blocked_get}"

        assert (
            v_client.post("/api/pipeline/start", json={"video_source": "webcam:0"}, headers=v_headers).status_code
            == 403
        )
        assert (
            v_client.post("/api/settings", json={"conf_threshold": 0.3}, headers=v_headers).status_code
            == 403
        )

        # 2. OPERATOR: Monitor + Pipeline + read-only Experiments ONLY (403 on Data/Models/Admin)
        o_client = app.test_client()
        o_csrf = _login(o_client, "operator6", "SyntheticOperatorPass!06")
        o_headers = {"X-CSRF-Token": o_csrf}

        for allowed_get in (
            "/",
            "/monitor/live",
            "/monitor/events",
            "/reports",
            "/pipeline/runs",
            "/pipeline/lines",
            "/pipeline/sources",
            "/experiments",
            "/api/experiments",
            "/api/experiments/export.csv",
            "/api/experiments/export.tex",
            "/api/pipeline/runs",
        ):
            assert o_client.get(allowed_get).status_code == 200, f"Operator blocked on {allowed_get}"

        csv_resp = o_client.get("/api/experiments/export.csv")
        assert "experiment_code" in csv_resp.get_data(as_text=True)
        tex_resp = o_client.get("/api/experiments/export.tex")
        assert r"\toprule" in tex_resp.get_data(as_text=True)

        o_sidebar = _SIDEBAR_BLOCK_RE.search(o_client.get("/").get_data(as_text=True)).group(1)
        assert "Pipeline" in o_sidebar
        assert "Experiments" in o_sidebar
        assert "Data Vault" not in o_sidebar
        assert "Training" not in o_sidebar
        assert "Users and roles" not in o_sidebar

        for op_forbidden in (
            "/data/sessions",
            "/vault",
            "/dataset",
            "/annotate",
            "/training",
            "/models/evaluation",
            "/models/registry",
            "/admin/users",
            "/admin/health",
            "/settings",
            "/api/dataset/profile",
            "/api/datasets",
            "/api/annotation-tasks",
            "/api/training/jobs",
            "/api/models/versions",
            "/api/admin/health",
        ):
            assert o_client.get(op_forbidden).status_code == 403, f"Expected 403 for Operator on {op_forbidden}"

        for op_forbidden_post in (
            ("/api/train", {"scale": "yolov8s", "dry_run": True}),
            ("/api/settings", {"conf_threshold": 0.35}),
            ("/api/datasets", {"name": "campus6", "version": "v2"}),
            ("/api/evaluate/run", {}),
        ):
            resp = o_client.post(op_forbidden_post[0], json=op_forbidden_post[1], headers=o_headers)
            assert resp.status_code == 403, f"Expected 403 for Operator POST {op_forbidden_post[0]}"

        # 3. ADMIN: All 6 sidebar groups + pages accessible
        a_client = app.test_client()
        _login(a_client, "admin6", "SyntheticAdminPass!06")
        a_sidebar = _SIDEBAR_BLOCK_RE.search(a_client.get("/").get_data(as_text=True)).group(1)
        for group_label in ("Monitor", "Data", "Models", "Pipeline", "Experiments", "Admin"):
            assert group_label in a_sidebar

        for admin_page in (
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
            "/settings",
            "/admin/health",
        ):
            assert a_client.get(admin_page).status_code == 200, f"Admin page {admin_page} failed"

    def test_req_rca_06_canvas_retirement_and_cvat_lifecycle_apis(self, rbac6_env) -> None:
        """Interactive annotator box-saving is retired (410) while CVAT task export/import + dataset freeze + training APIs work."""
        app, tmp_repo, factory, clip_rel = rbac6_env
        a_client = app.test_client()
        a_csrf = _login(a_client, "admin6", "SyntheticAdminPass!06")
        headers = {"X-CSRF-Token": a_csrf}

        # 1. Interactive box-save route is retired (410 Gone) & studio page has read-only preview + CVAT workflow
        ann_html = a_client.get("/annotate").get_data(as_text=True)
        assert "CVAT" in ann_html
        assert 'data-readonly="true"' in ann_html
        assert 'id="saveAnnotationBtn"' not in ann_html

        retire_resp = a_client.post(
            "/api/annotate/save",
            json={"image_name": "frame.jpg", "boxes": []},
            headers=headers,
        )
        assert retire_resp.status_code == 410

        # 2. Register VideoSession + Clip via /api/data/sessions
        sess_resp = a_client.post(
            "/api/data/sessions",
            json={
                "session_code": "2026-11-15_am",
                "source_dir": "data/raw/video_records/2026-11-15_am",
                "clip_path": clip_rel,
                "time_block": "morning",
                "condition_tag": "clear",
            },
            headers=headers,
        )
        assert sess_resp.status_code == 201
        sess_data = sess_resp.get_json()
        session_id = int(sess_data["session_id"])
        clip_id = int(sess_data["clip_id"])

        # 3. Create Draft Dataset + Extract Frames + Create AnnotationTask -> Pre-label -> Export ZIP -> Import ZIP
        ds_resp = a_client.post(
            "/api/datasets",
            json={
                "name": "campus6",
                "version": "v_m5_test",
                "data_yaml_path": "data/datasets/campus6/data.yaml",
            },
            headers=headers,
        )
        assert ds_resp.status_code == 201
        dataset_id = int(ds_resp.get_json()["dataset_id"])

        ext_resp = a_client.post(
            "/api/annotate/extract",
            json={
                "video_path": clip_rel,
                "native_fps": 20.0,
                "sample_fps": 10.0,
                "camera_prefix": "gateA",
                "condition": "day",
            },
            headers=headers,
        )
        assert ext_resp.status_code == 200
        images = ext_resp.get_json()["extracted_images"]
        assert len(images) >= 2

        task_resp = a_client.post(
            "/api/annotation-tasks",
            json={
                "session_id": session_id,
                "clip_id": clip_id,
                "dataset_id": dataset_id,
                "split_purpose": "train",
                "cvat_project_name": "campus6_m5",
                "frame_count": len(images),
            },
            headers=headers,
        )
        assert task_resp.status_code == 201
        task_id = int(task_resp.get_json()["task_id"])

        pre_resp = a_client.post(
            f"/api/annotation-tasks/{task_id}/prelabel",
            json={"images": images, "conf_threshold": 0.25},
            headers=headers,
        )
        assert pre_resp.status_code == 200
        assert pre_resp.get_json()["status"] == "prelabeled"

        exp_resp = a_client.get(f"/api/annotation-tasks/{task_id}/export-cvat?images=" + ",".join(images))
        assert exp_resp.status_code == 200
        assert "zip" in exp_resp.content_type

        # Build human-reviewed CVAT YOLO zip and import back through 4 inbound gates
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            zf.writestr("obj.names", "\n".join(["person", "bicycle", "car", "motorcycle", "bus", "truck"]) + "\n")
            zf.writestr(
                f"obj_train_data/{Path(images[0]).stem}.txt",
                "2 0.325 0.500 0.250 0.300\n0 0.670 0.540 0.100 0.280\n",
            )
            zf.writestr(f"obj_train_data/{Path(images[1]).stem}.txt", "")
        zip_buf.seek(0)

        imp_resp = a_client.post(
            f"/api/annotation-tasks/{task_id}/import-cvat",
            data={"file": (zip_buf, "cvat_reviewed.zip")},
            headers=headers,
            content_type="multipart/form-data",
        )
        assert imp_resp.status_code == 200
        imp_json = imp_resp.get_json()
        assert imp_json["labeled_frames"] == 2
        assert imp_json["qa_metrics"]["box_count"] == 2

        # 4. Split + Freeze Dataset -> Trigger Isolated Dry-Run Training -> Query Curves
        split_resp = a_client.post(
            f"/api/datasets/{dataset_id}/split",
            json={
                "assignments": [
                    {"session_id": session_id, "split": "train", "image_count": len(images), "source_type": "cctv"}
                ]
            },
            headers=headers,
        )
        assert split_resp.status_code == 200, f"split failed: {split_resp.get_json()}"

        (tmp_repo / "data" / "datasets" / "campus6" / "data.yaml").write_text(
            "path: .\ntrain: images\nval: images\nnames: ['person','bicycle','car','motorcycle','bus','truck']\n",
            encoding="utf-8",
        )
        freeze_resp = a_client.post(f"/api/datasets/{dataset_id}/freeze", json={}, headers=headers)
        assert freeze_resp.status_code == 200, f"freeze failed: {freeze_resp.get_json()}"
        assert freeze_resp.get_json()["status"] == "frozen"

        train_resp = a_client.post(
            "/api/train",
            json={
                "scale": "yolov8s",
                "dataset_id": dataset_id,
                "epochs": 3,
                "imgsz": 640,
                "batch": 4,
                "seed": 42,
                "rect": True,
                "dry_run": True,
                "synchronous": True,
            },
            headers=headers,
        )
        assert train_resp.status_code == 200, f"train failed: {train_resp.get_json()}"
        train_json = train_resp.get_json()
        job_id = int(train_json["job_id"])

        curves_resp = a_client.get(f"/api/training/jobs/{job_id}/curves")
        assert curves_resp.status_code == 200
        curves_json = curves_resp.get_json()
        assert len(curves_json["epochs"]) == 3
        assert len(curves_json["map50"]) == 3

    def test_req_mlc_06_spec005_route_aliases_and_ui_contracts(self, rbac6_env) -> None:
        """Verify SPEC-005 Sec. 6 URL/method aliases, Chart.js curves CDN, Admin User/Health UI, & JS gate contract."""
        app, _tmp_repo, _factory, _clip_rel = rbac6_env

        v_client = app.test_client()
        v_csrf = _login(v_client, "viewer6", "SyntheticViewerPass!06")
        v_headers = {"X-CSRF-Token": v_csrf}
        for url in ("/live", "/events"):
            assert v_client.get(url).status_code == 200
        for url in ("/data/videos", "/data/datasets", "/data/annotation", "/models/training", "/admin/settings"):
            assert v_client.get(url).status_code == 403
        assert v_client.put("/api/pipeline/lines", json={"in_direction": "negative"}, headers=v_headers).status_code == 403

        o_client = app.test_client()
        o_csrf = _login(o_client, "operator6", "SyntheticOperatorPass!06")
        o_headers = {"X-CSRF-Token": o_csrf}
        assert o_client.get("/live").status_code == 200
        assert o_client.get("/events").status_code == 200
        assert o_client.put("/api/pipeline/lines", json={"in_direction": "positive"}, headers=o_headers).status_code == 200
        assert o_client.get("/api/experiments/summary").status_code == 200
        tex_resp = o_client.get("/api/experiments/export?format=tex")
        assert tex_resp.status_code == 200
        assert r"\toprule" in tex_resp.get_data(as_text=True)
        for url in ("/data/videos", "/data/datasets", "/data/annotation", "/models/training", "/admin/settings"):
            assert o_client.get(url).status_code == 403
        assert o_client.post("/api/training/jobs", json={"scale": "yolov8s"}, headers=o_headers).status_code == 403
        assert o_client.post("/api/evaluations/run", json={}, headers=o_headers).status_code == 403

        a_client = app.test_client()
        _login(a_client, "admin6", "SyntheticAdminPass!06")
        for url in ("/data/videos", "/data/datasets", "/data/annotation", "/models/training", "/admin/settings"):
            assert a_client.get(url).status_code == 200

        train_html = a_client.get("/models/training").get_data(as_text=True)
        assert "chart.umd.min.js" in train_html
        users_html = a_client.get("/admin/users").get_data(as_text=True)
        assert 'id="createRbacUserForm"' in users_html
        health_html = a_client.get("/admin/health").get_data(as_text=True)
        assert "Active Training Job" in health_html

        dash_js = a_client.get("/static/js/dashboard.js").get_data(as_text=True)
        assert "d.gate_t1" in dash_js
        assert "createRbacUserForm" in dash_js
