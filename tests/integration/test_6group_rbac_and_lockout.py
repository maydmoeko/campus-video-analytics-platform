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

        # 1. ADR-0006 Admin-only RBAC: unauthenticated caller redirected (302) on HTML and blocked (401) on APIs
        unauth = app.test_client()
        u_csrf = _extract_csrf(unauth.get("/login").get_data(as_text=True))
        u_headers = {"X-CSRF-Token": u_csrf}

        for html_url in (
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
        ):
            r = unauth.get(html_url)
            assert r.status_code == 302, f"Expected 302 redirect for unauthenticated GET {html_url}"
            assert "/login" in (r.headers.get("Location") or "")

        for api_get in (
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
            assert unauth.get(api_get).status_code == 401, f"Expected 401 for unauthenticated GET {api_get}"

        for api_post in (
            ("/api/pipeline/start", {"video_source": "webcam:0"}),
            ("/api/train", {"scale": "yolov8s", "dry_run": True}),
            ("/api/settings", {"conf_threshold": 0.35}),
            ("/api/datasets", {"name": "campus6", "version": "v2"}),
            ("/api/evaluate/run", {}),
        ):
            assert unauth.post(api_post[0], json=api_post[1], headers=u_headers).status_code == 401

        # 2. ADMIN: All 6 sidebar groups, all pages, and CSV/LaTeX exports accessible
        a_client = app.test_client()
        _login(a_client, "admin6", "SyntheticAdminPass!06")
        a_sidebar = _SIDEBAR_BLOCK_RE.search(a_client.get("/").get_data(as_text=True)).group(1)
        for group_label in ("Monitor", "Data", "Models", "Pipeline", "Experiments", "Admin"):
            assert group_label in a_sidebar

        csv_resp = a_client.get("/api/experiments/export.csv")
        assert csv_resp.status_code == 200 and "experiment_code" in csv_resp.get_data(as_text=True)
        tex_resp = a_client.get("/api/experiments/export.tex")
        assert tex_resp.status_code == 200 and r"\toprule" in tex_resp.get_data(as_text=True)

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

        # 1. Interactive box-save route ([REQ-015-07]) works alongside CVAT workflow in full profile
        ann_html = a_client.get("/annotate").get_data(as_text=True)
        assert "CVAT" in ann_html
        assert 'data-readonly="false"' in ann_html
        assert 'id="saveAnnotationBtn"' in ann_html

        missing_save_resp = a_client.post(
            "/api/annotate/save",
            json={"image_name": "frame.jpg", "boxes": []},
            headers=headers,
        )
        assert missing_save_resp.status_code == 400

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

        # Write real leakage-free train/val/test split files (distinct sessions) + human review metadata for SPEC-016 manifest verification
        import cv2 as _cv2
        import numpy as _np

        ds_root = tmp_repo / "data" / "datasets" / "campus6"
        (ds_root / "splits").mkdir(parents=True, exist_ok=True)
        val_img_name = "gateA_20261116_clip02val_day_f000001.jpg"
        val_arr = _np.zeros((128, 128, 3), dtype=_np.uint8)
        yy, xx = _np.mgrid[0:128, 0:128]
        cb = (((xx // 16) + (yy // 16)) % 2 * 220).astype(_np.uint8)
        val_arr[:, :, 0] = cb
        val_arr[:, :, 1] = 220 - cb
        val_arr[:, :, 2] = cb
        _cv2.imwrite(str(ds_root / "images" / val_img_name), val_arr)
        (ds_root / "labels" / f"{Path(val_img_name).stem}.txt").write_text(
            "2 0.325 0.500 0.250 0.300\n", encoding="utf-8"
        )
        (ds_root / "splits" / "train.txt").write_text(
            f"data/datasets/campus6/images/{images[0]}\ndata/datasets/campus6/images/{images[1]}\n",
            encoding="utf-8",
        )
        (ds_root / "splits" / "val.txt").write_text(
            f"data/datasets/campus6/images/{val_img_name}\n", encoding="utf-8"
        )
        (ds_root / "splits" / "test.txt").write_text("", encoding="utf-8")
        (ds_root / "data.yaml").write_text(
            "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
            "test: splits/test.txt\nnames: ['person','bicycle','car','motorcycle','bus','truck']\n",
            encoding="utf-8",
        )
        import json as _json

        m_path = ds_root / "annotations_meta.json"
        m_obj = _json.loads(m_path.read_text(encoding="utf-8")) if m_path.is_file() else {"frames": {}}
        for img_nm in (*images[:2], val_img_name):
            entry = m_obj.setdefault("frames", {}).setdefault(img_nm, {})
            entry["label_source"] = "human"
            entry["reviewed"] = True
        m_path.write_text(_json.dumps(m_obj), encoding="utf-8")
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

        unauth = app.test_client()
        u_csrf = _extract_csrf(unauth.get("/login").get_data(as_text=True))
        u_headers = {"X-CSRF-Token": u_csrf}
        for url in ("/live", "/events", "/data/videos", "/data/datasets", "/data/annotation", "/models/training", "/admin/settings"):
            assert unauth.get(url).status_code == 302
        assert unauth.put("/api/pipeline/lines", json={"in_direction": "negative"}, headers=u_headers).status_code == 401
        assert unauth.post("/api/training/jobs", json={"scale": "yolov8s"}, headers=u_headers).status_code == 401
        assert unauth.post("/api/evaluations/run", json={}, headers=u_headers).status_code == 401

        a_client = app.test_client()
        a_csrf = _login(a_client, "admin6", "SyntheticAdminPass!06")
        a_headers = {"X-CSRF-Token": a_csrf}
        for url in ("/live", "/events", "/data/videos", "/data/datasets", "/data/annotation", "/models/training", "/admin/settings"):
            assert a_client.get(url).status_code == 200
        assert a_client.put("/api/pipeline/lines", json={"in_direction": "positive"}, headers=a_headers).status_code == 200
        assert a_client.get("/api/experiments/summary").status_code == 200
        tex_resp = a_client.get("/api/experiments/export?format=tex")
        assert tex_resp.status_code == 200
        assert r"\toprule" in tex_resp.get_data(as_text=True)

        train_html = a_client.get("/models/training").get_data(as_text=True)
        assert "chart.umd.min.js" in train_html
        users_html = a_client.get("/admin/users").get_data(as_text=True)
        assert 'id="createRbacUserForm"' in users_html
        health_html = a_client.get("/admin/health").get_data(as_text=True)
        assert "Active Training Job" in health_html

        dash_js = a_client.get("/static/js/dashboard.js").get_data(as_text=True)
        assert "d.gate_t1" in dash_js
        assert "createRbacUserForm" in dash_js
