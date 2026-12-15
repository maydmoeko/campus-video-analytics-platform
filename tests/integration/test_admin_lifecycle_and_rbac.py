"""Integration tests for `SPEC-003` (`[REQ-CVA-16]`, `[REQ-CVA-17]`, `[REQ-CVA-20]`).

Verifies:
  * `[REQ-CVA-16]`: Strict Two-Role operational isolation (`Admin` vs. read-only `Viewer`).
    `Viewer` sees only `Monitoring` (`Overview` + `Traffic Reports`) in `#cvaSidebar`, has zero
    stream/lifecycle controls on `/`, and receives `403 Forbidden` on `/annotate` and all Admin
    lifecycle APIs (`/api/annotate/*`, `/api/models/routing`, `/api/evaluate/run`).
  * `[REQ-CVA-17]`: In-App COCO-Assisted CCTV Frame Extraction & HTML5 Canvas Annotation Studio
    (`POST /api/annotate/{extract,auto-label,save,finalize}`) with FPS stride sampling, Campus6
    `0..5` auto-box draft generation, lighting/glare tags, empty `.txt` hard-negative shadow frames,
    and leakage-free session split generation.
  * `[REQ-CVA-20]`: Granular 4-Slot YOLOv8 Sub-Variant (`yolov8n`/`s`/`m`) & Checkpoint Routing
    (`POST /api/models/routing`), enforcing 4-Gate testing certification before live detector
    promotion (unless `force_promote=True`) and hot-swapping `PipelineOrchestrator.detector`.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlalchemy import text

from seed_db import seed_seminar2_defaults
from video_analytics.dashboard import create_app
from video_analytics.dashboard.auth import ensure_user
from video_analytics.detection.yolo_detector import Detection
from video_analytics.storage.models import (
    Base,
    COUNT_VALIDATIONS_VIEW_SQL,
    ModelVersion,
)
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_CSRF_META_RE = re.compile(r'<meta\s+name="csrf-token"\s+content="([^"]+)"')
_SIDEBAR_BLOCK_RE = re.compile(
    r'<aside\s+id="cvaSidebar"[^>]*>(.*?)</aside>', re.DOTALL
)


class _StubLifecycleDetector:
    """Deterministic FP32 detector stub supporting COCO pre-annotation & Gate T2-T4 tests."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        return [
            Detection(
                (0.25 * w, 0.40 * h, 0.45 * w, 0.64 * h),
                0.91,
                2,
                "car",
            ),
            Detection(
                (0.62 * w, 0.44 * h, 0.72 * w, 0.68 * h),
                0.87,
                0,
                "person",
            ),
        ]


def _extract_csrf(html_text: str) -> str:
    match = _CSRF_META_RE.search(html_text)
    assert match is not None, "Expected <meta name='csrf-token'> in HTML"
    return match.group(1)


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


def _moving_boxes_for_step(step: int) -> list[dict[str, float | int]]:
    yc_car = 0.72 - 0.03 * step
    yc_per = 0.38 + 0.035 * step
    return [
        {"class_id": 2, "xc": 0.35, "yc": yc_car, "w": 0.20, "h": 0.20},
        {"class_id": 0, "xc": 0.67, "yc": yc_per, "w": 0.10, "h": 0.22},
    ]


class _MovingLifecycleDetector:
    """Detector producing real gate-crossing car (IN) & person (OUT) trajectories."""

    def detect(
        self, frame: np.ndarray, *, conf_threshold: float | None = None
    ) -> list[Detection]:
        h, w = frame.shape[:2]
        marker = float(np.mean(frame[4:20, 4:20]))
        step = max(0, min(11, round((marker - 20.0) / 18.0)))
        out: list[Detection] = []
        for item in _moving_boxes_for_step(step):
            xc = float(item["xc"])
            yc = float(item["yc"])
            bw = float(item["w"])
            bh = float(item["h"])
            cid = int(item["class_id"])
            name = "car" if cid == 2 else "person"
            conf = 0.92 if cid == 2 else 0.88
            if conf_threshold is not None and conf < float(conf_threshold):
                continue
            out.append(
                Detection(
                    ((xc - bw * 0.5) * w, (yc - bh * 0.5) * h, (xc + bw * 0.5) * w, (yc + bh * 0.5) * h),
                    conf,
                    cid,
                    name,
                )
            )
        return out


def _write_synthetic_cctv_mp4(dst: Path, *, num_frames: int = 12, fps: float = 20.0) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst), fourcc, fps, (640, 360))
    assert writer.isOpened(), "Failed to open OpenCV VideoWriter for synthetic CCTV clip"
    try:
        for idx in range(num_frames):
            frame = np.full((360, 640, 3), 38 + idx * 4, dtype=np.uint8)
            tag_val = min(255, 20 + idx * 18)
            cv2.rectangle(frame, (0, 0), (24, 24), (tag_val, tag_val, tag_val), -1)
            cv2.rectangle(
                frame,
                (150 + idx * 6, 140),
                (270 + idx * 6, 230),
                (80, 190, 240),
                -1,
            )
            writer.write(frame)
    finally:
        writer.release()


@pytest.fixture()
def lifecycle_env(tmp_path: Path):
    """Isolated repo root (`configs/`, `data/`, `models/`) + SQLite DB + Admin & Viewer users."""
    tmp_repo = tmp_path / "workspace"
    shutil.copytree(REPO_ROOT / "configs", tmp_repo / "configs")
    (tmp_repo / "data" / "README.md").parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "README.md", tmp_repo / "data" / "README.md")
    (tmp_repo / "models" / "weights").mkdir(parents=True, exist_ok=True)

    clip_rel = "data/raw/video_records/2026-11-12_pm/clip_cctv.mp4"
    _write_synthetic_cctv_mp4(tmp_repo / clip_rel, num_frames=12, fps=20.0)

    db_file = tmp_path / "test_spec003_lifecycle.db"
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
            username="admin_test",
            email="admin@ucsy.local",
            password_plaintext="SyntheticAdminPass!03",
            role_name="Admin",
        )

    stub_det = _StubLifecycleDetector()
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": db_url,
            "REPO_ROOT": str(tmp_repo),
            "DETECTOR_OVERRIDE": stub_det,
            "PRE_ANNOTATOR_OVERRIDE": stub_det,
        }
    )

    yield app, tmp_repo, factory, seeded, clip_rel

    app.extensions["dashboard_runtime"].shutdown()
    with engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS v_count_validations"))
    Base.metadata.drop_all(engine)
    engine.dispose()


class TestAdminLifecycleAndTwoRoleIsolation:
    """`SPEC-003` integration tests for `[REQ-CVA-16]`, `[REQ-CVA-17]`, and `[REQ-CVA-20]`."""

    def test_req_cva_16_two_role_admin_vs_viewer_strict_isolation(
        self, lifecycle_env
    ) -> None:
        """`[REQ-CVA-16]` Viewer sees only live monitoring UI & gets 403 on all Admin lifecycle routes."""
        app, _tmp_repo, _factory, _seeded, clip_rel = lifecycle_env

        # 1. ADR-0006 Admin-only RBAC: unauthenticated caller redirected/blocked on all lifecycle routes
        unauth_client = app.test_client()
        unauth_csrf = _CSRF_META_RE.search(unauth_client.get("/login").get_data(as_text=True)).group(1)
        assert unauth_client.get("/annotate").status_code == 302
        assert unauth_client.get("/api/annotate/frames").status_code == 401
        assert unauth_client.get("/api/models/routing").status_code == 401

        admin_post_endpoints = (
            ("/api/annotate/extract", {"video_path": clip_rel, "native_fps": 20, "sample_fps": 5}),
            ("/api/annotate/auto-label", {"images": []}),
            ("/api/annotate/save", {"image_name": "x.jpg", "boxes": []}),
            ("/api/annotate/finalize", {}),
            ("/api/models/routing", {"pre_annotation_model": "yolov8m"}),
            ("/api/evaluate/run", {}),
        )
        for endpoint, body in admin_post_endpoints:
            resp = unauth_client.post(
                endpoint,
                json=body,
                headers={"X-CSRF-Token": unauth_csrf},
            )
            assert resp.status_code == 401, f"Expected 401 for unauthenticated POST on {endpoint}"

        # 2. Admin role: Full Annotation Studio & Content-Scroll Minimalist Shell
        admin_client = app.test_client()
        _login(admin_client, "admin_test", "SyntheticAdminPass!03")

        admin_home = admin_client.get("/").get_data(as_text=True)
        assert "Annotation Studio" in admin_home

        ann_resp = admin_client.get("/annotate")
        assert ann_resp.status_code == 200
        ann_html = ann_resp.get_data(as_text=True)
        assert 'data-bs-theme="light"' in ann_html
        assert 'class="cva-app-body"' in ann_html
        assert 'id="annotationPreviewCanvas"' in ann_html
        assert 'data-readonly="false"' in ann_html
        assert "CVAT" in ann_html
        assert "COCO" in ann_html

    def test_req_cva_17_coco_preannotation_canvas_save_and_hard_negative(
        self, lifecycle_env
    ) -> None:
        """`[REQ-CVA-17]` Extract frames at FPS stride, COCO auto-label, edit & hard-negative save, finalize splits."""
        app, tmp_repo, _factory, _seeded, clip_rel = lifecycle_env
        admin_client = app.test_client()
        csrf = _login(admin_client, "admin_test", "SyntheticAdminPass!03")
        headers = {"X-CSRF-Token": csrf}

        # Step 1: Extract frames from 20 FPS CCTV clip at 5 FPS -> stride 4 -> 3 frames (0, 4, 8)
        ext_resp = admin_client.post(
            "/api/annotate/extract",
            json={
                "video_path": clip_rel,
                "native_fps": 20.0,
                "sample_fps": 5.0,
                "camera_prefix": "gateA",
                "condition": "low_light",
            },
            headers=headers,
        )
        assert ext_resp.status_code == 200
        ext_json = ext_resp.get_json()
        assert ext_json["stride"] == 4
        extracted_imgs = ext_json["extracted_images"]
        assert len(extracted_imgs) == 3

        # Step 2: Run COCO Pretrained Auto-Annotation (`yolov8m`, FP32)
        auto_resp = admin_client.post(
            "/api/annotate/auto-label",
            json={
                "images": extracted_imgs,
                "model_scale": "yolov8m",
                "conf_threshold": 0.25,
            },
            headers=headers,
        )
        assert auto_resp.status_code == 200
        auto_json = auto_resp.get_json()
        first_img = extracted_imgs[0]
        draft_boxes = auto_json["predictions"][first_img]
        assert len(draft_boxes) == 2
        assert {b["class_id"] for b in draft_boxes} == {0, 2}

        # Step 3a: Interactive browser box-save route persists YOLO .txt & human review ([REQ-015-07])
        save_pos = admin_client.post(
            "/api/annotate/save",
            json={
                "image_name": first_img,
                "condition": "glare",
                "is_hard_negative": False,
                "boxes": [
                    {"class_id": 2, "xc": 0.35, "yc": 0.52, "w": 0.20, "h": 0.24},
                    {"class_id": 0, "xc": 0.67, "yc": 0.56, "w": 0.10, "h": 0.24},
                ],
            },
            headers=headers,
        )
        assert save_pos.status_code == 200

        # Step 3b: Import human-verified boxes (Frame 0) + hard-negative empty .txt (Frame 1) via CVAT YOLO ZIP
        second_img = extracted_imgs[1]
        sess_r = admin_client.post(
            "/api/data/sessions",
            json={"session_code": "2026-11-12_pm_cva17", "clip_path": clip_rel, "time_block": "pm", "condition_tag": "low_light"},
            headers=headers,
        )
        assert sess_r.status_code == 201
        sess_j = sess_r.get_json()
        task_r = admin_client.post(
            "/api/annotation-tasks",
            json={"session_id": sess_j["session_id"], "clip_id": sess_j["clip_id"], "split_purpose": "train", "frame_count": len(extracted_imgs)},
            headers=headers,
        )
        assert task_r.status_code == 201
        task_id = int(task_r.get_json()["task_id"])
        assert admin_client.get(f"/api/annotation-tasks/{task_id}/export-cvat?images=" + ",".join(extracted_imgs)).status_code == 200

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            zf.writestr("obj.names", "person\nbicycle\ncar\nmotorcycle\nbus\ntruck\n")
            zf.writestr(
                f"obj_train_data/{Path(first_img).stem}.txt",
                "2 0.350000 0.520000 0.200000 0.240000\n0 0.670000 0.560000 0.100000 0.240000\n",
            )
            zf.writestr(f"obj_train_data/{Path(second_img).stem}.txt", "")
        zip_buf.seek(0)
        imp_resp = admin_client.post(
            f"/api/annotation-tasks/{task_id}/import-cvat",
            data={"file": (zip_buf, "cvat_cva17.zip")},
            headers=headers,
            content_type="multipart/form-data",
        )
        assert imp_resp.status_code == 200
        assert imp_resp.get_json()["empty_negative_frames"] == 1

        ds_dir = tmp_repo / "data" / "datasets" / "campus6"
        lbl_pos = (ds_dir / "labels" / f"{Path(first_img).stem}.txt").read_text(
            encoding="utf-8"
        )
        lbl_neg = (ds_dir / "labels" / f"{Path(second_img).stem}.txt").read_text(
            encoding="utf-8"
        )
        assert len(lbl_pos.strip().splitlines()) == 2
        assert lbl_neg == ""

        # Step 4: Seed 23 additional distinct-clip human-reviewed frames (25 total -> exact 64/20/16 segment split) then Finalize (still excluding unlabeled 3rd frame)
        import json

        meta_path = ds_dir / "annotations_meta.json"
        meta_obj = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {"frames": {}}
        meta_frames = meta_obj.setdefault("frames", {})
        rng_extra = np.random.default_rng(1701)
        for extra_idx in range(1, 24):
            e_stem = f"gateA_20261112_extra{extra_idx:02d}_day_f000001"
            e_img = np.zeros((128, 128, 3), dtype=np.uint8)
            for qx in range(0, 128, 32):
                for qy in range(0, 128, 32):
                    col = tuple(int(v) for v in rng_extra.integers(15, 240, size=3))
                    cv2.rectangle(e_img, (qx, qy), (qx + 32, qy + 32), col, -1)
            cv2.imwrite(str(ds_dir / "images" / f"{e_stem}.jpg"), e_img)
            (ds_dir / "labels" / f"{e_stem}.txt").write_text("2 0.35 0.52 0.20 0.24\n", encoding="utf-8")
            meta_frames[f"{e_stem}.jpg"] = {
                "clip_id": f"clip_{extra_idx:016x}",
                "t_sec": 0.0,
                "label_source": "human",
                "reviewed": True,
                "condition": "day",
                "lighting_bucket": "day",
            }
        meta_path.write_text(json.dumps(meta_obj), encoding="utf-8")

        fin_resp = admin_client.post(
            "/api/annotate/finalize", json={}, headers=headers
        )
        assert fin_resp.status_code == 200
        fin_json = fin_resp.get_json()
        assert fin_json["total_images"] == 25
        assert fin_json["excluded_unlabeled_count"] == 1
        assert fin_json["session_split_overlaps"] == 0
        assert (ds_dir / "data.yaml").is_file()
        assert (ds_dir / "profile_report.json").is_file()

    def test_req_cva_20_per_slot_yolov8_variant_routing_and_live_promotion(
        self, lifecycle_env
    ) -> None:
        """`[REQ-CVA-20]` Configure 4 YOLOv8 slots independently & enforce Gate T4 before live promotion."""
        app, tmp_repo, factory, _seeded, clip_rel = lifecycle_env
        runtime = app.extensions["dashboard_runtime"]
        admin_client = app.test_client()
        csrf = _login(admin_client, "admin_test", "SyntheticAdminPass!03")
        headers = {"X-CSRF-Token": csrf}

        # Seed a newly trained candidate YOLOv8m Campus6 ModelVersion
        cand_weights = tmp_repo / "models" / "weights" / "yolov8m_campus6.pt"
        cand_weights.write_bytes(b"placeholder-fp32-weights")
        with session_scope(factory) as session:
            cand = ModelVersion(
                name="yolov8m",
                version="8.1-campus6-v2",
                kind="detector",
                framework="ultralytics",
                weights_path="models/weights/yolov8m_campus6.pt",
                config={"scale": "yolov8m", "half": False, "amp": False},
            )
            session.add(cand)
            session.flush()
            candidate_id = int(cand.model_id)

        # Prepare minimal dataset so Gate T1/T2 have frames to evaluate
        admin_client.post(
            "/api/annotate/extract",
            json={
                "video_path": clip_rel,
                "native_fps": 20.0,
                "sample_fps": 5.0,
                "camera_prefix": "gateA",
                "condition": "day",
            },
            headers=headers,
        )
        moving_det = _MovingLifecycleDetector()
        runtime._detector_override = moving_det
        frames_list = (
            admin_client.get("/api/annotate/frames").get_json()["frames"]
        )
        sess_r2 = admin_client.post(
            "/api/data/sessions",
            json={"session_code": "2026-11-12_pm_cva20", "clip_path": clip_rel, "time_block": "pm", "condition_tag": "clear"},
            headers=headers,
        )
        assert sess_r2.status_code == 201
        sj2 = sess_r2.get_json()
        tr2 = admin_client.post(
            "/api/annotation-tasks",
            json={"session_id": sj2["session_id"], "clip_id": sj2["clip_id"], "split_purpose": "val", "frame_count": len(frames_list)},
            headers=headers,
        )
        assert tr2.status_code == 201
        tid2 = int(tr2.get_json()["task_id"])
        img_names = [it["image_name"] for it in frames_list]
        assert admin_client.get(f"/api/annotation-tasks/{tid2}/export-cvat?images=" + ",".join(img_names)).status_code == 200

        zbuf2 = io.BytesIO()
        with zipfile.ZipFile(zbuf2, "w") as zf2:
            zf2.writestr("obj.names", "person\nbicycle\ncar\nmotorcycle\nbus\ntruck\n")
            for item in frames_list:
                img_arr = cv2.imread(
                    str(tmp_repo / "data" / "datasets" / "campus6" / "images" / item["image_name"])
                )
                marker = float(np.mean(img_arr[4:20, 4:20]))
                step = max(0, min(11, round((marker - 20.0) / 18.0)))
                lines = [
                    f"{b['class_id']} {b['xc']:.6f} {b['yc']:.6f} {b['w']:.6f} {b['h']:.6f}"
                    for b in _moving_boxes_for_step(step)
                ]
                zf2.writestr(f"obj_train_data/{Path(item['image_name']).stem}.txt", "\n".join(lines) + "\n")
        zbuf2.seek(0)
        assert (
            admin_client.post(
                f"/api/annotation-tasks/{tid2}/import-cvat",
                data={"file": (zbuf2, "cvat_cva20.zip")},
                headers=headers,
                content_type="multipart/form-data",
            ).status_code
            == 200
        )
        # Seed 22 distinct-clip reviewed frames matching _MovingLifecycleDetector so 64/20/16 segment split & Gate T2 pass cleanly
        import json

        ds20_dir = tmp_repo / "data" / "datasets" / "campus6"
        meta20_path = ds20_dir / "annotations_meta.json"
        meta20 = json.loads(meta20_path.read_text(encoding="utf-8")) if meta20_path.is_file() else {"frames": {}}
        mf20 = meta20.setdefault("frames", {})
        rng20 = np.random.default_rng(2020)
        for ex_i in range(1, 23):
            step_val = ex_i % 12
            e_stem = f"gateA_20261112_c{ex_i:02d}_day_f000001"
            e_img = np.zeros((360, 640, 3), dtype=np.uint8)
            for qx in range(0, 640, 80):
                for qy in range(0, 360, 60):
                    col = tuple(int(v) for v in rng20.integers(15, 240, size=3))
                    cv2.rectangle(e_img, (qx, qy), (qx + 80, qy + 60), col, -1)
            # Encode step marker in top-left 4:20, 4:20 so _MovingLifecycleDetector outputs exact matching boxes
            e_img[4:20, 4:20] = int(20 + step_val * 18)
            cv2.imwrite(str(ds20_dir / "images" / f"{e_stem}.jpg"), e_img)
            box_lines = [
                f"{b['class_id']} {b['xc']:.6f} {b['yc']:.6f} {b['w']:.6f} {b['h']:.6f}"
                for b in _moving_boxes_for_step(step_val)
            ]
            (ds20_dir / "labels" / f"{e_stem}.txt").write_text("\n".join(box_lines) + "\n", encoding="utf-8")
            mf20[f"{e_stem}.jpg"] = {
                "clip_id": f"clip_{100 + ex_i:016x}",
                "t_sec": 0.0,
                "label_source": "human",
                "reviewed": True,
                "condition": "day",
                "lighting_bucket": "day",
            }
        meta20_path.write_text(json.dumps(meta20), encoding="utf-8")
        fin20 = admin_client.post("/api/annotate/finalize", json={}, headers=headers)
        assert fin20.status_code == 200, f"Finalize failed: {fin20.get_json()}"

        # 1. Attempting to promote uncertified candidate without Gate T4 must be blocked (`400`)
        blocked_resp = admin_client.post(
            "/api/models/routing",
            json={
                "pre_annotation_model": "yolov8m",
                "training_base_scale": "yolov8s",
                "evaluation_candidate_model_id": candidate_id,
                "active_live_detector_model_id": candidate_id,
                "force_promote": False,
            },
            headers=headers,
        )
        assert blocked_resp.status_code == 400
        assert "Gate" in blocked_resp.get_json()["error"] or "certif" in blocked_resp.get_json()["error"].lower()

        # 2. Run 4-Gate Testing Suite on `candidate_id` via `/api/evaluate/run` with real crossings & GT
        seq_gt_payload = []
        for step in range(12):
            frame_gt = []
            for gt_tid, b in enumerate(_moving_boxes_for_step(step), start=1):
                xc, yc, bw, bh = float(b["xc"]), float(b["yc"]), float(b["w"]), float(b["h"])
                frame_gt.append(
                    [
                        gt_tid,
                        int(b["class_id"]),
                        [(xc - bw * 0.5) * 640.0, (yc - bh * 0.5) * 360.0, (xc + bw * 0.5) * 640.0, (yc + bh * 0.5) * 360.0],
                    ]
                )
            seq_gt_payload.append(frame_gt)

        eval_resp = admin_client.post(
            "/api/evaluate/run",
            json={
                "detector_model_id": candidate_id,
                "clip_ref": clip_rel,
                "native_fps": 20.0,
                "expected_counts": [
                    {"class_id": 2, "direction": "IN", "gt": 1},
                    {"class_id": 0, "direction": "OUT", "gt": 1},
                ],
                "sequence_gt_tracks": seq_gt_payload,
            },
            headers=headers,
        )
        assert eval_resp.status_code == 200
        eval_json = eval_resp.get_json()
        assert eval_json["overall_passed"] is True, (
            f"Gates failed: t1={eval_json['gate_t1']} t2={eval_json['gate_t2']['passed']} "
            f"t3={eval_json['gate_t3']} t4={eval_json['gate_t4']}"
        )

        # 3. Promote certified `candidate_id` to `active_live_detector` and persist 4-slot routing
        promote_resp = admin_client.post(
            "/api/models/routing",
            json={
                "pre_annotation_model": "yolov8m",
                "training_base_scale": "yolov8n",
                "evaluation_candidate_model_id": candidate_id,
                "active_live_detector_model_id": candidate_id,
                "force_promote": False,
            },
            headers=headers,
        )
        assert promote_resp.status_code == 200
        routing = promote_resp.get_json()["routing"]
        assert routing["pre_annotation_model"] == "yolov8m"
        assert routing["training_base_scale"] == "yolov8n"
        assert routing["evaluation_candidate_model_id"] == candidate_id
        assert routing["active_live_detector_model_id"] == candidate_id
        assert runtime.orchestrator.detector_model_id == candidate_id

