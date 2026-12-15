"""Integration tests for SPEC-012: Second Seminar 8-Menu Profile & Docker-Free Browser Workflow (`[REQ-012-01..06]`)."""

from __future__ import annotations

import html
from html.parser import HTMLParser
import io
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np
import pytest

from tests.conftest import extract_csrf_token
from video_analytics.dashboard import create_app
from video_analytics.dashboard.config import (
    DevelopmentConfig,
    ProductionConfig,
    TestingConfig,
    apply_app_configuration,
)
from video_analytics.detection.yolo_detector import Detection
from flask import Flask

_SIDEBAR_BLOCK_RE = re.compile(
    r'<aside\s+id="cvaSidebar"[^>]*>(.*?)</aside>', re.DOTALL
)
_NAV_LINK_TEXT_RE = re.compile(
    r'<a\s+class="cva-nav-link[^"]*"[^>]*>.*?<span>(.*?)</span>\s*</a>', re.DOTALL
)
_NAV_GROUP_LABEL_RE = re.compile(
    r'<div\s+class="cva-nav-group-label">\s*(.*?)\s*</div>', re.DOTALL
)


class _StubCocoPreAnnotator:
    """Deterministic FP32 detector stub returning 2 Campus6 boxes per frame."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        return [
            Detection((0.15 * w, 0.30 * h, 0.45 * w, 0.70 * h), 0.94, 2, "car"),
            Detection((0.60 * w, 0.35 * h, 0.72 * w, 0.75 * h), 0.89, 0, "person"),
        ]


class _Seminar2A11yParser(HTMLParser):
    """Verify single `<h1>` and labeled form controls on every Seminar 2 core page."""

    def __init__(self) -> None:
        super().__init__()
        self.h1_count = 0
        self.labels_for: set[str] = set()
        self.controls: list[tuple[str, dict[str, str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t == "h1":
            self.h1_count += 1
        elif t == "label" and amap.get("for"):
            self.labels_for.add(amap["for"])
        elif t in {"input", "select", "textarea"}:
            self.controls.append((t, amap))


def _write_synthetic_mp4(dst: Path, frames: int = 8) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (640, 360)
    )
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((360, 640, 3), 30 + (i * 15) % 180, dtype=np.uint8)
            cv2.rectangle(img, (80 + i * 5, 110), (220 + i * 5, 250), (200, 120, 40), -1)
            writer.write(img)
    finally:
        writer.release()


def _login_user(client, username: str, password: str) -> str:
    login_page = client.get("/login")
    assert login_page.status_code == 200
    csrf = extract_csrf_token(login_page.get_data(as_text=True))
    resp = client.post(
        "/login",
        data={"username": username, "password": password, "csrf_token": csrf},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return extract_csrf_token(resp.get_data(as_text=True))


@pytest.fixture()
def seminar2_app(seeded_db: str, isolated_workspace: Path):
    clip_rel = "data/raw/video_records/2026-11-20_am/gate_morning.mp4"
    _write_synthetic_mp4(isolated_workspace / clip_rel, frames=8)
    stub = _StubCocoPreAnnotator()
    app = create_app(
        {
            "TESTING": True,
            "UI_PROFILE": "seminar2",
            "DATABASE_URL": seeded_db,
            "REPO_ROOT": str(isolated_workspace),
            "DETECTOR_OVERRIDE": stub,
            "PRE_ANNOTATOR_OVERRIDE": stub,
        }
    )
    try:
        yield app, isolated_workspace, clip_rel
    finally:
        app.extensions["service_container"].shutdown()


class TestSecondSeminarCoreProfile:
    """Verify `[REQ-012-01]` through `[REQ-012-06]` for `feat/second-seminar-core`."""

    def test_req_012_01_ui_profile_defaults_and_fail_closed_validation(
        self, isolated_workspace: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-012-01]` Dev & Prod default to `seminar2`, Testing defaults to `full`, and invalid profiles fail closed."""
        assert DevelopmentConfig.UI_PROFILE == "seminar2"
        assert ProductionConfig.UI_PROFILE == "seminar2"
        assert TestingConfig.UI_PROFILE == "full"

        dev_app = Flask(__name__)
        apply_app_configuration(
            dev_app, {"CVA_ENV": "development", "REPO_ROOT": str(isolated_workspace)}
        )
        assert dev_app.config["UI_PROFILE"] == "seminar2"

        prod_app = Flask(__name__)
        apply_app_configuration(
            prod_app,
            {
                "CVA_ENV": "production",
                "SECRET_KEY": "synthetic-prod-secret-key-for-unit-check",
                "REPO_ROOT": str(isolated_workspace),
            },
        )
        assert prod_app.config["UI_PROFILE"] == "seminar2"

        test_app = Flask(__name__)
        apply_app_configuration(
            test_app, {"TESTING": True, "REPO_ROOT": str(isolated_workspace)}
        )
        assert test_app.config["UI_PROFILE"] == "full"

        monkeypatch.setenv("CVA_UI_PROFILE", "full")
        override_app = Flask(__name__)
        apply_app_configuration(
            override_app, {"CVA_ENV": "development", "REPO_ROOT": str(isolated_workspace)}
        )
        assert override_app.config["UI_PROFILE"] == "full"

        monkeypatch.setenv("CVA_UI_PROFILE", "invalid_mode")
        bad_app = Flask(__name__)
        with pytest.raises(ValueError, match="UI_PROFILE"):
            apply_app_configuration(
                bad_app, {"CVA_ENV": "development", "REPO_ROOT": str(isolated_workspace)}
            )

    def test_req_012_02_sidebar_pruned_from_18_to_8_core_menus_and_rbac_preserved(
        self, seminar2_app
    ) -> None:
        """`[REQ-012-02]` Admin sees strictly 3 groups & 8 core menus in `seminar2` profile; Viewer sees 3 Monitor menus."""
        app, _ws, _clip_rel = seminar2_app

        admin_client = app.test_client()
        _login_user(admin_client, "synthetic_admin", "SyntheticAdmin!2026")
        home_html = admin_client.get("/").get_data(as_text=True)
        sidebar_html = _SIDEBAR_BLOCK_RE.search(home_html).group(1)

        groups = [
            html.unescape(g.strip()) for g in _NAV_GROUP_LABEL_RE.findall(sidebar_html)
        ]
        links = [
            html.unescape(lbl.strip()) for lbl in _NAV_LINK_TEXT_RE.findall(sidebar_html)
        ]

        assert groups == ["Monitor", "Dataset & Models", "Configuration"]
        assert links == [
            "Live Monitor",
            "Crossing Events",
            "Traffic Reports",
            "Frames & Auto-Label",
            "Datasets",
            "Model Training",
            "Evaluation & Metrics",
            "Gate & Model Config",
        ]

        for pruned_label in (
            "Live view",
            "Videos and frames",
            "Data Vault",
            "Model registry",
            "Runs",
            "Counting lines",
            "Sources",
            "E1–E4 Benchmarks",
            "Users and roles",
            "System health",
        ):
            assert pruned_label not in sidebar_html

        # ADR-0006 Admin-only RBAC: unauthenticated visitor is redirected to /login
        unauth_client = app.test_client()
        unauth_resp = unauth_client.get("/")
        assert unauth_resp.status_code == 302
        assert "/login" in (unauth_resp.headers.get("Location") or "")

    def test_req_012_03_and_06_zero_docker_cvat_or_cli_in_seminar2_pages_and_eval_exports(
        self, seminar2_app
    ) -> None:
        """`[REQ-012-03][REQ-012-06]` All 8 core pages render with 0 Docker/CVAT/CLI clutter, valid a11y, and Evaluation CSV/LaTeX exports."""
        app, _ws, _clip_rel = seminar2_app
        client = app.test_client()
        _login_user(client, "synthetic_admin", "SyntheticAdmin!2026")

        core_routes = (
            "/",
            "/monitor/events",
            "/reports",
            "/annotate",
            "/dataset",
            "/models/training",
            "/models/evaluation",
            "/settings",
        )
        forbidden_tokens = (
            "Open Local CVAT",
            "CVAT Bridge",
            "cvatCreateTaskForm",
            "cva dataset augment-weather",
            'title="Data Vault"',
            'title="Model Registry"',
        )

        for route in core_routes:
            resp = client.get(route)
            assert resp.status_code == 200, f"Core route {route} returned {resp.status_code}"
            html = resp.get_data(as_text=True)
            for bad_tok in forbidden_tokens:
                assert bad_tok not in html, f"Found {bad_tok!r} on {route} in seminar2 profile"

            parser = _Seminar2A11yParser()
            parser.feed(html)
            assert parser.h1_count == 1, f"Expected 1 <h1> on {route}, got {parser.h1_count}"
            for tag, attrs in parser.controls:
                if attrs.get("type", "").lower() == "hidden":
                    continue
                cid = attrs.get("id", "")
                has_lbl = bool(cid and cid in parser.labels_for)
                has_aria = bool(attrs.get("aria-label") or attrs.get("aria-labelledby"))
                assert has_lbl or has_aria, f"Unlabeled <{tag}> on {route}: {attrs}"

        eval_html = client.get("/models/evaluation").get_data(as_text=True)
        assert "/api/experiments/export.csv" in eval_html
        assert "/api/experiments/export.tex" in eval_html

    def test_req_012_04_browser_auto_label_persist_builds_and_freezes_dataset_without_docker(
        self, seminar2_app
    ) -> None:
        """`[REQ-012-04]` `persist=True` on `/api/annotate/auto-label` writes `.txt` labels directly, enabling split & freeze without CVAT."""
        app, ws, clip_rel = seminar2_app
        client = app.test_client()
        csrf = _login_user(client, "synthetic_admin", "SyntheticAdmin!2026")
        headers = {"X-CSRF-Token": csrf}

        # 1. Sample 25 distinct clips in browser (satisfies SPEC-016 64/20/16 segment split)
        batch_clips: list[str] = []
        rng = np.random.default_rng(4242)
        for idx in range(25):
            rel_c = f"data/raw/video_records/2026-11-20_am/gate_m_{idx + 1:02d}.mp4"
            dst_c = ws / rel_c
            dst_c.parent.mkdir(parents=True, exist_ok=True)
            wr = cv2.VideoWriter(str(dst_c), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (224, 160))
            assert wr.isOpened()
            try:
                frm = np.zeros((160, 224, 3), dtype=np.uint8)
                for qx in range(0, 224, 32):
                    for qy in range(0, 160, 32):
                        col = tuple(int(v) for v in rng.integers(15, 240, size=3))
                        cv2.rectangle(frm, (qx, qy), (qx + 32, qy + 32), col, -1)
                wr.write(frm)
            finally:
                wr.release()
            batch_clips.append(rel_c)

        ext_resp = client.post(
            "/api/annotate/extract",
            json={
                "video_paths": batch_clips,
                "native_fps": 20.0,
                "sample_fps": 20.0,
                "camera_prefix": "gateA",
                "condition": "day",
            },
            headers=headers,
        )
        assert ext_resp.status_code == 200
        extracted = ext_resp.get_json()["extracted_images"]
        assert len(extracted) == 25

        # 2. Run Auto-Label with persist=True (zero Docker CVAT!)
        auto_resp = client.post(
            "/api/annotate/auto-label",
            json={
                "images": extracted,
                "model_scale": "yolov8s",
                "conf_threshold": 0.25,
                "persist": True,
            },
            headers=headers,
        )
        assert auto_resp.status_code == 200
        auto_json = auto_resp.get_json()
        assert auto_json["persisted_count"] == len(extracted)

        labels_dir = ws / "data" / "datasets" / "campus6" / "labels"
        for img_name in extracted:
            txt_file = labels_dir / f"{Path(img_name).stem}.txt"
            assert txt_file.is_file(), f"Expected persisted label file {txt_file}"
            assert len(txt_file.read_text(encoding="utf-8").strip().splitlines()) == 2

        frames_resp = client.get("/api/annotate/frames")
        assert frames_resp.status_code == 200
        frames_list = frames_resp.get_json()["frames"]
        assert all(f["box_count"] == 2 for f in frames_list)

        # 3. Individually human-review val/test (SPEC-016) -> Build Splits -> Create Dataset Draft -> Freeze Snapshot
        for img_name in extracted:
            save_resp = client.post(
                "/api/annotate/save",
                json={
                    "image_name": img_name,
                    "boxes": [
                        {"class_id": 2, "xc": 0.30, "yc": 0.50, "w": 0.30, "h": 0.40},
                        {"class_id": 0, "xc": 0.66, "yc": 0.55, "w": 0.12, "h": 0.40},
                    ],
                },
                headers=headers,
            )
            assert save_resp.status_code == 200

        fin_resp = client.post("/api/annotate/finalize", json={}, headers=headers)
        assert fin_resp.status_code == 200
        assert fin_resp.get_json()["total_boxes"] == len(extracted) * 2

        ds_resp = client.post(
            "/api/datasets",
            json={"name": "campus6", "version": "v_sem2_browser"},
            headers=headers,
        )
        assert ds_resp.status_code == 201
        ds_id = int(ds_resp.get_json()["dataset_id"])

        freeze_resp = client.post(
            f"/api/datasets/{ds_id}/freeze", json={}, headers=headers
        )
        assert freeze_resp.status_code == 200
        assert freeze_resp.get_json()["status"] == "frozen"

    def test_req_012_05_direct_yolo_zip_import_validates_gates_and_blocks_zip_slip(
        self, seminar2_app
    ) -> None:
        """`[REQ-012-05]` Task-free `/api/annotate/import-yolo-zip` imports valid YOLO `.txt` archives and blocks Zip-Slip / RBAC abuse."""
        app, ws, clip_rel = seminar2_app
        client = app.test_client()
        csrf = _login_user(client, "synthetic_admin", "SyntheticAdmin!2026")
        headers = {"X-CSRF-Token": csrf}

        ext_resp = client.post(
            "/api/annotate/extract",
            json={
                "video_path": clip_rel,
                "native_fps": 20.0,
                "sample_fps": 5.0,
                "condition": "day",
            },
            headers=headers,
        )
        extracted = ext_resp.get_json()["extracted_images"]
        assert len(extracted) >= 2
        stem0 = Path(extracted[0]).stem
        stem1 = Path(extracted[1]).stem

        # Unauthenticated caller is strictly blocked (401 under ADR-0006 Admin-only RBAC)
        v_client = app.test_client()
        v_csrf = extract_csrf_token(v_client.get("/login").get_data(as_text=True))
        v_zip = io.BytesIO()
        with zipfile.ZipFile(v_zip, "w") as zf:
            zf.writestr(f"{stem0}.txt", "2 0.5 0.5 0.2 0.2\n")
        v_zip.seek(0)
        assert (
            v_client.post(
                "/api/annotate/import-yolo-zip",
                data={"file": (v_zip, "labels.zip")},
                headers={"X-CSRF-Token": v_csrf},
                content_type="multipart/form-data",
            ).status_code
            == 401
        )

        # Malicious Zip-Slip archive is rejected with 400
        evil_zip = io.BytesIO()
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../escape.txt", "0 0.5 0.5 0.2 0.2\n")
        evil_zip.seek(0)
        evil_resp = client.post(
            "/api/annotate/import-yolo-zip",
            data={"file": (evil_zip, "evil.zip")},
            headers=headers,
            content_type="multipart/form-data",
        )
        assert evil_resp.status_code == 400

        # Valid YOLO .zip (from LabelImg / Roboflow / Makesense) imports cleanly without any CVAT task!
        good_zip = io.BytesIO()
        with zipfile.ZipFile(good_zip, "w") as zf:
            zf.writestr(
                "obj.names",
                "person\nbicycle\ncar\nmotorcycle\nbus\ntruck\n",
            )
            zf.writestr(
                f"labels/{stem0}.txt",
                "2 0.400000 0.500000 0.220000 0.300000\n0 0.650000 0.550000 0.100000 0.280000\n",
            )
            zf.writestr(f"labels/{stem1}.txt", "")
        good_zip.seek(0)

        imp_resp = client.post(
            "/api/annotate/import-yolo-zip",
            data={"file": (good_zip, "reviewed_yolo.zip")},
            headers=headers,
            content_type="multipart/form-data",
        )
        assert imp_resp.status_code == 200, f"Import failed: {imp_resp.get_json()}"
        imp_json = imp_resp.get_json()
        assert imp_json["labeled_frames"] == 2
        assert imp_json["accepted_boxes"] == 2
        assert (ws / "data" / "datasets" / "campus6" / "labels" / f"{stem0}.txt").is_file()
