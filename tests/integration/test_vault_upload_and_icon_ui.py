"""Integration tests for `SPEC-004` (`[REQ-CVA-22]` – `[REQ-CVA-26]`).

Verifies:
  * `[REQ-CVA-22]`: `Admin`-only Data Vault (`/vault`, `/api/vault/assets`, `/api/vault/media`
    with HTTP `206 Partial Content` Range streaming and `403` isolation for `Viewer`).
  * `[REQ-CVA-23]`: Validated multipart video upload (`POST /api/media/upload`) into
    `data/raw/uploads/<YYYY-MM-DD>/` with OpenCV verification & corrupt file cleanup.
  * `[REQ-CVA-24]`: Live camera / phone / CCTV stream frame sampling (`POST /api/annotate/capture-source`)
    into Annotation Studio + COCO auto-labeling + SSRF rejection.
  * `[REQ-CVA-25]` & `[REQ-CVA-26]`: `?clip=` one-click handoff across `/vault` -> `/annotate` & `/`,
    and Icon-First Minimalist UI (`cva-icon-svg`, source-mode pills, zero verbose `.cva-page-subtitle`
    paragraphs, `#cvaWorkspace`-only scroll).
"""

from __future__ import annotations

import io
import re
import shutil
from pathlib import Path

import cv2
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
_CSRF_META_RE = re.compile(r'<meta\s+name="csrf-token"\s+content="([^"]+)"')
_SIDEBAR_BLOCK_RE = re.compile(
    r'<aside\s+id="cvaSidebar"[^>]*>(.*?)</aside>', re.DOTALL
)


class _StubVaultDetector:
    """Deterministic FP32 detector stub."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        return [
            Detection((0.20 * w, 0.35 * h, 0.45 * w, 0.65 * h), 0.93, 2, "car"),
            Detection((0.60 * w, 0.40 * h, 0.72 * w, 0.70 * h), 0.88, 0, "person"),
        ]


def _extract_csrf(html_text: str) -> str:
    m = _CSRF_META_RE.search(html_text)
    assert m is not None
    return m.group(1)


def _login(client, username: str, password: str) -> str:
    page = client.get("/login")
    csrf = _extract_csrf(page.get_data(as_text=True))
    resp = client.post(
        "/login",
        data={"username": username, "password": password, "csrf_token": csrf},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return _extract_csrf(resp.get_data(as_text=True))


def _make_mp4_bytes(tmp_dir: Path, name: str = "gen.mp4", *, frames: int = 8) -> bytes:
    dst = tmp_dir / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (640, 360)
    )
    assert writer.isOpened()
    try:
        for idx in range(frames):
            frame = np.full((360, 640, 3), 45 + idx * 5, dtype=np.uint8)
            cv2.rectangle(frame, (120 + idx * 8, 120), (240 + idx * 8, 220), (60, 200, 120), -1)
            writer.write(frame)
    finally:
        writer.release()
    return dst.read_bytes()


@pytest.fixture()
def vault_env(tmp_path: Path):
    """Isolated repo workspace + SQLite DB + Viewer & Admin users + synthetic webcam source."""
    tmp_repo = tmp_path / "workspace"
    shutil.copytree(REPO_ROOT / "configs", tmp_repo / "configs")
    (tmp_repo / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "README.md", tmp_repo / "data" / "README.md")
    (tmp_repo / "models" / "weights").mkdir(parents=True, exist_ok=True)
    (tmp_repo / "models" / "weights" / "yolov8s.pt").write_bytes(b"coco-fp32-stub")

    raw_session = tmp_repo / "data" / "raw" / "video_records" / "2022-05-17_pm"
    raw_session.mkdir(parents=True, exist_ok=True)
    mp4_bytes = _make_mp4_bytes(tmp_path, "seed_clip.mp4", frames=8)
    (raw_session / "cctv_gateA_01.mp4").write_bytes(mp4_bytes)

    db_file = tmp_path / "test_spec004.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(COUNT_VALIDATIONS_VIEW_SQL))
    factory = build_session_factory(engine)

    with session_scope(factory) as session:
        seed_seminar2_defaults(
            session,
            model_config_path=tmp_repo / "configs" / "model.yaml",
            tracking_config_path=tmp_repo / "configs" / "tracking.yaml",
            counting_lines_config_path=tmp_repo / "configs" / "counting_lines.yaml",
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
            username="admin_test",
            email="admin@ucsy.local",
            password_plaintext="SyntheticAdminPass!03",
            role_name="Admin",
        )

    stub_det = _StubVaultDetector()
    webcam_frames = [
        np.full((360, 640, 3), 70 + i * 10, dtype=np.uint8) for i in range(6)
    ]

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": db_url,
            "REPO_ROOT": str(tmp_repo),
            "DETECTOR_OVERRIDE": stub_det,
            "PRE_ANNOTATOR_OVERRIDE": stub_det,
            "CAPTURE_SOURCE_FACTORY": lambda _uri: IterableFrameSource(
                webcam_frames, fps=10.0
            ),
        }
    )

    yield app, tmp_repo, mp4_bytes

    app.extensions["dashboard_runtime"].shutdown()
    with engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS v_count_validations"))
    Base.metadata.drop_all(engine)
    engine.dispose()


class TestVaultUploadAndIconMinimalistUI:
    """`SPEC-004` integration tests (`[REQ-CVA-22]` – `[REQ-CVA-26]`)."""

    def test_req_cva_22_vault_rbac_and_media_range_preview(self, vault_env) -> None:
        """`[REQ-CVA-22]` Viewer blocked (`403`) on Vault/Upload; Admin browses categories & HTTP 206 media."""
        app, _tmp_repo, _mp4_bytes = vault_env

        # 1. Viewer role: zero Vault / Upload / Stream-Capture access
        v_client = app.test_client()
        v_csrf = _login(v_client, "viewer_test", "SyntheticViewerPass!01")
        v_home = v_client.get("/").get_data(as_text=True)
        sidebar = _SIDEBAR_BLOCK_RE.search(v_home).group(1)
        assert "Data Vault" not in sidebar

        assert v_client.get("/vault").status_code == 403
        assert v_client.get("/api/vault/assets").status_code == 403
        assert (
            v_client.get(
                "/api/vault/media?path=data/raw/video_records/2022-05-17_pm/cctv_gateA_01.mp4"
            ).status_code
            == 403
        )
        assert (
            v_client.post(
                "/api/media/upload",
                data={"video": (io.BytesIO(b"abc"), "test.mp4")},
                headers={"X-CSRF-Token": v_csrf},
                content_type="multipart/form-data",
            ).status_code
            == 403
        )
        assert (
            v_client.post(
                "/api/annotate/capture-source",
                json={"source_uri": "webcam:0"},
                headers={"X-CSRF-Token": v_csrf},
            ).status_code
            == 403
        )

        # 2. Admin role: Vault HTML + paginated API + HTTP 206 Range video stream + path guard
        a_client = app.test_client()
        _login(a_client, "admin_test", "SyntheticAdminPass!03")

        vault_page = a_client.get("/vault")
        assert vault_page.status_code == 200
        vault_html = vault_page.get_data(as_text=True)
        assert "Data Vault" in vault_html
        assert 'id="vaultGrid"' in vault_html

        assets_resp = a_client.get("/api/vault/assets?category=raw_videos")
        assert assets_resp.status_code == 200
        assets_json = assets_resp.get_json()
        assert assets_json["summary"]["raw_videos"] >= 1
        assert assets_json["items"][0]["repo_path"].endswith("cctv_gateA_01.mp4")

        range_resp = a_client.get(
            "/api/vault/media?path=data/raw/video_records/2022-05-17_pm/cctv_gateA_01.mp4",
            headers={"Range": "bytes=0-63"},
        )
        assert range_resp.status_code == 206
        assert len(range_resp.data) == 64

        bad_media = a_client.get("/api/vault/media?path=configs/model.yaml")
        assert bad_media.status_code == 400

    def test_req_cva_23_video_upload_validates_opencv_and_preserves_raw_22_clips(
        self, vault_env
    ) -> None:
        """`[REQ-CVA-23]` Upload `.mp4` into `data/raw/uploads/`, reject corrupt/disallowed files cleanly."""
        app, tmp_repo, mp4_bytes = vault_env
        a_client = app.test_client()
        csrf = _login(a_client, "admin_test", "SyntheticAdminPass!03")
        headers = {"X-CSRF-Token": csrf}

        raw_session = tmp_repo / "data" / "raw" / "video_records" / "2022-05-17_pm"
        before_session_files = sorted(p.name for p in raw_session.glob("*.mp4"))

        # 1. Valid .mp4 upload succeeds (201) under data/raw/uploads/
        up_ok = a_client.post(
            "/api/media/upload",
            data={"video": (io.BytesIO(mp4_bytes), "my_phone_gate_clip.mp4")},
            headers=headers,
            content_type="multipart/form-data",
        )
        assert up_ok.status_code == 201
        up_json = up_ok.get_json()
        assert up_json["repo_path"].startswith("data/raw/uploads/")
        assert up_json["width"] == 640
        assert up_json["height"] == 360
        assert up_json["frame_count"] >= 6
        assert (tmp_repo / up_json["repo_path"]).is_file()

        # Canonical video_records folder MUST remain untouched
        after_session_files = sorted(p.name for p in raw_session.glob("*.mp4"))
        assert after_session_files == before_session_files

        # 2. Corrupt non-video bytes with .mp4 extension must be rejected (400) and cleaned up
        up_corrupt = a_client.post(
            "/api/media/upload",
            data={"video": (io.BytesIO(b"not-a-valid-video-stream"), "broken.mp4")},
            headers=headers,
            content_type="multipart/form-data",
        )
        assert up_corrupt.status_code == 400
        uploads_all = list((tmp_repo / "data" / "raw" / "uploads").rglob("*broken*"))
        assert uploads_all == []

        # 3. Disallowed extension (.exe) must be rejected (400)
        up_exe = a_client.post(
            "/api/media/upload",
            data={"video": (io.BytesIO(mp4_bytes), "malware.exe")},
            headers=headers,
            content_type="multipart/form-data",
        )
        assert up_exe.status_code == 400

    def test_req_cva_24_capture_stream_frames_into_annotation_studio(
        self, vault_env
    ) -> None:
        """`[REQ-CVA-24]` Capture frames from `webcam:0` / stream into Annotation Studio + COCO assist."""
        app, tmp_repo, _mp4_bytes = vault_env
        a_client = app.test_client()
        csrf = _login(a_client, "admin_test", "SyntheticAdminPass!03")
        headers = {"X-CSRF-Token": csrf}

        # SSRF URL must be blocked with 400
        ssrf_resp = a_client.post(
            "/api/annotate/capture-source",
            json={
                "source_uri": "http://169.254.169.254/latest/meta-data/",
                "sample_fps": 5.0,
                "max_frames": 3,
            },
            headers=headers,
        )
        assert ssrf_resp.status_code == 400

        # Capture 3 frames from webcam:0 (sampled at 5 FPS from 10 FPS source -> stride 2 -> 3 frames)
        cap_resp = a_client.post(
            "/api/annotate/capture-source",
            json={
                "source_uri": "webcam:0",
                "sample_fps": 5.0,
                "max_frames": 3,
                "camera_prefix": "webcamA",
                "condition": "day",
            },
            headers=headers,
        )
        assert cap_resp.status_code == 200
        cap_json = cap_resp.get_json()
        assert cap_json["source_kind"] == "webcam"
        imgs = cap_json["extracted_images"]
        assert len(imgs) == 3
        for fname in imgs:
            assert (tmp_repo / "data" / "datasets" / "campus6" / "images" / fname).is_file()

        # Run COCO auto-label on the captured webcam frames
        auto_resp = a_client.post(
            "/api/annotate/auto-label",
            json={"images": imgs, "model_scale": "yolov8s", "conf_threshold": 0.25},
            headers=headers,
        )
        assert auto_resp.status_code == 200
        assert len(auto_resp.get_json()["predictions"][imgs[0]]) == 2

    def test_req_cva_25_and_26_clip_handoff_and_icon_first_minimalist_shell(
        self, vault_env
    ) -> None:
        """`[REQ-CVA-25]` `?clip=` pre-fills `/annotate` & `/`; `[REQ-CVA-26]` Icon-first minimalist UI."""
        app, _tmp_repo, mp4_bytes = vault_env
        a_client = app.test_client()
        csrf = _login(a_client, "admin_test", "SyntheticAdminPass!03")

        up_resp = a_client.post(
            "/api/media/upload",
            data={"video": (io.BytesIO(mp4_bytes), "handoff_clip.mp4")},
            headers={"X-CSRF-Token": csrf},
            content_type="multipart/form-data",
        )
        uploaded_rel = up_resp.get_json()["repo_path"]

        # Handoff to /annotate?clip=... (SPEC-015 [REQ-015-03]: Source Clip only, Upload/Webcam/Phone removed)
        ann_html = a_client.get(f"/annotate?clip={uploaded_rel}").get_data(as_text=True)
        assert uploaded_rel in ann_html
        assert "cva-icon-svg" in ann_html
        assert "Source Clip" in ann_html
        assert 'data-source-mode="upload"' not in ann_html
        assert 'data-source-mode="webcam"' not in ann_html
        assert 'data-source-mode="phone"' not in ann_html
        assert "cva-page-subtitle" not in ann_html

        # Handoff to /?clip=...
        live_html = a_client.get(f"/?clip={uploaded_rel}").get_data(as_text=True)
        assert uploaded_rel in live_html
        assert "cva-icon-svg" in live_html
        assert "cva-page-subtitle" not in live_html

        # Verify Icon-First Minimalist UI across all remaining workspace routes
        for route in ("/vault", "/dataset", "/training", "/settings", "/reports"):
            r_resp = a_client.get(route)
            assert r_resp.status_code == 200, f"Expected 200 on {route}"
            r_html = r_resp.get_data(as_text=True)
            assert "cva-icon-svg" in r_html, f"Missing SVG icons on {route}"
            assert "cva-page-subtitle" not in r_html, f"Found verbose subtitle on {route}"

        # Verify universal live pipeline start accepts uploaded clip cleanly (202 Accepted)
        start_resp = a_client.post(
            "/api/pipeline/start",
            json={"video_source": uploaded_rel},
            headers={"X-CSRF-Token": csrf},
        )
        assert start_resp.status_code == 202
        assert start_resp.get_json()["source_kind"] == "file"
        a_client.post("/api/pipeline/stop", json={}, headers={"X-CSRF-Token": csrf})


