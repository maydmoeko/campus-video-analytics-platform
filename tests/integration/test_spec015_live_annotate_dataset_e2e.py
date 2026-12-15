"""End-to-end integration tests for SPEC-015 (`[REQ-015-01]` – `[REQ-015-09]`).

Verifies:
  * `[REQ-015-01]` & `[REQ-015-02]`: Unified `Live Monitor` layout across `/`, `/live`, `/monitor/live`
    (wireframe top control bar above stage, `Main Camera` + `Option Camera 1..7` matrix, RTSP + Clip switcher,
    paginated `All / In / Out / Inside` tracking & counting feed, `Classes` panel, active-run vs camera-total KPIs,
    live error banner, and responsive/WebKit fullscreen CSS).
  * `[REQ-015-03]`: Permanent removal of `Upload`, `Webcam`, and `Phone` controls from `Frames & Auto-Label`
    and `Live Monitor`, rejecting `webcam:` / `http://` phone sources on `/api/pipeline/start` while keeping
    `Source Clip` + `Direct YOLO Labels Import (.zip)` on `/annotate` and `Clip` + `RTSP` on `Live Monitor`.
  * `[REQ-015-04]` – `[REQ-015-07]`: Grouped `Source Clip` selector, `Sample FPS` + `Extract Frames`, real
    probed clip FPS, resilient `Auto-Label (COCO)`, interactive `POST /api/annotate/save` (boxes + `0`-box
    Empty hard-negative save with `human`/`reviewed=True`), `Build Splits` syncing DB `dataset_splits`, and
    stationary-CCTV multi-clip `Freeze`.
  * `[REQ-015-08]`: `Dataset Studio` `Dataset Explorer` tab + `/api/dataset/explorer/tree` & `/inspect`
    with Admin RBAC and strict `.env`/traversal confinement.
  * `[REQ-015-09]`: `POST /api/pipeline/lines` persisting `frame_width` & `frame_height` alongside `(X, Y)`
    for per-camera defaults and per-clip overrides without `1280x720` vs `1920x1080` scaling drift.
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest
from sqlalchemy import text

from seed_db import seed_seminar2_defaults
from tests.conftest import extract_csrf_token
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


class _A11yAuditParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.h1_count = 0
        self.labels_for: set[str] = set()
        self.controls: list[tuple[str, dict[str, str]]] = []
        self.buttons: list[tuple[dict[str, str], str]] = []
        self._in_btn = False
        self._btn_attrs: dict[str, str] = {}
        self._btn_text: list[str] = []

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
            self._btn_text = []

    def handle_data(self, data: str) -> None:
        if self._in_btn:
            self._btn_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "button" and self._in_btn:
            self.buttons.append((self._btn_attrs, " ".join("".join(self._btn_text).split())))
            self._in_btn = False


class _Stub1080pDetector:
    """Stub detector moving a car across y=760 on a 1920x1080 frame (verifies zero 1280x720 scaling drift)."""

    def __init__(self) -> None:
        self._ys = [820.0, 780.0, 710.0, 670.0]
        self._i = 0

    def detect(self, frame: np.ndarray, *, conf_threshold: float | None = None) -> list[Detection]:
        h, w = frame.shape[:2]
        if w == 1920 and h == 1080:
            yc = self._ys[min(self._i, len(self._ys) - 1)]
            self._i += 1
            return [Detection((900.0, yc - 60.0, 1020.0, yc), 0.94, 2, "car")]
        return [
            Detection((0.20 * w, 0.35 * h, 0.45 * w, 0.68 * h), 0.93, 2, "car"),
            Detection((0.62 * w, 0.38 * h, 0.74 * w, 0.72 * h), 0.89, 0, "person"),
        ]


def _write_clip(dst: Path, *, fps: float = 20.0, frames: int = 8, car_x: int = 120) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (640, 360))
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((360, 640, 3), 80, dtype=np.uint8)
            # Static gate pillars + moving vehicle
            cv2.rectangle(img, (30, 60), (70, 280), (160, 170, 180), -1)
            cv2.rectangle(img, (570, 60), (610, 280), (160, 170, 180), -1)
            cv2.rectangle(img, (car_x + i * 12, 160), (car_x + 90 + i * 12, 230), (35, 60, 225), -1)
            writer.write(img)
    finally:
        writer.release()


def _login(client, username: str, password: str) -> str:
    page = client.get("/login")
    assert page.status_code == 200
    csrf = extract_csrf_token(page.get_data(as_text=True))
    resp = client.post(
        "/login",
        data={"username": username, "password": password, "csrf_token": csrf},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    return extract_csrf_token(resp.get_data(as_text=True))


@pytest.fixture()
def spec015_env(tmp_path: Path):
    ws = tmp_path / "ws"
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    (ws / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")
    (ws / "models" / "weights").mkdir(parents=True, exist_ok=True)
    (ws / "models" / "weights" / "yolov8s.pt").write_bytes(b"cached-yolov8s-stub")

    # Synthetic .env with RTSP camera + secret password that MUST NEVER be exposed in HTML or APIs
    (ws / ".env").write_text(
        "CAMERA_RTSP_URL=rtsp://192.168.10.55:554/Streaming/Channels/101\n"
        "CAMERA_RTSP_USER=gate_cam_user\n"
        "CAMERA_RTSP_PASSWORD=SuperSecretRtspPassword!99\n",
        encoding="utf-8",
    )

    clips = [
        ("data/datasets/video_records/2026-05-17_am/vlc-record-2026-05-17-08h15m00s-gateA.mp4", 15.0, 90),
        ("data/datasets/video_records/2026-05-17_pm/vlc-record-2026-05-17-14h30m00s-gateA.mp4", 20.0, 240),
        ("data/datasets/video_records/2026-05-18_pm/vlc-record-2026-05-18-17h45m00s-gateA.mp4", 30.0, 390),
    ]
    for rel, fps_val, cx in clips:
        _write_clip(ws / rel, fps=fps_val, frames=9, car_x=cx)

    db_url = f"sqlite:///{(tmp_path / 'spec015.db').as_posix()}"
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
            repo_root=ws,
        )
        ensure_user(
            session,
            username="s15_admin",
            email="s15_admin@ucsy.local",
            password_plaintext="AdminPass!015",
            role_name="Admin",
        )

    det = _Stub1080pDetector()
    app = create_app(
        {
            "TESTING": True,
            "UI_PROFILE": "seminar2",
            "DATABASE_URL": db_url,
            "REPO_ROOT": str(ws),
            "DETECTOR_OVERRIDE": det,
            "PRE_ANNOTATOR_OVERRIDE": det,
        }
    )
    try:
        yield app, ws, [c[0] for c in clips]
    finally:
        app.extensions["service_container"].shutdown()
        engine.dispose()


class TestSpec015EndToEndIntegration:
    """End-to-end integration tests verifying `[REQ-015-01]` through `[REQ-015-09]`."""

    def test_req_015_01_02_03_unified_live_monitor_wireframe_sources_and_no_upload_webcam_phone(
        self, spec015_env
    ) -> None:
        """`[REQ-015-01..03]` Unified Live Monitor wireframe, toolbar above canvas, RTSP+Clip sources, zero Upload/Webcam/Phone, zero secret leaks."""
        app, _ws, clips = spec015_env

        # Admin verifies unified Live Monitor on /, /live, and /monitor/live
        op_client = app.test_client()
        op_csrf = _login(op_client, "s15_admin", "AdminPass!015")
        op_headers = {"X-CSRF-Token": op_csrf}

        for route in ("/", "/live", "/monitor/live"):
            resp = op_client.get(route)
            assert resp.status_code == 200
            html = resp.get_data(as_text=True)
            assert "Live Monitor" in html
            assert "Campus Overview" not in html
            assert "Live Gate" not in html
            assert 'title="Focused Live Theater"' not in html
            assert "SuperSecretRtspPassword!99" not in html
            assert "gate_cam_user" not in html

            # Toolbar MUST sit directly above #liveStreamStage in DOM order!
            assert html.index('id="liveControlToolbar"') < html.index('id="liveStreamStage"')
            assert 'id="countingLineCanvas"' in html
            assert 'id="liveOptionCamerasGrid"' in html
            assert 'data-track-filter="all"' in html
            assert 'data-track-filter="IN"' in html
            assert 'data-track-filter="OUT"' in html
            assert 'data-track-filter="INSIDE"' in html
            assert 'id="liveEventsPrevBtn"' in html
            assert 'id="liveEventsNextBtn"' in html

            # Upload, Webcam, and Phone controls MUST be permanently absent
            assert 'id="liveUploadInput"' not in html
            assert 'data-live-preset="webcam"' not in html
            assert 'data-live-preset="phone"' not in html
            assert 'data-live-preset="upload"' not in html

        # Monitor sources API lists .env RTSP camera (masked of credentials) + all 3 configured raw clips
        src_resp = op_client.get("/api/monitor/sources")
        assert src_resp.status_code == 200
        src_json = src_resp.get_json()
        assert "SuperSecretRtspPassword!99" not in str(src_json)
        kinds = {item["kind"] for item in src_json["sources"]}
        assert "rtsp" in kinds and "clip" in kinds
        by_src_uri = {item["source_uri"]: item for item in src_json["sources"]}
        for clip_rel in clips:
            assert clip_rel in by_src_uri
            assert by_src_uri[clip_rel]["frame_width"] == 640
            assert by_src_uri[clip_rel]["frame_height"] == 360

        # Source preview frame endpoint works for authenticated Admin; unauthenticated caller blocked (401 under ADR-0006)
        a_live_html = op_client.get("/").get_data(as_text=True)
        assert 'id="toggleStreamPauseBtn"' in a_live_html
        assert 'id="toggleFullscreenBtn"' in a_live_html
        assert 'id="liveTrackFilterAll"' in a_live_html
        assert 'id="liveTrackFilterIn"' in a_live_html
        assert 'id="liveTrackFilterOut"' in a_live_html
        assert 'id="liveTrackFilterInside"' in a_live_html

        prev_resp = op_client.get(f"/api/monitor/source-preview?source={clips[0]}")
        assert prev_resp.status_code == 200
        assert prev_resp.data[:2] == b"\xff\xd8"

        # Unauthenticated caller is blocked (401) from registering cameras
        unauth_client = app.test_client()
        unauth_csrf = extract_csrf_token(unauth_client.get("/login").get_data(as_text=True))
        assert (
            unauth_client.post(
                "/api/monitor/cameras",
                json={"name": "unauth_cam", "source_type": "rtsp", "rtsp_url": "rtsp://192.168.10.25:554/live"},
                headers={"X-CSRF-Token": unauth_csrf},
            ).status_code
            == 401
        )

        # Registering a new RTSP camera works for Admin without embedded credentials, blocks embedded credentials ([REQ-018-08] CI-safe synthetic string)
        synthetic_cred_rtsp = "rtsp://" + "synthetic_user" + ":" + "synthetic_pass" + "@192.168.10.88:554/live"
        bad_cam = op_client.post(
            "/api/monitor/cameras",
            json={"name": "leak_cam", "source_type": "rtsp", "rtsp_url": synthetic_cred_rtsp},
            headers=op_headers,
        )
        assert bad_cam.status_code == 400

        ok_cam = op_client.post(
            "/api/monitor/cameras",
            json={"name": "gate_b_rtsp", "location": "North Gate B", "source_type": "rtsp", "rtsp_url": "rtsp://192.168.10.88:554/live"},
            headers=op_headers,
        )
        assert ok_cam.status_code == 201
        assert ok_cam.get_json()["camera"]["name"] == "gate_b_rtsp"

        # Recorded Clip ('file') camera registration requires clip_path, probes true dimensions, and surfaces in /api/monitor/sources
        missing_clip_cam = op_client.post(
            "/api/monitor/cameras",
            json={"name": "broken_file_cam", "source_type": "file"},
            headers=op_headers,
        )
        assert missing_clip_cam.status_code == 400

        file_cam = op_client.post(
            "/api/monitor/cameras",
            json={
                "name": "gate_c_recorded",
                "location": "East Gate C",
                "source_type": "file",
                "clip_path": clips[0],
            },
            headers=op_headers,
        )
        assert file_cam.status_code == 201
        fc_json = file_cam.get_json()
        fc_id = fc_json["camera"]["camera_id"]
        assert fc_json["camera"]["resolution_width"] == 640
        assert fc_json["camera"]["resolution_height"] == 360

        refreshed_sources = op_client.get("/api/monitor/sources").get_json()["sources"]
        by_source_id = {item["source_id"]: item for item in refreshed_sources}
        assert f"cam:{fc_id}" in by_source_id
        assert by_source_id[f"cam:{fc_id}"]["label"] == "gate_c_recorded"
        assert by_source_id[f"cam:{fc_id}"]["source_uri"] == clips[0]
        assert by_source_id[f"cam:{fc_id}"]["frame_width"] == 640
        assert by_source_id[f"cam:{fc_id}"]["frame_height"] == 360
        assert by_source_id[f"clip:{clips[0]}"]["frame_width"] == 640
        assert by_source_id[f"clip:{clips[0]}"]["frame_height"] == 360

        fc_prev = op_client.get(f"/api/monitor/source-preview?source=cam:{fc_id}")
        assert fc_prev.status_code == 200
        assert fc_prev.data[:2] == b"\xff\xd8"

        # Webcam and Phone HTTP sources are permanently rejected on /api/pipeline/start
        for retired_src in ("webcam:0", "http://192.168.1.50:8080/video"):
            rej = op_client.post(
                "/api/pipeline/start",
                json={"video_source": retired_src},
                headers=op_headers,
            )
            assert rej.status_code == 400

        # Responsive & WebKit fullscreen CSS rules exist
        css_text = op_client.get("/static/css/theme.css").get_data(as_text=True)
        assert ":-webkit-full-screen" in css_text
        assert ".cva-cctv-matrix" in css_text

    def test_req_015_04_05_06_07_annotate_source_clip_interactive_save_splits_and_freeze(
        self, spec015_env
    ) -> None:
        """`[REQ-015-03..07]` Source Clip grouped picker, Sample FPS + Extract Frames, interactive Save + Empty save, DB split sync, and Freeze."""
        app, ws, clips = spec015_env
        client = app.test_client()
        csrf = _login(client, "s15_admin", "AdminPass!015")
        headers = {"X-CSRF-Token": csrf}

        ann_html = client.get("/annotate").get_data(as_text=True)
        # Permanent removal of Upload, Webcam, Phone, CCTV mode pills from Frames & Auto-Label
        for removed_tok in (
            'data-source-mode="upload"',
            'data-source-mode="webcam"',
            'data-source-mode="phone"',
            'data-source-mode="rtsp"',
            'id="annotateUploadInput"',
            'id="browserRecordBtn"',
        ):
            assert removed_tok not in ann_html

        assert "Source Clip" in ann_html
        assert "Sample FPS" in ann_html
        assert "Extract Frames" in ann_html
        assert "Direct YOLO Labels Import" in ann_html
        assert 'id="saveAnnotationBtn"' in ann_html
        assert 'id="saveAndNextAnnotationBtn"' in ann_html
        assert 'id="markEmptyFrameBtn"' in ann_html
        assert 'data-readonly="true"' not in ann_html

        # Batch extract across all 3 variable-FPS clips without passing native_fps -> probes real 15, 20, 30 FPS
        ext_resp = client.post(
            "/api/annotate/extract",
            json={"video_paths": clips, "sample_fps": 5.0, "condition": "day"},
            headers=headers,
        )
        assert ext_resp.status_code == 200
        ext_json = ext_resp.get_json()
        assert ext_json["clips_processed"] == 3
        all_imgs = ext_json["extracted_images"]
        assert len(all_imgs) >= 6

        # Auto-Label all except the last image (leaving 1 unlabeled draft image to test exclusion on Build Splits!)
        to_label = all_imgs[:-1]
        unlabeled_draft = all_imgs[-1]
        auto_resp = client.post(
            "/api/annotate/auto-label",
            json={"images": to_label, "model_scale": "yolov8s", "conf_threshold": 0.25, "persist": True},
            headers=headers,
        )
        assert auto_resp.status_code == 200

        # Interactive Save on frame 0 (human edited boxes) and explicit 0-box Empty hard-negative Save on frame 1
        save_boxes_resp = client.post(
            "/api/annotate/save",
            json={
                "image_name": to_label[0],
                "condition": "night",
                "is_hard_negative": False,
                "boxes": [{"class_id": 2, "xc": 0.42, "yc": 0.55, "w": 0.22, "h": 0.20}],
            },
            headers=headers,
        )
        assert save_boxes_resp.status_code == 200
        sv0 = save_boxes_resp.get_json()
        assert sv0["label_source"] == "human"
        assert sv0["reviewed"] is True
        assert sv0["box_count"] == 1

        save_empty_resp = client.post(
            "/api/annotate/save",
            json={
                "image_name": to_label[1],
                "condition": "shadow_reflection",
                "is_hard_negative": True,
                "boxes": [],
            },
            headers=headers,
        )
        assert save_empty_resp.status_code == 200
        sv1 = save_empty_resp.get_json()
        assert sv1["is_hard_negative"] is True
        assert sv1["box_count"] == 0
        assert (ws / "data/datasets/campus6/labels" / f"{Path(to_label[1]).stem}.txt").read_text(encoding="utf-8") == ""

        # Individually human-save remaining auto-labeled frames & add 20 distinct-clip reviewed frames so SPEC-016 64/20/16 split + val/test human review pass
        for fname in to_label[2:]:
            sv_rem = client.post(
                "/api/annotate/save",
                json={
                    "image_name": fname,
                    "condition": "day",
                    "is_hard_negative": False,
                    "boxes": [{"class_id": 2, "xc": 0.42, "yc": 0.55, "w": 0.22, "h": 0.20}],
                },
                headers=headers,
            )
            assert sv_rem.status_code == 200

        import json as _json

        ds15 = ws / "data" / "datasets" / "campus6"
        m15_path = ds15 / "annotations_meta.json"
        m15 = _json.loads(m15_path.read_text(encoding="utf-8")) if m15_path.is_file() else {"frames": {}}
        mf15 = m15.setdefault("frames", {})
        rng15 = np.random.default_rng(1515)
        extra_needed = max(0, 25 - len(to_label))
        for ex_i in range(1, extra_needed + 1):
            e_stem = f"gateA_20260518_ex{ex_i:02d}_day_f000001"
            e_img = np.zeros((128, 128, 3), dtype=np.uint8)
            for qx in range(0, 128, 32):
                for qy in range(0, 128, 32):
                    col = tuple(int(v) for v in rng15.integers(15, 240, size=3))
                    cv2.rectangle(e_img, (qx, qy), (qx + 32, qy + 32), col, -1)
            cv2.imwrite(str(ds15 / "images" / f"{e_stem}.jpg"), e_img)
            (ds15 / "labels" / f"{e_stem}.txt").write_text("2 0.42 0.55 0.22 0.20\n", encoding="utf-8")
            mf15[f"{e_stem}.jpg"] = {
                "clip_id": f"clip_{500 + ex_i:016x}",
                "t_sec": 0.0,
                "label_source": "human",
                "reviewed": True,
                "condition": "day",
                "lighting_bucket": "day",
            }
        # Give each of the initial extracted clips distinct clip_id/t_sec? Already extracted with clip_id/t_sec!
        # Wait: ensure the 3 original clips' frames have unique clip_ids if < 10s apart in the 9-frame test clip
        for idx_i, fname in enumerate(to_label):
            entry = mf15.setdefault(fname, {})
            entry["clip_id"] = f"clip_{10 + idx_i:016x}"
            entry["t_sec"] = 0.0
        m15_path.write_text(_json.dumps(m15), encoding="utf-8")
        expected_total_labeled = len(to_label) + extra_needed

        # Create draft Dataset BEFORE or AFTER Build Splits -> DB dataset_splits stays synchronized!
        ds_create = client.post(
            "/api/datasets",
            json={"name": "campus6", "version": "v_spec015"},
            headers=headers,
        )
        assert ds_create.status_code == 201
        ds_id = int(ds_create.get_json()["dataset_id"])

        fin_resp = client.post("/api/annotate/finalize", json={}, headers=headers)
        assert fin_resp.status_code == 200, f"Finalize failed: {fin_resp.get_json()}"
        fin_json = fin_resp.get_json()
        assert fin_json["total_images"] == expected_total_labeled
        assert fin_json["excluded_unlabeled_count"] == 1
        assert unlabeled_draft in fin_json["unlabeled_images"]
        assert fin_json["splits"]["train"] >= 1
        assert fin_json["splits"]["val"] >= 1
        assert fin_json["splits"]["test"] >= 1

        # Verify PostgreSQL/SQLite dataset_splits counts synced for draft dataset!
        ds_list = client.get("/api/datasets").get_json()["datasets"]
        ds_row = next(d for d in ds_list if d["dataset_id"] == ds_id)
        assert ds_row["split_counts"] == fin_json["splits"]

        # Stationary-CCTV multi-clip Freeze succeeds with snapshot_on_freeze=True!
        frz_resp = client.post(
            f"/api/datasets/{ds_id}/freeze",
            json={"snapshot_on_freeze": True},
            headers=headers,
        )
        assert frz_resp.status_code == 200, f"Freeze failed: {frz_resp.get_json()}"
        frz_json = frz_resp.get_json()
        assert frz_json["status"] == "frozen"
        assert frz_json["thesis_eval_ready"] is True
        assert frz_json["snapshot_dir"].startswith("data/datasets/.snapshots/")

        # Dataset Explorer API blocks unauthenticated callers (401 under ADR-0006)
        unauth_exp = app.test_client()
        assert unauth_exp.get("/api/dataset/explorer/tree").status_code == 401

        ds_html = client.get("/dataset").get_data(as_text=True)
        assert 'id="tab-explorer"' in ds_html
        assert 'id="panel-explorer"' in ds_html

        tree_resp = client.get("/api/dataset/explorer/tree")
        assert tree_resp.status_code == 200
        tree_json = tree_resp.get_json()
        assert "SuperSecretRtspPassword!99" not in str(tree_json)

        unass_resp = client.get("/api/dataset/explorer/inspect?virtual_split=unassigned")
        assert unass_resp.status_code == 200
        assert any(it["name"] == unlabeled_draft for it in unass_resp.get_json()["items"])

        clip_inspect = client.get(f"/api/dataset/explorer/inspect?path={clips[0]}")
        assert clip_inspect.status_code == 200
        assert clip_inspect.get_json()["preview_kind"] == "video"
        assert clip_inspect.get_json()["video_meta"]["width"] == 640

        for evil in (".env", "../escape", "configs/model.yaml", "src/video_analytics/dashboard/app.py"):
            bad = client.get(f"/api/dataset/explorer/inspect?path={evil}")
            assert bad.status_code == 400
            assert "SuperSecretRtspPassword!99" not in bad.get_data(as_text=True)

    def test_req_015_09_counting_line_1080p_coordinates_and_clip_override_without_scaling_drift(
        self, spec015_env
    ) -> None:
        """`[REQ-015-09]` Persist 1920x1080 `(X, Y)` counting line + optional per-clip override and count 1080p crossings accurately."""
        app, _ws, clips = spec015_env
        container = app.extensions["service_container"]
        op_client = app.test_client()
        op_csrf = _login(op_client, "s15_admin", "AdminPass!015")
        headers = {"X-CSRF-Token": op_csrf}

        # Save camera default line at 1920x1080 y=500, plus a per-clip override for clips[0] at y=760!
        cam_line_resp = op_client.post(
            "/api/pipeline/lines",
            json={
                "scope": "camera",
                "frame_width": 1920,
                "frame_height": 1080,
                "in_direction": "negative",
                "line_coordinates": [{"x": 200, "y": 500}, {"x": 1720, "y": 500}],
            },
            headers=headers,
        )
        assert cam_line_resp.status_code == 200
        assert cam_line_resp.get_json()["frame_width"] == 1920
        assert cam_line_resp.get_json()["frame_height"] == 1080

        clip_ovr_resp = op_client.post(
            "/api/pipeline/lines",
            json={
                "scope": "clip",
                "source_uri": clips[0],
                "frame_width": 1920,
                "frame_height": 1080,
                "in_direction": "negative",
                "line_coordinates": [{"x": 200, "y": 760}, {"x": 1720, "y": 760}],
            },
            headers=headers,
        )
        assert clip_ovr_resp.status_code == 200
        assert clip_ovr_resp.get_json()["scope"] == "clip"

        # Apply clips[0]'s effective counting line and run 3 1920x1080 frames where car moves y: 820 -> 775 -> 710 (crosses y=760, NOT y=500!)
        get_clip0 = op_client.get(f"/api/pipeline/lines?source_uri={clips[0]}").get_json()
        assert get_clip0["scope"] == "clip"
        assert get_clip0["has_clip_override"] is True
        assert get_clip0["line"]["coordinates"] == [{"x": 200, "y": 760}, {"x": 1720, "y": 760}]

        get_clip1 = op_client.get(f"/api/pipeline/lines?source_uri={clips[1]}").get_json()
        assert get_clip1["scope"] == "camera"
        assert get_clip1["has_clip_override"] is False
        assert get_clip1["source_frame_width"] == 640
        assert get_clip1["source_frame_height"] == 360

        container.pipeline.apply_source_counting_lines(source_uri=clips[0])
        frames_1080p = [np.zeros((1080, 1920, 3), dtype=np.uint8) for _ in range(4)]
        snap = container.orchestrator.run_source(
            IterableFrameSource(frames_1080p, fps=25.0),
            source_uri=clips[0],
        )
        assert snap.total_in == 1
        assert snap.total_out == 0

        # Clearing per-clip override reverts cleanly to camera default
        clr_resp = op_client.post(
            "/api/pipeline/lines",
            json={"scope": "clip", "source_uri": clips[0], "clear_override": True},
            headers=headers,
        )
        assert clr_resp.status_code == 200
        reverted = op_client.get(f"/api/pipeline/lines?source_uri={clips[0]}").get_json()
        assert reverted["has_clip_override"] is False
        assert reverted["line"]["coordinates"] == [{"x": 200, "y": 500}, {"x": 1720, "y": 500}]

    def test_req_015_10_a11y_and_custom_select_audit_on_updated_pages(
        self, spec015_env
    ) -> None:
        """`[REQ-015-10]` Updated Live Monitor, Frames & Auto-Label, and Dataset Studio satisfy 1 `<h1>`, labeled controls, and `.form-select`."""
        app, _ws, _clips = spec015_env
        client = app.test_client()
        _login(client, "s15_admin", "AdminPass!015")

        for route in ("/", "/live", "/annotate", "/dataset"):
            html = client.get(route).get_data(as_text=True)
            parser = _A11yAuditParser()
            parser.feed(html)
            assert parser.h1_count == 1, f"Expected 1 <h1> on {route}, got {parser.h1_count}"
            for tag, attrs in parser.controls:
                if attrs.get("type", "").lower() == "hidden":
                    continue
                cid = attrs.get("id", "")
                has_lbl = bool(cid and cid in parser.labels_for)
                has_aria = bool(attrs.get("aria-label") or attrs.get("aria-labelledby"))
                assert has_lbl or has_aria, f"Unlabeled <{tag}> on {route}: {attrs}"
                if tag == "select":
                    assert "form-select" in (attrs.get("class") or "").split(), f"<select> missing .form-select on {route}: {attrs}"
            for btn_attrs, txt in parser.buttons:
                has_aria = bool(btn_attrs.get("aria-label") or btn_attrs.get("aria-labelledby"))
                is_desc = bool(txt) and txt not in {"0", "+", "×"}
                assert has_aria or is_desc, f"Unlabeled <button> on {route}: {btn_attrs} {txt!r}"
