"""Integration & unit tests for SPEC-007: Data Studio UX Ergonomics & I/O Performance Optimization.

Covers:
  * `[REQ-007-01]`: Videos & Frames bulk raw-clip scan/import (folder-grouped, idempotent, Admin RBAC)
    + structured Time Block/Condition selectors + direct Annotation links + cached clip listing.
  * `[REQ-007-02]`: Data Vault disk-cached 320px JPEG thumbnails (`GET /api/vault/thumb`), path traversal
    confinement, `Cache-Control: private`, tier filtering (`campus6` / `legacy_crop`), readable video labels,
    and decoupled filesystem index cache.
  * `[REQ-007-03]`: Dataset Studio real ARIA tab panels, weather split status, dynamic GPU wording,
    and elimination of unused `build_stats_payload()` DB query.
  * `[REQ-007-04]`: Annotation Studio visible form labels, dynamic host precision badge, workspace-first
    8/4 QA layout, searchable/paginated frame queue, keyboard nav, and unlabeled-only Batch Auto-Label guard.
  * `[REQ-007-05]`: Pinned sidebar hardware footer (`.cva-sidebar-scroll` + `.cva-sidebar-hw-card`) and
    friendly non-CUDA laptop hardware detection (`cpu_short_name`, `display_gpu_name`, `ram_installed_gb`).
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import sys

import cv2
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
from video_analytics.common.hardware import (  # noqa: E402
    build_hardware_profile,
    detect_host_hardware,
)
from video_analytics.dashboard import create_app  # noqa: E402
from video_analytics.dashboard.auth import ensure_user  # noqa: E402
from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)

_CSRF_RE = re.compile(r'<meta\s+name="csrf-token"\s+content="([^"]+)"')
_SIDEBAR_RE = re.compile(r'<aside\s+id="cvaSidebar"[^>]*>(.*?)</aside>', re.DOTALL)


def _write_clip(dst: Path, *, frames: int = 8, tint: int = 60) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (320, 180))
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((180, 320, 3), min(255, tint + i * 12), dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()


def _write_jpg(dst: Path, *, w: int = 640, h: int = 360) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((h, w, 3), 140, dtype=np.uint8)
    cv2.imwrite(str(dst), img)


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
def data_ux_env(tmp_path: Path):
    ws = tmp_path / "ws"
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    (ws / "data" / "datasets" / "campus6" / "images").mkdir(parents=True, exist_ok=True)
    (ws / "data" / "datasets" / "campus6" / "labels").mkdir(parents=True, exist_ok=True)
    (ws / "data" / "datasets" / "campus6" / "splits").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")

    # 2 Gate A CCTV clips in one session folder + 1 upload clip
    clip1_rel = "data/raw/video_records/2022-05-17_pm/vlc-record-2022-05-17-16h57m48s-cam.mp4"
    clip2_rel = "data/raw/video_records/2022-05-17_pm/vlc-record-2022-05-17-17h02m15s-cam.mp4"
    up_rel = "data/raw/uploads/2026-11-12/214715_cam_capture.mp4"
    _write_clip(ws / clip1_rel, tint=70)
    _write_clip(ws / clip2_rel, tint=110)
    _write_clip(ws / up_rel, tint=90)

    # Campus6 frames + synthetic night frame + legacy classification crop
    c6_day = "data/datasets/campus6/images/gateA_20220517_cam01_day_f000000.jpg"
    c6_night = "data/datasets/campus6/images/gateA_20220517_cam01_day_f000000_syn_night.jpg"
    _write_jpg(ws / c6_day)
    _write_jpg(ws / c6_night)
    (ws / "data/datasets/campus6/labels/gateA_20220517_cam01_day_f000000.txt").write_text(
        "2 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    (ws / "data/datasets/campus6/splits/train.txt").write_text(
        f"{c6_day}\n{c6_night}\n", encoding="utf-8"
    )
    (ws / "data/datasets/campus6/splits/val.txt").write_text("", encoding="utf-8")
    (ws / "data/datasets/campus6/splits/test.txt").write_text("", encoding="utf-8")
    _write_jpg(ws / "data/raw/legacy_classification_crops/train/images/leg_tr_01.jpg", w=160, h=120)

    # Synthetic .env in isolated temp dir for path traversal negative check
    (ws / ".env").write_text("SYNTHETIC_DUMMY=1\n", encoding="utf-8")

    db_url = f"sqlite:///{(tmp_path / 'ux_perf.db').as_posix()}"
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
            username="ux_admin",
            email="ux_admin@ucsy.local",
            password_plaintext="UxAdminPass!99",
            role_name="Admin",
        )
        ensure_user(
            session,
            username="ux_operator",
            email="ux_operator@ucsy.local",
            password_plaintext="UxOperatorPass!99",
            role_name="Operator",
        )
        ensure_user(
            session,
            username="ux_viewer",
            email="ux_viewer@ucsy.local",
            password_plaintext="UxViewerPass!99",
            role_name="Viewer",
        )

    app = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
    yield app, ws, clip1_rel, c6_day
    app.extensions["dashboard_runtime"].shutdown()
    engine.dispose()


class TestSpec007DataStudioUXAndPerf:
    """Red -> Green verification suite for `[REQ-007-01..05]`."""

    def test_req_007_01_bulk_scan_raw_clips_idempotent_and_rbac(self, data_ux_env) -> None:
        """`[REQ-007-01]` Bulk scan groups raw clips by folder idempotently under Admin RBAC and upgrades Videos UI."""
        app, _ws, clip1_rel, _c6_day = data_ux_env

        # Non-admin roles blocked (403)
        for uname, pwd in (("ux_viewer", "UxViewerPass!99"), ("ux_operator", "UxOperatorPass!99")):
            c = app.test_client()
            csrf = _login(c, uname, pwd)
            assert (
                c.post("/api/data/sessions/scan", json={}, headers={"X-CSRF-Token": csrf}).status_code
                == 403
            )

        a_client = app.test_client()
        a_csrf = _login(a_client, "ux_admin", "UxAdminPass!99")
        headers = {"X-CSRF-Token": a_csrf}

        # Before scan: /data/videos surfaces 3 unindexed clips and structured selects
        pre_html = a_client.get("/data/videos").get_data(as_text=True)
        assert 'id="scanRawClipsBtn"' in pre_html
        assert '<select id="sessionBlockInput"' in pre_html
        assert '<select id="sessionCondInput"' in pre_html

        # First scan registers 2 sessions (2022-05-17_pm with 2 clips, 2026-11-12 with 1 clip)
        scan1 = a_client.post("/api/data/sessions/scan", json={}, headers=headers)
        assert scan1.status_code == 200
        d1 = scan1.get_json()
        assert d1["registered_clips"] == 3
        assert d1["skipped_clips"] == 0
        assert d1["sessions_touched"] == 2

        # Second scan is strictly idempotent
        scan2 = a_client.post("/api/data/sessions/scan", json={}, headers=headers)
        assert scan2.status_code == 200
        d2 = scan2.get_json()
        assert d2["registered_clips"] == 0
        assert d2["skipped_clips"] == 3

        # Verify session grouping & direct Sample link in rendered HTML
        sessions = a_client.get("/api/data/sessions").get_json()["sessions"]
        pm_sess = next(s for s in sessions if s["session_code"] == "2022-05-17_pm")
        assert len(pm_sess["clips"]) == 2
        assert pm_sess["time_block"] == "afternoon"

        post_html = a_client.get("/data/videos").get_data(as_text=True)
        assert "2022-05-17_pm" in post_html
        assert f"/data/annotation?clip={clip1_rel}" in post_html or "clip=" in post_html

    def test_req_007_02_vault_thumb_caching_path_guard_and_tier_filter(self, data_ux_env) -> None:
        """`[REQ-007-02]` Disk-cached JPEG thumbnails, traversal guards, tier filters, readable labels, and decoupled FS cache."""
        app, ws, clip1_rel, c6_day = data_ux_env
        runtime = app.extensions["dashboard_runtime"]

        # Viewer blocked (403)
        v_client = app.test_client()
        _login(v_client, "ux_viewer", "UxViewerPass!99")
        assert v_client.get(f"/api/vault/thumb?path={clip1_rel}").status_code == 403

        a_client = app.test_client()
        _login(a_client, "ux_admin", "UxAdminPass!99")

        # Video poster thumbnail returns valid JPEG, private cache header, and writes under data/interim/vault_thumbs/
        v_thumb = a_client.get(f"/api/vault/thumb?path={clip1_rel}")
        assert v_thumb.status_code == 200
        assert v_thumb.mimetype == "image/jpeg"
        assert v_thumb.data[:2] == b"\xff\xd8"
        assert "private" in (v_thumb.headers.get("Cache-Control") or "").lower()
        thumb_dir = ws / "data" / "interim" / "vault_thumbs"
        assert thumb_dir.is_dir() and len(list(thumb_dir.glob("*.jpg"))) >= 1

        # Image resized thumbnail returns valid <=320px JPEG
        i_thumb = a_client.get(f"/api/vault/thumb?path={c6_day}")
        assert i_thumb.status_code == 200
        assert i_thumb.data[:2] == b"\xff\xd8"
        arr = cv2.imdecode(np.frombuffer(i_thumb.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr is not None and arr.shape[1] <= 320

        # Traversal & forbidden targets blocked with 400
        for bad in (".env", "../escape.mp4", "data/raw/../../.env", "configs/model.yaml"):
            assert a_client.get(f"/api/vault/thumb?path={bad}").status_code == 400

        # Readable clip label & thumb_url in raw_videos + tier filtering in train_data
        raw_res = a_client.get("/api/vault/assets?category=raw_videos").get_json()
        vlc_item = next(it for it in raw_res["items"] if "16h57m48s" in it["name"])
        assert vlc_item["thumb_url"].startswith("/api/vault/thumb?path=")
        assert "16:57:48" in vlc_item["display_label"]

        all_train = a_client.get("/api/vault/assets?category=train_data&tier=all").get_json()
        c6_only = a_client.get("/api/vault/assets?category=train_data&tier=campus6").get_json()
        leg_only = a_client.get("/api/vault/assets?category=train_data&tier=legacy_crop").get_json()
        assert all_train["total"] == 3
        assert c6_only["total"] == 2
        assert leg_only["total"] == 1
        assert all(it["dataset_tier"] == "campus6" for it in c6_only["items"])
        assert all(it["dataset_tier"] == "legacy_crop" for it in leg_only["items"])

        # Decoupled FS cache: querying trained_models must preserve warm FS cache timestamp
        ts_before = runtime.vault._cached_at
        assert ts_before > 0
        trained_res = a_client.get("/api/vault/assets?category=trained_models")
        assert trained_res.status_code == 200
        assert runtime.vault._cached_at == ts_before

        # Vault JS renders clean SVG/labeled actions without raw pencil unicode symbol
        vault_js = a_client.get("/static/js/vault.js").get_data(as_text=True)
        assert "✏" not in vault_js
        assert "thumb_url" in vault_js

    def test_req_007_03_dataset_studio_real_aria_tabs_weather_and_no_unused_stats(
        self, data_ux_env, monkeypatch
    ) -> None:
        """`[REQ-007-03]` Dataset Studio uses real ARIA tab panels, shows weather splits, and skips unused stats DB query."""
        app, _ws, _clip1_rel, _c6_day = data_ux_env
        runtime = app.extensions["dashboard_runtime"]

        a_client = app.test_client()
        _login(a_client, "ux_admin", "UxAdminPass!99")

        def _fail_if_called(*_args, **_kwargs):
            raise AssertionError("dataset_studio_view must not call unused build_stats_payload()")

        monkeypatch.setattr(runtime, "build_stats_payload", _fail_if_called)

        resp = a_client.get("/data/datasets")
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert 'role="tablist"' in html
        assert 'role="tab"' in html
        assert 'role="tabpanel"' in html
        assert "Overview &amp; Health" in html or "Overview & Health" in html
        assert "Versions &amp; Freeze" in html or "Versions & Freeze" in html
        assert "Weather &amp; Splits" in html or "Weather & Splits" in html
        assert "Workflow &amp; Guardrails" in html or "Workflow & Guardrails" in html
        assert "GTX 1080 FP32" not in html

    def test_req_007_04_annotation_studio_labels_dynamic_badge_and_unlabeled_batch_guard(
        self, data_ux_env
    ) -> None:
        """`[REQ-007-04]` Annotation Studio labels every control, shows live precision badge, workspace-first 8/4 layout, and guards batch auto-label."""
        app, _ws, _clip1_rel, _c6_day = data_ux_env
        a_client = app.test_client()
        _login(a_client, "ux_admin", "UxAdminPass!99")

        html = a_client.get("/data/annotation").get_data(as_text=True)
        for fid in (
            "extractVideoInput",
            "extractNativeFps",
            "extractSampleFps",
            "extractConditionSelect",
            "autoModelScaleSelect",
            "autoConfInput",
            "frameSearchInput",
        ):
            assert f'for="{fid}"' in html or f'id="{fid}"' in html
            if fid != "frameSearchInput":
                assert f'for="{fid}"' in html, f"Missing visible <label for='{fid}'>"

        hw = detect_host_hardware()
        assert hw.precision_badge in html
        assert 'id="frameSearchInput"' in html
        assert 'id="framePageReadout"' in html
        assert 'id="activeFrameLegend"' in html

        ann_js = a_client.get("/static/js/annotator.js").get_data(as_text=True)
        assert "ArrowLeft" in ann_js and "ArrowRight" in ann_js
        # Batch auto-label must filter to unlabeled frames instead of overwriting all frames
        assert "unlabeled" in ann_js.lower()
        assert "runAutoLabel(frames.map(" not in ann_js

    def test_req_007_05_sidebar_pinned_hw_footer_and_friendly_hardware_specs(
        self, data_ux_env
    ) -> None:
        """`[REQ-007-05]` Sidebar pins hardware card below scrollable nav rail and hardware profile exposes friendly CPU/iGPU/RAM specs."""
        app, _ws, _clip1_rel, _c6_day = data_ux_env

        # Synthetic AMD Ryzen 5 5500U + AMD Radeon iGPU profile (no NVIDIA CUDA)
        prof = build_hardware_profile(
            cpu_name="AMD Ryzen 5 5500U with Radeon Graphics",
            cpu_cores_logical=12,
            ram_total_gb=13.85,
            ram_installed_gb=16.0,
            gpu_name=None,
            vram_gb=None,
            compute_capability=None,
            display_gpu_name="AMD Radeon(TM) Graphics",
            display_vram_gb=2.0,
        )
        assert prof.has_cuda is False
        assert prof.recommended_device == "cpu"
        assert prof.precision_badge == "CPU"
        assert prof.cpu_short_name == "Ryzen 5 5500U"
        assert prof.display_gpu_name == "AMD Radeon(TM) Graphics"
        assert prof.display_vram_gb == 2.0
        assert prof.ram_installed_gb == 16.0
        d = prof.to_dict()
        assert d["display_gpu_name"] == "AMD Radeon(TM) Graphics"
        assert d["ram_installed_gb"] == 16.0
        assert d["cpu_short_name"] == "Ryzen 5 5500U"

        # Live host detection populates cpu_short_name and ram_installed_gb cleanly
        live = detect_host_hardware(force_refresh=True)
        assert live.cpu_short_name
        assert live.ram_installed_gb >= live.ram_total_gb

        # Sidebar template & CSS pin hardware footer cleanly below scrollable nav
        a_client = app.test_client()
        _login(a_client, "ux_admin", "UxAdminPass!99")
        home_html = a_client.get("/").get_data(as_text=True)
        sidebar = _SIDEBAR_RE.search(home_html).group(1)
        assert 'class="cva-sidebar-scroll"' in sidebar
        assert 'class="cva-sidebar-hw-card' in sidebar
        assert sidebar.index("cva-sidebar-scroll") < sidebar.index("cva-sidebar-hw-card")

        css = a_client.get("/static/css/theme.css").get_data(as_text=True)
        assert ".cva-sidebar-scroll" in css
