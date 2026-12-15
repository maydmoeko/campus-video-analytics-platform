"""Failing-first (`Red -> Green`) integration tests for `SPEC-013` (`[REQ-013-02]`, `[REQ-013-03]`, `[REQ-013-04]`)."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from tests.conftest import extract_csrf_token
from video_analytics.common.paths import ProjectPaths
from video_analytics.dashboard import create_app
from video_analytics.dashboard.auth import ensure_user
from video_analytics.dataset.preparation import check_local_raw_assets
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    ensure_sqlite_schema_and_views,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_tiny_mp4(dst: Path, *, frames: int = 4) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 120))
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((120, 160, 3), 50 + i * 15, dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()


class TestEnvVideoRecordsAndSplitsIntegration:
    """Verify end-to-end discovery of `data/datasets/video_records` and custom `.env` dataset/split paths."""

    def test_req_013_02_session_scan_discovers_datasets_video_records(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-013-02]` `/api/sessions/scan` discovers clips under `data/datasets/video_records/` and registers Domain 2 rows."""
        ws = tmp_path / "ws_records"
        shutil.copytree(REPO_ROOT / "configs", ws / "configs")
        (ws / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")
        (ws / ".env").write_text("CVA_RAW_VIDEOS_DIR=data/datasets/video_records\n", encoding="utf-8")

        clip_path = ws / "data" / "datasets" / "video_records" / "2022-05-17_pm" / "vlc-record-2022-05-17-16h57m24s-gateA.mp4"
        _write_tiny_mp4(clip_path)

        db_url = f"sqlite:///{(tmp_path / 'spec013_scan.db').as_posix()}"
        engine = build_engine(db_url)
        ensure_sqlite_schema_and_views(engine)
        factory = build_session_factory(engine)
        try:
            with session_scope(factory) as session:
                seed_seminar2_defaults(session, repo_root=ws)
                ensure_user(
                    session,
                    username="admin_s13",
                    email="admin_s13@ucsy.local",
                    password_plaintext="AdminSpec013!2026",
                    role_name="Admin",
                )

            app = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
            try:
                client = app.test_client()
                login_page = client.get("/login")
                csrf = extract_csrf_token(login_page.get_data(as_text=True))
                resp = client.post(
                    "/login",
                    data={
                        "username": "admin_s13",
                        "password": "AdminSpec013!2026",
                        "csrf_token": csrf,
                    },
                    follow_redirects=True,
                )
                assert resp.status_code == 200
                csrf = extract_csrf_token(resp.get_data(as_text=True))

                scan_resp = client.post(
                    "/api/data/sessions/scan",
                    json={},
                    headers={"X-CSRF-Token": csrf},
                )
                assert scan_resp.status_code == 200
                scan_data = scan_resp.get_json()
                assert scan_data["registered_clips"] == 1
                assert scan_data["sessions_touched"] == 1

                # Vault & check_local_raw_assets both see the data/datasets/video_records clips
                vault_resp = client.get("/api/vault/assets?category=raw_videos")
                assert vault_resp.status_code == 200
                assert vault_resp.get_json()["items"][0]["repo_path"] == (
                    "data/datasets/video_records/2022-05-17_pm/vlc-record-2022-05-17-16h57m24s-gateA.mp4"
                )
            finally:
                app.extensions["service_container"].shutdown()
        finally:
            engine.dispose()

        # Also verify check_local_raw_assets recognizes 22 clips under data/datasets/video_records
        ws_22 = tmp_path / "ws_22"
        rec22 = ws_22 / "data" / "datasets" / "video_records" / "2022-05-17_pm"
        rec22.mkdir(parents=True)
        for idx in range(22):
            (rec22 / f"vlc-record-2022-05-17-17h{idx:02d}m00s-gateA.mp4").write_bytes(b"0")
        chk = check_local_raw_assets(ws_22)
        assert chk["has_local_raw"] is True
        assert chk["unique_clip_count"] == 22
        assert chk["errors"] == []

    def test_req_013_03_and_04_custom_env_dataset_and_split_paths_end_to_end(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-013-03]`, `[REQ-013-04]` Custom `CVA_ACTIVE_DATASET_DIR` & `CVA_{TRAIN,VAL,TEST}_SPLIT_PATH` drive annotation finalize, dataset profile, and `data.yaml`."""
        ws = tmp_path / "ws_splits"
        shutil.copytree(REPO_ROOT / "configs", ws / "configs")
        (ws / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")
        (ws / ".env").write_text(
            "CVA_DATA_DIR=storage_data\n"
            "CVA_RAW_VIDEOS_DIR=storage_data/video_records\n"
            "CVA_ACTIVE_DATASET_DIR=storage_data/datasets/campus_custom\n"
            "CVA_DATASET_SPLITS_DIR=storage_data/datasets/campus_custom/split_files\n"
            "CVA_TRAIN_SPLIT_PATH=storage_data/datasets/campus_custom/split_files/train_set.txt\n"
            "CVA_VAL_SPLIT_PATH=storage_data/datasets/campus_custom/split_files/val_set.txt\n"
            "CVA_TEST_SPLIT_PATH=storage_data/datasets/campus_custom/split_files/test_set.txt\n",
            encoding="utf-8",
        )

        # Seed 3 frames across 3 distinct clips directly inside env-configured images/labels dirs
        p = ProjectPaths(ws)
        import json

        p.dataset_images_dir.mkdir(parents=True, exist_ok=True)
        p.dataset_labels_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(77)
        meta_frames: dict[str, dict[str, object]] = {}
        for clip_idx in range(1, 26):
            stem = f"gateA_20261205_c{clip_idx:02d}_f000001"
            img = np.zeros((128, 128, 3), dtype=np.uint8)
            for qx in range(0, 128, 32):
                for qy in range(0, 128, 32):
                    col = tuple(int(v) for v in rng.integers(15, 240, size=3))
                    cv2.rectangle(img, (qx, qy), (qx + 32, qy + 32), col, -1)
            cv2.imwrite(str(p.dataset_images_dir / f"{stem}.jpg"), img)
            (p.dataset_labels_dir / f"{stem}.txt").write_text(
                "2 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8"
            )
            meta_frames[f"{stem}.jpg"] = {
                "clip_id": f"clip_{clip_idx:016x}",
                "t_sec": 0.0,
                "label_source": "human",
                "reviewed": True,
                "condition": "day",
                "lighting_bucket": "day",
            }
        (p.dataset_images_dir.parent / "annotations_meta.json").write_text(
            json.dumps({"frames": meta_frames}), encoding="utf-8"
        )

        db_url = f"sqlite:///{(tmp_path / 'spec013_splits.db').as_posix()}"
        engine = build_engine(db_url)
        ensure_sqlite_schema_and_views(engine)
        factory = build_session_factory(engine)
        try:
            with session_scope(factory) as session:
                seed_seminar2_defaults(session, repo_root=ws)
                ensure_user(
                    session,
                    username="admin_sp",
                    email="admin_sp@ucsy.local",
                    password_plaintext="AdminSplit!2026",
                    role_name="Admin",
                )

            app = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
            try:
                client = app.test_client()
                login_page = client.get("/login")
                csrf = extract_csrf_token(login_page.get_data(as_text=True))
                resp = client.post(
                    "/login",
                    data={
                        "username": "admin_sp",
                        "password": "AdminSplit!2026",
                        "csrf_token": csrf,
                    },
                    follow_redirects=True,
                )
                assert resp.status_code == 200
                csrf = extract_csrf_token(resp.get_data(as_text=True))

                fin_resp = client.post(
                    "/api/annotate/finalize",
                    json={},
                    headers={"X-CSRF-Token": csrf},
                )
                assert fin_resp.status_code == 200
                assert fin_resp.get_json()["total_images"] == 25

                assert p.train_split_path.is_file()
                assert p.val_split_path.is_file()
                assert p.test_split_path.is_file()
                assert p.dataset_yaml.is_file()
                yaml_txt = p.dataset_yaml.read_text(encoding="utf-8")
                assert "path: storage_data/datasets/campus_custom" in yaml_txt
                assert "train: split_files/train_set.txt" in yaml_txt
                assert "val: split_files/val_set.txt" in yaml_txt
                assert "test: split_files/test_set.txt" in yaml_txt

                ctx = app.extensions["service_container"].datasets.load_dataset_studio_context()
                assert ctx["dataset_path"] == "storage_data/datasets/campus_custom"
                assert ctx["has_cached_report"] is True
                assert ctx["profile"]["total_images"] == 25
            finally:
                app.extensions["service_container"].shutdown()
        finally:
            engine.dispose()
