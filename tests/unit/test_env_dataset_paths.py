"""Failing-first (`Red -> Green`) unit tests for `SPEC-013` (`[REQ-013-01]`, `[REQ-013-04]`, `[REQ-013-05]`, `[REQ-013-06]`)."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

from video_analytics.common.config import ConfigValidationError, load_lifecycle_config, load_model_config
from video_analytics.common.paths import ProjectPaths
from video_analytics.dataset.vault import DataVaultService

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_tiny_mp4(dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    assert writer.isOpened()
    try:
        frame = np.full((120, 160, 3), 90, dtype=np.uint8)
        writer.write(frame)
        writer.write(frame)
    finally:
        writer.release()


def _write_tiny_jpg(dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), np.full((64, 64, 3), 110, dtype=np.uint8))


class TestEnvDatasetPathsUnit:
    """Verify env-driven `ProjectPaths`, vault/split overrides, security confinement, and config alignment."""

    def test_req_013_01_project_paths_reads_dotenv_and_cascades_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-013-01]` `ProjectPaths` resolves `data/`, `raw_videos_dirs`, dataset dirs, and `train`/`val`/`test` splits from `.env` and `os.environ`."""
        ws = tmp_path / "ws"
        ws.mkdir(parents=True)
        (ws / ".env").write_text(
            "CVA_DATA_DIR=custom_data\n"
            "CVA_RAW_VIDEOS_DIR=${CVA_DATA_DIR}/datasets/video_records\n"
            "CVA_ACTIVE_DATASET_DIR=${CVA_DATA_DIR}/datasets/ucsy_gate_v2\n"
            "CVA_TRAIN_SPLIT_PATH=${CVA_ACTIVE_DATASET_DIR}/splits/train_main.txt\n",
            encoding="utf-8",
        )

        paths = ProjectPaths(ws)
        assert paths.data_rel == "custom_data"
        assert paths.data_dir == (ws / "custom_data").resolve()
        assert paths.raw_videos_rel_dirs == ("custom_data/datasets/video_records",)
        assert paths.raw_uploads_dir == (ws / "custom_data" / "raw" / "uploads").resolve()
        assert paths.interim_dir == (ws / "custom_data" / "interim").resolve()
        assert paths.tracking_gt_dir == (ws / "custom_data" / "tracking_gt").resolve()
        assert paths.annotations_dir == (ws / "custom_data" / "annotations").resolve()
        assert paths.datasets_dir == (ws / "custom_data" / "datasets").resolve()
        assert paths.active_dataset_dir == (ws / "custom_data" / "datasets" / "ucsy_gate_v2").resolve()
        assert paths.dataset_yaml == (ws / "custom_data" / "datasets" / "ucsy_gate_v2" / "data.yaml").resolve()
        assert paths.dataset_images_dir == (ws / "custom_data" / "datasets" / "ucsy_gate_v2" / "images").resolve()
        assert paths.dataset_labels_dir == (ws / "custom_data" / "datasets" / "ucsy_gate_v2" / "labels").resolve()
        assert paths.train_split_path == (ws / "custom_data" / "datasets" / "ucsy_gate_v2" / "splits" / "train_main.txt").resolve()
        assert paths.val_split_path == (ws / "custom_data" / "datasets" / "ucsy_gate_v2" / "splits" / "val.txt").resolve()
        assert paths.test_split_path == (ws / "custom_data" / "datasets" / "ucsy_gate_v2" / "splits" / "test.txt").resolve()

        # os.environ overrides .env and cascades cleanly
        monkeypatch.setenv("CVA_ACTIVE_DATASET_DIR", "custom_data/datasets/campus_night")
        env_paths = ProjectPaths(ws)
        assert env_paths.dataset_yaml_rel == "custom_data/datasets/campus_night/data.yaml"
        assert env_paths.val_split_rel == "custom_data/datasets/campus_night/splits/val.txt"

    def test_req_013_01_rejects_traversal_and_reserved_directories(self, tmp_path: Path) -> None:
        """`[REQ-013-01]` Reject path traversal, absolute paths, and reserved source/config prefixes in `CVA_*` env vars."""
        for bad_var, bad_val in (
            ("CVA_DATA_DIR", "/etc"),
            ("CVA_DATA_DIR", "../../outside"),
            ("CVA_ACTIVE_DATASET_DIR", "C:/datasets/c6"),
            ("CVA_RAW_VIDEOS_DIR", "configs"),
            ("CVA_TRAIN_SPLIT_PATH", "src/secret.txt"),
            ("CVA_RAW_VIDEOS_DIRS", "data/datasets/video_records, .git"),
        ):
            ws = tmp_path / f"bad_{abs(hash((bad_var, bad_val)))}"
            ws.mkdir(parents=True, exist_ok=True)
            (ws / ".env").write_text(f"{bad_var}={bad_val}\n", encoding="utf-8")
            with pytest.raises(ValueError):
                paths = ProjectPaths(ws)
                if bad_var == "CVA_DATA_DIR":
                    _ = paths.data_dir
                elif bad_var == "CVA_ACTIVE_DATASET_DIR":
                    _ = paths.active_dataset_dir
                elif bad_var in {"CVA_RAW_VIDEOS_DIR", "CVA_RAW_VIDEOS_DIRS"}:
                    _ = paths.raw_videos_dirs
                else:
                    _ = paths.train_split_path

        # Defaults discover BOTH data/datasets/video_records and data/raw/video_records
        default_paths = ProjectPaths(tmp_path / "clean_ws")
        assert default_paths.raw_videos_rel_dirs == (
            "data/datasets/video_records",
            "data/raw/video_records",
        )

    def test_req_013_02_vault_reads_datasets_video_records_and_custom_splits(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-013-02]` `DataVaultService` indexes `data/datasets/video_records` by default and honors custom split & media env dirs."""
        ws = tmp_path / "vault_ws"
        _write_tiny_mp4(ws / "data" / "datasets" / "video_records" / "2022-05-17_pm" / "gate_01.mp4")

        vault_default = DataVaultService(repo_root=ws)
        counts_default = vault_default.get_summary_counts()
        assert counts_default["raw_videos"] == 1
        items_default = vault_default.list_assets("raw_videos")["items"]
        assert items_default[0]["repo_path"] == "data/datasets/video_records/2022-05-17_pm/gate_01.mp4"
        assert vault_default.resolve_media_file(items_default[0]["repo_path"]).is_file()

        # Custom env-configured paths (outside legacy data/raw) work cleanly too
        ws_custom = tmp_path / "vault_custom"
        ws_custom.mkdir(parents=True, exist_ok=True)
        (ws_custom / ".env").write_text(
            "CVA_DATA_DIR=store\n"
            "CVA_RAW_VIDEOS_DIR=store/cctv_raw\n"
            "CVA_ACTIVE_DATASET_DIR=store/curated/c6_v2\n"
            "CVA_TRAIN_SPLIT_PATH=store/curated/c6_v2/custom_splits/tr.txt\n"
            "CVA_VAL_SPLIT_PATH=store/curated/c6_v2/custom_splits/va.txt\n"
            "CVA_TEST_SPLIT_PATH=store/curated/c6_v2/custom_splits/te.txt\n",
            encoding="utf-8",
        )
        _write_tiny_mp4(ws_custom / "store" / "cctv_raw" / "2026-12-05_am" / "clip_custom.mp4")
        tr_img = ws_custom / "store" / "curated" / "c6_v2" / "images" / "frame_001.jpg"
        _write_tiny_jpg(tr_img)
        lbl = ws_custom / "store" / "curated" / "c6_v2" / "labels" / "frame_001.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        tr_manifest = ws_custom / "store" / "curated" / "c6_v2" / "custom_splits" / "tr.txt"
        tr_manifest.parent.mkdir(parents=True, exist_ok=True)
        tr_manifest.write_text("store/curated/c6_v2/images/frame_001.jpg\n", encoding="utf-8")

        vault_custom = DataVaultService(repo_root=ws_custom)
        summary = vault_custom.get_summary_counts()
        assert summary["raw_videos"] == 1
        assert summary["train_data"] == 1
        assert vault_custom.resolve_media_file("store/cctv_raw/2026-12-05_am/clip_custom.mp4").is_file()
        assert vault_custom.resolve_media_file("store/curated/c6_v2/images/frame_001.jpg").is_file()

        with pytest.raises(ConfigValidationError):
            vault_custom.resolve_media_file("configs/model.yaml")

    def test_req_013_05_and_06_env_example_and_configs_alignment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-013-05]`, `[REQ-013-06]` `.env.example` documents `CVA_*` dataset vars, `configs/{model,lifecycle}.yaml` interpolate `.env`, and docs explain `configs/` vs `.env`."""
        ex_text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        for key in (
            "CVA_DATA_DIR=",
            "CVA_RAW_VIDEOS_DIR=",
            "CVA_ACTIVE_DATASET_DIR=",
            "CVA_DATASET_YAML=",
            "CVA_TRAIN_SPLIT_PATH=",
            "CVA_VAL_SPLIT_PATH=",
            "CVA_TEST_SPLIT_PATH=",
        ):
            assert key in ex_text, f"Missing {key} in .env.example"

        # configs/model.yaml uses YOLO_DEVICE (default auto) & configs/lifecycle.yaml uses CVAT_BASE_URL
        monkeypatch.delenv("YOLO_DEVICE", raising=False)
        monkeypatch.delenv("CVAT_BASE_URL", raising=False)
        m_cfg = load_model_config(REPO_ROOT / "configs" / "model.yaml")
        assert m_cfg.device == "auto"

        monkeypatch.setenv("YOLO_DEVICE", "cpu")
        assert load_model_config(REPO_ROOT / "configs" / "model.yaml").device == "cpu"

        monkeypatch.setenv("CVAT_BASE_URL", "http://127.0.0.1:8095")
        lc_cfg = load_lifecycle_config(REPO_ROOT / "configs" / "lifecycle.yaml")
        assert lc_cfg.annotation_cvat.cvat_url == "http://127.0.0.1:8095"

        cfg_doc = (REPO_ROOT / "docs" / "reference" / "configuration.md").read_text(encoding="utf-8")
        assert "CVA_RAW_VIDEOS_DIR" in cfg_doc and "CVA_TRAIN_SPLIT_PATH" in cfg_doc
        assert "configs/counting_lines.yaml" in cfg_doc

        spec_doc = REPO_ROOT / "docs" / "specs" / "013-env-dataset-paths-and-config-alignment.md"
        assert spec_doc.is_file()
