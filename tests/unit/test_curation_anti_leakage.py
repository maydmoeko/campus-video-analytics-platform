"""Failing-first (`Red -> Green`) tests for Milestone M3 `[REQ-MLC-02]` Anti-Leakage Splits & Frozen Datasets."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from seed_db import seed_seminar2_defaults
from video_analytics.dataset.curation import (
    assign_leakage_free_splits,
    freeze_dataset_version,
    validate_split_anti_leakage,
)
from video_analytics.storage.models import Base, COUNT_VALIDATIONS_VIEW_SQL, utcnow
from video_analytics.storage.repository import AnalyticsRepository
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _synthetic_frame(seed: int, *, width: int = 160, height: int = 120) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xs = np.linspace(10, 240, width, dtype=np.float32)
    ys = np.linspace(15, 220, height, dtype=np.float32)[:, None]
    base = ((xs * ((seed % 5) + 1) + ys * ((seed % 3) + 1)) % 255).astype(np.uint8)
    noise = rng.integers(0, 12, size=(height, width), dtype=np.uint8)
    b = cv2.add(base, noise)
    return np.stack([b, np.roll(b, 5, axis=1), np.roll(b, 9, axis=0)], axis=-1)


class TestCurationAntiLeakage:
    """`[REQ-MLC-02]` Session/time-block split isolation, `dHash <= 4`, and frozen dataset guard."""

    def test_req_mlc_02_time_block_split_blocks_same_session_leakage(
        self, tmp_path: Path
    ) -> None:
        """All clips sharing one `time_block` stay in the same split; cross-split overlap fails."""
        paths = [
            "data/datasets/campus6/images/clipA_f000001.jpg",
            "data/datasets/campus6/images/clipB_f000002.jpg",
            "data/datasets/campus6/images/clipC_f000003.jpg",
            "data/datasets/campus6/images/clipD_f000004.jpg",
            "data/datasets/campus6/images/web_extra_01.jpg",
        ]
        # clipA and clipB were recorded in the SAME afternoon time_block despite distinct stems!
        time_block_map = {
            paths[0]: "2026-11-15_afternoon",
            paths[1]: "2026-11-15_afternoon",
            paths[2]: "2026-11-16_morning",
            paths[3]: "2026-11-17_night",
        }
        splits = assign_leakage_free_splits(
            paths,
            ratios=(0.5, 0.25, 0.25),
            time_block_map=time_block_map,
        )

        # web_* strictly in train
        assert "data/datasets/campus6/images/web_extra_01.jpg" in splits["train"]

        # clipA & clipB MUST land in the exact same split
        loc_a = [sp for sp, items in splits.items() if paths[0] in items]
        loc_b = [sp for sp, items in splits.items() if paths[1] in items]
        assert len(loc_a) == 1 and loc_a == loc_b
        assert len({sp for sp in ("train", "val", "test") if splits[sp]}) == 3

        # Deliberate time_block leakage across splits must be rejected by validator
        leaked = {
            "train": [paths[0], paths[4]],
            "val": [paths[1]],
            "test": [paths[3]],
        }
        with pytest.raises(ValueError, match="time_block|leakage"):
            validate_split_anti_leakage(leaked, time_block_map=time_block_map)

    def test_req_mlc_02_dhash_cross_split_duplicate_rejected(
        self, tmp_path: Path
    ) -> None:
        """Cross-split near-duplicate frames (`dHash <= 4`) block dataset freeze."""
        ws = tmp_path / "ws"
        ds_dir = ws / "data" / "datasets" / "campus6"
        (ds_dir / "images").mkdir(parents=True)
        (ds_dir / "labels").mkdir(parents=True)
        (ds_dir / "splits").mkdir(parents=True)
        (ds_dir / "data.yaml").write_text(
            "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
            "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )

        dup_frame = _synthetic_frame(101)
        val_frame = dup_frame.copy()  # exact copy -> dHash Hamming distance 0
        test_frame = _synthetic_frame(999)

        train_img = ds_dir / "images" / "c1_f000001.jpg"
        val_img = ds_dir / "images" / "c2_f000001.jpg"
        test_img = ds_dir / "images" / "c3_f000001.jpg"
        cv2.imwrite(str(train_img), dup_frame)
        cv2.imwrite(str(val_img), val_frame)
        cv2.imwrite(str(test_img), test_frame)
        for stem in ("c1_f000001", "c2_f000001", "c3_f000001"):
            (ds_dir / "labels" / f"{stem}.txt").write_text(
                "2 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )

        (ds_dir / "splits" / "train.txt").write_text(
            "data/datasets/campus6/images/c1_f000001.jpg\n", encoding="utf-8"
        )
        (ds_dir / "splits" / "val.txt").write_text(
            "data/datasets/campus6/images/c2_f000001.jpg\n", encoding="utf-8"
        )
        (ds_dir / "splits" / "test.txt").write_text(
            "data/datasets/campus6/images/c3_f000001.jpg\n", encoding="utf-8"
        )

        with pytest.raises(ValueError, match="dHash|duplicate"):
            freeze_dataset_version(
                ds_dir,
                repo_root=ws,
                max_hamming=4,
            )

    def test_req_mlc_02_frozen_dataset_manifest_blocks_draft_training(
        self, tmp_path: Path
    ) -> None:
        """`draft` dataset blocks `create_training_job`; freezing computes `manifest_sha256` and unlocks training."""
        ws = tmp_path / "ws"
        shutil.copytree(REPO_ROOT / "configs", ws / "configs")
        ds_dir = ws / "data" / "datasets" / "campus6"
        (ds_dir / "images").mkdir(parents=True)
        (ds_dir / "labels").mkdir(parents=True)
        (ds_dir / "splits").mkdir(parents=True)
        (ds_dir / "data.yaml").write_text(
            "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
            "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )

        # Three visually orthogonal patterns (horizontal vs vertical vs checkerboard) -> dHash > 4
        h, w = 120, 160
        img_tr = np.zeros((h, w, 3), dtype=np.uint8)
        img_tr[:, :, 0] = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
        img_va = np.zeros((h, w, 3), dtype=np.uint8)
        img_va[:, :, 1] = np.tile(np.linspace(255, 0, h, dtype=np.uint8)[:, None], (1, w))
        yy, xx = np.mgrid[0:h, 0:w]
        cb = (((xx // 16) + (yy // 16)) % 2 * 220).astype(np.uint8)
        img_te = np.stack([cb, 220 - cb, cb], axis=-1)

        files = [
            ("train", "c10_f000001", img_tr),
            ("val", "c11_f000001", img_va),
            ("test", "c12_f000001", img_te),
        ]
        for sp_name, stem, arr in files:
            cv2.imwrite(str(ds_dir / "images" / f"{stem}.jpg"), arr)
            (ds_dir / "labels" / f"{stem}.txt").write_text(
                "0 0.5 0.5 0.15 0.25\n", encoding="utf-8"
            )
            (ds_dir / "splits" / f"{sp_name}.txt").write_text(
                f"data/datasets/campus6/images/{stem}.jpg\n", encoding="utf-8"
            )

        import json

        (ds_dir / "annotations_meta.json").write_text(
            json.dumps(
                {
                    "frames": {
                        f"{stem}.jpg": {"label_source": "human", "reviewed": True}
                        for _, stem, _ in files
                    }
                }
            ),
            encoding="utf-8",
        )

        manifest = freeze_dataset_version(ds_dir, repo_root=ws, max_hamming=4)
        assert len(manifest["manifest_sha256"]) == 64
        assert manifest["splits"]["train"] == 1
        assert manifest["splits"]["val"] == 1
        assert manifest["splits"]["test"] == 1

        db_file = tmp_path / "m3_freeze.db"
        engine = build_engine(f"sqlite:///{db_file.as_posix()}")
        Base.metadata.create_all(engine)
        factory = build_session_factory(engine)
        try:
            with session_scope(factory) as session:
                seeded = seed_seminar2_defaults(
                    session,
                    model_config_path=ws / "configs" / "model.yaml",
                    tracking_config_path=ws / "configs" / "tracking.yaml",
                    counting_lines_config_path=ws / "configs" / "counting_lines.yaml",
                )
                repo = AnalyticsRepository(session)
                ds = repo.create_dataset(
                    name="campus6",
                    version="v3.0-draft",
                    data_yaml_path="data/datasets/campus6/data.yaml",
                    split_seed=42,
                )
                assert ds.status == "draft"

                with pytest.raises(ValueError, match="frozen"):
                    repo.create_training_job(
                        dataset_id=ds.dataset_id,
                        base_model_id=seeded.detector_model_id,
                        scale="s",
                        epochs=5,
                        imgsz=640,
                        batch=4,
                        seed=42,
                        run_dir="models/training/job_draft_reject",
                        git_commit="abc123",
                        config_hash="a" * 64,
                    )

                repo.freeze_dataset(
                    ds.dataset_id, manifest_sha256=manifest["manifest_sha256"]
                )
                job = repo.create_training_job(
                    dataset_id=ds.dataset_id,
                    base_model_id=seeded.detector_model_id,
                    scale="s",
                    epochs=5,
                    imgsz=640,
                    batch=4,
                    seed=42,
                    run_dir="models/training/job_frozen_ok",
                    git_commit="abc123",
                    config_hash="b" * 64,
                )
                assert job.status == "queued"
        finally:
            engine.dispose()

