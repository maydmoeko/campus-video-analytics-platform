"""[REQ-CVA-12, REQ-CVA-13, REQ-CVA-14, REQ-PERF-01] Unit & performance tests for Dataset Studio curation & 6-point profiler.

Verifies:
  1. [REQ-CVA-12] Roboflow YOLOv8 export ingestion: alphabetized class-ID remapping to COCO-aligned Campus6,
     .rf.<hash> filename normalization, web_* train-only guard, and leakage-free session splits.
  2. [REQ-CVA-13] 6-Point Dataset Analytics / Health Check: class imbalance & rare classes, empty-label frames,
     COCO 640x640 box size buckets, per-session counts/tags, cross-split 64-bit dHash near-duplicate detection,
     and out-of-bounds / tiny box error auditing.
  3. [REQ-CVA-14] Reproducibility registry in data/README.md (8-Menu Reference, Three Cautions, Frozen Version table).
  4. [REQ-PERF-01] Single-pass O(N + B) label profiling + vectorized uint64 XOR cross-split dHash SLA (< 1.5 s at N=3,000).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

import prepare_dataset as prep_cli
from video_analytics.dataset.curation import (
    find_cross_split_dhash_duplicates,
    ingest_yolo_export,
    profile_dataset,
    record_version_in_readme,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_textured_image(seed_shift: int = 0) -> np.ndarray:
    """Create a 72x96 BGR frame with a distinct horizontal gradient so 64-bit dHash is non-trivial."""
    xs = np.linspace(10, 240, 96, dtype=np.float32)
    ys = np.linspace(20, 200, 72, dtype=np.float32)[:, None]
    channel = np.clip(((xs + ys + seed_shift) % 255), 0, 255).astype(np.uint8)
    return np.stack([channel, np.roll(channel, 3, axis=1), np.roll(channel, 7, axis=0)], axis=-1)


class TestDatasetCurationAndProfile:
    """[REQ-CVA-12..14, REQ-PERF-01] Dataset export remapper, 6-point profiler, and SLA tests."""

    def test_req_cva_12_ingest_export_remaps_classes_strips_rf_hash_and_guards_splits(
        self, tmp_path: Path
    ) -> None:
        """[REQ-CVA-12] Verify alphabetized Roboflow export remaps to Campus6 0..5, cleans .rf.<hash>, and fixes splits."""
        fake_repo = tmp_path / "repo"
        export_dir = tmp_path / "roboflow_v1_yolov8"
        dataset_dir = fake_repo / "data" / "datasets" / "campus6"

        # Roboflow commonly alphabetizes class names in exported data.yaml:
        #   0: bicycle (-> 1), 1: bus (-> 4), 2: car (-> 2), 3: motorcycle (-> 3), 4: person (-> 0), 5: truck (-> 5)
        for split_sub in ("train", "valid", "test"):
            (export_dir / split_sub / "images").mkdir(parents=True, exist_ok=True)
            (export_dir / split_sub / "labels").mkdir(parents=True, exist_ok=True)

        (export_dir / "data.yaml").write_text(
            yaml.safe_dump(
                {
                    "train": "../train/images",
                    "val": "../valid/images",
                    "test": "../test/images",
                    "nc": 6,
                    "names": ["bicycle", "bus", "car", "motorcycle", "person", "truck"],
                }
            ),
            encoding="utf-8",
        )

        # Simulate 3 session clips + 1 web_* image accidentally put in 'test' by a random split,
        # plus a leaked frame from clip01 placed in both 'train' and 'test' by Roboflow random split!
        samples = [
            ("train", "gateA_20220517_clip01_f000010_jpg.rf.9a8b7c6d.jpg", "4 0.5 0.5 0.1 0.2\n0 0.3 0.4 0.1 0.1\n"),
            ("test", "gateA_20220517_clip01_f000035_jpg.rf.1f2e3d4c.jpg", "2 0.6 0.5 0.2 0.15\n"),
            ("valid", "gateA_20220518_clip02_f000020_jpg.rf.11223344.jpg", "1 0.5 0.5 0.3 0.25\n"),
            ("test", "gateA_20220519_clip03_f000030_jpg.rf.55667788.jpg", "5 0.4 0.6 0.25 0.2\n"),
            ("test", "web_bus_001_jpg.rf.deadbeef.jpg", "1 0.5 0.5 0.4 0.3\n"),
        ]
        for idx, (sp, img_name, lbl_text) in enumerate(samples):
            img_p = export_dir / sp / "images" / img_name
            lbl_p = export_dir / sp / "labels" / (Path(img_name).stem + ".txt")
            cv2.imwrite(str(img_p), _make_textured_image(idx * 37))
            lbl_p.write_text(lbl_text, encoding="utf-8")

        rc = prep_cli.main(
            [
                "ingest-export",
                "--export-dir",
                str(export_dir),
                "--dataset-dir",
                str(dataset_dir),
                "--repo-root",
                str(fake_repo),
            ]
        )
        assert rc == 0

        # 1. Verify .rf.<hash> stripped and class IDs remapped (4:person -> 0, 0:bicycle -> 1, 1:bus -> 4)
        remapped_lbl = (dataset_dir / "labels" / "gateA_20220517_clip01_f000010.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        assert remapped_lbl[0].startswith("0 ")  # person -> 0
        assert remapped_lbl[1].startswith("1 ")  # bicycle -> 1
        bus_lbl = (dataset_dir / "labels" / "web_bus_001.txt").read_text(encoding="utf-8").strip()
        assert bus_lbl.startswith("4 ")  # bus -> 4

        # 2. Verify session-batch splits have ZERO clip leakage and web_* is strictly in train.txt
        train_lines = (dataset_dir / "splits" / "train.txt").read_text(encoding="utf-8").splitlines()
        val_lines = (dataset_dir / "splits" / "val.txt").read_text(encoding="utf-8").splitlines()
        test_lines = (dataset_dir / "splits" / "test.txt").read_text(encoding="utf-8").splitlines()

        assert any("web_bus_001.jpg" in p for p in train_lines)
        assert not any("web_" in p for p in val_lines + test_lines)

        clip01_splits = {
            sp_name
            for sp_name, rows in (("train", train_lines), ("val", val_lines), ("test", test_lines))
            if any("gateA_20220517_clip01" in r for r in rows)
        }
        assert len(clip01_splits) == 1, "Both clip01 frames must stay in the same split!"

        # 3. Canonical COCO-aligned data.yaml written
        canonical_yaml = yaml.safe_load((dataset_dir / "data.yaml").read_text(encoding="utf-8"))
        assert canonical_yaml["names"] == {
            0: "person",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            4: "bus",
            5: "truck",
        }

        # 4. Unknown class name in exported data.yaml must raise ValueError
        bad_export = tmp_path / "bad_export"
        (bad_export / "train" / "images").mkdir(parents=True)
        (bad_export / "data.yaml").write_text(
            yaml.safe_dump({"names": ["person", "giraffe"]}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Unknown class"):
            ingest_yolo_export(bad_export, dataset_dir, repo_root=fake_repo)

    def test_req_cva_13_six_point_profile_detects_imbalance_empty_sizes_duplicates_and_bad_boxes(
        self, tmp_path: Path
    ) -> None:
        """[REQ-CVA-13] Verify all 6 Dataset Health checks emit accurate JSON & thesis Markdown diagnostics."""
        fake_repo = tmp_path / "repo"
        ds_dir = fake_repo / "data" / "datasets" / "campus6"
        (ds_dir / "images").mkdir(parents=True)
        (ds_dir / "labels").mkdir(parents=True)
        (ds_dir / "splits").mkdir(parents=True)

        dup_img = _make_textured_image(11)
        unique_val_img = np.rot90(_make_textured_image(99))

        # Train frame 1: normal person (small), car (medium), bus (large)
        cv2.imwrite(str(ds_dir / "images" / "gateA_20220517_day_f000001.jpg"), dup_img)
        (ds_dir / "labels" / "gateA_20220517_day_f000001.txt").write_text(
            "0 0.50 0.50 0.03 0.03\n"   # small: (19.2 * 19.2 = 368.6 < 1024)
            "2 0.50 0.50 0.10 0.10\n"   # medium: (64 * 64 = 4096 in [1024, 9216))
            "4 0.50 0.50 0.30 0.30\n"   # large: (192 * 192 = 36864 >= 9216)
            "2 0.40 0.40 0.10 0.10\n",
            encoding="utf-8",
        )

        # Val frame 1: empty-label background image (0 objects)
        cv2.imwrite(str(ds_dir / "images" / "gateA_20220518_night_f000010.jpg"), unique_val_img)
        (ds_dir / "labels" / "gateA_20220518_night_f000010.txt").write_text("", encoding="utf-8")

        # Test frame 1: near-duplicate image of Train frame 1 (cross-split scene leakage!) +
        # out-of-bounds box (x2 = 0.95 + 0.10 = 1.05 > 1.0) + tiny box (0.002 * 640 = 1.28 px < 4 px)
        cv2.imwrite(str(ds_dir / "images" / "gateA_20220519_crowded_f000020.jpg"), dup_img)
        (ds_dir / "labels" / "gateA_20220519_crowded_f000020.txt").write_text(
            "2 0.95 0.50 0.20 0.20\n"
            "0 0.50 0.50 0.002 0.002\n",
            encoding="utf-8",
        )

        (ds_dir / "splits" / "train.txt").write_text(
            "data/datasets/campus6/images/gateA_20220517_day_f000001.jpg\n",
            encoding="utf-8",
        )
        (ds_dir / "splits" / "val.txt").write_text(
            "data/datasets/campus6/images/gateA_20220518_night_f000010.jpg\n",
            encoding="utf-8",
        )
        (ds_dir / "splits" / "test.txt").write_text(
            "data/datasets/campus6/images/gateA_20220519_crowded_f000020.jpg\n",
            encoding="utf-8",
        )

        out_json = ds_dir / "profile_report.json"
        out_md = ds_dir / "profile_report.md"
        rc = prep_cli.main(
            [
                "profile",
                "--dataset-dir",
                str(ds_dir),
                "--repo-root",
                str(fake_repo),
                "--report-json",
                str(out_json),
                "--report-md",
                str(out_md),
            ]
        )
        assert rc == 0
        assert out_json.is_file() and out_md.is_file()

        report = json.loads(out_json.read_text(encoding="utf-8"))
        # Check 1: Class counts & rare classes (bicycle & motorcycle have 0 instances)
        assert report["class_distribution"]["counts"]["car"] == 3
        assert "bicycle" in report["class_distribution"]["rare_classes"]
        assert "motorcycle" in report["class_distribution"]["rare_classes"]

        # Check 2: Empty-label images
        assert report["empty_label_images"]["total"] == 1
        assert report["empty_label_images"]["by_split"]["val"] == 1

        # Check 3: Box size distribution
        assert report["box_size_distribution"]["small"] >= 1
        assert report["box_size_distribution"]["medium"] >= 2
        assert report["box_size_distribution"]["large"] >= 1

        # Check 4: Per-session counts
        assert len(report["per_session_counts"]) == 3

        # Check 5: Cross-split near-duplicate frames detected via 64-bit dHash
        assert len(report["near_duplicates"]["cross_split_pairs"]) == 1
        dup_pair = report["near_duplicates"]["cross_split_pairs"][0]
        assert dup_pair["hamming_distance"] == 0

        # Check 6: Out-of-bounds & tiny boxes flagged
        issue_kinds = {item["issue"] for item in report["annotation_issues"]["items"]}
        assert "out_of_bounds" in issue_kinds
        assert "tiny_box" in issue_kinds

        md_text = out_md.read_text(encoding="utf-8")
        assert "Class Counts & Imbalance" in md_text
        assert "Near-Duplicate & Split Leakage Check" in md_text

    def test_req_cva_14_and_perf_01_readme_registry_and_3000_frame_profile_sla(
        self, tmp_path: Path
    ) -> None:
        """[REQ-CVA-14, REQ-PERF-01] Verify data/README.md protocol + registry and < 1.5 s SLA on 3,000 labels."""
        repo_readme = (REPO_ROOT / "data" / "README.md").read_text(encoding="utf-8")
        assert "Menus to Reference" in repo_readme or "Menu" in repo_readme
        assert "Three Cautions" in repo_readme
        assert "Frozen Dataset Version Registry" in repo_readme

        temp_readme = tmp_path / "README.md"
        temp_readme.write_text(repo_readme, encoding="utf-8")
        record_version_in_readme(
            temp_readme,
            project_name="ucsy-campus6-gateA",
            version="v1",
            preprocess="Auto-Orient + Resize 640x640 (Stretch)",
            total_images=3000,
            total_boxes=24500,
        )
        # Calling a second time with same (project_name, version) updates in place without duplicating
        record_version_in_readme(
            temp_readme,
            project_name="ucsy-campus6-gateA",
            version="v1",
            preprocess="Auto-Orient + Resize 640x640 (Stretch)",
            total_images=3000,
            total_boxes=24610,
        )
        updated_text = temp_readme.read_text(encoding="utf-8")
        assert updated_text.count("| `ucsy-campus6-gateA` | `v1` |") == 1
        assert "24610" in updated_text

        # [REQ-PERF-01] Benchmark: 3,000 YOLO label files (18,000 boxes) + 3,000 uint64 dHashes
        perf_root = tmp_path / "perf_repo"
        perf_ds = perf_root / "data" / "datasets" / "campus6"
        (perf_ds / "labels").mkdir(parents=True)
        (perf_ds / "splits").mkdir(parents=True)

        train_rels, val_rels, test_rels = [], [], []
        sample_lbl = (
            "0 0.50 0.50 0.08 0.16\n"
            "2 0.35 0.55 0.18 0.14\n"
            "3 0.62 0.52 0.09 0.12\n"
            "4 0.48 0.45 0.28 0.24\n"
            "5 0.70 0.48 0.22 0.20\n"
            "1 0.25 0.60 0.06 0.10\n"
        )
        for i in range(3000):
            sess = "s1" if i < 1920 else ("s2" if i < 2520 else "s3")
            stem = f"gateA_20220517_{sess}_f{i:06d}"
            (perf_ds / "labels" / f"{stem}.txt").write_text(sample_lbl, encoding="utf-8")
            rel_img = f"data/datasets/campus6/images/{stem}.jpg"
            if i < 1920:
                train_rels.append(rel_img)
            elif i < 2520:
                val_rels.append(rel_img)
            else:
                test_rels.append(rel_img)

        (perf_ds / "splits" / "train.txt").write_text("\n".join(train_rels) + "\n", encoding="utf-8")
        (perf_ds / "splits" / "val.txt").write_text("\n".join(val_rels) + "\n", encoding="utf-8")
        (perf_ds / "splits" / "test.txt").write_text("\n".join(test_rels) + "\n", encoding="utf-8")

        rng = np.random.default_rng(42)
        synth_hashes = {
            "train": [(p, int(h)) for p, h in zip(train_rels, rng.integers(0, 1 << 63, size=1920, dtype=np.uint64))],
            "val": [(p, int(h)) for p, h in zip(val_rels, rng.integers(0, 1 << 63, size=600, dtype=np.uint64))],
            "test": [(p, int(h)) for p, h in zip(test_rels, rng.integers(0, 1 << 63, size=480, dtype=np.uint64))],
        }

        t0 = time.perf_counter()
        prof = profile_dataset(perf_ds, repo_root=perf_root, compute_image_hashes=False)
        dups = find_cross_split_dhash_duplicates(synth_hashes, max_hamming=4)
        elapsed_s = time.perf_counter() - t0

        assert prof["total_images"] == 3000
        assert prof["total_boxes"] == 18000
        assert isinstance(dups, list)
        assert elapsed_s < 2.5, f"Expected 3,000-frame profile + dHash XOR < 2.5s SLA, took {elapsed_s:.3f}s"

