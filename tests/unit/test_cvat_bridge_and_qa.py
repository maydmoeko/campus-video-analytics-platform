"""Failing-first (`Red -> Green`) tests for Milestone M3 `[REQ-MLC-03]` CPU CVAT Bridge & QA."""

from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from video_analytics.common.config import ConfigValidationError
from video_analytics.dataset.cvat_bridge import (
    CvatBridge,
    compute_double_annotation_iaa,
    compute_prelabel_qa_metrics,
    import_cvat_yolo_zip,
    prelabel_task_frames,
)
from video_analytics.detection.yolo_detector import Detection

REPO_ROOT = Path(__file__).resolve().parents[2]


class _TiledPrelabelStub:
    """Detector stub emulating full-frame & SAHI tile detections."""

    def detect(self, frame: np.ndarray, *, conf_threshold: float | None = None) -> list[Detection]:
        h, w = frame.shape[:2]
        # Detects a car cleanly centered in full frames or crops
        return [
            Detection(
                (0.25 * w, 0.30 * h, 0.55 * w, 0.65 * h),
                0.88,
                2,
                "car",
            )
        ]


def _write_yolo_zip(zip_path: Path, entries: dict[str, bytes | str]) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, payload in entries.items():
            if isinstance(payload, bytes):
                zf.writestr(arcname, payload)
            else:
                zf.writestr(arcname, payload.encode("utf-8"))


class TestCvatBridgeAndQa:
    """`[REQ-MLC-03]` Bundle export, test-split no-prelabel guard, 4-gate import, Hungarian QA & IAA."""

    def test_req_mlc_03_test_split_blocks_coco_prelabeling_and_exports_bundles(
        self, tmp_path: Path
    ) -> None:
        """`test` split strictly refuses pre-labeling; `train` SAHI prelabel + YOLO/MOT1.1 ZIP work."""
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        img = np.full((720, 1280, 3), 120, dtype=np.uint8)
        frame_names = ["c1_f000001.jpg", "c1_f000002.jpg"]
        for name in frame_names:
            cv2.imwrite(str(frames_dir / name), img)

        snap_dir = tmp_path / "prelabel_snap"
        with pytest.raises(ValueError, match="test"):
            prelabel_task_frames(
                frames_dir=frames_dir,
                snapshot_dir=snap_dir,
                detector=_TiledPrelabelStub(),
                split_purpose="test",
                use_sahi=False,
            )
        assert not snap_dir.exists()

        # Train task with SAHI (640x640, 0.2 overlap) writes immutable snapshot
        pre_res = prelabel_task_frames(
            frames_dir=frames_dir,
            snapshot_dir=snap_dir,
            detector=_TiledPrelabelStub(),
            split_purpose="train",
            use_sahi=True,
            sahi_tile_size=640,
            sahi_overlap=0.2,
        )
        assert pre_res["used_sahi"] is True
        assert pre_res["frames_processed"] == 2
        assert (snap_dir / "c1_f000001.txt").is_file()
        assert (snap_dir / "c1_f000002.txt").is_file()

        # Export Ultralytics YOLO Detection 1.0 bundle
        bridge = CvatBridge(repo_root=tmp_path)
        yolo_zip = tmp_path / "task_yolo.zip"
        yolo_info = bridge.export_yolo_bundle(
            frames_dir=frames_dir,
            out_zip_path=yolo_zip,
            labels_dir=snap_dir,
            split_name="train",
        )
        assert yolo_zip.is_file()
        assert yolo_info["image_count"] == 2
        with zipfile.ZipFile(yolo_zip) as zf:
            names = set(zf.namelist())
            assert "data.yaml" in names
            assert "train.txt" in names
            assert "images/train/c1_f000001.jpg" in names
            assert "labels/train/c1_f000001.txt" in names

        # Export MOT 1.1 tracking bundle
        mot_zip = tmp_path / "task_mot11.zip"
        mot_info = bridge.export_mot11_bundle(
            frame_names=frame_names,
            out_zip_path=mot_zip,
            frame_size=(1280, 720),
            fps=25.0,
            gt_tracks=[
                {"frame": 1, "track_id": 7, "bbox_xywh": [100, 120, 80, 50], "class_id": 2},
                {"frame": 2, "track_id": 7, "bbox_xywh": [110, 122, 80, 50], "class_id": 2},
            ],
        )
        assert mot_zip.is_file()
        assert mot_info["track_rows"] == 2
        with zipfile.ZipFile(mot_zip) as zf:
            names = set(zf.namelist())
            assert "gt/gt.txt" in names
            assert "gt/labels.txt" in names
            assert "seqinfo.ini" in names

    def test_req_mlc_03_cvat_zip_4_gates_quarantine_bad_boxes_and_zip_slip(
        self, tmp_path: Path
    ) -> None:
        """All 4 inbound validation gates reject Zip-Slip/unknown stems and quarantine malformed boxes."""
        target_labels = tmp_path / "imported_labels"

        # Gate 1: Zip-Slip traversal rejected immediately
        slip_zip = tmp_path / "evil_slip.zip"
        _write_yolo_zip(
            slip_zip,
            {
                "../../escaped.txt": "bad",
                "obj_train_data/c1_f000001.txt": "0 0.5 0.5 0.1 0.1\n",
            },
        )
        with pytest.raises((ValueError, ConfigValidationError), match="traversal|Zip-Slip|unsafe"):
            import_cvat_yolo_zip(
                zip_path=slip_zip,
                dest_labels_dir=target_labels,
                expected_stems={"c1_f000001"},
            )

        # Gate 4: Unexpected frame stem not belonging to task rejected
        unknown_zip = tmp_path / "unknown_frame.zip"
        _write_yolo_zip(
            unknown_zip,
            {
                "data.yaml": "names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
                "labels/train/intruder_f999999.txt": "0 0.5 0.5 0.1 0.2\n",
            },
        )
        with pytest.raises(ValueError, match="membership|unexpected"):
            import_cvat_yolo_zip(
                zip_path=unknown_zip,
                dest_labels_dir=target_labels,
                expected_stems={"c1_f000001"},
            )

        # Gate 2 & 3: Quarantine out-of-bounds & < 4x4 px @640 boxes; preserve clean boxes + empty negative .txt
        mixed_zip = tmp_path / "cvat_export_mixed.zip"
        _write_yolo_zip(
            mixed_zip,
            {
                "data.yaml": "names:\n  - bicycle\n  - bus\n  - car\n  - motorcycle\n  - person\n  - truck\n",
                # In this exported names list: car=2, person=4 (-> 0 in Campus6)
                "labels/train/c1_f000001.txt": (
                    "4 0.50 0.50 0.10 0.20\n"     # valid person (cls->0)
                    "2 0.96 0.50 0.20 0.10\n"     # out-of-bounds right edge > 1.0
                    "2 0.30 0.30 0.002 0.003\n"   # tiny box (< 4px at 640)
                ),
                # Verified empty negative frame exported from CVAT
                "labels/train/c1_f000002.txt": "",
            },
        )
        summary = import_cvat_yolo_zip(
            zip_path=mixed_zip,
            dest_labels_dir=target_labels,
            expected_stems={"c1_f000001", "c1_f000002"},
        )
        assert summary["accepted_frames"] == 2
        assert summary["accepted_boxes"] == 1
        assert summary["empty_negative_frames"] == 1
        assert len(summary["quarantined"]) == 2
        assert {q["reason"] for q in summary["quarantined"]} == {
            "out_of_bounds",
            "tiny_or_collapsed",
        }
        written_1 = (target_labels / "c1_f000001.txt").read_text(encoding="utf-8").strip()
        assert written_1 == "0 0.500000 0.500000 0.100000 0.200000"
        assert (target_labels / "c1_f000002.txt").read_text(encoding="utf-8") == ""

    def test_req_mlc_03_hungarian_qa_and_double_annotation_iaa_metrics(
        self, tmp_path: Path
    ) -> None:
        """Exact Kuhn-Munkres prelabel QA (`TP/FP/FN` edit rates) & double-annotation IAA (`F1`, 7-class kappa)."""
        pre_dir = tmp_path / "pre"
        hum_dir = tmp_path / "hum"
        pre_dir.mkdir()
        hum_dir.mkdir()

        # Frame 1: pre-label has 2 cars + 1 FP person; human kept 1 car, deleted FP person, added 1 bicycle
        (pre_dir / "f1.txt").write_text(
            "2 0.20 0.20 0.10 0.10\n"
            "0 0.80 0.80 0.08 0.15\n",  # FP deleted by human
            encoding="utf-8",
        )
        (hum_dir / "f1.txt").write_text(
            "2 0.205 0.20 0.10 0.10\n"  # IoU >> 0.5 with pre car -> TP
            "1 0.50 0.50 0.10 0.10\n",  # FN added by human
            encoding="utf-8",
        )
        # Frame 2: both empty (negative agreement)
        (pre_dir / "f2.txt").write_text("", encoding="utf-8")
        (hum_dir / "f2.txt").write_text("", encoding="utf-8")

        qa = compute_prelabel_qa_metrics(pre_dir, hum_dir, iou_threshold=0.50)
        # TP=1, FP=1, FN=1 => precision=0.5, recall=0.5, fp_deleted=0.5, fn_added=0.5, edit_rate_union=2/3
        assert qa["tp"] == 1 and qa["fp"] == 1 and qa["fn"] == 1
        assert qa["precision_prelabel"] == pytest.approx(0.5)
        assert qa["recall_prelabel"] == pytest.approx(0.5)
        assert qa["fp_deleted_rate"] == pytest.approx(0.5)
        assert qa["fn_added_rate"] == pytest.approx(0.5)
        assert qa["edit_rate_union"] == pytest.approx(2.0 / 3.0)

        # Double-annotation IAA on 2 annotators with 3 overlapping + 1 class-swap + 1 missed box
        ann_a = tmp_path / "ann_a"
        ann_b = tmp_path / "ann_b"
        ann_a.mkdir()
        ann_b.mkdir()
        (ann_a / "f1.txt").write_text(
            "0 0.20 0.20 0.10 0.10\n"
            "2 0.50 0.50 0.20 0.20\n"
            "4 0.80 0.80 0.20 0.20\n",
            encoding="utf-8",
        )
        (ann_b / "f1.txt").write_text(
            "0 0.20 0.20 0.10 0.10\n"  # agree class 0
            "2 0.50 0.50 0.20 0.20\n"  # agree class 2
            "5 0.80 0.80 0.20 0.20\n",  # bus vs truck confusion on same box
            encoding="utf-8",
        )
        iaa = compute_double_annotation_iaa(ann_a, ann_b, iou_threshold=0.50)
        assert iaa["iaa_f1_50"] == pytest.approx(2.0 * 2 / (3 + 3))
        assert -1.0 <= iaa["iaa_cohen_kappa"] <= 1.0
        assert iaa["iaa_cohen_kappa"] < 1.0

