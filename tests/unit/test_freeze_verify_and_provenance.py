"""Failing-first (`Red -> Green`) unit tests for `SPEC-014` (`[REQ-014-01]`..`[REQ-014-06]`)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import zipfile

import cv2
import numpy as np
import pytest

from video_analytics.common.config import ConfigValidationError
from video_analytics.dataset.annotator import AnnotationStudioService
from video_analytics.dataset.curation import (
    freeze_dataset_version,
    verify_dataset_manifest,
)
from video_analytics.dataset.cvat_bridge import import_cvat_yolo_zip
from video_analytics.detection.yolo_detector import Detection

REPO_ROOT = Path(__file__).resolve().parents[2]


class _StubPreAnnotator:
    def detect(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        return [
            Detection((0.20 * w, 0.25 * h, 0.50 * w, 0.70 * h), 0.91, 0, "person"),
        ]


def _make_orthogonal_patterns(h: int = 96, w: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img_a = np.zeros((h, w, 3), dtype=np.uint8)
    img_a[:, :, 0] = np.tile(np.linspace(5, 250, w, dtype=np.uint8), (h, 1))

    img_b = np.zeros((h, w, 3), dtype=np.uint8)
    img_b[:, :, 1] = np.tile(np.linspace(250, 5, h, dtype=np.uint8)[:, None], (1, w))

    yy, xx = np.mgrid[0:h, 0:w]
    cb = (((xx // 16) + (yy // 16)) % 2 * 220 + 15).astype(np.uint8)
    img_c = np.stack([cb, 235 - cb, cb], axis=-1)
    return img_a, img_b, img_c


def _seed_three_split_dataset(ws: Path) -> Path:
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    ds_dir = ws / "data" / "datasets" / "campus6"
    (ds_dir / "images").mkdir(parents=True)
    (ds_dir / "labels").mkdir(parents=True)
    (ds_dir / "splits").mkdir(parents=True)
    (ds_dir / "data.yaml").write_text(
        "path: data/datasets/campus6\n"
        "train: splits/train.txt\n"
        "val: splits/val.txt\n"
        "test: splits/test.txt\n"
        "names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
        encoding="utf-8",
    )
    img_a, img_b, img_c = _make_orthogonal_patterns()
    for sp_name, stem, arr, cls_id in (
        ("train", "gateA_20261206_c01_f000001", img_a, 0),
        ("val", "gateA_20261206_c02_f000001", img_b, 2),
        ("test", "gateA_20261206_c03_f000001", img_c, 4),
    ):
        cv2.imwrite(str(ds_dir / "images" / f"{stem}.jpg"), arr)
        (ds_dir / "labels" / f"{stem}.txt").write_text(
            f"{cls_id} 0.500000 0.500000 0.250000 0.250000\n",
            encoding="utf-8",
        )
        (ds_dir / "splits" / f"{sp_name}.txt").write_text(
            f"data/datasets/campus6/images/{stem}.jpg\n",
            encoding="utf-8",
        )
    (ds_dir / "annotations_meta.json").write_text(
        json.dumps(
            {
                "frames": {
                    f"{stem}.jpg": {"label_source": "human", "reviewed": True}
                    for stem in (
                        "gateA_20261206_c01_f000001",
                        "gateA_20261206_c02_f000001",
                        "gateA_20261206_c03_f000001",
                    )
                }
            }
        ),
        encoding="utf-8",
    )
    return ds_dir


class TestFreezeVerifyAndProvenanceUnit:
    """Unit verification for `[REQ-014-01]` through `[REQ-014-06]`."""

    def test_req_014_01_and_04_v2_manifest_lf_portability_and_verify_tamper_detection(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-014-01][REQ-014-04]` `v2` hash is CRLF/LF invariant, verifies `v1`/`v2`, and detects tampering."""
        ws = tmp_path / "ws_v2"
        ds_dir = _seed_three_split_dataset(ws)

        manifest_lf = freeze_dataset_version(ds_dir, repo_root=ws)
        assert manifest_lf["manifest_hash_version"] == 2
        sha_lf = manifest_lf["manifest_sha256"]
        assert len(sha_lf) == 64

        ver = verify_dataset_manifest(ds_dir, expected_sha256=sha_lf, repo_root=ws)
        assert ver["verified"] is True
        assert ver["manifest_sha256"] == sha_lf

        # Convert data.yaml and every .txt label to Windows CRLF -> v2 hash MUST remain identical
        yaml_p = ds_dir / "data.yaml"
        yaml_p.write_bytes(yaml_p.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8"))
        for lbl_p in (ds_dir / "labels").glob("*.txt"):
            lbl_p.write_bytes(lbl_p.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8"))

        ver_crlf = verify_dataset_manifest(ds_dir, expected_sha256=sha_lf, repo_root=ws)
        assert ver_crlf["verified"] is True
        assert freeze_dataset_version(ds_dir, repo_root=ws)["manifest_sha256"] == sha_lf

        # Tampering with any label coordinate after freeze MUST fail closed
        target_lbl = ds_dir / "labels" / "gateA_20261206_c03_f000001.txt"
        target_lbl.write_text("4 0.410000 0.500000 0.250000 0.250000\n", encoding="utf-8")
        with pytest.raises(ValueError, match="manifest|mismatch|tamper"):
            verify_dataset_manifest(ds_dir, expected_sha256=sha_lf, repo_root=ws)

    def test_req_014_02_freeze_rejects_missing_label_files_and_accepts_empty_hard_negatives(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-014-02]` Missing `.txt` label raises `FileNotFoundError`; explicit 0-byte `.txt` background passes."""
        ws = tmp_path / "ws_lbl"
        ds_dir = _seed_three_split_dataset(ws)

        missing_lbl = ds_dir / "labels" / "gateA_20261206_c02_f000001.txt"
        missing_lbl.unlink()
        with pytest.raises(FileNotFoundError, match="gateA_20261206_c02_f000001"):
            freeze_dataset_version(ds_dir, repo_root=ws)

        # Explicit 0-byte .txt file represents a verified empty/hard-negative background frame
        missing_lbl.write_text("", encoding="utf-8")
        manifest = freeze_dataset_version(ds_dir, repo_root=ws)
        assert manifest["total_images"] == 3

    def test_req_014_03_provenance_gate_blocks_unreviewed_auto_eval_splits_and_allows_bootstrap_train(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-014-03]` Unreviewed `auto` labels block `val`/`test` freeze; human review unlocks `thesis_eval_ready`."""
        ws = tmp_path / "ws_prov"
        ds_dir = _seed_three_split_dataset(ws)
        annotator = AnnotationStudioService(
            repo_root=ws,
            pre_annotator_override=_StubPreAnnotator(),
        )

        all_imgs = [p.name for p in sorted((ds_dir / "images").glob("*.jpg"))]
        annotator.auto_label_frames(all_imgs, model_scale="yolov8s", persist=True)

        frames_info = {f["image_name"]: f for f in annotator.list_frames()}
        assert all(f["label_source"] == "auto" and f["reviewed"] is False for f in frames_info.values())

        # Freezing with unreviewed auto labels in val/test MUST fail closed
        with pytest.raises(ValueError, match="review|auto"):
            freeze_dataset_version(ds_dir, repo_root=ws)

        # Reviewing val and test frames unlocks freeze (train may retain reviewed=False auto labels with share recorded)
        annotator.mark_frames_reviewed(
            ["gateA_20261206_c02_f000001.jpg", "gateA_20261206_c03_f000001.jpg"],
            reviewed=True,
        )
        manifest = freeze_dataset_version(ds_dir, repo_root=ws)
        assert manifest["thesis_eval_ready"] is True
        assert manifest["quality_tier"] == "thesis_reviewed"
        assert manifest["provenance"]["eval_human_reviewed_ratio"] == 1.0

        # Train-only bootstrap auto dataset (val=0, test=0) freezes as bootstrap_auto_only unless require_thesis_grade=True
        ws_boot = tmp_path / "ws_boot"
        ds_boot = _seed_three_split_dataset(ws_boot)
        (ds_boot / "splits" / "val.txt").write_text("", encoding="utf-8")
        (ds_boot / "splits" / "test.txt").write_text("", encoding="utf-8")
        boot_ann = AnnotationStudioService(
            repo_root=ws_boot,
            pre_annotator_override=_StubPreAnnotator(),
        )
        boot_ann.auto_label_frames(
            ["gateA_20261206_c01_f000001.jpg"], model_scale="yolov8s", persist=True
        )
        boot_manifest = freeze_dataset_version(ds_boot, repo_root=ws_boot)
        assert boot_manifest["quality_tier"] == "bootstrap_auto_only"
        assert boot_manifest["thesis_eval_ready"] is False
        with pytest.raises(ValueError, match="thesis"):
            freeze_dataset_version(ds_boot, repo_root=ws_boot, require_thesis_grade=True)

    def test_req_014_05_zip_entry_cap_actual_decompressed_bytes_and_snapshot_copy(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-014-05]` Cap archive entry count and streamed decompressed bytes; support immutable `.snapshots/` copy."""
        dst_labels = tmp_path / "labels_out"

        many_zip = tmp_path / "too_many.zip"
        with zipfile.ZipFile(many_zip, "w") as zf:
            for i in range(12):
                zf.writestr(f"f_{i:03d}.txt", "0 0.5 0.5 0.2 0.2\n")
        with pytest.raises(ConfigValidationError, match="entries|member"):
            import_cvat_yolo_zip(
                zip_path=many_zip,
                dest_labels_dir=dst_labels,
                expected_stems={f"f_{i:03d}" for i in range(12)},
                max_entries=5,
            )

        big_zip = tmp_path / "big_stream.zip"
        with zipfile.ZipFile(big_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("f_001.txt", ("0 0.5 0.5 0.2 0.2\n" * 400))
        # Simulate central-directory infolist() reporting 10 bytes while zf.open(filename) streams real payload
        import copy
        orig_infolist = zipfile.ZipFile.infolist

        def _spoofed_infolist(self_zf: zipfile.ZipFile):
            cloned = []
            for inf in orig_infolist(self_zf):
                c_inf = copy.copy(inf)
                c_inf.file_size = 10
                cloned.append(c_inf)
            return cloned

        mp = pytest.MonkeyPatch()
        mp.setattr(zipfile.ZipFile, "infolist", _spoofed_infolist)
        try:
            with pytest.raises(ConfigValidationError, match="byte|limit|size|spoof"):
                import_cvat_yolo_zip(
                    zip_path=big_zip,
                    dest_labels_dir=dst_labels,
                    expected_stems={"f_001"},
                    max_uncompressed_bytes=512,
                )
        finally:
            mp.undo()
        assert not (dst_labels / "f_001.txt").exists()

        # Optional snapshot_on_freeze creates immutable snapshot without chmod-locking working ds_dir
        ws = tmp_path / "ws_snap"
        ds_dir = _seed_three_split_dataset(ws)
        snap_manifest = freeze_dataset_version(
            ds_dir, repo_root=ws, snapshot_on_freeze=True
        )
        snap_rel = snap_manifest["snapshot_dir"]
        assert snap_rel
        snap_abs = ws / snap_rel
        assert (snap_abs / "freeze_manifest.json").is_file()
        # Working dataset remains writable for next iteration
        (ds_dir / "notes_next_iter.txt").write_text("ok\n", encoding="utf-8")

    def test_req_014_06_docs_and_lifecycle_guide_present(self) -> None:
        """`[REQ-014-06]` Spec 014 and updated dataset lifecycle how-to exist and document provenance & privacy."""
        spec_file = REPO_ROOT / "docs" / "specs" / "014-freeze-verify-and-label-provenance.md"
        howto_file = REPO_ROOT / "docs" / "how-to" / "dataset-cvat-and-training.md"

        assert spec_file.is_file()
        assert howto_file.is_file()

        spec_txt = spec_file.read_text(encoding="utf-8")
        howto_txt = howto_file.read_text(encoding="utf-8")
        assert "[REQ-014-01]" in spec_txt and "[REQ-014-05]" in spec_txt
        assert "Confidential" in howto_txt and "verify" in howto_txt.lower()
