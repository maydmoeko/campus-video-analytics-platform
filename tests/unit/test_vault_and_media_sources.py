"""Unit tests for `SPEC-004` (`[REQ-CVA-22]` and `[REQ-CVA-24]`).

Verifies:
  * `[REQ-CVA-22]`: `DataVaultService` indexes all 6 repository asset categories
    (`raw_videos`, `train_data`, `val_data`, `test_data`, `pretrained_models`, `trained_models`),
    supports fast pagination + search filtering, and strictly blocks path traversal or
    non-media prefixes (`configs/`, `.env`, `models/weights/*.pt`) in `resolve_media_file`.
  * `[REQ-CVA-24]`: `parse_capture_target` resolves repo-local videos, `rtsp://`, `webcam:0..3`,
    and LAN `http(s)://` phone camera streams while blocking SSRF link-local (`169.254.169.254`)
    and loopback (`127.0.0.1`, `localhost`) HTTP targets.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from video_analytics.capture.video_source import parse_capture_target
from video_analytics.common.config import ConfigValidationError
from video_analytics.dataset.vault import DataVaultService, VALID_VAULT_CATEGORIES


def _write_tiny_mp4(dst: Path, *, frames: int = 4) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240)
    )
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((240, 320, 3), 40 + i * 10, dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()


def _write_tiny_jpg(dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((120, 160, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(dst), img)


class TestDataVaultAndCaptureTargets:
    """`SPEC-004` unit tests for `[REQ-CVA-22]` and `[REQ-CVA-24]`."""

    def test_req_cva_22_vault_indexer_categories_pagination_and_path_guard(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-CVA-22]` Index 6 vault categories with pagination and strict media path confinement."""
        repo = tmp_path / "repo"
        _write_tiny_mp4(repo / "data/raw/video_records/2022-05-17_pm/cctv_01.mp4")
        _write_tiny_mp4(repo / "data/raw/uploads/2026-11-12/phone_upload.mp4")

        # Curated Campus6 split frames + legacy crops
        c6_img = repo / "data/datasets/campus6/images/gateA_20261112_c1_day_f000000.jpg"
        _write_tiny_jpg(c6_img)
        c6_lbl = repo / "data/datasets/campus6/labels/gateA_20261112_c1_day_f000000.txt"
        c6_lbl.parent.mkdir(parents=True, exist_ok=True)
        c6_lbl.write_text("2 0.5 0.5 0.2 0.2\n0 0.3 0.6 0.1 0.2\n", encoding="utf-8")

        splits_dir = repo / "data/datasets/campus6/splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        (splits_dir / "train.txt").write_text(
            "data/datasets/campus6/images/gateA_20261112_c1_day_f000000.jpg\n",
            encoding="utf-8",
        )
        (splits_dir / "val.txt").write_text("", encoding="utf-8")
        (splits_dir / "test.txt").write_text("", encoding="utf-8")

        _write_tiny_jpg(repo / "data/raw/legacy_classification_crops/train/images/leg_tr1.jpg")
        _write_tiny_jpg(repo / "data/raw/legacy_classification_crops/val/images/leg_val1.jpg")
        _write_tiny_jpg(repo / "data/raw/legacy_classification_crops/test/images/leg_te1.jpg")
        _write_tiny_jpg(repo / "data/raw/web_supplement/web_sample_0001.jpg")

        weights_dir = repo / "models/weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        (weights_dir / "yolov8s.pt").write_bytes(b"coco-pretrained-fp32")
        (weights_dir / "yolov8s_campus6_best.pt").write_bytes(b"campus6-trained-fp32")

        # Sensitive files in isolated temp dir ONLY to verify media path blocker
        (repo / ".env").write_text("DUMMY=1\n", encoding="utf-8")
        (repo / "configs").mkdir(parents=True, exist_ok=True)
        (repo / "configs/model.yaml").write_text("scale: yolov8s\n", encoding="utf-8")

        vault = DataVaultService(repo_root=repo)
        summary = vault.get_summary_counts()
        for cat in VALID_VAULT_CATEGORIES:
            assert cat in summary
        assert summary["raw_videos"] == 2
        assert summary["train_data"] == 2
        assert summary["val_data"] == 1
        assert summary["test_data"] == 1
        assert summary["pretrained_models"] >= 3  # yolov8n/s/m + web_supplement
        assert summary["trained_models"] >= 1

        # Paginated query & search filter
        raw_p1 = vault.list_assets("raw_videos", page=1, per_page=1)
        assert raw_p1["total"] == 2
        assert len(raw_p1["items"]) == 1

        phone_filtered = vault.list_assets("raw_videos", q="phone")
        assert phone_filtered["total"] == 1
        assert phone_filtered["items"][0]["source_group"] == "upload"

        train_res = vault.list_assets("train_data", page=1, per_page=10)
        c6_entry = next(
            i for i in train_res["items"] if "gateA_20261112" in i["name"]
        )
        assert c6_entry["box_count"] == 2

        # Media path allowlist & traversal rejection
        valid_media = vault.resolve_media_file(
            "data/raw/uploads/2026-11-12/phone_upload.mp4"
        )
        assert valid_media.is_file()

        for forbidden in (
            ".env",
            "../outside.mp4",
            "data/raw/../../.env",
            "configs/model.yaml",
            "models/weights/yolov8s.pt",
        ):
            with pytest.raises(ConfigValidationError):
                vault.resolve_media_file(forbidden)

    def test_req_cva_24_parse_capture_target_webcam_rtsp_http_ssrf_guard(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-CVA-24]` Resolve webcam, RTSP, LAN phone HTTP, and local files while blocking SSRF."""
        repo = tmp_path / "repo"
        clip = repo / "data/raw/uploads/sample.mp4"
        _write_tiny_mp4(clip)

        t_file = parse_capture_target("data/raw/uploads/sample.mp4", repo_root=repo)
        assert t_file.kind == "file"
        assert t_file.is_live is False
        assert t_file.source_uri == "data/raw/uploads/sample.mp4"

        t_cam0 = parse_capture_target("webcam:0", repo_root=repo)
        assert t_cam0.kind == "webcam"
        assert t_cam0.open_arg == 0
        assert t_cam0.is_live is True

        t_cam1 = parse_capture_target("1", repo_root=repo)
        assert t_cam1.kind == "webcam"
        assert t_cam1.open_arg == 1

        t_rtsp = parse_capture_target("rtsp://192.168.10.20:554/live", repo_root=repo)
        assert t_rtsp.kind == "rtsp"
        assert t_rtsp.is_live is True

        t_phone = parse_capture_target("http://192.168.1.42:8080/video", repo_root=repo)
        assert t_phone.kind == "http_stream"
        assert t_phone.is_live is True

        # SSRF blocks: cloud link-local metadata & loopback internal services
        for ssrf_url in (
            "http://169.254.169.254/latest/meta-data/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://127.0.0.1:5000/api/stats",
            "http://localhost:8080/video",
            "http://0.0.0.0:8000/stream",
        ):
            with pytest.raises(ConfigValidationError):
                parse_capture_target(ssrf_url, repo_root=repo)

        # Explicit test override allows loopback HTTP stream, but NEVER link-local metadata
        t_loop = parse_capture_target(
            "http://127.0.0.1:8080/video",
            repo_root=repo,
            allow_loopback_http=True,
        )
        assert t_loop.kind == "http_stream"
        with pytest.raises(ConfigValidationError):
            parse_capture_target(
                "http://169.254.169.254/latest/meta-data/",
                repo_root=repo,
                allow_loopback_http=True,
            )

        # Path traversal outside repo_root must fail
        with pytest.raises(ConfigValidationError):
            parse_capture_target("../../escape.mp4", repo_root=repo)

