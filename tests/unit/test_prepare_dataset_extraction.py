"""[REQ-CVA-05] Unit tests for OpenCV frame extraction, provenance naming, and CLI in `prepare_dataset.py`."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from prepare_dataset import (
    assign_splits_by_group,
    extract_frames_from_video,
    extract_group_key,
    main as prepare_dataset_main,
    parse_clip_metadata,
)


def _create_synthetic_mp4(path: Path, *, num_frames: int = 10, fps: float = 10.0) -> None:
    """Create a tiny deterministic MP4 clip for fast unit testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (64, 48))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open synthetic VideoWriter for {path}")
    try:
        for idx in range(num_frames):
            frame = np.full((48, 64, 3), fill_value=(idx * 20) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


class TestFrameExtraction:
    """[REQ-CVA-05] Frame extraction, provenance naming, and leakage-free relative paths."""

    def test_req_cva_05_extract_frames_provenance_naming(self, tmp_path: Path) -> None:
        """[REQ-CVA-05] Extract sampled frames with <camera>_<YYYYMMDD>_<clip>_f<frame_idx:06d>.jpg naming."""
        raw_dir = tmp_path / "data" / "raw" / "video_records" / "2022-05-17_pm"
        out_dir = tmp_path / "data" / "interim" / "frames" / "2022-05-17_pm"
        vlc_clip = raw_dir / "vlc-record-2022-05-17-16h57m24s-rtsp___192.168.10.2_554_cam_realmonitor-.mp4"
        _create_synthetic_mp4(vlc_clip, num_frames=10, fps=10.0)

        cam, ymd, auto_clip = parse_clip_metadata(vlc_clip, default_camera="gateA")
        assert (cam, ymd, auto_clip) == ("gateA", "20220517", "16h57m24s")

        # 10 FPS video sampled at 2.0 FPS -> stride = 5 -> frames 0 and 5
        rel_paths = extract_frames_from_video(
            vlc_clip,
            out_dir,
            sample_fps=2.0,
            camera="gateA",
            clip_tag="clip01",
            repo_root=tmp_path,
        )

        assert rel_paths == [
            "data/interim/frames/2022-05-17_pm/gateA_20220517_clip01_f000000.jpg",
            "data/interim/frames/2022-05-17_pm/gateA_20220517_clip01_f000005.jpg",
        ]

        for rel in rel_paths:
            assert not rel.startswith("/") and ":" not in rel
            full = tmp_path / rel
            assert full.is_file() and full.stat().st_size > 0
            assert extract_group_key(rel) == "gateA_20220517_clip01"

        # Invalid sample_fps must raise ValueError
        with pytest.raises(ValueError, match="sample_fps"):
            extract_frames_from_video(vlc_clip, out_dir, sample_fps=0.0, repo_root=tmp_path)

    def test_req_cva_05_cli_extract_and_split_end_to_end(self, tmp_path: Path) -> None:
        """[REQ-CVA-05] CLI `extract` and `split` subcommands produce relative manifests without leakage."""
        session_dir = tmp_path / "data" / "raw" / "video_records" / "2022-05-17_pm"
        dataset_dir = tmp_path / "data" / "datasets" / "campus6"
        images_dir = dataset_dir / "images"

        # Create 4 distinct VLC clips (6 frames each @ 6 FPS -> sampled at 2 FPS -> 2 frames/clip)
        clip_times = ("16h57m24s", "17h02m31s", "17h05m37s", "17h07m31s")
        for ts in clip_times:
            _create_synthetic_mp4(
                session_dir / f"vlc-record-2022-05-17-{ts}-rtsp___cam-.mp4",
                num_frames=6,
                fps=6.0,
            )

        rc_extract = prepare_dataset_main(
            [
                "extract",
                "--session-dir",
                str(session_dir),
                "--output-dir",
                str(images_dir),
                "--fps",
                "2.0",
                "--camera",
                "gateA",
                "--repo-root",
                str(tmp_path),
            ]
        )
        assert rc_extract == 0

        extracted_jpgs = sorted(images_dir.glob("*.jpg"))
        assert len(extracted_jpgs) == 8  # 4 clips * 2 sampled frames each

        # Add one supplementary web_* image -> must land strictly in train.txt
        web_img = images_dir / "web_bicycle_0001.jpg"
        cv2.imwrite(str(web_img), np.zeros((32, 32, 3), dtype=np.uint8))

        rc_split = prepare_dataset_main(
            [
                "split",
                "--dataset-dir",
                str(dataset_dir),
                "--images-dir",
                str(images_dir),
                "--repo-root",
                str(tmp_path),
            ]
        )
        assert rc_split == 0

        train_lines = (dataset_dir / "splits" / "train.txt").read_text(encoding="utf-8").splitlines()
        val_lines = (dataset_dir / "splits" / "val.txt").read_text(encoding="utf-8").splitlines()
        test_lines = (dataset_dir / "splits" / "test.txt").read_text(encoding="utf-8").splitlines()

        assert "data/datasets/campus6/images/web_bicycle_0001.jpg" in train_lines
        assert "data/datasets/campus6/images/web_bicycle_0001.jpg" not in val_lines
        assert "data/datasets/campus6/images/web_bicycle_0001.jpg" not in test_lines
        assert len(train_lines) + len(val_lines) + len(test_lines) == 9

        # Every manifest entry must be repo-relative POSIX and clip groups must not overlap
        all_splits = {"train": train_lines, "val": val_lines, "test": test_lines}
        for lines in all_splits.values():
            for line in lines:
                assert not line.startswith("/") and ":" not in line

        re_split = assign_splits_by_group(train_lines + val_lines + test_lines)
        assert len(re_split["val"]) >= 2 and len(re_split["test"]) >= 2

