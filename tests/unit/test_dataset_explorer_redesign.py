"""Requirement-linked unit tests for the Dataset Explorer Redesign (`[REQ-EXP-01]`..`[REQ-EXP-04]`).

Covers:
  * `[REQ-EXP-01]`: Folder-only `build_explorer_tree` (`folders_only=True` default never emits
    `"kind": "file"` nodes even with 310+ `.txt` labels, 310+ `.jpg` frames, and 22+ `.mp4`
    videos, while keeping accurate recursive `item_count`/`total_bytes` and `folders_only=False`
    fallback).
  * `[REQ-EXP-02]`: `inspect_explorer_node` pagination (`total_pages`, `eff_page` clamping),
    deterministic sorting (`name_asc`, `name_desc`, `size_desc`, `type_asc`, unknown -> `name_asc`)
    in both physical directories and `virtual://splits/*`, `parent_path` confinement (`None` at
    roots and virtual splits), structured `breadcrumbs`, `thumb_url` on media items, and active
    `images/` slice `box_count`/`has_label_file` hydration.
  * `[REQ-EXP-03]`: `create_explorer_thumbnail` image resize JPEG caching, video frame
    extraction, width clamping `[64, 640]`, strict confinement (`ConfigValidationError` /
    `FileNotFoundError`), and corrupt-media decode error handling.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest

from video_analytics.common.config import ConfigValidationError
from video_analytics.common.paths import ProjectPaths
from video_analytics.dataset.explorer import (
    build_explorer_tree,
    create_explorer_thumbnail,
    inspect_explorer_node,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_test_clip(
    dst: Path, *, fps: float = 15.0, frames: int = 10, size: tuple[int, int] = (320, 180)
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.full((h, w, 3), 50 + (idx * 15) % 180, dtype=np.uint8)
            cv2.rectangle(img, (20 + idx * 8, 40), (90 + idx * 8, 120), (30, 160, 230), -1)
            writer.write(img)
    finally:
        writer.release()


def _write_test_image(dst: Path, *, size: tuple[int, int] = (640, 360), color: tuple[int, int, int] = (90, 140, 200)) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = color
    cv2.rectangle(img, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), (20, 210, 120), -1)
    assert cv2.imwrite(str(dst), img)


def _iter_tree_nodes(nodes: list[dict]) -> list[dict]:
    out: list[dict] = []
    stack = list(nodes)
    while stack:
        node = stack.pop(0)
        out.append(node)
        children = node.get("children") or []
        if children:
            stack = list(children) + stack
    return out


@pytest.fixture()
def large_explorer_workspace(tmp_path: Path) -> tuple[Path, ProjectPaths]:
    """Build an isolated workspace mirroring large labels/ (315), images/ (315), and video_records (24)."""
    ws = tmp_path / "ws"
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    (ws / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")
    (ws / ".env").write_text("UNIT_SECRET_TOKEN=must_never_leak\n", encoding="utf-8")

    paths = ProjectPaths(ws)
    ds_dir = paths.active_dataset_dir
    (ds_dir / "images").mkdir(parents=True, exist_ok=True)
    (ds_dir / "labels").mkdir(parents=True, exist_ok=True)
    (ds_dir / "splits").mkdir(parents=True, exist_ok=True)
    (ds_dir / "data.yaml").write_text(
        "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
        "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
        encoding="utf-8",
    )

    # 315 images + 315 label files (mixed: labeled boxes, 0-box empty hard-negative, and 5 unlabeled)
    train_lines: list[str] = []
    val_lines: list[str] = []
    meta_frames: dict[str, dict] = {}
    for i in range(315):
        stem = f"gateA_20220517_clip01_day_f{i:06d}"
        img_path = ds_dir / "images" / f"{stem}.jpg"
        # Create valid small JPEG images fast with varying byte sizes
        raw_img = np.full((90, 160, 3), (i * 19) % 240, dtype=np.uint8)
        if i % 3 == 0:
            cv2.circle(raw_img, (80, 45), 25, (255, 80, 20), -1)
        cv2.imwrite(str(img_path), raw_img, [int(cv2.IMWRITE_JPEG_QUALITY), 65 + (i % 30)])

        if i < 310:
            lbl_path = ds_dir / "labels" / f"{stem}.txt"
            if i % 10 == 0:
                lbl_path.write_text("", encoding="utf-8")
            else:
                lbl_path.write_text(
                    "2 0.500000 0.500000 0.200000 0.200000\n"
                    + ("0 0.250000 0.600000 0.100000 0.250000\n" if i % 2 == 0 else ""),
                    encoding="utf-8",
                )
        rel = f"data/datasets/campus6/images/{stem}.jpg"
        if i < 200:
            train_lines.append(rel)
            meta_frames[f"{stem}.jpg"] = {"condition": "day", "label_source": "human", "reviewed": True}
        elif i < 260:
            val_lines.append(rel)
            meta_frames[f"{stem}.jpg"] = {"condition": "day", "label_source": "auto", "reviewed": False}

    (ds_dir / "splits" / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (ds_dir / "splits" / "val.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    (ds_dir / "splits" / "test.txt").write_text("", encoding="utf-8")
    (ds_dir / "annotations_meta.json").write_text(
        json.dumps({"frames": meta_frames}), encoding="utf-8"
    )

    # 24 video clips under data/datasets/video_records/2022-05-17_pm/
    vid_dir = paths.primary_raw_videos_dir / "2022-05-17_pm"
    vid_dir.mkdir(parents=True, exist_ok=True)
    # Create 2 real playable MP4 clips + 22 additional lightweight valid mp4 placeholders or clips
    _write_test_clip(vid_dir / "vlc-record-2022-05-17-16h57m24s-rtsp___192.168.10.2_554_cam_realmonitor-.mp4", frames=20)
    _write_test_clip(vid_dir / "vlc-record-2022-05-17-17h00m00s-cam.mp4", frames=6)
    for idx in range(2, 24):
        shutil.copy2(
            vid_dir / "vlc-record-2022-05-17-17h00m00s-cam.mp4",
            vid_dir / f"vlc-record-2022-05-17-17h{idx:02d}m00s-cam.mp4",
        )

    # Snapshots, tracking_gt, and models/training
    snap_dir = paths.datasets_dir / ".snapshots" / "abc123def456"
    (snap_dir / "images").mkdir(parents=True, exist_ok=True)
    _write_test_image(snap_dir / "images" / "snap_01.jpg", size=(320, 180))

    paths.tracking_gt_dir.mkdir(parents=True, exist_ok=True)
    (paths.tracking_gt_dir / "gateA_seq01_gt.txt").write_text("1,1,10,20,30,40,1,2,1\n", encoding="utf-8")

    (paths.models_dir / "weights").mkdir(parents=True, exist_ok=True)
    (paths.models_dir / "weights" / "yolov8s.pt").write_bytes(b"stub-weights-payload")
    run_dir = paths.models_dir / "training" / "campus6_run_01"
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_test_image(run_dir / "results.png", size=(800, 500))
    (run_dir / "results.csv").write_text("epoch,metrics/mAP50(B)\n1,0.81\n", encoding="utf-8")

    return ws, paths


class TestDatasetExplorerRedesignUnit:
    """Black-box unit tests for `[REQ-EXP-01]`, `[REQ-EXP-02]`, and `[REQ-EXP-03]`."""

    def test_req_exp_01_folder_only_tree_omits_files_and_preserves_recursive_stats(
        self, large_explorer_workspace: tuple[Path, ProjectPaths]
    ) -> None:
        """`[REQ-EXP-01]` Default `build_explorer_tree(folders_only=True)` emits zero file nodes while preserving counts/bytes and `folders_only=False` fallback."""
        ws, paths = large_explorer_workspace

        tree = build_explorer_tree(ws, paths)
        assert tree["active_dataset_path"] == paths.active_dataset_rel
        roots_by_key = {r["key"]: r for r in tree["roots"]}
        assert {"raw", "splits_view", "dataset", "snapshots", "tracking_gt", "models"} <= set(roots_by_key)

        all_nodes = _iter_tree_nodes(tree["roots"])
        file_nodes = [n for n in all_nodes if n.get("kind") == "file"]
        assert file_nodes == [], f"Folder-only tree must not include file nodes, found: {file_nodes[:5]}"

        # Verify recursive counts and bytes remain accurate for large folders
        ds_root = roots_by_key["dataset"]
        ds_children = {c["name"]: c for c in ds_root["children"]}
        assert ds_children["images"]["kind"] == "directory"
        assert ds_children["images"]["item_count"] == 315
        assert ds_children["images"]["total_bytes"] > 0
        assert ds_children["labels"]["kind"] == "directory"
        assert ds_children["labels"]["item_count"] == 310
        assert ds_children["labels"]["total_bytes"] > 0
        assert ds_children["labels"]["children"] == []

        raw_root = roots_by_key["raw"]
        raw_dir = raw_root["children"][0]
        pm_folder = next(c for c in raw_dir["children"] if c["name"] == "2022-05-17_pm")
        assert pm_folder["kind"] == "directory"
        assert pm_folder["item_count"] == 24
        assert pm_folder["total_bytes"] > 0
        assert pm_folder["children"] == []

        # Subdirectory cap raised above 40 (up to 200)
        for sub_i in range(55):
            (paths.models_dir / "training" / f"extra_run_{sub_i:03d}").mkdir(parents=True, exist_ok=True)
        tree_many_dirs = build_explorer_tree(ws, paths)
        mod_root = next(r for r in tree_many_dirs["roots"] if r["key"] == "models")
        training_node = next(c for c in mod_root["children"] if c["name"] == "training")
        assert len(training_node["children"]) == 56  # 55 extra + campus6_run_01

        # Optional legacy fallback folders_only=False still includes non-image files when explicitly requested
        legacy_tree = build_explorer_tree(ws, paths, folders_only=False)
        legacy_nodes = _iter_tree_nodes(legacy_tree["roots"])
        assert any(n.get("kind") == "file" for n in legacy_nodes)

    @pytest.mark.parametrize(
        "sort_mode",
        ["name_asc", "name_desc", "size_desc", "type_asc", "unknown_sort_mode"],
    )
    def test_req_exp_02_inspect_sorting_pagination_clamping_and_virtual_splits(
        self, large_explorer_workspace: tuple[Path, ProjectPaths], sort_mode: str
    ) -> None:
        """`[REQ-EXP-02]` Sorting, `total_pages`, and `eff_page` clamping work identically in directories and `virtual://splits/*`."""
        ws, paths = large_explorer_workspace
        expected_sort = "name_asc" if sort_mode == "unknown_sort_mode" else sort_mode

        # 1. Physical directory with mixed subdirs and files (campus6 root)
        res_dir = inspect_explorer_node(
            ws, paths, "data/datasets/campus6", page=999, per_page=3, sort=sort_mode
        )
        assert res_dir["sort"] == expected_sort
        assert res_dir["total_pages"] >= 2
        assert res_dir["page"] == res_dir["total_pages"]
        assert len(res_dir["items"]) >= 1

        # Full page of campus6 to verify directories-first + item ordering
        full_dir = inspect_explorer_node(
            ws, paths, "data/datasets/campus6", page=1, per_page=50, sort=sort_mode
        )
        items = full_dir["items"]
        dir_indices = [idx for idx, it in enumerate(items) if it["kind"] == "directory"]
        file_indices = [idx for idx, it in enumerate(items) if it["kind"] == "file"]
        assert dir_indices and file_indices and max(dir_indices) < min(file_indices)

        file_items = [items[idx] for idx in file_indices]
        if expected_sort == "name_asc":
            assert [it["name"] for it in file_items] == sorted(
                (it["name"] for it in file_items), key=str.lower
            )
        elif expected_sort == "name_desc":
            assert [it["name"] for it in file_items] == sorted(
                (it["name"] for it in file_items), key=str.lower, reverse=True
            )
        elif expected_sort == "size_desc":
            assert [( -int(it["size_bytes"]), it["name"].lower()) for it in file_items] == sorted(
                (-int(it["size_bytes"]), it["name"].lower()) for it in file_items
            )
        elif expected_sort == "type_asc":
            assert [(it["preview_kind"], it["name"].lower()) for it in file_items] == sorted(
                (it["preview_kind"], it["name"].lower()) for it in file_items
            )

        # 2. Virtual split sorting + page clamping
        res_vs = inspect_explorer_node(
            ws, paths, "virtual://splits/train", page=999, per_page=48, sort=sort_mode
        )
        assert res_vs["kind"] == "virtual_split"
        assert res_vs["sort"] == expected_sort
        assert res_vs["total"] == 200
        assert res_vs["total_pages"] == 5  # ceil(200 / 48)
        assert res_vs["page"] == 5
        assert len(res_vs["items"]) == 8  # 200 - 4*48

        vs_p1 = inspect_explorer_node(
            ws, paths, "virtual://splits/train", page=1, per_page=200, sort=sort_mode
        )
        vs_items = vs_p1["items"]
        if expected_sort == "name_asc":
            assert [it["name"] for it in vs_items] == sorted(
                (it["name"] for it in vs_items), key=str.lower
            )
        elif expected_sort == "name_desc":
            assert [it["name"] for it in vs_items] == sorted(
                (it["name"] for it in vs_items), key=str.lower, reverse=True
            )
        elif expected_sort == "size_desc":
            assert [(-int(it["size_bytes"]), it["name"].lower()) for it in vs_items] == sorted(
                (-int(it["size_bytes"]), it["name"].lower()) for it in vs_items
            )

    def test_req_exp_02_parent_path_breadcrumbs_thumb_url_and_active_images_hydration(
        self, large_explorer_workspace: tuple[Path, ProjectPaths]
    ) -> None:
        """`[REQ-EXP-02]` `parent_path` confinement, `breadcrumbs`, `thumb_url`, and active `images/` slice hydration."""
        ws, paths = large_explorer_workspace

        # Root directories must have parent_path == None (never escape to 'data/' or 'data/datasets/')
        for root_rel in (
            "data/datasets/campus6",
            "data/datasets/video_records",
            "data/datasets/.snapshots",
            "data/tracking_gt",
            "models",
            "virtual://splits/train",
        ):
            info = inspect_explorer_node(ws, paths, root_rel)
            assert info["parent_path"] is None, f"Root {root_rel} leaked parent_path={info['parent_path']!r}"
            assert isinstance(info["breadcrumbs"], list) and len(info["breadcrumbs"]) >= 1

        # Virtual split breadcrumbs
        vs_info = inspect_explorer_node(ws, paths, "virtual://splits/val")
        assert vs_info["breadcrumbs"] == [
            {"label": "virtual://splits", "path": None, "clickable": False},
            {"label": "val/", "path": "virtual://splits/val", "clickable": True},
        ]
        assert all(it["thumb_url"].startswith("/api/dataset/explorer/thumb?path=") for it in vs_info["items"])

        # Nested directory & file parent_path + breadcrumbs
        img_dir_info = inspect_explorer_node(
            ws, paths, "data/datasets/campus6/images", page=1, per_page=24
        )
        assert img_dir_info["parent_path"] == "data/datasets/campus6"
        assert img_dir_info["total"] == 315
        assert img_dir_info["total_pages"] == 14
        assert len(img_dir_info["items"]) == 24
        crumbs = img_dir_info["breadcrumbs"]
        # Unconfined 'data' and 'datasets' prefixes must not be clickable
        assert crumbs[0]["clickable"] is False and crumbs[0]["path"] is None
        assert crumbs[1]["clickable"] is False and crumbs[1]["path"] is None
        assert crumbs[-2] == {"label": "campus6", "path": "data/datasets/campus6", "clickable": True}
        assert crumbs[-1] == {"label": "images", "path": "data/datasets/campus6/images", "clickable": True}

        # Active images/ paginated slice hydrates box_count, has_label_file, and thumb_url
        for it in img_dir_info["items"]:
            assert it["thumb_url"].startswith("/api/dataset/explorer/thumb?path=")
            assert "has_label_file" in it
            assert "box_count" in it

        # Verify exact label hydration on page 14 (indices 312..314 are unlabeled)
        last_page = inspect_explorer_node(
            ws, paths, "data/datasets/campus6/images", page=14, per_page=24, sort="name_asc"
        )
        by_name = {it["name"]: it for it in last_page["items"]}
        assert by_name["gateA_20220517_clip01_day_f000312.jpg"]["has_label_file"] is False
        assert by_name["gateA_20220517_clip01_day_f000312.jpg"]["box_count"] == 0

        # Non-media directory (labels/) has thumb_url == None
        lbl_dir_info = inspect_explorer_node(ws, paths, "data/datasets/campus6/labels", page=1, per_page=10)
        assert all(it["thumb_url"] is None for it in lbl_dir_info["items"])

        # Deep video file parent_path + breadcrumbs
        vid_rel = "data/datasets/video_records/2022-05-17_pm/vlc-record-2022-05-17-17h00m00s-cam.mp4"
        vid_info = inspect_explorer_node(ws, paths, vid_rel)
        assert vid_info["parent_path"] == "data/datasets/video_records/2022-05-17_pm"
        assert vid_info["breadcrumbs"][-1]["clickable"] is True

    def test_req_exp_03_create_explorer_thumbnail_caching_clamping_confinement_and_errors(
        self, large_explorer_workspace: tuple[Path, ProjectPaths]
    ) -> None:
        """`[REQ-EXP-03]` Thumbnails cache JPEG under `explorer_thumbs/`, clamp `[64, 640]`, extract video posters, and enforce confinement."""
        ws, paths = large_explorer_workspace
        thumb_dir = paths.interim_dir / "explorer_thumbs"

        # 1. Image thumbnail from models/training/ (proves coverage beyond DataVaultService)
        plot_rel = "models/training/campus6_run_01/results.png"
        t_path = create_explorer_thumbnail(ws, paths, plot_rel, max_width=320)
        assert t_path.is_file()
        assert t_path.parent.resolve() == thumb_dir.resolve()
        raw_bytes = t_path.read_bytes()
        assert raw_bytes[:2] == b"\xff\xd8"
        arr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr is not None and arr.shape[1] == 320

        # Cache hit preserves file identity / mtime
        mtime_before = t_path.stat().st_mtime_ns
        t_path_2 = create_explorer_thumbnail(ws, paths, plot_rel, max_width=320)
        assert t_path_2 == t_path
        assert t_path_2.stat().st_mtime_ns == mtime_before

        # 2. Width clamping [64, 640]
        t_small = create_explorer_thumbnail(ws, paths, plot_rel, max_width=12)
        arr_small = cv2.imdecode(np.frombuffer(t_small.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr_small is not None and arr_small.shape[1] == 64

        t_large = create_explorer_thumbnail(ws, paths, plot_rel, max_width=2400)
        arr_large = cv2.imdecode(np.frombuffer(t_large.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr_large is not None and arr_large.shape[1] == 640

        # 3. Video poster extraction
        vid_rel = "data/datasets/video_records/2022-05-17_pm/vlc-record-2022-05-17-16h57m24s-rtsp___192.168.10.2_554_cam_realmonitor-.mp4"
        v_thumb = create_explorer_thumbnail(ws, paths, vid_rel, max_width=320)
        assert v_thumb.is_file()
        v_bytes = v_thumb.read_bytes()
        assert v_bytes[:2] == b"\xff\xd8"
        v_arr = cv2.imdecode(np.frombuffer(v_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert v_arr is not None and v_arr.shape[1] <= 320

        # 4. Snapshot image thumbnail
        snap_thumb = create_explorer_thumbnail(
            ws, paths, "data/datasets/.snapshots/abc123def456/images/snap_01.jpg", max_width=240
        )
        assert snap_thumb.is_file() and snap_thumb.read_bytes()[:2] == b"\xff\xd8"

        # 5. Path confinement & missing file errors
        for bad in (
            "../.env",
            ".env",
            "data/datasets/../../.env",
            "configs/model.yaml",
            "/etc/passwd",
            "data/datasets/campus6/data.yaml",
        ):
            with pytest.raises(ConfigValidationError):
                create_explorer_thumbnail(ws, paths, bad)

        with pytest.raises(FileNotFoundError):
            create_explorer_thumbnail(ws, paths, "data/datasets/campus6/images/nonexistent.jpg")

        # 6. Corrupt / empty media raises a distinct decode error without leaking ws path
        corrupt_img = paths.dataset_images_dir / "corrupt_frame.jpg"
        corrupt_img.write_bytes(b"not-a-valid-jpeg-at-all")
        with pytest.raises(Exception) as exc_img:
            create_explorer_thumbnail(ws, paths, "data/datasets/campus6/images/corrupt_frame.jpg")
        assert not isinstance(exc_img.value, (FileNotFoundError, ConfigValidationError))

        corrupt_vid = paths.primary_raw_videos_dir / "2022-05-17_pm" / "empty_clip.mp4"
        corrupt_vid.write_bytes(b"")
        with pytest.raises(Exception) as exc_vid:
            create_explorer_thumbnail(
                ws, paths, "data/datasets/video_records/2022-05-17_pm/empty_clip.mp4"
            )
        assert not isinstance(exc_vid.value, (FileNotFoundError, ConfigValidationError))
