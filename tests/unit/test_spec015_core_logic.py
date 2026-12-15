"""Requirement-linked unit tests for SPEC-015 (`[REQ-015-04]`..`[REQ-015-09]`)."""

from __future__ import annotations

from dataclasses import replace
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from video_analytics.common.config import ConfigValidationError, load_model_config
from video_analytics.counting.virtual_line import map_canvas_point_to_video_coords
from video_analytics.dashboard.services.container import ServiceContainer
from video_analytics.dataset.annotator import AnnotationStudioService
from video_analytics.dataset.curation import (
    compute_dhash64,
    freeze_dataset_version,
    validate_split_anti_leakage,
)
from video_analytics.detection.yolo_detector import Detection, YOLODetector
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    ensure_sqlite_schema_and_views,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_fps_clip(dst: Path, *, fps: float, frames: int = 12, size: tuple[int, int] = (640, 360), seed: int = 1) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    assert writer.isOpened()
    rng = np.random.default_rng(seed)
    try:
        for idx in range(frames):
            img = np.full((h, w, 3), 40 + (idx * 7) % 160, dtype=np.uint8)
            bx = 40 + (idx * 37) % max(40, w - 160)
            by = 40 + (idx * 53) % max(40, h - 140)
            cv2.rectangle(img, (bx, by), (bx + 100, by + 90), (80, 180, 240), -1)
            # Distinct low-freq quadrant tones so frames have unique dHash across long clips
            for qx in range(0, w, w // 4):
                for qy in range(0, h, h // 4):
                    col = tuple(int(v) for v in rng.integers(20, 235, size=3))
                    cv2.rectangle(img, (qx, qy), (qx + w // 8, qy + h // 8), col, -1)
            writer.write(img)
    finally:
        writer.release()


def _stationary_campus_gate_scene(
    *,
    vehicle_xyxy: tuple[int, int, int, int] | None = None,
    vehicle_bgr: tuple[int, int, int] = (30, 60, 220),
    width: int = 640,
    height: int = 360,
) -> np.ndarray:
    """Render a realistic fixed-CCTV campus gate background with optional local traffic."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    # Sky gradient + static campus buildings + gate pillars + asphalt road
    sky = np.linspace(195, 145, height // 2, dtype=np.uint8)[:, None]
    canvas[: height // 2, :, 0] = sky
    canvas[: height // 2, :, 1] = sky - 15
    canvas[: height // 2, :, 2] = sky - 35
    road = np.linspace(85, 55, height - height // 2, dtype=np.uint8)[:, None]
    canvas[height // 2 :, :, :] = road[:, :, None]

    # Gate pillars and campus wall (strong horizontal gradients that dominate 9x8 dHash)
    cv2.rectangle(canvas, (30, 70), (110, 270), (165, 170, 180), -1)
    cv2.rectangle(canvas, (520, 65), (605, 275), (155, 160, 172), -1)
    cv2.rectangle(canvas, (140, 95), (310, 185), (120, 135, 145), -1)
    cv2.circle(canvas, (430, 130), 48, (45, 110, 55), -1)

    if vehicle_xyxy is not None:
        x1, y1, x2, y2 = vehicle_xyxy
        cv2.rectangle(canvas, (x1, y1), (x2, y2), vehicle_bgr, -1)
        cv2.rectangle(canvas, (x1 + 6, y1 + 4), (max(x1 + 10, x2 - 6), max(y1 + 8, y1 + 18)), (230, 240, 245), -1)
    return canvas


class _ZeroBoxPreAnnotator:
    """Detector stub simulating an empty campus gate frame with 0 detections."""

    def detect(self, frame: np.ndarray, *, conf_threshold: float | None = None) -> list[Detection]:
        return []


class TestSpec015CoreLogic:
    """Unit tests covering `[REQ-015-04]` through `[REQ-015-09]`."""

    def test_req_015_04_extract_clip_batch_auto_detects_variable_clip_fps_and_multi_clip(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-015-04]` Auto-detect real clip FPS (`CAP_PROP_FPS`) and support multi-clip batch extraction & catalog."""
        ws = tmp_path / "ws"
        shutil.copytree(REPO_ROOT / "configs", ws / "configs")
        clip_15 = "data/raw/video_records/2026-11-20_am/gate_15fps.mp4"
        clip_30 = "data/raw/video_records/2026-11-20_pm/gate_30fps.mp4"
        _write_fps_clip(ws / clip_15, fps=15.0, frames=15)
        _write_fps_clip(ws / clip_30, fps=30.0, frames=30)

        svc = AnnotationStudioService(repo_root=ws)
        res_15 = svc.extract_clip_batch(clip_15, native_fps=None, sample_fps=5.0, condition="day")
        assert res_15["native_fps"] == pytest.approx(15.0, abs=0.5)
        assert res_15["stride"] == 3
        assert res_15["extracted_count"] == 5

        res_30 = svc.extract_clip_batch(clip_30, native_fps=None, sample_fps=5.0, condition="night")
        assert res_30["native_fps"] == pytest.approx(30.0, abs=0.5)
        assert res_30["stride"] == 6
        assert res_30["extracted_count"] == 5

        batch_res = svc.extract_multiple_clips(
            [clip_15, clip_30],
            native_fps=None,
            sample_fps=5.0,
            condition="day",
        )
        assert batch_res["clip_count"] == 2
        assert batch_res["extracted_count"] == 10
        assert len(batch_res["clips"]) == 2

        catalog = svc.build_source_clip_catalog([clip_15, clip_30])
        assert len(catalog) == 2
        by_path = {c["repo_path"]: c for c in catalog}
        assert by_path[clip_15]["fps"] == pytest.approx(15.0, abs=0.5)
        assert by_path[clip_30]["fps"] == pytest.approx(30.0, abs=0.5)
        assert by_path[clip_15]["extracted_frames_count"] >= 5

    def test_req_015_05_zero_box_auto_label_persists_label_file_and_missing_weights_clean_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-015-05]` 0-box COCO auto-label writes `.txt` (`has_label_file=True`) and missing custom weights fail cleanly."""
        import sys

        ws = tmp_path / "ws"
        shutil.copytree(REPO_ROOT / "configs", ws / "configs")
        clip_rel = "data/raw/video_records/2026-11-21_am/empty_road.mp4"
        _write_fps_clip(ws / clip_rel, fps=10.0, frames=4)

        svc = AnnotationStudioService(
            repo_root=ws,
            pre_annotator_override=_ZeroBoxPreAnnotator(),
        )
        ext = svc.extract_clip_batch(clip_rel, native_fps=None, sample_fps=5.0)
        imgs = ext["extracted_images"]
        assert len(imgs) == 2

        out = svc.auto_label_frames(imgs, model_scale="yolov8s", conf_threshold=0.25, persist=True)
        assert out["persisted"] is True
        assert out["persisted_count"] == 2

        listed = svc.list_frames()
        assert len(listed) == 2
        for item in listed:
            assert item["has_label_file"] is True
            assert item["annotated"] is True
            assert item["box_count"] == 0
            assert item["is_hard_negative"] is True

        # Missing custom fine-tuned weights path must raise actionable FileNotFoundError
        # both with and without optional `[ml]` (`ultralytics`) installed, without CWD pollution
        base_cfg = load_model_config(REPO_ROOT / "configs" / "model.yaml")
        missing_cfg = replace(base_cfg, weights_path="models/weights/nonexistent_custom_gateA.pt")
        det = YOLODetector(missing_cfg, repo_root=ws)
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "ultralytics", None)
            with pytest.raises(FileNotFoundError, match="nonexistent_custom_gateA.pt"):
                det.detect(np.zeros((160, 160, 3), dtype=np.uint8))
        with pytest.raises(FileNotFoundError, match="nonexistent_custom_gateA.pt"):
            det.detect(np.zeros((160, 160, 3), dtype=np.uint8))

    def test_req_015_06_stationary_cctv_freeze_passes_distinct_traffic_blocks_true_duplicates(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-015-06]` Stationary-CCTV scenes from different clips (`dHash <= 4` background) pass Freeze when local traffic differs, while true duplicates are blocked."""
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

        # Stationary camera frames across 3 different clips: same background (9x8 dHash distance <= 4)
        # but distinct local vehicle/pedestrian positions!
        tr_frame = _stationary_campus_gate_scene(vehicle_xyxy=(210, 230, 290, 285), vehicle_bgr=(25, 50, 220))
        va_frame = _stationary_campus_gate_scene(vehicle_xyxy=(380, 225, 430, 295), vehicle_bgr=(220, 180, 40))
        te_frame = _stationary_campus_gate_scene(vehicle_xyxy=(145, 240, 185, 315), vehicle_bgr=(40, 210, 90))

        p_tr = ds_dir / "images" / "gateA_20220517_clip01_day_f000010.jpg"
        p_va = ds_dir / "images" / "gateA_20220517_clip02_day_f000020.jpg"
        p_te = ds_dir / "images" / "gateA_20220517_clip03_day_f000030.jpg"
        cv2.imwrite(str(p_tr), tr_frame)
        cv2.imwrite(str(p_va), va_frame)
        cv2.imwrite(str(p_te), te_frame)

        # Confirm coarse 9x8 dHash actually collides (<= 4 bits) on this stationary CCTV background
        h_tr = compute_dhash64(p_tr)
        h_va = compute_dhash64(p_va)
        assert h_tr is not None and h_va is not None
        assert (h_tr ^ h_va).bit_count() <= 4

        for img_p, box_line in (
            (p_tr, "2 0.390625 0.715278 0.125000 0.152778\n"),
            (p_va, "3 0.632812 0.722222 0.078125 0.194444\n"),
            (p_te, "0 0.257812 0.770833 0.062500 0.208333\n"),
        ):
            (ds_dir / "labels" / f"{img_p.stem}.txt").write_text(box_line, encoding="utf-8")

        splits = {
            "train": [f"data/datasets/campus6/images/{p_tr.name}"],
            "val": [f"data/datasets/campus6/images/{p_va.name}"],
            "test": [f"data/datasets/campus6/images/{p_te.name}"],
        }
        for sp_name, rows in splits.items():
            (ds_dir / "splits" / f"{sp_name}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")

        import json

        (ds_dir / "annotations_meta.json").write_text(
            json.dumps(
                {
                    "frames": {
                        p.name: {"label_source": "human", "reviewed": True}
                        for p in (p_tr, p_va, p_te)
                    }
                }
            ),
            encoding="utf-8",
        )

        # Stationary-CCTV with distinct local traffic MUST pass anti-leakage & freeze cleanly!
        check_ok = validate_split_anti_leakage(splits, repo_root=ws, max_hamming=4)
        assert check_ok["cross_split_dhash_pairs"] == []
        frozen = freeze_dataset_version(ds_dir, repo_root=ws, max_hamming=4)
        assert len(frozen["manifest_sha256"]) == 64

        # Now replace val image with a re-encoded JPEG duplicate of train image -> MUST remain blocked!
        cv2.imwrite(str(p_va), tr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        with pytest.raises(ValueError, match="dHash|duplicate"):
            freeze_dataset_version(ds_dir, repo_root=ws, max_hamming=4)

    def test_req_015_06_finalize_excludes_unlabeled_preserves_conditions_and_warns_under_3_clips(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-015-06]` Build Splits excludes unlabeled draft images, preserves condition tags, and emits `< 3` clip guidance."""
        ws = tmp_path / "ws"
        shutil.copytree(REPO_ROOT / "configs", ws / "configs")
        clip_a = "data/raw/video_records/2026-11-22_pm/clip_night_01.mp4"
        clip_b = "data/raw/video_records/2026-11-22_pm/clip_glare_02.mp4"
        # 16 segments in clip_a + 10 segments in clip_b spaced >= 12s apart (satisfies >=10s split boundary gap & exact 64/20/16 across 25 labeled frames)
        _write_fps_clip(ws / clip_a, fps=1.0, frames=16 * 12, seed=101)
        _write_fps_clip(ws / clip_b, fps=1.0, frames=10 * 12, seed=202)

        svc = AnnotationStudioService(repo_root=ws)
        ext_a = svc.extract_clip_batch(clip_a, native_fps=1.0, sample_fps=1.0 / 12.0, condition="night")
        ext_b = svc.extract_clip_batch(clip_b, native_fps=1.0, sample_fps=1.0 / 12.0, condition="glare")

        # Label all 16 frames from clip_a and 9 frames from clip_b (25 labeled across 25 12s segments -> exact 64/20/16); leave last frame of clip_b unlabeled!
        for fname in ext_a["extracted_images"]:
            svc.save_frame_annotations(
                fname,
                boxes=[{"class_id": 2, "xc": 0.5, "yc": 0.5, "w": 0.2, "h": 0.2}],
                condition="night",
            )
        for fname in ext_b["extracted_images"][:-1]:
            svc.save_frame_annotations(
                fname,
                boxes=[{"class_id": 0, "xc": 0.4, "yc": 0.6, "w": 0.1, "h": 0.25}],
                condition="glare",
            )
        unlabeled_fname = ext_b["extracted_images"][-1]

        res = svc.finalize_splits_and_profile(segment_seconds=12, boundary_trim_seconds=0)
        assert res["total_images"] == 25
        assert res["excluded_unlabeled_count"] == 1
        assert unlabeled_fname in res["unlabeled_images"]
        assert res["clip_group_count"] == 2
        assert res["split_guidance"] is not None
        assert "10 sampled time segments" in res["split_guidance"]

        # Verify condition tags are preserved in profile_report.json (never 'unspecified')
        prof = svc.dataset_dir / "profile_report.json"
        import json

        report = json.loads(prof.read_text(encoding="utf-8"))
        conds = {row["condition"] for row in report["per_session_counts"]}
        assert "night" in conds
        assert "glare" in conds
        assert "unspecified" not in conds

    def test_req_015_08_dataset_explorer_tree_and_strict_path_confinement(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-015-08]` Dataset Explorer enumerates raw, split views, physical dataset, snapshots, tracking_gt, and models while blocking secrets."""
        ws = tmp_path / "ws"
        shutil.copytree(REPO_ROOT / "configs", ws / "configs")
        (ws / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "data" / "README.md", ws / "data" / "README.md")
        (ws / ".env").write_text("SECRET_DO_NOT_EXPOSE=top_secret_val\n", encoding="utf-8")

        _write_fps_clip(ws / "data/raw/video_records/2022-05-17_pm/raw_01.mp4", fps=25.0, frames=6)
        ds_dir = ws / "data/datasets/campus6"
        (ds_dir / "images").mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels").mkdir(parents=True, exist_ok=True)
        (ds_dir / "splits").mkdir(parents=True, exist_ok=True)

        for idx, sp in enumerate(("train", "val", "test"), start=1):
            stem = f"gateA_20220517_c0{idx}_day_f000001"
            img = _stationary_campus_gate_scene(vehicle_xyxy=(120 + idx * 80, 220, 190 + idx * 80, 290))
            cv2.imwrite(str(ds_dir / "images" / f"{stem}.jpg"), img)
            (ds_dir / "labels" / f"{stem}.txt").write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            (ds_dir / "splits" / f"{sp}.txt").write_text(
                f"data/datasets/campus6/images/{stem}.jpg\n", encoding="utf-8"
            )

        # Unassigned draft image
        cv2.imwrite(
            str(ds_dir / "images" / "gateA_20220517_c99_day_f000001.jpg"),
            _stationary_campus_gate_scene(),
        )
        (ds_dir / "data.yaml").write_text(
            "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\ntest: splits/test.txt\n"
            "names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
            encoding="utf-8",
        )
        import json

        (ds_dir / "annotations_meta.json").write_text(
            json.dumps(
                {
                    "frames": {
                        f"gateA_20220517_c0{idx}_day_f000001.jpg": {
                            "label_source": "human",
                            "reviewed": True,
                        }
                        for idx in (1, 2, 3)
                    }
                }
            ),
            encoding="utf-8",
        )
        freeze_dataset_version(ds_dir, repo_root=ws, snapshot_on_freeze=True)

        (ws / "data/tracking_gt").mkdir(parents=True, exist_ok=True)
        (ws / "data/tracking_gt/gateA_seq01_gt.txt").write_text("1,1,100,200,50,80,1,2,1\n", encoding="utf-8")
        (ws / "models/weights").mkdir(parents=True, exist_ok=True)
        (ws / "models/weights/yolov8s.pt").write_bytes(b"weights-stub")
        (ws / "models/training/job_01").mkdir(parents=True, exist_ok=True)
        (ws / "models/training/job_01/results.csv").write_text("epoch,metrics/mAP50(B)\n1,0.72\n", encoding="utf-8")

        db_url = f"sqlite:///{(tmp_path / 'exp015.db').as_posix()}"
        engine = build_engine(db_url)
        ensure_sqlite_schema_and_views(engine)
        factory = build_session_factory(engine)
        container = ServiceContainer(
            engine=engine,
            session_factory=factory,
            database_url=db_url,
            repo_root=ws,
            owns_engine=True,
        )
        try:
            tree = container.datasets.get_explorer_tree()
            root_keys = {node["key"] for node in tree["roots"]}
            assert {"raw", "splits_view", "dataset", "snapshots", "tracking_gt", "models"} <= root_keys

            # Virtual split view inspection (including unassigned!)
            tr_view = container.datasets.inspect_explorer_node("virtual://splits/train")
            assert tr_view["total_items"] == 1
            un_view = container.datasets.inspect_explorer_node("virtual://splits/unassigned")
            assert un_view["total_items"] == 1
            assert un_view["items"][0]["name"] == "gateA_20220517_c99_day_f000001.jpg"

            # Image inspection includes parsed YOLO bounding boxes & label text
            img_info = container.datasets.inspect_explorer_node(
                "data/datasets/campus6/images/gateA_20220517_c01_day_f000001.jpg"
            )
            assert img_info["preview_kind"] == "image"
            assert len(img_info["boxes"]) == 1
            assert img_info["boxes"][0]["class_name"] == "car"

            # Text/manifest inspection
            yaml_info = container.datasets.inspect_explorer_node("data/datasets/campus6/data.yaml")
            assert yaml_info["preview_kind"] == "text"
            assert "campus6" in yaml_info["text_content"]

            # Symlinks planted inside an allowlisted directory that point outside allowlisted roots
            # (e.g., to .env or configs/) MUST be excluded from both tree enumeration and directory listing
            esc_env_link = ds_dir / "leak_secret_link.txt"
            esc_dir_link = ds_dir / "leak_configs_dir"
            esc_env_link.symlink_to(ws / ".env")
            esc_dir_link.symlink_to(ws / "configs")

            tree_after_links = container.datasets.get_explorer_tree()
            assert "leak_secret_link.txt" not in str(tree_after_links)
            assert "leak_configs_dir" not in str(tree_after_links)
            assert "db.yaml" not in str(tree_after_links)

            ds_listing = container.datasets.inspect_explorer_node("data/datasets/campus6")
            listed_names = {it["name"] for it in ds_listing["items"]}
            assert "leak_secret_link.txt" not in listed_names
            assert "leak_configs_dir" not in listed_names
            with pytest.raises(ConfigValidationError):
                container.datasets.inspect_explorer_node("data/datasets/campus6/leak_secret_link.txt")

            # Strict path confinement blocks secrets, configs, source code, and traversal
            for forbidden in (
                ".env",
                "../.env",
                "data/datasets/../../.env",
                "configs/db.yaml",
                "src/video_analytics/__init__.py",
                "/etc/passwd",
            ):
                with pytest.raises(ConfigValidationError):
                    container.datasets.inspect_explorer_node(forbidden)

            # [REQ-015-06] sync_splits_to_draft_datasets handles web_* train-only frames (session_id=None)
            # and soft-deleted VideoSession codes cleanly without IntegrityError or bogus 'web' sessions
            from video_analytics.storage.models import VideoSession, utcnow
            from video_analytics.storage.session import session_scope

            with session_scope(factory) as session:
                stale_vs = VideoSession(
                    session_code="gateA_20220517_c02",
                    source_dir="data/raw/video_records",
                    start_time=utcnow(),
                    deleted_at=utcnow(),
                )
                session.add(stale_vs)

            cv2.imwrite(
                str(ds_dir / "images" / "web_truck_supp_001.jpg"),
                _stationary_campus_gate_scene(),
            )
            (ds_dir / "labels" / "web_truck_supp_001.txt").write_text("5 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            (ds_dir / "splits" / "train.txt").write_text(
                "data/datasets/campus6/images/gateA_20220517_c01_day_f000001.jpg\n"
                "data/datasets/campus6/images/web_truck_supp_001.jpg\n",
                encoding="utf-8",
            )
            created_ds = container.datasets.create_dataset_version(
                {"name": "campus6", "version": "v_unit_sync"}
            )
            ds_rows = container.datasets.list_datasets()
            synced_row = next(r for r in ds_rows if r["dataset_id"] == created_ds["dataset_id"])
            assert synced_row["split_counts"] == {"train": 2, "val": 1, "test": 1}
            active_codes = {s["session_code"] for s in container.sessions.list_video_sessions_and_clips()}
            assert "web" not in active_codes
            assert "gateA_20220517_c02" in active_codes
        finally:
            container.shutdown()

    def test_req_015_09_counting_line_letterbox_mapping_and_per_clip_override(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-015-09]` Map canvas pointer coords with letterboxing/pillarboxing to exact `(X, Y)` intrinsic video pixels + clip overrides."""
        # 1920x1080 (16:9) video rendered with object-fit: contain inside a 1000x750 (4:3) container:
        # scale = min(1000/1920, 750/1080) = 1000/1920 = 0.5208333...
        # drawnW = 1000, drawnH = 562.5 -> offsetX = 0, offsetY = (750 - 562.5)/2 = 93.75
        vx_mid, vy_mid = map_canvas_point_to_video_coords(
            canvas_x=500.0,
            canvas_y=375.0,
            canvas_width=1000.0,
            canvas_height=750.0,
            video_width=1920,
            video_height=1080,
        )
        assert (vx_mid, vy_mid) == (960, 540)

        # Top-left of drawn video region (0, 93.75) -> (0, 0); letterbox bar above (0, 10) clamps cleanly to (0, 0)
        assert map_canvas_point_to_video_coords(
            canvas_x=0.0,
            canvas_y=93.75,
            canvas_width=1000.0,
            canvas_height=750.0,
            video_width=1920,
            video_height=1080,
        ) == (0, 0)
        assert map_canvas_point_to_video_coords(
            canvas_x=-20.0,
            canvas_y=10.0,
            canvas_width=1000.0,
            canvas_height=750.0,
            video_width=1920,
            video_height=1080,
        ) == (0, 0)

        # Pillarboxed 1920x1080 inside ultrawide 1200x450 container:
        # scale = min(1200/1920, 450/1080) = 450/1080 = 0.4166667 -> drawnW = 800, offsetX = 200
        assert map_canvas_point_to_video_coords(
            canvas_x=200.0 + 400.0,
            canvas_y=225.0,
            canvas_width=1200.0,
            canvas_height=450.0,
            video_width=1920,
            video_height=1080,
        ) == (960, 540)
        assert map_canvas_point_to_video_coords(
            canvas_x=1150.0,
            canvas_y=450.0,
            canvas_width=1200.0,
            canvas_height=450.0,
            video_width=1920,
            video_height=1080,
        ) == (1920, 1080)

    def test_req_015_05_yolo_detector_fp32_quantize_emits_zero_half_deprecation_warnings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-015-05]` `YOLODetector.detect` enforces FP32 via `quantize=32` on Ultralytics >=8.4 (with legacy `half=False` fallback on 8.1-8.3) and emits zero `'half' is deprecated` warnings."""
        import importlib.util
        import logging
        import sys
        import types
        import warnings

        from video_analytics.training import build_train_kwargs

        base_cfg = load_model_config(REPO_ROOT / "configs" / "model.yaml")

        # Pascal GP104 FP32 config guard remains fail-closed
        with pytest.raises(ConfigValidationError, match="half=False"):
            YOLODetector(replace(base_cfg, half=True), repo_root=REPO_ROOT)

        captured_calls: list[dict[str, object]] = []

        class _SpyModel:
            def predict(self, **kwargs: object) -> list[object]:
                captured_calls.append(dict(kwargs))
                return []

        frame = np.zeros((160, 160, 3), dtype=np.uint8)

        # 1. Missing/blocked `ultralytics.cfg` fallback (e.g. stubbed detector on non-ML host) -> quantize=32
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "ultralytics", None)
            mp.setitem(sys.modules, "ultralytics.cfg", None)
            captured_calls.clear()
            fallback_det = YOLODetector(base_cfg, repo_root=REPO_ROOT)
            fallback_det._model = _SpyModel()
            fallback_det._num_model_classes = 80
            assert fallback_det.detect(frame) == []
            assert len(captured_calls) == 1
            assert captured_calls[0].get("quantize") == 32
            assert "half" not in captured_calls[0]

        # 2. Simulated legacy Ultralytics 8.1-8.3 `DEFAULT_CFG_DICT` ("half" without "quantize") -> half=False
        with monkeypatch.context() as mp:
            fake_ultra = types.ModuleType("ultralytics")
            fake_cfg = types.ModuleType("ultralytics.cfg")
            fake_cfg.DEFAULT_CFG_DICT = {"half": False, "imgsz": 640}  # type: ignore[attr-defined]
            fake_ultra.cfg = fake_cfg  # type: ignore[attr-defined]
            mp.setitem(sys.modules, "ultralytics", fake_ultra)
            mp.setitem(sys.modules, "ultralytics.cfg", fake_cfg)
            captured_calls.clear()
            legacy_det = YOLODetector(base_cfg, repo_root=REPO_ROOT)
            legacy_det._model = _SpyModel()
            legacy_det._num_model_classes = 80
            assert legacy_det.detect(frame) == []
            assert len(captured_calls) == 1
            assert captured_calls[0].get("half") is False
            assert "quantize" not in captured_calls[0]

        # 2b. `QUANTIZE_ALIASES` evolution without integer "32" key falls back cleanly without ValueError
        with monkeypatch.context() as mp:
            fake_ultra = types.ModuleType("ultralytics")
            fake_cfg = types.ModuleType("ultralytics.cfg")
            fake_cfg.DEFAULT_CFG_DICT = {"quantize": None, "imgsz": 640}  # type: ignore[attr-defined]
            fake_cfg.QUANTIZE_ALIASES = {"8": 8, "16": 16, "fp32": "fp32"}  # type: ignore[attr-defined]
            fake_ultra.cfg = fake_cfg  # type: ignore[attr-defined]
            mp.setitem(sys.modules, "ultralytics", fake_ultra)
            mp.setitem(sys.modules, "ultralytics.cfg", fake_cfg)
            captured_calls.clear()
            fp32_str_det = YOLODetector(base_cfg, repo_root=REPO_ROOT)
            fp32_str_det._model = _SpyModel()
            fp32_str_det._num_model_classes = 80
            assert fp32_str_det.detect(frame) == []
            assert captured_calls[0].get("quantize") == "fp32"
            assert "half" not in captured_calls[0]

            fake_cfg.QUANTIZE_ALIASES = {"8": 8, "16": 16}  # type: ignore[attr-defined]
            captured_calls.clear()
            alias_det = YOLODetector(base_cfg, repo_root=REPO_ROOT)
            alias_det._model = _SpyModel()
            alias_det._num_model_classes = 80
            assert alias_det.detect(frame) == []
            assert "quantize" in captured_calls[0]
            assert captured_calls[0]["quantize"] is None
            assert "half" not in captured_calls[0]

        # 2c. Valid `DEFAULT_CFG_DICT` lacking both "quantize" and "half" injects neither unrecognized key
        with monkeypatch.context() as mp:
            fake_ultra = types.ModuleType("ultralytics")
            fake_cfg = types.ModuleType("ultralytics.cfg")
            fake_cfg.DEFAULT_CFG_DICT = {"imgsz": 640}  # type: ignore[attr-defined]
            fake_ultra.cfg = fake_cfg  # type: ignore[attr-defined]
            mp.setitem(sys.modules, "ultralytics", fake_ultra)
            mp.setitem(sys.modules, "ultralytics.cfg", fake_cfg)
            captured_calls.clear()
            minimal_det = YOLODetector(base_cfg, repo_root=REPO_ROOT)
            minimal_det._model = _SpyModel()
            minimal_det._num_model_classes = 80
            assert minimal_det.detect(frame) == []
            assert "quantize" not in captured_calls[0]
            assert "half" not in captured_calls[0]

        # 3. Real Ultralytics >=8.4 `_handle_deprecation` + `get_cfg` + live multi-frame `yolov8s.pt` verification
        if importlib.util.find_spec("ultralytics") is None:
            return

        import torch
        import ultralytics.cfg as ultra_cfg
        from ultralytics.utils import LOGGER as ULTRA_LOGGER

        logged_messages: list[str] = []

        class _ListHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                logged_messages.append(record.getMessage())

        handler = _ListHandler()
        ULTRA_LOGGER.addHandler(handler)
        try:
            with warnings.catch_warnings(record=True) as py_warnings:
                warnings.simplefilter("always")
                captured_calls.clear()
                spy_det = YOLODetector(base_cfg, repo_root=REPO_ROOT)
                spy_det._model = _SpyModel()
                spy_det._num_model_classes = 80
                assert spy_det.detect(frame) == []
                assert len(captured_calls) == 1
                modern_kw = dict(captured_calls[0])
                if "quantize" in ultra_cfg.DEFAULT_CFG_DICT:
                    assert modern_kw.get("quantize") == 32
                    assert "half" not in modern_kw
                    ultra_cfg._handle_deprecation(
                        {k: v for k, v in modern_kw.items() if k != "source"}
                    )
                    assert logged_messages == []

                # Training runner kwargs (`half` stripped before `YOLO.train`) also emit zero deprecation warnings
                train_kw = build_train_kwargs(scale="yolov8s", repo_root=REPO_ROOT)
                yolo_train_kw = {k: v for k, v in train_kw.items() if k != "half"}
                resolved_train_cfg = ultra_cfg.get_cfg(ultra_cfg.DEFAULT_CFG_DICT, yolo_train_kw)
                assert resolved_train_cfg.amp is False
                if "quantize" in ultra_cfg.DEFAULT_CFG_DICT:
                    assert resolved_train_cfg.quantize is None
                assert not any("deprecated" in msg.lower() for msg in logged_messages), logged_messages

                weights_file = REPO_ROOT / "models" / "weights" / "yolov8s.pt"
                if weights_file.is_file():
                    target_device = (
                        "cuda:0"
                        if torch.cuda.is_available()
                        else "mps"
                        if getattr(torch.backends, "mps", None) is not None
                        and torch.backends.mps.is_available()
                        else "cpu"
                    )
                    logged_messages.clear()
                    py_warnings.clear()
                    live_det = YOLODetector(
                        replace(base_cfg, device=target_device), repo_root=REPO_ROOT
                    )
                    live_det._ensure_loaded()
                    assert live_det._model is not None
                    # Even if model overrides carried `quantize=16`, `YOLODetector.detect` must enforce FP32
                    live_det._model.overrides["quantize"] = 16
                    live_det.detect(np.zeros((320, 320, 3), dtype=np.uint8))
                    first_predictor = live_det._model.predictor
                    live_det.detect(np.zeros((320, 320, 3), dtype=np.uint8))
                    second_predictor = live_det._model.predictor
                    assert first_predictor is not None
                    assert first_predictor is second_predictor
                    assert not any(
                        "deprecated" in msg.lower() for msg in logged_messages
                    ), logged_messages
                    assert not any(
                        "deprecated" in str(w.message).lower() for w in py_warnings
                    ), [str(w.message) for w in py_warnings]
                    assert second_predictor.args.quantize == 32
                    assert second_predictor.model.fp16 is False
                    param_dtypes = {
                        p.dtype for p in second_predictor.model.model.parameters()
                    }
                    assert param_dtypes == {torch.float32}
        finally:
            ULTRA_LOGGER.removeHandler(handler)

