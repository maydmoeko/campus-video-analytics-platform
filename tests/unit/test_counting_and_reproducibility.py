"""Phase 2 P2 Counting Accuracy, Reproducibility, CI & Modularity tests (`[REQ-CNT-01..02]`, `[REQ-REP-01]`, `[REQ-SVC-01]`)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from video_analytics.common.config import (  # noqa: E402
    ConfigValidationError,
    CountingLineSpec,
    load_counting_lines_config,
)
from video_analytics.counting import VirtualLineCounter  # noqa: E402
from video_analytics.tracking import TrackedObject  # noqa: E402


def _make_tall_track(
    track_id: int,
    *,
    cx: float,
    y1: float,
    y2: float,
    class_id: int = 0,
    class_name: str = "person",
    frames_seen: int = 3,
) -> TrackedObject:
    cy = (y1 + y2) * 0.5
    return TrackedObject(
        tracker_track_id=track_id,
        bbox_xyxy=(cx - 18.0, y1, cx + 18.0, y2),
        confidence=0.92,
        class_id=class_id,
        class_name=class_name,
        centroid=(cx, cy),
        frames_seen=frames_seen,
    )


class TestCountingAnchorAndHysteresis:
    def test_req_cnt_01_bottom_center_anchor_vs_centroid_and_yaml_validation(self, tmp_path: Path) -> None:
        """`[REQ-CNT-01]` Support configurable `bottom_center` anchor ((x1+x2)/2, y2) vs `centroid`."""
        line_bottom = CountingLineSpec(
            line_id=1,
            name="gate_foot_line",
            frame_width=1280,
            frame_height=720,
            coordinates=((100, 420), (1180, 420)),
            in_direction="negative",
            anchor_mode="bottom_center",
        )
        line_centroid = CountingLineSpec(
            line_id=1,
            name="gate_foot_line",
            frame_width=1280,
            frame_height=720,
            coordinates=((100, 420), (1180, 420)),
            in_direction="negative",
            anchor_mode="centroid",
        )

        # Tall person walks toward camera gate: feet (y2) cross y=420 (435 -> 405),
        # while box centroid stays far above y=420 (345 -> 315).
        t0 = _make_tall_track(7, cx=600.0, y1=255.0, y2=435.0)
        t1 = _make_tall_track(7, cx=600.0, y1=225.0, y2=405.0, frames_seen=4)

        c_centroid = VirtualLineCounter([line_centroid])
        assert c_centroid.update([t0], frame_index=0, video_time_s=0.0, frame_size=(1280, 720)) == []
        assert c_centroid.update([t1], frame_index=1, video_time_s=0.04, frame_size=(1280, 720)) == []

        c_bottom = VirtualLineCounter([line_bottom])
        assert c_bottom.update([t0], frame_index=0, video_time_s=0.0, frame_size=(1280, 720)) == []
        events = c_bottom.update([t1], frame_index=1, video_time_s=0.04, frame_size=(1280, 720))
        assert len(events) == 1
        assert events[0].direction == "IN"
        assert events[0].anchor_mode == "bottom_center"
        assert events[0].centroid == (600.0, 405.0)

        # YAML config loader must accept and validate anchor_mode, hysteresis_px, confirm_frames
        bad_cfg = tmp_path / "counting_bad.yaml"
        bad_cfg.write_text(
            yaml.safe_dump(
                {
                    "cameras": {
                        "cam0": {
                            "source_type": "file",
                            "lines": [
                                {
                                    "line_id": 1,
                                    "name": "g1",
                                    "frame_width": 1280,
                                    "frame_height": 720,
                                    "coordinates": [{"x": 0, "y": 400}, {"x": 1000, "y": 400}],
                                    "in_direction": "negative",
                                    "anchor_mode": "invalid_corner",
                                }
                            ],
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ConfigValidationError, match="anchor_mode"):
            load_counting_lines_config(bad_cfg)

    def test_req_cnt_02_hysteresis_band_and_confirm_frames_block_bounce_false_counts(self) -> None:
        """`[REQ-CNT-02]` Ignore boundary jitter within `hysteresis_px` and require `confirm_frames` before counting."""
        line_hyst = CountingLineSpec(
            line_id=1,
            name="gate_hysteresis",
            frame_width=1280,
            frame_height=720,
            coordinates=((100, 420), (1180, 420)),
            in_direction="negative",  # cross>0 (y>420) -> cross<0 (y<420)
            anchor_mode="bottom_center",
            hysteresis_px=12.0,
            confirm_frames=2,
        )
        counter = VirtualLineCounter([line_hyst], min_track_frames=2)

        # Frame 0: Track starts clearly below line (+30px outside band)
        assert counter.update(
            [_make_tall_track(11, cx=500.0, y1=350.0, y2=450.0)],
            frame_index=0,
            video_time_s=0.0,
            frame_size=(1280, 720),
        ) == []
        # Frame 1: Boundary wobble crosses y=420 slightly to y=414 (-6px, INSIDE 12px hysteresis) -> 0 count
        assert counter.update(
            [_make_tall_track(11, cx=500.0, y1=314.0, y2=414.0, frames_seen=4)],
            frame_index=1,
            video_time_s=0.04,
            frame_size=(1280, 720),
        ) == []
        # Frame 2: Object retreats back below line (y=438, +18px) -> ZERO false count!
        assert counter.update(
            [_make_tall_track(11, cx=500.0, y1=338.0, y2=438.0, frames_seen=5)],
            frame_index=2,
            video_time_s=0.08,
            frame_size=(1280, 720),
        ) == []

        # Frame 3: True crossing exits -12px deadband (y=404 -> -16px), confirm streak = 1 (< 2) -> hold!
        assert counter.update(
            [_make_tall_track(11, cx=500.0, y1=304.0, y2=404.0, frames_seen=6)],
            frame_index=3,
            video_time_s=0.12,
            frame_size=(1280, 720),
        ) == []
        # Frame 4: Second consecutive frame outside -12px deadband (y=400 -> -20px), confirm streak = 2 -> COUNT ONCE!
        events = counter.update(
            [_make_tall_track(11, cx=500.0, y1=300.0, y2=400.0, frames_seen=7)],
            frame_index=4,
            video_time_s=0.16,
            frame_size=(1280, 720),
        )
        assert len(events) == 1
        assert events[0].direction == "IN"
        assert counter.get_summary().total_in == 1


class TestReproducibilityAndCleanClone:
    def test_req_rep_01_license_lockfile_ci_and_clean_clone_asset_check(self, tmp_path: Path) -> None:
        """`[REQ-REP-01]` Enforce MIT LICENSE, `requirements.lock`, GitHub CI workflow, runtime version collector, and deterministic asset checker."""
        from prepare_dataset import check_local_raw_assets  # noqa: E402
        from video_analytics.common.config import collect_reproducibility_versions  # noqa: E402

        license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        assert "MIT License" in license_text
        assert "May D" in license_text

        lock_text = (REPO_ROOT / "requirements.lock").read_text(encoding="utf-8")
        for pkg in ("Flask==", "SQLAlchemy==", "alembic==", "numpy==", "opencv-python=="):
            assert pkg in lock_text

        ci_yaml = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
        assert "jobs" in ci_yaml and ci_yaml["jobs"]
        ci_raw = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        assert "pytest" in ci_raw

        e3_cfg = yaml.safe_load((REPO_ROOT / "experiments" / "E3_counting" / "config.yaml").read_text(encoding="utf-8"))
        assert "bottom_center" in str(e3_cfg)
        assert "hysteresis_px" in str(e3_cfg)

        versions = collect_reproducibility_versions()
        assert "python" in versions and "opencv-python" in versions and "numpy" in versions

        # Test check_local_raw_assets deterministically on synthetic clean vs invalid repo dirs
        missing_res = check_local_raw_assets(tmp_path)
        assert missing_res["has_local_raw"] is False

        ws = tmp_path / "local_ws"
        rec_dir = ws / "data" / "raw" / "video_records" / "2022-05-17_pm"
        rec_dir.mkdir(parents=True)
        for i in range(22):
            (rec_dir / f"vlc-record-2022-05-17-16h{i:02d}m00s-gateA.mp4").write_bytes(b"0")
        ok_res = check_local_raw_assets(ws)
        assert ok_res["has_local_raw"] is True
        assert ok_res["unique_clip_count"] == 22
        assert ok_res["errors"] == []

    def test_req_svc_01_dashboard_services_split_and_backcompat(self) -> None:
        """`[REQ-SVC-01]` `dashboard.services` is decomposed into <=650-LOC modules while keeping `DashboardRuntime` API compatible."""
        svc_dir = REPO_ROOT / "src" / "video_analytics" / "dashboard" / "services"
        assert svc_dir.is_dir()
        assert not (REPO_ROOT / "src" / "video_analytics" / "dashboard" / "services.py").exists()

        py_modules = list(svc_dir.glob("*.py"))
        assert len(py_modules) >= 5
        for mod in py_modules:
            line_count = len(mod.read_text(encoding="utf-8").splitlines())
            assert line_count <= 650, f"{mod.name} exceeds 650 LOC ({line_count})"

        import video_analytics.dashboard.services as services_mod

        assert hasattr(services_mod, "DashboardRuntime")
        assert hasattr(services_mod, "subprocess")
