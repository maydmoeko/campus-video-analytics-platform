"""SPEC-018 Wave 2 TDD Integration Tests: E1-E4 Auto-Eval, Sidecars, Matrix Runner & IEEE LaTeX (`[REQ-018-05, 06]`)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from sqlalchemy import select

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES
from video_analytics.detection.yolo_detector import Detection
from video_analytics.evaluation import runner as eval_runner
from video_analytics.evaluation import thesis_export
from video_analytics.storage.models import CountValidation, EvaluationRun
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    ensure_sqlite_schema_and_views,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeYOLODetector:
    """Offline stand-in for YOLODetector during CLI --auto-eval integration tests."""

    def __init__(self, config, repo_root=None) -> None:  # noqa: ANN001
        self.config = config
        self.repo_root = repo_root

    def detect(self, frame: np.ndarray, *, conf_threshold: float | None = None) -> list[Detection]:
        return [
            Detection(
                class_id=2,
                class_name="car",
                confidence=0.91,
                bbox_xyxy=(100.0, 100.0, 220.0, 220.0),
            )
        ]


def _make_clip(path: Path, *, num_frames: int = 12, fps: float = 25.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frm = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.rectangle(frm, (100, 80 + i * 5), (200, 140 + i * 5), (255, 255, 255), -1)
            writer.write(frm)
    finally:
        writer.release()


class TestSpec018EvalE2E:
    """Verify `[REQ-018-05]` and `[REQ-018-06]`."""

    def test_req_018_05_auto_eval_cli_experiment_sidecar_mot_and_matrix_runner(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from scripts.run_icca_experiments import build_experiment_plan

        db_url = f"sqlite:///{(tmp_path / 'e2e_eval.db').as_posix()}"
        engine = build_engine(db_url)
        ensure_sqlite_schema_and_views(engine)
        factory = build_session_factory(engine)
        try:
            with session_scope(factory) as session:
                seed_seminar2_defaults(session, repo_root=REPO_ROOT)

            cfg_dir = tmp_path / "configs"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            for yf in (REPO_ROOT / "configs").glob("*.yaml"):
                (cfg_dir / yf.name).write_bytes(yf.read_bytes())

            ds_dir = tmp_path / "data" / "datasets" / "campus6"
            for sub in ("images", "labels", "splits", "counts"):
                (ds_dir / sub).mkdir(parents=True, exist_ok=True)
            (ds_dir / "data.yaml").write_text(
                "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
                "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
                encoding="utf-8",
            )
            img_p = ds_dir / "images" / "val_001.jpg"
            cv2.imwrite(str(img_p), np.zeros((320, 320, 3), dtype=np.uint8))
            (ds_dir / "labels" / "val_001.txt").write_text(
                "2 0.5000 0.5000 0.3750 0.3750\n", encoding="utf-8"
            )
            (ds_dir / "splits" / "val.txt").write_text(
                "data/datasets/campus6/images/val_001.jpg\n", encoding="utf-8"
            )

            clip_rel = "data/raw/clip_eval_e3.mp4"
            _make_clip(tmp_path / clip_rel, num_frames=12, fps=25.0)

            mot_gt = tmp_path / "data" / "tracking_gt" / "clip_eval_e3" / "gt" / "gt.txt"
            mot_gt.parent.mkdir(parents=True, exist_ok=True)
            mot_gt.write_text(
                "1,1,100,100,120,120,1,3,1\n"
                "2,1,100,100,120,120,1,3,1\n",
                encoding="utf-8",
            )

            csv_sidecar = ds_dir / "counts" / "clip_0123456789abcdef.csv"
            csv_sidecar.write_text(
                "clip_id,t_sec,line_id,class,direction\n"
                "clip_0123456789abcdef,0.20,1,car,IN\n"
                "clip_0123456789abcdef,0.35,1,car,IN\n"
                "clip_0123456789abcdef,0.40,1,person,OUT\n",
                encoding="utf-8",
            )

            out_csv = tmp_path / "exports" / "icca_summary.csv"
            out_tex = tmp_path / "exports" / "icca_summary.tex"

            import video_analytics.detection as det_mod

            monkeypatch.setattr(det_mod, "YOLODetector", _FakeYOLODetector)

            rc = eval_runner.main(
                [
                    "--experiment",
                    "E2",
                    "--auto-eval",
                    "--clip-ref",
                    clip_rel,
                    "--tracking-gt",
                    str(mot_gt),
                    "--count-events-csv",
                    str(csv_sidecar),
                    "--export-csv",
                    str(out_csv),
                    "--export-latex",
                    str(out_tex),
                    "--repo-root",
                    str(tmp_path),
                    "--database-url",
                    db_url,
                ]
            )
            assert rc == 0
            assert out_csv.is_file() and "E2" in out_csv.read_text(encoding="utf-8")
            assert out_tex.is_file() and r"\toprule" in out_tex.read_text(encoding="utf-8")

            with session_scope(factory) as session:
                runs = list(session.scalars(select(EvaluationRun)))
                assert len(runs) == 1
                assert runs[0].experiment_code == "E2"
                assert runs[0].gt_tracks == 1
                cvs = list(session.scalars(select(CountValidation)))
                gt_map = {(int(c.class_id), str(c.direction)): int(c.manual_ground_truth_count) for c in cvs}
                assert gt_map == {(2, "IN"): 2, (0, "OUT"): 1}

            # Verify scripts/run_icca_experiments.py parses all 4 experiment YAMLs cleanly
            plan = build_experiment_plan(
                repo_root=REPO_ROOT,
                experiments=["E1", "E2", "E3", "E4"],
            )
            codes = [step["experiment_code"] for step in plan]
            assert "E1" in codes and "E2" in codes and "E3" in codes and "E4" in codes
            e3_modes = {step.get("anchor_mode") for step in plan if step["experiment_code"] == "E3"}
            assert {"centroid", "bottom_center"}.issubset(e3_modes)
        finally:
            engine.dispose()

    def test_req_018_06_publication_latex_dynamic_caption_and_per_class_cm_tables(self) -> None:
        sample_rows = [
            {
                "experiment_code": "E1",
                "model_name": "yolov8s",
                "model_version": "v1.0-campus6",
                "split_name": "test",
                "runtime_backend": "pytorch",
                "precision": 0.912,
                "recall": 0.874,
                "f1_score": 0.893,
                "map_50": 0.885,
                "map_50_95": 0.642,
                "ap_small": 0.415,
                "ap_medium": 0.625,
                "ap_large": 0.784,
                "mota": 78.4,
                "idf1": 74.1,
                "id_switch_rate": 2.35,
                "counting_accuracy_pct": 93.5,
                "avg_fps": 24.2,
                "latency_p50_ms": 38.0,
                "latency_p95_ms": 44.2,
                "latency_p99_ms": 48.9,
                "gpu": "Apple M4 (CPU/MPS)",
                "config_hash": "abcdef1234567890",
            }
        ]
        tex = thesis_export.export_experiments_latex(sample_rows)
        assert "Apple M4 (CPU/MPS)" in tex
        assert "GTX 1080" not in tex
        for token in ("0.912", "0.874", "0.893", "0.885", "0.642", "0.625", "2.35", "IDSW"):
            assert token in tex

        per_class_rows = [
            {
                "class_id": cid,
                "class_name": cname,
                "precision": 0.85,
                "recall": 0.80,
                "f1_score": 0.824,
                "map_50": 0.84,
                "map_50_95": 0.59,
            }
            for cid, cname in EXPECTED_CAMPUS_CLASSES.items()
        ]
        pc_tex = thesis_export.export_per_class_latex(per_class_rows)
        assert r"\toprule" in pc_tex
        for cname in EXPECTED_CAMPUS_CLASSES.values():
            assert cname in pc_tex

        labels = [*EXPECTED_CAMPUS_CLASSES.values(), "background"]
        matrix = [[10 if i == j else 1 for j in range(7)] for i in range(7)]
        cm_tex = thesis_export.export_confusion_matrix_latex(labels, matrix)
        assert r"\toprule" in cm_tex
        assert "background" in cm_tex
        assert "10" in cm_tex
