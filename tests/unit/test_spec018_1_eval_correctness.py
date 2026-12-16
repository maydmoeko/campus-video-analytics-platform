"""SPEC-018.1 Wave 1 TDD Unit & Template Tests: Scientific Correctness, Provenance, Badges & IEEE LaTeX (`[REQ-018.1-01..03]`)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from sqlalchemy import select

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES, PromotionGateConfig
from video_analytics.dashboard import create_app
from video_analytics.dashboard.auth import ensure_user
from video_analytics.detection.yolo_detector import Detection
from video_analytics.evaluation import runner as eval_runner
from video_analytics.evaluation import thesis_export
from video_analytics.evaluation.gate_runner import GateEvaluationRunner
from video_analytics.storage.models import (
    CountValidation,
    EvaluationMetricByClass,
    EvaluationRun,
    ModelVersion,
)
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    ensure_sqlite_schema_and_views,
    session_scope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FixedStubDetector:
    """Deterministic stub detector returning configured detections filtered by `conf_threshold`."""

    def __init__(
        self,
        dets: list[Detection] | None = None,
        *,
        conf_threshold: float = 0.25,
    ) -> None:
        self.config = SimpleNamespace(
            conf_threshold=conf_threshold,
            iou_threshold=0.45,
            imgsz=640,
            scale="yolov8s",
        )
        self.dets = list(dets or [])
        self.calls = 0

    def detect(
        self, frame: np.ndarray, *, conf_threshold: float | None = None
    ) -> list[Detection]:
        self.calls += 1
        thr = self.config.conf_threshold if conf_threshold is None else float(conf_threshold)
        return [d for d in self.dets if d.confidence >= thr]


def _setup_mini_workspace(tmp_path: Path) -> tuple[Path, str, Any, Any]:
    db_url = f"sqlite:///{(tmp_path / 'spec018_1_w1.db').as_posix()}"
    engine = build_engine(db_url)
    ensure_sqlite_schema_and_views(engine)
    factory = build_session_factory(engine)
    with session_scope(factory) as session:
        seed_seminar2_defaults(session, repo_root=REPO_ROOT)

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for yf in (REPO_ROOT / "configs").glob("*.yaml"):
        (cfg_dir / yf.name).write_bytes(yf.read_bytes())

    ds_dir = tmp_path / "data" / "datasets" / "campus6"
    for sub in ("images", "labels", "splits"):
        (ds_dir / sub).mkdir(parents=True, exist_ok=True)
    (ds_dir / "data.yaml").write_text(
        "path: data/datasets/campus6\ntrain: splits/train.txt\nval: splits/val.txt\n"
        "test: splits/test.txt\nnames: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n",
        encoding="utf-8",
    )
    return tmp_path, db_url, engine, factory


def _write_person_test_split(ws: Path) -> None:
    ds_dir = ws / "data" / "datasets" / "campus6"
    img = np.full((400, 400, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(ds_dir / "images" / "gateA_20261215_s1_day_f000001.jpg"), img)
    # Single GT box: person (class_id=0), centered at (200, 200), size 80x80 -> (160, 160, 240, 240)
    (ds_dir / "labels" / "gateA_20261215_s1_day_f000001.txt").write_text(
        "0 0.5000 0.5000 0.2000 0.2000\n",
        encoding="utf-8",
    )
    (ds_dir / "splits" / "test.txt").write_text(
        "data/datasets/campus6/images/gateA_20261215_s1_day_f000001.jpg\n",
        encoding="utf-8",
    )


def _write_short_clip(path: Path, *, num_frames: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frm = np.full((240, 320, 3), 120, dtype=np.uint8)
            cv2.rectangle(frm, (50 + i * 5, 80), (110 + i * 5, 160), (200, 200, 200), -1)
            writer.write(frm)
    finally:
        writer.release()


class TestSpec0181Wave1Correctness:
    """Verify `[REQ-018.1-01]`, `[REQ-018.1-02]`, and `[REQ-018.1-03]`."""

    def test_req_018_1_01_zero_gt_class_fp_does_not_corrupt_map(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-018.1-01]` Low-conf / op-conf false positives on GT=0 classes must NOT dilute mAP@0.5 or mAP@0.5:0.95."""
        ws, _db_url, engine, factory = _setup_mini_workspace(tmp_path)
        try:
            _write_person_test_split(ws)
            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                det_m = repo.find_latest_detector_by_name("yolov8s")
                cam = repo.get_first_active_camera()
                assert det_m is not None and cam is not None
                det_id, cam_id = int(det_m.model_id), int(cam.camera_id)

            # Perfect person detection + low-conf FP on truck (GT=0) + op-conf FP on bus (GT=0)
            det = _FixedStubDetector(
                [
                    Detection(
                        class_id=0,
                        class_name="person",
                        confidence=0.95,
                        bbox_xyxy=(160.0, 160.0, 240.0, 240.0),
                    ),
                    Detection(
                        class_id=5,
                        class_name="truck",
                        confidence=0.002,
                        bbox_xyxy=(10.0, 10.0, 60.0, 60.0),
                    ),
                    Detection(
                        class_id=4,
                        class_name="bus",
                        confidence=0.40,
                        bbox_xyxy=(260.0, 260.0, 350.0, 350.0),
                    ),
                ]
            )
            runner = GateEvaluationRunner(session_factory=factory, repo_root=ws)
            report = runner.run_all_gates(
                detector=det,
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                sequence_frames=[],
                experiment_code="E1",
            )

            assert report["gate_t2"]["overall"]["map_50"] == pytest.approx(1.0, abs=1e-4)
            assert report["gate_t2"]["overall"]["map_50_95"] == pytest.approx(1.0, abs=1e-4)
            assert report["gate_t2"]["passed"] is True

            with session_scope(factory) as session:
                cls_rows = {
                    int(r.class_id): r
                    for r in session.scalars(
                        select(EvaluationMetricByClass).where(
                            EvaluationMetricByClass.run_id == report["evaluation_run_id"]
                        )
                    )
                }
                assert 0 in cls_rows
                assert cls_rows[0].map_50 == pytest.approx(1.0, abs=1e-4)
                assert 5 in cls_rows
                assert cls_rows[5].map_50 is None
                assert cls_rows[5].map_50_95 is None
        finally:
            engine.dispose()

    def test_req_018_1_02_honest_none_provenance_cert_preservation_and_cli_logging(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-018.1-02]` Unrun gates persist None, eval_params/config_hash distinguish ablations, partial runs never clobber gate_certified=True."""
        ws, db_url, engine, factory = _setup_mini_workspace(tmp_path)
        try:
            _write_person_test_split(ws)
            clip_rel = "data/raw/ablation_clip.mp4"
            _write_short_clip(ws / clip_rel, num_frames=6)

            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                det_m = repo.find_latest_detector_by_name("yolov8s")
                cam = repo.get_first_active_camera()
                assert det_m is not None and cam is not None
                det_id, cam_id = int(det_m.model_id), int(cam.camera_id)
                # Pre-certify the model before running partial single-gate benchmarks
                repo.update_model_config(det_id, {"gate_certified": True})

            det = _FixedStubDetector(
                [
                    Detection(
                        class_id=0,
                        class_name="person",
                        confidence=0.92,
                        bbox_xyxy=(160.0, 160.0, 240.0, 240.0),
                    )
                ]
            )
            runner = GateEvaluationRunner(session_factory=factory, repo_root=ws)

            # (a) Single-gate E1 run with no clip -> tracking & counting metrics persist as None
            e1_rep = runner.run_all_gates(
                detector=det,
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                sequence_frames=[],
                experiment_code="E1",
            )
            assert e1_rep["gate_t3"]["mota"] is None
            assert e1_rep["gate_t3"]["idf1"] is None
            assert e1_rep["gate_t3"]["id_switch_rate"] is None
            assert e1_rep["gate_t3"]["avg_fps"] is None
            assert e1_rep["gate_t4"]["counting_accuracy_pct"] is None

            with session_scope(factory) as session:
                ev1 = session.get(EvaluationRun, e1_rep["evaluation_run_id"])
                assert ev1 is not None
                assert ev1.mota is None
                assert ev1.idf1 is None
                assert ev1.id_switches is None
                assert ev1.gt_tracks is None
                assert ev1.id_switch_rate is None
                assert ev1.avg_fps is None
                assert ev1.latency_p50_ms is None
                assert ev1.latency_p95_ms is None
                assert ev1.latency_p99_ms is None
                assert ev1.eval_params_json is not None
                assert ev1.config_hash is not None and len(ev1.config_hash) == 64

                # (c) Partial E1 run MUST NOT clobber prior gate_certified=True!
                refreshed_m = session.get(ModelVersion, det_id)
                assert refreshed_m is not None
                assert (refreshed_m.config or {}).get("gate_certified") is True

            # (b) E3 ablation: centroid vs bottom_center must persist distinct eval_params_json & deterministic config_hash
            e3_cent = runner.run_all_gates(
                detector=det,
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                clip_ref=clip_rel,
                experiment_code="E3",
                anchor_mode="centroid",
                hysteresis_px=0.0,
                confirm_frames=1,
            )
            e3_cent_repeat = runner.run_all_gates(
                detector=det,
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                clip_ref=clip_rel,
                experiment_code="E3",
                anchor_mode="centroid",
                hysteresis_px=0.0,
                confirm_frames=1,
            )
            e3_bc = runner.run_all_gates(
                detector=det,
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                clip_ref=clip_rel,
                experiment_code="E3",
                anchor_mode="bottom_center",
                hysteresis_px=12.0,
                confirm_frames=2,
            )
            with session_scope(factory) as session:
                ev_c1 = session.get(EvaluationRun, e3_cent["evaluation_run_id"])
                ev_c2 = session.get(EvaluationRun, e3_cent_repeat["evaluation_run_id"])
                ev_bc = session.get(EvaluationRun, e3_bc["evaluation_run_id"])
                assert ev_c1 is not None and ev_c2 is not None and ev_bc is not None
                assert ev_c1.config_hash == ev_c2.config_hash
                assert ev_c1.config_hash != ev_bc.config_hash
                assert (ev_c1.eval_params_json or {}).get("anchor_mode") == "centroid"
                assert (ev_bc.eval_params_json or {}).get("anchor_mode") == "bottom_center"
                assert ev_c1.mota is None  # no MOT GT supplied
                assert ev_c1.avg_fps is not None and ev_c1.avg_fps > 0

                # Partial E3 run also preserves gate_certified=True
                refreshed_m2 = session.get(ModelVersion, det_id)
                assert refreshed_m2 is not None
                assert (refreshed_m2.config or {}).get("gate_certified") is True

            # CLI --auto-eval logging must be None-safe for E1 (no TypeError formatting None)
            class _FakeCLIYolo:
                def __init__(self, config, repo_root=None) -> None:  # noqa: ANN001
                    self.config = config

                def detect(self, frame, *, conf_threshold=None):  # noqa: ANN001
                    return det.detect(frame, conf_threshold=conf_threshold)

            import video_analytics.detection as det_mod

            monkeypatch.setattr(det_mod, "YOLODetector", _FakeCLIYolo)
            rc = eval_runner.main(
                [
                    "--experiment",
                    "E1",
                    "--auto-eval",
                    "--repo-root",
                    str(ws),
                    "--database-url",
                    db_url,
                ]
            )
            assert rc == 0
        finally:
            engine.dispose()

    def test_req_018_1_02_d_negative_or_zero_mota_never_renders_pass_badge(
        self, tmp_path: Path
    ) -> None:
        """`[REQ-018.1-02]` Runs with MOTA <= 0 must render REVIEW (never green PASS) in /models/evaluation."""
        ws, db_url, engine, factory = _setup_mini_workspace(tmp_path)
        try:
            with session_scope(factory) as session:
                ensure_user(
                    session,
                    username="admin_badge",
                    email="admin_badge@ucsy.local",
                    password_plaintext="SyntheticAdmin!99",
                    role_name="Admin",
                )
                repo = AnalyticsRepository(session)
                det_m = repo.find_latest_detector_by_name("yolov8s")
                assert det_m is not None
                det_id = int(det_m.model_id)

                # Run 1: negative MOTA (-15.0) with high mAP and high count acc -> MUST be REVIEW, NEVER PASS!
                r_neg = repo.record_evaluation_run(
                    experiment_code="E2",
                    detector_model_id=det_id,
                    clip_ref="data/raw/neg_mota.mp4",
                    map_50=0.95,
                    mota=-15.0,
                    idf1=40.0,
                    avg_fps=25.0,
                )
                repo.add_count_validations(
                    r_neg.run_id,
                    [
                        {
                            "class_id": 2,
                            "direction": "IN",
                            "manual_ground_truth_count": 10,
                            "system_output_count": 10,
                        }
                    ],
                )
                # Run 2: zero MOTA (0.0) with high mAP and high count acc -> MUST be REVIEW, NEVER PASS!
                r_zero = repo.record_evaluation_run(
                    experiment_code="E2",
                    detector_model_id=det_id,
                    clip_ref="data/raw/zero_mota.mp4",
                    map_50=0.95,
                    mota=0.0,
                    idf1=0.0,
                    avg_fps=25.0,
                )
                repo.add_count_validations(
                    r_zero.run_id,
                    [
                        {
                            "class_id": 2,
                            "direction": "IN",
                            "manual_ground_truth_count": 10,
                            "system_output_count": 10,
                        }
                    ],
                )
                # Run 3: genuinely passing run (mAP=0.92, MOTA=82.0, Count=100%) -> PASS
                r_pass = repo.record_evaluation_run(
                    experiment_code="E3",
                    detector_model_id=det_id,
                    clip_ref="data/raw/pass_run.mp4",
                    map_50=0.92,
                    mota=82.0,
                    idf1=78.0,
                    avg_fps=25.0,
                )
                repo.add_count_validations(
                    r_pass.run_id,
                    [
                        {
                            "class_id": 2,
                            "direction": "IN",
                            "manual_ground_truth_count": 10,
                            "system_output_count": 10,
                        }
                    ],
                )
                neg_id, zero_id, pass_id = (
                    int(r_neg.run_id),
                    int(r_zero.run_id),
                    int(r_pass.run_id),
                )

            app = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
            try:
                client = app.test_client()
                import re

                login_html = client.get("/login").get_data(as_text=True)
                csrf = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', login_html)
                assert csrf is not None
                resp_login = client.post(
                    "/login",
                    data={
                        "username": "admin_badge",
                        "password": "SyntheticAdmin!99",
                        "csrf_token": csrf.group(1),
                    },
                    follow_redirects=True,
                )
                assert resp_login.status_code == 200

                html = client.get("/models/evaluation").get_data(as_text=True)
                rows_by_id: dict[int, str] = {}
                for m in re.finditer(r"<tr\b[^>]*>(.*?)</tr>", html, flags=re.S):
                    row_html = m.group(1)
                    id_m = re.search(r"<td>#(\d+)</td>", row_html)
                    if id_m:
                        rows_by_id[int(id_m.group(1))] = row_html

                assert neg_id in rows_by_id
                assert "PASS" not in rows_by_id[neg_id]
                assert "REVIEW" in rows_by_id[neg_id]

                assert zero_id in rows_by_id
                assert "PASS" not in rows_by_id[zero_id]
                assert "REVIEW" in rows_by_id[zero_id]

                assert pass_id in rows_by_id
                assert "PASS" in rows_by_id[pass_id]
            finally:
                app.extensions["service_container"].shutdown()
        finally:
            engine.dispose()

    def test_req_018_1_03_ieee_latex_person_class0_double_column_and_sidecars(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`[REQ-018.1-03]` class_id=0 renders as 'person', summary uses table*, CLI --export-latex writes per-class and confusion-matrix .tex tables."""
        # 1. Direct per-class unit check: class_id=0 without class_name MUST render 'person', never '-'
        pc_tex = thesis_export.export_per_class_latex(
            [
                {
                    "class_id": 0,
                    "precision": 0.91,
                    "recall": 0.88,
                    "f1_score": 0.895,
                    "map_50": 0.90,
                    "map_50_95": 0.65,
                },
                {
                    "class_id": 0,
                    "class_name": None,
                    "precision": 0.80,
                    "recall": 0.75,
                    "f1_score": 0.774,
                    "map_50": 0.78,
                    "map_50_95": 0.50,
                },
                {
                    "class_id": 2,
                    "precision": 0.93,
                    "recall": 0.90,
                    "f1_score": 0.915,
                    "map_50": 0.92,
                    "map_50_95": 0.70,
                },
            ]
        )
        assert "person & 0.910" in pc_tex
        assert "person & 0.800" in pc_tex
        assert "car & 0.930" in pc_tex
        assert "- & 0.910" not in pc_tex
        assert "- & 0.800" not in pc_tex

        # 2. Wide summary table uses double-column table*
        summary_tex = thesis_export.export_experiments_latex(
            [
                {
                    "experiment_code": "E1",
                    "model_name": "yolov8s",
                    "model_version": "8.1-fp32",
                    "split_name": "test",
                    "runtime_backend": "pytorch",
                    "precision": 0.9,
                    "recall": 0.88,
                    "f1_score": 0.89,
                    "map_50": 0.91,
                    "map_50_95": 0.66,
                    "gpu": "NVIDIA GeForce GTX 1080",
                    "config_hash": "a1b2c3d4" * 8,
                }
            ]
        )
        assert r"\begin{table*}[t]" in summary_tex
        assert r"\end{table*}" in summary_tex

        # 3. End-to-end CLI --export-latex emits main, _per_class, and _confusion_matrix .tex files
        ws, db_url, engine, factory = _setup_mini_workspace(tmp_path)
        try:
            _write_person_test_split(ws)

            class _FakePersonYolo:
                def __init__(self, config, repo_root=None) -> None:  # noqa: ANN001
                    self.config = config

                def detect(self, frame, *, conf_threshold=None):  # noqa: ANN001
                    return [
                        Detection(
                            class_id=0,
                            class_name="person",
                            confidence=0.95,
                            bbox_xyxy=(160.0, 160.0, 240.0, 240.0),
                        )
                    ]

            import video_analytics.detection as det_mod

            monkeypatch.setattr(det_mod, "YOLODetector", _FakePersonYolo)
            out_tex = ws / "exports" / "icca_summary.tex"
            rc = eval_runner.main(
                [
                    "--experiment",
                    "E1",
                    "--auto-eval",
                    "--export-latex",
                    str(out_tex),
                    "--repo-root",
                    str(ws),
                    "--database-url",
                    db_url,
                ]
            )
            assert rc == 0
            per_class_tex = out_tex.with_name("icca_summary_per_class.tex")
            cm_tex = out_tex.with_name("icca_summary_confusion_matrix.tex")
            assert out_tex.is_file()
            assert r"\begin{table*}[t]" in out_tex.read_text(encoding="utf-8")
            assert per_class_tex.is_file(), "Expected CLI --export-latex to emit *_per_class.tex"
            pc_content = per_class_tex.read_text(encoding="utf-8")
            assert "person & 1.000" in pc_content
            assert "- & 1.000" not in pc_content
            assert cm_tex.is_file(), "Expected CLI --export-latex to emit *_confusion_matrix.tex"
            cm_content = cm_tex.read_text(encoding="utf-8")
            assert "person" in cm_content and "background" in cm_content
        finally:
            engine.dispose()

    def test_req_018_1_02_03_05_regression_edge_cases_badges_latex_csv_and_cert_revocation(
        self, tmp_path: Path
    ) -> None:
        """Regression tests for mixed-case counting keys, all-zero-GT FP, full 4-gate cert revocation, None-safe LaTeX/CSV, and aggregate badge rejection."""
        import csv
        import io
        import re
        from video_analytics.evaluation import compute_aggregate_counting_metrics

        # 1. Mixed-case direction keys must normalize instead of double-counting or failing DB CHECK constraint
        mixed = compute_aggregate_counting_metrics(
            expected_counts={(0, "in"): 5},
            system_counts={(0, "IN"): 5},
        )
        assert mixed["macro_accuracy_pct"] == pytest.approx(100.0)
        assert mixed["aggregate_accuracy_pct"] == pytest.approx(100.0)
        assert mixed["total_gt_crossings"] == 5
        assert mixed["total_system_crossings"] == 5
        assert mixed["zero_gt_false_positive_total"] == 0
        assert mixed["zero_gt_false_positives"] == {}

        # 2. All-zero GT with false-positive crossings must report 0.0% aggregate accuracy (not None)
        all_zero_fp = compute_aggregate_counting_metrics(
            expected_counts={(0, "IN"): 0},
            system_counts={(0, "IN"): 4},
        )
        assert all_zero_fp["aggregate_accuracy_pct"] == pytest.approx(0.0)
        assert all_zero_fp["zero_gt_false_positive_total"] == 4

        # 3. LaTeX export must never emit literal 'None', supports double_column=False, and guards empty confusion matrix
        tex_none_safe = thesis_export.export_experiments_latex(
            [
                {
                    "experiment_code": "E1",
                    "model_name": "yolov8s",
                    "model_version": None,
                    "split_name": None,
                    "runtime_backend": None,
                }
            ],
            double_column=False,
        )
        assert r"\begin{table}[t]" in tex_none_safe
        assert "None" not in tex_none_safe
        empty_cm_tex = thesis_export.export_confusion_matrix_latex([], [])
        assert r"\toprule" in empty_cm_tex
        assert " & " not in empty_cm_tex

        # 4. CSV export must retain aggregate counting accuracy, zero-GT FP, gamma, and CLAHE count
        csv_text = thesis_export.export_experiments_csv(
            [
                {
                    "run_id": 1,
                    "experiment_code": "E3",
                    "counting_accuracy_pct": 100.0,
                    "aggregate_counting_accuracy_pct": 50.0,
                    "zero_gt_false_positive_total": 5,
                    "synthetic_low_light_gamma": 2.5,
                    "clahe_activated_frames": 12,
                }
            ]
        )
        parsed_csv = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(parsed_csv) == 1
        assert float(parsed_csv[0]["aggregate_counting_accuracy_pct"]) == pytest.approx(50.0)
        assert int(parsed_csv[0]["zero_gt_false_positive_total"]) == 5
        assert float(parsed_csv[0]["synthetic_low_light_gamma"]) == pytest.approx(2.5)
        assert int(parsed_csv[0]["clahe_activated_frames"]) == 12

        # 5. Full 4-gate re-eval failing T4 due to GT=0 FPs MUST revoke prior gate_certified=True,
        #    lowercase expected_counts must persist cleanly without DB IntegrityError,
        #    manual record_evaluation_run must persist deterministic config_hash,
        #    and /models/evaluation must render REVIEW (not PASS) when aggregate counting accuracy fails!
        ws, db_url, engine, factory = _setup_mini_workspace(tmp_path)
        try:
            _write_person_test_split(ws)
            with session_scope(factory) as session:
                ensure_user(
                    session,
                    username="admin_agg_badge",
                    email="admin_agg_badge@ucsy.local",
                    password_plaintext="SyntheticAdmin!99",
                    role_name="Admin",
                )
                repo = AnalyticsRepository(session)
                det_m = repo.find_latest_detector_by_name("yolov8s")
                cam = repo.get_first_active_camera()
                assert det_m is not None and cam is not None
                det_id, cam_id = int(det_m.model_id), int(cam.camera_id)
                repo.update_model_config(det_id, {"gate_certified": True})

                # Manual record_evaluation_run without explicit config_hash persists deterministic SHA-256
                m1 = eval_runner.record_evaluation_run(
                    session,
                    experiment_code="E3",
                    detector_model_id=det_id,
                    clip_ref="data/raw/manual_cnt.mp4",
                    map_50=0.95,
                    mota=85.0,
                    count_checks=[
                        eval_runner.CountCheckInput(
                            class_id=0, direction="IN", manual_ground_truth_count=10, system_output_count=10
                        ),
                        eval_runner.CountCheckInput(
                            class_id=5, direction="IN", manual_ground_truth_count=0, system_output_count=5
                        ),
                    ],
                )
                assert m1.config_hash is not None and len(m1.config_hash) == 64
                assert (m1.eval_params_json or {}).get("counting_summary", {}).get("aggregate_accuracy_pct") == pytest.approx(50.0)
                agg_fail_run_id = int(m1.run_id)

            # Build 12-frame moving-object sequence crossing the default horizontal line (y=420 on 1280x720)
            # Class 0 (person) crosses once (matches GT=1), AND class 5 (truck, GT=0) crosses once (FP -> agg=0%!)
            seq_frames = [np.full((720, 1280, 3), 120, dtype=np.uint8) for _ in range(12)]
            for idx, f in enumerate(seq_frames):
                f[0, 0] = (idx, 0, 0)

            class _CrossingDet:
                config = SimpleNamespace(conf_threshold=0.25, iou_threshold=0.45, imgsz=640)

                def detect(self, frame: np.ndarray, *, conf_threshold: float | None = None) -> list[Detection]:
                    if frame.shape[0] == 400:
                        return [
                            Detection(
                                class_id=0,
                                class_name="person",
                                confidence=0.95,
                                bbox_xyxy=(160.0, 160.0, 240.0, 240.0),
                            )
                        ]
                    step = int(frame[0, 0, 0])
                    y_bottom = 520.0 - step * 20.0  # moves upward from 520 across y=420 to 300 (IN)
                    return [
                        Detection(
                            class_id=0,
                            class_name="person",
                            confidence=0.95,
                            bbox_xyxy=(300.0, y_bottom - 80.0, 360.0, y_bottom),
                        ),
                        Detection(
                            class_id=5,
                            class_name="truck",
                            confidence=0.95,
                            bbox_xyxy=(700.0, y_bottom - 80.0, 780.0, y_bottom),
                        ),
                    ]

            seq_gt = [
                [
                    (1, 0, (300.0, (520.0 - step * 20.0) - 80.0, 360.0, 520.0 - step * 20.0)),
                    (2, 5, (700.0, (520.0 - step * 20.0) - 80.0, 780.0, 520.0 - step * 20.0)),
                ]
                for step in range(12)
            ]

            runner = GateEvaluationRunner(
                session_factory=factory,
                repo_root=ws,
                promotion_thresholds=PromotionGateConfig(
                    min_map50=0.80,
                    min_mota=50.0,
                    min_idf1=50.0,
                    min_counting_accuracy_pct=90.0,
                    min_live_fps=1.0,
                ),
            )
            full_rep = runner.run_all_gates(
                detector=_CrossingDet(),
                detector_model_id=det_id,
                tracker_model_id=None,
                camera_id=cam_id,
                sequence_frames=seq_frames,
                sequence_gt_tracks=seq_gt,
                expected_counts={(0, "in"): 1},  # lowercase 'in' must normalize cleanly!
                native_fps=25.0,
                experiment_code="E3",
            )
            assert full_rep["gate_t1"]["passed"] is True
            assert full_rep["gate_t2"]["passed"] is True
            assert full_rep["gate_t3"]["passed"] is True
            # Macro accuracy for person:IN is 100%, but truck:IN GT=0 FP drops aggregate accuracy to 0%!
            assert full_rep["gate_t4"]["counting_accuracy_pct"] == pytest.approx(100.0)
            assert full_rep["gate_t4"]["aggregate_counting_accuracy_pct"] == pytest.approx(0.0)
            assert full_rep["gate_t4"]["zero_gt_false_positive_total"] == 1
            assert full_rep["gate_t4"]["passed"] is False
            assert full_rep["overall_passed"] is False

            with session_scope(factory) as session:
                refreshed = session.get(ModelVersion, det_id)
                assert refreshed is not None
                # Full 4-gate failure MUST revoke prior gate_certified=True!
                assert (refreshed.config or {}).get("gate_certified") is False

            # /models/evaluation must render REVIEW (never PASS) when aggregate counting accuracy fails
            app = create_app({"TESTING": True, "DATABASE_URL": db_url, "REPO_ROOT": str(ws)})
            try:
                client = app.test_client()
                login_html = client.get("/login").get_data(as_text=True)
                csrf = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', login_html)
                assert csrf is not None
                client.post(
                    "/login",
                    data={
                        "username": "admin_agg_badge",
                        "password": "SyntheticAdmin!99",
                        "csrf_token": csrf.group(1),
                    },
                    follow_redirects=True,
                )
                html = client.get("/models/evaluation").get_data(as_text=True)
                rows_by_id: dict[int, str] = {}
                for m in re.finditer(r"<tr\b[^>]*>(.*?)</tr>", html, flags=re.S):
                    id_m = re.search(r"<td>#(\d+)</td>", m.group(1))
                    if id_m:
                        rows_by_id[int(id_m.group(1))] = m.group(1)
                assert agg_fail_run_id in rows_by_id
                assert "PASS" not in rows_by_id[agg_fail_run_id]
                assert "REVIEW" in rows_by_id[agg_fail_run_id]
            finally:
                app.extensions["service_container"].shutdown()
        finally:
            engine.dispose()
