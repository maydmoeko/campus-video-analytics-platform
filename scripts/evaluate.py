"""Thesis Experiment E1-E4 evaluation & Domain 3 DB recorder (`[REQ-CVA-09]`, Slides 28-31).

Computes Slide 30-31 metrics (`Precision`, `Recall`, `F1`, `mAP@0.5`, `mAP@0.5:0.95`,
`MOTA`, `IDF1`, `ID Switch Rate`, `Counting Accuracy`) via `video_analytics.evaluation`
and persists append-only rows into:
  * `hardware_configs`
  * `evaluation_runs`
  * `evaluation_metrics_by_class`
  * `count_validations` (queryable with clamped `accuracy_pct` via `v_count_validations`)

Usage:
    python scripts/evaluate.py --experiment E3 --clip-ref data/raw/video_records/2022-05-17_pm/clip01.mp4 \\
        --count-check car:IN:10:9 --count-check person:OUT:20:19
"""

from __future__ import annotations

import argparse
import platform
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
from sqlalchemy import select
from sqlalchemy.orm import Session

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES  # noqa: E402
from video_analytics.common.logging import configure_logging, get_logger  # noqa: E402
from video_analytics.evaluation import (  # noqa: E402
    compute_counting_accuracy,
    compute_id_switch_rate,
    compute_idf1,
    compute_mota,
)
from video_analytics.storage.models import (  # noqa: E402
    CountValidation,
    Dataset,
    EvaluationMetricByClass,
    EvaluationRun,
    HardwareConfig,
    ModelVersion,
)
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)

logger = get_logger("scripts.evaluate")

VALID_EXPERIMENTS = frozenset({"E1", "E2", "E3", "E4"})
_NAME_TO_CLASS_ID = {name: cid for cid, name in EXPECTED_CAMPUS_CLASSES.items()}


@dataclass(frozen=True)
class ClassMetricInput:
    """Per-class detection metrics input (`evaluation_metrics_by_class`)."""

    class_id: int
    precision: float
    recall: float
    f1_score: float
    map_50: float
    map_50_95: float


@dataclass(frozen=True)
class CountCheckInput:
    """Manual ground-truth vs. system count input (`count_validations`)."""

    class_id: int
    direction: str  # 'IN' | 'OUT' | 'TOTAL'
    manual_ground_truth_count: int
    system_output_count: int


def resolve_class_id(token: str) -> int:
    raw = token.strip().lower()
    if raw.isdigit():
        cid = int(raw)
        if cid in EXPECTED_CAMPUS_CLASSES:
            return cid
    if raw in _NAME_TO_CLASS_ID:
        return _NAME_TO_CLASS_ID[raw]
    raise ValueError(
        f"Unknown campus class {token!r}; expected 0..5 or {sorted(_NAME_TO_CLASS_ID)}."
    )


def parse_class_metric_arg(spec: str) -> ClassMetricInput:
    """Parse `<class>:<precision>:<recall>:<f1>:<map50>:<map50_95>`."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) != 6:
        raise ValueError(
            f"Invalid --class-metric {spec!r}; expected class:p:r:f1:map50:map50_95"
        )
    return ClassMetricInput(
        class_id=resolve_class_id(parts[0]),
        precision=float(parts[1]),
        recall=float(parts[2]),
        f1_score=float(parts[3]),
        map_50=float(parts[4]),
        map_50_95=float(parts[5]),
    )


def parse_count_check_arg(spec: str) -> CountCheckInput:
    """Parse `<class>:<IN|OUT|TOTAL>:<manual_gt>:<system_count>`."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) != 4:
        raise ValueError(
            f"Invalid --count-check {spec!r}; expected class:IN|OUT|TOTAL:gt:sys"
        )
    direction = parts[1].upper()
    if direction not in {"IN", "OUT", "TOTAL"}:
        raise ValueError(f"Invalid direction {direction!r}; expected IN, OUT, or TOTAL.")
    return CountCheckInput(
        class_id=resolve_class_id(parts[0]),
        direction=direction,
        manual_ground_truth_count=int(parts[2]),
        system_output_count=int(parts[3]),
    )


def record_evaluation_run(
    session: Session,
    *,
    experiment_code: str,
    detector_model_id: int,
    tracker_model_id: int | None = None,
    clip_ref: str | None = None,
    dataset_id: int | None = None,
    gpu_name: str = "NVIDIA GeForce GTX 1080 (8 GB, Pascal GP104)",
    precision: float | None = None,
    recall: float | None = None,
    f1_score: float | None = None,
    map_50: float | None = None,
    map_50_95: float | None = None,
    mota: float | None = None,
    mota_fp: int | None = None,
    mota_fn: int | None = None,
    id_switches: int | None = None,
    gt_tracks: int | None = None,
    idf1: float | None = None,
    idtp: int | None = None,
    idfp: int | None = None,
    idfn: int | None = None,
    avg_fps: float | None = None,
    latency_ms: float | None = None,
    class_metrics: Sequence[ClassMetricInput] = (),
    count_checks: Sequence[CountCheckInput] = (),
) -> EvaluationRun:
    """Compute derived Slide 31 metrics and insert Domain 3 evaluation rows."""
    if experiment_code not in VALID_EXPERIMENTS:
        raise ValueError(f"experiment_code must be in {sorted(VALID_EXPERIMENTS)}")
    if dataset_id is None and not clip_ref:
        raise ValueError("Provide at least one of dataset_id or relative clip_ref.")

    resolved_mota = mota
    if (
        resolved_mota is None
        and mota_fp is not None
        and mota_fn is not None
        and id_switches is not None
        and gt_tracks is not None
        and gt_tracks > 0
    ):
        resolved_mota = compute_mota(mota_fp, mota_fn, id_switches, gt_tracks)

    resolved_idsw_rate: float | None = None
    if id_switches is not None and gt_tracks is not None and gt_tracks > 0:
        resolved_idsw_rate = compute_id_switch_rate(id_switches, gt_tracks)

    resolved_idf1 = idf1
    if (
        resolved_idf1 is None
        and idtp is not None
        and idfp is not None
        and idfn is not None
        and (2 * idtp + idfp + idfn) > 0
    ):
        resolved_idf1 = compute_idf1(idtp, idfp, idfn)

    os_label = f"{platform.system()} {platform.release()}".strip()
    hw = session.scalar(
        select(HardwareConfig).where(
            HardwareConfig.gpu == gpu_name,
            HardwareConfig.opencv_version == cv2.__version__,
        )
    )
    if hw is None:
        hw = HardwareConfig(
            gpu=gpu_name,
            os=os_label,
            opencv_version=cv2.__version__,
        )
        session.add(hw)
        session.flush()

    ev_run = EvaluationRun(
        experiment_code=experiment_code,
        dataset_id=dataset_id,
        clip_ref=clip_ref,
        detector_model_id=detector_model_id,
        tracker_model_id=tracker_model_id,
        config_id=hw.config_id,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        map_50=map_50,
        map_50_95=map_50_95,
        mota=resolved_mota,
        idf1=resolved_idf1,
        id_switches=id_switches,
        gt_tracks=gt_tracks,
        id_switch_rate=resolved_idsw_rate,
        avg_fps=avg_fps,
        latency_ms=latency_ms,
    )
    session.add(ev_run)
    session.flush()

    for cm in class_metrics:
        session.add(
            EvaluationMetricByClass(
                run_id=ev_run.run_id,
                class_id=cm.class_id,
                precision=cm.precision,
                recall=cm.recall,
                f1_score=cm.f1_score,
                map_50=cm.map_50,
                map_50_95=cm.map_50_95,
            )
        )

    for cc in count_checks:
        if cc.manual_ground_truth_count > 0:
            acc = compute_counting_accuracy(
                cc.manual_ground_truth_count, cc.system_output_count
            )
            logger.info(
                "Count validation class=%s (%s): GT=%d SYS=%d -> Accuracy=%.2f%%",
                EXPECTED_CAMPUS_CLASSES.get(cc.class_id, str(cc.class_id)),
                cc.direction,
                cc.manual_ground_truth_count,
                cc.system_output_count,
                acc,
            )
        session.add(
            CountValidation(
                run_id=ev_run.run_id,
                class_id=cc.class_id,
                direction=cc.direction,
                manual_ground_truth_count=cc.manual_ground_truth_count,
                system_output_count=cc.system_output_count,
            )
        )

    session.flush()
    return ev_run


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record and compute E1-E4 thesis benchmark metrics into Domain 3 tables."
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=sorted(VALID_EXPERIMENTS),
        help="Experiment code (E1, E2, E3, or E4).",
    )
    parser.add_argument(
        "--clip-ref",
        default=None,
        help="Relative video clip path evaluated (e.g. data/raw/video_records/.../clip01.mp4).",
    )
    parser.add_argument(
        "--dataset-yaml",
        default=None,
        help="Optional relative dataset YAML path (e.g. data/datasets/campus6/data.yaml).",
    )
    parser.add_argument("--detector-name", default="yolov8s")
    parser.add_argument("--detector-version", default=None)
    parser.add_argument("--tracker-name", default="bytetrack")
    parser.add_argument(
        "--gpu",
        default="NVIDIA GeForce GTX 1080 (8 GB, Pascal GP104)",
    )
    parser.add_argument("--precision", type=float, default=None)
    parser.add_argument("--recall", type=float, default=None)
    parser.add_argument("--f1", type=float, default=None)
    parser.add_argument("--map50", type=float, default=None)
    parser.add_argument("--map50-95", type=float, default=None)
    parser.add_argument("--mota", type=float, default=None)
    parser.add_argument("--mota-fp", type=int, default=None)
    parser.add_argument("--mota-fn", type=int, default=None)
    parser.add_argument("--id-switches", type=int, default=None)
    parser.add_argument("--gt-tracks", type=int, default=None)
    parser.add_argument("--idf1", type=float, default=None)
    parser.add_argument("--idtp", type=int, default=None)
    parser.add_argument("--idfp", type=int, default=None)
    parser.add_argument("--idfn", type=int, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--latency-ms", type=float, default=None)
    parser.add_argument(
        "--class-metric",
        action="append",
        default=[],
        help="Repeatable class:p:r:f1:map50:map50_95",
    )
    parser.add_argument(
        "--count-check",
        action="append",
        default=[],
        help="Repeatable class:IN|OUT|TOTAL:manual_gt:system_count",
    )
    parser.add_argument(
        "--auto-eval",
        action="store_true",
        help="Execute automated 4-Gate testing suite (Gates T1..T4) on Campus6 test split & clip.",
    )
    parser.add_argument("--native-fps", type=float, default=25.0)
    parser.add_argument("--database-url", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)

    class_metrics = [parse_class_metric_arg(item) for item in args.class_metric]
    count_checks = [parse_count_check_arg(item) for item in args.count_check]

    engine = build_engine(args.database_url)
    factory = build_session_factory(engine)
    try:
        with session_scope(factory) as session:
            det_stmt = select(ModelVersion).where(
                ModelVersion.kind == "detector",
                ModelVersion.name == args.detector_name,
            )
            if args.detector_version:
                det_stmt = det_stmt.where(ModelVersion.version == args.detector_version)
            det_row = session.scalar(det_stmt.order_by(ModelVersion.model_id.desc()))
            if det_row is None:
                raise ValueError(
                    f"Detector ModelVersion {args.detector_name!r} not found in database."
                )

            trk_row = session.scalar(
                select(ModelVersion)
                .where(
                    ModelVersion.kind == "tracker",
                    ModelVersion.name == args.tracker_name,
                )
                .order_by(ModelVersion.model_id.desc())
            )
            det_id = int(det_row.model_id)
            trk_id = int(trk_row.model_id) if trk_row is not None else None
            det_weights = det_row.weights_path or f"models/weights/{det_row.name}.pt"
            det_scale = det_row.name if det_row.name in {"yolov8n", "yolov8s", "yolov8m"} else "yolov8s"

        if args.auto_eval:
            from dataclasses import replace

            from video_analytics.common.config import load_lifecycle_config, load_model_config
            from video_analytics.detection import YOLODetector
            from video_analytics.evaluation import GateEvaluationRunner
            from video_analytics.storage.models import Camera

            with session_scope(factory) as session:
                cam_row = session.scalar(
                    select(Camera).where(Camera.not_deleted()).order_by(Camera.camera_id.asc())
                )
                cam_id = int(cam_row.camera_id) if cam_row is not None else 1

            base_mcfg = load_model_config(REPO_ROOT / "configs" / "model.yaml")
            lc_cfg = load_lifecycle_config(REPO_ROOT / "configs" / "lifecycle.yaml")
            detector = YOLODetector(
                replace(base_mcfg, scale=det_scale, weights_path=det_weights, half=False),
                repo_root=REPO_ROOT,
            )
            expected_map = {
                (cc.class_id, cc.direction): cc.manual_ground_truth_count
                for cc in count_checks
            } or None
            runner = GateEvaluationRunner(
                session_factory=factory,
                repo_root=REPO_ROOT,
                promotion_thresholds=lc_cfg.promotion_gates,
            )
            report = runner.run_all_gates(
                detector=detector,
                detector_model_id=det_id,
                tracker_model_id=trk_id,
                camera_id=cam_id,
                expected_counts=expected_map,
                clip_ref=args.clip_ref,
                native_fps=args.native_fps,
                gpu_name=args.gpu,
            )
            logger.info(
                "4-Gate Evaluation overall_passed=%s (run_id=%s, mAP50=%.4f, MOTA=%.2f%%, CountAcc=%.2f%%)",
                report["overall_passed"],
                report["evaluation_run_id"],
                report["gate_t2"]["overall"]["map_50"],
                report["gate_t3"]["mota"],
                report["gate_t4"]["counting_accuracy_pct"],
            )
            return 0

        with session_scope(factory) as session:

            dataset_id: int | None = None
            if args.dataset_yaml:
                rel_yaml = str(args.dataset_yaml).replace("\\", "/")
                ds = session.scalar(
                    select(Dataset).where(
                        Dataset.data_yaml_path == rel_yaml,
                        Dataset.not_deleted(),
                    )
                )
                if ds is None:
                    ds = Dataset(
                        name="campus6",
                        version="v1.0",
                        data_yaml_path=rel_yaml,
                    )
                    session.add(ds)
                    session.flush()
                dataset_id = int(ds.dataset_id)

            ev_run = record_evaluation_run(
                session,
                experiment_code=args.experiment,
                detector_model_id=det_id,
                tracker_model_id=trk_id,
                clip_ref=args.clip_ref,
                dataset_id=dataset_id,
                gpu_name=args.gpu,
                precision=args.precision,
                recall=args.recall,
                f1_score=args.f1,
                map_50=args.map50,
                map_50_95=args.map50_95,
                mota=args.mota,
                mota_fp=args.mota_fp,
                mota_fn=args.mota_fn,
                id_switches=args.id_switches,
                gt_tracks=args.gt_tracks,
                idf1=args.idf1,
                idtp=args.idtp,
                idfp=args.idfp,
                idfn=args.idfn,
                avg_fps=args.fps,
                latency_ms=args.latency_ms,
                class_metrics=class_metrics,
                count_checks=count_checks,
            )
            logger.info(
                "Recorded %s EvaluationRun run_id=%d (MOTA=%s, IDF1=%s, IDSW_rate=%s, FPS=%s)",
                ev_run.experiment_code,
                ev_run.run_id,
                ev_run.mota,
                ev_run.idf1,
                ev_run.id_switch_rate,
                ev_run.avg_fps,
            )
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())

