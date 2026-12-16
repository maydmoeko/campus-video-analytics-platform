"""Thesis Experiment E1-E4 evaluation & Domain 3 DB recorder (`cva evaluate`, `[REQ-011-03]`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import platform
from typing import Any

import cv2
from sqlalchemy.orm import Session

from video_analytics.common.config import (
    EXPECTED_CAMPUS_CLASSES,
    VALID_YOLO_SCALES,
    load_lifecycle_config,
    load_model_config,
)
from video_analytics.common.hardware import detect_host_hardware
from video_analytics.common.logging import configure_logging, get_logger
from video_analytics.common.paths import get_repo_root
from video_analytics.dataset.curation import verify_dataset_manifest
from video_analytics.evaluation import (
    compute_aggregate_counting_metrics,
    compute_counting_accuracy,
    compute_id_switch_rate,
    compute_idf1,
    compute_mota,
    export_experiments_csv,
    export_experiments_latex,
    summarize_experiment_runs,
    write_latex_export_bundle,
)
from video_analytics.storage.models import EvaluationRun
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)

REPO_ROOT = get_repo_root()
logger = get_logger("evaluation.runner")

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
    clip_id: int | None = None,
    dataset_id: int | None = None,
    split_name: str | None = None,
    training_job_id: int | None = None,
    gpu_name: str | None = None,
    precision: float | None = None,
    recall: float | None = None,
    f1_score: float | None = None,
    map_50: float | None = None,
    map_50_95: float | None = None,
    ap_small: float | None = None,
    ap_medium: float | None = None,
    ap_large: float | None = None,
    mota: float | None = None,
    mota_fp: int | None = None,
    mota_fn: int | None = None,
    mota_gt: int | None = None,
    id_switches: int | None = None,
    gt_tracks: int | None = None,
    idf1: float | None = None,
    idtp: int | None = None,
    idfp: int | None = None,
    idfn: int | None = None,
    avg_fps: float | None = None,
    latency_ms: float | None = None,
    latency_p50_ms: float | None = None,
    latency_p95_ms: float | None = None,
    latency_p99_ms: float | None = None,
    size_bucket_metrics_json: dict[str, Any] | None = None,
    eval_params_json: dict[str, Any] | None = None,
    per_condition_metrics_json: dict[str, Any] | None = None,
    confusion_matrix_json: dict[str, Any] | None = None,
    runtime_backend: str = "pytorch",
    config_hash: str | None = None,
    class_metrics: Sequence[ClassMetricInput] = (),
    count_checks: Sequence[CountCheckInput] = (),
) -> EvaluationRun:
    """Compute derived Slide 31 metrics and insert Domain 3 evaluation rows via `AnalyticsRepository`."""
    if experiment_code not in VALID_EXPERIMENTS:
        raise ValueError(f"experiment_code must be in {sorted(VALID_EXPERIMENTS)}")
    if dataset_id is None and clip_id is None and not clip_ref:
        raise ValueError("Provide at least one of dataset_id, clip_id, or relative clip_ref.")

    resolved_mota = mota
    mota_denom: int | None = None
    mota_denom_kind: str | None = None
    if mota_gt is not None and mota_gt > 0:
        mota_denom = int(mota_gt)
        mota_denom_kind = "gt_detections"
    elif gt_tracks is not None and gt_tracks > 0:
        mota_denom = int(gt_tracks)
        mota_denom_kind = "gt_tracks_fallback"

    if (
        resolved_mota is None
        and mota_fp is not None
        and mota_fn is not None
        and id_switches is not None
        and mota_denom is not None
        and mota_denom > 0
    ):
        resolved_mota = compute_mota(mota_fp, mota_fn, id_switches, mota_denom)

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

    repo = AnalyticsRepository(session)
    host_hw = detect_host_hardware()
    resolved_gpu = gpu_name or host_hw.gpu_name
    os_label = f"{platform.system()} {platform.release()}".strip()
    hw = repo.get_or_create_hardware_config(
        gpu=resolved_gpu,
        cpu=host_hw.cpu_name,
        ram_gb=int(round(host_hw.ram_total_gb)),
        cuda_version=host_hw.cuda_version,
        os=os_label,
        opencv_version=cv2.__version__,
    )

    merged_size_buckets: dict[str, Any] = dict(size_bucket_metrics_json or {})
    if ap_small is not None:
        merged_size_buckets["ap_small"] = ap_small
    if ap_medium is not None:
        merged_size_buckets["ap_medium"] = ap_medium
    if ap_large is not None:
        merged_size_buckets["ap_large"] = ap_large

    merged_eval_params: dict[str, Any] = dict(eval_params_json or {})
    merged_eval_params.setdefault("runtime_backend", runtime_backend)
    if mota_denom is not None or gt_tracks is not None:
        merged_eval_params.setdefault(
            "tracking_denominators",
            {
                "mota_denominator": mota_denom_kind,
                "mota_gt_detections": mota_denom,
                "idsw_denominator": "gt_tracks",
                "gt_tracks": int(gt_tracks) if gt_tracks is not None else None,
            },
        )
    if count_checks:
        exp_cnt_map: dict[tuple[int, str], int] = {}
        sys_cnt_map: dict[tuple[int, str], int] = {}
        for cc in count_checks:
            ck = (int(cc.class_id), str(cc.direction).strip().upper())
            exp_cnt_map[ck] = exp_cnt_map.get(ck, 0) + max(0, int(cc.manual_ground_truth_count))
            sys_cnt_map[ck] = sys_cnt_map.get(ck, 0) + max(0, int(cc.system_output_count))
        merged_eval_params.setdefault(
            "counting_summary",
            compute_aggregate_counting_metrics(exp_cnt_map, sys_cnt_map),
        )

    resolved_config_hash = (
        str(config_hash).strip()[:64]
        if config_hash and str(config_hash).strip()
        else hashlib.sha256(
            json.dumps(
                {
                    "experiment_code": experiment_code,
                    "detector_model_id": int(detector_model_id),
                    "tracker_model_id": int(tracker_model_id) if tracker_model_id is not None else None,
                    "dataset_id": int(dataset_id) if dataset_id is not None else None,
                    "split_name": split_name,
                    "clip_id": int(clip_id) if clip_id is not None else None,
                    "clip_ref": clip_ref,
                    "training_job_id": int(training_job_id) if training_job_id is not None else None,
                    "eval_params": merged_eval_params,
                },
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()
    )

    ev_run = repo.record_evaluation_run(
        experiment_code=experiment_code,
        dataset_id=dataset_id,
        split_name=split_name,
        clip_id=clip_id,
        clip_ref=clip_ref,
        detector_model_id=detector_model_id,
        tracker_model_id=tracker_model_id,
        training_job_id=training_job_id,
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
        latency_p50_ms=latency_p50_ms,
        latency_p95_ms=latency_p95_ms,
        latency_p99_ms=latency_p99_ms,
        size_bucket_metrics_json=merged_size_buckets or None,
        eval_params_json=merged_eval_params,
        per_condition_metrics_json=per_condition_metrics_json,
        confusion_matrix_json=confusion_matrix_json,
        config_hash=resolved_config_hash,
    )

    repo.add_evaluation_class_metrics(
        ev_run.run_id,
        [
            {
                "class_id": cm.class_id,
                "precision": cm.precision,
                "recall": cm.recall,
                "f1_score": cm.f1_score,
                "map_50": cm.map_50,
                "map_50_95": cm.map_50_95,
            }
            for cm in class_metrics
        ],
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

    repo.add_count_validations(
        ev_run.run_id,
        [
            {
                "class_id": cc.class_id,
                "direction": cc.direction,
                "manual_ground_truth_count": cc.manual_ground_truth_count,
                "system_output_count": cc.system_output_count,
            }
            for cc in count_checks
        ],
    )
    return ev_run


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cva evaluate",
        description="Record and compute E1-E4 thesis benchmark metrics into Domain 3 tables.",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=sorted(VALID_EXPERIMENTS),
        help="Experiment code (E1, E2, E3, or E4).",
    )
    parser.add_argument("--clip-ref", default=None)
    parser.add_argument("--dataset-yaml", default=None)
    parser.add_argument("--detector-model-id", type=int, default=None)
    parser.add_argument("--detector-name", default="yolov8s")
    parser.add_argument("--detector-version", default=None)
    parser.add_argument(
        "--weight-variant",
        choices=["auto", "pretrained", "finetuned"],
        default="auto",
        help="Select COCO-pretrained, fine-tuned, or latest valid detector weights (`[REQ-018.1-04]`).",
    )
    parser.add_argument(
        "--weights-path",
        default=None,
        help="Optional relative .pt checkpoint override under repo_root.",
    )
    parser.add_argument(
        "--register-pretrained",
        action="store_true",
        help="Auto-register missing official COCO-pretrained yolov8n/s/m ModelVersion rows.",
    )
    parser.add_argument("--tracker-model-id", type=int, default=None)
    parser.add_argument("--tracker-name", default="bytetrack")
    parser.add_argument("--split-name", default=None)
    parser.add_argument("--clip-id", type=int, default=None)
    parser.add_argument("--training-job-id", type=int, default=None)
    parser.add_argument("--runtime-backend", default="pytorch")
    parser.add_argument("--config-hash", default=None)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--tracking-gt", default=None)
    parser.add_argument("--count-events-csv", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--anchor-mode", choices=["centroid", "bottom_center"], default=None)
    parser.add_argument("--hysteresis-px", type=float, default=None)
    parser.add_argument("--confirm-frames", type=int, default=None)
    parser.add_argument(
        "--synthetic-low-light-gamma",
        type=float,
        default=None,
        help="Optional gamma > 1.0 (e.g. 2.5) darkening bright frames before LAB-CLAHE (`[REQ-018.1-06]`).",
    )
    parser.add_argument(
        "--disable-clahe",
        action="store_true",
        help="Disable LAB-CLAHE during --auto-eval for low-light ablation comparisons.",
    )
    parser.add_argument(
        "--skip-t2",
        action="store_true",
        help="Skip Gate T2 image split sweep (useful for tracking/counting/FPS-only runs).",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=None,
        help="Override detector warmup frame count excluded from E4/T3 latency timing.",
    )
    parser.add_argument("--precision", type=float, default=None)
    parser.add_argument("--recall", type=float, default=None)
    parser.add_argument("--f1", type=float, default=None)
    parser.add_argument("--map50", type=float, default=None)
    parser.add_argument("--map50-95", type=float, default=None)
    parser.add_argument("--ap-small", type=float, default=None)
    parser.add_argument("--ap-medium", type=float, default=None)
    parser.add_argument("--ap-large", type=float, default=None)
    parser.add_argument("--mota", type=float, default=None)
    parser.add_argument("--mota-fp", type=int, default=None)
    parser.add_argument("--mota-fn", type=int, default=None)
    parser.add_argument(
        "--mota-gt",
        type=int,
        default=None,
        help="Total frame-level GT object observations (sum_t g_t) for CLEAR MOTA denominator (`[REQ-018.1-05]`).",
    )
    parser.add_argument("--id-switches", type=int, default=None)
    parser.add_argument("--gt-tracks", type=int, default=None)
    parser.add_argument("--idf1", type=float, default=None)
    parser.add_argument("--idtp", type=int, default=None)
    parser.add_argument("--idfp", type=int, default=None)
    parser.add_argument("--idfn", type=int, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--latency-ms", type=float, default=None)
    parser.add_argument("--p50-ms", type=float, default=None)
    parser.add_argument("--p95-ms", type=float, default=None)
    parser.add_argument("--p99-ms", type=float, default=None)
    parser.add_argument("--export-csv", default=None)
    parser.add_argument("--export-latex", default=None)
    parser.add_argument("--class-metric", action="append", default=[])
    parser.add_argument("--count-check", action="append", default=[])
    parser.add_argument("--auto-eval", action="store_true")
    parser.add_argument("--verify-manifest", action="store_true")
    parser.add_argument(
        "--thesis-evaluation",
        action="store_true",
        help="Require a frozen, verified v2 dataset with thesis_eval_ready=true.",
    )
    parser.add_argument(
        "--allow-legacy-v1",
        action="store_true",
        help="Explicitly allow integrity verification of a legacy v1 manifest (never thesis-ready).",
    )
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--native-fps", type=float, default=25.0)
    parser.add_argument("--database-url", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    eff_root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    if args.thesis_evaluation and not args.dataset_yaml and not args.auto_eval:
        raise ValueError("--thesis-evaluation requires --dataset-yaml or --auto-eval.")

    if args.weights_path:
        raw_wp = str(args.weights_path).strip().replace("\\", "/")
        if raw_wp.startswith("/") or ":" in raw_wp:
            raise ValueError(f"--weights-path must be a repo-relative path, got {args.weights_path!r}.")
        resolved_wp = (eff_root / raw_wp).resolve()
        if eff_root not in resolved_wp.parents and resolved_wp != eff_root:
            raise ValueError(
                f"--weights-path must stay inside repo_root ({eff_root}), got {args.weights_path!r}."
            )
        official_pt_names = {f"{sc}.pt" for sc in VALID_YOLO_SCALES}
        if args.auto_eval and resolved_wp.name not in official_pt_names and not resolved_wp.is_file():
            raise FileNotFoundError(
                f"Explicit --weights-path checkpoint not found: {args.weights_path} (resolved: {resolved_wp})."
            )

    class_metrics = [parse_class_metric_arg(item) for item in args.class_metric]
    count_checks = [parse_count_check_arg(item) for item in args.count_check]

    engine = build_engine(args.database_url)
    factory = build_session_factory(engine)
    try:
        with session_scope(factory) as session:
            repo = AnalyticsRepository(session)
            if args.detector_model_id is not None:
                det_row = repo.get_model_version(args.detector_model_id)
                if det_row is None:
                    raise ValueError(
                        f"Detector ModelVersion model_id={args.detector_model_id} not found in database."
                    )
            else:
                variant_filter = (
                    None if args.weight_variant == "auto" else str(args.weight_variant)
                )
                det_row = repo.find_latest_detector_by_name(
                    args.detector_name,
                    version=args.detector_version,
                    exclude_dry_run=True,
                    repo_root=(None if args.weights_path else (eff_root if args.auto_eval else None)),
                    weight_variant=variant_filter,
                )
                if (
                    det_row is None
                    and args.detector_name in VALID_YOLO_SCALES
                    and (args.register_pretrained or args.weight_variant == "pretrained")
                    and args.weight_variant != "finetuned"
                ):
                    det_row = repo.ensure_pretrained_detector_model(
                        args.detector_name,
                        weights_path=args.weights_path
                        or f"models/weights/{args.detector_name}.pt",
                    )
                if det_row is None:
                    raise ValueError(
                        f"Detector ModelVersion {args.detector_name!r} "
                        f"(variant={args.weight_variant}) not found in database or missing weights on disk. "
                        "Pass --register-pretrained for COCO baselines, --detector-model-id, or complete training first."
                    )

            if args.tracker_model_id is not None:
                trk_row = repo.get_model_version(args.tracker_model_id)
            else:
                trk_row = repo.find_latest_tracker_by_name(args.tracker_name)

            det_id = int(det_row.model_id)
            trk_id = int(trk_row.model_id) if trk_row is not None else None
            det_weights = (
                str(args.weights_path).strip()
                if args.weights_path
                else (det_row.weights_path or f"models/weights/{det_row.name}.pt")
            )
            det_scale = (
                det_row.name if det_row.name in VALID_YOLO_SCALES else "yolov8s"
            )

        recorded_run_id: int | None = None
        if args.auto_eval:
            from video_analytics.dataset.count_events import load_expected_counts_from_csv
            from video_analytics.detection import YOLODetector
            from video_analytics.detection.photometric import (
                PhotometricPreconditioner,
                validate_synthetic_low_light_gamma,
            )
            from video_analytics.evaluation.gate_runner import (
                GateEvaluationRunner,
                load_mot11_gt_sequence,
            )

            eff_gamma = validate_synthetic_low_light_gamma(args.synthetic_low_light_gamma)

            # Honor --dataset-yaml explicitly (`[REQ-018.1-04]`)
            dataset_yaml_rel: str | None = None
            if args.dataset_yaml:
                raw_yaml = Path(args.dataset_yaml)
                abs_yaml = (
                    raw_yaml.resolve()
                    if raw_yaml.is_absolute()
                    else (eff_root / raw_yaml).resolve()
                )
                if not abs_yaml.is_file():
                    raise FileNotFoundError(
                        f"Dataset YAML not found: {args.dataset_yaml} (resolved: {abs_yaml})"
                    )
                try:
                    dataset_yaml_rel = abs_yaml.relative_to(eff_root).as_posix()
                except ValueError as exc:
                    raise ValueError(
                        f"--dataset-yaml must reside inside repo_root ({eff_root}): {args.dataset_yaml}"
                    ) from exc

            # Fail fast on missing clip or required thesis GT inputs (`[REQ-018.1-04]`)
            if args.clip_ref:
                raw_clip = str(args.clip_ref).strip().replace("\\", "/")
                if raw_clip.startswith("/") or ":" in raw_clip:
                    raise ValueError(
                        f"--clip-ref must be a repo-relative path under {eff_root}, got {args.clip_ref!r}."
                    )
                clip_abs = (eff_root / raw_clip).resolve()
                if eff_root not in clip_abs.parents and clip_abs != eff_root:
                    raise ValueError(
                        f"--clip-ref must stay inside repo_root ({eff_root}), got {args.clip_ref!r}."
                    )
                if not clip_abs.is_file():
                    raise FileNotFoundError(
                        f"Evaluation clip not found: {args.clip_ref}. "
                        "Provide a valid repo-relative clip path under data/raw/."
                    )
            if args.thesis_evaluation:
                if args.experiment == "E2" and (not args.clip_ref or not args.tracking_gt):
                    raise ValueError(
                        "Thesis E2 tracking evaluation requires both --clip-ref and --tracking-gt (MOT 1.1 gt.txt)."
                    )
                if args.experiment == "E3" and (
                    not args.clip_ref or (not args.count_events_csv and not count_checks)
                ):
                    raise ValueError(
                        "Thesis E3 counting evaluation requires --clip-ref and --count-events-csv (or --count-check)."
                    )
                if args.experiment == "E4" and not args.clip_ref:
                    raise ValueError(
                        "Thesis E4 real-time evaluation requires --clip-ref."
                    )

            with session_scope(factory) as session:
                cam_row = AnalyticsRepository(session).get_first_active_camera()
                cam_id = int(cam_row.camera_id) if cam_row is not None else 1

            base_mcfg = load_model_config(eff_root / "configs" / "model.yaml")
            lc_cfg = load_lifecycle_config(eff_root / "configs" / "lifecycle.yaml")
            detector = YOLODetector(
                replace(base_mcfg, scale=det_scale, weights_path=det_weights, half=False),
                repo_root=eff_root,
            )
            def _resolve_input_sidecar(raw_path: str) -> Path:
                p = Path(raw_path)
                if p.is_absolute():
                    return p.resolve()
                repo_cand = (eff_root / p).resolve()
                if repo_cand.exists():
                    return repo_cand
                return p.resolve()

            expected_map: dict[tuple[int, str], int] = {}
            if args.count_events_csv:
                csv_p = _resolve_input_sidecar(args.count_events_csv)
                if not csv_p.is_file():
                    raise FileNotFoundError(
                        f"Count-events CSV not found: {args.count_events_csv}. "
                        "Provide a valid counts/*.csv sidecar file."
                    )
                expected_map.update(load_expected_counts_from_csv(csv_p))
            for cc in count_checks:
                expected_map[(cc.class_id, cc.direction)] = cc.manual_ground_truth_count

            seq_gt_tracks = (
                load_mot11_gt_sequence(_resolve_input_sidecar(args.tracking_gt))
                if args.tracking_gt
                else None
            )
            resolved_gpu = args.gpu or detect_host_hardware().gpu_name
            if args.disable_clahe:
                photometric = PhotometricPreconditioner(
                    enable_low_light_clahe=False,
                    clahe_luma_threshold=lc_cfg.photometric.clahe_luma_threshold,
                    clahe_clip_limit=lc_cfg.photometric.clahe_clip_limit,
                )
            else:
                photometric = PhotometricPreconditioner.from_config(lc_cfg.photometric)
            runner = GateEvaluationRunner(
                session_factory=factory,
                repo_root=eff_root,
                dataset_yaml_rel=dataset_yaml_rel,
                promotion_thresholds=lc_cfg.promotion_gates,
            )
            report = runner.run_all_gates(
                detector=detector,
                detector_model_id=det_id,
                tracker_model_id=trk_id,
                camera_id=cam_id,
                sequence_gt_tracks=seq_gt_tracks,
                expected_counts=expected_map or None,
                clip_ref=args.clip_ref,
                native_fps=args.native_fps,
                max_frames=args.max_frames,
                experiment_code=args.experiment,
                gpu_name=resolved_gpu,
                photometric=photometric,
                roi_polygon_norm=lc_cfg.photometric.roi_polygon_normalized,
                min_box_area_px=lc_cfg.photometric.min_box_area_px,
                max_aspect_ratio=lc_cfg.photometric.max_aspect_ratio,
                anchor_mode=args.anchor_mode,
                hysteresis_px=args.hysteresis_px,
                confirm_frames=args.confirm_frames,
                require_thesis_ready=bool(args.thesis_evaluation),
                allow_legacy_v1=bool(args.allow_legacy_v1),
                runtime_backend=args.runtime_backend,
                config_hash=args.config_hash,
                run_t2=(False if args.skip_t2 else None),
                warmup_frames=args.warmup_frames,
                synthetic_low_light_gamma=eff_gamma,
            )
            recorded_run_id = int(report["evaluation_run_id"])
            map50_val = report["gate_t2"]["overall"].get("map_50")
            mota_val = report["gate_t3"].get("mota")
            cnt_val = report["gate_t4"].get("counting_accuracy_pct")
            agg_cnt_val = report["gate_t4"].get("aggregate_counting_accuracy_pct")
            zero_fp_tot = int(report["gate_t4"].get("zero_gt_false_positive_total", 0))
            logger.info(
                "4-Gate Evaluation [%s] overall_passed=%s (run_id=%s, mAP50=%s, MOTA=%s, CountAcc=%s, AggCountAcc=%s, ZeroGT_FP=%d)",
                args.experiment,
                report["overall_passed"],
                recorded_run_id,
                f"{float(map50_val):.4f}" if map50_val is not None else "N/A",
                f"{float(mota_val):.2f}%" if mota_val is not None else "N/A",
                f"{float(cnt_val):.2f}%" if cnt_val is not None else "N/A",
                f"{float(agg_cnt_val):.2f}%" if agg_cnt_val is not None else "N/A",
                zero_fp_tot,
            )
        else:
            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                dataset_id: int | None = None
                if args.dataset_yaml:
                    ds = repo.get_or_create_dataset_by_yaml(str(args.dataset_yaml))
                    dataset_id = int(ds.dataset_id)
                    if ds.status == "frozen":
                        ds_yaml_abs = (eff_root / str(args.dataset_yaml)).resolve()
                        ds_dir = ds_yaml_abs.parent
                        if not ds.manifest_sha256:
                            raise ValueError(f"Frozen dataset_id={ds.dataset_id} has no manifest_sha256.")
                        verify_dataset_manifest(
                            ds_dir,
                            expected_sha256=str(ds.manifest_sha256),
                            repo_root=eff_root,
                            require_thesis_grade=bool(args.thesis_evaluation),
                            allow_legacy_v1=bool(args.allow_legacy_v1),
                        )
                    elif args.thesis_evaluation:
                        raise ValueError("Thesis evaluation requires a frozen dataset.")
                    elif args.verify_manifest:
                        ds_dir = (eff_root / str(args.dataset_yaml)).resolve().parent
                        verify_dataset_manifest(
                            ds_dir,
                            repo_root=eff_root,
                            allow_legacy_v1=bool(args.allow_legacy_v1),
                        )

                ev_run = record_evaluation_run(
                    session,
                    experiment_code=args.experiment,
                    detector_model_id=det_id,
                    tracker_model_id=trk_id,
                    clip_ref=args.clip_ref,
                    clip_id=args.clip_id,
                    dataset_id=dataset_id,
                    split_name=args.split_name,
                    training_job_id=args.training_job_id,
                    gpu_name=args.gpu,
                    precision=args.precision,
                    recall=args.recall,
                    f1_score=args.f1,
                    map_50=args.map50,
                    map_50_95=args.map50_95,
                    ap_small=args.ap_small,
                    ap_medium=args.ap_medium,
                    ap_large=args.ap_large,
                    mota=args.mota,
                    mota_fp=args.mota_fp,
                    mota_fn=args.mota_fn,
                    mota_gt=args.mota_gt,
                    id_switches=args.id_switches,
                    gt_tracks=args.gt_tracks,
                    idf1=args.idf1,
                    idtp=args.idtp,
                    idfp=args.idfp,
                    idfn=args.idfn,
                    avg_fps=args.fps,
                    latency_ms=args.latency_ms,
                    latency_p50_ms=args.p50_ms,
                    latency_p95_ms=args.p95_ms,
                    latency_p99_ms=args.p99_ms,
                    runtime_backend=args.runtime_backend,
                    config_hash=args.config_hash,
                    class_metrics=class_metrics,
                    count_checks=count_checks,
                )
                recorded_run_id = int(ev_run.run_id)
                logger.info(
                    "Recorded %s EvaluationRun run_id=%d (MOTA=%s, IDF1=%s, IDSW_rate=%s, FPS=%s)",
                    ev_run.experiment_code,
                    ev_run.run_id,
                    ev_run.mota,
                    ev_run.idf1,
                    ev_run.id_switch_rate,
                    ev_run.avg_fps,
                )

        if args.export_csv or args.export_latex:
            with session_scope(factory) as session:
                summary_rows = summarize_experiment_runs(session)
                if args.export_csv:
                    csv_path = Path(args.export_csv)
                    csv_path.parent.mkdir(parents=True, exist_ok=True)
                    csv_path.write_text(export_experiments_csv(summary_rows), encoding="utf-8")
                if args.export_latex:
                    write_latex_export_bundle(
                        session,
                        Path(args.export_latex),
                        summary_rows,
                        preferred_run_id=recorded_run_id,
                    )
        return 0
    finally:
        engine.dispose()


__all__ = [
    "ClassMetricInput",
    "CountCheckInput",
    "REPO_ROOT",
    "VALID_EXPERIMENTS",
    "build_arg_parser",
    "main",
    "parse_class_metric_arg",
    "parse_count_check_arg",
    "record_evaluation_run",
    "resolve_class_id",
]
