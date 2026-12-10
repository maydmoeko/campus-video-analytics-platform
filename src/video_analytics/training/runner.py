"""YOLOv8n/s/m FP32/AMP fine-tuning trainer CLI runner (`cva train`, `[REQ-011-03]`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import shutil

import yaml

from video_analytics.common.config import ConfigValidationError, load_model_config
from video_analytics.common.hardware import detect_host_hardware
from video_analytics.common.logging import configure_logging, get_logger
from video_analytics.common.paths import ProjectPaths, get_repo_root
from video_analytics.common.process_lock import acquire_gpu_training_lock
from video_analytics.dataset.curation import verify_dataset_manifest
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    session_scope,
)
from video_analytics.training import (
    SHORT_TO_YOLO_SCALE as _SHORT_TO_YOLO_SCALE,
    SUPPORTED_SCALES,
    build_train_kwargs,
    compute_training_config_hash,
    register_trained_model,
    resolve_git_commit,
    sha256_file_if_exists as _sha256_file_if_exists,
    to_repo_relative as _to_repo_relative,
    write_dry_run_results_csv as _write_dry_run_results_csv,
)

REPO_ROOT = get_repo_root()
logger = get_logger("training.runner")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cva train",
        description="Fine-tune YOLOv8n/s/m on Campus6 in FP32 (amp=False on Pascal GTX 1080).",
    )
    parser.add_argument(
        "--scale",
        choices=sorted(SUPPORTED_SCALES),
        default=None,
        help="YOLOv8 model scale (yolov8n, yolov8s, yolov8m).",
    )
    parser.add_argument(
        "--version",
        default="8.1-campus6-fp32",
        help="Version tag recorded in model_versions.",
    )
    parser.add_argument(
        "--data-yaml",
        default=None,
        help="Relative path to active dataset data.yaml (defaults to CVA_DATASET_YAML).",
    )
    parser.add_argument("--dataset-id", type=int, default=None, help="Frozen Dataset ID in DB.")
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
    parser.add_argument("--job-id", type=int, default=None, help="TrainingJob ID in DB.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--rect",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use rectangular training batches preserving CCTV aspect ratio.",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Isolated relative training run directory (e.g. models/training/job_1).",
    )
    parser.add_argument("--git-commit", default=None)
    parser.add_argument(
        "--profile",
        choices=["standard", "campus_lighting", "all_weather"],
        default="campus_lighting",
        help="Photometric training augmentation preset (default: campus_lighting).",
    )
    parser.add_argument(
        "--precision",
        choices=["auto", "fp32", "amp"],
        default="auto",
        help="Precision policy: auto uses FP16/AMP on Tensor-Core GPUs (CC>=7.0) and FP32 on Pascal/CPU.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--weights-out",
        default=None,
        help="Relative destination path for exported best weights.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate training plan and register ModelVersion without invoking GPU training.",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Optional SQLAlchemy database URL override.",
    )
    parser.add_argument(
        "--no-register-db",
        action="store_true",
        help="Skip registering trained ModelVersion in database.",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Optional repository root override for isolated testing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    eff_root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT

    base_cfg = load_model_config(eff_root / "configs" / "model.yaml")
    host_hw = detect_host_hardware()
    scale = args.scale
    epochs = args.epochs
    imgsz = args.imgsz
    batch = args.batch
    seed = args.seed
    rect = args.rect
    raw_device = args.device or base_cfg.device
    device = (
        host_hw.recommended_device
        if str(raw_device).strip().lower() == "auto"
        else str(raw_device)
    )
    rel_data_yaml = _to_repo_relative(
        args.data_yaml or ProjectPaths(eff_root).dataset_yaml_rel,
        repo_root=eff_root,
    )

    resolved_dataset_id: int | None = args.dataset_id
    manifest_sha256: str | None = None
    job_base_model_id: int | None = None
    rel_run_dir = _to_repo_relative(args.run_dir, repo_root=eff_root) if args.run_dir else None

    if args.thesis_evaluation and resolved_dataset_id is None and args.job_id is None:
        raise ValueError("--thesis-evaluation requires a frozen --dataset-id.")

    if resolved_dataset_id is not None or args.job_id is not None:
        engine = build_engine(args.database_url)
        factory = build_session_factory(engine)
        try:
            with session_scope(factory) as session:
                repo = AnalyticsRepository(session)
                if args.job_id is not None:
                    job_row = repo.get_training_job(int(args.job_id))
                    if job_row is None:
                        raise ValueError(f"job_id={args.job_id} not found")
                    resolved_dataset_id = int(job_row.dataset_id)
                    job_base_model_id = job_row.base_model_id
                    if rel_run_dir is None:
                        rel_run_dir = job_row.run_dir
                    if scale is None:
                        scale = _SHORT_TO_YOLO_SCALE.get(
                            str(job_row.scale).lower(), base_cfg.scale
                        )
                    if epochs is None:
                        epochs = int(job_row.epochs)
                    if imgsz is None:
                        imgsz = int(job_row.imgsz)
                    if batch is None:
                        batch = int(job_row.batch)
                    if seed is None:
                        seed = int(job_row.seed)
                    if rect is None:
                        rect = bool(job_row.rect)
                if resolved_dataset_id is not None:
                    ds_row = repo.get_active_dataset(int(resolved_dataset_id))
                    if ds_row is None:
                        raise ValueError(f"dataset_id={resolved_dataset_id} not found")
                    if ds_row.status != "frozen":
                        raise ValueError(
                            f"dataset_id={resolved_dataset_id} must be 'frozen' before training, got {ds_row.status!r}"
                        )
                    rel_data_yaml = ds_row.data_yaml_path
                    manifest_sha256 = ds_row.manifest_sha256
                    if not manifest_sha256:
                        raise ValueError(
                            f"Frozen dataset_id={resolved_dataset_id} has no manifest_sha256."
                        )
        finally:
            engine.dispose()

        if resolved_dataset_id is not None:
            ds_yaml_abs = (eff_root / rel_data_yaml).resolve()
            ds_dir = ds_yaml_abs.parent
            verify_dataset_manifest(
                ds_dir,
                expected_sha256=manifest_sha256,
                repo_root=eff_root,
                require_thesis_grade=bool(args.thesis_evaluation),
                allow_legacy_v1=bool(args.allow_legacy_v1),
            )

    scale = scale or base_cfg.scale
    epochs = int(epochs) if epochs is not None else 50
    imgsz = int(imgsz) if imgsz is not None else int(base_cfg.imgsz)
    batch = (
        int(batch)
        if batch is not None
        else (host_hw.recommended_batch_size if host_hw.has_cuda else 8)
    )
    seed = int(seed) if seed is not None else 42
    rect = True if rect is None else bool(rect)

    prec_mode = str(getattr(args, "precision", "auto") or "auto").strip().lower()
    if prec_mode == "amp":
        eff_amp = True
        allow_tc_amp = host_hw.supports_tensor_core_fp16
    elif prec_mode == "fp32":
        eff_amp = False
        allow_tc_amp = False
    else:
        eff_amp = host_hw.supports_tensor_core_fp16
        allow_tc_amp = host_hw.supports_tensor_core_fp16

    if rel_run_dir is None and args.job_id is not None:
        rel_run_dir = f"models/training/job_{int(args.job_id)}"

    if args.weights_out:
        rel_weights_out = _to_repo_relative(args.weights_out, repo_root=eff_root)
    elif rel_run_dir is not None:
        rel_weights_out = f"{rel_run_dir}/weights/best.pt"
    else:
        rel_weights_out = f"models/weights/{scale}_campus6.pt"

    git_commit = args.git_commit or resolve_git_commit(eff_root)
    project_arg = rel_run_dir if rel_run_dir is not None else "models/runs"
    name_arg = (
        "train"
        if rel_run_dir is not None
        else f"{scale}_campus6_{'amp' if eff_amp else 'fp32'}"
    )

    kwargs = build_train_kwargs(
        scale=scale,
        data_yaml=rel_data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        rect=rect,
        device=device,
        project=project_arg,
        name=name_arg,
        profile=args.profile,
        amp=eff_amp,
        half=False,
        allow_tensor_core_amp=allow_tc_amp,
        repo_root=eff_root,
    )

    config_hash = compute_training_config_hash(
        {
            "scale": scale,
            "data_yaml": rel_data_yaml,
            "manifest_sha256": manifest_sha256,
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "seed": seed,
            "rect": rect,
            "amp": eff_amp,
            "half": False,
            "profile": args.profile,
        }
    )

    run_root = (eff_root / rel_run_dir) if rel_run_dir is not None else None
    rel_results_csv: str | None = None
    gpu_lock_path = eff_root / "models" / "training" / ".gpu_train.lock"

    try:
        with acquire_gpu_training_lock(
            gpu_lock_path, metadata={"job_id": args.job_id, "scale": scale}
        ):
            if run_root is not None:
                run_root.mkdir(parents=True, exist_ok=True)
                (run_root / "resolved_train_config.yaml").write_text(
                    yaml.safe_dump(
                        {**kwargs, "config_hash": config_hash, "git_commit": git_commit},
                        sort_keys=False,
                    ),
                    encoding="utf-8",
                )

            if not args.dry_run:
                try:
                    from ultralytics import YOLO
                except ModuleNotFoundError as exc:
                    raise ModuleNotFoundError(
                        "Optional ML extra 'ultralytics' is not installed. "
                        "Install GPU/ML extras via `make install-ml` or `pip install -e '.[ml]'`."
                    ) from exc

                init_weights = eff_root / f"models/weights/{scale}.pt"
                start_ckpt = str(init_weights) if init_weights.is_file() else f"{scale}.pt"
                yolo_kwargs = {k: v for k, v in kwargs.items() if k != "half"}
                model = YOLO(start_ckpt)
                model.train(**yolo_kwargs)

                best_ckpt = Path(kwargs["project"]) / kwargs["name"] / "weights" / "best.pt"
                if best_ckpt.is_file():
                    dst = eff_root / rel_weights_out
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(best_ckpt, dst)

                trained_csv = Path(kwargs["project"]) / kwargs["name"] / "results.csv"
                if run_root is not None and trained_csv.is_file():
                    dst_csv = run_root / "results.csv"
                    if trained_csv.resolve() != dst_csv.resolve():
                        shutil.copy2(trained_csv, dst_csv)
                    rel_results_csv = f"{rel_run_dir}/results.csv"
            elif run_root is not None:
                csv_dst = run_root / "results.csv"
                _write_dry_run_results_csv(csv_dst, epochs)
                rel_results_csv = f"{rel_run_dir}/results.csv"
                dst_weights = eff_root / rel_weights_out
                dst_weights.parent.mkdir(parents=True, exist_ok=True)
                dst_weights.write_bytes(
                    f"DRY_RUN_FP32_{scale}_{config_hash}\n".encode("utf-8")
                )

            weights_sha256 = _sha256_file_if_exists(eff_root / rel_weights_out)

            train_meta = {
                "scale": scale,
                "data_yaml": rel_data_yaml,
                "manifest_sha256": manifest_sha256,
                "epochs": epochs,
                "imgsz": imgsz,
                "batch": batch,
                "seed": seed,
                "rect": rect,
                "device": str(device),
                "half": False,
                "amp": eff_amp,
                "dry_run": bool(args.dry_run),
                "git_commit": git_commit,
                "config_hash": config_hash,
                "weights_sha256": weights_sha256,
                "run_dir": rel_run_dir,
                "host_hardware": host_hw.to_dict(),
            }
            if run_root is not None:
                (run_root / "train_summary.json").write_text(
                    json.dumps(train_meta, indent=2), encoding="utf-8"
                )

            if not args.no_register_db:
                version_tag = (
                    f"job-{args.job_id}-{config_hash[:8]}"
                    if args.job_id is not None
                    else args.version
                )
                model_id = register_trained_model(
                    database_url=args.database_url,
                    scale=scale,
                    version=version_tag,
                    weights_path=rel_weights_out,
                    train_meta=train_meta,
                    dataset_id=resolved_dataset_id,
                    training_job_id=args.job_id,
                    parent_model_id=job_base_model_id,
                    weights_sha256=weights_sha256,
                    create_new_version=(args.job_id is not None),
                )
                if args.job_id is not None:
                    engine = build_engine(args.database_url)
                    factory = build_session_factory(engine)
                    try:
                        with session_scope(factory) as session:
                            AnalyticsRepository(session).complete_training_job(
                                int(args.job_id),
                                results_csv_path=rel_results_csv,
                                config_hash=config_hash,
                            )
                    finally:
                        engine.dispose()
                logger.info(
                    "Registered detector ModelVersion id=%d (%s %s, amp=%s, dry_run=%s)",
                    model_id,
                    scale,
                    version_tag,
                    eff_amp,
                    args.dry_run,
                )
        return 0
    except Exception as exc:
        if args.job_id is not None:
            engine = build_engine(args.database_url)
            factory = build_session_factory(engine)
            try:
                with session_scope(factory) as session:
                    AnalyticsRepository(session).fail_running_training_job(
                        int(args.job_id), str(exc)
                    )
            finally:
                engine.dispose()
        raise


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "ConfigValidationError",
    "REPO_ROOT",
    "SUPPORTED_SCALES",
    "build_arg_parser",
    "build_train_kwargs",
    "compute_training_config_hash",
    "main",
    "register_trained_model",
    "resolve_git_commit",
]
