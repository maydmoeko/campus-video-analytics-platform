"""YOLOv8n/s/m FP32 fine-tuning trainer for Campus6 (`[REQ-CVA-09]`, Slide 28 E1).

Enforces NVIDIA GeForce GTX 1080 (Pascal GP104, 8 GB) hardware invariants:
  * `amp=False` and `half=False` (Pascal lacks Tensor Cores; FP16 runs at 1/64 FP32 speed)
  * Relative paths for `data.yaml` and saved `weights_path` in `model_versions`
  * `--dry-run` validation & DB registration without requiring GPU / CUDA wheels

Usage:
    python scripts/train.py --scale yolov8s --epochs 50 --dry-run
    python scripts/train.py --scale yolov8s --epochs 50 --batch 8 --device cuda:0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from video_analytics.common.config import (  # noqa: E402
    ConfigValidationError,
    load_model_config,
)
from video_analytics.common.hardware import detect_host_hardware  # noqa: E402
from video_analytics.common.logging import configure_logging, get_logger  # noqa: E402
from video_analytics.common.process_lock import acquire_gpu_training_lock  # noqa: E402
from video_analytics.storage.models import (  # noqa: E402
    Dataset,
    ModelVersion,
    TrainingJob,
    utcnow,
)
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)

logger = get_logger("scripts.train")

SUPPORTED_SCALES = frozenset({"yolov8n", "yolov8s", "yolov8m"})
_SHORT_TO_YOLO_SCALE = {
    "n": "yolov8n",
    "s": "yolov8s",
    "m": "yolov8m",
    "yolov8n": "yolov8n",
    "yolov8s": "yolov8s",
    "yolov8m": "yolov8m",
}


def _to_repo_relative(path_val: str | Path, *, repo_root: Path) -> str:
    raw = str(path_val).strip().replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    if raw and not raw.startswith("/") and ":" not in raw:
        return raw
    resolved = Path(path_val).resolve()
    try:
        return resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError as exc:
        raise ConfigValidationError(
            f"Path must reside inside repository root for portable DB storage: {path_val}"
        ) from exc


def build_train_kwargs(
    *,
    scale: str = "yolov8s",
    data_yaml: str | Path = "data/datasets/campus6/data.yaml",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 8,
    seed: int = 42,
    rect: bool = True,
    device: str = "cuda:0",
    project: str = "models/runs",
    name: str | None = None,
    profile: str | None = None,
    hsv_h: float | None = None,
    hsv_s: float | None = None,
    hsv_v: float | None = None,
    erasing: float | None = None,
    mosaic: float | None = None,
    fliplr: float | None = None,
    amp: bool = False,
    half: bool = False,
    allow_tensor_core_amp: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and construct Ultralytics `YOLO.train(...)` keyword arguments.

    Enforces FP32 (`amp=False`, `half=False`) on Pascal GTX 1080 / CPU hosts while
    unlocking Tensor-Core `amp=True` when `allow_tensor_core_amp=True` on CC >= 7.0 GPUs.
    """
    if (amp is not False or half is not False) and not allow_tensor_core_amp:
        raise ConfigValidationError(
            "GTX 1080 Pascal GP104 requires FP32 training (amp=False and half=False)."
        )
    if scale not in SUPPORTED_SCALES:
        raise ConfigValidationError(
            f"Unsupported YOLOv8 scale {scale!r}; expected one of {sorted(SUPPORTED_SCALES)}."
        )
    if epochs <= 0:
        raise ConfigValidationError(f"epochs must be > 0, got {epochs}")
    if imgsz < 320:
        raise ConfigValidationError(f"imgsz must be >= 320, got {imgsz}")
    if batch <= 0:
        raise ConfigValidationError(f"batch must be > 0, got {batch}")
    if profile is not None and profile not in {"standard", "campus_lighting", "all_weather"}:
        raise ConfigValidationError(
            f"Unsupported training profile {profile!r}; expected 'standard', 'campus_lighting', or 'all_weather'."
        )

    root = repo_root or REPO_ROOT
    rel_yaml = _to_repo_relative(data_yaml, repo_root=root)
    yaml_file = root / rel_yaml
    if not yaml_file.is_file():
        raise ConfigValidationError(f"Dataset YAML not found: {yaml_file}")

    run_name = name or f"{scale}_campus6_{'amp' if amp else 'fp32'}"
    out: dict[str, Any] = {
        "data": str(yaml_file),
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "seed": int(seed),
        "rect": bool(rect),
        "device": str(device),
        "amp": bool(amp),
        "half": bool(half),
        "project": str(root / project),
        "name": run_name,
        "exist_ok": True,
    }
    if profile == "campus_lighting":
        out.update(
            {
                "hsv_h": 0.015,
                "hsv_s": 0.65,
                "hsv_v": 0.45,
                "erasing": 0.25,
                "mosaic": 1.0,
                "fliplr": 0.5,
            }
        )
    elif profile == "all_weather":
        out.update(
            {
                "hsv_h": 0.02,
                "hsv_s": 0.75,
                "hsv_v": 0.55,
                "erasing": 0.35,
                "mosaic": 1.0,
                "fliplr": 0.5,
            }
        )
    for aug_key, aug_val in (
        ("hsv_h", hsv_h),
        ("hsv_s", hsv_s),
        ("hsv_v", hsv_v),
        ("erasing", erasing),
        ("mosaic", mosaic),
        ("fliplr", fliplr),
    ):
        if aug_val is not None:
            out[aug_key] = float(aug_val)
    return out


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file_if_exists(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_git_commit(repo_root: Path) -> str:
    """Return short Git HEAD hash or `unknown` if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return out.decode("utf-8", errors="ignore").strip() or "unknown"
    except Exception:
        return "unknown"


def compute_training_config_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return _sha256_bytes(encoded)


def _write_dry_run_results_csv(csv_path: Path, epochs: int) -> None:
    lines = ["epoch,train/box_loss,metrics/mAP50(B),metrics/mAP50-95(B)"]
    for ep in range(1, max(1, int(epochs)) + 1):
        loss = max(0.05, 1.2 - 0.15 * ep)
        map50 = min(0.95, 0.35 + 0.08 * ep)
        map50_95 = min(0.75, 0.20 + 0.05 * ep)
        lines.append(f"{ep},{loss:.4f},{map50:.4f},{map50_95:.4f}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def register_trained_model(
    *,
    database_url: str | None,
    scale: str,
    version: str,
    weights_path: str,
    train_meta: dict[str, Any],
    dataset_id: int | None = None,
    training_job_id: int | None = None,
    parent_model_id: int | None = None,
    weights_sha256: str | None = None,
    create_new_version: bool = False,
) -> int:
    """Register trained ModelVersion row (`candidate` when linked to a TrainingJob)."""
    engine = build_engine(database_url)
    factory = build_session_factory(engine)
    try:
        with session_scope(factory) as session:
            row = None
            if not create_new_version:
                row = session.scalar(
                    select(ModelVersion).where(
                        ModelVersion.name == scale,
                        ModelVersion.version == version,
                    )
                )
            if row is None:
                row = ModelVersion(
                    name=scale,
                    version=version,
                    kind="detector",
                    framework="ultralytics",
                    weights_path=weights_path,
                    config=train_meta,
                    training_job_id=training_job_id,
                    dataset_id=dataset_id,
                    parent_model_id=parent_model_id,
                    weights_sha256=weights_sha256,
                    status="candidate" if training_job_id is not None else "pretrained",
                )
                session.add(row)
            else:
                row.kind = "detector"
                row.framework = "ultralytics"
                row.weights_path = weights_path
                row.config = train_meta
                if training_job_id is not None:
                    row.training_job_id = training_job_id
                if dataset_id is not None:
                    row.dataset_id = dataset_id
                if weights_sha256 is not None:
                    row.weights_sha256 = weights_sha256
            session.flush()
            return int(row.model_id)
    finally:
        engine.dispose()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8n/s/m on Campus6 in FP32 (amp=False for GTX 1080)."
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
        default="data/datasets/campus6/data.yaml",
        help="Relative path to Campus6 data.yaml.",
    )
    parser.add_argument("--dataset-id", type=int, default=None, help="Frozen Dataset ID in DB.")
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
        help="Validate FP32 training plan and register ModelVersion without invoking GPU training.",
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
    device = host_hw.recommended_device if str(raw_device).strip().lower() == "auto" else str(raw_device)
    rel_data_yaml = _to_repo_relative(args.data_yaml, repo_root=eff_root)

    resolved_dataset_id: int | None = args.dataset_id
    manifest_sha256: str | None = None
    job_base_model_id: int | None = None
    rel_run_dir = _to_repo_relative(args.run_dir, repo_root=eff_root) if args.run_dir else None

    if resolved_dataset_id is not None or args.job_id is not None:
        engine = build_engine(args.database_url)
        factory = build_session_factory(engine)
        try:
            with session_scope(factory) as session:
                if args.job_id is not None:
                    job_row = session.get(TrainingJob, int(args.job_id))
                    if job_row is None:
                        raise ValueError(f"job_id={args.job_id} not found")
                    resolved_dataset_id = int(job_row.dataset_id)
                    job_base_model_id = job_row.base_model_id
                    if rel_run_dir is None:
                        rel_run_dir = job_row.run_dir
                    if scale is None:
                        scale = _SHORT_TO_YOLO_SCALE.get(str(job_row.scale).lower(), base_cfg.scale)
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
                    ds_row = session.get(Dataset, int(resolved_dataset_id))
                    if ds_row is None or ds_row.deleted_at is not None:
                        raise ValueError(f"dataset_id={resolved_dataset_id} not found")
                    if ds_row.status != "frozen":
                        raise ValueError(
                            f"dataset_id={resolved_dataset_id} must be 'frozen' before training, got {ds_row.status!r}"
                        )
                    rel_data_yaml = ds_row.data_yaml_path
                    manifest_sha256 = ds_row.manifest_sha256
        finally:
            engine.dispose()

    scale = scale or base_cfg.scale
    epochs = int(epochs) if epochs is not None else 50
    imgsz = int(imgsz) if imgsz is not None else int(base_cfg.imgsz)
    batch = int(batch) if batch is not None else (host_hw.recommended_batch_size if host_hw.has_cuda else 8)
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
    name_arg = "train" if rel_run_dir is not None else f"{scale}_campus6_{'amp' if eff_amp else 'fp32'}"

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
                from ultralytics import YOLO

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
                dst_weights.write_bytes(f"DRY_RUN_FP32_{scale}_{config_hash}\n".encode("utf-8"))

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
                            jr = session.get(TrainingJob, int(args.job_id))
                            if jr is not None:
                                jr.status = "completed"
                                jr.results_csv_path = rel_results_csv
                                jr.finished_at = utcnow()
                                jr.config_hash = config_hash
                    finally:
                        engine.dispose()
                logger.info(
                    "Registered detector ModelVersion id=%d (%s %s, FP32 amp=False, dry_run=%s)",
                    model_id,
                    scale,
                    version_tag,
                    args.dry_run,
                )
        return 0
    except Exception as exc:
        if args.job_id is not None:
            engine = build_engine(args.database_url)
            factory = build_session_factory(engine)
            try:
                with session_scope(factory) as session:
                    jr = session.get(TrainingJob, int(args.job_id))
                    if jr is not None and jr.status == "running":
                        jr.status = "failed"
                        jr.error_message = str(exc)
                        jr.finished_at = utcnow()
            finally:
                engine.dispose()
        raise


if __name__ == "__main__":
    raise SystemExit(main())

