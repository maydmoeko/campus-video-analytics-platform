"""Idempotent database seeder driven by configs/{model,tracking,counting_lines}.yaml.

Seeds the 3 RBAC roles (Admin, Operator, Viewer), the 6 COCO-aligned object_classes,
the default YOLOv8 FP32 detector, ByteTrack tracker, virtual/RTSP camera, and counting lines.

Usage:
    python scripts/seed_db.py --ensure-db
    python scripts/seed_db.py --create-tables --database-url sqlite:///data/campus_monitoring_system.db
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from video_analytics.storage.models import (  # noqa: E402
    Base,
    Camera,
    CountingLine,
    ModelVersion,
    ObjectClass,
    Role,
)
from video_analytics.storage.repository import DEFAULT_CLASS_ORDER  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    ensure_database_exists,
    session_scope,
)

DEFAULT_ROLES: tuple[tuple[str, str], ...] = (
    ("Admin", "Full access to pipeline, models, cameras, and user administration"),
    ("Operator", "Operate live streams, counting lines, and analytics exports"),
    ("Viewer", "Read-only access to live counters and historical traffic reports"),
)


@dataclass(frozen=True)
class SeedResult:
    """Summary of seeded or updated operational and RBAC rows."""

    camera_id: int
    camera_name: str
    detector_model_id: int
    detector_name: str
    tracker_model_id: int
    tracker_name: str
    line_ids: tuple[int, ...]
    line_names: tuple[str, ...]
    role_names: tuple[str, ...] = ("Admin", "Operator", "Viewer")


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _upsert_roles(session: Session) -> tuple[str, ...]:
    names: list[str] = []
    for role_name, description in DEFAULT_ROLES:
        existing = session.scalar(select(Role).where(Role.role_name == role_name))
        if existing is None:
            session.add(Role(role_name=role_name, description=description))
        elif existing.description != description:
            existing.description = description
        names.append(role_name)
    session.flush()
    return tuple(names)


def _upsert_object_classes(session: Session) -> None:
    for class_id, class_name in DEFAULT_CLASS_ORDER:
        existing = session.get(ObjectClass, class_id)
        if existing is None:
            session.add(ObjectClass(class_id=class_id, class_name=class_name))
        elif existing.class_name != class_name:
            existing.class_name = class_name
    session.flush()


def _upsert_model_version(
    session: Session,
    *,
    name: str,
    version: str,
    kind: str,
    framework: str,
    weights_path: str | None,
    config: dict,
) -> ModelVersion:
    stmt = select(ModelVersion).where(
        ModelVersion.name == name,
        ModelVersion.version == version,
    )
    row = session.scalar(stmt)
    if row is None:
        row = ModelVersion(
            name=name,
            version=version,
            kind=kind,
            framework=framework,
            weights_path=weights_path,
            config=config,
        )
        session.add(row)
    else:
        row.kind = kind
        row.framework = framework
        row.weights_path = weights_path
        row.config = config
    session.flush()
    return row


def seed_seminar2_defaults(
    session: Session,
    *,
    model_config_path: Path | None = None,
    tracking_config_path: Path | None = None,
    counting_lines_config_path: Path | None = None,
) -> SeedResult:
    """Seed or update RBAC roles, classes, detector, tracker, camera, and counting lines."""
    model_cfg = _load_yaml(model_config_path or (REPO_ROOT / "configs" / "model.yaml")).get(
        "model", {}
    )
    tracker_cfg = _load_yaml(
        tracking_config_path or (REPO_ROOT / "configs" / "tracking.yaml")
    ).get("tracker", {})
    cameras_cfg = _load_yaml(
        counting_lines_config_path or (REPO_ROOT / "configs" / "counting_lines.yaml")
    ).get("cameras", {})

    if not cameras_cfg:
        raise ValueError("No cameras defined in counting_lines.yaml")

    role_names = _upsert_roles(session)
    _upsert_object_classes(session)

    # Pascal GTX 1080 safety guard: FP16 must remain disabled (half=False)
    half_flag = bool(model_cfg.get("half", False))
    if half_flag:
        raise ValueError("GTX 1080 Pascal requires FP32 (half=False in model.yaml)")

    det_name = str(model_cfg.get("scale", "yolov8s"))
    det_weights = str(model_cfg.get("weights_path", f"models/weights/{det_name}.pt"))
    det_row = _upsert_model_version(
        session,
        name=det_name,
        version=str(model_cfg.get("version", "8.1-fp32")),
        kind="detector",
        framework="ultralytics",
        weights_path=det_weights,
        config={
            "imgsz": int(model_cfg.get("imgsz", 640)),
            "conf_threshold": float(model_cfg.get("conf_threshold", 0.25)),
            "iou_threshold": float(model_cfg.get("iou_threshold", 0.45)),
            "device": str(model_cfg.get("device", "cuda:0")),
            "half": False,
        },
    )

    trk_name = str(tracker_cfg.get("tracker_type", "bytetrack"))
    trk_row = _upsert_model_version(
        session,
        name=trk_name,
        version=str(tracker_cfg.get("version", "1.0")),
        kind="tracker",
        framework="bytetrack",
        weights_path=None,
        config={
            k: v
            for k, v in tracker_cfg.items()
            if k not in {"tracker_type", "version"}
        },
    )

    primary_cam: Camera | None = None
    seeded_line_ids: list[int] = []
    seeded_line_names: list[str] = []

    for cam_name, cam_data in cameras_cfg.items():
        lines_data = cam_data.get("lines") or []
        first_line = lines_data[0] if lines_data else {}
        res_w = first_line.get("frame_width")
        res_h = first_line.get("frame_height")

        cam_row = session.scalar(
            select(Camera).where(Camera.name == cam_name, Camera.not_deleted())
        )
        if cam_row is None:
            cam_row = Camera(
                name=cam_name,
                location=cam_data.get("location"),
                source_type=str(cam_data.get("source_type", "file")),
                rtsp_url=cam_data.get("rtsp_url"),
                resolution_width=int(res_w) if res_w else None,
                resolution_height=int(res_h) if res_h else None,
                status="active",
            )
            session.add(cam_row)
            session.flush()
        else:
            cam_row.location = cam_data.get("location")
            cam_row.source_type = str(cam_data.get("source_type", "file"))
            if res_w:
                cam_row.resolution_width = int(res_w)
            if res_h:
                cam_row.resolution_height = int(res_h)
            session.flush()

        if primary_cam is None:
            primary_cam = cam_row

        for line_cfg in lines_data:
            line_name = str(line_cfg["name"])
            coords = line_cfg.get("coordinates") or line_cfg.get("endpoints")
            if not coords or len(coords) != 2:
                raise ValueError(
                    f"Counting line {line_name!r} must define exactly 2 coordinate points"
                )

            line_row = session.scalar(
                select(CountingLine).where(
                    CountingLine.camera_id == cam_row.camera_id,
                    CountingLine.name == line_name,
                    CountingLine.deactivated_at.is_(None),
                )
            )
            if line_row is None:
                line_row = CountingLine(
                    camera_id=cam_row.camera_id,
                    name=line_name,
                    coordinates=coords,
                    frame_width=int(line_cfg["frame_width"]),
                    frame_height=int(line_cfg["frame_height"]),
                    in_direction=str(line_cfg["in_direction"]),
                )
                session.add(line_row)
            else:
                line_row.coordinates = coords
                line_row.frame_width = int(line_cfg["frame_width"])
                line_row.frame_height = int(line_cfg["frame_height"])
                line_row.in_direction = str(line_cfg["in_direction"])
            session.flush()

            if cam_row.camera_id == primary_cam.camera_id:
                seeded_line_ids.append(line_row.line_id)
                seeded_line_names.append(line_row.name)

    assert primary_cam is not None
    return SeedResult(
        camera_id=primary_cam.camera_id,
        camera_name=primary_cam.name,
        detector_model_id=det_row.model_id,
        detector_name=det_row.name,
        tracker_model_id=trk_row.model_id,
        tracker_name=trk_row.name,
        line_ids=tuple(seeded_line_ids),
        line_names=tuple(seeded_line_names),
        role_names=role_names,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed default RBAC roles, camera, models, and counting lines."
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Optional database URL override (defaults to DATABASE_URL env or configs/db.yaml).",
    )
    parser.add_argument(
        "--ensure-db",
        action="store_true",
        help="Create the PostgreSQL target database first if it does not exist yet.",
    )
    parser.add_argument(
        "--create-tables",
        action="store_true",
        help="Run Base.metadata.create_all() before seeding (convenient for local SQLite dev).",
    )
    args = parser.parse_args(argv)

    if args.ensure_db:
        created = ensure_database_exists(args.database_url)
        if created:
            print("Created PostgreSQL target database.")

    engine = build_engine(args.database_url)
    try:
        if args.create_tables:
            Base.metadata.create_all(engine)

        factory = build_session_factory(engine)
        with session_scope(factory) as session:
            result = seed_seminar2_defaults(session)
            print(
                f"Seeded defaults: roles={list(result.role_names)}, "
                f"camera={result.camera_name} (id={result.camera_id}), "
                f"detector={result.detector_name} (id={result.detector_model_id}), "
                f"tracker={result.tracker_name} (id={result.tracker_model_id}), "
                f"lines={list(result.line_names)}"
            )
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
