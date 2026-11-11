"""Offline / RTSP video analytics pipeline CLI runner (`[REQ-CVA-09]`).

Executes `OpenCVVideoSource -> PipelineOrchestrator -> PostgreSQL/SQLite` with optional
HUD-annotated `.mp4` video export.

Usage:
    python scripts/run_pipeline.py --video data/raw/video_records/2022-05-17_pm/clip.mp4
    python scripts/run_pipeline.py --video data/raw/video_records/2022-05-17_pm/clip.mp4 --output-video data/interim/out.mp4
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
from sqlalchemy import select

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from seed_db import seed_seminar2_defaults  # noqa: E402
from video_analytics.capture.video_source import OpenCVVideoSource  # noqa: E402
from video_analytics.common.config import load_model_config  # noqa: E402
from video_analytics.common.logging import configure_logging, get_logger  # noqa: E402
from video_analytics.detection.yolo_detector import DetectorProtocol  # noqa: E402
from video_analytics.pipeline.orchestrator import (  # noqa: E402
    FrameProcessResult,
    PipelineOrchestrator,
)
from video_analytics.storage.models import Base, ModelVersion  # noqa: E402
from video_analytics.storage.repository import AnalyticsRepository  # noqa: E402
from video_analytics.storage.session import (  # noqa: E402
    build_engine,
    build_session_factory,
    session_scope,
)

logger = get_logger("scripts.run_pipeline")

_YANGON_TZ = timezone(timedelta(hours=6, minutes=30))
_VLC_TS_RE = re.compile(
    r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})-(?P<H>\d{2})h(?P<M>\d{2})m(?P<S>\d{2})s"
)


def parse_recorded_timestamp(
    source_str: str, explicit_iso: str | None = None
) -> datetime:
    """Resolve UTC recording start timestamp from explicit ISO-8601 or VLC filename."""
    if explicit_iso:
        dt = datetime.fromisoformat(explicit_iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    match = _VLC_TS_RE.search(Path(source_str).name)
    if match:
        local_dt = datetime(
            int(match.group("y")),
            int(match.group("m")),
            int(match.group("d")),
            int(match.group("H")),
            int(match.group("M")),
            int(match.group("S")),
            tzinfo=_YANGON_TZ,
        )
        return local_dt.astimezone(timezone.utc)

    return datetime.now(timezone.utc)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Campus Video Analytics Pipeline on a video clip or RTSP stream."
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to recorded .mp4 file or rtsp:// stream URI.",
    )
    parser.add_argument(
        "--camera",
        default="gate_a_cam_01",
        help="Active camera name in database (default: gate_a_cam_01).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on processed frames for smoke tests.",
    )
    parser.add_argument(
        "--output-video",
        default=None,
        help="Optional output .mp4 path for HUD-annotated video.",
    )
    parser.add_argument(
        "--recorded-start-at",
        default=None,
        help="Optional ISO-8601 start timestamp (defaults to VLC filename or current UTC).",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Optional SQLAlchemy database URL override.",
    )
    parser.add_argument(
        "--create-tables",
        action="store_true",
        help="Create ORM tables before running (useful for fresh SQLite DBs).",
    )
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Run idempotent seed_seminar2_defaults before starting pipeline.",
    )
    parser.add_argument(
        "--no-jpeg",
        action="store_true",
        help="Skip per-frame MJPEG buffer encoding when running headless CLI jobs.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    detector_override: DetectorProtocol | None = None,
) -> int:
    configure_logging()
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)

    engine = build_engine(args.database_url)
    if args.create_tables:
        Base.metadata.create_all(engine)
    session_factory = build_session_factory(engine)

    try:
        with session_scope(session_factory) as session:
            if args.seed:
                seed_seminar2_defaults(
                    session,
                    model_config_path=REPO_ROOT / "configs" / "model.yaml",
                    tracking_config_path=REPO_ROOT / "configs" / "tracking.yaml",
                    counting_lines_config_path=REPO_ROOT / "configs" / "counting_lines.yaml",
                )

            repo = AnalyticsRepository(session)
            cam = repo.get_active_camera_by_name(args.camera)
            if cam is None:
                raise ValueError(
                    f"Active camera {args.camera!r} not found. Run scripts/seed_db.py or pass --seed."
                )

            model_cfg = load_model_config(REPO_ROOT / "configs" / "model.yaml")
            det_row = session.scalar(
                select(ModelVersion)
                .where(
                    ModelVersion.kind == "detector",
                    ModelVersion.name == model_cfg.scale,
                )
                .order_by(ModelVersion.model_id.desc())
            ) or session.scalar(
                select(ModelVersion)
                .where(ModelVersion.kind == "detector")
                .order_by(ModelVersion.model_id.desc())
            )
            if det_row is None:
                raise ValueError("No detector ModelVersion found in database.")

            trk_row = session.scalar(
                select(ModelVersion)
                .where(ModelVersion.kind == "tracker")
                .order_by(ModelVersion.model_id.desc())
            )
            camera_id = int(cam.camera_id)
            det_model_id = int(det_row.model_id)
            trk_model_id = int(trk_row.model_id) if trk_row is not None else None

        orchestrator = PipelineOrchestrator(
            session_factory=session_factory,
            camera_id=camera_id,
            detector_model_id=det_model_id,
            tracker_model_id=trk_model_id,
            detector=detector_override,
            encode_jpeg=not args.no_jpeg,
            repo_root=REPO_ROOT,
        )

        recorded_utc = parse_recorded_timestamp(args.video, args.recorded_start_at)
        writer: cv2.VideoWriter | None = None

        with OpenCVVideoSource(args.video, max_frames=args.max_frames) as src:

            def _handle_frame(res: FrameProcessResult) -> None:
                nonlocal writer
                if args.output_video:
                    if writer is None:
                        out_p = Path(args.output_video)
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        fh, fw = res.annotated_frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(out_p), fourcc, src.fps, (fw, fh))
                    writer.write(res.annotated_frame)

            try:
                snapshot = orchestrator.run_source(
                    src,
                    source_uri=args.video,
                    recorded_start_at=recorded_utc,
                    params={
                        "scale": model_cfg.scale,
                        "imgsz": model_cfg.imgsz,
                        "conf_threshold": model_cfg.conf_threshold,
                        "iou_threshold": model_cfg.iou_threshold,
                        "half": False,
                    },
                    on_frame=_handle_frame,
                )
            finally:
                if writer is not None:
                    writer.release()

        logger.info(
            "Pipeline run_id=%s finished (%s): IN=%d OUT=%d INSIDE=%d FPS=%.2f",
            snapshot.run_id,
            snapshot.status,
            snapshot.total_in,
            snapshot.total_out,
            snapshot.active_inside,
            snapshot.fps,
        )
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())

