"""Offline / RTSP video analytics pipeline CLI runner (`cva pipeline`, `[REQ-011-03]`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2

from video_analytics.capture.timestamps import parse_recorded_timestamp
from video_analytics.capture.video_source import OpenCVVideoSource
from video_analytics.common.config import load_model_config
from video_analytics.common.logging import configure_logging, get_logger
from video_analytics.common.paths import get_repo_root
from video_analytics.detection.yolo_detector import DetectorProtocol
from video_analytics.pipeline.orchestrator import (
    FrameProcessResult,
    PipelineOrchestrator,
)
from video_analytics.storage.repositories import AnalyticsRepository
from video_analytics.storage.seeding import seed_seminar2_defaults
from video_analytics.storage.session import (
    build_engine,
    build_session_factory,
    ensure_sqlite_schema_and_views,
    session_scope,
)

REPO_ROOT = get_repo_root()
logger = get_logger("pipeline.runner")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cva pipeline",
        description="Run Campus Video Analytics Pipeline on a video clip or RTSP stream.",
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
        help="Create ORM tables and views before running (useful for fresh SQLite DBs).",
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
        ensure_sqlite_schema_and_views(engine)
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
                    f"Active camera {args.camera!r} not found. Run `cva seed` or pass --seed."
                )

            model_cfg = load_model_config(REPO_ROOT / "configs" / "model.yaml")
            det_row = repo.find_latest_detector_by_name(
                model_cfg.scale
            ) or repo.get_latest_model_by_kind("detector")
            if det_row is None:
                raise ValueError("No detector ModelVersion found in database.")

            trk_row = repo.get_latest_model_by_kind("tracker")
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


__all__ = ["REPO_ROOT", "build_arg_parser", "main", "parse_recorded_timestamp"]
