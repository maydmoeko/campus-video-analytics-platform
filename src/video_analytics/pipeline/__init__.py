"""End-to-end video analytics pipeline orchestration package (`[REQ-CVA-09]`)."""

from video_analytics.pipeline.orchestrator import (
    FrameProcessResult,
    PipelineOrchestrator,
    PipelineSnapshot,
    RecentCrossing,
    counting_line_row_to_spec,
    draw_analytics_hud,
    normalize_source_uri,
)

__all__ = [
    "FrameProcessResult",
    "PipelineOrchestrator",
    "PipelineSnapshot",
    "RecentCrossing",
    "counting_line_row_to_spec",
    "draw_analytics_hud",
    "normalize_source_uri",
]

