"""Dataset curation, export remapping, and 6-point health profiling package (`SPEC-002`)."""

from video_analytics.dataset.curation import (
    MENUS_REFERENCE,
    THREE_CAUTIONS,
    assign_leakage_free_splits,
    build_class_id_remap,
    compute_dhash64,
    extract_session_group,
    find_cross_split_dhash_duplicates,
    infer_condition_tag,
    ingest_yolo_export,
    profile_dataset,
    record_version_in_readme,
    render_profile_markdown,
    strip_roboflow_hash,
)

__all__ = [
    "MENUS_REFERENCE",
    "THREE_CAUTIONS",
    "assign_leakage_free_splits",
    "build_class_id_remap",
    "compute_dhash64",
    "extract_session_group",
    "find_cross_split_dhash_duplicates",
    "infer_condition_tag",
    "ingest_yolo_export",
    "profile_dataset",
    "record_version_in_readme",
    "render_profile_markdown",
    "strip_roboflow_hash",
]

