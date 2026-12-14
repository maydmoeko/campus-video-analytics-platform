"""M1 thesis-readiness, provenance progress, and lighting/split telemetry helper (`[REQ-017-05]`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from video_analytics.common.paths import ProjectPaths


def build_m1_readiness_summary(
    paths: ProjectPaths, context: dict[str, Any]
) -> dict[str, Any]:
    """Compute explicit M1 thesis-readiness blockers, eval review progress, and lighting/split coverage."""
    ds_dir = paths.active_dataset_dir
    profile = context.get("profile") or {}
    splits = context.get("splits") or {"train": 0, "val": 0, "test": 0}
    freeze_info = context.get("freeze_info")

    meta_frames: dict[str, Any] = {}
    meta_path = ds_dir / "annotations_meta.json"
    if meta_path.is_file():
        try:
            raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw_meta, dict) and isinstance(raw_meta.get("frames"), dict):
                meta_frames = raw_meta["frames"]
        except (OSError, ValueError, TypeError):
            meta_frames = {}

    split_members: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for sp_name in ("train", "val", "test"):
        sp_file = paths.split_path(sp_name)
        if sp_file.is_file():
            for ln in sp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                clean = ln.strip()
                if clean:
                    split_members[sp_name].add(Path(clean).name)

    eval_names = sorted(split_members["val"] | split_members["test"])
    eval_total = len(eval_names)
    eval_reviewed = 0
    eval_bulk = 0
    eval_auto = 0
    for fname in eval_names:
        rec = meta_frames.get(fname) or {}
        src = str(rec.get("label_source") or "auto").lower()
        rev = bool(rec.get("reviewed"))
        if src == "human" and rev:
            eval_reviewed += 1
        elif src == "bulk_accepted":
            eval_bulk += 1
        else:
            eval_auto += 1

    lighting = {"day": 0, "low_light": 0, "afternoon": 0, "unverified": 0}
    for rec in meta_frames.values():
        if not isinstance(rec, dict):
            continue
        bucket = str(rec.get("lighting_bucket") or "").strip().lower()
        if bucket == "day":
            lighting["day"] += 1
        elif bucket == "low_light":
            lighting["low_light"] += 1
        else:
            lighting["unverified"] += 1
        if str(rec.get("time_of_day_subtag") or "").strip().lower() == "afternoon":
            lighting["afternoon"] += 1

    blockers: list[str] = []
    val_cnt = int(splits.get("val") or 0)
    test_cnt = int(splits.get("test") or 0)
    if val_cnt == 0:
        blockers.append("Validation split is empty — sample and assign multi-clip val frames.")
    if test_cnt == 0:
        blockers.append("Test split is empty — sample and assign multi-clip test frames.")
    unreviewed_eval = max(0, eval_total - eval_reviewed)
    if unreviewed_eval > 0:
        detail = (
            f" ({eval_bulk} bulk_accepted, {eval_auto} auto/unreviewed)"
            if (eval_bulk or eval_auto)
            else ""
        )
        blockers.append(
            f"{unreviewed_eval} of {eval_total} val/test frame(s) lack individual human review{detail}."
        )
    if not freeze_info:
        blockers.append(
            "No verified v2 freeze manifest on disk yet (run Freeze under Versions & Freeze)."
        )
    else:
        if int(freeze_info.get("manifest_hash_version") or 1) < 2:
            blockers.append(
                "Legacy v1 manifest requires explicit opt-in and never qualifies as thesis-ready."
            )
        if not freeze_info.get("verified"):
            err = freeze_info.get("verification_error") or "Manifest verification failed."
            blockers.append(f"Freeze manifest unverified: {err}")

    eval_pct = round((eval_reviewed / eval_total) * 100.0, 1) if eval_total > 0 else 0.0
    return {
        "thesis_eval_ready": bool(
            freeze_info and freeze_info.get("thesis_eval_ready") and not blockers
        ),
        "blockers": blockers,
        "eval_total": eval_total,
        "eval_reviewed": eval_reviewed,
        "eval_bulk_accepted": eval_bulk,
        "eval_auto": eval_auto,
        "eval_review_pct": eval_pct,
        "lighting_inventory": lighting,
        "realized_split_ratios": profile.get("realized_split_ratios") or {},
        "boundary_buffer_count": int(profile.get("boundary_buffer_count") or 0),
        "sparse_clips": list(profile.get("sparse_clips") or []),
        "coverage_gaps": list(profile.get("coverage_gaps") or []),
        "class_coverage_warnings": list(profile.get("class_coverage_warnings") or []),
        "clip_coverage_warnings": list(profile.get("clip_coverage_warnings") or []),
        "manifest_sha256": (freeze_info or {}).get("manifest_sha256"),
        "metadata_sha256": (freeze_info or {}).get("metadata_sha256"),
        "quality_tier": (freeze_info or {}).get("quality_tier"),
    }
