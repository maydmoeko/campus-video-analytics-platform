"""Dataset curation, Roboflow YOLOv8 export remapping, and 6-point health profiler (`SPEC-002`).

Implements:
  * `[REQ-CVA-12]`: `ingest_yolo_export` — COCO-aligned class-ID remapper (`0..5`), `.rf.<hash>` cleaner,
    and session/batch leakage-free split enforcement (`web_*` strictly in `train`).
  * `[REQ-CVA-13]`: `profile_dataset` — Single-pass O(N + B) label scanner + 64-bit grayscale `dHash`
    cross-split near-duplicate detector (`[REQ-PERF-01]` chunked L3-cache LUT popcount).
  * `[REQ-CVA-14]`: `record_version_in_readme` — Idempotent Frozen Dataset Version Registry updater.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import yaml

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES
from video_analytics.common.paths import ProjectPaths, resolve_dataset_roots
from video_analytics.dataset.count_events import count_sidecar_manifest


def _resolve_curation_layout(
    ds_root: Path,
    root: Path,
) -> tuple[Path, Path, dict[str, Path], Path, dict[str, str], Path]:
    """Return images, labels, split files, data.yaml, yaml split rels, and README path."""
    paths = ProjectPaths(root)
    if ds_root.resolve() == paths.active_dataset_dir.resolve():
        return (
            paths.dataset_images_dir,
            paths.dataset_labels_dir,
            {sp: paths.split_path(sp) for sp in ("train", "val", "test")},
            paths.dataset_yaml,
            {sp: paths.split_rel_for_data_yaml(sp) for sp in ("train", "val", "test")},
            paths.data_dir / "README.md",
        )
    return (
        ds_root / "images",
        ds_root / "labels",
        {sp: ds_root / "splits" / f"{sp}.txt" for sp in ("train", "val", "test")},
        ds_root / "data.yaml",
        {sp: f"splits/{sp}.txt" for sp in ("train", "val", "test")},
        paths.data_dir / "README.md",
    )

_NAME_TO_CAMPUS_ID: dict[str, int] = {
    name: cid for cid, name in EXPECTED_CAMPUS_CLASSES.items()
}
_RF_HASH_PATTERN = re.compile(r"(?:_(?:jpg|jpeg|png|bmp|webp))?\.rf\.[A-Za-z0-9]+$", re.IGNORECASE)
_CLIP_GROUP_RE = re.compile(r"^(?P<prefix>[A-Za-z0-9]+_[0-9]{8}_[A-Za-z0-9]+)")
_CONDITION_TOKENS = (
    "day",
    "low_light",
    "night",
    "glare",
    "shadow_reflection",
    "shadow",
    "crowded",
    "morning",
    "evening",
    "rain",
)
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_BOUND_EPS = 1e-4
_MIN_BOX_PX_AT_640 = 4.0
_FRAME_INDEX_RE = re.compile(r"(?:^|_)f(?P<index>\d{6})$")

# 256-entry byte popcount lookup table for vectorized uint64 Hamming distance
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

MENUS_REFERENCE: tuple[dict[str, str], ...] = (
    {
        "area": "Upload (Images, Videos, Annotations)",
        "use_for": "Upload extracted frames with provenance filenames, or pre-labelled YOLO annotations",
        "thesis_link": "Dataset collection chapter",
        "priority": "Core",
    },
    {
        "area": "Dataset batches, classes, tags",
        "use_for": "One batch per recording session or time block. Fix class order here. Tag images with time of day and crowding.",
        "thesis_link": "Leakage-free split; per-condition results in E1",
        "priority": "Core",
    },
    {
        "area": "Annotate",
        "use_for": "Draw boxes with annotation history and automated pre-labeling.",
        "thesis_link": "Annotation protocol",
        "priority": "Core",
    },
    {
        "area": "Annotation Insights",
        "use_for": "Labeling counts and annotator effort tracking",
        "thesis_link": "Methodology (annotation effort)",
        "priority": "Useful",
    },
    {
        "area": "Dataset Analytics (Health Check)",
        "use_for": "Class balance, image sizes, box size distribution, and empty-frame ratio",
        "thesis_link": "Dataset statistics chapter",
        "priority": "Core",
    },
    {
        "area": "Dataset Versions (preprocess, augment)",
        "use_for": "Freeze a reproducible snapshot; apply Auto-Orient + Resize 640",
        "thesis_link": "Reproducibility",
        "priority": "Core, with caution",
    },
    {
        "area": "Download a Dataset",
        "use_for": "Export in YOLOv8 format, then run ingest-export locally to remap class IDs",
        "thesis_link": "Feeds local GTX 1080+ GPU training (auto FP32/AMP)",
        "priority": "Core",
    },
    {
        "area": "Train / Models",
        "use_for": "View cloud training baseline only; train on local GTX 1080+ GPU (auto FP32/AMP) for main E1 runs",
        "thesis_link": "Cloud baseline comparison",
        "priority": "Optional",
    },
)

THREE_CAUTIONS: tuple[dict[str, str], ...] = (
    {
        "title": "Splits (Session-Batch Isolation)",
        "detail": "Exported versions can apply random train/valid/test splits. Always group by recording session/batch and keep web_* strictly in train.",
    },
    {
        "title": "Class Order (COCO-Aligned Campus6)",
        "detail": "Check exported data.yaml and remap alphabetized IDs to {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}.",
    },
    {
        "title": "Reproducibility Registry",
        "detail": "Record the frozen project name, version number, and preprocessing settings in data/README.md.",
    },
)


def strip_roboflow_hash(filename: str) -> str:
    """Normalize `<stem>_jpg.rf.<hex>.jpg` or `<stem>.rf.<hex>.jpg` back to `<stem>.jpg`."""
    raw_name = Path(filename).name
    if not raw_name or ".." in raw_name or "/" in filename.replace("\\", "/").split("/")[-1:]:
        pass
    p = Path(raw_name)
    ext = p.suffix.lower()
    cleaned_stem = _RF_HASH_PATTERN.sub("", p.stem)
    if not cleaned_stem or ".." in cleaned_stem:
        raise ValueError(f"Unsafe or empty filename stem: {filename!r}")
    return f"{cleaned_stem}{ext}"


def _fast_stem(rel_or_name: str) -> str:
    """Extract filename stem via C-level string rsplit without pathlib object allocation."""
    slash_idx = max(rel_or_name.rfind("/"), rel_or_name.rfind("\\"))
    fname = rel_or_name[slash_idx + 1 :] if slash_idx >= 0 else rel_or_name
    dot_idx = fname.rfind(".")
    return fname[:dot_idx] if dot_idx > 0 else fname


def _read_utf8_file(path_str: str) -> str:
    with open(path_str, "r", encoding="utf-8") as fh:
        return fh.read()


def extract_session_group(
    image_path: str,
    *,
    time_block_map: Mapping[str, str] | None = None,
) -> str:
    """Extract leakage-free session/time-block group key from a path or filename."""
    if time_block_map:
        norm_rel = str(image_path).replace("\\", "/")
        raw_stem = _fast_stem(image_path)
        for key in (norm_rel, Path(norm_rel).name, raw_stem):
            tb = time_block_map.get(key)
            if tb:
                return f"tb:{tb}"

    raw_stem = _fast_stem(image_path)
    stem = _RF_HASH_PATTERN.sub("", raw_stem) if ".rf." in raw_stem.lower() else raw_stem
    if stem.startswith("web_"):
        return "web"
    match = _CLIP_GROUP_RE.match(stem)
    if match:
        return match.group("prefix")
    c_match = re.match(r"^(c\d+)_f\d+$", stem)
    if c_match:
        return c_match.group(1)
    parts = stem.split("_f")
    return parts[0] if len(parts) > 1 else stem


def infer_condition_tag(stem_or_group: str) -> str:
    """Infer environmental tag (`day`, `night`, `crowded`, etc.) from filename/batch tokens."""
    lowered = stem_or_group.lower()
    found = [tok for tok in _CONDITION_TOKENS if f"_{tok}" in lowered or lowered.endswith(tok)]
    return "+".join(found) if found else "unspecified"


def build_class_id_remap(names_spec: Sequence[str] | dict[Any, str]) -> dict[int, int]:
    """Map source `data.yaml` class IDs to canonical COCO-aligned Campus6 IDs (`0..5`)."""
    if isinstance(names_spec, dict):
        pairs = [(int(k), str(v).strip().lower()) for k, v in names_spec.items()]
    elif isinstance(names_spec, Sequence) and not isinstance(names_spec, (str, bytes)):
        pairs = [(idx, str(v).strip().lower()) for idx, v in enumerate(names_spec)]
    else:
        raise ValueError(f"Unsupported data.yaml names structure: {type(names_spec)!r}")

    if not pairs:
        raise ValueError("Exported data.yaml defines no class names.")

    remap: dict[int, int] = {}
    for src_id, raw_name in pairs:
        if raw_name not in _NAME_TO_CAMPUS_ID:
            raise ValueError(
                f"Unknown class {raw_name!r} in exported data.yaml; "
                f"expected Campus6 classes {list(EXPECTED_CAMPUS_CLASSES.values())}."
            )
        remap[src_id] = _NAME_TO_CAMPUS_ID[raw_name]
    return remap


def assign_leakage_free_splits(
    rel_image_paths: Sequence[str],
    ratios: tuple[float, float, float] = (0.64, 0.20, 0.16),
    *,
    time_block_map: Mapping[str, str] | None = None,
) -> dict[str, list[str]]:
    """Partition images by session/time_block (`web_*` -> `train` only, zero block crossover)."""
    train_ratio, val_ratio, _ = ratios
    groups: dict[str, list[str]] = defaultdict(list)
    web_imgs: list[str] = []

    for rel_p in sorted(set(rel_image_paths)):
        grp = extract_session_group(rel_p, time_block_map=time_block_map)
        if grp == "web":
            web_imgs.append(rel_p)
        else:
            groups[grp].append(rel_p)

    sorted_keys = sorted(groups.keys())
    n_groups = len(sorted_keys)
    splits: dict[str, list[str]] = {"train": list(web_imgs), "val": [], "test": []}
    if n_groups == 0:
        return splits
    if n_groups == 1:
        splits["train"].extend(groups[sorted_keys[0]])
        return splits
    if n_groups == 2:
        splits["train"].extend(groups[sorted_keys[0]])
        splits["val"].extend(groups[sorted_keys[1]])
        return splits

    n_test = max(1, round(n_groups * (1.0 - train_ratio - val_ratio)))
    n_val = max(1, round(n_groups * val_ratio))
    n_train = max(1, n_groups - n_val - n_test)
    while n_train + n_val + n_test > n_groups:
        if n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            n_test -= 1

    for idx, key in enumerate(sorted_keys):
        if idx < n_train:
            splits["train"].extend(groups[key])
        elif idx < n_train + n_val:
            splits["val"].extend(groups[key])
        else:
            splits["test"].extend(groups[key])
    return splits


def build_segment_split_plan(
    rel_image_paths: Sequence[str],
    frame_metadata: dict[str, dict[str, Any]],
    *,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.64, 0.20, 0.16),
    segment_seconds: int = 60,
    boundary_trim_seconds: int = 5,
    ratio_tolerance: float = 0.02,
) -> dict[str, Any]:
    """Backfill timestamps and assign deterministic clip-time segments to split groups."""
    if segment_seconds <= 0 or boundary_trim_seconds < 0:
        raise ValueError("Segment and trim durations must be positive/non-negative.")
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("Split ratios must contain train/val/test values that sum to 1.")
    groups: dict[str, list[tuple[str, float, str, int]]] = defaultdict(list)
    legacy_train: list[str] = []
    web_train: list[str] = []
    clip_segment_sets: dict[str, set[int]] = defaultdict(set)
    total_images = len(set(rel_image_paths))

    for rel in sorted(set(str(item).replace("\\", "/") for item in rel_image_paths)):
        name = Path(rel).name
        meta = frame_metadata.setdefault(name, {})
        clip_id = str(meta.get("clip_id") or "").strip()
        source_video = str(meta.get("source_video") or "").replace("\\", "/").strip()
        raw_t_sec = meta.get("t_sec")
        try:
            t_sec = float(raw_t_sec) if raw_t_sec is not None else float("nan")
        except (TypeError, ValueError):
            t_sec = float("nan")
        if not clip_id and source_video:
            clip_id = "clip_" + hashlib.sha256(source_video.encode("utf-8")).hexdigest()[:16]
            meta["clip_id"] = clip_id
        if not (t_sec >= 0.0 and t_sec < float("inf")):
            match = _FRAME_INDEX_RE.search(Path(name).stem)
            try:
                native_fps = float(meta.get("native_fps") or 0.0)
            except (TypeError, ValueError):
                native_fps = 0.0
            if match and source_video and native_fps > 0:
                frame_index = int(match.group("index"))
                t_sec = frame_index / native_fps
                meta["frame_index"] = frame_index
                meta["t_sec"] = round(t_sec, 6)
                meta["timestamp_source"] = "legacy_filename_frame_index_over_native_fps"
                if not clip_id:
                    clip_id = "clip_" + hashlib.sha256(source_video.encode("utf-8")).hexdigest()[:16]
                    meta["clip_id"] = clip_id
            else:
                meta["split"] = "train"
                meta["split_group"] = "legacy"
                legacy_train.append(rel)
                continue
        if not clip_id:
            meta["split"] = "train"
            meta["split_group"] = "legacy"
            legacy_train.append(rel)
            continue
        if extract_session_group(rel) == "web":
            meta["split"] = "train"
            meta["split_group"] = "web"
            web_train.append(rel)
            continue
        segment_id = int(t_sec // segment_seconds)
        split_group = f"{clip_id}#{segment_id}"
        groups[split_group].append((rel, t_sec, clip_id, segment_id))
        clip_segment_sets[clip_id].add(segment_id)
        meta["frame_index"] = meta.get("frame_index")
        meta["t_sec"] = round(t_sec, 6)
        meta["clip_id"] = clip_id
        meta["split_group"] = split_group

    target_counts = [total_images * ratio for ratio in ratios]
    split_names = ("train", "val", "test")
    assigned_counts = [len(legacy_train) + len(web_train), 0, 0]
    group_assignment: dict[str, str] = {}

    def seeded_key(key: str) -> str:
        return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()

    # Reserve one complete segment from each split per clip when the clip has
    # enough segments. This keeps clip conditions represented across evaluation.
    groups_by_clip: dict[str, list[str]] = defaultdict(list)
    for group_key, rows in groups.items():
        groups_by_clip[rows[0][2]].append(group_key)
    for clip_id in sorted(groups_by_clip):
        clip_groups = groups_by_clip[clip_id]
        if len(clip_groups) < 3:
            continue
        reserve = sorted(clip_groups, key=lambda key: (seeded_key(key), key))[:3]
        for split_name, group_key in zip(split_names, reserve):
            group_assignment[group_key] = split_name
            assigned_counts[split_names.index(split_name)] += len(groups[group_key])

    ordered_groups = sorted(groups, key=lambda key: (-len(groups[key]), seeded_key(key), key))
    for position, key in enumerate(ordered_groups):
        if key in group_assignment:
            continue
        size = len(groups[key])
        scores: list[tuple[float, str]] = []
        for split_idx, split_name in enumerate(split_names):
            after = assigned_counts.copy()
            after[split_idx] += size
            score = sum(
                ((after[idx] - target_counts[idx]) / max(target_counts[idx], 1.0)) ** 2
                for idx in range(3)
            )
            empty_splits_left = 3 - len(set(group_assignment.values()))
            groups_left = len(ordered_groups) - position
            if split_idx in {i for i, count in enumerate(assigned_counts) if count > 0}:
                pass
            elif groups_left <= empty_splits_left:
                score -= 1000.0
            scores.append((score, split_name))
        chosen = min(scores, key=lambda item: (item[0], split_names.index(item[1])))[1]
        group_assignment[key] = chosen
        assigned_counts[split_names.index(chosen)] += size

    splits: dict[str, list[str]] = {name: [] for name in split_names}
    for name in legacy_train + web_train:
        splits["train"].append(name)
    frame_assignment: dict[str, dict[str, Any]] = {}
    for group_key, rows in groups.items():
        split_name = group_assignment[group_key]
        for rel, _t_sec, clip_id, segment_id in rows:
            frame_assignment[Path(rel).name] = {
                "split": split_name,
                "split_group": group_key,
                "clip_id": clip_id,
                "segment_id": segment_id,
            }

    # Retain five seconds on either side of a boundary only when adjacent segments
    # belong to different splits; frames in that interval remain outside all lists.
    groups_by_clip: dict[str, dict[int, list[tuple[str, float]]]] = defaultdict(lambda: defaultdict(list))
    for group_key, rows in groups.items():
        for rel, t_sec, clip_id, segment_id in rows:
            groups_by_clip[clip_id][segment_id].append((rel, t_sec))
    buffer_names: set[str] = set()
    for clip_id, segments in groups_by_clip.items():
        segment_ids = sorted(segments)
        for left_id, right_id in zip(segment_ids, segment_ids[1:]):
            left_key = f"{clip_id}#{left_id}"
            right_key = f"{clip_id}#{right_id}"
            if right_id != left_id + 1 or group_assignment[left_key] == group_assignment[right_key]:
                continue
            boundary = float(right_id * segment_seconds)
            for rel, t_sec in segments[left_id]:
                if boundary - boundary_trim_seconds <= t_sec < boundary:
                    buffer_names.add(Path(rel).name)
            for rel, t_sec in segments[right_id]:
                if boundary <= t_sec < boundary + boundary_trim_seconds:
                    buffer_names.add(Path(rel).name)

    for rel in sorted(set(rel_image_paths)):
        name = Path(rel).name
        meta = frame_metadata.setdefault(name, {})
        assignment = frame_assignment.get(name)
        if name in buffer_names:
            meta.update({"split": "buffer", "buffer": True})
            continue
        if assignment:
            meta.update({**assignment, "buffer": False})
            splits[assignment["split"]].append(rel)
        elif name in {Path(item).name for item in legacy_train} | {Path(item).name for item in web_train}:
            meta.update({"split": "train", "buffer": False})
    for split_name in splits:
        splits[split_name].sort()

    split_counts = [len(splits[name]) for name in split_names]
    realized = {
        name: round(split_counts[idx] / max(sum(split_counts), 1), 6)
        for idx, name in enumerate(split_names)
    }
    ratio_deltas = {
        name: round(realized[name] - ratios[idx], 6)
        for idx, name in enumerate(split_names)
    }
    if any(abs(delta) > ratio_tolerance for delta in ratio_deltas.values()):
        raise ValueError(
            "Could not meet 64/20/16 split target within ±2 percentage points after segment assignment and boundary trimming; "
            f"realized={realized}, deltas={ratio_deltas}, counts={dict(zip(split_names, split_counts))}."
        )

    gaps: list[str] = []
    lighting_seen = {
        str(frame_metadata.get(Path(rel).name, {}).get("lighting_bucket") or "").strip().lower()
        for rel in rel_image_paths
        if Path(rel).name not in buffer_names
    }
    for bucket in ("day", "low_light"):
        if bucket not in lighting_seen:
            gaps.append(f"missing_lighting_bucket:{bucket}")
    sparse_clips = [clip for clip, ids in clip_segment_sets.items() if len(ids) < 10]

    retained_by_clip: dict[str, list[tuple[float, str, str]]] = defaultdict(list)
    for split_name, paths in splits.items():
        for rel in paths:
            meta = frame_metadata.get(Path(rel).name) or {}
            if meta.get("clip_id") and meta.get("t_sec") is not None:
                retained_by_clip[str(meta["clip_id"])].append(
                    (float(meta["t_sec"]), split_name, rel)
                )
    for clip_id, values in retained_by_clip.items():
        values.sort()
        for first, second in zip(values, values[1:]):
            if first[1] != second[1] and second[0] - first[0] <= 10.0:
                raise ValueError(
                    f"Split boundary gap violation: clip {clip_id!r} has different-split frames "
                    f"within 10 seconds ({first[2]!r}, {second[2]!r})."
                )

    segment_split_map: dict[str, set[str]] = defaultdict(set)
    for image_name, assignment in frame_assignment.items():
        if image_name not in buffer_names:
            segment_split_map[assignment["split_group"]].add(assignment["split"])
    crossings = {key: sorted(value) for key, value in segment_split_map.items() if len(value) > 1}
    if crossings:
        raise ValueError(f"A segment spans multiple splits: {crossings}")

    clip_split_coverage = {
        clip_id: sorted(
            {
                frame_assignment[Path(rel).name]["split"]
                for segment_id in segment_ids
                for rel, _t_sec, _clip_id, _segment_id in groups[f"{clip_id}#{segment_id}"]
                if Path(rel).name not in buffer_names
            }
        )
        for clip_id, segment_ids in sorted(clip_segment_sets.items())
    }
    clip_coverage_warnings = [
        f"{clip_id} is not represented in all three splits"
        for clip_id, represented in clip_split_coverage.items()
        if set(represented) != set(split_names)
    ]
    clip_coverage_failures = [
        clip_id
        for clip_id, represented in clip_split_coverage.items()
        if len(clip_segment_sets[clip_id]) >= 3 and set(represented) != set(split_names)
    ]
    if clip_coverage_failures:
        raise ValueError(
            "Each clip with at least three sampled time segments must appear in train, val, and test; "
            f"coverage failed for {clip_coverage_failures}."
        )

    return {
        "splits": splits,
        "frame_metadata": frame_metadata,
        "split_group_count": len(groups),
        "clip_segment_counts": {clip: len(ids) for clip, ids in sorted(clip_segment_sets.items())},
        "clip_split_coverage": clip_split_coverage,
        "clip_coverage_warnings": clip_coverage_warnings,
        "sparse_clips": sparse_clips,
        "buffer_count": len(buffer_names),
        "realized_ratios": realized,
        "split_counts": dict(zip(split_names, split_counts)),
        "ratio_deltas": ratio_deltas,
        "coverage_gaps": gaps,
        "split_parameters": {
            "seed": int(seed),
            "segment_seconds": int(segment_seconds),
            "boundary_trim_seconds_per_side": int(boundary_trim_seconds),
            "ratio_target": dict(zip(split_names, ratios)),
            "ratio_tolerance_percentage_points": ratio_tolerance,
        },
    }


def _remap_label_text(raw_text: str, id_remap: dict[int, int]) -> tuple[str, int]:
    out_lines: list[str] = []
    box_count = 0
    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        src_cls = int(float(parts[0]))
        if src_cls not in id_remap:
            raise ValueError(f"Label references unmapped source class_id={src_cls}")
        dst_cls = id_remap[src_cls]
        out_lines.append(" ".join([str(dst_cls), *parts[1:]]))
        box_count += 1
    return ("\n".join(out_lines) + ("\n" if out_lines else "")), box_count


def ingest_yolo_export(
    export_dir: Path,
    dataset_dir: Path,
    *,
    repo_root: Path | None = None,
    project_name: str | None = None,
    dataset_version: str | None = None,
    preprocess_note: str = "Auto-Orient + Resize 640x640",
    readme_path: Path | None = None,
) -> dict[str, Any]:
    """Ingest a Roboflow/YOLOv8 export, remap classes to Campus6 `0..5`, and rebuild splits."""
    exp_root = Path(export_dir).resolve()
    dst_root, root = resolve_dataset_roots(dataset_dir, repo_root)

    yaml_path = exp_root / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Exported data.yaml not found in {exp_root}")

    raw_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    id_remap = build_class_id_remap(raw_yaml.get("names") or {})

    dst_images, dst_labels, split_paths, dst_yaml, yaml_splits, default_readme = (
        _resolve_curation_layout(dst_root, root)
    )
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)
    dst_yaml.parent.mkdir(parents=True, exist_ok=True)
    for sp_path in split_paths.values():
        sp_path.parent.mkdir(parents=True, exist_ok=True)

    candidate_pairs: list[tuple[Path, Path | None]] = []
    split_subdirs = [exp_root / s for s in ("train", "valid", "val", "test") if (exp_root / s).is_dir()]
    if split_subdirs:
        for sdir in split_subdirs:
            img_dir = sdir / "images" if (sdir / "images").is_dir() else sdir
            lbl_dir = sdir / "labels"
            for img_p in sorted(img_dir.iterdir()):
                if img_p.is_file() and img_p.suffix.lower() in _IMAGE_EXTS:
                    lbl_p = lbl_dir / f"{img_p.stem}.txt"
                    candidate_pairs.append((img_p, lbl_p if lbl_p.is_file() else None))
    elif (exp_root / "images").is_dir():
        lbl_dir = exp_root / "labels"
        for img_p in sorted((exp_root / "images").iterdir()):
            if img_p.is_file() and img_p.suffix.lower() in _IMAGE_EXTS:
                lbl_p = lbl_dir / f"{img_p.stem}.txt"
                candidate_pairs.append((img_p, lbl_p if lbl_p.is_file() else None))

    ingested_rel_paths: list[str] = []
    total_boxes = 0

    for src_img, src_lbl in candidate_pairs:
        clean_img_name = strip_roboflow_hash(src_img.name)
        clean_stem = Path(clean_img_name).stem
        dst_img = dst_images / clean_img_name
        dst_lbl = dst_labels / f"{clean_stem}.txt"

        shutil.copy2(src_img, dst_img)
        raw_lbl = src_lbl.read_text(encoding="utf-8") if src_lbl is not None else ""
        remapped_lbl, n_boxes = _remap_label_text(raw_lbl, id_remap)
        dst_lbl.write_text(remapped_lbl, encoding="utf-8")
        total_boxes += n_boxes
        ingested_rel_paths.append(dst_img.relative_to(root).as_posix())

    splits = assign_leakage_free_splits(ingested_rel_paths)
    for sp_name in ("train", "val", "test"):
        rows = splits[sp_name]
        split_paths[sp_name].write_text(
            "\n".join(rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )

    rel_ds_path = dst_root.relative_to(root).as_posix()
    canonical_yaml_text = (
        f"path: {rel_ds_path}\n"
        f"train: {yaml_splits['train']}\n"
        f"val: {yaml_splits['val']}\n"
        f"test: {yaml_splits['test']}\n"
        "names: {0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}\n"
    )
    dst_yaml.write_text(canonical_yaml_text, encoding="utf-8")

    if project_name and dataset_version:
        target_readme = readme_path or default_readme
        if target_readme.is_file():
            record_version_in_readme(
                target_readme,
                project_name=project_name,
                version=dataset_version,
                preprocess=preprocess_note,
                total_images=len(ingested_rel_paths),
                total_boxes=total_boxes,
            )

    return {
        "ingested_images": len(ingested_rel_paths),
        "total_boxes": total_boxes,
        "class_id_remap": id_remap,
        "splits": {k: len(v) for k, v in splits.items()},
    }


def compute_dhash64(image_path: Path) -> int | None:
    """Compute a 64-bit horizontal difference hash (`9x8` grayscale) in O(1) frame heap."""
    if not image_path.is_file():
        return None
    gray = cv2.imread(str(image_path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if gray is None or gray.shape[0] < 8 or gray.shape[1] < 9:
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff_bits = (resized[:, 1:] > resized[:, :-1]).reshape(64)
    packed = np.packbits(diff_bits.astype(np.uint8))
    return int.from_bytes(packed.tobytes(), byteorder="big", signed=False)


def _load_gray_patch_thumb(image_path: Path) -> np.ndarray | None:
    """Load a `128x72` (`W=128, H=72`) float32 grayscale thumbnail for local foreground traffic checks."""
    if not image_path.is_file():
        return None
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return None
    resized = cv2.resize(gray, (128, 72), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)


def filter_stationary_cctv_distinct_traffic_pairs(
    candidate_pairs: Sequence[dict[str, Any]],
    *,
    repo_root: Path,
    time_block_map: Mapping[str, str] | None = None,
    min_patch_mad: float = 7.5,
    min_top16_diff: float = 24.0,
) -> list[dict[str, Any]]:
    """Filter global `9x8` `dHash` candidates so stationary-CCTV frames from distinct clips with local traffic pass (`[REQ-015-06]`)."""
    if not candidate_pairs:
        return []
    root = Path(repo_root).resolve()
    thumb_cache: dict[str, np.ndarray | None] = {}
    confirmed: list[dict[str, Any]] = []

    def _get_thumb(rel_p: str) -> np.ndarray | None:
        if rel_p not in thumb_cache:
            thumb_cache[rel_p] = _load_gray_patch_thumb((root / rel_p).resolve())
        return thumb_cache[rel_p]

    for pair in candidate_pairs:
        img_a = str(pair.get("image_a") or "").replace("\\", "/")
        img_b = str(pair.get("image_b") or "").replace("\\", "/")
        grp_a = extract_session_group(img_a, time_block_map=time_block_map)
        grp_b = extract_session_group(img_b, time_block_map=time_block_map)
        if grp_a != grp_b:
            ta = _get_thumb(img_a)
            tb = _get_thumb(img_b)
            if ta is not None and tb is not None:
                raw_diff = np.abs(ta - tb)
                zm_diff = np.abs((ta - float(ta.mean())) - (tb - float(tb.mean())))
                eff_diff = np.minimum(raw_diff, zm_diff)
                # 72x128 -> 12x16 grid of 6x8 pixel patches (192 local regions)
                patches = eff_diff.reshape(12, 6, 16, 8)
                max_patch_mad = float(patches.mean(axis=(1, 3)).max())
                flat = eff_diff.ravel()
                top16_diff = float(np.partition(flat, -16)[-16:].mean())
                if max_patch_mad >= min_patch_mad or top16_diff >= min_top16_diff:
                    continue
        confirmed.append(pair)
    return confirmed


def find_cross_split_dhash_duplicates(
    hashes_by_split: dict[str, list[tuple[str, int]]],
    *,
    max_hamming: int = 4,
    max_pairs: int = 100,
) -> list[dict[str, Any]]:
    """Vectorized chunked `uint64` XOR + byte-LUT popcount across (`train`,`val`,`test`)."""
    split_pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    found: list[dict[str, Any]] = []

    for sp_a, sp_b in split_pairs:
        items_a = hashes_by_split.get(sp_a) or []
        items_b = hashes_by_split.get(sp_b) or []
        if not items_a or not items_b:
            continue

        paths_a = [p for p, _ in items_a]
        paths_b = [p for p, _ in items_b]
        arr_a = np.array([h for _, h in items_a], dtype=np.uint64)
        arr_b = np.array([h for _, h in items_b], dtype=np.uint64)

        chunk_size = 256
        for start in range(0, len(arr_a), chunk_size):
            sub_a = arr_a[start : start + chunk_size, None]
            xor_mat = np.bitwise_xor(sub_a, arr_b[None, :])
            byte_view = xor_mat.view(np.uint8).reshape(xor_mat.shape[0], xor_mat.shape[1], 8)
            dists = _POPCOUNT_LUT[byte_view].sum(axis=-1)
            rows_idx, cols_idx = np.where(dists <= max_hamming)
            for r_i, c_i in zip(rows_idx.tolist(), cols_idx.tolist()):
                found.append(
                    {
                        "split_a": sp_a,
                        "image_a": paths_a[start + r_i],
                        "split_b": sp_b,
                        "image_b": paths_b[c_i],
                        "hamming_distance": int(dists[r_i, c_i]),
                    }
                )
                if len(found) >= max_pairs:
                    return found
    return found


def profile_dataset(
    dataset_dir: Path,
    *,
    repo_root: Path | None = None,
    compute_image_hashes: bool = True,
    max_hamming: int = 4,
) -> dict[str, Any]:
    """Execute the single-pass 6-Point Dataset Health Check (`[REQ-CVA-13]`, `[REQ-PERF-01]`)."""
    ds_root, root = resolve_dataset_roots(dataset_dir, repo_root)
    images_dir, labels_dir, split_paths, _, _, _ = _resolve_curation_layout(ds_root, root)

    split_entries: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for sp_name in ("train", "val", "test"):
        sp_file = split_paths[sp_name]
        if sp_file.is_file():
            split_entries[sp_name] = [
                ln.strip() for ln in sp_file.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]

    if not any(split_entries.values()) and images_dir.is_dir():
        discovered = [
            p.relative_to(root).as_posix()
            for p in sorted(images_dir.iterdir())
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        ]
        split_entries = assign_leakage_free_splits(discovered)

    class_counts = {cname: 0 for cname in EXPECTED_CAMPUS_CLASSES.values()}
    class_by_split = {
        sp: {cname: 0 for cname in EXPECTED_CAMPUS_CLASSES.values()}
        for sp in ("train", "val", "test")
    }
    empty_by_split = {"train": 0, "val": 0, "test": 0}
    box_sizes = {"small": 0, "medium": 0, "large": 0}
    box_sizes_by_class = {
        cname: {"small": 0, "medium": 0, "large": 0}
        for cname in EXPECTED_CAMPUS_CLASSES.values()
    }
    session_stats: dict[str, dict[str, Any]] = {}
    group_splits_seen: dict[str, set[str]] = defaultdict(set)
    hashes_by_split: dict[str, list[tuple[str, int]]] = {"train": [], "val": [], "test": []}
    issues: list[dict[str, Any]] = []
    issue_counts: dict[str, int] = defaultdict(int)

    total_images = 0
    total_boxes = 0
    frames_meta = _load_frames_provenance(ds_root)

    existing_labels: set[str] = (
        {entry.name for entry in os.scandir(labels_dir) if entry.is_file()}
        if labels_dir.is_dir()
        else set()
    )
    labels_dir_str = str(labels_dir)
    root_str = str(root)
    io_workers = min(16, max(4, (os.cpu_count() or 4) * 2))
    io_chunk = 512

    for sp_name in ("train", "val", "test"):
        entries = split_entries[sp_name]
        for chunk_start in range(0, len(entries), io_chunk):
            batch_entries = entries[chunk_start : chunk_start + io_chunk]
            batch_stems = [_fast_stem(rel_img) for rel_img in batch_entries]
            lbl_paths_to_read: list[tuple[int, str]] = []
            for b_idx, st in enumerate(batch_stems):
                lbl_fname = f"{st}.txt"
                if lbl_fname in existing_labels:
                    lbl_paths_to_read.append((b_idx, os.path.join(labels_dir_str, lbl_fname)))

            lbl_contents: dict[int, str] = {}
            if len(lbl_paths_to_read) >= 32:
                with ThreadPoolExecutor(max_workers=io_workers) as pool:
                    texts = list(pool.map(_read_utf8_file, [p for _, p in lbl_paths_to_read]))
                for (b_idx, _), txt in zip(lbl_paths_to_read, texts):
                    lbl_contents[b_idx] = txt
            else:
                for b_idx, p_str in lbl_paths_to_read:
                    lbl_contents[b_idx] = _read_utf8_file(p_str)

            if compute_image_hashes:
                img_candidates = [
                    (rel_img, Path(os.path.join(root_str, rel_img)))
                    for rel_img in batch_entries
                ]
                if len(img_candidates) >= 32:
                    with ThreadPoolExecutor(max_workers=min(8, io_workers)) as pool:
                        dhashes = list(pool.map(compute_dhash64, [p for _, p in img_candidates]))
                else:
                    dhashes = [compute_dhash64(p) for _, p in img_candidates]
                for (rel_img, _), dh in zip(img_candidates, dhashes):
                    if dh is not None:
                        hashes_by_split[sp_name].append((rel_img, dh))

            for b_idx, rel_img in enumerate(batch_entries):
                total_images += 1
                stem = batch_stems[b_idx]

                grp = extract_session_group(rel_img)
                if grp != "web":
                    group_splits_seen[grp].add(sp_name)
                img_fname = Path(rel_img).name
                meta_cond = str((frames_meta.get(img_fname) or {}).get("condition") or "").strip()
                stem_cond = infer_condition_tag(stem)
                resolved_cond = meta_cond or (
                    stem_cond if stem_cond != "unspecified" else infer_condition_tag(grp)
                )
                sess_entry = session_stats.get(grp)
                if sess_entry is None:
                    sess_entry = {
                        "session_key": grp,
                        "_cond_tokens": [],
                        "splits": set(),
                        "images": 0,
                        "boxes": 0,
                    }
                    session_stats[grp] = sess_entry
                if resolved_cond and resolved_cond != "unspecified":
                    for tok in resolved_cond.split("+"):
                        if tok and tok not in sess_entry["_cond_tokens"]:
                            sess_entry["_cond_tokens"].append(tok)
                sess_entry["splits"].add(sp_name)
                sess_entry["images"] += 1

                raw_text = lbl_contents.get(b_idx)
                if not raw_text:
                    empty_by_split[sp_name] += 1
                    continue

                raw_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                if not raw_lines:
                    empty_by_split[sp_name] += 1
                    continue

                for line_no, raw_ln in enumerate(raw_lines, start=1):
                    parts = raw_ln.split()
                    if len(parts) != 5:
                        issue_counts["malformed_row"] += 1
                        if len(issues) < 200:
                            issues.append(
                                {
                                    "label_file": f"{stem}.txt",
                                    "line": line_no,
                                    "issue": "malformed_row",
                                    "detail": f"Expected 5 columns, got {len(parts)}",
                                }
                            )
                        continue

                    try:
                        cid = int(parts[0])
                        xc, yc, bw, bh = (
                            float(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                            float(parts[4]),
                        )
                    except ValueError:
                        issue_counts["malformed_row"] += 1
                        continue

                    if cid not in EXPECTED_CAMPUS_CLASSES:
                        issue_counts["invalid_class_id"] += 1
                        if len(issues) < 200:
                            issues.append(
                                {
                                    "label_file": f"{stem}.txt",
                                    "line": line_no,
                                    "issue": "invalid_class_id",
                                    "detail": f"class_id={cid} outside 0..5",
                                }
                            )
                        continue

                    cname = EXPECTED_CAMPUS_CLASSES[cid]
                    total_boxes += 1
                    sess_entry["boxes"] += 1
                    class_counts[cname] += 1
                    class_by_split[sp_name][cname] += 1

                    x1, x2 = xc - bw * 0.5, xc + bw * 0.5
                    y1, y2 = yc - bh * 0.5, yc + bh * 0.5
                    if (
                        bw <= 0.0
                        or bh <= 0.0
                        or x1 < -_BOUND_EPS
                        or x2 > 1.0 + _BOUND_EPS
                        or y1 < -_BOUND_EPS
                        or y2 > 1.0 + _BOUND_EPS
                    ):
                        issue_counts["out_of_bounds"] += 1
                        if len(issues) < 200:
                            issues.append(
                                {
                                    "label_file": f"{stem}.txt",
                                    "line": line_no,
                                    "issue": "out_of_bounds",
                                    "detail": f"bbox edges ({x1:.3f},{y1:.3f})-({x2:.3f},{y2:.3f}) outside [0,1]",
                                }
                            )

                    w_px, h_px = bw * 640.0, bh * 640.0
                    if 0.0 < w_px < _MIN_BOX_PX_AT_640 or 0.0 < h_px < _MIN_BOX_PX_AT_640:
                        issue_counts["tiny_box"] += 1
                        if len(issues) < 200:
                            issues.append(
                                {
                                    "label_file": f"{stem}.txt",
                                    "line": line_no,
                                    "issue": "tiny_box",
                                    "detail": f"{w_px:.1f}x{h_px:.1f}px at 640 (< {_MIN_BOX_PX_AT_640}px)",
                                }
                            )

                    area_640 = w_px * h_px
                    bucket = (
                        "small"
                        if area_640 < 1024.0
                        else ("medium" if area_640 < 9216.0 else "large")
                    )
                    box_sizes[bucket] += 1
                    box_sizes_by_class[cname][bucket] += 1

    shares_pct = {
        cname: round((cnt / total_boxes) * 100.0, 2) if total_boxes > 0 else 0.0
        for cname, cnt in class_counts.items()
    }
    nonzero_vals = [cnt for cnt in class_counts.values() if cnt > 0]
    max_cnt = max(class_counts.values()) if class_counts else 0
    min_cnt = min(class_counts.values()) if class_counts else 0
    imbalance_ratio = (
        round(max_cnt / max(1, min(nonzero_vals)), 2) if nonzero_vals else 0.0
    )
    rare_classes = [
        cname
        for cname, cnt in class_counts.items()
        if (cnt == 0 or (total_boxes > 0 and shares_pct[cname] < 5.0))
    ]

    empty_total = sum(empty_by_split.values())
    session_overlaps = [
        {"session_key": grp, "splits": sorted(sps)}
        for grp, sps in sorted(group_splits_seen.items())
        if len(sps) > 1
    ]
    cross_split_dups = (
        filter_stationary_cctv_distinct_traffic_pairs(
            find_cross_split_dhash_duplicates(hashes_by_split, max_hamming=max_hamming),
            repo_root=root,
        )
        if compute_image_hashes
        else []
    )

    per_session_list = [
        {
            "session_key": item["session_key"],
            "condition": "+".join(item["_cond_tokens"]) if item["_cond_tokens"] else "unspecified",
            "splits": sorted(item["splits"]),
            "images": item["images"],
            "boxes": item["boxes"],
        }
        for _, item in sorted(session_stats.items())
    ]

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_images": total_images,
        "total_boxes": total_boxes,
        "splits": {sp: len(rows) for sp, rows in split_entries.items()},
        "class_distribution": {
            "counts": class_counts,
            "shares_pct": shares_pct,
            "by_split": class_by_split,
            "max_count": max_cnt,
            "min_count": min_cnt,
            "imbalance_ratio": imbalance_ratio,
            "rare_classes": rare_classes,
        },
        "empty_label_images": {
            "total": empty_total,
            "pct": round((empty_total / total_images) * 100.0, 2) if total_images > 0 else 0.0,
            "by_split": empty_by_split,
        },
        "box_size_distribution": {
            **box_sizes,
            "by_class": box_sizes_by_class,
        },
        "per_session_counts": per_session_list,
        "near_duplicates": {
            "max_hamming": max_hamming,
            "session_split_overlaps": session_overlaps,
            "cross_split_pairs": cross_split_dups,
        },
        "annotation_issues": {
            "total": int(sum(issue_counts.values())),
            "counts_by_type": dict(issue_counts),
            "items": issues,
        },
    }


def render_profile_markdown(report: dict[str, Any]) -> str:
    """Format the 6-Point Dataset Health Check report as clean thesis Markdown tables."""
    cls_dist = report["class_distribution"]
    empty = report["empty_label_images"]
    sizes = report["box_size_distribution"]
    dups = report["near_duplicates"]
    issues = report["annotation_issues"]

    lines = [
        "# UCSY Campus6 — 6-Point Dataset Health Profile",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Images:** `{report['total_images']}` (`train={report['splits']['train']}`, `val={report['splits']['val']}`, `test={report['splits']['test']}`)",
        f"- **Total Annotations:** `{report['total_boxes']}`",
        "",
        "## 1. Class Counts & Imbalance",
        "",
        "| Class ID | Class Name | Total Boxes | Share (%) | Train | Val | Test | Status |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for cid, cname in EXPECTED_CAMPUS_CLASSES.items():
        cnt = cls_dist["counts"][cname]
        pct = cls_dist["shares_pct"][cname]
        tr_c = cls_dist["by_split"]["train"][cname]
        va_c = cls_dist["by_split"]["val"][cname]
        te_c = cls_dist["by_split"]["test"][cname]
        flag = "Rare (<5%)" if cname in cls_dist["rare_classes"] else "Balanced"
        lines.append(
            f"| `{cid}` | `{cname}` | {cnt} | {pct:.2f}% | {tr_c} | {va_c} | {te_c} | {flag} |"
        )

    lines.extend(
        [
            "",
            f"- **Max/Min Non-Zero Imbalance Ratio:** `{cls_dist['imbalance_ratio']}x`",
            f"- **Rare Classes Flagged:** `{', '.join(cls_dist['rare_classes']) or 'None'}`",
            "",
            "## 2. Empty-Label (Background) Images",
            "",
            f"- **Empty Frames:** `{empty['total']} / {report['total_images']}` (`{empty['pct']:.2f}%`) — "
            f"`train={empty['by_split']['train']}`, `val={empty['by_split']['val']}`, `test={empty['by_split']['test']}`",
            "",
            "## 3. Box Size Distribution (Scaled to 640×640)",
            "",
            f"- **Small (`< 32² px²`):** `{sizes['small']}`",
            f"- **Medium (`32²–96² px²`):** `{sizes['medium']}`",
            f"- **Large (`>= 96² px²`):** `{sizes['large']}`",
            "",
            "## 4. Per-Session / Batch Contributions",
            "",
            "| Session / Batch Key | Condition Tag | Assigned Split(s) | Images | Boxes |",
            "| :--- | :--- | :--- | ---: | ---: |",
        ]
    )
    for s in report["per_session_counts"]:
        lines.append(
            f"| `{s['session_key']}` | `{s['condition']}` | `{', '.join(s['splits'])}` | {s['images']} | {s['boxes']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Near-Duplicate & Split Leakage Check",
            "",
            f"- **Session Group Overlaps Across Splits:** `{len(dups['session_split_overlaps'])}`",
            f"- **Cross-Split Perceptual `dHash` Pairs (`Hamming <= {dups['max_hamming']}`):** `{len(dups['cross_split_pairs'])}`",
            "",
            "## 6. Out-of-Bounds & Tiny Box Audit",
            "",
            f"- **Total Annotation Warnings:** `{issues['total']}` (`{issues['counts_by_type'] or 'clean'}`)",
            "",
        ]
    )
    return "\n".join(lines)


def record_version_in_readme(
    readme_path: Path,
    *,
    project_name: str,
    version: str,
    preprocess: str = "Auto-Orient + Resize 640x640",
    total_images: int = 0,
    total_boxes: int = 0,
) -> None:
    """Idempotently insert or update a row in `data/README.md`'s Frozen Dataset Version Registry."""
    text = readme_path.read_text(encoding="utf-8")
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    row_prefix = f"| `{project_name}` | `{version}` |"
    new_row = (
        f"| `{project_name}` | `{version}` | {preprocess} | "
        f"{total_images} | {total_boxes} | `{today_utc}` |"
    )

    lines = text.splitlines()
    replaced = False
    out_lines: list[str] = []
    for ln in lines:
        if ln.strip().startswith(row_prefix):
            out_lines.append(new_row)
            replaced = True
        else:
            out_lines.append(ln)

    if not replaced:
        inserted = False
        final_lines: list[str] = []
        for idx, ln in enumerate(out_lines):
            final_lines.append(ln)
            if (
                not inserted
                and ln.strip().startswith("| :---")
                and idx > 0
                and "Project Name" in out_lines[idx - 1]
            ):
                final_lines.append(new_row)
                inserted = True
        if not inserted:
            final_lines.extend(
                [
                    "",
                    "## Frozen Dataset Version Registry",
                    "",
                    "| Project Name | Version | Preprocess / Resize | Images | Boxes | Exported (UTC) |",
                    "| :--- | :--- | :--- | ---: | ---: | :--- |",
                    new_row,
                ]
            )
        out_lines = final_lines

    readme_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_json_write(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)


def validate_split_anti_leakage(
    splits: Mapping[str, Sequence[str]],
    *,
    time_block_map: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
    max_hamming: int = 4,
    expected_resolution: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Verify zero session/time_block crossover, `web_*` train-only, resolution match, and `dHash <= 4`."""
    group_splits: dict[str, set[str]] = defaultdict(set)
    hashes_by_split: dict[str, list[tuple[str, int]]] = defaultdict(list)
    mismatched_resolutions: list[dict[str, Any]] = []

    for split_name in ("train", "val", "test"):
        for raw_path in splits.get(split_name) or ():
            rel = str(raw_path).replace("\\", "/").strip()
            if not rel:
                continue
            grp = extract_session_group(rel, time_block_map=time_block_map)
            if grp == "web" and split_name != "train":
                raise ValueError(
                    f"web_* supplement frame {rel!r} must reside strictly in 'train', found in {split_name!r}"
                )
            group_splits[grp].add(split_name)
            if repo_root is not None:
                abs_img = (Path(repo_root).resolve() / rel).resolve()
                if abs_img.is_file():
                    if expected_resolution is not None:
                        img = cv2.imread(str(abs_img))
                        if img is not None:
                            h, w = img.shape[:2]
                            if (w, h) != tuple(expected_resolution):
                                mismatched_resolutions.append(
                                    {"path": rel, "width": w, "height": h}
                                )
                    hv = compute_dhash64(abs_img)
                    if hv is not None:
                        hashes_by_split[split_name].append((rel, hv))

    leaked_groups = {
        grp: sorted(sp_set)
        for grp, sp_set in group_splits.items()
        if grp != "web" and len(sp_set) > 1
    }
    if leaked_groups:
        raise ValueError(
            f"Anti-leakage violation: session/time_block groups span multiple splits: {leaked_groups}"
        )

    if mismatched_resolutions:
        raise ValueError(
            f"Resolution consistency check failed against {expected_resolution}: "
            f"{mismatched_resolutions[:5]}"
        )

    dup_pairs = (
        find_cross_split_dhash_duplicates(hashes_by_split, max_hamming=max_hamming)
        if hashes_by_split
        else []
    )
    if dup_pairs and repo_root is not None:
        dup_pairs = filter_stationary_cctv_distinct_traffic_pairs(
            dup_pairs,
            repo_root=Path(repo_root).resolve(),
            time_block_map=time_block_map,
        )
    if dup_pairs:
        raise ValueError(
            f"Cross-split dHash near-duplicate leakage detected ({len(dup_pairs)} pairs <= {max_hamming} bits)"
        )

    return {
        "leaked_groups": {},
        "cross_split_dhash_pairs": [],
        "mismatched_resolutions": [],
    }


def _sha256_text_lf_file(path: Path) -> str:
    """Hash a UTF-8 text file after normalizing CRLF/CR line endings to LF (`[REQ-014-04]`)."""
    raw_text = path.read_text(encoding="utf-8")
    norm_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(norm_text.encode("utf-8")).hexdigest()


def _validate_portable_data_yaml(data_yaml: Path) -> None:
    """Ensure `data.yaml` uses a portable repository-relative `path:` (`[REQ-014-04]`)."""
    if not data_yaml.is_file():
        return
    parsed = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict) or parsed.get("path") is None:
        return
    raw_p = str(parsed["path"]).strip().replace("\\", "/")
    segs = [s for s in raw_p.split("/") if s]
    if raw_p.startswith("/") or ":" in raw_p or ".." in segs:
        raise ValueError(
            f"Dataset data.yaml 'path' must be repository-relative for portable freezes, got {parsed['path']!r}"
        )


def _load_frames_provenance(ds_root: Path) -> dict[str, dict[str, Any]]:
    meta_file = ds_root / "annotations_meta.json"
    if not meta_file.is_file():
        return {}
    try:
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("frames"), dict):
            return raw["frames"]
    except (OSError, ValueError, TypeError):
        return {}
    return {}


def _load_sorted_split_entries(
    split_paths: Mapping[str, Path],
    ds_root: Path,
) -> dict[str, list[str]]:
    split_entries: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for sp_name in ("train", "val", "test"):
        sp_file = split_paths[sp_name]
        if sp_file.is_file():
            split_entries[sp_name] = sorted(
                ln.strip().replace("\\", "/")
                for ln in sp_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            )
    if not any(split_entries.values()):
        raise ValueError(f"No split entries found for dataset under {ds_root}")
    return split_entries


def _compute_dataset_manifest_state(
    ds_root: Path,
    root: Path,
    split_entries: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Compute both `v1` and `v2` hashes, validate label presence, and summarize provenance."""
    _, labels_dir, _, data_yaml, _, _ = _resolve_curation_layout(ds_root, root)
    _validate_portable_data_yaml(data_yaml)
    frames_meta = _load_frames_provenance(ds_root)

    yaml_sha_v1 = _sha256_file(data_yaml) if data_yaml.is_file() else ""
    yaml_sha_v2 = _sha256_text_lf_file(data_yaml) if data_yaml.is_file() else ""

    hasher_v1 = hashlib.sha256()
    hasher_v1.update(f"data.yaml:{yaml_sha_v1}\n".encode("utf-8"))

    manifest_rows: list[dict[str, Any]] = []
    canonical_v2_entries: list[dict[str, str]] = []
    unreviewed_eval: list[str] = []
    eval_total = 0
    eval_reviewed = 0
    train_auto_unreviewed = 0
    total_reviewed = 0

    for sp_name in ("train", "val", "test"):
        for img_rel in split_entries[sp_name]:
            img_abs = (root / img_rel).resolve()
            if not img_abs.is_file():
                raise FileNotFoundError(f"Split entry image missing: {img_rel}")
            lbl_abs = labels_dir / f"{img_abs.stem}.txt"
            if not lbl_abs.is_file():
                raise FileNotFoundError(
                    f"Split {sp_name!r} image {img_rel!r} is missing required label file: {lbl_abs.name}"
                )
            lbl_rel = lbl_abs.relative_to(root).as_posix()
            img_sha = _sha256_file(img_abs)
            lbl_sha_v1 = _sha256_file(lbl_abs)
            lbl_sha_v2 = _sha256_text_lf_file(lbl_abs)

            img_name = Path(img_rel).name
            fmeta = frames_meta.get(img_name) or {}
            label_source = str(fmeta.get("label_source") or "curated").strip().lower()
            reviewed = (
                bool(fmeta["reviewed"])
                if "reviewed" in fmeta
                else (label_source != "auto")
            )
            if reviewed:
                total_reviewed += 1
            human_reviewed = reviewed and label_source == "human"
            if sp_name in {"val", "test"}:
                eval_total += 1
                if human_reviewed:
                    eval_reviewed += 1
                else:
                    unreviewed_eval.append(img_name)
            elif label_source == "auto" and not reviewed:
                train_auto_unreviewed += 1

            row_entry = {
                "split": sp_name,
                "image_path": img_rel,
                "label_path": lbl_rel,
                "image_sha256": img_sha,
                "label_sha256": lbl_sha_v2,
                "label_source": label_source,
                "reviewed": reviewed,
                "human_reviewed": human_reviewed,
                "clip_id": fmeta.get("clip_id") or fmeta.get("source_video"),
                "source_video": fmeta.get("source_video"),
                "frame_index": fmeta.get("frame_index"),
                "t_sec": fmeta.get("t_sec"),
                "native_fps": fmeta.get("native_fps"),
                "sample_fps": fmeta.get("sample_fps"),
                "lighting_bucket": fmeta.get("lighting_bucket"),
                "time_of_day_subtag": fmeta.get("time_of_day_subtag"),
                "lighting_subtag": fmeta.get("lighting_subtag"),
                "sun_elevation_deg": fmeta.get("sun_elevation_deg"),
                "capture_time_utc": fmeta.get("capture_time_utc"),
                "time_source": fmeta.get("time_source"),
                "weather": fmeta.get("weather"),
                "split_group": fmeta.get("split_group"),
                "condition": fmeta.get("condition"),
            }
            manifest_rows.append(row_entry)
            canonical_v2_entries.append(
                {
                    "image_path": img_rel,
                    "image_sha256": img_sha,
                    "label_path": lbl_rel,
                    "label_sha256": lbl_sha_v2,
                    "split": sp_name,
                }
            )
            hasher_v1.update(
                f"{sp_name}|{img_rel}|{img_sha}|{lbl_sha_v1}\n".encode("utf-8")
            )

    canonical_v2_doc = {
        "data_yaml_lf_sha256": yaml_sha_v2,
        "entries": canonical_v2_entries,
        "manifest_hash_version": 2,
    }
    sha_v2 = hashlib.sha256(
        json.dumps(canonical_v2_doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    sha_v1 = hasher_v1.hexdigest()

    thesis_eval_ready = bool(
        len(split_entries["val"]) > 0
        and len(split_entries["test"]) > 0
        and len(unreviewed_eval) == 0
    )
    if thesis_eval_ready:
        quality_tier = "thesis_reviewed"
    elif train_auto_unreviewed > 0:
        quality_tier = "bootstrap_auto_only"
    else:
        quality_tier = "partial_splits"

    eval_ratio = round(eval_reviewed / eval_total, 4) if eval_total > 0 else 0.0
    total_cnt = len(manifest_rows)
    overall_ratio = round(total_reviewed / total_cnt, 4) if total_cnt > 0 else 0.0

    return {
        "sha_v1": sha_v1,
        "sha_v2": sha_v2,
        "data_yaml": data_yaml,
        "manifest_rows": manifest_rows,
        "unreviewed_eval": unreviewed_eval,
        "thesis_eval_ready": thesis_eval_ready,
        "quality_tier": quality_tier,
        "provenance": {
            "total_images": total_cnt,
            "total_reviewed": total_reviewed,
            "overall_reviewed_ratio": overall_ratio,
            "eval_total": eval_total,
            "eval_reviewed": eval_reviewed,
            "eval_human_reviewed_ratio": eval_ratio,
            "train_auto_unreviewed": train_auto_unreviewed,
        },
        "split_parameters": frames_meta.get("split_parameters", {}),
        "realized_split_ratios": frames_meta.get("realized_split_ratios", {}),
        "coverage_gaps": sorted(frames_meta.get("coverage_gaps", [])),
    }


def _compute_metadata_digest_state(ds_root: Path, root: Path, state: Mapping[str, Any]) -> dict[str, Any]:
    """Build the companion digest without changing the established v2 manifest digest."""
    frames = []
    for row in state["manifest_rows"]:
        frames.append(
            {
                "image_path": row["image_path"],
                "label_path": row["label_path"],
                "split": row["split"],
                "clip_id": row.get("clip_id"),
                "source_video": row.get("source_video"),
                "frame_index": row.get("frame_index"),
                "t_sec": row.get("t_sec"),
                "native_fps": row.get("native_fps"),
                "sample_fps": row.get("sample_fps"),
                "lighting_bucket": row.get("lighting_bucket"),
                "time_of_day_subtag": row.get("time_of_day_subtag"),
                "lighting_subtag": row.get("lighting_subtag"),
                "sun_elevation_deg": row.get("sun_elevation_deg"),
                "capture_time_utc": row.get("capture_time_utc"),
                "time_source": row.get("time_source"),
                "weather": row.get("weather"),
                "condition": row.get("condition"),
                "split_group": row.get("split_group"),
                "label_source": row.get("label_source"),
                "reviewed": row.get("reviewed"),
                "human_reviewed": row.get("human_reviewed"),
            }
        )
    sidecars = count_sidecar_manifest(ds_root / "counts")
    line_config = root / "configs" / "counting_lines.yaml"
    camera_registry = root / "configs" / "camera_registry.yaml"
    try:
        solar_library_version = version("astral")
    except PackageNotFoundError:
        solar_library_version = "not-installed"
    body = {
        "metadata_schema_version": 2,
        "config_version": "SPEC-016-M1",
        "class_order": {str(k): v for k, v in EXPECTED_CAMPUS_CLASSES.items()},
        "camera_registry_sha256": _sha256_file(camera_registry) if camera_registry.is_file() else None,
        "lighting_policy": {
            "version": "solar-elevation-buckets-v1",
            "solar_library": "Astral",
            "solar_library_version": solar_library_version,
            "solar_method": "geometric_no_refraction",
            "segment_seconds": 60,
            "sample_time": "segment_midpoint",
            "buckets": {"day_min_deg": 10, "high_sun_min_deg": 30, "civil_twilight_min_deg": -6},
            "weather_is_separate": True,
        },
        "split_parameters": state["split_parameters"],
        "realized_split_ratios": state["realized_split_ratios"],
        "coverage_gaps": state["coverage_gaps"],
        "line_config_sha256": _sha256_file(line_config) if line_config.is_file() else None,
        "frames": sorted(frames, key=lambda item: item["image_path"]),
        "count_event_sidecars": sidecars,
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {"body": body, "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}


def _link_or_copy_readonly(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        with contextlib.suppress(OSError):
            dst.chmod(stat.S_IWUSR | stat.S_IRUSR)
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
        with contextlib.suppress(OSError):
            dst.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def _create_immutable_freeze_snapshot(
    *,
    ds_root: Path,
    root: Path,
    data_yaml: Path,
    split_paths: Mapping[str, Path],
    manifest_payload: Mapping[str, Any],
) -> str:
    """Create a snapshot directory under `<datasets_dir>/.snapshots/<sha12>/` (`[REQ-014-05]`)."""
    sha12 = str(manifest_payload["manifest_sha256"])[:12]
    snap_base = ds_root.parent if ds_root != root else (ds_root / ".snapshots_store")
    snap_dir = snap_base / ".snapshots" / sha12
    snap_dir.mkdir(parents=True, exist_ok=True)

    if data_yaml.is_file():
        shutil.copy2(data_yaml, snap_dir / "data.yaml")
        with contextlib.suppress(OSError):
            (snap_dir / "data.yaml").chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    for sp_name, sp_file in split_paths.items():
        if sp_file.is_file():
            dst_sp = snap_dir / "splits" / f"{sp_name}.txt"
            dst_sp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp_file, dst_sp)
            with contextlib.suppress(OSError):
                dst_sp.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    for row in manifest_payload["entries"]:
        img_src = (root / row["image_path"]).resolve()
        lbl_src = (root / row["label_path"]).resolve()
        _link_or_copy_readonly(img_src, snap_dir / "images" / img_src.name)
        _link_or_copy_readonly(lbl_src, snap_dir / "labels" / lbl_src.name)

    meta_source = ds_root / "annotations_meta.json"
    if meta_source.is_file():
        shutil.copy2(meta_source, snap_dir / "annotations_meta.json")
    counts_source = ds_root / "counts"
    if counts_source.is_dir():
        for sidecar in counts_source.glob("*.csv"):
            _link_or_copy_readonly(sidecar, snap_dir / "counts" / sidecar.name)

    snap_manifest = snap_dir / "freeze_manifest.json"
    if snap_manifest.exists():
        with contextlib.suppress(OSError):
            snap_manifest.chmod(stat.S_IWUSR | stat.S_IRUSR)
    snap_manifest.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    with contextlib.suppress(OSError):
        snap_manifest.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    return snap_dir.relative_to(root).as_posix()


def freeze_dataset_version(
    dataset_dir: Path,
    *,
    repo_root: Path | None = None,
    max_hamming: int = 4,
    time_block_map: Mapping[str, str] | None = None,
    expected_resolution: tuple[int, int] | None = None,
    require_thesis_grade: bool = False,
    snapshot_on_freeze: bool = False,
) -> dict[str, Any]:
    """Validate anti-leakage, label presence, and eval review provenance, then freeze `v2` `manifest_sha256`."""
    ds_root, root = resolve_dataset_roots(dataset_dir, repo_root)
    _, _, split_paths, _, _, _ = _resolve_curation_layout(ds_root, root)
    split_entries = _load_sorted_split_entries(split_paths, ds_root)

    if time_block_map is None:
        frames_meta = _load_frames_provenance(ds_root)
        derived_map: dict[str, str] = {}
        for image_name, frame_meta in frames_meta.items():
            split_group = str(frame_meta.get("split_group") or "").strip()
            if split_group:
                derived_map[image_name] = split_group
                derived_map[Path(image_name).stem] = split_group
        time_block_map = derived_map or None

    validate_split_anti_leakage(
        split_entries,
        time_block_map=time_block_map,
        repo_root=root,
        max_hamming=max_hamming,
        expected_resolution=expected_resolution,
    )

    state = _compute_dataset_manifest_state(ds_root, root, split_entries)
    if state["unreviewed_eval"]:
        sample = ", ".join(state["unreviewed_eval"][:5])
        raise ValueError(
            f"Cannot freeze dataset: {len(state['unreviewed_eval'])} val/test evaluation frame(s) "
            f"lack individual human review ({sample}). Review val and test frames individually first."
        )
    if require_thesis_grade and not state["thesis_eval_ready"]:
        raise ValueError(
            "Dataset is not thesis-grade evaluation ready: requires non-empty val and test splits "
            "with 100% human-reviewed labels."
        )

    manifest_sha256 = state["sha_v2"]
    metadata_state = _compute_metadata_digest_state(ds_root, root, state)
    payload: dict[str, Any] = {
        "manifest_hash_version": 2,
        "manifest_sha256": manifest_sha256,
        "metadata_hash_version": 2,
        "metadata_sha256": metadata_state["sha256"],
        "metadata": metadata_state["body"],
        "dataset_dir": ds_root.relative_to(root).as_posix(),
        "total_images": len(state["manifest_rows"]),
        "splits": {k: len(v) for k, v in split_entries.items()},
        "quality_tier": state["quality_tier"],
        "thesis_eval_ready": False,
        "provenance": state["provenance"],
        "snapshot_dir": None,
        "entries": state["manifest_rows"],
    }
    manifest_file = ds_root / "freeze_manifest.json"
    previous_manifest = manifest_file.read_bytes() if manifest_file.is_file() else None
    try:
        _atomic_json_write(manifest_file, payload)
        verified = verify_dataset_manifest(
            ds_root,
            expected_sha256=manifest_sha256,
            repo_root=root,
            require_thesis_grade=bool(require_thesis_grade),
        )
        if verified["metadata_sha256"] != metadata_state["sha256"]:
            raise ValueError("Freeze read-back metadata_sha256 mismatch.")
        payload["thesis_eval_ready"] = bool(verified["thesis_eval_ready"])
        if snapshot_on_freeze:
            payload["snapshot_dir"] = _create_immutable_freeze_snapshot(
                ds_root=ds_root,
                root=root,
                data_yaml=state["data_yaml"],
                split_paths=split_paths,
                manifest_payload=payload,
            )
        _atomic_json_write(manifest_file, payload)
        verified = verify_dataset_manifest(
            ds_root,
            expected_sha256=manifest_sha256,
            repo_root=root,
            require_thesis_grade=bool(require_thesis_grade),
        )
        if bool(payload["thesis_eval_ready"]) != bool(verified["thesis_eval_ready"]):
            raise ValueError("Freeze read-back thesis_eval_ready state mismatch.")
    except Exception:
        if previous_manifest is None:
            with contextlib.suppress(OSError):
                manifest_file.unlink()
        else:
            fd_restore, restore_name = tempfile.mkstemp(
                prefix=".freeze-manifest-restore-", suffix=".tmp", dir=ds_root
            )
            with os.fdopen(fd_restore, "wb") as handle:
                handle.write(previous_manifest)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(restore_name, manifest_file)
        raise
    return payload


def verify_dataset_manifest(
    dataset_dir: Path,
    *,
    expected_sha256: str | None = None,
    repo_root: Path | None = None,
    require_thesis_grade: bool = False,
    allow_legacy_v1: bool = False,
) -> dict[str, Any]:
    """Recompute and verify a frozen dataset's `manifest_sha256` (`v1` or `v2`) before train/eval (`[REQ-014-01]`)."""
    ds_root, root = resolve_dataset_roots(dataset_dir, repo_root)
    _, _, split_paths, _, _, _ = _resolve_curation_layout(ds_root, root)
    split_entries = _load_sorted_split_entries(split_paths, ds_root)
    state = _compute_dataset_manifest_state(ds_root, root, split_entries)

    manifest_file = ds_root / "freeze_manifest.json"
    stored_ver: int | None = None
    stored_sha = ""
    if not manifest_file.is_file():
        raise ValueError(f"Frozen dataset manifest is missing: {manifest_file}")
    raw_doc = json.loads(manifest_file.read_text(encoding="utf-8"))
    stored_ver = int(raw_doc.get("manifest_hash_version", 1))
    stored_sha = str(raw_doc.get("manifest_sha256") or "").strip().lower()
    if stored_ver not in {1, 2}:
        raise ValueError(f"Unsupported manifest_hash_version={stored_ver}.")
    if stored_ver == 1 and not allow_legacy_v1:
        raise ValueError("Legacy v1 manifest requires explicit allow_legacy_v1=True.")
    if not re.fullmatch(r"[0-9a-f]{64}", stored_sha):
        raise ValueError("freeze_manifest.json manifest_sha256 is missing or malformed.")

    target_sha = str(expected_sha256 or stored_sha).strip().lower()
    if not target_sha:
        raise ValueError(
            f"Cannot verify dataset manifest under {ds_root}: missing expected_sha256 and freeze_manifest.json."
        )
    if expected_sha256 and stored_sha != target_sha:
        raise ValueError(
            f"Frozen dataset manifest_sha256 mismatch between database ({target_sha}) "
            f"and freeze_manifest.json ({stored_sha})."
        )

    recomputed = state["sha_v2"] if stored_ver == 2 else state["sha_v1"]
    matched_ver = stored_ver
    verified = recomputed == target_sha

    if not verified:
        raise ValueError(
            f"Frozen dataset manifest_sha256 mismatch (files modified or tampered after freeze): "
            f"expected {target_sha}, recomputed {state['sha_v2']}."
        )
    stored_metadata_sha = str(raw_doc.get("metadata_sha256") or "").strip().lower()
    metadata_hash_version = int(raw_doc.get("metadata_hash_version", 1))
    if metadata_hash_version not in {1, 2}:
        raise ValueError(f"Unsupported metadata_hash_version={metadata_hash_version}.")
    metadata_state = _compute_metadata_digest_state(ds_root, root, state)
    if stored_metadata_sha:
        if not re.fullmatch(r"[0-9a-f]{64}", stored_metadata_sha):
            raise ValueError("freeze_manifest.json metadata_sha256 is malformed.")
        if stored_metadata_sha != metadata_state["sha256"]:
            raise ValueError(
                "Frozen dataset metadata_sha256 mismatch (metadata or sidecars changed after freeze)."
            )
        body_digest = hashlib.sha256(
            json.dumps(raw_doc.get("metadata"), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if raw_doc.get("metadata") is None or body_digest != stored_metadata_sha:
            raise ValueError("freeze_manifest.json metadata body does not match metadata_sha256.")
    if require_thesis_grade and (
        matched_ver != 2
        or metadata_hash_version != 2
        or not stored_metadata_sha
        or not state["thesis_eval_ready"]
    ):
        raise ValueError(
            "Dataset failed thesis-grade verification: requires v2 manifest and metadata digest, "
            "non-empty val/test splits, and individually human-reviewed labels."
        )

    return {
        "verified": True,
        "manifest_sha256": target_sha,
        "manifest_hash_version": matched_ver,
        "metadata_sha256": stored_metadata_sha or None,
        "metadata_hash_version": metadata_hash_version if stored_metadata_sha else None,
        "total_images": len(state["manifest_rows"]),
        "thesis_eval_ready": bool(
            matched_ver == 2
            and metadata_hash_version == 2
            and stored_metadata_sha
            and state["thesis_eval_ready"]
        ),
        "quality_tier": state["quality_tier"],
        "provenance": state["provenance"],
    }
