"""Dataset preparation utility for the UCSY Campus6 dataset.

Supports:
1. Sampling frames from recorded `.mp4` clips at a configurable `sample_fps` (`2`–`5` FPS)
   into `data/interim/frames/<session>/` with provenance filenames
   `<camera>_<YYYYMMDD>_<clip>_f<frame_idx:06d>.jpg` and repo-relative POSIX paths (`[REQ-CVA-05]`).
2. Grouping frames by recording session or video clip so near-identical consecutive frames
   never leak across `train`, `val`, and `test` splits (Slide 27 & Slide 34).
3. Restricting supplementary `web_*` images strictly to `splits/train.txt`.
4. Writing deterministic `splits/train.txt`, `splits/val.txt`, and `splits/test.txt` manifests
   according to the 64% / 20% / 16% target ratios (1,920 / 600 / 480 at 3,000 images).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Dict, Iterable, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
CLIP_OR_SESSION_PATTERN = re.compile(r"^(?P<prefix>[A-Za-z0-9]+_[0-9]{8}_[A-Za-z0-9]+)")
_VLC_FILENAME_PATTERN = re.compile(
    r"vlc-record-(?P<yyyy>\d{4})-(?P<mm>\d{2})-(?P<dd>\d{2})-(?P<time>\d{2}h\d{2}m\d{2}s)"
)
_SESSION_DATE_PATTERN = re.compile(r"(?P<yyyy>\d{4})[-_]?(?P<mm>\d{2})[-_]?(?P<dd>\d{2})")
_NON_ALNUM_PATTERN = re.compile(r"[^A-Za-z0-9]+")


def _sanitize_token(raw: str, fallback: str) -> str:
    cleaned = _NON_ALNUM_PATTERN.sub("", raw)
    return cleaned if cleaned else fallback


def parse_clip_metadata(
    video_path: Path,
    *,
    default_camera: str = "gateA",
    default_date: str | None = None,
    clip_tag: str | None = None,
) -> Tuple[str, str, str]:
    """Derive alphanumeric `(camera, yyyymmdd, clip_id)` tokens for provenance naming.

    Examples:
        `vlc-record-2022-05-17-16h57m24s-rtsp___...mp4` -> `('gateA', '20220517', '16h57m24s')`
    """
    cam_token = _sanitize_token(default_camera, "gateA")
    stem = video_path.stem

    ymd = default_date
    derived_clip = clip_tag

    vlc_match = _VLC_FILENAME_PATTERN.search(stem)
    if vlc_match:
        if not ymd:
            ymd = f"{vlc_match.group('yyyy')}{vlc_match.group('mm')}{vlc_match.group('dd')}"
        if not derived_clip:
            derived_clip = vlc_match.group("time")

    if not ymd:
        parent_match = _SESSION_DATE_PATTERN.search(str(video_path.parent.name))
        if parent_match:
            ymd = (
                f"{parent_match.group('yyyy')}"
                f"{parent_match.group('mm')}"
                f"{parent_match.group('dd')}"
            )
        else:
            stem_date = _SESSION_DATE_PATTERN.search(stem)
            ymd = (
                f"{stem_date.group('yyyy')}{stem_date.group('mm')}{stem_date.group('dd')}"
                if stem_date
                else "19700101"
            )

    if not re.fullmatch(r"\d{8}", ymd):
        ymd_digits = re.sub(r"\D", "", ymd)
        ymd = ymd_digits[:8] if len(ymd_digits) >= 8 else "19700101"

    clip_token = _sanitize_token(derived_clip or stem, "clip01")
    return cam_token, ymd, clip_token


def extract_frames_from_video(
    video_path: Path,
    output_dir: Path,
    *,
    sample_fps: float = 2.0,
    camera: str = "gateA",
    session_date: str | None = None,
    clip_tag: str | None = None,
    repo_root: Path | None = None,
    jpeg_quality: int = 95,
    max_frames: int | None = None,
) -> List[str]:
    """Sample frames from `video_path` at `sample_fps` and return repo-relative POSIX paths.

    Uses `cap.grab()` on skipped frames and `cap.retrieve()` only on stride frames so
    memory stays O(1) and non-sampled frames skip full BGR decoding.
    """
    if sample_fps <= 0.0:
        raise ValueError(f"sample_fps must be positive, got {sample_fps}")

    src_path = Path(video_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Video clip not found: {src_path}")

    root = (Path(repo_root) if repo_root is not None else REPO_ROOT).resolve()
    out_dir_resolved = Path(output_dir).resolve()
    try:
        out_dir_resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"output_dir ({out_dir_resolved}) must sit inside repo_root ({root}) "
            "to guarantee relative paths."
        ) from exc

    import cv2  # Lazy import so manifest-only callers do not require OpenCV at import time

    out_dir_resolved.mkdir(parents=True, exist_ok=True)
    cam_token, ymd, clip_token = parse_clip_metadata(
        src_path,
        default_camera=camera,
        default_date=session_date,
        clip_tag=clip_tag,
    )

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video clip with OpenCV: {src_path}")

    saved_rel_paths: List[str] = []
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0.0 or native_fps > 240.0:
            native_fps = 25.0

        stride = max(1, round(native_fps / sample_fps))
        frame_idx = 0

        while True:
            grabbed = cap.grab()
            if not grabbed:
                break

            if frame_idx % stride == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                filename = f"{cam_token}_{ymd}_{clip_token}_f{frame_idx:06d}.jpg"
                dest = out_dir_resolved / filename
                wrote = cv2.imwrite(
                    str(dest),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
                )
                if not wrote:
                    raise RuntimeError(f"Failed to write extracted frame: {dest}")

                saved_rel_paths.append(dest.relative_to(root).as_posix())
                if max_frames is not None and len(saved_rel_paths) >= max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()

    return saved_rel_paths


def extract_session_frames(
    session_dir: Path,
    output_dir: Path,
    *,
    sample_fps: float = 2.0,
    camera: str = "gateA",
    repo_root: Path | None = None,
    max_frames_per_clip: int | None = None,
) -> List[str]:
    """Extract sampled frames across all chronologically sorted `.mp4` clips in `session_dir`."""
    src_dir = Path(session_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Session video directory not found: {src_dir}")

    clips = sorted(src_dir.glob("*.mp4"))
    if not clips:
        raise ValueError(f"No .mp4 clips found in {src_dir}")

    all_paths: List[str] = []
    for idx, clip_path in enumerate(clips, start=1):
        clip_paths = extract_frames_from_video(
            clip_path,
            output_dir,
            sample_fps=sample_fps,
            camera=camera,
            clip_tag=f"clip{idx:02d}",
            repo_root=repo_root,
            max_frames=max_frames_per_clip,
        )
        all_paths.extend(clip_paths)
    return all_paths


def extract_group_key(image_path: str) -> str:
    """Extract the session/clip group key from a frame path or filename.

    Examples:
        `data/datasets/campus6/images/gateA_20220517_clip01_f000001.jpg` -> `gateA_20220517_clip01`
        `data/datasets/campus6/images/web_bicycle_0001.jpg` -> `web`
    """
    stem = Path(image_path).stem
    if stem.startswith("web_"):
        return "web"
    match = CLIP_OR_SESSION_PATTERN.match(stem)
    if match:
        return match.group("prefix")
    parts = stem.split("_f")
    return parts[0] if len(parts) > 1 else stem


def assign_splits_by_group(
    image_paths: Sequence[str],
    ratios: Tuple[float, float, float] = (0.64, 0.20, 0.16),
) -> Dict[str, List[str]]:
    """Assign frame paths to `train`, `val`, and `test` without session/clip leakage.

    - All `web_*` images are placed exclusively in `train`.
    - Non-web groups (sessions/clips) are sorted chronologically and partitioned into
      contiguous `train`, `val`, and `test` blocks so no clip spans multiple splits.
    """
    train_ratio, val_ratio, _ = ratios
    groups: Dict[str, List[str]] = defaultdict(list)
    web_images: List[str] = []

    for path in sorted(image_paths):
        key = extract_group_key(path)
        if key == "web":
            web_images.append(path)
        else:
            groups[key].append(path)

    sorted_keys = sorted(groups.keys())
    n_groups = len(sorted_keys)

    splits: Dict[str, List[str]] = {"train": list(web_images), "val": [], "test": []}
    if n_groups == 0:
        return splits

    if n_groups == 1:
        splits["train"].extend(groups[sorted_keys[0]])
        return splits

    if n_groups == 2:
        splits["train"].extend(groups[sorted_keys[0]])
        splits["val"].extend(groups[sorted_keys[1]])
        return splits

    # Partition >= 3 chronological groups into train, val, and test (at least 1 group in val & test)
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


def write_split_manifests(
    dataset_dir: Path,
    splits: Dict[str, Iterable[str]],
) -> None:
    """Write `splits/train.txt`, `splits/val.txt`, and `splits/test.txt` under `dataset_dir`."""
    (dataset_dir / "images").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "labels").mkdir(parents=True, exist_ok=True)
    splits_dir = dataset_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        lines = [line.strip() for line in splits.get(split_name, []) if line.strip()]
        out_path = splits_dir / f"{split_name}.txt"
        content = "\n".join(lines) + ("\n" if lines else "")
        out_path.write_text(content, encoding="utf-8")


def check_local_raw_assets(repo_root: Path | None = None) -> dict[str, object]:
    """Inspect optional gitignored local raw media under `data/raw/video_records/2022-05-17_pm`."""
    root = (Path(repo_root) if repo_root is not None else REPO_ROOT).resolve()
    raw_session_dir = root / "data" / "raw" / "video_records" / "2022-05-17_pm"
    if not raw_session_dir.is_dir():
        return {"has_local_raw": False, "unique_clip_count": 0, "errors": []}

    mp4_files = sorted(raw_session_dir.glob("*.mp4"))
    errors: list[str] = []
    if len(mp4_files) != 22:
        errors.append(f"Expected 22 unique RTSP clips under {raw_session_dir}, found {len(mp4_files)}.")
    for f in mp4_files:
        if "192_1.168.10.2" in f.name:
            errors.append(f"Duplicate malformed RTSP clip detected: {f.name}")
    return {
        "has_local_raw": True,
        "unique_clip_count": len(mp4_files),
        "errors": errors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for frame extraction (`extract`) and split generation (`split`)."""
    parser = argparse.ArgumentParser(
        prog="prepare_dataset",
        description="Extract sampled frames from campus gate videos and build leakage-free splits.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="Sample JPEG frames from a video clip or session folder.")
    src_grp = p_extract.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--video", type=Path, help="Single .mp4 clip to extract.")
    src_grp.add_argument("--session-dir", type=Path, help="Folder of chronological .mp4 clips.")
    p_extract.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination folder inside repo (e.g. data/interim/frames/2022-05-17_pm).",
    )
    p_extract.add_argument("--fps", type=float, default=2.0, help="Target sampling FPS (default: 2.0).")
    p_extract.add_argument("--camera", default="gateA", help="Camera short tag (default: gateA).")
    p_extract.add_argument("--clip-tag", default=None, help="Optional clip tag override (single --video).")
    p_extract.add_argument(
        "--condition",
        choices=["day", "night", "crowded", "morning", "evening"],
        default=None,
        help="Optional environmental condition token appended to clip provenance.",
    )
    p_extract.add_argument("--max-frames", type=int, default=None, help="Optional cap per clip.")
    p_extract.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for relative paths.")

    p_split = sub.add_parser("split", help="Generate splits/{train,val,test}.txt without clip leakage.")
    p_split.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPO_ROOT / "data" / "datasets" / "campus6",
        help="Dataset directory containing splits/ (default: data/datasets/campus6).",
    )
    p_split.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Directory of images to scan (defaults to <dataset-dir>/images).",
    )
    p_split.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for relative paths.")

    p_ingest = sub.add_parser(
        "ingest-export",
        help="Ingest a YOLOv8 export, remap classes to COCO-aligned Campus6 0..5, and rebuild session splits.",
    )
    p_ingest.add_argument("--export-dir", type=Path, required=True, help="Extracted YOLOv8 export directory.")
    p_ingest.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPO_ROOT / "data" / "datasets" / "campus6",
        help="Target canonical dataset directory (default: data/datasets/campus6).",
    )
    p_ingest.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for relative paths.")
    p_ingest.add_argument("--project-name", default=None, help="Frozen annotation project name for data/README.md.")
    p_ingest.add_argument("--dataset-version", default=None, help="Frozen dataset version (e.g. v1) for data/README.md.")
    p_ingest.add_argument(
        "--preprocess",
        default="Auto-Orient + Resize 640x640",
        help="Preprocessing note recorded in Frozen Dataset Version Registry.",
    )
    p_ingest.add_argument("--readme-path", type=Path, default=None, help="Optional override path to data/README.md.")

    p_profile = sub.add_parser(
        "profile",
        help="Run the single-pass 6-Point Dataset Health Check and emit JSON + thesis Markdown reports.",
    )
    p_profile.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPO_ROOT / "data" / "datasets" / "campus6",
        help="Dataset directory to profile (default: data/datasets/campus6).",
    )
    p_profile.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for relative paths.")
    p_profile.add_argument("--report-json", type=Path, default=None, help="Output JSON report path.")
    p_profile.add_argument("--report-md", type=Path, default=None, help="Output Markdown report path.")
    p_profile.add_argument("--no-dhash", action="store_true", help="Skip image decoding for 64-bit dHash check.")
    p_profile.add_argument("--max-hamming", type=int, default=4, help="Max dHash Hamming distance for duplicates.")

    p_check = sub.add_parser(
        "check-local",
        help="Verify optional gitignored local raw videos without failing clean-clone CI.",
    )
    p_check.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root.")

    p_aug = sub.add_parser(
        "augment-weather",
        help="Generate deterministic night/fog/rain training copies strictly inside splits/train.txt.",
    )
    p_aug.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPO_ROOT / "data" / "datasets" / "campus6",
        help="Target dataset directory (default: data/datasets/campus6).",
    )
    p_aug.add_argument(
        "--conditions",
        default="night,fog,rain",
        help="Comma-separated synthetic weather conditions (default: night,fog,rain).",
    )
    p_aug.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_aug.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root.")

    args = parser.parse_args(argv)
    root = Path(args.repo_root).resolve()

    if args.command == "check-local":
        res = check_local_raw_assets(root)
        print(json.dumps(res, indent=2))
        return 1 if res["errors"] else 0

    if args.command == "augment-weather":
        from video_analytics.dataset.weather_augment import augment_train_split_all_weather

        conds = [c.strip() for c in str(args.conditions).split(",") if c.strip()]
        summary = augment_train_split_all_weather(
            args.dataset_dir,
            repo_root=root,
            conditions=conds,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "extract":
        if args.video is not None:
            effective_tag = args.clip_tag
            if args.condition:
                effective_tag = f"{effective_tag or args.video.stem}{args.condition.capitalize()}"
            saved = extract_frames_from_video(
                args.video,
                args.output_dir,
                sample_fps=args.fps,
                camera=args.camera,
                clip_tag=effective_tag,
                repo_root=root,
                max_frames=args.max_frames,
            )
        else:
            saved = extract_session_frames(
                args.session_dir,
                args.output_dir,
                sample_fps=args.fps,
                camera=args.camera,
                repo_root=root,
                max_frames_per_clip=args.max_frames,
            )
        print(f"Extracted {len(saved)} frames into {Path(args.output_dir).resolve().relative_to(root).as_posix()}.")
        return 0

    if args.command == "ingest-export":
        from video_analytics.dataset.curation import ingest_yolo_export

        summary = ingest_yolo_export(
            args.export_dir,
            args.dataset_dir,
            repo_root=root,
            project_name=args.project_name,
            dataset_version=args.dataset_version,
            preprocess_note=args.preprocess,
            readme_path=args.readme_path,
        )
        print(
            f"Ingested {summary['ingested_images']} images ({summary['total_boxes']} boxes): "
            f"train={summary['splits']['train']}, val={summary['splits']['val']}, test={summary['splits']['test']}."
        )
        return 0

    if args.command == "profile":
        from video_analytics.dataset.curation import profile_dataset, render_profile_markdown

        ds_dir = Path(args.dataset_dir).resolve()
        out_json = Path(args.report_json) if args.report_json is not None else (ds_dir / "profile_report.json")
        out_md = Path(args.report_md) if args.report_md is not None else (ds_dir / "profile_report.md")
        report = profile_dataset(
            ds_dir,
            repo_root=root,
            compute_image_hashes=not args.no_dhash,
            max_hamming=args.max_hamming,
        )
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        out_md.write_text(render_profile_markdown(report), encoding="utf-8")
        print(
            f"Profiled {report['total_images']} images ({report['total_boxes']} boxes) -> "
            f"{out_json.name}, {out_md.name}."
        )
        return 0

    images_dir = (Path(args.images_dir) if args.images_dir is not None else (Path(args.dataset_dir) / "images")).resolve()
    images_dir.mkdir(parents=True, exist_ok=True)
    image_files = sorted(
        p.resolve().relative_to(root).as_posix()
        for ext in ("*.jpg", "*.jpeg", "*.png")
        for p in images_dir.glob(ext)
    )
    splits = assign_splits_by_group(image_files)
    write_split_manifests(Path(args.dataset_dir), splits)
    print(
        f"Wrote split manifests: train={len(splits['train'])}, "
        f"val={len(splits['val'])}, test={len(splits['test'])}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
