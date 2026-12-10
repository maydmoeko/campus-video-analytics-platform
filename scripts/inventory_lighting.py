#!/usr/bin/env python3
"""Create a read-only clip/segment lighting inventory without decoding frames.

The inventory reads sidecar/configuration files and asks ffprobe for container
metadata only. It never extracts, copies, or decodes video frames. A candidate
solar bucket is always emitted when the inputs permit calculation; the verified
bucket remains ``unverified`` until both clip time and camera coordinates have
trusted provenance.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Any
from zoneinfo import ZoneInfo

try:
    import yaml
except ImportError:  # pragma: no cover - project dependency, optional for a clear CLI error
    yaml = None  # type: ignore[assignment]

try:
    from astral import Observer
    from astral.sun import elevation as solar_elevation
except ImportError:  # pragma: no cover - gives a useful CLI message
    Observer = None  # type: ignore[assignment,misc]
    solar_elevation = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:  # pragma: no cover - project dependency, optional for metadata probe
    cv2 = None  # type: ignore[assignment]


SEGMENT_SECONDS = 60
VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".mkv", ".avi"}
VLC_TIME_RE = re.compile(
    r"(?P<year>20\d{2})-(?P<month>\d{2})-(?P<day>\d{2})-"
    r"(?P<hour>\d{2})h(?P<minute>\d{2})m(?P<second>\d{2})s"
)
CSV_FIELDS = (
    "clip_id",
    "source_video",
    "segment_id",
    "segment_start_sec",
    "segment_end_sec",
    "segment_midpoint_sec",
    "duration_sec",
    "start_utc",
    "capture_time_utc",
    "time_source",
    "time_verified",
    "ntp_offset_ms",
    "camera_id",
    "camera_timezone",
    "latitude",
    "longitude",
    "coordinates_verified",
    "coordinate_precision",
    "sun_elevation_deg",
    "lighting_bucket",
    "lighting_subtag",
    "candidate_bucket",
    "candidate_subtag",
    "weather",
    "native_fps",
    "resolution",
    "recorder_version",
    "registry_version",
    "solar_library",
    "solar_library_version",
    "solar_method",
    "lighting_policy_version",
    "coverage_eligible",
    "unverified_reason",
)


def _load_mapping(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is missing; run `make install` and invoke this script with `.venv/bin/python`.")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        result = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if result.tzinfo is None:
        return None
    return result.astimezone(timezone.utc)


def _sidecar_for(video: Path) -> Path | None:
    candidates = (video.with_suffix(video.suffix + ".meta.json"), video.with_suffix(".meta.json"))
    return next((path for path in candidates if path.is_file()), None)


def _ffprobe(video: Path) -> dict[str, Any]:
    executable = shutil.which("ffprobe")
    if not executable:
        return _opencv_metadata(video)
    command = [
        executable,
        "-v",
        "error",
        "-show_entries",
        "format=duration:format_tags=creation_time:stream=codec_type,avg_frame_rate,r_frame_rate,width,height",
        "-of",
        "json",
        str(video),
    ]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
        payload = json.loads(completed.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError):
        return _opencv_metadata(video)
    fmt = payload.get("format") or {}
    streams = payload.get("streams") or []
    video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
    duration = _positive_float(fmt.get("duration"))
    fps = _fraction(video_stream.get("avg_frame_rate")) or _fraction(video_stream.get("r_frame_rate"))
    width, height = video_stream.get("width"), video_stream.get("height")
    metadata = {
        "duration_sec": duration,
        "creation_time": (fmt.get("tags") or {}).get("creation_time"),
        "native_fps": fps,
        "resolution": f"{width}x{height}" if width and height else None,
    }
    if metadata["duration_sec"] is None or metadata["native_fps"] is None:
        fallback = _opencv_metadata(video)
        for key, value in fallback.items():
            if metadata.get(key) is None:
                metadata[key] = value
    return metadata


def _opencv_metadata(video: Path) -> dict[str, Any]:
    """Read container properties only; never call read(), grab(), or retrieve()."""
    if cv2 is None:
        return {}
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            return {}
        fps = _positive_float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = _positive_float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return {
            "duration_sec": frame_count / fps if frame_count and fps else None,
            "native_fps": fps,
            "resolution": f"{width}x{height}" if width and height else None,
        }
    finally:
        capture.release()


def _fraction(value: Any) -> float | None:
    if not isinstance(value, str) or "/" not in value:
        return _positive_float(value)
    numerator, denominator = value.split("/", 1)
    try:
        return _positive_float(float(numerator) / float(denominator))
    except (ValueError, ZeroDivisionError):
        return None


def _positive_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def _filename_time(video: Path, tz: ZoneInfo) -> datetime | None:
    match = VLC_TIME_RE.search(video.name)
    if not match:
        return None
    try:
        local = datetime(
            int(match["year"]), int(match["month"]), int(match["day"]),
            int(match["hour"]), int(match["minute"]), int(match["second"]), tzinfo=tz,
        )
    except ValueError:
        return None
    return local.astimezone(timezone.utc)


def _lighting(elevation_deg: float) -> tuple[str, str]:
    if elevation_deg >= 30:
        return "day", "high_sun"
    if elevation_deg >= 10:
        return "day", "low_sun"
    if elevation_deg >= -6:
        return "low_light", "twilight"
    return "low_light", "night"


def _resolve_camera(
    sidecar: dict[str, Any], video: Path, root: Path, registry: dict[str, Any]
) -> tuple[str | None, dict[str, Any]]:
    cameras = registry.get("cameras") or {}
    camera_id = sidecar.get("camera_id")
    if camera_id in cameras:
        return str(camera_id), cameras[camera_id]
    try:
        relative = video.relative_to(root).as_posix()
    except ValueError:
        relative = video.as_posix()
    for configured_id, entry in cameras.items():
        for configured_root in entry.get("default_for_roots", []):
            if relative.startswith(str(configured_root).rstrip("/") + "/"):
                return str(configured_id), entry
    return None, {}


def inventory_video(video: Path, root: Path, registry: dict[str, Any], registry_path: Path) -> list[dict[str, Any]]:
    relative_path = video.relative_to(root).as_posix()
    sidecar_path = _sidecar_for(video)
    sidecar: dict[str, Any] = {}
    if sidecar_path:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not isinstance(sidecar, dict):
            raise ValueError(f"Expected JSON object in {sidecar_path}")
    metadata = _ffprobe(video)
    camera_id, camera = _resolve_camera(sidecar, video, root, registry)
    tz_name = str(camera.get("timezone") or "Asia/Yangon")
    tz = ZoneInfo(tz_name)

    start = _parse_utc(sidecar.get("start_utc"))
    time_source = str(sidecar.get("time_source") or "").strip() or None
    if start is None and metadata.get("creation_time"):
        start = _parse_utc(metadata["creation_time"])
        if start is not None:
            time_source = "container"
    if start is None:
        start = _filename_time(video, tz)
        if start is not None:
            time_source = "filename"
    if start is None:
        time_source = time_source or "missing"

    explicit_time_verified = sidecar.get("time_verified") is True
    time_verified = bool(start and (time_source == "ntp_synced" or explicit_time_verified))
    duration = _positive_float(sidecar.get("duration_sec")) or metadata.get("duration_sec")
    if duration is None:
        return []

    latitude = _bounded_float(camera.get("latitude"), -90, 90)
    longitude = _bounded_float(camera.get("longitude"), -180, 180)
    coords_verified = camera.get("coordinates_verified") is True
    observer = Observer(latitude=latitude, longitude=longitude) if Observer and latitude is not None and longitude is not None else None
    try:
        solar_version = version("astral")
    except PackageNotFoundError:
        solar_version = "not-installed"

    clip_id = str(sidecar.get("clip_id") or video.stem)
    fps = _positive_float(sidecar.get("native_fps")) or metadata.get("native_fps")
    resolution = sidecar.get("resolution") or metadata.get("resolution")
    weather = sidecar.get("weather") or ""
    recorder_version = sidecar.get("recorder_version") or ""
    rows: list[dict[str, Any]] = []
    segment_count = max(1, int((duration + SEGMENT_SECONDS - 1e-9) // SEGMENT_SECONDS))
    for segment_id in range(segment_count):
        begin = segment_id * SEGMENT_SECONDS
        end = min(float(duration), (segment_id + 1) * SEGMENT_SECONDS)
        midpoint = (begin + end) / 2.0
        capture_time = start + timedelta(seconds=midpoint) if start else None
        elevation = None
        candidate_bucket = candidate_subtag = ""
        if observer is not None and capture_time is not None and solar_elevation is not None:
            # Use geometric elevation so the thresholds align with the USNO
            # geometric civil-twilight convention.
            elevation = float(solar_elevation(observer, capture_time, with_refraction=False))
            candidate_bucket, candidate_subtag = _lighting(elevation)
        reasons = []
        if start is None:
            reasons.append("missing_capture_time")
        elif not time_verified:
            reasons.append(f"time_source_{time_source or 'unknown'}_not_verified")
        if camera_id is None:
            reasons.append("camera_id_unresolved")
        elif not coords_verified:
            reasons.append("camera_coordinates_provisional")
        if elevation is None:
            reasons.append("solar_elevation_unavailable")
        eligible = not reasons and bool(candidate_bucket)
        rows.append({
            "clip_id": clip_id,
            "source_video": relative_path,
            "segment_id": segment_id,
            "segment_start_sec": f"{begin:.3f}",
            "segment_end_sec": f"{end:.3f}",
            "segment_midpoint_sec": f"{midpoint:.3f}",
            "duration_sec": f"{duration:.3f}",
            "start_utc": start.isoformat().replace("+00:00", "Z") if start else "",
            "capture_time_utc": capture_time.isoformat().replace("+00:00", "Z") if capture_time else "",
            "time_source": time_source or "missing",
            "time_verified": str(time_verified).lower(),
            "ntp_offset_ms": sidecar.get("ntp_offset_ms", ""),
            "camera_id": camera_id or "",
            "camera_timezone": tz_name,
            "latitude": latitude if latitude is not None else "",
            "longitude": longitude if longitude is not None else "",
            "coordinates_verified": str(coords_verified).lower(),
            "coordinate_precision": camera.get("coordinate_precision", ""),
            "sun_elevation_deg": f"{elevation:.4f}" if elevation is not None else "",
            "lighting_bucket": candidate_bucket if eligible else "unverified",
            "lighting_subtag": candidate_subtag if eligible else "unverified",
            "candidate_bucket": candidate_bucket,
            "candidate_subtag": candidate_subtag,
            "weather": weather,
            "native_fps": fps or "",
            "resolution": resolution or "",
            "recorder_version": recorder_version,
            "registry_version": registry.get("registry_version", ""),
            "solar_library": "Astral",
            "solar_library_version": solar_version,
            "solar_method": "geometric_no_refraction",
            "lighting_policy_version": "solar-elevation-buckets-v1",
            "coverage_eligible": str(eligible).lower(),
            "unverified_reason": ";".join(reasons),
        })
    return rows


def _bounded_float(value: Any, minimum: float, maximum: float) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and minimum <= result <= maximum else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/datasets/video_records"))
    parser.add_argument("--registry", type=Path, default=Path("configs/camera_registry.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/reports/lighting_inventory.csv"))
    args = parser.parse_args(argv)
    root = Path.cwd().resolve()
    input_dir = args.input_dir if args.input_dir.is_absolute() else root / args.input_dir
    registry_path = args.registry if args.registry.is_absolute() else root / args.registry
    output_path = args.output if args.output.is_absolute() else root / args.output
    if yaml is None:
        print("PyYAML is missing; run `make install` and invoke this script with `.venv/bin/python`.", file=sys.stderr)
        return 2
    if Observer is None:
        print("Astral is required; run `make install` to install project dependencies.", file=sys.stderr)
        return 2
    if not input_dir.is_dir():
        print(f"Input directory not found: {input_dir}", file=sys.stderr)
        return 2
    if not shutil.which("ffprobe") and cv2 is None:
        print("Warning: neither ffprobe nor OpenCV is available; duration may be unavailable.", file=sys.stderr)
    registry = _load_mapping(registry_path)
    videos = sorted(path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES)
    rows: list[dict[str, Any]] = []
    for video in videos:
        try:
            rows.extend(inventory_video(video, root, registry, registry_path))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Skipping {video.relative_to(root)}: {exc}", file=sys.stderr)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} segment rows for {len(videos)} clips to {output_path}")
    print(f"Camera registry: {registry_path}; registry version: {registry.get('registry_version', '')}")
    print("No frames were decoded, extracted, or copied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
