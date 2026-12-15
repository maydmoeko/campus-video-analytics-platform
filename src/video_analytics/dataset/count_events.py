"""Local-only import and audit helpers for manual gate-crossing event CSVs."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Sequence

CSV_FIELDS = ("clip_id", "t_sec", "line_id", "class", "direction")
VALID_DIRECTIONS = frozenset({"IN", "OUT"})
_SAFE_ID = re.compile(r"^clip_[0-9a-f]{16}$")


def _sidecar_filename(clip_id: str) -> str:
    return f"{clip_id}.csv"


def _event_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_and_import_count_events(
    csv_bytes: bytes,
    *,
    counts_dir: Path,
    clip_id: str,
    clip_duration_s: float,
    line_ids: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Validate all rows before atomically replacing the clip's local CSV sidecar."""
    clean_clip_id = str(clip_id or "").strip()
    if not _SAFE_ID.fullmatch(clean_clip_id):
        raise ValueError("clip_id must be a sampled clip ID (clip_ plus 16 lowercase hex digits).")
    if not math.isfinite(float(clip_duration_s)) or float(clip_duration_s) <= 0:
        raise ValueError("A positive clip duration is required to validate event timestamps.")
    if len(csv_bytes) > 1_048_576:
        raise ValueError("Count-event CSV exceeds the 1 MiB import limit.")
    try:
        text = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Count-event CSV must be UTF-8 encoded.") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    if reader.fieldnames is None or tuple(reader.fieldnames) != CSV_FIELDS:
        raise ValueError(f"CSV header must be exactly: {','.join(CSV_FIELDS)}")

    allowed_lines = {int(value) for value in line_ids}
    allowed_classes = {str(value).strip().lower() for value in class_names}
    events: list[dict[str, Any]] = []
    try:
        for line_no, row in enumerate(reader, start=2):
            if None in row or any(row.get(field) is None for field in CSV_FIELDS):
                raise ValueError(f"CSV row {line_no} has an invalid number of columns.")
            row_clip_id = str(row["clip_id"]).strip()
            if row_clip_id != clean_clip_id:
                raise ValueError(f"CSV row {line_no} clip_id does not match the selected clip.")
            try:
                t_sec = float(str(row["t_sec"]).strip())
                line_id = int(str(row["line_id"]).strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV row {line_no} has an invalid timestamp or line_id.") from exc
            if not math.isfinite(t_sec) or t_sec < 0 or t_sec >= float(clip_duration_s):
                raise ValueError(f"CSV row {line_no} timestamp is outside the clip duration.")
            if line_id not in allowed_lines:
                raise ValueError(f"CSV row {line_no} references unknown line_id={line_id}.")
            class_name = str(row["class"]).strip().lower()
            if class_name not in allowed_classes:
                raise ValueError(f"CSV row {line_no} uses an unsupported class.")
            direction = str(row["direction"]).strip().upper()
            if direction not in VALID_DIRECTIONS:
                raise ValueError(f"CSV row {line_no} direction must be IN or OUT.")
            events.append(
                {
                    "clip_id": clean_clip_id,
                    "t_sec": _format_seconds(t_sec),
                    "line_id": line_id,
                    "class": class_name,
                    "direction": direction,
                }
            )
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV: {exc}") from exc

    canonical = io.StringIO(newline="")
    writer = csv.DictWriter(canonical, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(events)
    content = canonical.getvalue().encode("utf-8")
    counts_dir.mkdir(parents=True, exist_ok=True)
    destination = counts_dir / _sidecar_filename(clean_clip_id)
    fd, temp_name = tempfile.mkstemp(prefix=".count-events-", suffix=".tmp", dir=counts_dir)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, destination)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

    digest = _event_digest(destination)
    class_counts: dict[str, int] = {}
    direction_counts: dict[str, int] = {}
    for event in events:
        class_counts[event["class"]] = class_counts.get(event["class"], 0) + 1
        key = f"{event['class']}:{event['direction']}"
        direction_counts[key] = direction_counts.get(key, 0) + 1
    return {
        "clip_id": clean_clip_id,
        "event_count": len(events),
        "class_counts": class_counts,
        "class_direction_counts": direction_counts,
        "sidecar": destination.name,
        "sha256": digest,
        "annotated": True,
    }


def list_count_event_summaries(counts_dir: Path) -> list[dict[str, Any]]:
    """Read and summarize imported local sidecars; reject malformed or tampered files."""
    if not counts_dir.is_dir():
        return []
    summaries: list[dict[str, Any]] = []
    for path in sorted(counts_dir.glob("*.csv")):
        raw = path.read_bytes()
        try:
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
            if reader.fieldnames is None or tuple(reader.fieldnames) != CSV_FIELDS:
                raise ValueError(f"Invalid stored event sidecar: {path.name}")
            events = list(reader)
        except (UnicodeDecodeError, csv.Error) as exc:
            raise ValueError(f"Invalid stored event sidecar: {path.name}") from exc
        expected_clip_id = path.stem
        for row_no, event in enumerate(events, start=2):
            if None in event or any(event.get(field) is None for field in CSV_FIELDS):
                raise ValueError(f"Invalid stored event sidecar row {row_no}: {path.name}")
            if event["clip_id"] != expected_clip_id or not _SAFE_ID.fullmatch(expected_clip_id):
                raise ValueError(f"Invalid stored event sidecar clip ID: {path.name}")
            try:
                timestamp = float(event["t_sec"])
                line_id = int(event["line_id"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid stored event sidecar values: {path.name}") from exc
            if not math.isfinite(timestamp) or timestamp < 0 or line_id <= 0:
                raise ValueError(f"Invalid stored event sidecar values: {path.name}")
            if event["class"] not in {"person", "bicycle", "car", "motorcycle", "bus", "truck"}:
                raise ValueError(f"Invalid stored event sidecar class: {path.name}")
            if event["direction"] not in VALID_DIRECTIONS:
                raise ValueError(f"Invalid stored event sidecar direction: {path.name}")
        class_counts: dict[str, int] = {}
        class_direction_counts: dict[str, int] = {}
        for event in events:
            name = event["class"]
            class_counts[name] = class_counts.get(name, 0) + 1
            key = f"{name}:{event['direction']}"
            class_direction_counts[key] = class_direction_counts.get(key, 0) + 1
        summaries.append(
            {
                "clip_id": events[0]["clip_id"] if events else path.stem,
                "event_count": len(events),
                "class_counts": class_counts,
                "class_direction_counts": class_direction_counts,
                "sidecar": path.name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "annotated": True,
            }
        )
    return summaries


def _format_seconds(value: float) -> str:
    """Keep zero as `0` while trimming insignificant decimal zeroes."""
    return format(value, ".6f").rstrip("0").rstrip(".") or "0"


def count_sidecar_manifest(counts_dir: Path) -> list[dict[str, Any]]:
    """Return sorted relative paths and hashes for all imported event sidecars."""
    rows = []
    if counts_dir.is_dir():
        summaries = {row["sidecar"]: row for row in list_count_event_summaries(counts_dir)}
        for path in sorted(counts_dir.glob("*.csv"), key=lambda item: item.name):
            matched = summaries.get(path.name)
            if matched is None:
                raise ValueError(f"Unable to audit count sidecar: {path.name}")
            rows.append(
                {
                    "path": f"counts/{path.name}",
                    "sha256": matched["sha256"],
                    "clip_id": matched["clip_id"],
                    "event_count": matched["event_count"],
                }
            )
    return rows


def load_expected_counts_from_csv(csv_path: Path) -> dict[tuple[int, str], int]:
    """Aggregate manual directional ground-truth counts `{(class_id, direction): count}` from a sidecar CSV (`[REQ-018-05]`)."""
    from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES

    path = Path(csv_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Count-events CSV not found: {path}")
    name_to_id = {name.lower(): int(cid) for cid, name in EXPECTED_CAMPUS_CLASSES.items()}
    raw = path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(raw, newline=""), strict=True)
    if reader.fieldnames is None or tuple(reader.fieldnames) != CSV_FIELDS:
        raise ValueError(f"Count-events CSV header must be exactly: {','.join(CSV_FIELDS)}")
    totals: dict[tuple[int, str], int] = {}
    for row_no, row in enumerate(reader, start=2):
        if None in row or any(row.get(field) is None for field in CSV_FIELDS):
            raise ValueError(f"Count-events CSV row {row_no} has invalid columns.")
        cname = str(row["class"]).strip().lower()
        if cname not in name_to_id:
            raise ValueError(f"Count-events CSV row {row_no} has unknown class {cname!r}.")
        direction = str(row["direction"]).strip().upper()
        if direction not in VALID_DIRECTIONS:
            raise ValueError(f"Count-events CSV row {row_no} direction must be IN or OUT.")
        key = (name_to_id[cname], direction)
        totals[key] = totals.get(key, 0) + 1
    return totals
