"""Monitor events filtering, Traffic Reports aggregation, and formula-safe CSV export service."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import io
from typing import Any

from video_analytics.dashboard.services.context import ServiceContext
from video_analytics.storage.models import utcnow
from video_analytics.storage.repository import AnalyticsRepository

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_RANGE_DELTAS: dict[str, timedelta] = {
    "1h": timedelta(hours=1),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
}


def _csv_safe(val: Any) -> str:
    """Neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`) on text CSV cells."""
    text = str(val) if val is not None else ""
    if text and text[0] in _CSV_FORMULA_PREFIXES:
        return "'" + text
    return text


def _parse_iso_utc(raw: str | None) -> datetime | None:
    val = str(raw or "").strip()
    if not val:
        return None
    if val.endswith("Z"):
        val = val[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(val)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _resolve_time_bounds(
    time_range: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> tuple[datetime | None, datetime | None, str]:
    rng = str(time_range or "all").strip().lower()
    st = _parse_iso_utc(start_time)
    et = _parse_iso_utc(end_time)
    if st is None and rng in _RANGE_DELTAS:
        st = utcnow() - _RANGE_DELTAS[rng]
    elif rng not in _RANGE_DELTAS:
        rng = "all"
    return st, et, rng


class MonitorAnalyticsService:
    """Typed service for filtered Crossing Events, Traffic Reports summaries, and CSV exports."""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def query_events_page(
        self,
        *,
        camera_id: int | None = None,
        class_name: str | None = None,
        direction: str | None = None,
        time_range: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        q: str | None = None,
        page: int = 1,
        per_page: int = 25,
    ) -> dict[str, Any]:
        """Return filtered, paginated 3NF crossing events with IN/OUT summary counts."""
        snap = self.ctx.orchestrator.get_snapshot()
        st, et, rng = _resolve_time_bounds(time_range, start_time, end_time)
        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            res = repo.query_crossing_events(
                camera_id=camera_id,
                class_name=class_name,
                direction=direction,
                start_time=st,
                end_time=et,
                q=q,
                page=page,
                per_page=per_page,
            )
        return {
            "camera_name": snap.camera_name,
            "range": rng,
            "events": [
                {
                    **row,
                    "event_timestamp": row["event_timestamp"].isoformat(),
                }
                for row in res["events"]
            ],
            "total": res["total"],
            "in_count": res["in_count"],
            "out_count": res["out_count"],
            "page": res["page"],
            "per_page": res["per_page"],
            "total_pages": res["total_pages"],
        }

    def build_reports_summary(
        self,
        *,
        camera_id: int | None = None,
        time_range: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> dict[str, Any]:
        """Compute Traffic Reports KPIs, hourly buckets, and per-class modal share."""
        snap = self.ctx.orchestrator.get_snapshot()
        target_cam = camera_id if camera_id is not None else snap.camera_id
        st, et, rng = _resolve_time_bounds(time_range, start_time, end_time)

        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            db_counts = repo.get_counts_by_class(
                camera_id=target_cam, start_time=st, end_time=et
            )
            hourly = repo.get_hourly_counts(
                camera_id=target_cam, start_time=st, end_time=et
            )

        total_in = sum(v["IN"] for v in db_counts.values())
        total_out = sum(v["OUT"] for v in db_counts.values())
        total_crossings = total_in + total_out
        active_inside = max(0, total_in - total_out)

        peak_hour: dict[str, Any] | None = None
        for item in hourly:
            hr_tot = int(item["IN"]) + int(item["OUT"])
            if peak_hour is None or hr_tot > peak_hour["total"]:
                peak_hour = {
                    "hour_utc": item["hour_utc"].isoformat(),
                    "IN": int(item["IN"]),
                    "OUT": int(item["OUT"]),
                    "total": hr_tot,
                }

        dominant_class: dict[str, Any] | None = None
        if total_crossings > 0:
            best_name, best_counts = max(
                db_counts.items(),
                key=lambda kv: int(kv[1]["IN"]) + int(kv[1]["OUT"]),
            )
            best_tot = int(best_counts["IN"]) + int(best_counts["OUT"])
            if best_tot > 0:
                dominant_class = {
                    "name": best_name,
                    "total": best_tot,
                    "share_pct": round((best_tot / total_crossings) * 100.0, 1),
                }

        return {
            "camera_id": target_cam,
            "camera_name": snap.camera_name,
            "range": rng,
            "total_in": total_in,
            "total_out": total_out,
            "total_crossings": total_crossings,
            "active_inside": active_inside,
            "peak_hour": peak_hour,
            "dominant_class": dominant_class,
            "counts_by_class": db_counts,
            "hourly_counts": [
                {
                    "hour_utc": item["hour_utc"].isoformat(),
                    "IN": item["IN"],
                    "OUT": item["OUT"],
                }
                for item in hourly
            ],
        }

    def export_events_csv(
        self,
        *,
        camera_id: int | None = None,
        class_name: str | None = None,
        direction: str | None = None,
        time_range: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        q: str | None = None,
        limit: int = 5000,
    ) -> str:
        """Render filtered 3NF crossing events into formula-safe RFC-4180 CSV text."""
        st, et, _rng = _resolve_time_bounds(time_range, start_time, end_time)
        with self.ctx.db_scope() as session:
            repo = AnalyticsRepository(session)
            res = repo.query_crossing_events(
                camera_id=camera_id,
                class_name=class_name,
                direction=direction,
                start_time=st,
                end_time=et,
                q=q,
                page=1,
                per_page=max(1, min(5000, int(limit))),
            )
            events = res["events"]

        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(
            [
                "event_id",
                "event_timestamp_utc",
                "camera_name",
                "line_name",
                "class_name",
                "direction",
                "tracker_track_id",
                "frame_index",
                "video_time_s",
                "confidence_score",
            ]
        )
        for ev in reversed(events):
            conf_str = (
                f"{ev['confidence_score']:.4f}"
                if ev["confidence_score"] is not None
                else ""
            )
            writer.writerow(
                [
                    ev["event_id"],
                    ev["event_timestamp"].isoformat(),
                    _csv_safe(ev["camera_name"]),
                    _csv_safe(ev["line_name"]),
                    _csv_safe(ev["class_name"]),
                    _csv_safe(ev["direction"]),
                    ev["tracker_track_id"],
                    ev["frame_index"],
                    f"{ev['video_time_s']:.3f}",
                    conf_str,
                ]
            )
        return buf.getvalue()


MonitorAnalyticsServiceMixin = MonitorAnalyticsService
