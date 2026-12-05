"""Recording timestamp resolution helpers for campus CCTV filenames and ISO-8601 strings."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re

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
