"""Directional virtual counting line engine (`[REQ-CVA-07]`, `ADR-0002`).

Implements:
  * Proportional endpoint scaling when frame resolution differs from `(frame_width, frame_height)`
  * Cross-product side detection `(B - A) x (P - A)` with exact-on-line (`cross == 0`) persistence
  * Proper segment intersection check so trajectories passing outside `[A, B]` do not trigger
  * Strict single-count deduplication per `(line_id, tracker_track_id)` matching DB `uq_detection_events_track_line`
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from video_analytics.common.config import EXPECTED_CAMPUS_CLASSES, CountingLineSpec
from video_analytics.tracking.bytetrack_wrapper import TrackedObject

_EPS = 1e-6
VALID_ANCHOR_MODES = frozenset({"centroid", "bottom_center"})


def compute_contain_viewport(
    *,
    canvas_width: float,
    canvas_height: float,
    video_width: int,
    video_height: int,
) -> tuple[float, float, float, float, float]:
    """Compute `(scale, offset_x, offset_y, drawn_w, drawn_h)` for `object-fit: contain` (`[REQ-015-09]`)."""
    if canvas_width <= 0.0 or canvas_height <= 0.0:
        raise ValueError(f"Canvas dimensions must be positive, got ({canvas_width}, {canvas_height})")
    if video_width <= 0 or video_height <= 0:
        raise ValueError(f"Video dimensions must be positive, got ({video_width}, {video_height})")
    scale = min(float(canvas_width) / float(video_width), float(canvas_height) / float(video_height))
    drawn_w = float(video_width) * scale
    drawn_h = float(video_height) * scale
    offset_x = (float(canvas_width) - drawn_w) * 0.5
    offset_y = (float(canvas_height) - drawn_h) * 0.5
    return scale, offset_x, offset_y, drawn_w, drawn_h


def map_canvas_point_to_video_coords(
    *,
    canvas_x: float,
    canvas_y: float,
    canvas_width: float,
    canvas_height: float,
    video_width: int,
    video_height: int,
) -> tuple[int, int]:
    """Map rendered canvas CSS coordinates to exact intrinsic `(X, Y)` video pixels (`[REQ-015-09]`)."""
    scale, offset_x, offset_y, _drawn_w, _drawn_h = compute_contain_viewport(
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        video_width=video_width,
        video_height=video_height,
    )
    raw_vx = (float(canvas_x) - offset_x) / scale
    raw_vy = (float(canvas_y) - offset_y) / scale
    vx = max(0, min(int(video_width), int(round(raw_vx))))
    vy = max(0, min(int(video_height), int(round(raw_vy))))
    return vx, vy


def map_video_coords_to_canvas_point(
    *,
    video_x: float,
    video_y: float,
    canvas_width: float,
    canvas_height: float,
    video_width: int,
    video_height: int,
) -> tuple[float, float]:
    """Map intrinsic `(X, Y)` video pixels to rendered `object-fit: contain` canvas coordinates."""
    scale, offset_x, offset_y, _drawn_w, _drawn_h = compute_contain_viewport(
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        video_width=video_width,
        video_height=video_height,
    )
    return (offset_x + float(video_x) * scale, offset_y + float(video_y) * scale)


map_canvas_point_to_video_xy = map_canvas_point_to_video_coords


def compute_contain_viewport(
    canvas_width: float,
    canvas_height: float,
    video_width: int,
    video_height: int,
) -> tuple[float, float, float, float, float]:
    """Return `(scale, offset_x, offset_y, drawn_w, drawn_h)` for `object-fit: contain`."""
    cw = max(1.0, float(canvas_width))
    ch = max(1.0, float(canvas_height))
    vw = max(1, int(video_width))
    vh = max(1, int(video_height))
    scale = min(cw / float(vw), ch / float(vh))
    drawn_w = float(vw) * scale
    drawn_h = float(vh) * scale
    offset_x = (cw - drawn_w) * 0.5
    offset_y = (ch - drawn_h) * 0.5
    return scale, offset_x, offset_y, drawn_w, drawn_h


def map_canvas_point_to_video_coords(
    *,
    canvas_x: float,
    canvas_y: float,
    canvas_width: float,
    canvas_height: float,
    video_width: int,
    video_height: int,
) -> tuple[int, int]:
    """Map a rendered CSS/canvas pointer `(x, y)` to intrinsic video pixel `(X, Y)` (`[REQ-015-09]`)."""
    vw = max(1, int(video_width))
    vh = max(1, int(video_height))
    scale, offset_x, offset_y, _drawn_w, _drawn_h = compute_contain_viewport(
        canvas_width, canvas_height, vw, vh
    )
    raw_vx = (float(canvas_x) - offset_x) / max(_EPS, scale)
    raw_vy = (float(canvas_y) - offset_y) / max(_EPS, scale)
    vx = max(0, min(vw, int(round(raw_vx))))
    vy = max(0, min(vh, int(round(raw_vy))))
    return (vx, vy)


def map_video_point_to_canvas_coords(
    *,
    video_x: float,
    video_y: float,
    canvas_width: float,
    canvas_height: float,
    video_width: int,
    video_height: int,
) -> tuple[float, float]:
    """Map intrinsic video pixel `(X, Y)` to rendered CSS/canvas coordinates under `object-fit: contain`."""
    scale, offset_x, offset_y, _drawn_w, _drawn_h = compute_contain_viewport(
        canvas_width, canvas_height, video_width, video_height
    )
    return (offset_x + float(video_x) * scale, offset_y + float(video_y) * scale)


def compute_contain_viewport(
    canvas_width: float,
    canvas_height: float,
    video_width: int,
    video_height: int,
) -> tuple[float, float, float, float, float]:
    """Compute `(scale, offset_x, offset_y, drawn_w, drawn_h)` for `object-fit: contain` media (`[REQ-015-09]`)."""
    cw = float(canvas_width)
    ch = float(canvas_height)
    vw = int(video_width)
    vh = int(video_height)
    if cw <= 0.0 or ch <= 0.0 or vw <= 0 or vh <= 0:
        raise ValueError(
            f"Canvas ({cw}x{ch}) and video ({vw}x{vh}) dimensions must be positive."
        )
    scale = min(cw / float(vw), ch / float(vh))
    drawn_w = float(vw) * scale
    drawn_h = float(vh) * scale
    offset_x = (cw - drawn_w) * 0.5
    offset_y = (ch - drawn_h) * 0.5
    return scale, offset_x, offset_y, drawn_w, drawn_h


def map_canvas_point_to_video_coords(
    canvas_x: float,
    canvas_y: float,
    *,
    canvas_width: float,
    canvas_height: float,
    video_width: int,
    video_height: int,
) -> tuple[int, int]:
    """Map CSS/canvas pointer `(x, y)` to clamped intrinsic video pixel `(X, Y)` (`[REQ-015-09]`)."""
    scale, offset_x, offset_y, _dw, _dh = compute_contain_viewport(
        canvas_width, canvas_height, video_width, video_height
    )
    raw_vx = (float(canvas_x) - offset_x) / scale
    raw_vy = (float(canvas_y) - offset_y) / scale
    vx = max(0, min(int(video_width), int(round(raw_vx))))
    vy = max(0, min(int(video_height), int(round(raw_vy))))
    return vx, vy


def map_video_coords_to_canvas_point(
    video_x: float,
    video_y: float,
    *,
    canvas_width: float,
    canvas_height: float,
    video_width: int,
    video_height: int,
) -> tuple[float, float]:
    """Map intrinsic video pixel `(X, Y)` to `object-fit: contain` canvas coordinates."""
    scale, offset_x, offset_y, _dw, _dh = compute_contain_viewport(
        canvas_width, canvas_height, video_width, video_height
    )
    return (
        offset_x + float(video_x) * scale,
        offset_y + float(video_y) * scale,
    )


map_canvas_point_to_video_xy = map_canvas_point_to_video_coords
map_video_point_to_canvas_coords = map_video_coords_to_canvas_point
map_video_xy_to_canvas_point = map_video_coords_to_canvas_point


@dataclass(frozen=True)
class CrossingEvent:
    """Verified line-crossing event ready for `AnalyticsRepository.record_crossing_event`."""

    line_id: int
    line_name: str
    tracker_track_id: int
    class_id: int
    class_name: str
    direction: str  # 'IN' | 'OUT'
    frame_index: int
    video_time_s: float
    centroid: tuple[float, float]
    confidence: float
    anchor_mode: str = "centroid"


@dataclass(frozen=True)
class LineCountSummary:
    """In-memory running IN/OUT counters across all classes (`0..5`)."""

    total_in: int
    total_out: int
    by_class: dict[int, dict[str, int | str]]

    @property
    def active_inside(self) -> int:
        return max(0, self.total_in - self.total_out)


def _cross_product(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    px: float,
    py: float,
) -> float:
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def _point_on_segment(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> bool:
    return (
        min(ax, bx) - _EPS <= px <= max(ax, bx) + _EPS
        and min(ay, by) - _EPS <= py <= max(ay, by) + _EPS
    )


def _resolve_track_anchor(trk: TrackedObject, anchor_mode: str) -> tuple[float, float]:
    """Compute counting anchor point (`centroid` or `bottom_center` = feet/tire contact)."""
    if anchor_mode == "bottom_center":
        x1, _y1, x2, y2 = trk.bbox_xyxy
        return ((x1 + x2) * 0.5, float(y2))
    return trk.centroid


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> bool:
    """Return True if motion segment `p1 -> p2` intersects counting segment `a -> b`."""
    p1x, p1y = p1
    p2x, p2y = p2
    ax, ay = a
    bx, by = b

    d1 = _cross_product(ax, ay, bx, by, p1x, p1y)
    d2 = _cross_product(ax, ay, bx, by, p2x, p2y)
    d3 = _cross_product(p1x, p1y, p2x, p2y, ax, ay)
    d4 = _cross_product(p1x, p1y, p2x, p2y, bx, by)

    if ((d1 > _EPS and d2 < -_EPS) or (d1 < -_EPS and d2 > _EPS)) and (
        (d3 > _EPS and d4 < -_EPS) or (d3 < -_EPS and d4 > _EPS)
    ):
        return True

    if abs(d1) <= _EPS and _point_on_segment(p1x, p1y, ax, ay, bx, by):
        return True
    if abs(d2) <= _EPS and _point_on_segment(p2x, p2y, ax, ay, bx, by):
        return True
    if abs(d3) <= _EPS and _point_on_segment(ax, ay, p1x, p1y, p2x, p2y):
        return True
    if abs(d4) <= _EPS and _point_on_segment(bx, by, p1x, p1y, p2x, p2y):
        return True
    return False


class VirtualLineCounter:
    """Stateful O(T * L) virtual gate counter enforcing at most one count per `(line_id, track_id)`."""

    def __init__(
        self,
        lines: Sequence[CountingLineSpec],
        *,
        min_track_frames: int = 2,
    ) -> None:
        if not lines:
            raise ValueError("VirtualLineCounter requires at least one CountingLineSpec.")
        self._min_track_frames = max(1, int(min_track_frames))
        self._lines: dict[int, CountingLineSpec] = {}
        for idx, spec in enumerate(lines, start=1):
            lid = spec.line_id if spec.line_id is not None else idx
            if spec.in_direction not in {"positive", "negative"}:
                raise ValueError(
                    f"Line {spec.name!r} has invalid in_direction={spec.in_direction!r}"
                )
            anchor_mode = str(getattr(spec, "anchor_mode", "centroid")).strip().lower()
            if anchor_mode not in VALID_ANCHOR_MODES:
                raise ValueError(
                    f"Line {spec.name!r} has invalid anchor_mode={anchor_mode!r}"
                )
            hysteresis_px = float(getattr(spec, "hysteresis_px", 0.0))
            if hysteresis_px < 0.0:
                raise ValueError(
                    f"Line {spec.name!r} hysteresis_px must be >= 0, got {hysteresis_px}"
                )
            confirm_frames = max(1, int(getattr(spec, "confirm_frames", 1)))
            self._lines[lid] = CountingLineSpec(
                line_id=lid,
                name=spec.name,
                frame_width=spec.frame_width,
                frame_height=spec.frame_height,
                coordinates=spec.coordinates,
                in_direction=spec.in_direction,
                anchor_mode=anchor_mode,
                hysteresis_px=hysteresis_px,
                confirm_frames=confirm_frames,
            )

        # (line_id, tracker_track_id) -> (last_outside_side, anchor_point)
        self._last_side: dict[tuple[int, int], tuple[int, tuple[float, float]]] = {}
        # (line_id, tracker_track_id) -> (candidate_side, consecutive_frames_outside_band)
        self._pending_cross: dict[tuple[int, int], tuple[int, int]] = {}
        self._counted: set[tuple[int, int]] = set()
        self._counts_by_class: dict[int, dict[str, int]] = {
            cid: {"IN": 0, "OUT": 0} for cid in EXPECTED_CAMPUS_CLASSES
        }

    @property
    def lines(self) -> tuple[CountingLineSpec, ...]:
        return tuple(self._lines.values())

    @property
    def min_track_frames(self) -> int:
        return self._min_track_frames

    def reset(self) -> None:
        self._last_side.clear()
        self._pending_cross.clear()
        self._counted.clear()
        for cid in self._counts_by_class:
            self._counts_by_class[cid]["IN"] = 0
            self._counts_by_class[cid]["OUT"] = 0

    def update_lines(self, lines: Sequence[CountingLineSpec]) -> None:
        """Replace active line geometries while preserving run crossing counts (`[REQ-015-09]`)."""
        if not lines:
            raise ValueError("VirtualLineCounter requires at least one CountingLineSpec.")
        new_lines: dict[int, CountingLineSpec] = {}
        for idx, spec in enumerate(lines, start=1):
            lid = spec.line_id if spec.line_id is not None else idx
            if spec.in_direction not in {"positive", "negative"}:
                raise ValueError(
                    f"Line {spec.name!r} has invalid in_direction={spec.in_direction!r}"
                )
            anchor_mode = str(getattr(spec, "anchor_mode", "centroid")).strip().lower()
            if anchor_mode not in VALID_ANCHOR_MODES:
                anchor_mode = "centroid"
            hysteresis_px = max(0.0, float(getattr(spec, "hysteresis_px", 0.0)))
            confirm_frames = max(1, int(getattr(spec, "confirm_frames", 1)))
            new_lines[lid] = CountingLineSpec(
                line_id=lid,
                name=spec.name,
                frame_width=int(spec.frame_width),
                frame_height=int(spec.frame_height),
                coordinates=spec.coordinates,
                in_direction=spec.in_direction,
                anchor_mode=anchor_mode,
                hysteresis_px=hysteresis_px,
                confirm_frames=confirm_frames,
            )
        self._lines = new_lines
        self._last_side.clear()
        self._pending_cross.clear()

    def scaled_endpoints(
        self,
        line_id: int,
        *,
        frame_size: tuple[int, int] | None = None,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return `(A, B)` endpoints scaled proportionally to `frame_size=(width, height)`."""
        spec = self._lines[line_id]
        (x1, y1), (x2, y2) = spec.coordinates
        if frame_size is None:
            return ((float(x1), float(y1)), (float(x2), float(y2)))

        fw, fh = frame_size
        sx = fw / spec.frame_width if spec.frame_width > 0 else 1.0
        sy = fh / spec.frame_height if spec.frame_height > 0 else 1.0
        return ((x1 * sx, y1 * sy), (x2 * sx, y2 * sy))

    def _resolve_direction(self, spec: CountingLineSpec, prev_side: int, curr_side: int) -> str:
        # prev_side == -1 and curr_side == +1 means cross went from <0 to >0
        crossed_to_positive = prev_side < 0 < curr_side
        if spec.in_direction == "positive":
            return "IN" if crossed_to_positive else "OUT"
        return "OUT" if crossed_to_positive else "IN"

    def update(
        self,
        tracks: Sequence[TrackedObject],
        *,
        frame_index: int,
        video_time_s: float,
        frame_size: tuple[int, int] | None = None,
    ) -> list[CrossingEvent]:
        """Evaluate all active tracks against all configured lines in O(T * L) time."""
        emitted: list[CrossingEvent] = []

        for lid, spec in self._lines.items():
            pt_a, pt_b = self.scaled_endpoints(lid, frame_size=frame_size)
            ax, ay = pt_a
            bx, by = pt_b
            line_len = math.hypot(bx - ax, by - ay)
            eff_hyst = float(spec.hysteresis_px)
            eff_confirm = int(spec.confirm_frames)

            for trk in tracks:
                key = (lid, trk.tracker_track_id)
                if key in self._counted:
                    continue

                cx, cy = _resolve_track_anchor(trk, spec.anchor_mode)
                cross_val = _cross_product(ax, ay, bx, by, cx, cy)
                perp_dist = abs(cross_val) / max(_EPS, line_len)
                in_deadband = (
                    perp_dist <= eff_hyst
                    if eff_hyst > 0.0
                    else abs(cross_val) <= _EPS
                )
                if in_deadband:
                    # Anchor lies on line / inside hysteresis band; hold origin & clear pending streak
                    self._pending_cross.pop(key, None)
                    continue

                curr_side = 1 if cross_val > 0.0 else -1
                prev = self._last_side.get(key)
                if prev is None:
                    self._last_side[key] = (curr_side, (cx, cy))
                    continue

                prev_side, prev_pt = prev
                if curr_side == prev_side:
                    self._pending_cross.pop(key, None)
                    self._last_side[key] = (curr_side, (cx, cy))
                    continue

                if trk.frames_seen < self._min_track_frames:
                    # Hold origin anchor until track persistence confirms non-reflection object
                    self._pending_cross.pop(key, None)
                    continue

                cand_side, streak = self._pending_cross.get(key, (curr_side, 0))
                streak = (streak + 1) if cand_side == curr_side else 1
                self._pending_cross[key] = (curr_side, streak)
                if streak < eff_confirm:
                    # Keep pre-crossing anchor until target remains beyond hysteresis for confirm_frames
                    continue

                if _segments_intersect(prev_pt, (cx, cy), pt_a, pt_b):
                    direction = self._resolve_direction(spec, prev_side, curr_side)
                    self._counted.add(key)
                    self._pending_cross.pop(key, None)
                    if trk.class_id not in self._counts_by_class:
                        self._counts_by_class[trk.class_id] = {"IN": 0, "OUT": 0}
                    self._counts_by_class[trk.class_id][direction] += 1

                    emitted.append(
                        CrossingEvent(
                            line_id=lid,
                            line_name=spec.name,
                            tracker_track_id=trk.tracker_track_id,
                            class_id=trk.class_id,
                            class_name=trk.class_name,
                            direction=direction,
                            frame_index=frame_index,
                            video_time_s=video_time_s,
                            centroid=(cx, cy),
                            confidence=trk.confidence,
                            anchor_mode=spec.anchor_mode,
                        )
                    )

                self._pending_cross.pop(key, None)
                self._last_side[key] = (curr_side, (cx, cy))

        return emitted

    def get_summary(self) -> LineCountSummary:
        total_in = sum(v["IN"] for v in self._counts_by_class.values())
        total_out = sum(v["OUT"] for v in self._counts_by_class.values())
        by_cls: dict[int, dict[str, int | str]] = {}
        for cid, cname in EXPECTED_CAMPUS_CLASSES.items():
            counts = self._counts_by_class.get(cid, {"IN": 0, "OUT": 0})
            by_cls[cid] = {
                "class_name": cname,
                "IN": counts["IN"],
                "OUT": counts["OUT"],
                "TOTAL": counts["IN"] + counts["OUT"],
            }
        return LineCountSummary(total_in=total_in, total_out=total_out, by_class=by_cls)

