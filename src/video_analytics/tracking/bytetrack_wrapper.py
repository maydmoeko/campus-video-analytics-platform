"""ByteTrack two-stage multi-object tracker with confidence-weighted majority class voting."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from video_analytics.common.config import (
    EXPECTED_CAMPUS_CLASSES,
    TrackerConfig,
    load_tracker_config,
)
from video_analytics.detection.yolo_detector import Detection


@dataclass(frozen=True)
class TrackedObject:
    """Active or recently closed multi-object track aligned with `storage.models.Track`."""

    tracker_track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    centroid: tuple[float, float]
    frames_seen: int
    first_frame_idx: int = 0
    last_frame_idx: int = 0
    first_video_time_s: float = 0.0
    last_video_time_s: float = 0.0
    avg_confidence: float = 0.0


@dataclass
class _InternalTrack:
    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2] float64
    velocity: np.ndarray  # [vx1, vy1, vx2, vy2] per frame
    confidence: float
    conf_sum: float
    frames_seen: int
    age_since_update: int
    first_frame_idx: int
    last_frame_idx: int
    first_video_time_s: float
    last_video_time_s: float
    class_votes: dict[int, float] = field(default_factory=lambda: defaultdict(float))

    def predict(self) -> np.ndarray:
        if self.age_since_update == 0:
            return self.bbox + self.velocity
        decay = max(0.0, 0.8**self.age_since_update)
        return self.bbox + self.velocity * (self.age_since_update + 1) * decay

    def majority_class(self) -> tuple[int, str]:
        best_cls = max(self.class_votes.items(), key=lambda kv: kv[1])[0]
        return best_cls, EXPECTED_CAMPUS_CLASSES.get(best_cls, str(best_cls))

    def to_public(self) -> TrackedObject:
        x1, y1, x2, y2 = (float(v) for v in self.bbox)
        cls_id, cls_name = self.majority_class()
        return TrackedObject(
            tracker_track_id=self.track_id,
            bbox_xyxy=(x1, y1, x2, y2),
            confidence=self.confidence,
            class_id=cls_id,
            class_name=cls_name,
            centroid=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
            frames_seen=self.frames_seen,
            first_frame_idx=self.first_frame_idx,
            last_frame_idx=self.last_frame_idx,
            first_video_time_s=self.first_video_time_s,
            last_video_time_s=self.last_video_time_s,
            avg_confidence=self.conf_sum / max(1, self.frames_seen),
        )


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape `(len(boxes_a), len(boxes_b))`."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, ix2 - ix1)
    inter_h = np.maximum(0.0, iy2 - iy1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def _greedy_match(
    score_matrix: np.ndarray,
    *,
    min_score: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Assign `(row, col)` pairs in descending score order above `min_score`."""
    n_rows, n_cols = score_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    flat_indices = np.argsort(-score_matrix, axis=None)
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()
    matches: list[tuple[int, int]] = []

    for flat_idx in flat_indices:
        r = int(flat_idx // n_cols)
        c = int(flat_idx % n_cols)
        score = float(score_matrix[r, c])
        if score < min_score:
            break
        if r in matched_rows or c in matched_cols:
            continue
        matched_rows.add(r)
        matched_cols.add(c)
        matches.append((r, c))

    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols


class ByteTrackerWrapper:
    """Two-stage ByteTrack multi-object tracker (`ADR-0002` majority-vote class assignment)."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or load_tracker_config()
        self._next_id: int = 1
        self._tracks: dict[int, _InternalTrack] = {}
        self._closed_buffer: list[TrackedObject] = []

    @classmethod
    def from_camera_fps(
        cls,
        base_config: TrackerConfig | None = None,
        *,
        native_fps: float = 25.0,
        lost_hold_seconds: float | None = None,
    ) -> ByteTrackerWrapper:
        """Construct an FPS-adapted ByteTrack wrapper (`[REQ-CVA-18]`).

        Scales `track_buffer = max(5, round(lost_hold_seconds * native_fps))` so occlusion memory
        spans a consistent wall-clock duration across `10..30 FPS` CCTV streams, and relaxes
        Stage-1 IoU cost gating (`match_thresh`) when `native_fps <= 18 FPS` to accommodate larger
        inter-frame object displacement.
        """
        cfg = base_config or load_tracker_config()
        eff_fps = max(1.0, float(native_fps))
        hold_s = (
            max(0.2, float(lost_hold_seconds))
            if lost_hold_seconds is not None
            else max(0.2, float(cfg.lost_hold_seconds))
        )
        scaled_buffer = max(5, int(round(hold_s * eff_fps)))
        if eff_fps <= 12.0:
            adapted_match = min(0.92, cfg.match_thresh + 0.08)
        elif eff_fps <= 18.0:
            adapted_match = min(0.90, cfg.match_thresh + 0.04)
        else:
            adapted_match = cfg.match_thresh

        return cls(
            replace(
                cfg,
                track_buffer=scaled_buffer,
                match_thresh=adapted_match,
                lost_hold_seconds=hold_s,
            )
        )

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self._closed_buffer.clear()

    def pop_closed_tracks(self) -> list[TrackedObject]:
        """Return and clear tracks that expired past `track_buffer` since last call."""
        closed = list(self._closed_buffer)
        self._closed_buffer.clear()
        return closed

    def active_tracks(self) -> list[TrackedObject]:
        """Return all non-expired tracks (both matched this frame and buffered)."""
        return [t.to_public() for t in self._tracks.values()]

    def _apply_match(
        self,
        trk: _InternalTrack,
        det: Detection,
        frame_index: int,
        video_time_s: float,
    ) -> None:
        new_box = np.asarray(det.bbox_xyxy, dtype=np.float64)
        dt_frames = max(1, frame_index - trk.last_frame_idx)
        inst_vel = (new_box - trk.bbox) / dt_frames
        trk.velocity = 0.6 * trk.velocity + 0.4 * inst_vel
        trk.bbox = new_box
        trk.confidence = det.confidence
        trk.conf_sum += det.confidence
        trk.frames_seen += 1
        trk.age_since_update = 0
        trk.last_frame_idx = frame_index
        trk.last_video_time_s = video_time_s
        trk.class_votes[det.class_id] += max(0.05, det.confidence)

    def update(
        self,
        detections: Sequence[Detection],
        *,
        frame_index: int = 0,
        video_time_s: float = 0.0,
    ) -> list[TrackedObject]:
        """Run ByteTrack Stage 1 (high-conf) + Stage 2 (low-conf) association for one frame."""
        high_dets = [d for d in detections if d.confidence >= self.config.track_high_thresh]
        low_dets = [
            d
            for d in detections
            if self.config.track_low_thresh <= d.confidence < self.config.track_high_thresh
        ]

        track_list = list(self._tracks.values())
        pred_boxes = (
            np.stack([t.predict() for t in track_list], axis=0)
            if track_list
            else np.zeros((0, 4), dtype=np.float64)
        )

        # In ByteTrack, match_thresh is max cost (1 - IoU <= match_thresh -> IoU >= 1 - match_thresh)
        min_iou_stage1 = max(0.05, 1.0 - self.config.match_thresh)
        min_iou_stage2 = max(0.15, 1.0 - self.config.match_thresh)

        # Stage 1: Associate all existing tracks against high-confidence detections
        high_boxes = (
            np.asarray([d.bbox_xyxy for d in high_dets], dtype=np.float64)
            if high_dets
            else np.zeros((0, 4), dtype=np.float64)
        )
        iou_s1 = _iou_matrix(pred_boxes, high_boxes)
        if self.config.fuse_score and len(high_dets) > 0 and len(track_list) > 0:
            confs = np.asarray([d.confidence for d in high_dets], dtype=np.float64)[None, :]
            score_s1 = iou_s1 * confs
            thresh_s1 = min_iou_stage1 * self.config.track_high_thresh
        else:
            score_s1 = iou_s1
            thresh_s1 = min_iou_stage1

        matches_s1, unmatched_trk_idx, unmatched_high_idx = _greedy_match(
            score_s1, min_score=thresh_s1
        )
        matched_this_frame: list[_InternalTrack] = []
        for r, c in matches_s1:
            trk = track_list[r]
            self._apply_match(trk, high_dets[c], frame_index, video_time_s)
            matched_this_frame.append(trk)

        # Stage 2: Associate remaining tracks against low-confidence detections (pure IoU)
        rem_tracks = [track_list[i] for i in unmatched_trk_idx]
        rem_pred = (
            np.stack([t.predict() for t in rem_tracks], axis=0)
            if rem_tracks
            else np.zeros((0, 4), dtype=np.float64)
        )
        low_boxes = (
            np.asarray([d.bbox_xyxy for d in low_dets], dtype=np.float64)
            if low_dets
            else np.zeros((0, 4), dtype=np.float64)
        )
        iou_s2 = _iou_matrix(rem_pred, low_boxes)
        matches_s2, still_unmatched_rem_idx, _ = _greedy_match(
            iou_s2, min_score=min_iou_stage2
        )
        for r, c in matches_s2:
            trk = rem_tracks[r]
            self._apply_match(trk, low_dets[c], frame_index, video_time_s)
            matched_this_frame.append(trk)

        # Age unmatched tracks and expire any exceeding track_buffer
        for r in still_unmatched_rem_idx:
            trk = rem_tracks[r]
            trk.age_since_update += 1
            if trk.age_since_update > self.config.track_buffer:
                self._closed_buffer.append(trk.to_public())
                self._tracks.pop(trk.track_id, None)

        # Spawn new tracks from unmatched high-confidence detections >= new_track_thresh
        for c in unmatched_high_idx:
            det = high_dets[c]
            if det.confidence < self.config.new_track_thresh:
                continue
            tid = self._next_id
            self._next_id += 1
            new_trk = _InternalTrack(
                track_id=tid,
                bbox=np.asarray(det.bbox_xyxy, dtype=np.float64),
                velocity=np.zeros(4, dtype=np.float64),
                confidence=det.confidence,
                conf_sum=det.confidence,
                frames_seen=1,
                age_since_update=0,
                first_frame_idx=frame_index,
                last_frame_idx=frame_index,
                first_video_time_s=video_time_s,
                last_video_time_s=video_time_s,
            )
            new_trk.class_votes[det.class_id] += max(0.05, det.confidence)
            self._tracks[tid] = new_trk
            matched_this_frame.append(new_trk)

        matched_this_frame.sort(key=lambda t: t.track_id)
        return [t.to_public() for t in matched_this_frame]

