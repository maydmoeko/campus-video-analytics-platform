"""ByteTrack two-stage multi-object tracker with 8-state Kalman filter and Hungarian matching."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from video_analytics.common.config import (
    EXPECTED_CAMPUS_CLASSES,
    TrackerConfig,
    load_tracker_config,
)
from video_analytics.common.math_utils import compute_iou_matrix, match_with_gate
from video_analytics.detection.yolo_detector import Detection

# Taxonomic supergroups (`[REQ-RCA-02]`, ADR-0002):
#   0 = pedestrian (`person`)
#   1 = two-wheelers (`bicycle`, `motorcycle`)
#   2 = four-wheel / heavy vehicles (`car`, `bus`, `truck`)
# Cross-group swaps (e.g. `car` stealing a `person` track) are strictly blocked (`+inf` cost),
# while intra-group YOLO class flickers (`bus` <-> `truck`) resolve via majority vote.
_CLASS_COMPAT_GROUPS: dict[int, int] = {
    0: 0,
    1: 1,
    2: 2,
    3: 1,
    4: 2,
    5: 2,
}

_SMALL_BOX_AREA_PX2 = 1024.0
_SMALL_BOX_MAX_NORM_DIST = 1.5
_SMALL_BOX_MAX_SCALE_RATIO = 2.5


def _compat_group(class_id: int) -> tuple[int, int]:
    grp = _CLASS_COMPAT_GROUPS.get(int(class_id))
    return (0, grp) if grp is not None else (1, int(class_id))


def _xyxy_to_xyah(bbox: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    w = max(1e-3, x2 - x1)
    h = max(1e-3, y2 - y1)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w / h, h], dtype=np.float64)


def _xyah_to_xyxy(mean: np.ndarray) -> np.ndarray:
    cx, cy, a, h = float(mean[0]), float(mean[1]), float(mean[2]), float(mean[3])
    h_clamped = max(1.0, h)
    w_clamped = max(1.0, a * h_clamped)
    half_w = 0.5 * w_clamped
    half_h = 0.5 * h_clamped
    return np.array(
        [cx - half_w, cy - half_h, cx + half_w, cy + half_h],
        dtype=np.float64,
    )


class _KalmanBoxFilter:
    """8-state constant-velocity Kalman filter over `[cx, cy, a, h, vx, vy, va, vh]`."""

    _STD_POS = 1.0 / 20.0
    _STD_VEL = 1.0 / 160.0

    def __init__(self) -> None:
        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = 1.0
        self._H = np.eye(4, 8, dtype=np.float64)

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.zeros(8, dtype=np.float64)
        mean[:4] = measurement
        h = max(1.0, float(measurement[3]))
        # Velocity prior sized so fast small objects converge within 1-2 updates
        # while Q keeps steady-state tracking smooth.
        vel_xy_std = max(10.0 * self._STD_VEL * h, 0.30 * h)
        vel_h_std = max(10.0 * self._STD_VEL * h, 0.10 * h)
        stds = np.array(
            [
                2.0 * self._STD_POS * h,
                2.0 * self._STD_POS * h,
                1e-2,
                2.0 * self._STD_POS * h,
                vel_xy_std,
                vel_xy_std,
                1e-4,
                vel_h_std,
            ],
            dtype=np.float64,
        )
        cov = np.diag(np.square(stds))
        return mean, cov

    def predict(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        *,
        is_lost: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        work_mean = mean.copy()
        if is_lost or (work_mean[3] + work_mean[7] <= 1.0):
            work_mean[7] = 0.0
        h = max(1.0, float(work_mean[3]))
        stds = np.array(
            [
                self._STD_POS * h,
                self._STD_POS * h,
                1e-2,
                self._STD_POS * h,
                self._STD_VEL * h,
                self._STD_VEL * h,
                1e-5,
                self._STD_VEL * h,
            ],
            dtype=np.float64,
        )
        q_mat = np.diag(np.square(stds))
        pred_mean = self._F @ work_mean
        pred_cov = self._F @ cov @ self._F.T + q_mat
        return pred_mean, pred_cov

    def update(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        h = max(1.0, float(mean[3]))
        r_stds = np.array(
            [
                self._STD_POS * h,
                self._STD_POS * h,
                1e-1,
                self._STD_POS * h,
            ],
            dtype=np.float64,
        )
        r_mat = np.diag(np.square(r_stds))
        proj_mean = self._H @ mean
        proj_cov = self._H @ cov @ self._H.T + r_mat

        kalman_gain = np.linalg.solve(proj_cov.T, (cov @ self._H.T).T).T
        innovation = measurement - proj_mean
        new_mean = mean + kalman_gain @ innovation
        i_kh = np.eye(8, dtype=np.float64) - kalman_gain @ self._H
        new_cov = i_kh @ cov @ i_kh.T + kalman_gain @ r_mat @ kalman_gain.T
        return new_mean, new_cov


_KALMAN = _KalmanBoxFilter()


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
    kf_mean: np.ndarray  # [cx, cy, a, h, vx, vy, va, vh] float64
    kf_cov: np.ndarray  # (8, 8) float64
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
        """Advance Kalman state one step for the current frame and return predicted `[x1, y1, x2, y2]`."""
        self.kf_mean, self.kf_cov = _KALMAN.predict(
            self.kf_mean,
            self.kf_cov,
            is_lost=self.age_since_update > 0,
        )
        return _xyah_to_xyxy(self.kf_mean)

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


def _build_association_cost(
    tracks: Sequence[_InternalTrack],
    pred_boxes: np.ndarray,
    detections: Sequence[Detection],
    det_boxes: np.ndarray,
    *,
    fuse_score: bool,
) -> np.ndarray:
    """Build `(len(tracks), len(detections))` Hungarian cost matrix with class & small-box gates."""
    n_trk = len(tracks)
    n_det = len(detections)
    if n_trk == 0 or n_det == 0:
        return np.zeros((n_trk, n_det), dtype=np.float64)

    ious = compute_iou_matrix(pred_boxes, det_boxes)
    if fuse_score:
        confs = np.asarray([d.confidence for d in detections], dtype=np.float64)[None, :]
        cost = 1.0 - (ious * confs)
    else:
        cost = 1.0 - ious

    pred_w = np.maximum(1.0, pred_boxes[:, 2] - pred_boxes[:, 0])
    pred_h = np.maximum(1.0, pred_boxes[:, 3] - pred_boxes[:, 1])
    pred_area = pred_w * pred_h
    pred_cx = 0.5 * (pred_boxes[:, 0] + pred_boxes[:, 2])
    pred_cy = 0.5 * (pred_boxes[:, 1] + pred_boxes[:, 3])

    det_w = np.maximum(1.0, det_boxes[:, 2] - det_boxes[:, 0])
    det_h = np.maximum(1.0, det_boxes[:, 3] - det_boxes[:, 1])
    det_area = det_w * det_h
    det_cx = 0.5 * (det_boxes[:, 0] + det_boxes[:, 2])
    det_cy = 0.5 * (det_boxes[:, 1] + det_boxes[:, 3])

    for r_idx, trk in enumerate(tracks):
        trk_cls = trk.majority_class()[0]
        trk_grp = _compat_group(trk_cls)
        for c_idx, det in enumerate(detections):
            if trk_grp != _compat_group(det.class_id):
                cost[r_idx, c_idx] = np.inf
                continue

            pair_cost = float(cost[r_idx, c_idx])
            if det.class_id != trk_cls:
                pair_cost += 0.02

            # Normalized center-distance fallback when small distant objects skip IoU overlap
            if min(pred_area[r_idx], det_area[c_idx]) < _SMALL_BOX_AREA_PX2:
                w_ratio = max(pred_w[r_idx] / det_w[c_idx], det_w[c_idx] / pred_w[r_idx])
                h_ratio = max(pred_h[r_idx] / det_h[c_idx], det_h[c_idx] / pred_h[r_idx])
                if w_ratio <= _SMALL_BOX_MAX_SCALE_RATIO and h_ratio <= _SMALL_BOX_MAX_SCALE_RATIO:
                    mean_diag = max(
                        1.0,
                        math.hypot(
                            0.5 * (pred_w[r_idx] + det_w[c_idx]),
                            0.5 * (pred_h[r_idx] + det_h[c_idx]),
                        ),
                    )
                    norm_dist = math.hypot(
                        pred_cx[r_idx] - det_cx[c_idx],
                        pred_cy[r_idx] - det_cy[c_idx],
                    ) / mean_diag
                    if norm_dist <= _SMALL_BOX_MAX_NORM_DIST:
                        dist_cost = 0.55 + 0.28 * (norm_dist / _SMALL_BOX_MAX_NORM_DIST)
                        if det.class_id != trk_cls:
                            dist_cost += 0.02
                        pair_cost = min(pair_cost, dist_cost)

            cost[r_idx, c_idx] = pair_cost
    return cost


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
        spans a consistent wall-clock duration across `10..35 FPS` CCTV streams, and relaxes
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
        meas = _xyxy_to_xyah(new_box)
        trk.kf_mean, trk.kf_cov = _KALMAN.update(trk.kf_mean, trk.kf_cov, meas)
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
        """Run ByteTrack Stage 1 (high-conf) + Stage 2 (low-conf) Hungarian association."""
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

        # Max cost thresholds mapped consistently from ByteTrack match_thresh
        min_iou_stage1 = max(0.05, 1.0 - self.config.match_thresh)
        min_iou_stage2 = max(0.15, 1.0 - self.config.match_thresh)
        max_cost_s1 = (
            1.0 - min_iou_stage1 * self.config.track_high_thresh
            if self.config.fuse_score
            else 1.0 - min_iou_stage1
        )
        max_cost_s2 = 1.0 - min_iou_stage2

        # Stage 1: Hungarian assignment across all existing tracks vs high-conf detections
        high_boxes = (
            np.asarray([d.bbox_xyxy for d in high_dets], dtype=np.float64)
            if high_dets
            else np.zeros((0, 4), dtype=np.float64)
        )
        cost_s1 = _build_association_cost(
            track_list,
            pred_boxes,
            high_dets,
            high_boxes,
            fuse_score=self.config.fuse_score,
        )
        matches_s1, unmatched_trk_idx, unmatched_high_idx = match_with_gate(
            cost_s1, max_cost=max_cost_s1
        )
        matched_this_frame: list[_InternalTrack] = []
        for r, c in matches_s1:
            trk = track_list[r]
            self._apply_match(trk, high_dets[c], frame_index, video_time_s)
            matched_this_frame.append(trk)

        # Stage 2: Hungarian assignment across remaining tracks vs low-conf detections (pure IoU)
        rem_tracks = [track_list[i] for i in unmatched_trk_idx]
        rem_pred = (
            pred_boxes[unmatched_trk_idx]
            if unmatched_trk_idx
            else np.zeros((0, 4), dtype=np.float64)
        )
        low_boxes = (
            np.asarray([d.bbox_xyxy for d in low_dets], dtype=np.float64)
            if low_dets
            else np.zeros((0, 4), dtype=np.float64)
        )
        cost_s2 = _build_association_cost(
            rem_tracks,
            rem_pred,
            low_dets,
            low_boxes,
            fuse_score=False,
        )
        matches_s2, still_unmatched_rem_idx, _ = match_with_gate(
            cost_s2, max_cost=max_cost_s2
        )
        for r, c in matches_s2:
            trk = rem_tracks[r]
            self._apply_match(trk, low_dets[c], frame_index, video_time_s)
            matched_this_frame.append(trk)

        # Age unmatched tracks (updating cached bbox to Kalman prediction for continuity) and expire
        for r in still_unmatched_rem_idx:
            trk = rem_tracks[r]
            trk.age_since_update += 1
            trk.bbox = rem_pred[r].copy()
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
            init_box = np.asarray(det.bbox_xyxy, dtype=np.float64)
            mean, cov = _KALMAN.initiate(_xyxy_to_xyah(init_box))
            new_trk = _InternalTrack(
                track_id=tid,
                bbox=init_box,
                kf_mean=mean,
                kf_cov=cov,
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
