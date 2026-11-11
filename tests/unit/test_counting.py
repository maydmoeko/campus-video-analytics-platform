"""[REQ-CVA-07] Unit tests for `counting/`, `tracking/`, `detection/`, and `capture/`."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from video_analytics.capture import FramePacket, IterableFrameSource, OpenCVVideoSource
from video_analytics.common.config import CountingLineSpec, ModelConfig, TrackerConfig
from video_analytics.counting import CrossingEvent, VirtualLineCounter
from video_analytics.detection import Detection, YOLODetector
from video_analytics.tracking import ByteTrackerWrapper, TrackedObject


def _make_track(
    track_id: int,
    cx: float,
    cy: float,
    *,
    class_id: int = 2,
    class_name: str = "car",
    confidence: float = 0.90,
    frames_seen: int = 2,
) -> TrackedObject:
    return TrackedObject(
        tracker_track_id=track_id,
        bbox_xyxy=(cx - 20.0, cy - 20.0, cx + 20.0, cy + 20.0),
        confidence=confidence,
        class_id=class_id,
        class_name=class_name,
        centroid=(cx, cy),
        frames_seen=frames_seen,
    )


class TestVirtualLineCounter:
    """[REQ-CVA-07] Centroid side-change virtual line counting without double counting."""

    def test_req_cva_07_centroid_crossing_and_no_double_count(self) -> None:
        """[REQ-CVA-07] Verify IN/OUT direction, exact-line landing, segment bounds, and jitter dedup."""
        gate_line = CountingLineSpec(
            line_id=1,
            name="main_gate_line",
            frame_width=1280,
            frame_height=720,
            coordinates=((150, 420), (1130, 420)),
            in_direction="negative",  # y: 450 (cross>0) -> 390 (cross<0) == IN
        )
        counter = VirtualLineCounter([gate_line])

        # Frame 0: Track 1 below line (y=450), Track 2 above line (y=390), Track 3 outside x-segment (x=50)
        ev0 = counter.update(
            [
                _make_track(1, 500.0, 450.0, class_id=2, class_name="car"),
                _make_track(2, 700.0, 390.0, class_id=0, class_name="person"),
                _make_track(3, 50.0, 450.0, class_id=3, class_name="motorcycle"),
            ],
            frame_index=0,
            video_time_s=0.0,
            frame_size=(1280, 720),
        )
        assert ev0 == []

        # Frame 1: Track 1 crosses upward (IN), Track 2 crosses downward (OUT), Track 3 passes left of [150, 1130]
        ev1 = counter.update(
            [
                _make_track(1, 500.0, 390.0, class_id=2, class_name="car"),
                _make_track(2, 700.0, 450.0, class_id=0, class_name="person"),
                _make_track(3, 50.0, 390.0, class_id=3, class_name="motorcycle"),
            ],
            frame_index=1,
            video_time_s=0.04,
            frame_size=(1280, 720),
        )
        assert len(ev1) == 2
        by_track: dict[int, CrossingEvent] = {e.tracker_track_id: e for e in ev1}
        assert by_track[1].direction == "IN" and by_track[1].class_id == 2
        assert by_track[2].direction == "OUT" and by_track[2].class_id == 0
        assert 3 not in by_track  # Outside segment [150, 1130] must NOT trigger

        # Frames 2 & 3: Track 1 hesitates and jitters back-and-forth across y=420 -> ZERO duplicate counts!
        ev2 = counter.update(
            [_make_track(1, 502.0, 435.0, class_id=2)],
            frame_index=2,
            video_time_s=0.08,
            frame_size=(1280, 720),
        )
        ev3 = counter.update(
            [_make_track(1, 503.0, 385.0, class_id=2)],
            frame_index=3,
            video_time_s=0.12,
            frame_size=(1280, 720),
        )
        assert ev2 == [] and ev3 == []

        # Track 4 lands strictly ON y=420.0 first, then moves to y=395.0 -> must still count IN once!
        assert (
            counter.update(
                [_make_track(4, 600.0, 445.0, class_id=4, class_name="bus")],
                frame_index=4,
                video_time_s=0.16,
                frame_size=(1280, 720),
            )
            == []
        )
        assert (
            counter.update(
                [_make_track(4, 600.0, 420.0, class_id=4, class_name="bus")],
                frame_index=5,
                video_time_s=0.20,
                frame_size=(1280, 720),
            )
            == []
        )
        ev6 = counter.update(
            [_make_track(4, 600.0, 395.0, class_id=4, class_name="bus")],
            frame_index=6,
            video_time_s=0.24,
            frame_size=(1280, 720),
        )
        assert len(ev6) == 1 and ev6[0].tracker_track_id == 4 and ev6[0].direction == "IN"

        summary = counter.get_summary()
        assert summary.total_in == 2
        assert summary.total_out == 1
        assert summary.by_class[2]["IN"] == 1
        assert summary.by_class[4]["IN"] == 1
        assert summary.by_class[0]["OUT"] == 1

    def test_req_cva_07_resolution_scaling_and_positive_direction(self) -> None:
        """[REQ-CVA-07] Scale coordinates proportionally when actual frame size differs from config."""
        line_spec = CountingLineSpec(
            line_id=2,
            name="east_gate_line",
            frame_width=1280,
            frame_height=720,
            coordinates=((200, 400), (1000, 400)),
            in_direction="positive",  # y: 570 (cross<0 wrt 600) -> 630 (cross>0 wrt 600) == IN
        )
        counter = VirtualLineCounter([line_spec])

        # Actual frame is 1920x1080 (1.5x scale -> scaled y = 400 * 1.5 = 600, x in [300, 1500])
        scaled_pts = counter.scaled_endpoints(2, frame_size=(1920, 1080))
        assert scaled_pts == ((300.0, 600.0), (1500.0, 600.0))

        counter.update(
            [_make_track(10, 900.0, 570.0, class_id=1, class_name="bicycle")],
            frame_index=0,
            video_time_s=0.0,
            frame_size=(1920, 1080),
        )
        events = counter.update(
            [_make_track(10, 900.0, 630.0, class_id=1, class_name="bicycle")],
            frame_index=1,
            video_time_s=0.04,
            frame_size=(1920, 1080),
        )
        assert len(events) == 1
        assert events[0].direction == "IN"
        assert events[0].class_id == 1


class TestByteTrackerAndDetector:
    """[REQ-CVA-07] ByteTrack two-stage IoU association, majority class vote, and detector/capture."""

    def test_req_cva_07_bytetrack_two_stage_association_and_majority_class_vote(self) -> None:
        """[REQ-CVA-07] Maintain stable tracker_track_id across low-conf occlusion & majority-vote class."""
        cfg = TrackerConfig(
            tracker_type="bytetrack",
            track_high_thresh=0.5,
            track_low_thresh=0.1,
            new_track_thresh=0.6,
            track_buffer=2,
            match_thresh=0.8,
            fuse_score=True,
        )
        tracker = ByteTrackerWrapper(cfg)

        # Frame 0: High-conf bus (class 4, conf=0.90) spawns track 1
        t0 = tracker.update(
            [Detection((100.0, 200.0, 200.0, 300.0), confidence=0.90, class_id=4, class_name="bus")],
            frame_index=0,
            video_time_s=0.0,
        )
        assert len(t0) == 1
        tid = t0[0].tracker_track_id
        assert t0[0].class_id == 4

        # Frame 1: Partial occlusion drops conf to 0.25 (low-stage match) & flickers class to truck (5)
        t1 = tracker.update(
            [Detection((108.0, 200.0, 208.0, 300.0), confidence=0.25, class_id=5, class_name="truck")],
            frame_index=1,
            video_time_s=0.04,
        )
        assert len(t1) == 1
        assert t1[0].tracker_track_id == tid
        # Confidence-weighted vote: bus (0.90) > truck (0.25) -> stays class 4 ('bus')!
        assert t1[0].class_id == 4 and t1[0].class_name == "bus"

        # Frames 2, 3, 4: Empty detections -> after exceeding track_buffer=2, track expires cleanly
        tracker.update([], frame_index=2, video_time_s=0.08)
        tracker.update([], frame_index=3, video_time_s=0.12)
        tracker.update([], frame_index=4, video_time_s=0.16)
        expired = tracker.pop_closed_tracks()
        assert any(tr.tracker_track_id == tid and tr.class_id == 4 for tr in expired)

    def test_req_cva_07_coco_to_campus6_remapping_and_video_source(self, tmp_path: Path) -> None:
        """[REQ-CVA-07] Remap 80-class COCO indices to Campus6 0..5 and stream frames via VideoSource."""
        model_cfg = ModelConfig(
            scale="yolov8s",
            weights_path="models/weights/yolov8s.pt",
            imgsz=640,
            conf_threshold=0.25,
            iou_threshold=0.45,
            device="cpu",
            half=False,
            classes={0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"},
            coco_class_map={0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5},
        )
        # Map COCO class 5 (bus -> 4), COCO class 7 (truck -> 5), and filter COCO class 16 (dog -> None)
        assert YOLODetector.resolve_campus_class_id(5, num_model_classes=80, cfg=model_cfg) == 4
        assert YOLODetector.resolve_campus_class_id(7, num_model_classes=80, cfg=model_cfg) == 5
        assert YOLODetector.resolve_campus_class_id(16, num_model_classes=80, cfg=model_cfg) is None
        # Fine-tuned 6-class Campus6 model maps 0..5 identity
        assert YOLODetector.resolve_campus_class_id(4, num_model_classes=6, cfg=model_cfg) == 4

        # Verify IterableFrameSource and OpenCVVideoSource yield FramePackets cleanly
        synth_frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(3)]
        mem_packets = list(IterableFrameSource(synth_frames, fps=10.0))
        assert len(mem_packets) == 3
        assert isinstance(mem_packets[1], FramePacket)
        assert mem_packets[1].frame_index == 1 and abs(mem_packets[1].video_time_s - 0.1) < 1e-6

        mp4_path = tmp_path / "mini.mp4"
        writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
        for fr in synth_frames:
            writer.write(fr)
        writer.release()

        with OpenCVVideoSource(mp4_path) as src:
            file_packets = list(src)
        assert len(file_packets) == 3
        assert file_packets[0].width == 64 and file_packets[0].height == 48

