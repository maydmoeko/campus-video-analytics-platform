# `SPEC-003` — Two-Role CCTV Lifecycle Platform: In-App COCO-Assisted Annotation, FPS-Adaptive Pipeline, Illumination/Shadow Robustness & 4-Gate Model Testing

- **Spec ID:** `SPEC-003`
- **Author:** `HTA` (Ma May D Moe Ko, `M.C.Sc-BIS_52`, UCSY)
- **Date:** `2026-11-12`
- **Task Cost Class:** `Class L: Full Spec`
- **AI Boundary Tier:** `Tier 2: Human Approval Required`
- **Status:** `APPROVED`

---

## Part A: Core Micro-Spec

### 1. Problem & Goal (and Non-Goals)

- **Problem:** Campus gate CCTV deployment requires strict operational separation between **`Admin`** (who extracts provenance frames from recorded CCTV videos at camera-specific `FPS`, runs COCO pretrained `YOLOv8` pre-annotation, refines bounding boxes and tags lighting/glare/shadows/hard-negatives, trains `YOLOv8n/s/m` in `FP32` on GTX 1080, runs a 4-gate validation suite, and selects which YOLOv8 sub-variant runs in each pipeline slot) and **`Viewer`** (live monitor who watches simultaneous annotated CCTV streaming and real-time `IN`/`OUT` object counts with zero configuration controls).
- **Goals:** Deliver `[REQ-CVA-16]` through `[REQ-CVA-21]` while keeping all `45` existing `SPEC-001` and `SPEC-002` tests 100% green.
- **Non-Goals:** Paid external cloud annotation dependencies, FP16/AMP execution on Pascal GP104, or destructive modification of append-only 3NF audit tables.

### 2. Numbered Requirements & Testable Acceptance Criteria (`Given / When / Then`)

- **`[REQ-CVA-16]` (Strict Two-Role `Admin` vs. Read-Only `Viewer` UI & API Isolation):**
  - **Given** an authenticated `Viewer` session vs. an `Admin` session,
  - **When** `Viewer` loads `/` or requests `/annotate` or any Admin lifecycle endpoint (`/api/annotate/*`, `/api/models/routing`, `/api/evaluate/run`, `/api/train`),
  - **Then** `Viewer`'s sidebar exposes only `Monitoring` (`Overview` and `Traffic Reports`) with zero stream/annotation/training controls and receives `403 Forbidden` on Admin routes, whereas `Admin` accesses the full lifecycle workspace.

- **`[REQ-CVA-17]` (In-App FPS-Aware CCTV Frame Extraction & COCO Pretrained Auto-Annotation Studio):**
  - **Given** an `Admin` selecting a repo-local CCTV `.mp4` clip, `native_fps`, `sample_fps`, and a COCO pretrained YOLOv8 variant (`yolov8n`/`yolov8s`/`yolov8m`),
  - **When** `POST /api/annotate/extract`, `POST /api/annotate/auto-label`, `POST /api/annotate/save`, and `POST /api/annotate/finalize` execute,
  - **Then** frames are sampled at `stride = max(1, round(native_fps / sample_fps))`, pre-labeled in `FP32` (`half=False`) mapping COCO `{0,1,2,3,5,7} -> Campus6 {0..5}`, persisted as validated normalized `[0,1]` YOLO `.txt` labels (including empty `.txt` hard-negative shadow/reflection frames and environmental condition tags), and partitioned into leakage-free `train/val/test` session splits.

- **`[REQ-CVA-18]` (CCTV `FPS`-Adaptive ByteTrack, Ghost Persistence Guard & Latest-Frame Live Buffer):**
  - **Given** a camera stream configured with `native_fps` (`10–30 FPS`) and `lost_hold_seconds` (`1.2s`),
  - **When** `ByteTrackerWrapper.from_camera_fps(...)`, `VirtualLineCounter(..., min_track_frames=...)`, and `LatestFrameVideoSource` execute,
  - **Then** `track_buffer` scales proportionally (`max(5, round(lost_hold_seconds * native_fps))`), stage-1 IoU association adapts for low-FPS displacement (`<= 12 FPS`), transient reflection ghosts shorter than `min_track_frames` never emit crossings, and live RTSP capture drops stale frames via a `maxsize=1` latest-frame slot.

- **`[REQ-CVA-19]` (Illumination, Darkness, Shadow & Reflection Robustness Pipeline):**
  - **Given** low-light CCTV frames (`mean_luma < clahe_luma_threshold`), bright daylight frames, or outside-gate reflection/shadow boxes,
  - **When** `PhotometricPreconditioner` and `filter_detections_by_roi_and_geometry` execute before tracking and `build_train_kwargs(..., profile="campus_lighting")` prepares fine-tuning,
  - **Then** low-light frames receive `LAB` `L`-channel CLAHE enhancement while bright daylight frames bypass CLAHE untouched, detections outside `roi_polygon` or violating `min_box_area_px` / `max_aspect_ratio` are filtered out, and `train.py` injects explicit `FP32` photometric augmentation (`hsv_h`, `hsv_s`, `hsv_v`, `erasing`, `mosaic`, `fliplr`, `amp=False`, `half=False`).

- **`[REQ-CVA-20]` (Granular 4-Slot YOLOv8 Sub-Variant & Checkpoint Routing):**
  - **Given** registered `ModelVersion` rows and YOLOv8 sub-variants (`yolov8n`, `yolov8s`, `yolov8m`),
  - **When** `Admin` updates routing via `POST /api/models/routing`,
  - **Then** `Admin` independently configures `pre_annotation_model`, `training_base_scale`, `evaluation_candidate_model_id`, and `active_live_detector_model_id` (enforcing Gate `T4` promotion certification unless `force_promote=True`, and thread-safely hot-swapping `PipelineOrchestrator`'s detector).

- **`[REQ-CVA-21]` (Disciplined 4-Gate Dataset & Model Testing Runner):**
  - **Given** a candidate `ModelVersion`, annotated `splits/test.txt` with lighting/shadow tags, and a directional counting validation sequence,
  - **When** `GateEvaluationRunner.run_all_gates(...)` (or `POST /api/evaluate/run`) executes,
  - **Then** the runner evaluates **Gate T1** (Dataset 6-point health & zero split leakage), **Gate T2** (Overall + Stratified Per-Condition `day` / `low_light` / `glare` / `shadow_reflection` Precision, Recall, F1, `mAP@0.5` + hard-negative false-positive count), **Gate T3** (`MOTA`, `IDF1`, `IDSW%` + simulated FPS stride stress test), and **Gate T4** (`IN`/`OUT` Counting Accuracy), persisting append-only rows in `evaluation_runs`, `evaluation_metrics_by_class`, and `count_validations`.

### 3. Security, Privacy & AI-Boundary Check

- **Zero Tier 3 Violations:** Never read `.env` or `note.txt`; enforce repo-relative paths, sanitized image filenames, normalized `[0,1]` box bounds, session CSRF tokens, and `@roles_required("Admin")` guards.
- **GTX 1080 Guard:** Enforce `half=False` and `amp=False` across pre-annotation, training, evaluation, and live streaming.

### 4. Traceability & Test Plan

| Requirement ID | Test File | Test Function |
| :--- | :--- | :--- |
| `[REQ-CVA-16]` | `tests/integration/test_admin_lifecycle_and_rbac.py` | `test_req_cva_16_two_role_admin_vs_viewer_strict_isolation` |
| `[REQ-CVA-17]` | `tests/integration/test_admin_lifecycle_and_rbac.py` | `test_req_cva_17_coco_preannotation_canvas_save_and_hard_negative` |
| `[REQ-CVA-18]` | `tests/unit/test_fps_photometric_and_testing_gates.py` | `test_req_cva_18_fps_adaptive_bytetrack_and_ghost_persistence_guard` |
| `[REQ-CVA-19]` | `tests/unit/test_fps_photometric_and_testing_gates.py` | `test_req_cva_19_low_light_clahe_roi_shadow_filter_and_fp32_aug_profile` |
| `[REQ-CVA-20]` | `tests/integration/test_admin_lifecycle_and_rbac.py` | `test_req_cva_20_per_slot_yolov8_variant_routing_and_live_promotion` |
| `[REQ-CVA-21]` | `tests/unit/test_fps_photometric_and_testing_gates.py` | `test_req_cva_21_four_gate_stratified_condition_and_counting_evaluation` |

---

## Part B: Extended Class L Sections

### 5. Context & Architecture Background
- Extends `SPEC-001` (3NF PostgreSQL 17 operational/benchmark schema + `FP32` pipeline) and `SPEC-002` (Dataset curation/profiler + Bright-White Minimalist Content-Scroll UI shell).

### 6. Edge Cases, Concurrency & Failure Modes
- Single-GPU `training_lock` prevents concurrent heavy training/evaluation jobs (`409 Conflict` if busy).
- Atomic `swap_detector` lock inside `PipelineOrchestrator` prevents mid-frame race conditions during live model promotion.
- Empty `boxes=[]` with `is_hard_negative=True` writes valid zero-byte `.txt` files so YOLOv8 suppresses campus shadows and reflections.

### 7. Performance SLA & Complexity Constraints
- `8×`-subsampled luminance gate executes in `< 0.1 ms` per `1280×720` frame (`0 ms` CLAHE cost on bright daylight frames; `< 2 ms` C++ OpenCV `LAB-CLAHE` on dark frames).
- `LatestFrameVideoSource` (`maxsize=1`) bounds live RTSP queue depth to `O(1)` frame memory with zero cumulative lag.

### 8. Design Notes & Alternatives Considered
- **Selected:** Built-in HTML5 Canvas Annotation Studio (`/annotate`) + server-side `FP32` COCO `YOLODetector` assist.
- **Rejected:** External Dockerized annotation suites that compete for system RAM alongside GTX 1080 and PostgreSQL 17.

### 9. Rollout, Migration & Rollback Plan
- Zero destructive DB migrations; persists lifecycle settings in `configs/lifecycle.yaml` and dataset condition tags in `data/datasets/campus6/annotations_meta.json`, while writing evaluation runs into existing Domain 3 append-only tables.

### 10. Human Sign-Off
- Approved by `HTA` on `2026-11-12`.

