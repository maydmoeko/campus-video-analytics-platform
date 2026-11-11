# Specification (`pb-spec`): Second Seminar End-to-End Video Analytics Platform & Dashboard

- **Spec ID:** `SPEC-001`
- **Title:** `Second Seminar Recorded-Video Detection, ByteTrack Tracking, Virtual Line Counting & Flask Web Dashboard`
- **Author:** `HTA` (Ma May D Moe Ko, `M.C.Sc-BIS_52`)
- **Date:** `2026-11-10`
- **Task Cost Class ([docs/standards/quota-efficiency.md](file:///D:/hta/M.C.Sc_Repo/trellis/docs/standards/quota-efficiency.md)):** `Class L: Full Spec` (Decomposed into 4 Class M Implementation Phases)
- **AI Boundary Tier ([docs/standards/ai-boundary.md](file:///D:/hta/M.C.Sc_Repo/trellis/docs/standards/ai-boundary.md)):** `Tier 2: Human Approval Required`
- **Status:** `READY FOR APPROVAL`

> [!IMPORTANT]
> **Dual-Tier Spec Gate (`F12` / `/pb-spec`):**
> This Full 10-Section Specification defines the requirements, 4-domain normalized database schema, relative file-path storage policy, and test traceability for the **Second Seminar** milestone of `campus-video-analytics-platform`. Per Trellis rules, human approval (`HTA`) is required before writing production implementation code.

---

## Part A: Core Micro-Spec

### 1. Problem & Goal (and Non-Goals)

- **Problem Statement:**
  `campus-video-analytics-platform` has its repository structure, COCO-aligned `data.yaml`, `E1`–`E4` experiment configs, and Slide 31 metric functions in place (`fd8cb01`), but the core pipeline packages (`common`, `capture`, `detection`, `tracking`, `counting`, `storage`, `pipeline`, `dashboard`) and CLI scripts (`train.py`, `evaluate.py`, `run_pipeline.py`, `seed_db.py`) are still `0`-byte skeleton files. For the **Second Seminar**, the platform must extract frames from recorded campus-gate videos, train/evaluate `YOLOv8n/s/m` in `FP32`, run `YOLOv8 + ByteTrack + Virtual Line Counting` on recorded `.mp4` videos, persist crossing events to the 4-domain normalized relational database, and stream annotated video + live counts to a **Flask** Dark-Mode Web Dashboard with RBAC.
- **Goals (Second Seminar Scope):**
  1. **Phase 1 (Dataset Frame Extraction & Split CLI):** Extract frames from `data/raw/video_records/<session>/*.mp4` at a configurable sampling FPS (`2`–`5` FPS) into `data/interim/frames/<session>/` with provenance filenames (`gateA_<YYYYMMDD>_<clip>_f<frame:06d>.jpg`), generate leakage-free `splits/{train,val,test}.txt` using relative paths, and keep all binary files (`*.mp4`, `*.jpg`, `*.pt`) on the filesystem (`DATA_DIR` / project root) rather than in the database.
  2. **Phase 2 (Model Training & `E1`–`E3` Evaluation Scripts):** Implement `scripts/train.py` and `scripts/evaluate.py` to run `YOLOv8n`, `YOLOv8s`, and `YOLOv8m` in `FP32` (`half=False` on GTX 1080) and record Precision, Recall, F1, `mAP@0.5`, `mAP@0.5:0.95`, `MOTA`, `IDF1`, `ID Switch Rate`, `Counting Accuracy`, and `FPS`.
  3. **Phase 3 (Core Detection, ByteTrack & Virtual Line Counting Pipeline + 4-Domain 3NF Storage):** Implement `common/`, `capture/`, `detection/`, `tracking/`, `counting/` (centroid side-change rule, each track ID counted at most once per direction `IN`/`OUT`), `storage/` (4-domain normalized SQLAlchemy models + Alembic migration compatibility from [campus-video-analytics-schema.md](file:///d:/hta/M.C.Sc_Repo/Research%20Repo/campus-video-analytics-learning-log/milestones/00-onprogress-documents/campus-video-analytics-schema.md)), and `pipeline/orchestrator.py`.
  4. **Phase 4 (Flask Web Dashboard with MJPEG Stream, Live Counters, Chart.js Reports & RBAC):** Implement `dashboard/` using **Flask** (background worker thread + MJPEG `/video_feed` + REST endpoints + `HTML5/Bootstrap 5/Jinja2/Chart.js`), supporting 3 RBAC roles (`Admin`, `Operator`, `Viewer`), Dark-Mode SOC UI, bounding boxes + track IDs + virtual counting line overlay, real-time counter cards, historical Chart.js reports + CSV export, and background training/configuration controls.
- **Non-Goals (Deferred to Third Seminar):**
  - Live hardware deployment on the physical Raspberry Pi 3 edge relay over campus LAN (`Experiment E4` live RTSP vs. relayed comparison is scheduled for the Third Seminar / Final Defense, though `capture/` keeps the stream URL interface ready).
  - Heavy React/Vue SPA rewrite (use server-rendered `Flask + HTML5 + Bootstrap 5 + Jinja2 + Vanilla JS + Chart.js` for rapid Second Seminar delivery).

---

### 2. Numbered Requirements & Testable Acceptance Criteria (`Given / When / Then`)

- **`[REQ-CVA-05]` (Frame Extraction, Provenance Naming & Relative Path Storage):**
  - **Given** recorded `.mp4` clips under `data/raw/video_records/<session>/` and a target sampling rate (e.g., `fps=2.0`),
  - **When** `extract_frames_from_video` in `scripts/prepare_dataset.py` processes a clip,
  - **Then** it writes sampled frames to `data/interim/frames/<session>/` named `<camera>_<YYYYMMDD>_<clip>_f<frame_idx:06d>.jpg` and returns relative paths without frame-level data leakage across splits or storing binary image BLOBs in the database.

- **`[REQ-CVA-06]` (Configuration Loader & GTX 1080 FP32 Guard):**
  - **Given** `configs/model.yaml`, `configs/tracking.yaml`, `configs/counting_lines.yaml`, and `configs/db.yaml`,
  - **When** `video_analytics.common.config.load_yaml_config` loads the configuration,
  - **Then** environment variables (`${VAR:-default}`) are interpolated, `half` defaults to `False` (enforcing `FP32` for Pascal GTX 1080), and the 6 campus classes `{0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}` are validated.

- **`[REQ-CVA-07]` (Centroid Side-Change Virtual Line Counting Without Double Counting):**
  - **Given** a configured `CountingLine` (`coordinates=[A, B]`, `frame_width`, `frame_height`, `in_direction IN ('positive', 'negative')` using cross-product $(B - A) \times (P - A)$) and a tracked object (`tracker_track_id`, confidence-weighted majority `class_id`, trajectory of centroids),
  - **When** the object's centroid crosses the line segment between consecutive frames while `deactivated_at IS NULL`,
  - **Then** `VirtualLineCounter` scales coordinates proportionally if frame dimensions differ from `(frame_width, frame_height)`, resolves `direction='IN'|'OUT'` from `in_direction`, emits at most **one** `CrossingEvent` per `(track_id, line_id)`, and ignores any subsequent boundary jitter/oscillations of that `track_id` on the same `line_id`.

- **`[REQ-CVA-08]` (Reviewed 3NF Operational Storage, 3-Tier UTC Audit Timestamps & Dialect Portability):**
  - **Given** the implemented Seminar-2 schema (`docs/schema_seminar2.sql`, `storage/models.py`, `migrations/versions/0001_initial_seminar2.py`) running on PostgreSQL or `sqlite:///:memory:` (`BigIntPK`, `JSONType`, `UTCDateTime`),
  - **When** the 7 Seminar-2 tables (`ObjectClass` [seeded `0..5`], `Camera` [`TimestampMixin + SoftDeleteMixin`, partial unique `ux_cameras_name` where `deleted_at IS NULL`], `ModelVersion` [`kind IN ('detector','tracker')`], `CountingLine` [`deactivated_at IS NULL` = active], `PipelineRun` [`recorded_start_at`, `TimestampMixin`], `Track` [`UNIQUE(pipeline_run_id, tracker_track_id)`], and append-only `DetectionEvent` [`CreatedMixin`, `UNIQUE(track_id, line_id)`]) are used via `AnalyticsRepository`,
  - **Then** `AnalyticsRepository` validates `detector_model.kind == 'detector'` and `tracker_model.kind == 'tracker'`, filters soft-deleted cameras via `Camera.not_deleted()`, stores UTC-aware `event_timestamp = recorded_start_at + video_time_s` (measuring `E4` lag via `created_at - event_timestamp`), rejects naive datetimes/absolute paths/RTSP credentials, and returns accurate hourly and per-class `IN`/`OUT` summaries.

- **`[REQ-CVA-09]` (End-to-End Pipeline Orchestrator & Singleton Model Lifecycle):**
  - **Given** a recorded video clip or frame iterable, a detector, a tracker, and a virtual line counter,
  - **When** `PipelineOrchestrator.process_frame` runs on consecutive frames,
  - **Then** it executes `decode -> detect -> track -> count -> store`, measures end-to-end `FPS` and `inference_ms`, draws bounding boxes, track IDs, and the virtual counting line onto the frame, and updates the live state snapshot without reloading model weights per frame.

- **`[REQ-CVA-10]` (Flask Web Dashboard, MJPEG Streaming & RBAC Authorization):**
  - **Given** the Flask web dashboard application (`src/video_analytics/dashboard/app.py`) with seeded roles (`Admin`, `Operator`, `Viewer`),
  - **When** an unauthenticated user requests dashboard pages or `/api/stats`, they are redirected/rejected (`302`/`401`); when a `Viewer` attempts a `POST` to `/api/settings` or `/api/train`, they receive `403 Forbidden`; and when an authenticated user accesses `/`, `/api/stats`, `/video_feed`, or `/api/reports/export.csv`,
  - **Then** the Flask app serves the Dark-Mode UI, live JSON counters (`IN`/`OUT` by class, active inside campus count, `FPS`), `multipart/x-mixed-replace` MJPEG frames from the background pipeline worker, and downloadable CSV traffic reports.

---

### 3. Security, Privacy & AI-Boundary Check ([ai-boundary.md](file:///D:/hta/M.C.Sc_Repo/trellis/docs/standards/ai-boundary.md))

- [x] **No Tier 3 Violations:** No production secrets, unredacted customer PII/PAN data, production DB mutations, or test weakening delegated to AI. Passwords for seeded local roles use salted password hashes (`werkzeug.security`), and session secret keys + DB credentials are read from environment variables (`.env`).
- **Tier 2 Human Review Areas Touched:**
  - `Feature / business logic` (`VirtualLineCounter`, `PipelineOrchestrator`, `prepare_dataset.py`)
  - `Database schema / ORM models` (`storage/models.py`, `storage/repository.py`, 4-domain schema)
  - `API contract & Web routes` (`dashboard/app.py` Flask routes: `/video_feed`, `/api/stats`, `/api/train`, `/api/settings`)
  - `Authentication / authorization / input validation` (RBAC login & role decorators for `Admin`, `Operator`, `Viewer`)

---

### 4. Traceability & Test Plan ([testing-standard.md](file:///D:/hta/M.C.Sc_Repo/trellis/docs/standards/testing-standard.md))

| Requirement ID | Test Level | Target Test File & Test Name |
| :--- | :--- | :--- |
| `[REQ-CVA-05]` | `Unit` | `tests/unit/test_prepare_dataset_extraction.py :: TestFrameExtraction::test_req_cva_05_extract_frames_provenance_naming` |
| `[REQ-CVA-06]` | `Unit` | `tests/unit/test_common_config.py :: TestConfigLoader::test_req_cva_06_load_yaml_and_fp32_guard` |
| `[REQ-CVA-07]` | `Unit` | `tests/unit/test_counting.py :: TestVirtualLineCounter::test_req_cva_07_centroid_crossing_and_no_double_count` |
| `[REQ-CVA-08]` | `Integration` | `tests/integration/test_storage_repository.py :: TestStorageRepository::test_req_cva_08_4domain_3nf_persistence_and_aggregates` |
| `[REQ-CVA-09]` | `Integration` | `tests/integration/test_pipeline_orchestrator.py :: TestPipelineOrchestrator::test_req_cva_09_end_to_end_frame_processing` |
| `[REQ-CVA-10]` | `Integration / Contract` | `tests/integration/test_dashboard_app.py :: TestDashboardRBACAndStreaming::test_req_cva_10_rbac_stats_mjpeg_and_csv` |

---

## Part B: Extended Sections (Class L)

### 5. Context & Architecture Background

```mermaid
flowchart TB
    subgraph Layer1["1. Presentation Layer (Dark-Mode SOC UI — Jinja2 + Bootstrap 5 + Chart.js)"]
        UI1["Live Analytics View\n(MJPEG Player + IN/OUT Cards + Live Feed)"]
        UI2["Historical Reports View\n(Chart.js Peak Hours + CSV Export)"]
        UI3["Dataset & Training View\n(Splits Explorer + E1-E4 Metrics)"]
        UI4["Settings & Line Config View\n(Conf/IoU Sliders + Line Coordinates)"]
    end

    subgraph Layer2["2. Flask Web & API Layer (dashboard/)"]
        AUTH["Session Auth & RBAC Guard\n(Domain 0: Admin | Operator | Viewer)"]
        STREAM["GET /video_feed\n(Flask Response multipart/x-mixed-replace MJPEG)"]
        API["REST Endpoints\n(/api/stats, /api/events, /api/train, /api/settings)"]
    end

    subgraph Layer3["3. Task Processing & ML Engine Layer (src/video_analytics/)"]
        ORCH["PipelineOrchestrator\n(Singleton Model + Background Worker Thread)"]
        DET["YOLODetector (YOLOv8n/s/m, FP32)"]
        TRK["ByteTrackerWrapper (Track IDs)"]
        CNT["VirtualLineCounter (Centroid IN/OUT)"]
    end

    subgraph Layer4["4. Storage & Persistence Layer (storage/ & Filesystem)"]
        DB[("PostgreSQL (Primary + Alembic) /\nSQLite (Dev & Tests)\n4-Domain 3NF Schema")]
        FS[("Filesystem (Relative Paths):\ndata/raw/video_records/*.mp4\ndata/datasets/campus6/\nmodels/weights/*.pt")]
    end

    Layer1 --> AUTH --> STREAM & API
    STREAM & API --> ORCH
    ORCH --> DET --> TRK --> CNT --> DB
    ORCH --> FS
```

- **4-Domain Relational Architecture ([campus-video-analytics-schema.md](file:///d:/hta/M.C.Sc_Repo/Research%20Repo/campus-video-analytics-learning-log/milestones/00-onprogress-documents/campus-video-analytics-schema.md)):**
  - **Domain 0 (`roles`, `users`):** Manages RBAC (`Admin`, `Operator`, `Viewer`) and user foreign keys (`datasets.created_by`, `evaluation_runs.executed_by`).
  - **Domain 1 (`edge_devices`, `cameras`, `object_classes`, `model_versions`, `counting_lines`, `tracks`, `detection_events`):** Core operational pipeline tables in 3NF.
  - **Domain 2 (`datasets`, `annotators`, `annotations`, `dataset_splits`):** Ground-truth annotations and split manifests with relative file paths.
  - **Domain 3 (`hardware_configs`, `evaluation_runs`, `evaluation_metrics_by_class`, `count_validations`):** Thesis benchmark and counting accuracy records (`E1`–`E4`).

---

### 6. Edge Cases, Concurrency & Failure Modes

- **Blocking ML Operations vs. Flask Web Responsiveness:**
  - **Singleton Model Management:** `YOLODetector` loads `yolov8*.pt` once at startup/pipeline initialization and reuses it across frames (`[REQ-CVA-09]`).
  - **Background Video & Training Workers:** The video processing loop and model training (`POST /api/train`) run in managed background threads with a `threading.Lock()` mutex so only one GPU-bound training job can execute on the GTX 1080 at a time (`409 Conflict` if a job is already running), while Flask HTTP requests read the latest frame and counters in `< 5 ms`.
- **Centroid Hesitation on the Counting Line (Slide 24):**
  - An object (e.g., pedestrian or slow car at the gate) may pause on the virtual line and jitter across the boundary multiple times. `VirtualLineCounter` records `counted_in: Set[int]` and `counted_out: Set[int]` per line so each `track_id` is counted at most once per direction (`[REQ-CVA-07]`).
- **Missing Weights or Empty Video Source in Test/CI Environments:**
  - When running unit/integration tests without a GPU or `.pt` file present, `YOLODetector` and `PipelineOrchestrator` accept a pluggable detector/frame provider so CI and local tests run deterministically in `< 2 seconds`.

---

### 7. Performance SLA & Complexity Constraints ([performance-sla.md](file:///D:/hta/M.C.Sc_Repo/trellis/docs/standards/performance-sla.md))

- **Real-Time Pipeline Throughput (Slide 13, 25, 31):**
  - **End-to-End FPS (`decode -> detect -> track -> count -> store`):** $\ge 20\text{ FPS}$ on NVIDIA GeForce GTX 1080 (8 GB, `FP32`).
  - **Single-Frame Inference Time:** $< 50\text{ ms}$ per frame at $640\times640$.
  - **Per-Frame Counting Complexity:** $\mathcal{O}(T \cdot L)$ where $T$ is active tracks in the current frame ($T \le 100$) and $L$ is active counting lines ($L \le 4$) — constant-time cross-product sign check per track.
- **Database Write Efficiency:**
  - Database writes occur **only when a line-crossing event triggers** (not on every frame for non-crossing bounding boxes), and binary files (`*.mp4`, `*.jpg`, `*.pt`) are never stored in DB BLOBs, keeping I/O overhead negligible ($< 1\text{ ms}$) during live 25 FPS streaming.

---

### 8. Design Notes & Alternatives Considered

- **Confirmed Decision 1 (Keep Flask with Background Worker Thread + MJPEG + REST Endpoints):** Confirmed by `HTA` to stay 100% consistent with the approved First Seminar slides (Slides 9, 13, 16) and `pyproject.toml`.
- **Confirmed Decision 2 (Relative File Paths on Filesystem vs. DB BLOBs):** Storing `*.mp4`, `*.jpg`, and `*.pt` on disk and saving relative paths (`frame_ref`, `image_path`, `label_path`, `weights_path`) in the database keeps PostgreSQL/SQLite backups fast and lightweight.
- **Confirmed Decision 3 (3NF Normalization on `detection_events`):** `class_id` and `camera_id` are stored on `tracks` rather than duplicated on `detection_events`; queries join `detection_events -> tracks` to preserve 3NF.

---

### 9. Rollout, Migration & Rollback Plan

- **Incremental 4-Phase Rollout (Class M Phases):**
  1. **Phase 1:** `common/` (`config.py`, `logging.py`) + `scripts/prepare_dataset.py` (frame extraction CLI with relative paths) + unit tests (`[REQ-CVA-05]`, `[REQ-CVA-06]`).
  2. **Phase 2:** `counting/`, `detection/`, `tracking/`, `capture/` + unit tests (`[REQ-CVA-07]`).
  3. **Phase 3:** `storage/` (`models.py` covering all 4 domains, `repository.py`, `session.py`), `pipeline/orchestrator.py`, `scripts/{seed_db.py,train.py,evaluate.py,run_pipeline.py}` + integration tests (`[REQ-CVA-08]`, `[REQ-CVA-09]`).
  4. **Phase 4:** `dashboard/` (`app.py`, `routes/`, `templates/`, `static/`) with Flask RBAC (`Admin`, `Operator`, `Viewer`), MJPEG `/video_feed`, `/api/stats`, and CSV export + integration tests (`[REQ-CVA-10]`).
- **Rollback Procedure:** Each phase is self-contained and verified by `python -m unittest`; any phase can be reverted cleanly via `git revert` without affecting raw dataset files in `data/raw/`.

---

### 10. Open Questions & Human Sign-Off

- **Resolved Decisions (`HTA`):**
  1. **Web Framework:** Confirmed **Flask** (with background worker thread + MJPEG `/video_feed` + REST endpoints + `Jinja2/Bootstrap 5/Chart.js`).
  2. **Database & Storage:** Confirmed **4-Domain Normalized Schema** (`Domain 0` `roles`/`users` with `'Admin' | 'Operator' | 'Viewer'`, `Domain 1` Core Operational, `Domain 2` Dataset & Annotation with `created_by`, `Domain 3` Evaluation & Benchmark with `executed_by`), **PostgreSQL + Alembic** primary / **SQLite** local & test compatibility, and **relative file paths** on disk (zero binary BLOBs in DB).

- **Human Approval:**
  - [ ] Approved by `HTA` on `2026-11-10`
