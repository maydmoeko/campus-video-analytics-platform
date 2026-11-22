# `SPEC-005`: Reproducible 6-Group ML Lifecycle Platform & Local CPU CVAT Integration

- **Spec ID:** `SPEC-005`
- **Task Class:** `Class L` (Full 10-Section Specification)
- **Status:** `APPROVED` (Author / Developer: `May D <maydmoeko@gmail.com>`)
- **Supersedes / Evolves:** Retires custom browser box-drawing UI from `SPEC-002`/`SPEC-003`/`SPEC-004` via `ADR-0003`
- **Target Hardware Baseline:** NVIDIA GTX 1080 (`8 GB Pascal GP104` — strictly `FP32`: `amp=False`, `half=False`)
- **Locked Architecture Decisions (`/grill-me` 1/5 – 5/5):**
  1. **Dataset & Anti-Leakage:** Collect multi-session/multi-day campus footage (`morning`, `noon`, `night`) and enforce strict `video_sessions.time_block` split boundaries (plus `dHash <= 4` zero cross-split check).
  2. **Canvas Retirement & `Data` IA:** Retire `annotator.js` HTML5 box-drawing canvas via `ADR-0003`; consolidate `/vault`, `/annotate`, and `/dataset` into **`Data` (`Videos and frames`, `Datasets`, `Annotation`)** while preserving collision-free frame extraction, COCO pre-label export, and read-only box preview.
  3. **CVAT Contract & Anti-Bias Rule:** File-based **`Ultralytics YOLO Detection 1.0`** and **`MOT 1.1`** ZIP bundles as the canonical interface (plus optional CPU-only Docker CVAT & `cvat-sdk`), strictly **skipping COCO/SAHI pre-labeling on `test` tasks**.
  4. **6-Group Sidebar & 3-Role RBAC Matrix:**
     - `Admin` -> All 6 groups (`Monitor`, `Data`, `Models`, `Pipeline`, `Experiments`, `Admin`)
     - `Operator` -> `Monitor` + `Pipeline` + **read-only** `Experiments` (`403` on `Data`, `Models`, `Admin`, and mutations)
     - `Viewer` -> Strictly **`Monitor` only** (`403` on `Data`, `Models`, `Pipeline`, `Experiments`, `Admin`)
  5. **Distant/Blurry Strategy & `E4` Scope:** Benchmark `imgsz=640 vs 960` (`rect=True`) and optional PyTorch vs ONNX/TensorRT **FP32** in `E1`, reserve SAHI offline (`640x640` tiles) for `Data -> Annotation` pre-labeling only, upgrade `ByteTrackerWrapper` (8-state Kalman + `scipy`/Hungarian + class gate + Stage-2 `conf=0.10`), and scope `E4` strictly to direct RTSP/file stream SLA (`p50`/`p95`/`p99` + sustained hold) decoupled from Raspberry Pi 3 edge work (`ADR-0001`).

---

## Part A: Core Specification

### 1. Problem & Goal
Seven verified defects blocked reproducible M.C.Sc. thesis evaluation (`E1–E4`):
1. `GateEvaluationRunner` (`src/video_analytics/evaluation/gate_runner.py`) computed 11-point AP on `conf=0.25`-filtered predictions instead of `conf=0.001` sweeps, incremented per-frame IoU matches (`idtp_cnt += 1`) instead of trajectory IDF1, returned `passed=True` (`100.0`) on empty frames or zero crossings, timed only `detector.detect()` (omitting `PhotometricPreconditioner` and ROI), and fabricated `"Dataset v1.0"`.
2. `scripts/train.py` and `DashboardRuntime.trigger_training` (`src/video_analytics/dashboard/services.py`) overwrote shared `models/weights/{scale}_campus6.pt` checkpoints (`exist_ok=True`) and mutated existing `ModelVersion` rows in place via daemon threads instead of immutable subprocess runs.
3. `ByteTrackerWrapper` (`src/video_analytics/tracking/bytetrack_wrapper.py`) used `0.8**age` velocity decay + `_greedy_match` without a Kalman filter, class-compatibility check, or Stage-2 `low_dets` (`[0.10, 0.25)`) candidates, and defaulted to `25.0 FPS` instead of each clip's probed FPS.
4. `annotator.py` truncated clip stems to 20 alphanumeric characters (`_ALNUM_RE.sub("", stem)[:20]`), causing same-hour clip collisions, wrote premature `0`-byte `.txt` files (`58` empty labels alongside `25` `640x480` webcam frames), while `curation.py` (`_CLIP_GROUP_RE`) grouped splits by clip instead of session `time_block`.
5. RBAC contradicted itself across `api.py`, `live.html`/`base.html`, and `views.py`.
6. `DashboardRuntime.update_settings` reloaded `configs/model.yaml` over active promoted checkpoints and dropped `VirtualLineCounter.min_track_frames`.
7. `authenticate_credentials` (`src/video_analytics/dashboard/auth.py`) wrote `user_obj.last_login_at`, which was missing from `User` in `models.py`, without `429` brute-force lockout (`docs/standards/security-baseline.md`).

**Goal:** Deliver an end-to-end, reproducible ML lifecycle platform (`Data -> Annotation -> Training -> Evaluation -> Tracking -> Counting -> Report`) backed by Alembic Migration `0003`, offline CPU CVAT ZIP workflows, isolated `scripts/train.py` subprocess execution, mathematically valid `E1–E4` evaluation & LaTeX export, and a clean 6-group RBAC-aligned UI.

---

### 2. Non-Goals (Out of Scope)
1. **No In-Browser Box/Polygon Editor:** Interactive canvas drawing in `annotator.js` is retired (`ADR-0003`); all interactive bounding-box and video-track editing happens in local CVAT.
2. **No FP16 / AMP Inference or Training:** GTX 1080 Pascal GP104 lacks FP16 Tensor Cores; `amp=False` and `half=False` are database- and runner-enforced invariants.
3. **No Pre-Labels on `test` Splits:** COCO/SAHI pre-labeling MUST NEVER populate `test` annotation tasks.
4. **No Live SAHI Tiling:** Real-time `E4` pipelines never run tiled SAHI inference (reserved strictly for offline `Data -> Annotation` pre-labeling).
5. **No Edge Hardware Execution in `E4`:** Raspberry Pi 3 edge constraints remain documented in `ADR-0001` outside this server-side repository.

---

### 3. Requirements & Acceptance Criteria (`[REQ-RCA-*]` & `[REQ-MLC-*]`)
- **`[REQ-RCA-01]`:** Fix `GateEvaluationRunner` PR sweep (`conf=0.001` continuous AP, `AP_small/med/large`, confusion matrix), optimal trajectory `IDF1` & CLEAR `MOTA`/`IDSW`, empty-frame/zero-crossing fail guards, full-pipeline latency percentiles (`p50/p95/p99`), and `E2`/FPS gates.
- **`[REQ-RCA-02]`:** Upgrade `ByteTrackerWrapper` with 8-state `[cx,cy,a,h,vx,vy,va,vh]` Kalman filter, Hungarian assignment (`scipy` / exact fallback), cross-category class-compatibility gate, small-box (`<32^2`) distance fallback, clip-probed FPS `track_buffer`, and Stage-2 `conf=0.10` pass-through in `YOLODetector`/`PipelineOrchestrator`.
- **`[REQ-RCA-03]`:** Fix `annotator.py` collision-free stems (`c<clip_id>_f<frame_idx:06d>` or unambiguous full timestamp token), stop premature `0`-byte `.txt` creation on extraction, purge stray `640x480` frames from `campus6`, and refresh stale `profile_report.md`.
- **`[REQ-RCA-04]`:** Preserve promoted model `weights_path`/`scale`/`imgsz` and `VirtualLineCounter.min_track_frames` during `DashboardRuntime.update_settings`.
- **`[REQ-RCA-05]`:** Persist `User.last_login_at`, `failed_login_attempts`, `locked_until`, and enforce HTTP `429` login lockout.
- **`[REQ-RCA-06]`:** Populate `ADR-0001` & `ADR-0003` and retire the custom HTML5 box-drawing canvas (`annotator.js`) in favor of read-only QA preview.
- **`[REQ-MLC-01]`:** Deliver Alembic Migration `0003` (`video_clips`, `annotation_tasks`, `training_jobs`, extended Domain 2/3/auth columns, PG `set_modified_at()` triggers) + Domain 2/3 `AnalyticsRepository`.
- **`[REQ-MLC-02]`:** Enforce `video_sessions.time_block` anti-leakage splits, cross-split `dHash <= 4` verification, and immutable `datasets.status='frozen'` (`manifest_sha256`).
- **`[REQ-MLC-03]`:** Implement CPU CVAT `Ultralytics YOLO Detection 1.0` / `MOT 1.1` ZIP handoff, zero-prelabel `test` guard, 4 inbound validation gates, and Hungarian QA + IAA (`F1`, 7-class Cohen's kappa).
- **`[REQ-MLC-04]`:** Wrap `scripts/train.py` in isolated DB-backed `subprocess.Popen` jobs writing to `models/training/job_<id>/`, streaming `results.csv`, and recovering orphaned runs on startup.
- **`[REQ-MLC-05]`:** Execute GTX 1080 `E1–E4` evaluations (`AP_small/med/large`, confusion matrix, `MOT 1.1`, manual count validation, `p50/p95/p99` hold) and export CSV + LaTeX (`booktabs`) tables.
- **`[REQ-MLC-06]`:** Refactor UI into 6-group sidebar (`Monitor`, `Data`, `Models`, `Pipeline`, `Experiments`, `Admin`) with consistent 3-role RBAC (`Admin`, `Operator`, `Viewer`) across templates, views, and APIs.

---

### 4–10. Extended Design Contracts (Schema `0003`, 6-Group Routes, Math, Security, Rollout)
Canonical implementation blueprint, migration DDL invariants, route-by-role permissions, Hungarian QA/IAA mathematics, and Red -> Green verification test cases mirror the approved Specification & Implementation Plan (`feat/ml-lifecycle-cvat-6group`).

