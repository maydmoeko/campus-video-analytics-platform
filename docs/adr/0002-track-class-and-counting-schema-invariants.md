# ADR 0002: Audit Timestamps, Soft-Delete Partial Uniqueness, Track Majority-Vote Class & Counting Schema Invariants

- **Status:** Accepted
- **Date:** 2026-11-11
- **Context:** Pre-Alembic schema design (`docs/schema_seminar2.sql`, `src/video_analytics/storage/models.py`, `migrations/versions/0001_initial_seminar2.py`) and full 4-domain target ERD (`campus-video-analytics-schema.md`).

## Decisions

### 1. Three-Tier Audit Timestamp & Soft-Delete Policy (UTC Only)
Every table receives audit timestamps matched to its domain mutability, stored strictly as timezone-aware UTC (`TIMESTAMPTZ` / `UTCDateTime`, rejecting naive Python `datetime` values):

1. **Mutable Master Data (`TimestampMixin + SoftDeleteMixin`: `created_at`, `modified_at`, `deleted_at`):**
   - Tables: `cameras` (Seminar 2), plus `users`, `edge_devices`, `video_sessions`, `datasets`, `annotators` (Seminar 3).
   - Domain-fact timestamps are preserved separately (`cameras.installed_at` = physical installation date; `users.is_active` = login toggle vs. `deleted_at` = logical removal).
   - **Partial Unique Indexes (`WHERE deleted_at IS NULL`):** Soft-deletable tables never use inline `UNIQUE` constraints on reusable identifiers (`ux_cameras_name`, `ux_users_username`, `ux_users_email` on `LOWER(...)`, `ux_datasets_name_version`, `ux_video_sessions_code`). Repository queries filter `deleted_at IS NULL` via `SoftDeleteMixin.not_deleted()`.
2. **Mutable, No Soft Delete (`TimestampMixin`: `created_at`, `modified_at`):**
   - Tables: `object_classes`, `model_versions`, `counting_lines`, `pipeline_runs` (`status` and `finished_at` mutate), `tracks` (`status`, `last_seen_at`, and final `class_id` mutate), plus `roles`.
   - `counting_lines` uses `deactivated_at` as its domain lifecycle column (`deactivated_at IS NULL <=> active`), avoiding redundant `is_active` or `deleted_at` columns.
3. **Append-Only (`CreatedMixin`: `created_at` only):**
   - Tables: `detection_events` (Seminar 2), plus `dataset_splits`, `hardware_configs`, `evaluation_runs`, `evaluation_metrics_by_class`, `count_validations` (Seminar 3).
   - Business timestamps (`event_timestamp`, `run_at`) are kept alongside `created_at`. On `detection_events`, `created_at - event_timestamp` directly measures end-to-end pipeline lag for Experiment `E4`.
   - Benchmark results are never soft-deleted; erroneous runs are superseded by new runs for scientific reproducibility.
4. **Dual `modified_at` Maintenance:**
   - PostgreSQL uses a `BEFORE UPDATE` trigger (`set_modified_at()`) on every table carrying `modified_at` so raw SQL and bulk updates are covered, while SQLAlchemy `TimestampMixin` sets `onupdate=func.now()` so SQLite unit tests behave identically.

### 2. Run-Scoped Track Identity & Strict 3NF (`pipeline_runs` -> `tracks` -> `detection_events`)
- ByteTrack restarts `tracker_track_id` (`1, 2, ...`) on every execution, so `tracks` enforces `UNIQUE (pipeline_run_id, tracker_track_id)` (`uq_tracks_run_tracker`).
- `camera_id`, `detector_model_id`, and `tracker_model_id` live on `pipeline_runs` (not duplicated on `tracks` or `detection_events`). Dashboard queries join `detection_events -> tracks -> pipeline_runs`.
- **Repository-Layer Kind Check:** Because SQL `CHECK` constraints cannot span tables, `storage/repository.py` validates that `pipeline_runs.detector_model_id` references a `model_versions` row with `kind = 'detector'` and `tracker_model_id` (when non-null) references `kind = 'tracker'`.

### 3. Track Class Resolution Rule (Majority Vote)
- Because single-frame detections can occasionally flip classes across frames (e.g., `car` vs. `truck`), the pipeline accumulates confidence-weighted class votes across frames for each active `tracker_track_id`:
  $$\hat{c} = \arg\max_{c \in \{0..5\}} \sum_{t} \mathbb{I}(c_t = c) \cdot s_t$$
- `tracks.class_id` is initialized with the first detection's class and updated to the final majority-vote class $\hat{c}$ when crossing / when the track closes (`status = 'closed'`).

### 4. Cross-Product Counting Geometry & At-Most-Once Counting
- `counting_lines` stores `coordinates` (`[A, B]`) in pixel coordinates of `frame_width x frame_height` and `in_direction IN ('positive', 'negative')`.
- For point $P$, let $\text{cross}(P) = (B_x - A_x)(P_y - A_y) - (B_y - A_y)(P_x - A_x)$:
  - `'positive'`: `IN` = crossing from $\text{cross} < 0$ to $\text{cross} > 0$ (`OUT` = opposite).
  - `'negative'`: `IN` = crossing from $\text{cross} > 0$ to $\text{cross} < 0$ (`OUT` = opposite).
- `UNIQUE (track_id, line_id)` (`uq_detection_events_track_line`) guarantees each tracked object is counted at most once per line.
- `detection_events.event_timestamp` has **no** default; the pipeline supplies `recorded_start_at + video_time_s` so offline recorded clips preserve true traffic occurrence timestamps.
