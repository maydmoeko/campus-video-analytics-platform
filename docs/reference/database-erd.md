# Reference: Database Schema & Entity-Relationship Diagram (`Alembic 0006`)

Canonical 4-Domain, 21-Table relational schema (`PostgreSQL 13+` primary, `SQLite` WAL compatible) defined in `src/video_analytics/storage/models/{base,rbac,operations,datasets,experiments}.py` and [docs/schema_full_erd.sql](../schema_full_erd.sql).

---

## 1. Mermaid Entity-Relationship Diagram (`erDiagram`)

```mermaid
erDiagram
    roles ||--o{ users : "assigns"
    edge_devices |o--o{ cameras : "relays"
    cameras ||--o{ counting_lines : "defines"
    cameras ||--o{ pipeline_runs : "captures"
    cameras |o--o{ video_sessions : "records"
    model_versions |o--o{ model_versions : "parent_model_id"
    model_versions ||--o{ pipeline_runs : "detects"
    model_versions |o--o{ pipeline_runs : "tracks"
    model_versions |o--o{ annotation_tasks : "prelabels"
    model_versions |o--o{ training_jobs : "base_model"
    model_versions ||--o{ evaluation_runs : "evaluates_detector"
    model_versions |o--o{ evaluation_runs : "evaluates_tracker"
    pipeline_runs ||--o{ tracks : "produces"
    object_classes ||--o{ tracks : "classifies"
    tracks ||--o{ detection_events : "crosses"
    counting_lines ||--o{ detection_events : "triggers"
    video_sessions ||--o{ video_clips : "contains"
    video_sessions |o--o{ pipeline_runs : "replays"
    video_clips |o--o{ pipeline_runs : "replays_clip"
    users |o--o{ datasets : "creates"
    datasets |o--o{ datasets : "parent_dataset_id"
    datasets ||--o{ dataset_splits : "partitions"
    datasets |o--o{ model_versions : "trains_from"
    video_sessions |o--o{ dataset_splits : "sources"
    video_clips |o--o{ dataset_splits : "sources_clip"
    annotation_tasks |o--o{ dataset_splits : "labels"
    video_sessions ||--o{ annotation_tasks : "schedules"
    video_clips ||--o{ annotation_tasks : "targets"
    datasets |o--o{ annotation_tasks : "curates"
    datasets ||--o{ training_jobs : "trains"
    users |o--o{ training_jobs : "launches"
    training_jobs |o--o{ model_versions : "produces_weights"
    datasets |o--o{ evaluation_runs : "benchmarks"
    video_sessions |o--o{ evaluation_runs : "benchmarks_session"
    video_clips |o--o{ evaluation_runs : "benchmarks_clip"
    training_jobs |o--o{ evaluation_runs : "audits_job"
    hardware_configs |o--o{ evaluation_runs : "records_host"
    users |o--o{ evaluation_runs : "executes"
    evaluation_runs ||--o{ evaluation_metrics_by_class : "breaks_down"
    object_classes ||--o{ evaluation_metrics_by_class : "scores_class"
    evaluation_runs ||--o{ count_validations : "validates_counts"
    object_classes ||--o{ count_validations : "validates_class"

    roles {
        int role_id PK
        text role_name UK
        text description
        timestamptz created_at
        timestamptz modified_at
    }
    users {
        int user_id PK
        int role_id FK
        text username
        text email
        text password_hash
        boolean is_active
        timestamptz last_login_at
        int failed_login_attempts
        timestamptz locked_until
        timestamptz created_at
        timestamptz modified_at
        timestamptz deleted_at
    }
    edge_devices {
        int edge_device_id PK
        text device_type
        inet ip_address
        text status
        timestamptz created_at
        timestamptz modified_at
        timestamptz deleted_at
    }
    object_classes {
        int class_id PK
        text class_name UK
        timestamptz created_at
        timestamptz modified_at
    }
    cameras {
        int camera_id PK
        int edge_device_id FK
        text name
        text location
        text source_type
        text rtsp_url
        int resolution_width
        int resolution_height
        text status
        timestamptz installed_at
        timestamptz created_at
        timestamptz modified_at
        timestamptz deleted_at
    }
    model_versions {
        int model_id PK
        text name
        text version
        text kind
        text framework
        text weights_path
        jsonb config
        int training_job_id FK
        int dataset_id FK
        int parent_model_id FK
        varchar weights_sha256
        text status
        timestamptz created_at
        timestamptz modified_at
    }
    counting_lines {
        int line_id PK
        int camera_id FK
        text name
        jsonb coordinates
        int frame_width
        int frame_height
        text in_direction
        timestamptz deactivated_at
        timestamptz created_at
        timestamptz modified_at
    }
    pipeline_runs {
        int run_id PK
        int camera_id FK
        int detector_model_id FK
        int tracker_model_id FK
        int session_id FK
        int clip_id FK
        text source_uri
        timestamptz recorded_start_at
        jsonb params
        text status
        timestamptz started_at
        timestamptz finished_at
        timestamptz created_at
        timestamptz modified_at
    }
    tracks {
        bigint track_id PK
        int pipeline_run_id FK
        int tracker_track_id
        int class_id FK
        timestamptz first_seen_at
        timestamptz last_seen_at
        int first_frame_index
        int last_frame_index
        text status
        timestamptz created_at
        timestamptz modified_at
    }
    detection_events {
        bigint event_id PK
        bigint track_id FK
        int line_id FK
        text direction
        timestamptz event_timestamp
        int frame_index
        real video_time_s
        text frame_ref
        real confidence_score
        timestamptz created_at
    }
    video_sessions {
        int session_id PK
        int camera_id FK
        text session_code
        text source_dir
        timestamptz start_time
        timestamptz end_time
        real fps
        int resolution_width
        int resolution_height
        text weather_conditions
        text time_block
        text condition_tag
        text video_codec
        text notes
        timestamptz created_at
        timestamptz modified_at
        timestamptz deleted_at
    }
    video_clips {
        int clip_id PK
        int session_id FK
        text file_path UK
        varchar sha256
        real fps
        real duration_s
        int width
        int height
        int frame_count
        timestamptz created_at
        timestamptz modified_at
    }
    datasets {
        int dataset_id PK
        int created_by FK
        int parent_dataset_id FK
        text name
        text version
        text data_yaml_path
        text status
        varchar manifest_sha256
        int split_seed
        timestamptz frozen_at
        text notes
        timestamptz created_at
        timestamptz modified_at
        timestamptz deleted_at
    }
    annotators {
        int annotator_id PK
        text name
        timestamptz created_at
        timestamptz modified_at
        timestamptz deleted_at
    }
    annotation_tasks {
        int task_id PK
        int session_id FK
        int clip_id FK
        int dataset_id FK
        int prelabel_model_id FK
        text split_purpose
        text status
        int cvat_task_id
        text cvat_project_name
        boolean prelabel_used_sahi
        text prelabel_snapshot_dir
        text cvat_export_zip_path
        int frame_count
        int labeled_frames
        int box_count
        real precision_prelabel
        real recall_prelabel
        real edit_rate_union
        real fn_added_rate
        real fp_deleted_rate
        real iaa_f1_50
        real iaa_cohen_kappa
        timestamptz created_at
        timestamptz modified_at
    }
    dataset_splits {
        bigint split_id PK
        int dataset_id FK
        int session_id FK
        int clip_id FK
        int annotation_task_id FK
        text split_type
        text image_path
        text label_path
        text condition_tag
        varchar label_sha256
        timestamptz created_at
    }
    training_jobs {
        int job_id PK
        int dataset_id FK
        int base_model_id FK
        int created_by FK
        text scale
        int epochs
        int imgsz
        int batch
        int seed
        boolean rect
        boolean amp
        boolean allow_tensor_core_amp
        boolean half
        text status
        int pid
        text run_dir UK
        text results_csv_path
        text git_commit
        varchar config_hash
        timestamptz started_at
        timestamptz finished_at
        text error_message
        timestamptz created_at
        timestamptz modified_at
    }
    hardware_configs {
        int config_id PK
        text gpu
        text cpu
        int ram_gb
        text os
        text cuda_version
        text pytorch_version
        text opencv_version
        timestamptz created_at
    }
    evaluation_runs {
        int run_id PK
        text experiment_code
        int dataset_id FK
        int session_id FK
        int clip_id FK
        int training_job_id FK
        int detector_model_id FK
        int tracker_model_id FK
        int config_id FK
        int executed_by FK
        text split_name
        text clip_ref
        real precision
        real recall
        real f1_score
        real map_50
        real map_50_95
        real mota
        real idf1
        int id_switches
        int gt_tracks
        real id_switch_rate
        real avg_fps
        real latency_ms
        real latency_p50_ms
        real latency_p95_ms
        real latency_p99_ms
        jsonb eval_params_json
        jsonb size_bucket_metrics_json
        jsonb per_condition_metrics_json
        jsonb confusion_matrix_json
        varchar config_hash
        timestamptz run_at
        timestamptz created_at
    }
    evaluation_metrics_by_class {
        bigint metric_id PK
        int run_id FK
        int class_id FK
        real precision
        real recall
        real f1_score
        real map_50
        real map_50_95
        timestamptz created_at
    }
    count_validations {
        bigint validation_id PK
        int run_id FK
        int class_id FK
        text direction
        int manual_ground_truth_count
        int system_output_count
        timestamptz created_at
    }
```

---

## 2. Derived View & Index Inventory (`Alembic 0001`–`0006`)

- **View `v_count_validations`:** Projects `count_validations.*` plus clamped `accuracy_pct` (`[0.0, 100.0]`, `NULL` when `manual_ground_truth_count <= 0`). Automatically created on both PostgreSQL (Alembic `0002`) and SQLite (`ensure_sqlite_schema_and_views()`).
- **Partial Unique Indexes:**
  - `ux_users_username` (`lower(username) WHERE deleted_at IS NULL`)
  - `ux_users_email` (`lower(email) WHERE deleted_at IS NULL`)
  - `ux_edge_devices_ip` (`ip_address WHERE deleted_at IS NULL`)
  - `ux_cameras_name` (`name WHERE deleted_at IS NULL`)
  - `ux_video_sessions_code` (`session_code WHERE deleted_at IS NULL`)
  - `ux_datasets_name_version` (`(name, version) WHERE deleted_at IS NULL`)
  - `ux_annotators_name` (`lower(name) WHERE deleted_at IS NULL`)
  - `uq_training_jobs_single_active` (`((1)) WHERE status = 'running'` — single-GPU concurrency guard)
- **Composite & Foreign-Key Indexes (`0004` & `0005`):**
  - `pipeline_runs`: `ix_pipeline_runs_camera_id`, `ix_pipeline_runs_cam_started`, `ix_pipeline_runs_detector_model_id`, `ix_pipeline_runs_tracker_model_id`, `ix_pipeline_runs_session_id`, `ix_pipeline_runs_clip_id`
  - `model_versions`: `ix_model_versions_training_job_id`, `ix_model_versions_dataset_id`, `ix_model_versions_parent_model_id`
  - `dataset_splits`: `ix_dataset_splits_session`, `ix_dataset_splits_dataset_type`, `ix_dataset_splits_session_id`, `ix_dataset_splits_clip_id`, `ix_dataset_splits_annotation_task_id`
  - `evaluation_runs`: `ix_evaluation_runs_experiment`, `ix_evaluation_runs_dataset_id`, `ix_evaluation_runs_detector_model_id`, `ix_evaluation_runs_tracker_model_id`, `ix_evaluation_runs_training_job_id`, `ix_evaluation_runs_session_id`, `ix_evaluation_runs_clip_id`, `ix_evaluation_runs_config_id`
  - Cascade & nullability notes: `||--o{` denotes `NOT NULL` foreign keys (18 edges) and `|o--o{` denotes nullable foreign keys (25 edges, including self-referential `model_versions.parent_model_id` and `datasets.parent_dataset_id`). `video_clips.session_id` declares `ON DELETE CASCADE`; `annotators` is a standalone IAA reviewer directory (`0001`), while soft-deletable parent entities (`users`, `cameras`, `video_sessions`, `datasets`) retain referential audit history via `deleted_at`.
