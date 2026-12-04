-- =====================================================================
-- campus-video-analytics-platform : Full 4-Domain 21-Table ERD Schema
-- (PostgreSQL 13+, synced with Alembic migrations 0001..0005 & storage/models/)
-- =====================================================================

CREATE OR REPLACE FUNCTION set_modified_at() RETURNS trigger AS $$
BEGIN
    NEW.modified_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ===== Domain 0: Authentication & Authorization (RBAC) =====

CREATE TABLE roles (
    role_id      SERIAL PRIMARY KEY,
    role_name    TEXT NOT NULL,
    description  TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_roles_role_name UNIQUE (role_name),
    CONSTRAINT ck_roles_role_name CHECK (role_name IN ('Admin', 'Operator', 'Viewer'))
);

INSERT INTO roles (role_name, description) VALUES
    ('Admin', 'Full access to pipeline, models, cameras, and user administration'),
    ('Operator', 'Operate live streams, counting lines, and analytics exports'),
    ('Viewer', 'Read-only access to live counters and historical traffic reports');

CREATE TABLE users (
    user_id                SERIAL PRIMARY KEY,
    role_id                INTEGER NOT NULL REFERENCES roles (role_id),
    username               TEXT NOT NULL,
    email                  TEXT NOT NULL,
    password_hash          TEXT NOT NULL,
    is_active              BOOLEAN NOT NULL DEFAULT true,
    last_login_at          TIMESTAMPTZ,
    failed_login_attempts  INTEGER NOT NULL DEFAULT 0,
    locked_until           TIMESTAMPTZ,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at             TIMESTAMPTZ
);
CREATE UNIQUE INDEX ux_users_username ON users (lower(username)) WHERE deleted_at IS NULL;
CREATE UNIQUE INDEX ux_users_email    ON users (lower(email))    WHERE deleted_at IS NULL;
CREATE INDEX ix_users_role_id ON users (role_id);

-- ===== Domain 1: Core Operational Schema =====

CREATE TABLE edge_devices (
    edge_device_id  SERIAL PRIMARY KEY,
    device_type     TEXT NOT NULL,
    ip_address      INET NOT NULL,
    status          TEXT NOT NULL DEFAULT 'active',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at      TIMESTAMPTZ,
    CONSTRAINT ck_edge_devices_status
        CHECK (status IN ('active', 'inactive', 'maintenance'))
);
CREATE UNIQUE INDEX ux_edge_devices_ip ON edge_devices (ip_address) WHERE deleted_at IS NULL;

CREATE TABLE object_classes (
    class_id     INTEGER PRIMARY KEY,
    class_name   TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_object_classes_class_name UNIQUE (class_name)
);

INSERT INTO object_classes (class_id, class_name) VALUES
    (0, 'person'), (1, 'bicycle'), (2, 'car'),
    (3, 'motorcycle'), (4, 'bus'), (5, 'truck');

CREATE TABLE cameras (
    camera_id          SERIAL PRIMARY KEY,
    edge_device_id     INTEGER REFERENCES edge_devices (edge_device_id),
    name               TEXT NOT NULL,
    location           TEXT,
    source_type        TEXT NOT NULL,
    rtsp_url           TEXT,
    resolution_width   INTEGER,
    resolution_height  INTEGER,
    status             TEXT NOT NULL DEFAULT 'active',
    installed_at       TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at         TIMESTAMPTZ,
    CONSTRAINT ck_cameras_source_type CHECK (source_type IN ('rtsp', 'file')),
    CONSTRAINT ck_cameras_rtsp_url_required CHECK (source_type <> 'rtsp' OR rtsp_url IS NOT NULL),
    CONSTRAINT ck_cameras_rtsp_url_no_credentials CHECK (rtsp_url IS NULL OR rtsp_url NOT LIKE '%://%@%'),
    CONSTRAINT ck_cameras_status CHECK (status IN ('active', 'inactive', 'maintenance')),
    CONSTRAINT ck_cameras_resolution_width_positive CHECK (resolution_width IS NULL OR resolution_width > 0),
    CONSTRAINT ck_cameras_resolution_height_positive CHECK (resolution_height IS NULL OR resolution_height > 0)
);
CREATE UNIQUE INDEX ux_cameras_name ON cameras (name) WHERE deleted_at IS NULL;
CREATE INDEX ix_cameras_edge_device_id ON cameras (edge_device_id);

CREATE TABLE model_versions (
    model_id         SERIAL PRIMARY KEY,
    name             TEXT NOT NULL,
    version          TEXT NOT NULL,
    kind             TEXT NOT NULL,
    framework        TEXT,
    weights_path     TEXT,
    config           JSONB,
    training_job_id  INTEGER,
    dataset_id       INTEGER,
    parent_model_id  INTEGER REFERENCES model_versions (model_id),
    weights_sha256   VARCHAR(64),
    status           TEXT NOT NULL DEFAULT 'pretrained',
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_model_versions_name_version UNIQUE (name, version),
    CONSTRAINT ck_model_versions_kind CHECK (kind IN ('detector', 'tracker')),
    CONSTRAINT ck_model_versions_status
        CHECK (status IN ('pretrained', 'candidate', 'certified', 'active_live')),
    CONSTRAINT ck_model_versions_weights_path_relative
        CHECK (weights_path IS NULL OR (weights_path NOT LIKE '/%' AND weights_path NOT LIKE '%:%'))
);
CREATE INDEX ix_model_versions_training_job_id ON model_versions (training_job_id);
CREATE INDEX ix_model_versions_dataset_id      ON model_versions (dataset_id);
CREATE INDEX ix_model_versions_parent_model_id ON model_versions (parent_model_id);

CREATE TABLE counting_lines (
    line_id         SERIAL PRIMARY KEY,
    camera_id       INTEGER NOT NULL REFERENCES cameras (camera_id),
    name            TEXT NOT NULL,
    coordinates     JSONB NOT NULL,
    frame_width     INTEGER NOT NULL,
    frame_height    INTEGER NOT NULL,
    in_direction    TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    deactivated_at  TIMESTAMPTZ,
    CONSTRAINT ck_counting_lines_in_direction CHECK (in_direction IN ('positive', 'negative')),
    CONSTRAINT ck_counting_lines_frame_width_positive CHECK (frame_width > 0),
    CONSTRAINT ck_counting_lines_frame_height_positive CHECK (frame_height > 0)
);
CREATE INDEX ix_counting_lines_camera_id ON counting_lines (camera_id);

-- ===== Domain 2: Video Sessions, Clips, Curated Datasets & CVAT Tasks =====

CREATE TABLE video_sessions (
    session_id          SERIAL PRIMARY KEY,
    camera_id           INTEGER REFERENCES cameras (camera_id),
    session_code        TEXT NOT NULL,
    source_dir          TEXT NOT NULL,
    start_time          TIMESTAMPTZ NOT NULL,
    end_time            TIMESTAMPTZ,
    fps                 REAL,
    resolution_width    INTEGER,
    resolution_height   INTEGER,
    weather_conditions  TEXT,
    time_block          TEXT,
    condition_tag       TEXT,
    video_codec         TEXT,
    notes               TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at          TIMESTAMPTZ,
    CONSTRAINT ck_video_sessions_source_dir_relative
        CHECK (source_dir NOT LIKE '/%' AND source_dir NOT LIKE '%:%')
);
CREATE UNIQUE INDEX ux_video_sessions_code ON video_sessions (session_code) WHERE deleted_at IS NULL;
CREATE INDEX ix_video_sessions_camera_id ON video_sessions (camera_id);

CREATE TABLE video_clips (
    clip_id      SERIAL PRIMARY KEY,
    session_id   INTEGER NOT NULL REFERENCES video_sessions (session_id) ON DELETE CASCADE,
    file_path    TEXT NOT NULL,
    sha256       VARCHAR(64) NOT NULL,
    fps          REAL NOT NULL,
    duration_s   REAL NOT NULL,
    width        INTEGER NOT NULL,
    height       INTEGER NOT NULL,
    frame_count  INTEGER NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_video_clips_file_path UNIQUE (file_path),
    CONSTRAINT ck_video_clips_file_path_relative CHECK (file_path NOT LIKE '/%' AND file_path NOT LIKE '%:%'),
    CONSTRAINT ck_video_clips_fps_positive CHECK (fps > 0),
    CONSTRAINT ck_video_clips_duration_non_negative CHECK (duration_s >= 0),
    CONSTRAINT ck_video_clips_resolution_positive CHECK (width > 0 AND height > 0),
    CONSTRAINT ck_video_clips_frame_count_non_negative CHECK (frame_count >= 0)
);
CREATE INDEX ix_video_clips_session_id ON video_clips (session_id);

CREATE TABLE pipeline_runs (
    run_id             SERIAL PRIMARY KEY,
    camera_id          INTEGER NOT NULL REFERENCES cameras (camera_id),
    detector_model_id  INTEGER NOT NULL REFERENCES model_versions (model_id),
    tracker_model_id   INTEGER REFERENCES model_versions (model_id),
    source_uri         TEXT NOT NULL,
    session_id         INTEGER REFERENCES video_sessions (session_id),
    clip_id            INTEGER REFERENCES video_clips (clip_id),
    recorded_start_at  TIMESTAMPTZ NOT NULL,
    params             JSONB,
    status             TEXT NOT NULL DEFAULT 'running',
    started_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at        TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT ck_pipeline_runs_status CHECK (status IN ('running', 'completed', 'failed', 'stopped')),
    CONSTRAINT ck_pipeline_runs_source_uri_relative CHECK (source_uri NOT LIKE '/%' AND source_uri NOT LIKE '%:%')
);
CREATE INDEX ix_pipeline_runs_camera_id         ON pipeline_runs (camera_id);
CREATE INDEX ix_pipeline_runs_cam_started       ON pipeline_runs (camera_id, started_at);
CREATE INDEX ix_pipeline_runs_detector_model_id ON pipeline_runs (detector_model_id);
CREATE INDEX ix_pipeline_runs_tracker_model_id  ON pipeline_runs (tracker_model_id);
CREATE INDEX ix_pipeline_runs_session_id        ON pipeline_runs (session_id);
CREATE INDEX ix_pipeline_runs_clip_id           ON pipeline_runs (clip_id);

CREATE TABLE tracks (
    track_id           BIGSERIAL PRIMARY KEY,
    pipeline_run_id    INTEGER NOT NULL REFERENCES pipeline_runs (run_id),
    tracker_track_id   INTEGER NOT NULL,
    class_id           INTEGER NOT NULL REFERENCES object_classes (class_id),
    first_seen_at      TIMESTAMPTZ NOT NULL,
    last_seen_at       TIMESTAMPTZ,
    first_frame_index  INTEGER NOT NULL,
    last_frame_index   INTEGER,
    status             TEXT NOT NULL DEFAULT 'active',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_tracks_run_tracker UNIQUE (pipeline_run_id, tracker_track_id),
    CONSTRAINT ck_tracks_status CHECK (status IN ('active', 'closed'))
);
CREATE INDEX ix_tracks_class_id ON tracks (class_id);

CREATE TABLE detection_events (
    event_id          BIGSERIAL PRIMARY KEY,
    track_id          BIGINT NOT NULL REFERENCES tracks (track_id),
    line_id           INTEGER NOT NULL REFERENCES counting_lines (line_id),
    direction         TEXT NOT NULL,
    event_timestamp   TIMESTAMPTZ NOT NULL,
    frame_index       INTEGER NOT NULL,
    video_time_s      REAL NOT NULL,
    frame_ref         TEXT,
    confidence_score  REAL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_detection_events_track_line UNIQUE (track_id, line_id),
    CONSTRAINT ck_detection_events_direction CHECK (direction IN ('IN', 'OUT')),
    CONSTRAINT ck_detection_events_confidence_range CHECK (confidence_score IS NULL OR confidence_score BETWEEN 0 AND 1),
    CONSTRAINT ck_detection_events_frame_ref_relative
        CHECK (frame_ref IS NULL OR (frame_ref NOT LIKE '/%' AND frame_ref NOT LIKE '%:%'))
);
CREATE INDEX ix_detection_events_line_time ON detection_events (line_id, event_timestamp);
CREATE INDEX ix_detection_events_timestamp ON detection_events (event_timestamp);

CREATE TABLE datasets (
    dataset_id         SERIAL PRIMARY KEY,
    created_by         INTEGER REFERENCES users (user_id),
    name               TEXT NOT NULL,
    version            TEXT NOT NULL,
    data_yaml_path     TEXT NOT NULL,
    notes              TEXT,
    status             TEXT NOT NULL DEFAULT 'draft',
    parent_dataset_id  INTEGER REFERENCES datasets (dataset_id),
    manifest_sha256    VARCHAR(64),
    split_seed         INTEGER,
    frozen_at          TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at         TIMESTAMPTZ,
    CONSTRAINT ck_datasets_status CHECK (status IN ('draft', 'frozen', 'archived')),
    CONSTRAINT ck_datasets_yaml_relative
        CHECK (data_yaml_path NOT LIKE '/%' AND data_yaml_path NOT LIKE '%:%')
);
CREATE UNIQUE INDEX ux_datasets_name_version ON datasets (name, version) WHERE deleted_at IS NULL;

CREATE TABLE annotators (
    annotator_id  SERIAL PRIMARY KEY,
    name          TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at    TIMESTAMPTZ
);
CREATE UNIQUE INDEX ux_annotators_name ON annotators (lower(name)) WHERE deleted_at IS NULL;

CREATE TABLE annotation_tasks (
    task_id                SERIAL PRIMARY KEY,
    session_id             INTEGER NOT NULL REFERENCES video_sessions (session_id),
    clip_id                INTEGER NOT NULL REFERENCES video_clips (clip_id),
    dataset_id             INTEGER REFERENCES datasets (dataset_id),
    split_purpose          TEXT NOT NULL,
    status                 TEXT NOT NULL DEFAULT 'pending_extract',
    cvat_task_id           INTEGER,
    cvat_project_name      TEXT,
    prelabel_model_id      INTEGER REFERENCES model_versions (model_id),
    prelabel_used_sahi     BOOLEAN NOT NULL DEFAULT false,
    prelabel_snapshot_dir  TEXT,
    cvat_export_zip_path   TEXT,
    frame_count            INTEGER,
    labeled_frames         INTEGER,
    box_count              INTEGER,
    precision_prelabel     REAL,
    recall_prelabel        REAL,
    edit_rate_union        REAL,
    fn_added_rate          REAL,
    fp_deleted_rate        REAL,
    iaa_f1_50              REAL,
    iaa_cohen_kappa        REAL,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT ck_annotation_tasks_split_purpose CHECK (split_purpose IN ('train', 'val', 'test', 'audit')),
    CONSTRAINT ck_annotation_tasks_status
        CHECK (status IN ('pending_extract', 'prelabeled', 'in_cvat', 'imported', 'verified', 'rejected')),
    CONSTRAINT ck_annotation_tasks_test_no_prelabel
        CHECK (split_purpose != 'test' OR (prelabel_model_id IS NULL AND prelabel_used_sahi = false)),
    CONSTRAINT ck_annotation_tasks_snapshot_relative
        CHECK (prelabel_snapshot_dir IS NULL OR (prelabel_snapshot_dir NOT LIKE '/%' AND prelabel_snapshot_dir NOT LIKE '%:%')),
    CONSTRAINT ck_annotation_tasks_zip_relative
        CHECK (cvat_export_zip_path IS NULL OR (cvat_export_zip_path NOT LIKE '/%' AND cvat_export_zip_path NOT LIKE '%:%'))
);
CREATE INDEX ix_annotation_tasks_session_split ON annotation_tasks (session_id, split_purpose);
CREATE INDEX ix_annotation_tasks_clip_id       ON annotation_tasks (clip_id);

CREATE TABLE dataset_splits (
    split_id            BIGSERIAL PRIMARY KEY,
    dataset_id          INTEGER NOT NULL REFERENCES datasets (dataset_id),
    session_id          INTEGER REFERENCES video_sessions (session_id),
    clip_id             INTEGER REFERENCES video_clips (clip_id),
    annotation_task_id  INTEGER REFERENCES annotation_tasks (task_id),
    split_type          TEXT NOT NULL,
    image_path          TEXT NOT NULL,
    label_path          TEXT NOT NULL,
    condition_tag       TEXT,
    label_sha256        VARCHAR(64),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_dataset_splits_image UNIQUE (dataset_id, image_path),
    CONSTRAINT ck_dataset_splits_type CHECK (split_type IN ('train', 'val', 'test')),
    CONSTRAINT ck_dataset_splits_web_train_only CHECK (session_id IS NOT NULL OR split_type = 'train'),
    CONSTRAINT ck_dataset_splits_paths_relative
        CHECK (image_path NOT LIKE '/%' AND image_path NOT LIKE '%:%'
               AND label_path NOT LIKE '/%' AND label_path NOT LIKE '%:%')
);
CREATE INDEX ix_dataset_splits_session            ON dataset_splits (dataset_id, session_id, split_type);
CREATE INDEX ix_dataset_splits_dataset_type       ON dataset_splits (dataset_id, split_type);
CREATE INDEX ix_dataset_splits_session_id         ON dataset_splits (session_id);
CREATE INDEX ix_dataset_splits_clip_id            ON dataset_splits (clip_id);
CREATE INDEX ix_dataset_splits_annotation_task_id ON dataset_splits (annotation_task_id);

-- ===== Domain 3: Training Jobs, Hardware Configs & E1..E4 Benchmarks =====

CREATE TABLE training_jobs (
    job_id                 SERIAL PRIMARY KEY,
    dataset_id             INTEGER NOT NULL REFERENCES datasets (dataset_id),
    base_model_id          INTEGER REFERENCES model_versions (model_id),
    created_by             INTEGER REFERENCES users (user_id),
    scale                  TEXT NOT NULL,
    epochs                 INTEGER NOT NULL,
    imgsz                  INTEGER NOT NULL,
    batch                  INTEGER NOT NULL,
    seed                   INTEGER NOT NULL,
    rect                   BOOLEAN NOT NULL DEFAULT true,
    amp                    BOOLEAN NOT NULL DEFAULT false,
    allow_tensor_core_amp  BOOLEAN NOT NULL DEFAULT false,
    half                   BOOLEAN NOT NULL DEFAULT false,
    status                 TEXT NOT NULL DEFAULT 'queued',
    pid                    INTEGER,
    run_dir                TEXT NOT NULL,
    results_csv_path       TEXT,
    git_commit             TEXT NOT NULL,
    config_hash            VARCHAR(64) NOT NULL,
    started_at             TIMESTAMPTZ,
    finished_at            TIMESTAMPTZ,
    error_message          TEXT,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_training_jobs_run_dir UNIQUE (run_dir),
    CONSTRAINT ck_training_jobs_scale CHECK (scale IN ('n', 's', 'm')),
    CONSTRAINT ck_training_jobs_epochs_positive CHECK (epochs > 0),
    CONSTRAINT ck_training_jobs_imgsz_min CHECK (imgsz >= 320),
    CONSTRAINT ck_training_jobs_batch_positive CHECK (batch > 0),
    CONSTRAINT ck_training_jobs_amp_false CHECK (amp = false OR allow_tensor_core_amp = true),
    CONSTRAINT ck_training_jobs_half_false CHECK (half = false),
    CONSTRAINT ck_training_jobs_status
        CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    CONSTRAINT ck_training_jobs_run_dir_relative CHECK (run_dir NOT LIKE '/%' AND run_dir NOT LIKE '%:%'),
    CONSTRAINT ck_training_jobs_results_csv_relative
        CHECK (results_csv_path IS NULL OR (results_csv_path NOT LIKE '/%' AND results_csv_path NOT LIKE '%:%'))
);
CREATE UNIQUE INDEX uq_training_jobs_single_active ON training_jobs ((1)) WHERE status = 'running';
CREATE INDEX ix_training_jobs_dataset_id ON training_jobs (dataset_id);

ALTER TABLE model_versions
    ADD CONSTRAINT fk_model_versions_training_job_id FOREIGN KEY (training_job_id) REFERENCES training_jobs (job_id),
    ADD CONSTRAINT fk_model_versions_dataset_id      FOREIGN KEY (dataset_id)      REFERENCES datasets (dataset_id);

CREATE TABLE hardware_configs (
    config_id        SERIAL PRIMARY KEY,
    gpu              TEXT,
    cpu              TEXT,
    ram_gb           INTEGER,
    os               TEXT,
    cuda_version     TEXT,
    pytorch_version  TEXT,
    opencv_version   TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ix_hardware_configs_fingerprint
    ON hardware_configs (gpu, cpu, ram_gb, os, cuda_version, pytorch_version, opencv_version);

CREATE TABLE evaluation_runs (
    run_id                      SERIAL PRIMARY KEY,
    experiment_code             TEXT NOT NULL,
    dataset_id                  INTEGER REFERENCES datasets (dataset_id),
    session_id                  INTEGER REFERENCES video_sessions (session_id),
    clip_id                     INTEGER REFERENCES video_clips (clip_id),
    training_job_id             INTEGER REFERENCES training_jobs (job_id),
    split_name                  TEXT,
    clip_ref                    TEXT,
    detector_model_id           INTEGER NOT NULL REFERENCES model_versions (model_id),
    tracker_model_id            INTEGER REFERENCES model_versions (model_id),
    config_id                   INTEGER REFERENCES hardware_configs (config_id),
    executed_by                 INTEGER REFERENCES users (user_id),
    precision                   REAL,
    recall                      REAL,
    f1_score                    REAL,
    map_50                      REAL,
    map_50_95                   REAL,
    mota                        REAL,
    idf1                        REAL,
    id_switches                 INTEGER,
    gt_tracks                   INTEGER,
    id_switch_rate              REAL,
    avg_fps                     REAL,
    latency_ms                  REAL,
    latency_p50_ms              REAL,
    latency_p95_ms              REAL,
    latency_p99_ms              REAL,
    eval_params_json            JSONB,
    size_bucket_metrics_json    JSONB,
    per_condition_metrics_json  JSONB,
    confusion_matrix_json       JSONB,
    config_hash                 VARCHAR(64),
    run_at                      TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT ck_evaluation_runs_experiment CHECK (experiment_code IN ('E1', 'E2', 'E3', 'E4')),
    CONSTRAINT ck_evaluation_runs_split_name CHECK (split_name IS NULL OR split_name IN ('val', 'test', 'clip')),
    CONSTRAINT ck_evaluation_runs_target CHECK (dataset_id IS NOT NULL OR clip_ref IS NOT NULL OR clip_id IS NOT NULL),
    CONSTRAINT ck_evaluation_runs_clip_relative
        CHECK (clip_ref IS NULL OR (clip_ref NOT LIKE '/%' AND clip_ref NOT LIKE '%:%'))
);
CREATE INDEX ix_evaluation_runs_experiment        ON evaluation_runs (experiment_code, run_at);
CREATE INDEX ix_evaluation_runs_dataset_id        ON evaluation_runs (dataset_id);
CREATE INDEX ix_evaluation_runs_detector_model_id ON evaluation_runs (detector_model_id);
CREATE INDEX ix_evaluation_runs_tracker_model_id  ON evaluation_runs (tracker_model_id);
CREATE INDEX ix_evaluation_runs_training_job_id   ON evaluation_runs (training_job_id);
CREATE INDEX ix_evaluation_runs_session_id        ON evaluation_runs (session_id);
CREATE INDEX ix_evaluation_runs_clip_id           ON evaluation_runs (clip_id);
CREATE INDEX ix_evaluation_runs_config_id         ON evaluation_runs (config_id);

CREATE TABLE evaluation_metrics_by_class (
    metric_id   BIGSERIAL PRIMARY KEY,
    run_id      INTEGER NOT NULL REFERENCES evaluation_runs (run_id),
    class_id    INTEGER NOT NULL REFERENCES object_classes (class_id),
    precision   REAL,
    recall      REAL,
    f1_score    REAL,
    map_50      REAL,
    map_50_95   REAL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_eval_metrics_run_class UNIQUE (run_id, class_id)
);

CREATE TABLE count_validations (
    validation_id              BIGSERIAL PRIMARY KEY,
    run_id                     INTEGER NOT NULL REFERENCES evaluation_runs (run_id),
    class_id                   INTEGER NOT NULL REFERENCES object_classes (class_id),
    direction                  TEXT NOT NULL DEFAULT 'TOTAL',
    manual_ground_truth_count  INTEGER NOT NULL,
    system_output_count        INTEGER NOT NULL,
    created_at                 TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_count_validations_run_class_dir UNIQUE (run_id, class_id, direction),
    CONSTRAINT ck_count_validations_direction CHECK (direction IN ('IN', 'OUT', 'TOTAL')),
    CONSTRAINT ck_count_validations_non_negative
        CHECK (manual_ground_truth_count >= 0 AND system_output_count >= 0)
);

CREATE VIEW v_count_validations AS
SELECT
    validation_id,
    run_id,
    class_id,
    direction,
    manual_ground_truth_count,
    system_output_count,
    created_at,
    CASE
        WHEN manual_ground_truth_count <= 0 THEN NULL
        WHEN (1.0 - ABS(manual_ground_truth_count - system_output_count) * 1.0
                    / manual_ground_truth_count) * 100.0 < 0.0 THEN 0.0
        ELSE (1.0 - ABS(manual_ground_truth_count - system_output_count) * 1.0
                    / manual_ground_truth_count) * 100.0
    END AS accuracy_pct
FROM count_validations;

-- ===== PostgreSQL modified_at Triggers =====

CREATE TRIGGER trg_roles_modified_at            BEFORE UPDATE ON roles            FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_users_modified_at            BEFORE UPDATE ON users            FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_edge_devices_modified_at     BEFORE UPDATE ON edge_devices     FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_object_classes_modified_at   BEFORE UPDATE ON object_classes   FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_cameras_modified_at          BEFORE UPDATE ON cameras          FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_model_versions_modified_at   BEFORE UPDATE ON model_versions   FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_counting_lines_modified_at   BEFORE UPDATE ON counting_lines   FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_pipeline_runs_modified_at    BEFORE UPDATE ON pipeline_runs    FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_tracks_modified_at           BEFORE UPDATE ON tracks           FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_video_sessions_modified_at   BEFORE UPDATE ON video_sessions   FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_video_clips_modified_at      BEFORE UPDATE ON video_clips      FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_datasets_modified_at         BEFORE UPDATE ON datasets         FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_annotators_modified_at       BEFORE UPDATE ON annotators       FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_annotation_tasks_modified_at BEFORE UPDATE ON annotation_tasks FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_training_jobs_modified_at    BEFORE UPDATE ON training_jobs    FOR EACH ROW EXECUTE FUNCTION set_modified_at();
