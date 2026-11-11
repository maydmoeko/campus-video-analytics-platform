-- =====================================================================
-- campus-video-analytics-platform : Full 4-Domain 18-Table ERD Schema
-- (PostgreSQL 13+, matches Alembic migrations 0001 + 0002 & models.py)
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
    user_id        SERIAL PRIMARY KEY,
    role_id        INTEGER NOT NULL REFERENCES roles (role_id),
    username       TEXT NOT NULL,
    email          TEXT NOT NULL,
    password_hash  TEXT NOT NULL,
    is_active      BOOLEAN NOT NULL DEFAULT true,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at     TIMESTAMPTZ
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
    model_id      SERIAL PRIMARY KEY,
    name          TEXT NOT NULL,
    version       TEXT NOT NULL,
    kind          TEXT NOT NULL,
    framework     TEXT,
    weights_path  TEXT,
    config        JSONB,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_model_versions_name_version UNIQUE (name, version),
    CONSTRAINT ck_model_versions_kind CHECK (kind IN ('detector', 'tracker')),
    CONSTRAINT ck_model_versions_weights_path_relative
        CHECK (weights_path IS NULL OR (weights_path NOT LIKE '/%' AND weights_path NOT LIKE '%:%'))
);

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

CREATE TABLE pipeline_runs (
    run_id             SERIAL PRIMARY KEY,
    camera_id          INTEGER NOT NULL REFERENCES cameras (camera_id),
    detector_model_id  INTEGER NOT NULL REFERENCES model_versions (model_id),
    tracker_model_id   INTEGER REFERENCES model_versions (model_id),
    source_uri         TEXT NOT NULL,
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
CREATE INDEX ix_pipeline_runs_camera_id ON pipeline_runs (camera_id);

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

-- ===== Domain 2: Video Sessions & Curated Datasets =====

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

CREATE TABLE datasets (
    dataset_id      SERIAL PRIMARY KEY,
    created_by      INTEGER REFERENCES users (user_id),
    name            TEXT NOT NULL,
    version         TEXT NOT NULL,
    data_yaml_path  TEXT NOT NULL,
    notes           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at      TIMESTAMPTZ,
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

CREATE TABLE dataset_splits (
    split_id    BIGSERIAL PRIMARY KEY,
    dataset_id  INTEGER NOT NULL REFERENCES datasets (dataset_id),
    session_id  INTEGER REFERENCES video_sessions (session_id),
    split_type  TEXT NOT NULL,
    image_path  TEXT NOT NULL,
    label_path  TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_dataset_splits_image UNIQUE (dataset_id, image_path),
    CONSTRAINT ck_dataset_splits_type CHECK (split_type IN ('train', 'val', 'test')),
    CONSTRAINT ck_dataset_splits_web_train_only CHECK (session_id IS NOT NULL OR split_type = 'train'),
    CONSTRAINT ck_dataset_splits_paths_relative
        CHECK (image_path NOT LIKE '/%' AND image_path NOT LIKE '%:%'
               AND label_path NOT LIKE '/%' AND label_path NOT LIKE '%:%')
);
CREATE INDEX ix_dataset_splits_session ON dataset_splits (dataset_id, session_id, split_type);

-- ===== Domain 3: Evaluation & Benchmark Schema =====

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

CREATE TABLE evaluation_runs (
    run_id              SERIAL PRIMARY KEY,
    experiment_code     TEXT NOT NULL,
    dataset_id          INTEGER REFERENCES datasets (dataset_id),
    session_id          INTEGER REFERENCES video_sessions (session_id),
    clip_ref            TEXT,
    detector_model_id   INTEGER NOT NULL REFERENCES model_versions (model_id),
    tracker_model_id    INTEGER REFERENCES model_versions (model_id),
    config_id           INTEGER REFERENCES hardware_configs (config_id),
    executed_by         INTEGER REFERENCES users (user_id),
    precision           REAL,
    recall              REAL,
    f1_score            REAL,
    map_50              REAL,
    map_50_95           REAL,
    mota                REAL,
    idf1                REAL,
    id_switches         INTEGER,
    gt_tracks           INTEGER,
    id_switch_rate      REAL,
    avg_fps             REAL,
    latency_ms          REAL,
    run_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT ck_evaluation_runs_experiment CHECK (experiment_code IN ('E1', 'E2', 'E3', 'E4')),
    CONSTRAINT ck_evaluation_runs_target CHECK (dataset_id IS NOT NULL OR clip_ref IS NOT NULL),
    CONSTRAINT ck_evaluation_runs_clip_relative
        CHECK (clip_ref IS NULL OR (clip_ref NOT LIKE '/%' AND clip_ref NOT LIKE '%:%'))
);
CREATE INDEX ix_evaluation_runs_experiment ON evaluation_runs (experiment_code, run_at);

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

CREATE TRIGGER trg_roles_modified_at          BEFORE UPDATE ON roles          FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_users_modified_at          BEFORE UPDATE ON users          FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_edge_devices_modified_at   BEFORE UPDATE ON edge_devices   FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_object_classes_modified_at BEFORE UPDATE ON object_classes FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_cameras_modified_at        BEFORE UPDATE ON cameras        FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_model_versions_modified_at BEFORE UPDATE ON model_versions FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_counting_lines_modified_at BEFORE UPDATE ON counting_lines FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_pipeline_runs_modified_at  BEFORE UPDATE ON pipeline_runs  FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_tracks_modified_at         BEFORE UPDATE ON tracks         FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_video_sessions_modified_at BEFORE UPDATE ON video_sessions FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_datasets_modified_at       BEFORE UPDATE ON datasets       FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_annotators_modified_at     BEFORE UPDATE ON annotators     FOR EACH ROW EXECUTE FUNCTION set_modified_at();
