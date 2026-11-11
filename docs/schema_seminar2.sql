-- =====================================================================
-- campus-video-analytics-platform : seminar-2 schema (PostgreSQL 13+)
--
-- Scope : file-based video -> YOLOv8 -> ByteTrack -> counting line -> dashboard
-- Later : edge_devices (seminar 3), users/roles (RBAC), dataset + evaluation
--         tables (Domains 2-3) arrive as separate Alembic migrations.
--
-- Conventions
--   * All timestamps are TIMESTAMPTZ and stored in UTC.
--   * created_at / modified_at / deleted_at policy:
--       mutable master data   -> created_at, modified_at, deleted_at (cameras)
--       mutable, no soft del. -> created_at, modified_at
--       append-only           -> created_at only (detection_events)
--   * modified_at is maintained by trigger set_modified_at().
--   * Soft-deleted rows are hidden with "deleted_at IS NULL"; uniqueness of
--     soft-deletable names uses partial unique indexes.
--   * Only RELATIVE file paths are stored (no BLOBs, no absolute paths).
--   * Credentials never live in the database (rtsp_url has no user:pass@).
-- =====================================================================

CREATE OR REPLACE FUNCTION set_modified_at() RETURNS trigger AS $$
BEGIN
    NEW.modified_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ---------------------------------------------------------------------
-- object_classes : fixed COCO-aligned class order used by data.yaml
-- ---------------------------------------------------------------------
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

-- ---------------------------------------------------------------------
-- cameras : a video source. source_type = 'file' for seminar 2 (virtual
--           camera), 'rtsp' from seminar 3.
-- ---------------------------------------------------------------------
CREATE TABLE cameras (
    camera_id          SERIAL PRIMARY KEY,
    name               TEXT NOT NULL,
    location           TEXT,
    source_type        TEXT NOT NULL,
    rtsp_url           TEXT,                       -- no credentials, see .env
    resolution_width   INTEGER,
    resolution_height  INTEGER,
    status             TEXT NOT NULL DEFAULT 'active',
    installed_at       TIMESTAMPTZ,                -- real-world install date (domain fact)
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at         TIMESTAMPTZ,
    CONSTRAINT ck_cameras_source_type
        CHECK (source_type IN ('rtsp', 'file')),
    CONSTRAINT ck_cameras_rtsp_url_required
        CHECK (source_type <> 'rtsp' OR rtsp_url IS NOT NULL),
    CONSTRAINT ck_cameras_rtsp_url_no_credentials
        CHECK (rtsp_url IS NULL OR rtsp_url NOT LIKE '%://%@%'),
    CONSTRAINT ck_cameras_status
        CHECK (status IN ('active', 'inactive', 'maintenance')),
    CONSTRAINT ck_cameras_resolution_width_positive
        CHECK (resolution_width IS NULL OR resolution_width > 0),
    CONSTRAINT ck_cameras_resolution_height_positive
        CHECK (resolution_height IS NULL OR resolution_height > 0)
);
CREATE UNIQUE INDEX ux_cameras_name ON cameras (name) WHERE deleted_at IS NULL;

-- ---------------------------------------------------------------------
-- model_versions : detectors (yolov8n/s/m) and trackers (bytetrack)
-- ---------------------------------------------------------------------
CREATE TABLE model_versions (
    model_id      SERIAL PRIMARY KEY,
    name          TEXT NOT NULL,                   -- 'yolov8s', 'bytetrack'
    version       TEXT NOT NULL,
    kind          TEXT NOT NULL,
    framework     TEXT,
    weights_path  TEXT,                            -- relative, e.g. models/weights/yolov8s.pt
    config        JSONB,                           -- imgsz, track_buffer, trained-on dataset, ...
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_model_versions_name_version UNIQUE (name, version),
    CONSTRAINT ck_model_versions_kind
        CHECK (kind IN ('detector', 'tracker')),
    CONSTRAINT ck_model_versions_weights_path_relative
        CHECK (weights_path IS NULL
               OR (weights_path NOT LIKE '/%' AND weights_path NOT LIKE '%:%'))
);

-- ---------------------------------------------------------------------
-- counting_lines : virtual line. Deactivated, not deleted
--                  (deactivated_at IS NULL  <=>  active).
-- coordinates are PIXELS of a frame_width x frame_height frame.
-- in_direction: with endpoints A -> B and cross = (B-A) x (P-A) for a point P,
--   'positive' : IN = crossing from the cross < 0 side to the cross > 0 side
--   'negative' : IN = crossing from the cross > 0 side to the cross < 0 side
-- ---------------------------------------------------------------------
CREATE TABLE counting_lines (
    line_id         SERIAL PRIMARY KEY,
    camera_id       INTEGER NOT NULL REFERENCES cameras (camera_id),
    name            TEXT NOT NULL,
    coordinates     JSONB NOT NULL,                -- [{"x":..,"y":..}, {"x":..,"y":..}]
    frame_width     INTEGER NOT NULL,
    frame_height    INTEGER NOT NULL,
    in_direction    TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    deactivated_at  TIMESTAMPTZ,
    CONSTRAINT ck_counting_lines_in_direction
        CHECK (in_direction IN ('positive', 'negative')),
    CONSTRAINT ck_counting_lines_frame_width_positive  CHECK (frame_width > 0),
    CONSTRAINT ck_counting_lines_frame_height_positive CHECK (frame_height > 0)
);
CREATE INDEX ix_counting_lines_camera_id ON counting_lines (camera_id);

-- ---------------------------------------------------------------------
-- pipeline_runs : one execution of detector + tracker over one source.
--   Fixes tracker-ID reuse: ByteTrack IDs restart every run.
--   Camera and model are resolved through the run (no copies in tracks).
--   recorded_start_at = wall-clock time of frame 0
--       (video start time for files, run start for live streams).
-- ---------------------------------------------------------------------
CREATE TABLE pipeline_runs (
    run_id             SERIAL PRIMARY KEY,
    camera_id          INTEGER NOT NULL REFERENCES cameras (camera_id),
    detector_model_id  INTEGER NOT NULL REFERENCES model_versions (model_id),
    tracker_model_id   INTEGER REFERENCES model_versions (model_id),
    source_uri         TEXT NOT NULL,              -- relative video path, or 'rtsp'
    recorded_start_at  TIMESTAMPTZ NOT NULL,
    params             JSONB,                      -- conf, iou, imgsz, device, fp32, ...
    status             TEXT NOT NULL DEFAULT 'running',
    started_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at        TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    modified_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT ck_pipeline_runs_status
        CHECK (status IN ('running', 'completed', 'failed', 'stopped')),
    CONSTRAINT ck_pipeline_runs_source_uri_relative
        CHECK (source_uri NOT LIKE '/%' AND source_uri NOT LIKE '%:%')
);
CREATE INDEX ix_pipeline_runs_camera_id ON pipeline_runs (camera_id);

-- ---------------------------------------------------------------------
-- tracks : one tracked object within one run.
--   class_id is the track's FINAL class (majority vote, set when the track
--   closes). Rule is recorded in the ADR.
-- ---------------------------------------------------------------------
CREATE TABLE tracks (
    track_id           BIGSERIAL PRIMARY KEY,
    pipeline_run_id    INTEGER NOT NULL REFERENCES pipeline_runs (run_id),
    tracker_track_id   INTEGER NOT NULL,           -- ID assigned by ByteTrack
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

-- ---------------------------------------------------------------------
-- detection_events : append-only line-crossing events.
--   event_timestamp has NO default: the pipeline supplies
--   recorded_start_at + video_time_s (correct for offline video).
--   created_at is DB insert time, so created_at - event_timestamp is the
--   pipeline lag measured in experiment E4.
--   UNIQUE (track_id, line_id) enforces "each object is counted once".
--   Drop it if you later allow a second, opposite crossing to be counted.
-- ---------------------------------------------------------------------
CREATE TABLE detection_events (
    event_id          BIGSERIAL PRIMARY KEY,
    track_id          BIGINT NOT NULL REFERENCES tracks (track_id),
    line_id           INTEGER NOT NULL REFERENCES counting_lines (line_id),
    direction         TEXT NOT NULL,
    event_timestamp   TIMESTAMPTZ NOT NULL,
    frame_index       INTEGER NOT NULL,
    video_time_s      REAL NOT NULL,               -- seconds since frame 0
    frame_ref         TEXT,                        -- relative snapshot path, if saved
    confidence_score  REAL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_detection_events_track_line UNIQUE (track_id, line_id),
    CONSTRAINT ck_detection_events_direction CHECK (direction IN ('IN', 'OUT')),
    CONSTRAINT ck_detection_events_confidence_range
        CHECK (confidence_score IS NULL OR confidence_score BETWEEN 0 AND 1),
    CONSTRAINT ck_detection_events_frame_ref_relative
        CHECK (frame_ref IS NULL
               OR (frame_ref NOT LIKE '/%' AND frame_ref NOT LIKE '%:%'))
);
CREATE INDEX ix_detection_events_line_time ON detection_events (line_id, event_timestamp);
CREATE INDEX ix_detection_events_timestamp ON detection_events (event_timestamp);

-- ---------------------------------------------------------------------
-- modified_at triggers (tables that have the column)
-- ---------------------------------------------------------------------
CREATE TRIGGER trg_object_classes_modified_at BEFORE UPDATE ON object_classes
    FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_cameras_modified_at        BEFORE UPDATE ON cameras
    FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_model_versions_modified_at BEFORE UPDATE ON model_versions
    FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_counting_lines_modified_at BEFORE UPDATE ON counting_lines
    FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_pipeline_runs_modified_at  BEFORE UPDATE ON pipeline_runs
    FOR EACH ROW EXECUTE FUNCTION set_modified_at();
CREATE TRIGGER trg_tracks_modified_at         BEFORE UPDATE ON tracks
    FOR EACH ROW EXECUTE FUNCTION set_modified_at();

