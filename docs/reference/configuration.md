# Reference: Configuration & Runtime Overrides

## 1. Configuration File Precedence

| File | Tracked in Git | Purpose |
| :--- | :---: | :--- |
| `configs/model.yaml` | Yes | Default YOLOv8 scale (`yolov8s`), `imgsz=640`, `${YOLO_DEVICE:-auto}`, thresholds, `half: false` guard, and 6-class COCO mapping. |
| `configs/tracking.yaml` | Yes | ByteTrack thresholds, `track_buffer`, `lost_hold_seconds`, and `min_track_frames`. |
| `configs/counting_lines.yaml` | Yes | Camera source definitions and virtual gate line pixel coordinates / `in_direction`. |
| `configs/db.yaml` | Yes | Fallback `${DATABASE_URL:-...}` connection string, SQL echo, and `pool_pre_ping`. |
| `configs/lifecycle.yaml` | Yes | Immutable repository defaults for 4-slot YOLOv8 routing, FPS sampling, LAB-CLAHE, promotion gates, and `${CVAT_BASE_URL:-http://127.0.0.1:8080}`. |
| `data/runtime/lifecycle.override.yaml` | **No** (gitignored) | Runtime UI overrides written by `ModelRoutingService` (`POST /api/models/routing`). |
| `.env` | **No** (gitignored, `0600`) | Local secrets (`DATABASE_URL`, `FLASK_SECRET_KEY`, RTSP credentials, CVAT DB password). |

### Lifecycle Overlay Behavior (`[REQ-011-06]`)
- `load_lifecycle_config()` loads `configs/lifecycle.yaml` and deep-merges `data/runtime/lifecycle.override.yaml` when present.
- All hardware and schema guards (including `amp: false` and `half: false` on Pascal GP104) execute **after** merging, so invalid runtime overrides fail closed with `ConfigValidationError`.
- Resetting UI overrides to repository defaults requires only removing `data/runtime/lifecycle.override.yaml`.

---

## 2. Environment Variables (`.env.example`)

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `APP_MASTER_KEY` | *(OS User Env)* | Master passphrase for `ENC(v1$...)` AES-256-GCM decryption. |
| `DATABASE_URL` | `sqlite:///data/campus_monitoring_system.db` | Supports `postgresql+psycopg2://...` with `ENC(v1$...)` password tokens. |
| `CVA_ENV` | `development` (`production` in `wsgi.py`) | Selects `DevelopmentConfig`, `TestingConfig`, or `ProductionConfig`. |
| `FLASK_SECRET_KEY` | *(Required in `production`)* | 64-hex random session signing key; `ProductionConfig` refuses missing/`CHANGE_ME*` values. |
| `FLASK_HOST` / `FLASK_PORT` | `127.0.0.1` / `5050` | Bind address and port for `cva serve` and `wsgi.py`. |
| `TRUSTED_PROXY_COUNT` | `0` | Number of trusted reverse-proxy hops for Werkzeug `ProxyFix`. |
| `CAMERA_ALLOWED_HOSTS` / `CAMERA_ALLOWED_CIDRS` | *(Empty)* | Comma-separated SSRF allowlists for campus RTSP/HTTP camera streams. |
| `YOLO_DEVICE` / `YOLO_PRECISION` | `auto` / `auto` | Auto-selects CUDA/MPS/CPU and `FP32` (Pascal) vs. `AMP` (Tensor-Core `CC >= 7.0`). |
| `CVAT_BASE_URL` | `http://127.0.0.1:8080` | Overrides `configs/lifecycle.yaml` `annotation_cvat.cvat_url`. |
| `CVA_DATA_DIR` | `data` | Root data directory (repo-relative; cascades to SQLite & child dirs). |
| `CVA_RAW_VIDEOS_DIR` / `CVA_RAW_VIDEOS_DIRS` | `data/datasets/video_records` / `data/datasets/video_records,data/raw/video_records` | Raw CCTV clip roots scanned by `DataVaultService`, `VideoSessionService`, and `check_local_raw_assets`. |
| `CVA_RAW_UPLOADS_DIR` / `CVA_INTERIM_DIR` | `${CVA_DATA_DIR}/raw/uploads` / `${CVA_DATA_DIR}/interim` | Dashboard upload storage and extracted frame staging directory. |
| `CVA_TRACKING_GT_DIR` / `CVA_ANNOTATIONS_DIR` | `${CVA_DATA_DIR}/tracking_gt` / `${CVA_DATA_DIR}/annotations` | MOTChallenge ground-truth directory and CVAT import/export artifacts. |
| `CVA_DATASETS_DIR` / `CVA_ACTIVE_DATASET_DIR` | `${CVA_DATA_DIR}/datasets` / `${CVA_DATASETS_DIR}/campus6` | Root dataset container and active detection dataset directory. |
| `CVA_DATASET_IMAGES_DIR` / `CVA_DATASET_LABELS_DIR` | `${CVA_ACTIVE_DATASET_DIR}/images` / `${CVA_ACTIVE_DATASET_DIR}/labels` | Active dataset image and YOLO label directories. |
| `CVA_DATASET_SPLITS_DIR` | `${CVA_ACTIVE_DATASET_DIR}/splits` | Directory containing `train.txt`, `val.txt`, and `test.txt` split manifests. |
| `CVA_TRAIN_SPLIT_PATH` / `CVA_VAL_SPLIT_PATH` / `CVA_TEST_SPLIT_PATH` | `${CVA_DATASET_SPLITS_DIR}/{train,val,test}.txt` | Individual split manifest overrides for training, curation, gating, and vault indexing. |
| `CVA_DATASET_YAML` | `${CVA_ACTIVE_DATASET_DIR}/data.yaml` | Active Ultralytics dataset YAML path (`cva train`, `DatasetStudioService`, `GateEvaluationRunner`). |

---

## 3. Why Both `.env` and `configs/*.yaml` Exist

`.env` and `configs/*.yaml` solve two non-overlapping configuration concerns:
- **`.env` (Deployment & Host Environment — gitignored, `0600`):** Holds host-specific secrets (`DATABASE_URL`, `FLASK_SECRET_KEY`, RTSP credentials), workstation bindings (`FLASK_HOST`, `YOLO_DEVICE`), and deployment-local dataset/raw storage mounts (`CVA_*`). Values change per machine and must never be committed.
- **`configs/*.yaml` (Reproducible Experiment & Pipeline Configuration — tracked in Git):** Encodes domain geometry, algorithm hyperparameters, and schema-validated defaults (`configs/model.yaml`, `configs/tracking.yaml`, `configs/counting_lines.yaml`, `configs/db.yaml`, `configs/lifecycle.yaml`) that govern detection thresholds, ByteTrack stability, virtual gate pixel coordinates, and 4-gate promotion thresholds (`T1..T4`). Version-controlling these keeps thesis benchmarks reproducible across commits while allowing safe environment overrides via `${VAR:-default}` placeholders and `data/runtime/lifecycle.override.yaml`.
