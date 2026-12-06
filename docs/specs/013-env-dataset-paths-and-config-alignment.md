# SPEC-013: Env-Configured Dataset, Split & Raw Media Paths + Config Alignment

- **Status:** Implementing (`feat/second-seminar-core`)
- **Classification / Tier:** `Public` spec / `Internal` runtime · Tier 2 (`human_approved=true`, reviewer: `MayD`)
- **Scope:** Make `data/`, `train`/`val`/`test` splits, active dataset `images`/`labels`/`data.yaml`, and initial raw CCTV datasets (`data/datasets/video_records`) configurable via `.env` / `os.environ` (`CVA_*`) with strict repo-relative confinement, and align `configs/*.yaml` + `.env.example`.

## Requirements

- **`[REQ-013-01]` Centralized `ProjectPaths` with Cascading Env Overrides & Security Confinement:** `src/video_analytics/common/paths.py` provides `ProjectPaths(repo_root)` resolving `CVA_DATA_DIR`, `CVA_RAW_VIDEOS_DIR`, `CVA_RAW_VIDEOS_DIRS`, `CVA_RAW_UPLOADS_DIR`, `CVA_INTERIM_DIR`, `CVA_TRACKING_GT_DIR`, `CVA_ANNOTATIONS_DIR`, `CVA_DATASETS_DIR`, `CVA_ACTIVE_DATASET_DIR`, `CVA_DATASET_IMAGES_DIR`, `CVA_DATASET_LABELS_DIR`, `CVA_DATASET_SPLITS_DIR`, `CVA_TRAIN_SPLIT_PATH`, `CVA_VAL_SPLIT_PATH`, `CVA_TEST_SPLIT_PATH`, and `CVA_DATASET_YAML`, with `.env` `${VAR}` expansion and `os.environ` precedence over `.env`, rejecting traversal (`..`), absolute paths, Windows drive paths, and protected config/code prefixes (`src`, `configs`, `tests`, `.git`, `.env`, `docker`).
- **`[REQ-013-02]` Default & Multi-Root Raw Video Records Discovery:** `DataVaultService`, `VideoSessionService`, `check_local_raw_assets`, and `ServiceContext` discover initial raw clips in `data/datasets/video_records/**` as well as `data/raw/video_records/**` and `raw_uploads_dir`, while honoring custom `CVA_*` overrides and permitting media streaming from configured `media_prefixes()`.
- **`[REQ-013-03]` End-to-End Dataset, Split, Curation, Evaluation & Training Wiring:** `DatasetStudioService`, `CvatService`, `TrainingService`, `AnnotationStudioService`, `curation.py`, `preparation.py`, `weather_augment.py`, `GateEvaluationRunner`, `build_train_kwargs`, `training/runner.py`, and `resolve_database_url` consume `ProjectPaths` defaults instead of hardcoded `data/` paths.
  - Note: `--data-yaml` in `cva train` defaults to `CVA_DATASET_YAML`.
- **`[REQ-013-04]` Config & Env Placeholder Alignment:** `configs/model.yaml` uses `device: "${YOLO_DEVICE:-auto}"`, `configs/lifecycle.yaml` uses `cvat_url: "${CVAT_BASE_URL:-http://127.0.0.1:8080}"`, and `YOLODetector` translates `device="auto"` to `detect_host_hardware().recommended_device`.
- **`[REQ-013-05]` `.env.example`, Local `.env` & Documentation Sync:** `.env.example` documents all `CVA_*` variables and `CVAT_BASE_URL`, `docs/reference/configuration.md` and `data/README.md` reflect the layout and explain `.env` vs `configs/*.yaml`, and local `.env` is updated cleanly (`0600`) without exposing secrets.
- **`[REQ-013-06]` Test Isolation:** `tests/conftest.py` clears `CVAT_BASE_URL` and all `CVA_*` path environment variables during test runs so workstation `.env` settings never leak into tests.
- **`[REQ-013-07]` Full Suite & Clean-Clone Verification:** `make check`, `SPEC-013` unit + integration tests, and secret/binary scans pass with zero failures or skipped assertions.
