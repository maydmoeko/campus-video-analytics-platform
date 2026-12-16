# Changelog (`CHANGELOG.md`)

All notable architectural, operational, and research-platform milestones for `campus-video-analytics-platform` are documented in this file.

## [Unreleased]

### Fixed & Added (`SPEC-018.1` — Evaluation Scientific Correctness, `E1–E4` Runner Hardening, Telemetry & Pascal `sm_61` Preflight)
- **Zero-GT `mAP` Fix & Honest `None` Provenance:** Eliminated `gts_by_cls` `defaultdict` mutation in `gate_runner.py` so zero-GT false positives never corrupt `mAP@0.5`/`mAP@0.5:0.95`; persisted `None` (not `0.0`) for unrun gates with `None`-safe CLI/UI rendering; persisted `eval_params_json` + deterministic `config_hash` on every run; preserved prior `gate_certified=True` on partial single-gate runs; fixed `/models/evaluation` so `MOTA <= 0` never shows green `PASS`.
- **IEEE-ICCA 2027 LaTeX Export:** Fixed `class_id=0` (`person`) erasure in `export_per_class_latex()`, switched wide multi-column summary tables to double-column `table*`, and wired CLI `--export-latex` to emit sibling `*_per_class.tex` and `*_confusion_matrix.tex` files via `write_latex_export_bundle()`.
- **`E1–E4` Runner Hardening & Counting / `E4` Telemetry:** Honored `--dataset-yaml` in `--auto-eval`; excluded stale `dry_run=True` / missing-weight checkpoints from default model selection; added `--weight-variant` (`auto|pretrained|finetuned|both`), `--register-pretrained`, multi-clip lists, and fail-fast GT guards in `scripts/run_icca_experiments.py`; added aggregate total-crossing counting accuracy + `GT=0` false-positive reporting; aligned CLEAR `MOTA` (`gt_detections`) vs `IDSW%` (`gt_tracks`) denominators across auto/manual CLI (`--mota-gt`); added `E4` detector warmup, 5-stage latency breakdown (`decode/detect/track/count/store`), skipping of redundant `T2`/`stride=2` passes, and optional `NvmlTelemetrySampler` GPU telemetry.
- **Synthetic Low-Light `LAB-CLAHE` Hook & Pascal `sm_61` Preflight:** Added opt-in deterministic gamma darkening (`--synthetic-low-light-gamma` / `--disable-clahe`) with activation-count telemetry; pinned Pascal `sm_61` PyTorch wheel profiles (`cu121` / `cu126`, warning against `cu128+`) in `requirements-gpu.txt`; added `scripts/preflight_cuda_sm61.py`; refactored `scripts/purge_invalid_eval_runs.py` to route all DB access through `AnalyticsRepository` (`ADR-0005`).

### Fixed & Added (`SPEC-018` — IEEE-ICCA 2027 Evaluation Pipeline Fixes, `E1–E4` Automation & CI Repair)
- **Full-Clip Streaming & Honest Attribution:** Removed the 60-frame clip cap in `gate_runner.py`, replaced hardcoded GTX 1080 defaults with dynamic `detect_host_hardware()`, added safe `--dry-run`-default `scripts/purge_invalid_eval_runs.py`, deduplicated `virtual_line.py` helpers, propagated `bottom_center`/`hysteresis_px`/`confirm_frames`, fixed empty-GT `1.0` inflation, added COCO 10-threshold `AP_S/M/L`, added `scripts/run_icca_experiments.py`, and aligned the full pytest suite and CI secret/binary scans to `ADR-0006` and `SPEC-016`.

### Added (`SPEC-015`..`SPEC-017` — Live 1+N Monitor, Multi-Clip M1 Freeze & UX Design Thinking)
- **M1 Annotation, Freeze & Live Matrix:** Added multi-clip anti-leakage `64/20/16` segment splits and human-reviewed v2 manifests (`SPEC-016`), Admin-only RBAC (`ADR-0006`, Alembic `0006`), M1 readiness cockpit, WCAG AA contrast/ARIA accessibility, and 1+N Live CCTV matrix with RTSP-only defaults (`SPEC-015`, `SPEC-017`).

## [0.1.0] - 2026-12-04

### Added (`SPEC-011` — Clean Architecture, Unified `cva` CLI & Diátaxis DX)
- **Domain-Split Persistence (`storage/models/`, `storage/repositories/`):** Modularized the 21-table ORM schema and repository layer across Domain 0 (`rbac`), Domain 1 (`operations`), Domain 2 (`datasets`), and Domain 3 (`experiments`), enforcing zero SQLAlchemy query builders outside `storage/` ([ADR-0005](docs/adr/0005-domain-first-clean-architecture-and-unified-cli.md)).
- **Unified `cva` CLI & `[ml]` Packaging:** Added `cva` console entrypoint (`serve`, `db-init`, `seed`, `pipeline`, `dataset`, `train`, `evaluate`, `encrypt-secret`, `configure-env`, `health`), reduced `scripts/*.py` to `<= 20`-line compatibility shims, moved `ultralytics`/`scipy`/`motmetrics` into `[project.optional-dependencies].ml`, and added `.dockerignore`.
- **Runtime Config Isolation & Operational Hardening:** Centralized `video_analytics.common.paths`, redirected UI lifecycle saves to gitignored `data/runtime/lifecycle.override.yaml`, defaulted `wsgi.py` to `CVA_ENV=production` on port `5050`, added `/healthz`, enforced `0600` `.env` permissions, grouped Jinja2 templates into 9 domain folders, and hardened `escHtml` single-quote escaping.
- **Database Migration `0005` & Test Fixtures:** Added 17 B-tree foreign-key indexes across `evaluation_runs`, `model_versions`, `pipeline_runs`, and `dataset_splits`, `ensure_sqlite_schema_and_views()`, and shared `tests/conftest.py` fixtures.
- **Diátaxis Documentation & Mermaid ERD:** Added `CONTRIBUTING.md`, `SECURITY.md`, `docs/{index,how-to,reference,runbooks}`, Mermaid `erDiagram`, and synced `docs/schema_full_erd.sql`.

### Added (`SPEC-010` — Idiomatic Flask 3.x Blueprints & Service Composition)
- **Flask 3.x Architecture:** Introduced `BaseConfig`/`DevelopmentConfig`/`TestingConfig`/`ProductionConfig`, 7 vertical domain blueprints, explicit `ServiceContainer` composition, `/static/*` zero-SQL bypass, HTTP security headers, and Alembic migration `0004` (`allow_tensor_core_amp` + composite indexes) ([ADR-0004](docs/adr/0004-idiomatic-flask-domain-blueprints-and-service-composition.md)).

### Added (`SPEC-001`..`SPEC-005` — Core Video Analytics, Dataset Studio & CVAT Lifecycle)
- **Inference & Counting Pipeline:** Implemented FP32 `YOLOv8n/s/m` detection, FPS-scaled `ByteTrack` tracking, `LAB-CLAHE` photometric preconditioning, and directional `VirtualLineCounter` (`ADR-0001`, `ADR-0002`).
- **ML Lifecycle & CPU CVAT Bridge:** Added 21-table 3NF PostgreSQL/SQLite schema (`0001`–`0003`), Data Vault, CPU-only CVAT export/import with Hungarian QA metrics (`ADR-0003`), anti-leakage `dHash <= 4` dataset freezing, single-GPU training orchestration, and 4-Gate certification (`T1`–`T4`) with `E1`–`E4` CSV/Booktabs LaTeX export.
