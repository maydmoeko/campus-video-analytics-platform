# Changelog (`CHANGELOG.md`)

All notable architectural, operational, and research-platform milestones for `campus-video-analytics-platform` are documented in this file.

## [0.1.0] - 2026-12-04

### Added (`SPEC-011` — Clean Architecture, Unified `cva` CLI & Diátaxis DX)
- **Domain-Split Persistence (`storage/models/`, `storage/repositories/`):** Modularized the 21-table ORM schema and repository layer across Domain 0 (`rbac`), Domain 1 (`operations`), Domain 2 (`datasets`), and Domain 3 (`experiments`), enforcing zero SQLAlchemy query builders outside `storage/` ([ADR-0005](docs/adr/0005-domain-first-clean-architecture-and-unified-cli.md)).
- **Unified `cva` CLI & `[ml]` Packaging:** Added `cva` console entrypoint (`serve`, `db-init`, `seed`, `pipeline`, `dataset`, `train`, `evaluate`, `encrypt-secret`, `configure-env`, `health`), reduced `scripts/*.py` to `<= 20`-line compatibility shims, moved `ultralytics`/`scipy`/`motmetrics` into `[project.optional-dependencies].ml`, and added `.dockerignore`.
- **Runtime Config Isolation & Operational Hardening:** Centralized `video_analytics.common.paths`, redirected UI lifecycle saves to gitignored `data/runtime/lifecycle.override.yaml`, defaulted `wsgi.py` to `CVA_ENV=production` on port `5050`, added `/healthz`, enforced `0600` `.env` permissions, grouped Jinja2 templates into 9 domain folders, and hardened `escHtml` single-quote escaping.
- **Database Migration `0005` & Test Fixtures:** Added 17 B-tree foreign-key indexes across `evaluation_runs`, `model_versions`, `pipeline_runs`, and `dataset_splits`, `ensure_sqlite_schema_and_views()`, and shared `tests/conftest.py` fixtures.
- **Diátaxis Documentation & Mermaid ERD:** Added `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, `docs/{index,how-to,reference,runbooks}`, Mermaid `erDiagram`, and synced `docs/schema_full_erd.sql`.

### Added (`SPEC-010` — Idiomatic Flask 3.x Blueprints & Service Composition)
- **Flask 3.x Architecture:** Introduced `BaseConfig`/`DevelopmentConfig`/`TestingConfig`/`ProductionConfig`, 7 vertical domain blueprints, explicit `ServiceContainer` composition, `/static/*` zero-SQL bypass, HTTP security headers, and Alembic migration `0004` (`allow_tensor_core_amp` + composite indexes) ([ADR-0004](docs/adr/0004-idiomatic-flask-domain-blueprints-and-service-composition.md)).

### Added (`SPEC-001`..`SPEC-005` — Core Video Analytics, Dataset Studio & CVAT Lifecycle)
- **Inference & Counting Pipeline:** Implemented FP32 `YOLOv8n/s/m` detection, FPS-scaled `ByteTrack` tracking, `LAB-CLAHE` photometric preconditioning, and directional `VirtualLineCounter` (`ADR-0001`, `ADR-0002`).
- **ML Lifecycle & CPU CVAT Bridge:** Added 21-table 3NF PostgreSQL/SQLite schema (`0001`–`0003`), Data Vault, CPU-only CVAT export/import with Hungarian QA metrics (`ADR-0003`), anti-leakage `dHash <= 4` dataset freezing, single-GPU training orchestration, and 4-Gate certification (`T1`–`T4`) with `E1`–`E4` CSV/Booktabs LaTeX export.
