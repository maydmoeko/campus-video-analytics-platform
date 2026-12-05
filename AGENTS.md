# Repository Engineering & Agent Rules (`AGENTS.md`)

Concise architectural invariants and workflow gates for `campus-video-analytics-platform`. Detailed architecture, guides, and runbooks live in [docs/index.md](docs/index.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. Domain-First Clean Architecture Boundaries ([ADR-0005](docs/adr/0005-domain-first-clean-architecture-and-unified-cli.md))
- **Package Topology:** Keep top-level domain packages under `src/video_analytics/` (`capture`, `detection`, `tracking`, `counting`, `dataset`, `training`, `evaluation`, `pipeline`, `storage`, `dashboard`, `cli`, `common`).
- **Strict SQL Encapsulation:** All SQLAlchemy query builders (`select`, `delete`, `update`, `insert`, `func`, `text`) MUST stay inside `src/video_analytics/storage/`. Services, blueprints, and CLI runners access data exclusively through `storage/repositories/` (`AnalyticsRepository`).
- **Centralized Paths & Runtime Overrides:** Resolve repo-relative paths via `video_analytics.common.paths`. Persist UI lifecycle edits to gitignored `data/runtime/lifecycle.override.yaml`—never mutate tracked `configs/*.yaml` at runtime.
- **Templates & CLI:** Place Jinja2 templates under `dashboard/templates/{layout,auth,monitor,data_studio,models,pipeline,experiments,admin,errors}/`. Expose CLI commands under `cva` (`video_analytics.cli:main`) and keep `scripts/*.py` shims `<= 20` lines.

## 2. Hardware Precision & ML Lifecycle Invariants
- **Pascal GP104 Baseline:** NVIDIA GTX 1080 (`CC 6.1`) lacks Tensor Cores; enforce `FP32` (`half=False`, `amp=False`) on Pascal/CPU hosts while allowing `precision="auto"` (`allow_tensor_core_amp=True`) on Tensor-Core GPUs (`CC >= 7.0`).
- **6-Class Taxonomy (`0..5`):** Keep exact COCO-aligned order `{0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}`.
- **Anti-Leakage & Uncontaminated Test Split:** Partition `train`/`val`/`test` strictly by recording session/time-block (`dHash <= 4`). Never run model/SAHI pre-labeling or synthetic weather augmentation on `val` or `test`.

## 3. Security, Testing & Git Hygiene
- **Zero Secrets & Binary Bloat:** Never commit `.env`, raw credentials in `rtsp_url`, customer PII, `.pt`/`.onnx` weights, `.mp4`/`.jpg`/`.png` media, or `.db` files. Use `cva encrypt-secret` (`ENC(v1$...)`) and `0600` `.env` permissions.
- **Test-First Integrity:** Author failing `[REQ-NNN-XX]` tests first (`Red -> Green`) using synthetic fixtures (`tests/conftest.py`). Never delete, skip, or weaken existing tests.
- **Database Schema Parity:** Every schema change requires a reversible Alembic migration (`migrations/versions/`), updated `EXPECTED_ALEMBIC_HEAD`, Mermaid ERD update (`docs/reference/database-erd.md`), and synced `docs/schema_full_erd.sql`.
- **Conventional Commits:** Use `<type>(<scope>): <lowercase summary>` (`<= 72` chars) with zero AI/co-author trailers. Run `make check` before committing.
