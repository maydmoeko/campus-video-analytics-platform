# ADR 0005: Adopt Domain-First Clean Modular Monolith, Storage Repository Encapsulation, Unified `cva` CLI, and Runtime Config Overrides

- **Status:** Accepted
- **Date:** 2026-12-04
- **Author:** May D `<maydmoeko@gmail.com>`
- **Relates To:** `SPEC-011` (`[REQ-011-01]`..`[REQ-011-10]`), `ADR-0001`, `ADR-0002`, `ADR-0003`, `ADR-0004`

## Context
Following `ADR-0004` (`SPEC-010`), the Flask web tier achieved clean domain blueprints and typed `ServiceContainer` composition, but five cross-repository architectural and developer-experience (DX) issues remained:
1. **Persistence Monoliths & Leaky SQL Queries:** `storage/models.py` (`1,117 LOC`) and `storage/repository.py` (`1,196 LOC`) held all 4 schema domains in two large files, while `dashboard/services/*`, `dashboard/auth.py`, `training`, and `evaluation` still constructed inline SQLAlchemy `select()` / `delete()` queries directly.
2. **Script Entrypoint Fragmentation & Heavy Base Packaging:** Seven standalone `scripts/*.py` files duplicated `sys.path` bootstrap logic and held 1,500+ LOC of application orchestration, while `pyproject.toml` listed `ultralytics`, `scipy`, and `motmetrics` as mandatory base dependencies—forcing `--no-deps` workarounds in `Makefile`, Docker, and CI.
3. **Flat Templates, Tracked Config Drift & WSGI Defaults:** Twenty Jinja2 templates sat flat in `dashboard/templates/`, Admin UI routing saves overwrote git-tracked `configs/lifecycle.yaml`, `wsgi.py` defaulted `CVA_ENV` to `development`, Docker lacked a dedicated `/healthz` readiness probe, and `Path(__file__).resolve().parents[...]` was duplicated across 9 modules.
4. **Unindexed Foreign Keys & Test Boilerplate:** Hot foreign keys on `evaluation_runs`, `model_versions`, `pipeline_runs`, and `dataset_splits` lacked B-tree indexes, `Base.metadata.create_all()` omitted `v_count_validations` on fresh SQLite databases, and `tests/` lacked shared `conftest.py` fixtures.
5. **Documentation & Schema Reference Drift:** Root governance docs (`AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`), Diátaxis guides/runbooks, a text-diffable Mermaid ERD, and `0003`–`0005` parity in `docs/schema_full_erd.sql` were missing.

## Decision
1. **Domain-First Clean Modular Monolith (`src/video_analytics/`):**
   - Retain cohesive top-level feature packages (`capture`, `detection`, `tracking`, `counting`, `dataset`, `training`, `evaluation`, `pipeline`, `storage`, `dashboard`, `cli`, `common`).
   - Split `storage/models/` into `base.py`, `rbac.py` (Domain 0), `operations.py` (Domain 1), `datasets.py` (Domain 2), and `experiments.py` (Domain 3), re-exporting all symbols from `storage/models/__init__.py`.
   - Split `storage/repositories/` into `base.py`, `rbac_repo.py`, `operations_repo.py`, `dataset_repo.py`, and `experiment_repo.py`, composed by `AnalyticsRepository` (with `storage/repository.py` preserved as a compatibility re-export). Enforce zero SQLAlchemy query-builder imports (`select`, `delete`, `update`, `insert`, `func`, `text`) outside `video_analytics.storage`.
2. **Unified `cva` CLI & Optional `[ml]` Packaging:**
   - Promote all remaining orchestration logic from `scripts/*.py` into `video_analytics.{common,storage,dataset,pipeline,training,evaluation}` and expose a single `cva` console script (`video_analytics.cli:main`), keeping `scripts/*.py` as `<= 20`-line compatibility shims that guard `_SRC` insertion with `_SRC.is_dir()`.
   - Move `ultralytics`, `scipy`, and `motmetrics` into `[project.optional-dependencies].ml` so `pip install -e .` requires no `--no-deps` flag.
3. **Domain Template Subfolders, `common/paths.py`, Runtime Override & Hardened WSGI:**
   - Organize templates under `dashboard/templates/{layout,auth,monitor,data_studio,models,pipeline,experiments,admin,errors}/`.
   - Centralize repository and dataset root resolution in `video_analytics.common.paths` (`resolve_dataset_repo_root`), anchor fallback SQLite URLs in `resolve_database_url` to `<repo_root>` regardless of working directory, and persist UI lifecycle edits to gitignored `data/runtime/lifecycle.override.yaml` overlaid onto tracked `configs/lifecycle.yaml`.
   - Default `wsgi.py` to `CVA_ENV=production` on port `5050` (failing closed without `FLASK_SECRET_KEY` or `waitress` in production, shutting down `service_container` cleanly before raising `RuntimeError`), expose `/healthz`, enforce `0600` permissions on `.env`, and escape `'` in all JS `escHtml` helpers.
4. **Alembic `0005` Foreign-Key Indexes, SQLite View Helper & Shared Fixtures:**
   - Add reversible migration `0005` indexing 17 foreign keys across `evaluation_runs`, `model_versions`, `pipeline_runs`, and `dataset_splits`, add `ensure_sqlite_schema_and_views()`, and provide shared `tests/conftest.py` fixtures.
5. **Trellis Diátaxis Documentation & `docs/schema_*.sql` Parity:**
   - Scaffold Diátaxis documentation (`docs/{index,how-to,reference,runbooks}`), Mermaid `erDiagram` (zero binary `.png`/`.jpg` diagrams), root governance docs, and keep `docs/schema_seminar2.sql` and `docs/schema_full_erd.sql` synced at their existing paths for `campus-video-analytics-learning-log` cross-repo compatibility.

## Consequences
- Architectural layer boundaries are machine-verifiable via AST tests; zero SQL leaks into web services or ML runners.
- Fresh CPU clones install cleanly via `pip install -e .` and expose `cva --help` immediately, while Admin UI tweaks never dirty `git status`.
- All pre-existing unit and integration tests continue passing unchanged alongside the new `SPEC-011` test suites.
