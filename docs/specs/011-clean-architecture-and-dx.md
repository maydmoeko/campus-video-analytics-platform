# `SPEC-011`: Domain-First Clean Architecture, Unified `cva` CLI, Runtime Config Isolation & Diátaxis DX

- **Spec ID:** `SPEC-011`
- **Task Cost Class (`trellis_budget`):** `Class L: Full Spec`
- **AI Boundary Tier:** `Tier 2: Human Approval Required`
- **Status:** `APPROVED` (Approved by `MayD` on `2026-12-04`)
- **Related ADR:** [ADR 0005](../adr/0005-domain-first-clean-architecture-and-unified-cli.md)

---

## Part A: Core Specification

### 1. Problem, Goal & Non-Goals
- **Problem Statement:** After `SPEC-010` modernized Flask blueprints and `ServiceContainer`, five structural and developer-experience bottlenecks remained across the wider repository: (1) monolithic `storage/models.py` (`1,117 LOC`) and `storage/repository.py` (`1,196 LOC`) alongside inline SQLAlchemy `select()`/`delete()` queries scattered across `dashboard/services`, `auth`, `training`, and `evaluation`; (2) 7 standalone `scripts/*.py` entrypoints with `sys.path` boilerplate and heavy GPU packages (`ultralytics`, `scipy`, `motmetrics`) forcing `pip install -e . --no-deps`; (3) 20 flat Jinja2 templates, UI config edits dirtying tracked `configs/lifecycle.yaml`, `wsgi.py` defaulting to `development`, missing `/healthz`, unguarded `.env` permissions, and missing `'` escaping in two JS `escHtml` helpers; (4) unindexed foreign keys on `evaluation_runs`, `model_versions`, `pipeline_runs`, and `dataset_splits`, missing `v_count_validations` on `create_all()` SQLite databases, and no shared `tests/conftest.py`; and (5) incomplete Diátaxis documentation and out-of-sync `docs/schema_full_erd.sql`.
- **Goals:** Upgrade the repository to a clean, domain-first modular monolith with strict storage-layer SQL encapsulation, a unified `cva` CLI + `<= 20`-line script shims, optional `[ml]` packaging without `--no-deps`, domain-grouped Jinja2 templates, gitignored runtime lifecycle overrides, hardened production defaults, Alembic migration `0005` FK indexes, shared pytest fixtures, and complete Trellis Diátaxis documentation with Mermaid ERD.
- **Non-Goals:** Splitting the single-server deployment into network microservices, replacing Jinja2/Chart.js with an external SPA framework, or moving `docs/schema_*.sql` away from paths referenced by `campus-video-analytics-learning-log`.

### 2. Numbered Requirements (`[REQ-011-01]` .. `[REQ-011-10]`)
- **`[REQ-011-01]` (Domain-Split ORM Models):** Given the 4-domain 21-table schema, when `video_analytics.storage.models` is imported, then `storage/models/{base,rbac,operations,datasets,experiments}.py` register all 21 ORM tables cleanly in an acyclic DAG while preserving 100% backward-compatible imports from `video_analytics.storage.models`.
- **`[REQ-011-02]` (Domain Repositories & SQL Boundary):** Given any persistence read or write across `dashboard`, `pipeline`, `training`, or `evaluation`, when code executes outside `src/video_analytics/storage/`, then zero modules import SQLAlchemy query builders (`select`, `delete`, `update`, `insert`, `func`, `text`) and all queries route through `storage/repositories/{rbac_repo,operations_repo,dataset_repo,experiment_repo}.py` composed by `AnalyticsRepository`.
- **`[REQ-011-03]` (Unified `cva` CLI & Thin Script Shims):** Given CLI workflows (`serve`, `db-init`, `seed`, `pipeline`, `dataset`, `train`, `evaluate`, `encrypt-secret`, `configure-env`, `health`), when invoked via `cva <subcommand>` or legacy `scripts/*.py`, then `video_analytics.cli:main` dispatches cleanly and all 7 `scripts/*.py` files remain `<= 20` lines while guarding `_SRC` insertion with `_SRC.is_dir()` and preserving backward-compatible Python re-exports.
- **`[REQ-011-04]` (Clean Packaging & `.dockerignore`):** Given a CPU developer or CI runner, when running `pip install -e .` without `--no-deps`, then core dependencies install cleanly with `ultralytics`, `scipy`, and `motmetrics` isolated under `[project.optional-dependencies].ml`, and `.dockerignore` excludes `.git`, `.venv`, `.env`, `data/`, and model weights from Docker build contexts.
- **`[REQ-011-05]` (Domain-Grouped Jinja2 Templates):** Given the 21 dashboard HTML templates, when Flask renders any view or error page, then templates resolve from `dashboard/templates/{layout,auth,monitor,data_studio,models,pipeline,experiments,admin,errors}/` with zero flat `.html` files left at `dashboard/templates/` root.
- **`[REQ-011-06]` (Centralized Paths & Runtime Config Override):** Given Admin UI updates, dataset curation/augmentation, and database fallback resolution, when paths are resolved across the repository, then `common/paths.py` (`resolve_dataset_roots`, `resolve_dataset_repo_root`, `ProjectPaths`, `resolve_rel_path`, `to_repo_relative`) eliminates fixed `parents[2]` dataset-depth assumptions (including self-relative YOLO manifests and symlinked dataset mounts), `storage/session.py` (`resolve_database_url`) idempotently anchors non-argument relative SQLite URLs to `<repo_root>` regardless of CWD without polluting global `os.environ` on isolated `db_config_path` lookups, and `save_lifecycle_config` writes to gitignored `data/runtime/lifecycle.override.yaml` overlaid onto immutable `configs/lifecycle.yaml` with `FP32` validation intact.
- **`[REQ-011-07]` (Production `wsgi.py`, `/healthz`, `0600` `.env` & JS Escaping):** Given production startup and security controls, when `wsgi.create_wsgi_app()`, `wsgi.main()`, or `cva serve --prod` run, then `wsgi.py` defaults to `CVA_ENV=production` on port `5050` while `cva serve --prod` explicitly forces `CVA_ENV=production` and `resolve_config_class` rejects unrecognized `CVA_ENV`/`FLASK_ENV` values fail-closed (failing closed without `FLASK_SECRET_KEY`, and failing closed in `wsgi.main()` when `waitress` is unavailable under `ENV_NAME == "production"` after shutting down `service_container` cleanly while valid non-production `CVA_ENV` may fall back to `wsgi_app.run`), `GET /healthz` returns `200 {"status": "ok", "db": "ok"}`, `configure-env` writes `.env` with `0600` permissions, and `escHtml` in `annotator.js`, `vault.js`, and `dashboard.js` escapes `'` as `&#39;`.
- **`[REQ-011-08]` (Alembic `0005` Hot FK Indexes & SQLite View Helper):** Given PostgreSQL 18 and SQLite schemas, when `alembic upgrade head` runs, then reversible migration `0005` creates 17 foreign-key indexes across `evaluation_runs`, `model_versions`, `pipeline_runs`, and `dataset_splits` (`EXPECTED_ALEMBIC_HEAD = "0005"`), and `ensure_sqlite_schema_and_views()` creates both tables and `v_count_validations` idempotently.
- **`[REQ-011-09]` (Shared `tests/conftest.py` Fixtures):** Given unit and integration test authors, when writing pytest suites, then `tests/conftest.py` provides reusable synthetic-only fixtures (`repo_root`, `sqlite_db_url`, `sqlite_engine`, `db_session`, `seeded_db`, `isolated_workspace`, `flask_app`, `authenticated_admin_client`) with clean container shutdown.
- **`[REQ-011-10]` (Diátaxis Documentation, Mermaid ERD & SQL Parity):** Given contributor and thesis documentation audits, when inspecting repository docs, then `README.md`, `AGENTS.md` (`<= 100` lines), `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, `ADR-0005`, `docs/{index,how-to,reference,runbooks}`, a valid Mermaid `erDiagram` (`docs/reference/database-erd.md` with zero `.png`/`.jpg` files), and synced `docs/schema_*.sql` exist with zero broken relative links.

### 3. Security, Privacy & AI-Boundary Check
- [x] **No Tier 3 Violations:** Zero real secrets, customer PII/PANs, production DB mutations, or deleted/skipped/weakened tests.
- [x] **Fail-Closed & Least Privilege:** `wsgi.py` defaults to `ProductionConfig` and refuses Werkzeug dev-server fallback in production if `waitress` is missing, `.env` enforces `0600` owner-only permissions, `/healthz` omits internal paths/credentials, and JS `escHtml` neutralizes single-quote attribute sinks.

### 4. Traceability Matrix
| Requirement ID | Verification Suite |
| :--- | :--- |
| `[REQ-011-01]`, `[REQ-011-02]`, `[REQ-011-03]`, `[REQ-011-04]`, `[REQ-011-06]`, `[REQ-011-07]`, `[REQ-011-10]` | `tests/unit/test_clean_architecture_and_cli.py` |
| `[REQ-011-05]`, `[REQ-011-07]`, `[REQ-011-08]`, `[REQ-011-09]` | `tests/integration/test_dx_templates_healthz_and_migration_0005.py` |

---

## Part B: Extended Architecture & Operations

### 5. Context & Architecture Background
- Extends [ADR 0004](../adr/0004-idiomatic-flask-domain-blueprints-and-service-composition.md) from the Flask web package to the entire repository per [ADR 0005](../adr/0005-domain-first-clean-architecture-and-unified-cli.md), preserving top-level domain packages (`capture`, `detection`, `tracking`, `counting`, `dataset`, `training`, `evaluation`, `pipeline`, `storage`, `dashboard`, `cli`).

### 6. Edge Cases & Concurrency
- Merging `data/runtime/lifecycle.override.yaml` onto `configs/lifecycle.yaml` still runs full `ConfigValidationError` checks so `amp=True` / `half=True` overrides on Pascal GP104 are rejected fail-closed.
- `verify_alembic_schema_current()` reports exact missing intermediate revisions (e.g., `missing: 0004, 0005`) when an older Alembic database connects.

### 7. Performance SLA & Complexity
- Foreign-key joins and `ON DELETE CASCADE` lookups on `evaluation_runs`, `model_versions`, `pipeline_runs`, and `dataset_splits` drop from $O(N)$ sequential table scans to $O(\log N)$ B-tree index probes (`Alembic 0005`).
- `/healthz` executes a constant-time `SELECT 1` probe in `< 5 ms`.

### 8. Design Notes & Alternatives Rejected
- **Domain-First Modular Monolith vs. Global `domain/application/infrastructure` Layers:** Global horizontal layers scatter a single feature across 4 deep directory trees; keeping cohesive top-level feature packages while modularizing `storage/{models,repositories}/` by the 4 ERD domains maximizes locality and clean dependency inversion.

### 9. Rollout, Migration & Rollback
- Apply `alembic upgrade head` (`0005`); revertible cleanly via `alembic downgrade 0004` without data loss (index-only expand migration).

### 10. Human Sign-Off
- [x] Approved by `MayD` on `2026-12-04`
