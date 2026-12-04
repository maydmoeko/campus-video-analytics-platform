# `SPEC-010`: Clean Idiomatic Flask 3.x Architecture, Service Composition & Operational Hardening

- **Spec ID:** `SPEC-010`
- **Task Cost Class (`trellis_budget`):** `Class L: Full Spec`
- **AI Boundary Tier:** `Tier 2: Human Approval Required`
- **Status:** `APPROVED` (Approved by `MayD` on `2026-12-04`)
- **Related ADR:** [ADR 0004](../adr/0004-idiomatic-flask-domain-blueprints-and-service-composition.md)

---

## Part A: Core Specification

### 1. Problem, Goal & Non-Goals
- **Problem Statement:** `src/video_analytics/dashboard/` grew across 5 milestones into two monolithic route files (`views.py` + `api.py` = `1,234 LOC`), an untyped 10-mixin `DashboardRuntime` God class mutating `sys.path` to import `scripts/*.py`, ad-hoc `os.environ` parsing, `before_request` DB queries on `/static/*`, full-table Python scans, and an `amp=false` DB constraint blocking Tensor-Core GPUs.
- **Goals:** Align the web tier with official Flask 3.x Application Factory, Config hierarchy, Extensions, Error Handlers, CLI, WSGI, 7 Domain Blueprints, and explicit typed `ServiceContainer` composition while maintaining 100% backward compatibility.
- **Non-Goals:** Replacing Jinja2/Chart.js with an external SPA or altering core YOLOv8, ByteTrack, or VirtualLineCounter thesis algorithms.

### 2. Numbered Requirements (`[REQ-010-01]` .. `[REQ-010-10]`)
- **`[REQ-010-01]`:** Typed Flask `Config` hierarchy (`BaseConfig`, `DevelopmentConfig`, `TestingConfig`, `ProductionConfig`), `cva_session` cookie isolation (`8h` lifetime), and opt-in `TRUSTED_PROXY_COUNT` `ProxyFix`.
- **`[REQ-010-02]`:** Seven vertical domain blueprints (`auth`, `monitor`, `data_studio`, `models_ml`, `pipeline`, `experiments`, `admin`) with legacy `views.*` / `api.*` endpoint compatibility.
- **`[REQ-010-03]`:** Explicit typed `ServiceContainer` composition replacing 10-mixin inheritance, with `seeding`, `timestamps`, and `training` promoted into `src/video_analytics/` (zero `sys.path` mutation).
- **`[REQ-010-04]`:** Request-scoped `g.db_session` with `teardown_appcontext`, static asset DB bypass (`0` SQL queries on `/static/*`), SQLite `WAL` + `busy_timeout=5000`, and bounded PostgreSQL pools.
- **`[REQ-010-05]`:** Centralized JSON/HTML error handlers (`dashboard/errors.py`) with host-path sanitization and typed payload/query parsers (`dashboard/schemas.py`).
- **`[REQ-010-06]`:** Consolidated Flask CLI commands (`create-user`, `db-init`, `seed`, `health`) in `dashboard/cli.py`, `dashboard/wsgi.py` (`waitress`), and non-root `docker/Dockerfile.server`.
- **`[REQ-010-07]`:** SQL `GROUP BY` / `OUTER JOIN` queries for dataset splits, annotation tasks, and pipeline runs, plus lock-free `dHash` dataset freezing outside DB write transactions.
- **`[REQ-010-08]`:** Reversible Alembic migration `0004` adding `training_jobs.allow_tensor_core_amp` and composite indexes `ix_dataset_splits_dataset_type` & `ix_pipeline_runs_cam_started`.
- **`[REQ-010-09]`:** `@app.after_request` HTTP security headers (`CSP`, `nosniff`, `DENY`, `Referrer-Policy`), chunk-streamed CVAT ZIP uploads, and zero decrypted `DATABASE_URL` in CLI argv.
- **`[REQ-010-10]`:** Workspace documentation link hygiene (`trellis_doctor` `HEALTHY`), `ADR-0004`, and 100% passing unit + integration test suite.

### 3. Security, Privacy & AI-Boundary Check
- [x] **No Tier 3 Violations:** Zero production secrets, customer PII/PANs, production DB execution, or weakened/skipped tests.

### 4. Traceability Matrix
| Requirement ID | Verification Suite |
| :--- | :--- |
| `[REQ-010-01]`, `[REQ-010-03]`, `[REQ-010-10]` | `tests/unit/test_flask_config_and_factory.py` |
| `[REQ-010-02]`, `[REQ-010-04]`, `[REQ-010-05]`, `[REQ-010-06]`, `[REQ-010-09]` | `tests/integration/test_flask_clean_architecture.py` |
| `[REQ-010-07]`, `[REQ-010-08]` | `tests/integration/test_db_query_and_migration_0004.py` |

---

## Part B: Extended Architecture & Operations

### 5. Context & Architecture Background
- Evolves `src/video_analytics/dashboard/` per [ADR 0004](../adr/0004-idiomatic-flask-domain-blueprints-and-service-composition.md) while keeping `ADR-0001`..`ADR-0003` intact.

### 6. Edge Cases & Concurrency
- Background daemon threads (`cva-stream-worker`, `cva-train-worker`) use isolated `session_scope(session_factory)` connections; HTTP request threads reuse `g.db_session` torn down via `@app.teardown_appcontext`.

### 7. Performance SLA & Complexity
- Steady concurrency `53.8 VUs` (`80.6 VUs` peak at `25 TPS`), `0` SQL queries on `/static/*`, $O(1)$ grouped SQL queries per view, and `< 20 ms` DB write-lock hold during dataset freeze.

### 8. Design Notes & Alternatives Rejected
- Pure SQLAlchemy 2.0 + custom `ServiceContainer` chosen over `Flask-SQLAlchemy` so CLI pipelines (`scripts/run_pipeline.py`, `scripts/evaluate.py`) remain decoupled from Flask globals.

### 9. Rollout, Migration & Rollback
- Apply `alembic upgrade head` (`0004`); revertible via `alembic downgrade 0003`.

### 10. Human Sign-Off
- [x] Approved by `MayD` on `2026-12-04`
