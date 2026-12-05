# ADR 0004: Adopt Idiomatic Flask 3.x Domain Blueprints and Typed `ServiceContainer` Composition

- **Status:** Accepted
- **Date:** 2026-12-04
- **Author:** May D `<maydmoeko@gmail.com>`
- **Relates To:** `SPEC-010` (`[REQ-010-01]`..`[REQ-010-10]`), `ADR-0001`, `ADR-0002`, `ADR-0003`

## Context
Across milestones `SPEC-001` through `SPEC-005`, the Flask web layer in `src/video_analytics/dashboard/` accumulated structural debt that diverged from standard Flask 3.x patterns:
1. **Horizontal Mega-Blueprints:** All 19 HTML routes lived in a single `routes/views.py` (`397 LOC`) and all 36 REST/MJPEG endpoints lived in `routes/api.py` (`837 LOC`), forcing edits across multiple unrelated domains for every feature change.
2. **10-Mixin Inheritance God Class & `sys.path` Mutation:** `DashboardRuntime` inherited from 10 untyped `*Mixin` classes simultaneously and inserted `scripts/` into `sys.path` at runtime to import `seed_db`, `run_pipeline`, and `train`.
3. **Request & Database Hygiene Gaps:** `before_request` queried `users JOIN roles` on every `/static/*` asset, page handlers opened up to 5 separate DB sessions per render, `DatasetSplit` counts scanned full tables in Python, and `ck_training_jobs_amp_false` blocked `precision="auto"` on Tensor-Core GPUs (`CC >= 7.0`).

## Decision
1. **Standard Flask 3.x Application Package Structure:**
   - `dashboard/config.py`: `BaseConfig`, `DevelopmentConfig`, `TestingConfig`, and `ProductionConfig` (`SESSION_COOKIE_NAME="cva_session"`, `PERMANENT_SESSION_LIFETIME=8h`, opt-in `TRUSTED_PROXY_COUNT` `ProxyFix`).
   - `dashboard/extensions.py`: Binds `ServiceContainer`, per-app `BoundedAuthThrottle`, `@app.teardown_appcontext` request-scoped `g.db_session` cleanup, `/static/*` DB bypass, and `@app.after_request` HTTP security headers (`CSP`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`).
   - `dashboard/errors.py` & `dashboard/schemas.py`: Unified content-negotiated JSON (`/api/*`) and themed HTML (`templates/errors/*.html`) error handlers with path sanitization and typed JSON/query parsers.
   - `dashboard/cli.py` & `dashboard/wsgi.py`: Dedicated Flask CLI commands (`create-user`, `db-init`, `seed`, `health`) and cross-platform Waitress/Gunicorn WSGI entrypoint.
2. **Seven Vertical Domain Blueprints (`dashboard/blueprints/`):**
   - Split routes cohesively by sidebar/RBAC domain: `auth`, `monitor`, `data_studio`, `models_ml`, `pipeline`, `experiments`, and `admin`, with an $O(1)$ `url_build_error_handlers` bridge preserving legacy `views.*` / `api.*` `url_for()` lookups.
3. **Explicit Typed `ServiceContainer` Composition & Promoted Core Modules:**
   - Replace 10-way mixin inheritance with standalone typed domain services wired as an acyclic graph inside `ServiceContainer` (`dashboard/services/container.py`), retaining `DashboardRuntime` as a 2-MRO compatibility facade.
   - Promote shared helpers from `scripts/` into `video_analytics.storage.seeding`, `video_analytics.capture.timestamps`, and `video_analytics.training` (eliminating runtime `sys.path` mutation).
4. **Database & Hardware Precision Alignment (`Alembic 0004`):**
   - Enable SQLite `WAL` + `busy_timeout=5000` and bounded PostgreSQL connection pooling; add `training_jobs.allow_tensor_core_amp` so Pascal GP104 strictly enforces `FP32` while Tensor-Core GPUs (`CC >= 7.0`) support `precision="auto"`/`"amp"`.

## Consequences
- New developers can navigate any feature vertically (`blueprints/<domain>.py` -> `services/<domain>_service.py` -> `storage/repository.py`) with full static type-checking and IDE autocomplete.
- Static asset requests execute zero SQL queries, dataset/task/run listings use single SQL `GROUP BY`/`OUTER JOIN` queries, and all 111 pre-existing tests remain 100% green without modification.
