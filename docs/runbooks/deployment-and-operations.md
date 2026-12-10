# Runbook: Production Deployment, Migrations & Incident Recovery

## 1. Production WSGI & Docker Startup (`Port 5050`)

`video_analytics.dashboard.wsgi` defaults `CVA_ENV=production` on port `5050` (and `cva serve --prod` forces `CVA_ENV=production`), failing closed on unrecognized `CVA_ENV` values, missing/`CHANGE_ME*` `FLASK_SECRET_KEY`, or missing `waitress` when `ENV_NAME == "production"` (never silently falling back to Werkzeug's dev server in production).

```bash
# 1. Verify database migration head (0006)
make db-status

# 2. Apply pending migrations and launch single-process 8-thread Waitress WSGI
export FLASK_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
make prod
```

> **Single-GPU Worker Rule:** Always run **1 process** (`--workers 1 --threads 8` if using Gunicorn) so in-memory `PipelineOrchestrator` MJPEG frames and the single-GPU `training_lock` remain coherent within one address space.

### Readiness Probe (`/healthz`)
- Probe `http://127.0.0.1:5050/healthz`:
  - `200 OK` `{"status": "ok", "db": "ok"}` when SQLAlchemy `SELECT 1` succeeds.
  - `503 Service Unavailable` `{"status": "degraded", "db": "unavailable"}` if PostgreSQL/SQLite is unreachable.

---

## 2. Database Migration Rollout & Rollback (`Alembic 0006`)

### Forward Upgrade
```bash
.venv/bin/alembic upgrade head
.venv/bin/alembic current   # Expected: 0006 (head)
```

Migration `0006` leaves only the Admin role. It disables existing accounts
assigned to removed roles, reassigns their rows to Admin, and deletes those role
rows. Review the affected accounts and explicitly provision/re-enable only the
ones that should retain access after the migration.

### Zero-Lock Online Index Option (Multi-Million-Row Production Tables)
Migration `0005` adds 17 B-tree foreign-key indexes. On large live PostgreSQL tables (>10M rows), operators may pre-create indexes with `CREATE INDEX CONCURRENTLY IF NOT EXISTS ...` under `SET lock_timeout = '2s'` before stamping `0005`.

### Matched Rollback (`0005 -> 0004`)
```bash
.venv/bin/alembic downgrade 0004
```
Index-only rollback drops the 17 foreign-key indexes with **zero data loss**.

Migration `0006` can be downgraded with `.venv/bin/alembic downgrade 0005`,
which restores the legacy role definitions but not users' former assignments.
Accounts deactivated by `0006` remain inactive and assigned to Admin.

---

## 3. Incident Recovery Procedures

### A. Orphaned GPU Training Job or Stale `.gpu_train.lock`
- On application boot, `ServiceContainer` automatically invokes `TrainingService.recover_orphaned_training_jobs()`, marking any `running` `TrainingJob` whose OS PID is no longer alive as `failed`.
- `acquire_gpu_training_lock()` inspects `models/training/.gpu_train.lock` and automatically reclaims stale lock files belonging to dead PIDs.

### B. Locked User Account (`HTTP 429 Too Many Requests`)
- **Via UI:** Sign in as another `Admin` -> **Admin -> Users** (`/admin/users`) -> click **Unlock**.
- **Via CLI:** Re-provision or reset credentials cleanly:
  ```bash
  flask --app video_analytics.dashboard.app create-user --username <user> --email <email> --role Admin
  ```

### C. Resetting Bad UI Lifecycle Overrides
- UI edits write exclusively to `data/runtime/lifecycle.override.yaml`. Delete that file and restart the server to revert immediately to tracked `configs/lifecycle.yaml`:
  ```bash
  rm -f data/runtime/lifecycle.override.yaml
  ```
