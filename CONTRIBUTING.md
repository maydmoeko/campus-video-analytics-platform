# Contributing Guide (`CONTRIBUTING.md`)

Thank you for contributing to `campus-video-analytics-platform`. Follow these workflow conventions to keep the codebase clean, reproducible, and verifiable.

## 1. Environment Setup

```bash
# Base CPU / Web / DB environment (fast clean-clone install, zero --no-deps flags)
make install

# Optional GPU training, MOT metrics & CVAT SDK extras
make install-ml

# Create PostgreSQL DB, upgrade Alembic to head (0005), and seed baseline rows
make db-setup
```

## 2. Branching & Conventional Commits

1. Create a semantic topic branch from `master`:
   - `feat/<short-kebab>`, `fix/<short-kebab>`, `refactor/<short-kebab>`, `sec/<short-kebab>`, `docs/<short-kebab>`.
2. Format commit headers per Conventional Commits (`<= 72` characters, lowercase imperative, no trailing period):
   - Allowed types: `feat`, `fix`, `sec`, `audit`, `refactor`, `perf`, `build`, `ci`, `test`, `docs`, `style`, `chore`.
   - Do **not** include AI tool attribution or co-author trailers in commit messages.

## 3. Spec-Driven & Test-First Workflow

1. Non-trivial features or schema changes require an approved specification (`docs/specs/NNN-<slug>.md`) with numbered `[REQ-NNN-XX]` acceptance criteria.
2. Write failing automated tests first (`Red`) in `tests/unit/` or `tests/integration/` using synthetic fixtures from `tests/conftest.py`, then implement production code to reach `Green`.
3. Never delete, skip, or weaken existing tests to pass CI.

## 4. Architectural Guardrails

- **SQL Boundary:** Place all SQLAlchemy `select` / `delete` / `update` / `insert` / `func` / `text` queries inside `src/video_analytics/storage/repositories/`. Verified automatically by `tests/unit/test_clean_architecture_and_cli.py`.
- **Database Migrations:** Author reversible `upgrade()` and `downgrade()` steps under `migrations/versions/`, verify a full `upgrade head -> downgrade -> upgrade head` cycle, and sync [docs/reference/database-erd.md](docs/reference/database-erd.md) and [docs/schema_full_erd.sql](docs/schema_full_erd.sql).
- **Pre-Push Verification:** Run `make check` (`compileall` + full `pytest` suite) and confirm zero untracked runtime mutations in `configs/`.
