# Documentation Hub (`docs/index.md`)

Structured per the **Diátaxis** documentation framework for rapid onboarding, daily operation, and thesis reproducibility.

---

## 1. Tutorials & Quickstart
- **[Repository Quickstart](../README.md#quickstart)** — Install base dependencies, configure `.env`, run Alembic migrations, seed RBAC/camera defaults, and launch the dashboard on port `5050`.

## 2. How-To Guides (`docs/how-to/`)
- **[Local Setup, Secrets & Unified `cva` CLI](how-to/local-setup-and-cli.md)** — Install core vs. `[ml,cvat]` extras, encrypt `.env` secrets with `ENC(v1$...)`, and execute `cva` subcommands.
- **[Dataset Curation, CPU CVAT Bridge & Model Training](how-to/dataset-cvat-and-training.md)** — Register sessions, sample frames, export/import CVAT YOLO bundles, freeze leakage-free datasets, train YOLOv8, and run 4-Gate certification.

## 3. Technical Reference (`docs/reference/`)
- **[Unified `cva` CLI & HTTP API Reference](reference/cli-and-api.md)** — Subcommands, Flask operational commands, and 7-blueprint REST/MJPEG endpoints (including `/healthz`).
- **[Database Schema & Mermaid ERD](reference/database-erd.md)** — Full 4-Domain, 21-Table entity-relationship diagram (`erDiagram`), `v_count_validations` view, and Alembic `0001`–`0006` index catalog.
- **[Configuration & Runtime Overrides](reference/configuration.md)** — `configs/*.yaml` contracts, `data/runtime/lifecycle.override.yaml` overlay rules, and `.env` variables.
- **Canonical PostgreSQL DDL Snapshots:**
  - [docs/schema_seminar2.sql](schema_seminar2.sql) — Seminar-2 Domain 1 operational subset.
  - [docs/schema_full_erd.sql](schema_full_erd.sql) — Complete 4-Domain 21-Table PostgreSQL 13+ DDL (`0001`–`0006`).

## 4. Explanation, ADRs & Specifications
- **[System Architecture](../ARCHITECTURE.md)** — Edge/server split, 6-class taxonomy, `E1`–`E4` experimental matrix, and clean modular monolith boundaries.
- **Architecture Decision Records (`docs/adr/`):**
  - [ADR 0001: Split Edge and Server Repositories](adr/0001-split-edge-and-server-repos.md)
  - [ADR 0002: Track Class Majority Vote & Counting Schema Invariants](adr/0002-track-class-and-counting-schema-invariants.md)
  - [ADR 0003: CPU-Only Local CVAT Stack & In-Browser Canvas Retirement](adr/0003-cpu-cvat-and-canvas-retirement.md)
  - [ADR 0004: Idiomatic Flask 3.x Domain Blueprints & `ServiceContainer`](adr/0004-idiomatic-flask-domain-blueprints-and-service-composition.md)
  - [ADR 0005: Domain-First Clean Modular Monolith, Unified `cva` CLI & Runtime Overrides](adr/0005-domain-first-clean-architecture-and-unified-cli.md)
  - [ADR 0006: Admin-Only Dashboard Access](adr/0006-admin-only-dashboard-access.md)
- **Approved Specifications (`docs/specs/`):**
  - [SPEC-001](specs/001-second-seminar-platform.md) · [SPEC-002](specs/002-dataset-studio-and-minimalist-ui.md) · [SPEC-003](specs/003-cctv-lifecycle-annotation-training-testing.md) · [SPEC-004](specs/004-data-vault-multisource-and-icon-ui.md) · [SPEC-005](specs/005-ml-lifecycle-and-cvat-integration.md) · [SPEC-010](specs/010-flask-clean-architecture.md) · [SPEC-011](specs/011-clean-architecture-and-dx.md) · [SPEC-012](specs/012-second-seminar-core-profile.md) · [SPEC-013](specs/013-env-dataset-paths-and-config-alignment.md) · [SPEC-014](specs/014-freeze-verify-and-label-provenance.md) · [SPEC-015](specs/015-live-monitor-annotate-explorer-and-counting-line.md) · [SPEC-016](specs/016-m1-multiclip-review-freeze.md) · [SPEC-017](specs/017-ux-design-thinking-and-m1-workflow.md) · [SPEC-018](specs/018-icca-eval-pipeline-and-test-repair.md) · [SPEC-018.1](specs/018-1-eval-scientific-correctness-and-runner-hardening.md)

## 5. Operations Runbooks (`docs/runbooks/`)
- **[Deployment, Migrations & Incident Runbook](runbooks/deployment-and-operations.md)** — Production Waitress/Docker startup, `/healthz` readiness checks, Alembic migration procedures, orphaned training lock recovery, and Admin account lockout resets.
