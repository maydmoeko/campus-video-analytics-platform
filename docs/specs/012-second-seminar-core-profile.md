# SPEC-012 — Second Seminar Core Profile & Docker-Free Browser ML Workflow (`feat/second-seminar-core`)

- **Spec ID:** `SPEC-012`
- **Author:** Ma May D Moe Ko (`M.C.Sc-BIS_52`, Batch 29, University of Computer Studies, Yangon)
- **Task Class:** `Class L`
- **Status:** `APPROVED`
- **Approved By:** Ma May D Moe Ko (`2026-12-05`)

---

## 1. Problem, Goal & Non-Goals

- **Problem Statement:** The full platform dashboard exposes `18` sidebar items across `6` groups—including duplicate monitor/pipeline views, enterprise RBAC user/health screens, Docker CVAT task export/import bridges, and CLI command instructions—while clicking `Auto-Label (COCO)` in `/annotate` only returns transient RAM JSON without persisting YOLO `.txt` label files unless routed through a local Docker CVAT container.
- **Goal:** Provide a dedicated Second Seminar execution profile (`UI_PROFILE = "seminar2"`, enabled by default on `DevelopmentConfig` and `ProductionConfig` in `feat/second-seminar-core`) that presents strictly the **8 essential menus across 3 groups** mapped to UCSY First Seminar Objectives `1–7`, operable **100% inside the browser with zero Docker and zero CLI dependencies**, while keeping `TestingConfig.UI_PROFILE = "full"` by default so all `138` existing automated `pytest` tests pass unmodified.
- **Non-Goals:**
  - Deleting or weakening any existing `pytest` test suites (`Tier 3` Test Integrity rule).
  - Running Docker containers (`Dockerfile.server`, `docker-compose.yml`, local CVAT `127.0.0.1:8080`) for Second Seminar workflows.
  - Requiring terminal CLI subcommands (`cva` / `scripts/*.py`) for Second Seminar dataset, training, or evaluation tasks.

---

## 2. Numbered Requirements (`[REQ-012-01]` .. `[REQ-012-06]`)

| Req ID | Requirement | Verification |
| :--- | :--- | :--- |
| `[REQ-012-01]` | Configure `UI_PROFILE = "seminar2"` as default in `DevelopmentConfig` and `ProductionConfig` (overridable via `CVA_UI_PROFILE=seminar2\|full`, failing closed on unknown values), while retaining `TestingConfig.UI_PROFILE = "full"` unless overridden. | `tests/integration/test_seminar2_core_profile.py` |
| `[REQ-012-02]` | Under `UI_PROFILE = "seminar2"`, prune `#cvaSidebar` from `18` menus (`6` groups) to `8` essential menus across `3` groups: `Monitor` (`Live Monitor` `/`, `Crossing Events` `/monitor/events`, `Traffic Reports` `/reports`), `Dataset & Models` (`Frames & Auto-Label` `/annotate`, `Datasets` `/dataset`, `Model Training` `/models/training`, `Evaluation & Metrics` `/models/evaluation`), and `Configuration` (`Gate & Model Config` `/settings`). | `tests/integration/test_seminar2_core_profile.py` |
| `[REQ-012-03]` | Under `UI_PROFILE = "seminar2"`, omit all Docker CVAT panels (`Open Local CVAT`, `cvatCreateTaskForm`, `CVAT Bridge`), CLI snippets (`cva dataset augment-weather`), and header links pointing to hidden menus (`Vault`, `Registry`, `Experiments`), while preserving WCAG single-`<h1>` and accessible form labels on all `8` core pages. | `tests/integration/test_seminar2_core_profile.py` |
| `[REQ-012-04]` | Support `persist=True` on `POST /api/annotate/auto-label` (automatically sent by `annotator.js` when `ui_profile == "seminar2"`) so `FP32` COCO YOLOv8 auto-labeling writes validated `Campus6` `.txt` files directly to `data/datasets/campus6/labels/`, enabling immediate box preview, `Build Splits`, and `Freeze Dataset` without Docker CVAT. | `tests/integration/test_seminar2_core_profile.py` |
| `[REQ-012-05]` | Provide a task-free, Docker-free `POST /api/annotate/import-yolo-zip` endpoint (`Admin`-only, CSRF-protected) streaming `256 KB` chunks to disk and validating uploaded YOLO `.txt`/`.zip` archives through the 4 Zip-Slip and geometry gates directly into `data/datasets/campus6/labels/`. | `tests/integration/test_seminar2_core_profile.py` |
| `[REQ-012-06]` | Render one-click `CSV` (`/api/experiments/export.csv`) and `LaTeX (.tex)` (`/api/experiments/export.tex`) benchmark export actions directly inside `/models/evaluation` header in `seminar2` mode so all Objective 7 metrics and thesis exports live on a single page. | `tests/integration/test_seminar2_core_profile.py` |
