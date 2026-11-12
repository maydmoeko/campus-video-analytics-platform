# Specification (`pb-spec`): Dataset Curation Studio, 6-Point Health Profiler & Bright-White Minimalist Dashboard UI

- **Spec ID:** `SPEC-002`
- **Title:** `Roboflow YOLOv8 Export Remapper, 6-Point Dataset Health Profiler, and Bright-White Minimalist Sidebar UI Redesign`
- **Author:** `HTA` (Ma May D Moe Ko, `M.C.Sc-BIS_52`)
- **Date:** `2026-11-12`
- **Task Cost Class ([docs/standards/quota-efficiency.md](file:///D:/hta/M.C.Sc_Repo/trellis/docs/standards/quota-efficiency.md)):** `Class L: Full Spec` (Cross-module Dataset Curation + Full Dashboard App-Shell & Palette Redesign)
- **AI Boundary Tier ([docs/standards/ai-boundary.md](file:///D:/hta/M.C.Sc_Repo/trellis/docs/standards/ai-boundary.md)):** `Tier 2: Human Approval Required`
- **Status:** `DRAFT — READY FOR HTA APPROVAL`

> [!IMPORTANT]
> **Dual-Tier Spec Rule (`F12` / `/pb-spec`):**
> Because `SPEC-002` spans both the Dataset Curation/Health-Profiling subsystem (`dataset/`, `scripts/prepare_dataset.py`, `data/README.md`) and a full UI/UX App-Shell & Colour Palette redesign (`dashboard/templates/`, `static/css/theme.css`, `static/js/dashboard.js`, `/dataset` routes), this Full 10-Section Specification defines all requirements (`[REQ-CVA-12]`–`[REQ-CVA-15]`), complexity budgets (`[REQ-PERF-01]`), and test traceability prior to coding.

---

## Part A: Core Micro-Spec

### 1. Problem & Goal (and Non-Goals)

- **Problem Statement:**
  1. **Dataset Export & Health Profiling Gaps:** When exporting annotated frames from cloud/local tools (e.g., Roboflow YOLOv8 format), exported `data.yaml` files frequently reorder classes alphabetically (`0: bicycle, 1: bus...`), append `.rf.<hash>` suffixes to filenames, and risk random split assignment unless re-grouped by recording session/batch. In addition, the repository lacks an automated **6-Point Dataset Analytics / Health Profiler** (class imbalance, empty-label frames, box size distribution, per-session counts, cross-split near-duplicate `dHash` check, and out-of-bounds/tiny box audit) and a structured **Frozen Version Registry** in `data/README.md`.
  2. **UI/UX Readability & Aesthetic Direction:** The initial Phase 4 dashboard used a top navbar and defaulted to Dark-SOC mode (`#0b1120`). `HTA` requires a **clean, clear, minimalist Bright-White primary experience** (`#ffffff` workspace cards over a soft `#f3f5f8` sidebar shell, soft pastel semantic accents, `/` quick-filter vertical sidebar, breadcrumb context bar, calm editorial typography that attracts the reader to explore further) while retaining dual Light/Dark mode support.

- **Goals:**
  1. Implement `video_analytics.dataset.curation` + `prepare_dataset.py {ingest-export, profile}` to remap exported YOLOv8 labels to `{0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}`, strip `.rf.<hash>` suffixes, enforce session-batch leakage-free splits, and generate 6-point JSON + Markdown dataset health profiles.
  2. Document the **8-Menu Reference Workflow**, **Three Cautions**, and **Frozen Dataset Version Registry** in `data/README.md`.
  3. Redesign the Flask Dashboard into a **Bright-White Minimalist Sidebar App Shell** (defaulting to `data-bs-theme="light"`, with smooth Dark Mode toggle preserved) and add an interactive **Dataset Studio (`/dataset` + `/api/dataset/profile`)** view showcasing the 8-menu workflow, 6-point health check cards, and frozen version registry.

- **Non-Goals:**
  - Paid/authenticated cloud API polling or storing external Roboflow API keys in `.env` (offline filesystem export ingestion keeps zero secret/credential risk).
  - Replacing server-rendered `Flask + Jinja2 + Bootstrap 5 + Chart.js` with a Node/React build toolchain.

---

### 2. Numbered Requirements & Testable Acceptance Criteria (`Given / When / Then`)

- **`[REQ-CVA-12]` (YOLOv8 Export Ingestion, COCO-Aligned Class Remap & Session-Batch Split Guard):**
  - **Given** a downloaded YOLOv8 export folder (`data.yaml` + `{train,valid,test}/{images,labels}/`) with arbitrary class indices and `.rf.<hash>` filenames,
  - **When** `ingest_yolo_export(...)` or `python scripts/prepare_dataset.py ingest-export` executes,
  - **Then** it maps every source class name to Campus6 `{0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: truck}` (raising `ValueError` on unknown classes), rewrites `.txt` class IDs, normalizes `.rf.<hash>` stems back to canonical provenance names (`gateA_<YYYYMMDD>_<clip>_f<frame:06d>.jpg`), and regenerates leakage-free `splits/{train,val,test}.txt` with `web_*` restricted strictly to `train`.

- **`[REQ-CVA-13]` (Single-Pass 6-Point Dataset Health Check & `dHash` Leakage Profiler):**
  - **Given** `data/datasets/campus6/{images,labels,splits}`,
  - **When** `profile_dataset(...)` or `python scripts/prepare_dataset.py profile` runs,
  - **Then** it outputs JSON and Markdown reports covering: (1) class counts, `%` share, `imbalance_ratio`, and rare-class flags (`< 5%`), (2) empty-label frame counts per split, (3) COCO $640\times640$ box size buckets (`small < 32^2`, `medium 32^2..96^2`, `large >= 96^2`), (4) per-session/batch image & box totals, (5) cross-split group collisions + 64-bit grayscale `dHash` near-duplicate pairs (Hamming distance $\le 4$), and (6) out-of-bounds or tiny/malformed box annotations.

- **`[REQ-CVA-14]` (Reproducibility Registry & 8-Menu Protocol in `data/README.md`):**
  - **Given** `data/README.md` and `record_version_in_readme(...)`,
  - **When** a dataset export is ingested or documented with `--project-name` and `--dataset-version`,
  - **Then** `data/README.md` documents the 8-Menu Reference Table, Three Cautions, 6-Point Health Check CLI commands, and updates the **Frozen Dataset Version Registry** table idempotently without duplicating existing `(project_name, version)` rows.

- **`[REQ-CVA-15]` (Bright-White Minimalist Sidebar UI/UX, Content-Only Scroll Shell & Interactive `/dataset` Studio View):**
  - **Given** the Flask Web Dashboard (`src/video_analytics/dashboard/`),
  - **When** an authenticated user (`Viewer`, `Operator`, or `Admin`) opens `/`, `/dataset`, `/reports`, `/training`, `/settings`, or `/login`,
  - **Then** pages default to **Bright-White Light Mode (`data-bs-theme="light"`)** with a viewport-locked app shell (`body.cva-app-body` `height: 100dvh; overflow: hidden`) so the top breadcrumb bar (`.cva-topbar`) and left sidebar (`#cvaSidebar`) never scroll with the page and **only the elevated `#ffffff` content area (`#cvaWorkspace`, `overflow-y: auto`) scrolls**, complete with `/` quick-filter search, soft pastel KPI/chart accents (sky blue, mint emerald, warm peach, lavender), working `#themeToggleBtn` Light/Dark switch, and `GET /dataset` + `GET /api/dataset/profile` (`200 OK`, `401`/`302` when unauthenticated).

---

### 3. Security, Privacy & AI-Boundary Check ([ai-boundary.md](file:///D:/hta/M.C.Sc_Repo/trellis/docs/standards/ai-boundary.md))

- [x] **No Tier 3 Violations:** Zero cloud API keys, zero `.env` or `note.txt` reads, zero weakening of existing `41` tests, and path-traversal guards enforcing that ingested/profiled paths stay inside the target directory.
- **Tier 2 Human Review Areas Touched:**
  - `Feature / business logic` (`dataset/curation.py` class remapping & 6-point health check)
  - `API contract & Web routes` (`GET /dataset`, `GET /api/dataset/profile`)
  - `UI/UX layout & design system` (`theme.css`, `base.html` sidebar shell, soft pastel palette)

---

### 4. Traceability & Test Plan ([testing-standard.md](file:///D:/hta/M.C.Sc_Repo/trellis/docs/standards/testing-standard.md))

| Requirement ID | Test Level | Target Test File & Test Name |
| :--- | :--- | :--- |
| `[REQ-CVA-12]` | `Unit` | `tests/unit/test_dataset_curation_and_profile.py :: TestDatasetCurationAndProfile::test_req_cva_12_ingest_export_remaps_classes_strips_rf_hash_and_guards_splits` |
| `[REQ-CVA-13]` | `Unit` | `tests/unit/test_dataset_curation_and_profile.py :: TestDatasetCurationAndProfile::test_req_cva_13_six_point_profile_detects_imbalance_empty_sizes_duplicates_and_bad_boxes` |
| `[REQ-CVA-14]` / `[REQ-PERF-01]` | `Unit / Perf` | `tests/unit/test_dataset_curation_and_profile.py :: TestDatasetCurationAndProfile::test_req_cva_14_and_perf_01_readme_registry_and_3000_frame_profile_sla` |
| `[REQ-CVA-15]` | `Integration / Contract` | `tests/integration/test_dashboard_app.py :: TestDashboardRBACAndStreaming::test_req_cva_15_bright_white_sidebar_shell_and_dataset_studio_routes` |

---

## Part B: Extended Sections (Class L)

### 5. Context & Architecture Background

- **Dataset Flow:** `MP4 Clips -> prepare_dataset.py extract -> Cloud/Local Annotation (1 Batch per Session, Fixed Classes, Day/Night/Crowded Tags) -> Freeze Version (Resize 640) -> YOLOv8 Export -> prepare_dataset.py ingest-export (Remap + Clean Stems + Session Splits) -> prepare_dataset.py profile (profile_report.json + profile_report.md) -> Dashboard /dataset & GTX 1080 FP32 train.py`.
- **UI Design Language (Inspired by NeoDB / Clean SaaS Operations Centers):**
  - **Canvas & Surfaces:** `#f3f5f8` app shell rail + `#ffffff` elevated workspace container (`18px` radius, `1px solid #e6eaf0`) + `#f8fafc` subtle workflow cards.
  - **Soft Semantic Accents:** Mint `#10b981` (`#ecfdf5` tint), Sky `#3b82f6` (`#eff6ff` tint), Peach `#f97316` (`#fff7ed` tint), Lavender `#8b5cf6` (`#f5f3ff` tint).

---

### 6. Edge Cases, Concurrency & Failure Modes

- **Roboflow Filename Mangling:** Handles both `<stem>_jpg.rf.<hex>.jpg` and `<stem>.rf.<hex>.jpg`, restoring `<stem>.jpg` and colliding safely if duplicate stems exist in the same batch.
- **Missing `images/` on Git-Only Clones:** Because `data/datasets/campus6/images/` is gitignored while `splits/*.txt` and `data.yaml` (and optional `profile_report.json`) are tracked, `/dataset` and `/api/dataset/profile` gracefully serve cached `profile_report.json` or live manifest metadata without failing when raw JPEGs are absent!
- **Path Traversal Protection:** `ingest_yolo_export` rejects symlink escapes or `..` segments in exported filenames.

---

### 7. Performance SLA & Complexity Constraints ([performance-sla.md](file:///D:/hta/M.C.Sc_Repo/trellis/docs/standards/performance-sla.md))

- **CLI Profiling Workload ($N = 3{,}000 \rightarrow 10{,}000$ images, $\sim 30{,}000$ boxes):**
  - **SLA Target:** `p95 < 3.0 s` for `3,000` labels + `uint64` `dHash` cross-split check; Peak Heap `< 128 MB`.
  - **I/O & Algorithmic Complexity:** Single-pass $\mathcal{O}(N + B)$ label scan (`1` file open per `.txt`) + streaming $1/8$-scale grayscale read (`cv2.IMREAD_REDUCED_GRAYSCALE_8`, $\mathcal{O}(1)$ frame buffer) + vectorized NumPy `uint64` XOR popcount (`< 15 ms` for $1{,}920 \times 1{,}080$ cross-split pairs, `24 KB` hash array).
- **Web Dashboard `/dataset` & `/api/dataset/profile` SLA:**
  - **Target (`VUs = 1..5`, `TPS <= 2 req/s`):** `p95 < 15 ms` HTTP response by reading pre-generated `data/datasets/campus6/profile_report.json` (or lightweight split manifest counts) in $\mathcal{O}(1)$ file reads—never rescanning `3,000` JPEGs on an HTTP request thread!

---

### 8. Design Notes & Alternatives Considered

- **Chosen Direct Approach:** Offline `ingest-export` + single-pass `profile` writing `profile_report.json` & `profile_report.md`, paired with a pure CSS-token + semantic HTML sidebar layout (`theme.css`) defaulting to Bright-White Light Mode.
- **Alternatives Rejected:**
  1. *Pairwise full-image SSIM/MSE duplicate check:* $\mathcal{O}(N^2 \cdot W \cdot H)$ CPU and `8.3 GB` RAM — rejected.
  2. *Live 3,000-file filesystem scan inside `GET /dataset`:* Would add `1–3 s` latency per page load — rejected in favor of reading `profile_report.json` (`< 2 ms`) with a CLI refresh workflow.

---

### 9. Rollout, Migration & Rollback Plan

- **Zero DB Migration Required:** Uses existing migrated 18-table PostgreSQL/SQLite schema (`0002 head`).
- **Backward Compatibility:** All Phase 1–4 CLI flags, REST contracts (`/api/stats`, `/video_feed`, `/api/reports/export.csv`, `/api/settings`, `/api/train`), and DOM IDs tested by `pytest` remain intact.
- **Rollback:** Clean single-commit `git revert` restores Phase 4 UI without affecting database tables or raw media.

---

### 10. Open Questions & Human Sign-Off

- **Human Approval:**
  - [ ] Approved by `HTA` on `2026-11-12`

