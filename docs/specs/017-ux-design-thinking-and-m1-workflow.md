# SPEC-017: Design Thinking UI/UX, M1 Workflow, 1+N Live Matrix, Accessibility & Resilience Overhaul

- **Spec ID:** `SPEC-017`
- **Author:** `MayD` (`git config user.name`)
- **Date:** `2026-12-14`
- **Branch:** `feat/ux-design-thinking-spec-017` (cut from `feat/second-seminar-core`)
- **Task Class:** `Class L` (`Tier 2` Human Approved)
- **Status:** `APPROVED`

## 1. Problem, Goal & Non-Goals

A Design Thinking (IDEO DVFR + NN/g Empathize/Define/Ideate/Prototype) and Trellis (`/pb-sec-review`, `/pb-enhance`, `/pb-spec`) audit of the 22-template Flask dashboard uncovered:
- P0 runtime crash in Training epoch curves (`chartColors` scoped inside `initReportsCharts()`), missing `list` icon, flickering 3s log polling, multiple `<option selected>` frozen datasets, and forced `window.location.reload()`.
- Severe M1 curation blind spots: frame `split` (`train`/`val`/`test`/`buffer`) and provenance (`auto`/`bulk_accepted`/`human`) hidden in Annotator queue, missing Count-Event CSV import UI for `POST /api/annotate/count-events/import`, post-draw class-reassignment bug, silent unsaved-edit loss, missing Undo/Redo & zoom/pan, and opaque `thesis_eval_ready` / lighting / split diagnostics on `/dataset`.
- Fixed `1+7` Live Monitor slot limit instead of dynamic `1+N` matrix driven by configured RTSP cameras and user-bound video records.
- WCAG 2.1 AA failures (light/dark contrast `3.35:1`–`4.36:1`, missing `:focus-visible` rings, `<44px` touch targets, WAI-ARIA Tabs/Tree gaps, mobile drawer overlap), zero destructive confirmations, silent `401`/offline polling failures, missing on-premise privacy notice, and repeated `O(V*F)` `verify_dataset_manifest()` calls on `GET /dataset`.

**Non-Goals:** SPA rewrite, new external CDNs, YOLOv8/ByteTrack inference math changes, new Alembic migrations, or relaxing ADR-0006 Admin-only RBAC.

## 2. Requirements (`[REQ-017-01]` – `[REQ-017-13]`)

- **`[REQ-017-01]`** Training Studio stability: hoist `chartColors()` to shared module scope, add `list` icon in `_icons.html`, emit single `selected` on latest frozen dataset, non-flickering log polling with error backoff, and non-reloading job completion status updates.
- **`[REQ-017-02]`** Annotator split & provenance queue: display `split` (`train`/`val`/`test`/`buffer`) and provenance (`human`/`bulk_accepted`/`auto`) badges per frame and add filter chips (`Needs Review`, `Val/Test`, `Auto`, `Bulk Accepted`).
- **`[REQ-017-03]`** Count-Event CSV Import UI: add collapsible import form in `annotate.html` with clip selector (human filename + `clip_id`), CSV schema hint (`clip_id,t_sec,line_id,class,direction`), CSRF-protected upload to `/api/annotate/count-events/import`, inline 400 atomic rejection feedback, and per-clip class/direction counts.
- **`[REQ-017-04]`** Annotator canvas ergonomics & data-loss guards: fix post-draw `selectedBoxIdx` class reassignment, add Undo/Redo (`Ctrl/Cmd+Z`, `Ctrl/Cmd+Shift+Z`), zoom/pan controls, dynamic resize/move cursors, unsaved-edit switch confirmation + `beforeunload`, and image-load staleness check + `onerror` retry.
- **`[REQ-017-05]`** Dataset Studio M1 readiness & coverage cockpit: render `thesis_eval_ready` pre-flight blocker checklist, `metadata_sha256` & `eval_reviewed/eval_total`, Day vs. Low-Light & Afternoon inventory, realized 64/20/16 ratios + boundary buffer drops, sparse-clip/class warnings, and `require_thesis_grade` freeze toggle.
- **`[REQ-017-06]`** Unified accessible confirmation modal (`role="dialog"`, `aria-modal="true"`, Escape cancel) and `aria-live="polite"` toast region guarding all high-impact actions (`Accept All` with val/test caveat, `Mark Empty` when boxes > 0, `Auto-Label` overwrite, `Freeze`, `Cancel Training`, `Force`-bypass gate, `Promote Live`, `Stop Stream`) plus post-freeze edit notice on `/annotate`.
- **`[REQ-017-07]`** WCAG 2.1 AA visual & interaction fixes: `>=4.5:1` text and `>=3:1` non-text contrast across light/dark tokens and Chart.js palettes, global `:focus-visible` & `.cva-search-box:focus-within` rings, `>=44px` touch ergonomics on primary actions, Skip-to-Content link, and `aria-current="page"`.
- **`[REQ-017-08]`** WAI-ARIA composite widgets & mobile shell: roving-tabindex Tabs with arrow keys and aligned DOM order on `/dataset`, ARIA `role="treeitem"`/`aria-expanded` Explorer preserving expanded folders + `?q=` search, keyboard-accessible Vault previews/upload, and responsive mobile drawer with dynamic topbar offset, backdrop, and `Escape` close.
- **`[REQ-017-09]`** Truthful telemetry & session recovery: dynamic active camera/source topbar breadcrumb (removing hardcoded `gateA_main`), live connection status pill (`Live` / `Reconnecting` / `Session Expired`) with exponential backoff, MJPEG `onerror` reconnect button, and Flask flash messages rendered on `login.html`.
- **`[REQ-017-10]`** Responsible UX & RBAC clarity: on-premise local-only CCTV & sidecar confidentiality notice, clear ADR-0006 Admin-only policy hints (removing dead non-Admin UI copy and adding `Sign In` recovery on `403.html`), and `rel="noopener noreferrer"` on external links.
- **`[REQ-017-11]`** DOM hardening & extraction/session edge cases: validate same-origin relative `/` URLs before `img`/`video` `src` interpolation, escape remaining `innerHTML` fields, sync condition -> `lighting_bucket`, display active Batch vs. Single mode & 250-frame cap notice, fix `sessions.html` dead `#scanFeedbackBanner` & duplicate clip select, and sync `models_evaluation.html` E1–E4 pills with CSV/LaTeX links.
- **`[REQ-017-12]`** Hot-path performance (`/pb-enhance`): request-scoped `(manifest_path, mtime)` cache deduplicating `verify_dataset_manifest()` on `GET /dataset`, lazy-loaded Explorer tree with in-place `.active` toggle, and Live Monitor `/api/events` polling gated on stats crossing-count deltas.
- **`[REQ-017-13]`** Dynamic `1+N` Live Matrix: preserve the wireframe L-shaped CCTV layout (Main Camera `cols 1..3, rows 1..3`, right-side & bottom Option Camera slots, expanding Main Camera cleanly when `N == 0` and hiding empty bottom rows when `N <= 3`), keep development video clips inside a grouped top-toolbar dropdown (`#liveSourcePickerSelect`) with a `Pin` action rather than dumping all clips onto the page, default Option Camera tiles to configured RTSP cameras plus explicitly user-bound clips (`#toggleBindSourcesBtn`, `#bindSourcesPanel`), and keep active stream/preview header badges synchronized.

## 3. Execution Waves (TDD Failing Tests First)

1. **Wave 1 (`[REQ-017-01..04]`):** `tests/integration/test_ux_spec017_wave1.py` -> Training stability + Annotator split/provenance/CSV import/canvas ergonomics.
2. **Wave 2 (`[REQ-017-05, 06]`):** `tests/integration/test_ux_spec017_wave2.py` -> Dataset readiness cockpit + unified modal/toasts/post-freeze guard.
3. **Wave 3 (`[REQ-017-07, 08]`):** `tests/integration/test_ux_spec017_wave3.py` -> WCAG 2.1 AA tokens/focus/touch + WAI-ARIA Tabs/Tree/Vault + mobile drawer.
4. **Wave 4 (`[REQ-017-09..13]`):** `tests/integration/test_ux_spec017_wave4.py` -> Dynamic `1+N` Live Matrix, telemetry backoff, privacy/RBAC copy, DOM hardening, and SSR/Explorer/polling perf.
