# SPEC-018.1: Evaluation Scientific Correctness, `E1–E4` Runner Hardening, Telemetry & Pascal `sm_61` Preflight

- **Spec ID:** `SPEC-018.1`
- **Author / Approver:** `MayD` (`git config user.name`)
- **Date:** `2026-12-15`
- **Branch:** `fix/eval-correctness-and-runner-spec-018-1` (cut from `feat/second-seminar-core @ 8e204e8`)
- **Task Class:** `Class L` (`Tier 2` Human Approved)
- **Status:** `IMPLEMENTED`

## 1. Problem, Goal & Non-Goals

Post-merge forensic auditing of `feat/second-seminar-core @ 8e204e8` uncovered critical scientific-metric, reproducibility, hardware-compatibility, and runner bugs that had to be eliminated prior to official UCSY Lab GTX 1080 `E1–E4` benchmarking:

1. `gts_by_cls` `defaultdict` mutation in `gate_runner.py` silently collapsed `mAP@0.5` and `mAP@0.5:0.95` by `16.7%–33.3%` whenever any false positive occurred on a zero-GT class.
2. Unrun tracking/counting gates persisted `0.0` instead of `None`, `eval_params_json` and deterministic `config_hash` were omitted from `GateEvaluationRunner`, partial single-gate runs clobbered prior `gate_certified=True`, and `/models/evaluation` displayed a green `PASS` badge for `MOTA <= 0`.
3. `thesis_export.py` erased `class_id=0` (`person`) as `"-"` due to falsy `0`, emitted a 19-column table in single-column `table` instead of double-column `table*`, and CLI `--export-latex` did not write per-class or confusion-matrix `.tex` sidecars.
4. `--auto-eval` silently ignored `--dataset-yaml`, `find_latest_detector_by_name()` selected stale `dry_run=True` / missing-weight rows, and `run_icca_experiments.py` lacked COCO-vs-finetuned selection, multi-clip lists, and fail-fast GT guards.
5. `E4` lacked detector warmup, per-stage latency telemetry (`decode/detect/track/count/store`), skipping of redundant `T2`/`stride=2` passes, and optional NVML GPU utilization; counting lacked aggregate total-crossing accuracy and `GT=0` false-positive reporting; `MOTA` vs `IDSW%` denominators were inconsistent between auto and manual CLI paths.
6. Bright daylight Gate A clips (`bt601_luma ~ 115–123`) never triggered `LAB-CLAHE` (`threshold = 65.0`), requiring an explicit opt-in synthetic darkening stress-test hook (`--synthetic-low-light-gamma`).
7. Unpinned `torch` in `requirements-gpu.txt` risked installing `cu128+` wheels that dropped Pascal `sm_61` (GTX 1080) kernels, and `scripts/purge_invalid_eval_runs.py` bypassed `AnalyticsRepository` (`ADR-0005`).

**Non-Goals:** Zero Alembic schema migrations (all metric columns on `evaluation_runs` are already `nullable=True`); no live GPU training, official M1 freeze, or manual MOT/count annotation; no Raspberry Pi 3 edge relay runtime; no edits to untracked `docs/reference/ICCA2027-*.docx`.

## 2. Requirements (`[REQ-018.1-01]` – `[REQ-018.1-08]`)

- **`[REQ-018.1-01]`** **Fix Silent `mAP` Corruption on Zero-GT Classes:** Snapshot `gt_classes` before iterating `active_classes` and read `gts_by_cls.get(cid)` without mutating the `defaultdict`; average `mAP@0.5`, `mAP@0.5:0.95`, and `AP_S/M/L` strictly over classes that contain GT boxes; persist `None` AP on zero-GT predicted-only class rows.
- **`[REQ-018.1-02]`** **Honest `None` Persistence, Provenance & Badge Integrity:**
  - Persist `None` (not `0.0`) for unrun tracking/counting/detection gates with `None`-safe CLI logging (`runner.py`) and UI rendering (`dashboard.js`).
  - Persist `eval_params_json` and deterministic 64-char SHA-256 `config_hash` on every `GateEvaluationRunner` run so `E3` `centroid` vs `bottom_center` and low-light ablations are distinguishable.
  - Preserve prior `gate_certified=True` on partial single-gate runs; only revoke certification if a full 4-gate run with real T2 + T3 GT + T4 GT fails.
  - Render `REVIEW` (never green `PASS`) in `models_evaluation.html` whenever `MOTA <= 0` or any measured gate falls below threshold.
- **`[REQ-018.1-03]`** **Publication-Grade IEEE LaTeX Tables (`person` Fix & Wiring):** Map `class_id=0` to `"person"` via `EXPECTED_CAMPUS_CLASSES` (never `"-"`), emit wide multi-column summary tables in double-column `\begin{table*}[t]` (`\textwidth`), and write sibling `*_per_class.tex` and `*_confusion_matrix.tex` files via `write_latex_export_bundle()` whenever CLI `--export-latex` runs.
- **`[REQ-018.1-04]`** **Harden `--auto-eval` & `E1–E4` Experiment Matrix Runner:** Honor `--dataset-yaml` in `--auto-eval`, exclude stale `dry_run=True` and missing custom-weight checkpoints in `OperationsRepository.find_latest_detector_by_name()`, add `--weight-variant` (`auto|pretrained|finetuned`) + `--register-pretrained` (`ensure_pretrained_detector_model()`), support multi-clip lists (`--clip-ref` repeatable/comma-separated) + paired MOT/count sidecars + `--weight-variant both` in `scripts/run_icca_experiments.py`, and fail fast with actionable guidance when required MOT 1.1 / count CSV / clip inputs are missing.
- **`[REQ-018.1-05]`** **Counting Accuracy Rigor, MOTA/IDSW Alignment & `E4` Telemetry:**
  - Report both macro-averaged counting accuracy and aggregate total-crossing counting accuracy `max(0, (1 - sum_k |GT_k - SYS_k| / sum_k GT_k) * 100)` across the union of expected and system `(class, direction)` keys alongside explicit `zero_gt_false_positives` counts (`compute_aggregate_counting_metrics()`).
  - Align and document tracking denominators across auto and manual CLI paths (`--mota-gt` in manual CLI):
    - $\text{MOTA} = \left(1 - \frac{\text{FP} + \text{FN} + \text{IDSW}}{\sum_t g_t}\right) \times 100$ (denominator = total frame-level GT object detections `gt_detections`).
    - $\text{IDSW\%} = \frac{\text{IDSW}}{N_{\text{gt\_tracks}}} \times 100$ (denominator = distinct ground-truth track IDs `gt_tracks`).
  - For `E4` real-time runs: execute detector warmup before timing (excluded from `avg_fps`/`p50/p95/p99`), record per-stage latencies (`decode`, `detect`, `track`, `count`, `store`), skip redundant Gate `T2` and `stride=2` passes by default, and capture optional NVML GPU utilization/VRAM via `NvmlTelemetrySampler`.
- **`[REQ-018.1-06]`** **Synthetic Low-Light `LAB-CLAHE` Stress-Test Hook:** Provide deterministic LUT-based gamma darkening (`apply_synthetic_low_light(frame, gamma)` for `gamma > 1.0`) wired via `--synthetic-low-light-gamma` (and `--disable-clahe` for paired ablations), persisted in `eval_params_json` / `config_hash` with transparent `clahe_activated_frames` reporting.
- **`[REQ-018.1-07]`** **GTX 1080 Pascal (`sm_61`) Profiles & Preflight Smoke Check:** Pin `sm_61`-compatible PyTorch wheel profiles (`cu121` for Python `3.10–3.12`, `cu126` for Python `3.13`, explicit warning against `cu128+` / `torch>=2.8.0`) in `requirements-gpu.txt`, and provide `scripts/preflight_cuda_sm61.py` verifying CUDA visibility, `sm_61` kernel support in `arch_list`, real FP32 matmul execution, and optional NVML telemetry.
- **`[REQ-018.1-08]`** **Storage Boundary (`ADR-0005`), Doc Sync & Clean-Clone CI Parity:** Route all DB queries/deletes in `scripts/purge_invalid_eval_runs.py` through `AnalyticsRepository`, sync `docs/index.md`, `CHANGELOG.md`, `README.md`, and `SPEC-018.1`, and pass 100% of unit/integration tests under both `.venv` and simulated non-ML CI (`ultralytics` blocked) with zero secret/binary scan violations.
