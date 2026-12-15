# SPEC-018: IEEE-ICCA 2027 Evaluation Pipeline Fixes, E1-E4 Automation, LaTeX Export & Full Test/CI Repair

- **Spec ID:** `SPEC-018`
- **Author / Approver:** `MayD` (`git config user.name`)
- **Date:** `2026-12-15`
- **Branch:** `fix/eval-pipeline-and-tests-spec-018` (cut from `feat/second-seminar-core`)
- **Task Class:** `Class L` (`Tier 2` Human Approved)
- **Status:** `IMPLEMENTED`

## 1. Problem, Goal & Non-Goals

Forensic readiness auditing of `campus-video-analytics-platform` (`feat/second-seminar-core @ bdba33a`) for IEEE-ICCA 2027 Full Paper submission identified 7 scientific evaluation and counting pipeline defects (hardcoded 60-frame clip cap, hardcoded GTX 1080 hardware spoofing on non-CUDA hosts, silent dropping of `bottom_center`/`hysteresis_px`/`confirm_frames`, broken CLI `--auto-eval` and missing `E1-E4`/`counts/*.csv`/MOT GT wiring, empty-GT `1.0` false `PASS`, incomplete LaTeX exporter, and 3x duplicate helpers in `virtual_line.py`), plus 54 broken regression tests (`9 failed, 45 errors`) and a CI secret-scan regex failure.

**Non-Goals:** YOLOv8/ByteTrack neural architecture changes, Raspberry Pi 3 edge relay runtime (Seminar 3 Future Work), weakening/skipping existing tests, or reusing unverified pilot metrics.

## 2. Requirements (`[REQ-018-01]` – `[REQ-018-08]`)

- **`[REQ-018-01]`** Full-clip streaming evaluation: remove hardcoded `max_frames=60` in `gate_runner.py`, stream frames lazily in O(1) RAM with `max_frames: int | None = None` default (and explicit opt-in cap for fast synthetic tests).
- **`[REQ-018-02]`** Dynamic host hardware attribution & bogus DB cleanup: resolve `gpu_name`, CPU, RAM, CUDA, and PyTorch dynamically via `detect_host_hardware()` across `gate_runner.py` and `evaluation_service.py`; add safe `--dry-run`-default maintenance utility `scripts/purge_invalid_eval_runs.py`.
- **`[REQ-018-03]`** Counting-line parameter fidelity & deduplication: remove duplicate coordinate helpers in `virtual_line.py` and propagate `anchor_mode`, `hysteresis_px`, and `confirm_frames` from `configs/counting_lines.yaml` through `counting_line_row_to_spec()` into `PipelineOrchestrator` and `GateEvaluationRunner` (supporting `E3` ablation overrides).
- **`[REQ-018-04]`** Honest evaluation scoring & UI badges: return `0.0` / `passed=False` / `empty_gt=True` when GT is empty, refuse silent `train` fallback in thesis mode, compute standard COCO `IoU=0.50:0.95` for `AP_S/M/L`, and require complete gate checks before rendering `PASS` in `models_evaluation.html`.
- **`[REQ-018-05]`** End-to-end `E1-E4` CLI `--auto-eval`, `counts/*.csv` sidecar, MOT 1.1 GT & experiment matrix runner: honor `--experiment`, wire `LAB-CLAHE` + `roi_polygon_normalized` + `--count-events-csv` + `--tracking-gt`, fall through to `--export-csv`/`--export-latex`, expose optional GT inputs in `/models/evaluation`, and add `scripts/run_icca_experiments.py`.
- **`[REQ-018-06]`** Publication-grade IEEE-ICCA 2027 LaTeX/CSV export: dynamic GPU caption, full `P/R/F1/mAP@0.5/mAP@0.5:0.95/AP_S/AP_M/AP_L/MOTA/IDF1/IDSW%/CountAcc/FPS/p50-p95-p99` columns, plus `export_per_class_latex()` and `export_confusion_matrix_latex()`.
- **`[REQ-018-07]`** Full pytest suite alignment (`0 failed, 0 errors`): align `tests/conftest.py` and legacy RBAC/SPEC-016 tests to `ADR-0006` Admin-only and human-reviewed v2 freeze invariants without deleting or skipping any tests; fix `data_studio.py` `lighting_bucket` default mapping bug.
- **`[REQ-018-08]`** CI secret-scan, branch protection, `.gitignore`, and doc sync: construct synthetic RTSP test string cleanly in `test_spec015_live_annotate_dataset_e2e.py`, guard `feat/second-seminar-core` in `.github/workflows/ci.yml`, gitignore `data/datasets*.zip` and `data/reports/icca2027/`, and sync docs to Alembic `0006`.
