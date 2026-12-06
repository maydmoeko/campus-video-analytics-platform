# SPEC-014: Dataset Freeze Verification, Label Provenance Gate & Zip-Bomb Hardening

- **Status:** Implemented (`feat/second-seminar-core`)
- **Task Class / Tier:** `Class L` · `Tier 2` (`human_approved=true`, reviewer: `MayD`)
- **Data Classification:** Specs, source code & synthetic tests = `Internal`; identifiable campus CCTV pedestrian/vehicle frames = **`Confidential`** (strict local residency; never uploaded to cloud labeling APIs).

---

## Part A: Core Specification

### 1. Problem, Goal & Non-Goals
- **Problem:** Prior to `SPEC-014`, `freeze_dataset_version()` computed `manifest_sha256` once without re-verifying file integrity before training or evaluation, hashed missing `.txt` label files as empty strings, recorded `annotated: True` without distinguishing COCO auto-labels (`label_source="auto"`) from human-reviewed ground truth on `val`/`test` evaluation splits, hashed raw bytes (`CRLF` vs `LF` sensitive), and validated ZIP uploads via `ZipInfo.file_size` headers without member-count or streamed decompressed byte caps.
- **Non-Goals:** Per-IP auth lockout counters, bootstrap confidence intervals on `E1–E4` exports, or in-place `chmod` locking of the working `active_dataset_dir`.

### 2. Numbered Requirements (`[REQ-014-01]` – `[REQ-014-06]`)

| Req ID | Requirement | Verification Target |
| :--- | :--- | :--- |
| `[REQ-014-01]` | `verify_dataset_manifest()` recomputes and verifies `manifest_sha256` (`v1` and `v2`) before training (`training/runner.py`), 4-gate certification (`GateEvaluationRunner`), and dataset-backed evaluation (`evaluation/runner.py`), aborting fail-closed on file tampering or hash mismatch. | `tests/unit/test_freeze_verify_and_provenance.py`, `tests/integration/test_freeze_review_and_verify_e2e.py` |
| `[REQ-014-02]` | `freeze_dataset_version()` and `verify_dataset_manifest()` reject any split image missing its `<stem>.txt` label file (`FileNotFoundError`), while accepting explicit `0`-byte `.txt` files for verified empty/hard-negative frames. | `tests/unit/test_freeze_verify_and_provenance.py` |
| `[REQ-014-03]` | `annotations_meta.json` tracks `label_source` (`"auto"` \| `"human"` \| `"imported"`) and `reviewed` (`bool`); `/annotate` provides `POST /api/annotate/review` (**Accept** / **Accept All**); `freeze_dataset_version()` blocks unreviewed `auto` labels in `val`/`test` splits while marking `train`-only auto freezes as `quality_tier="bootstrap_auto_only"` (`thesis_eval_ready=False`), and Gate `T1` blocks unreviewed `val`/`test` frames. | `tests/unit/test_freeze_verify_and_provenance.py`, `tests/integration/test_freeze_review_and_verify_e2e.py` |
| `[REQ-014-04]` | `v2` manifests (`manifest_hash_version: 2`) normalize `CRLF`/`CR` to `LF` across `data.yaml` and `.txt` labels, enforce repository-relative `path:` in `data.yaml`, and hash canonical sorted JSON while keeping `v1` backward verification. | `tests/unit/test_freeze_verify_and_provenance.py` |
| `[REQ-014-05]` | `import_cvat_yolo_zip()` enforces `max_entries` (`10,000` default) and bounded streamed decompression byte counting (`_read_zip_member_text_bounded`) to defeat spoofed-header zip bombs, and `freeze_dataset_version(..., snapshot_on_freeze=True)` writes immutable hardlink/copy snapshots under `.snapshots/<sha12>/`. | `tests/unit/test_freeze_verify_and_provenance.py` |
| `[REQ-014-06]` | `docs/how-to/dataset-cvat-and-training.md` and `docs/specs/014-freeze-verify-and-label-provenance.md` document the end-to-end storage/provenance lifecycle, `Confidential` local residency for campus frames, and GTX 1080 `8 GB` `FP32` batch sizing (`batch=8` on `yolov8m`). | `tests/unit/test_freeze_verify_and_provenance.py` |

---

## Part B: Extended Architecture & Operations Notes

### 3. Storage Model vs. `manifest_sha256`
- **Dataset Version on Disk:** Plain folder containing `images/`, `labels/` (`1` `.txt` per image), `splits/{train,val,test}.txt`, `data.yaml`, `annotations_meta.json`, and `freeze_manifest.json` (plus optional `.snapshots/<sha12>/`).
- **Database Lineage:** PostgreSQL `datasets.manifest_sha256` + `dataset_splits` + `training_jobs` + `model_versions` + `evaluation_runs`.
- **ZIP Role:** Import/export transfer bundle only—never hashed directly because archive member timestamps/order vary across tools.

### 4. Performance, Concurrency & Rollback
- Single-pass `O(N)` file hashing runs outside database write transactions (`freeze_dataset_record`).
- Zero Alembic schema changes; rollback is a clean code revert while existing `v1` and `v2` frozen rows remain valid.
