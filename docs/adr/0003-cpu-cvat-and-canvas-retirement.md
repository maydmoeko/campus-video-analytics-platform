# ADR 0003: Adopt CPU-Only Local CVAT Bridge and Retire In-Browser Box-Drawing Canvas

- **Status:** Accepted (Supersedes `SPEC-003` Section 8 non-Docker annotation exclusion)
- **Date:** 2026-11-15
- **Author:** May D `<maydmoeko@gmail.com>`
- **Relates To:** `SPEC-003` Sec. 8, `SPEC-005` (`[REQ-RCA-06]`, `[REQ-MLC-03]`)

## Context
`SPEC-002` and `SPEC-003` previously avoided Docker-hosted annotation servers by implementing a custom HTML5 canvas bounding-box editor (`annotator.js`) inside the Flask dashboard. During thesis-defense stress testing for Experiment `E2` (`MOTA`, `IDF1`, `IDSW`), two structural limitations became clear:
1. `E2` requires frame-by-frame **track-level ground truth (`MOT 1.1`)** across multi-minute sequences (`track_id` temporal interpolation), which a stateless single-frame HTML5 box canvas cannot support without heavy scope creep into editor tooling.
2. Prematurely creating `0`-byte `.txt` files alongside interactive HTML5 draft boxes conflated unannotated frames with reviewed hard-negative scenes and blocked double-annotation Inter-Annotator Agreement (IAA) audits.

## Decision
1. **Retire the Custom In-Browser Box-Drawing Canvas (`annotator.js` edit workflow):** Interactive bounding-box drawing, keyframe interpolation, and polygon/track editing move exclusively to a **local CPU-only CVAT** instance (`docker/docker-compose.yml`). Our dashboard's `Data -> Annotation` module manages ONLY:
   - Session/clip frame extraction (`extract_clip_batch` with collision-free stems and zero premature `.txt` creation),
   - Outbound COCO/SAHI pre-labeling and **`Ultralytics YOLO Detection 1.0`** / **`MOT 1.1`** ZIP bundle export (`train`/`val` only — strictly skipping pre-labels on `test` tasks),
   - Inbound 4-gate ZIP validation, Hungarian pre-label QA & IAA ($F_1$, Cohen's $\kappa$) computation, and **read-only box overlay preview** (`bbox` inspection, zero canvas edits).
2. **Strict Host Resource Mutual Exclusion (GTX 1080 `8 GB`):** CVAT deploys strictly in **CPU-only mode** (zero Nuclio/GPU serverless containers) and is stopped before GPU `scripts/train.py` or Experiment `E4` live FPS benchmarking.

## Consequences
- Eliminates custom frontend annotation editor maintenance while preserving thesis focus on end-to-end ML lifecycle governance, leakage-free curation, tracking math, and virtual line counting.
- Produces auditable `cvat_export_zip_path` artifacts, immutable pre-label baselines (`data/annotations/prelabels/task_<id>/`), and defense-ready annotator QA metrics.

