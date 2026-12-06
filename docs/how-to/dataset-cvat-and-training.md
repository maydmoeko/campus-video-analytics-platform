# How-To: Dataset Storage, Provenance Review, Freeze Verification & Training

## 1. Where Labelled Data Lives & Privacy Boundary (`Confidential`)

- **Folder + Manifest (Canonical Storage):** A dataset version lives on local disk under `CVA_ACTIVE_DATASET_DIR` (default `data/datasets/campus6/`) containing `images/*.jpg`, `labels/*.txt` (one `.txt` per image; `0`-byte `.txt` = verified empty background), `splits/{train,val,test}.txt`, `data.yaml` (repo-relative `path:`), `annotations_meta.json`, and `freeze_manifest.json` (`manifest_hash_version: 2`, CRLF/LF normalized). `.zip` files are used strictly for import/export transfer—never hashed directly.
- **Privacy Tier (`Confidential`):** Campus gate CCTV clips (`CVA_RAW_VIDEOS_DIR`, default `data/datasets/video_records/**`) and extracted pedestrian/vehicle frames are **Confidential**. Keep `data/` gitignored on local storage with offline backups; do not upload identifiable campus frames to cloud labeling services.

## 2. Register Sessions & Sample Multi-Condition Gate Frames

1. Place recorded `.mp4` clips under `data/datasets/video_records/<session_code>/` (or `data/raw/video_records/<session_code>/`).
2. Scan and register clips in **Videos & Frames** (`/data/sessions`) or **Frames & Auto-Label** (`/annotate`), or via CLI:
   ```bash
   cva dataset extract \
     --session-dir data/datasets/video_records/2022-05-17_pm \
     --output-dir data/datasets/campus6/images \
     --fps 2.0 \
     --camera gateA
   ```

## 3. Pre-Label, Human Review & Provenance Gate (`Seminar 2` & `ADR-0003`)

- **Option A — Seminar 2 Browser Workflow (Zero Docker):**
  1. In `/annotate`, run **Auto-Label (COCO)** (`persist=True`) to generate initial boxes (`label_source="auto"`, `reviewed=false`), or upload externally curated YOLO `.txt` labels via **Direct YOLO Labels Import (`.zip`)** (`label_source="imported"`, guarded by 4-gate Zip-Slip + `max_entries` + streamed decompression byte limits).
  2. Inspect frames in the QA overlay—especially every frame destined for `val` and `test`—and click **Accept** (`POST /api/annotate/review`) to record `reviewed=true` (`[REQ-014-03]`). Unreviewed COCO auto-labels are blocked from freezing into `val`/`test` so `mAP` never measures agreement with the COCO labeler.
- **Option B — Full Local CPU-Only CVAT Bridge (`ADR-0003`):**
  1. Start local CPU-only CVAT (`docker compose -f docker/docker-compose.yml up -d`; `CUDA_VISIBLE_DEVICES=""`).
  2. Export task bundles from `/annotate` (`CVA_UI_PROFILE=full`), annotate/review in `http://127.0.0.1:8080`, and import the reviewed YOLO 1.0 `.zip`.

## 4. Build Anti-Leakage Splits & Freeze (`v2` Manifest)

```bash
cva dataset split --dataset-dir data/datasets/campus6
cva dataset profile --dataset-dir data/datasets/campus6
```

In **Datasets** (`/dataset`), create a version and click **Freeze Dataset**. `freeze_dataset_version()` verifies:
1. Session/time-block anti-leakage and perceptual `dHash <= 4` across splits,
2. Zero missing `<stem>.txt` label files (`[REQ-014-02]`),
3. `100%` human-reviewed labels across `val` and `test` (`quality_tier="thesis_reviewed"`, `thesis_eval_ready=true`),
4. Deterministic LF-normalized `v2` `manifest_sha256` written to `freeze_manifest.json` (plus optional `.snapshots/<sha12>/` copy) and locked in PostgreSQL.

## 5. Verify-on-Use Training & `T1`–`T4` / `E1`–`E4` Evaluation

Before every training run (`cva train`) and evaluation run (`GateEvaluationRunner` / `cva evaluate`), `verify_dataset_manifest()` recomputes the on-disk `manifest_sha256` and aborts fail-closed if any image, `.txt` label, or `data.yaml` changed after freeze (`[REQ-014-01]`).

```bash
# Dry-run verification on CPU
cva train --scale yolov8s --dataset-id 1 --epochs 50 --dry-run

# Full FP32 fine-tuning on 8 GB GTX 1080 (use --batch 16 for yolov8n/s; --batch 8 for yolov8m)
cva train --scale yolov8s --dataset-id 1 --epochs 50 --batch 16 --precision fp32
cva train --scale yolov8m --dataset-id 1 --epochs 50 --batch 8 --precision fp32

# Run automated 4-Gate certification & export CSV + Booktabs LaTeX tables
cva evaluate --experiment E3 --detector-name yolov8s --auto-eval \
  --clip-ref data/datasets/video_records/2022-05-17_pm/clip01.mp4 \
  --tracking-gt data/tracking_gt/gateA_seq01/gt/gt.txt \
  --count-check car:IN:10:10 --count-check person:OUT:15:15
```

Export thesis CSV (`/api/experiments/export.csv`) and Booktabs LaTeX (`/api/experiments/export.tex`) directly from **Evaluation & Metrics** (`/models/evaluation`).
