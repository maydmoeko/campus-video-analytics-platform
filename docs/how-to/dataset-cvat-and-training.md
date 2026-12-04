# How-To: Dataset Curation, CPU CVAT Bridge, Training & 4-Gate Promotion

## 1. Register Sessions & Sample Gate Frames

1. Place recorded `.mp4` clips under `data/raw/video_records/<session_code>/` (or upload via **Data Studio -> Data Vault** `/vault`).
2. Scan and register clips in **Data Studio -> Sessions** (`/data/sessions`) or extract sampled frames via CLI:
   ```bash
   cva dataset extract \
     --session-dir data/raw/video_records/2022-05-17_pm \
     --output-dir data/datasets/campus6/images \
     --fps 2.0 \
     --camera gateA
   ```

## 2. Annotate via Local CPU-Only CVAT (`ADR-0003`)

1. Start the CPU-only CVAT stack (`CUDA_VISIBLE_DEVICES=""` keeps the GPU free for YOLOv8):
   ```bash
   docker compose -f docker/docker-compose.yml up -d
   ```
2. In **Data Studio -> Annotation** (`/annotate`):
   - Create an `AnnotationTask` (`train`, `val`, or `test`).
   - Optionally run offline `YOLOv8m` / `SAHI` pre-labeling on `train`/`val` tasks (`test` tasks block pre-labeling by database check constraint `ck_annotation_tasks_test_no_prelabel`).
   - Export the YOLO 1.0 `.zip` bundle, review boxes in CVAT (`http://127.0.0.1:8080`), and import the reviewed `.zip` to compute Hungarian pre-label QA metrics.

## 3. Build Anti-Leakage Splits & Freeze Dataset

```bash
# Partition frames by session/clip (web_* images restricted to train)
cva dataset split --dataset-dir data/datasets/campus6

# Run 6-Point Dataset Health Check (class balance, box sizes, dHash <= 4 duplicates)
cva dataset profile --dataset-dir data/datasets/campus6
```

In **Data Studio -> Datasets** (`/dataset`), create a version, assign session splits, and click **Freeze Dataset** to record an immutable `manifest_sha256`.

## 4. Fine-Tune YOLOv8 & Certify Through Gates `T1`–`T4`

```bash
# Validate training configuration & DB registration on CPU (--dry-run)
cva train --scale yolov8s --dataset-id 1 --epochs 50 --dry-run

# Launch full training (FP32 enforced on Pascal GTX 1080; AMP auto-enabled on CC >= 7.0 GPUs)
cva train --scale yolov8s --dataset-id 1 --epochs 50 --precision auto

# Run automated 4-Gate certification (T1 Hygiene, T2 mAP, T3 MOTA/IDF1/FPS, T4 Counting)
cva evaluate --experiment E3 --detector-name yolov8s --auto-eval \
  --clip-ref data/raw/video_records/2022-05-17_pm/clip01.mp4 \
  --tracking-gt data/tracking_gt/gateA_seq01/gt/gt.txt \
  --count-check car:IN:10:10 --count-check person:OUT:15:15
```

Once `overall_passed=true` stamps `gate_certified=true` on the `ModelVersion`, promote it to `active_live_detector` in **Models -> Registry** (`/models/registry`). Runtime routing updates save cleanly to `data/runtime/lifecycle.override.yaml`.
