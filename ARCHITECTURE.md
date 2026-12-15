# System Architecture (`ARCHITECTURE.md`)

## 1. Two-Repository Deployment Split ([ADR-0001](docs/adr/0001-split-edge-and-server-repos.md))

- **`campus-video-analytics-edge` (Raspberry Pi 3 Model B+):** Thin RTSP stream relay at the campus gate. Performs **no on-device detection inference**; relays H.264 stream over TCP/IP and reconnects on drop.
- **`campus-video-analytics-platform` (NVIDIA GTX 1080 8 GB GPU Baseline / Tensor-Core Ready):** Runs the `decode -> detect -> track -> count -> store` pipeline (`FP32` enforced on Pascal GP104; `AMP` auto-enabled on `CC >= 7.0` Tensor-Core GPUs) and serves the Flask 3.x + Chart.js dashboard.

## 2. Six Target Classes (COCO-Aligned)

| Dataset Class ID | Class Name | COCO Class ID |
| :---: | :--- | :---: |
| `0` | `person` | `0` |
| `1` | `bicycle` | `1` |
| `2` | `car` | `2` |
| `3` | `motorcycle` | `3` |
| `4` | `bus` | `5` |
| `5` | `truck` | `7` |

## 3. Experimental Design (`experiments/`)

| Experiment | Research Question | Purpose | Target Metrics |
| :--- | :--- | :--- | :--- |
| `E1_model_scale` | `RQ1`, `RQ2` | Compare `YOLOv8n`/`s`/`m` and COCO-pretrained vs. UCSY fine-tuned across day, night, crowded | Precision $>85\%$, Recall $>80\%$, F1 $>82\%$, mAP@0.5 $>85\%$, mAP@0.5:0.95 $>60\%$, Inference $<50\text{ ms}$ |
| `E2_tracking` | `RQ3` | Measure ByteTrack identity stability on MOT-annotated gate clips (`data/tracking_gt/`) | MOTA $>75\%$, IDF1 $>70\%$, ID Switch Rate $<5\%$ |
| `E3_counting` | `RQ4` | Measure directional (`IN`/`OUT`) virtual line counting accuracy against manual counts | Counting Accuracy $>90\%$ per class and direction |
| `E4_realtime` | `RQ4` | Measure end-to-end FPS (`decode -> detect -> track -> count -> store`) and Pi 3 relay latency | End-to-End FPS $\ge 20$, GPU Utilization $60\text{--}80\%$ |

## 4. Domain-First Clean Modular Monolith ([ADR-0004](docs/adr/0004-idiomatic-flask-domain-blueprints-and-service-composition.md), [ADR-0005](docs/adr/0005-domain-first-clean-architecture-and-unified-cli.md))

1. **Core Vision & ML Domain Packages (`src/video_analytics/`):**
   - `capture/` -> `detection/` -> `tracking/` -> `counting/` -> `pipeline/` (`PipelineOrchestrator` + `pipeline.runner`).
   - `dataset/` (`preparation`, `curation`, `vault`, `annotator`, `cvat_bridge`, `weather_augment`), `training/` (`runner`), and `evaluation/` (`gate_runner`, `thesis_export`, `runner`).
   - `common/` (`config.py`, `paths.py`, `security.py`, `env_setup.py`, `hardware.py`, `process_lock.py`, `logging.py`) and `cli/` (`cva` unified CLI).
2. **Encapsulated Persistence Boundary (`src/video_analytics/storage/`):**
   - `models/{base,rbac,operations,datasets,experiments}.py`: Acyclic 4-domain 21-table SQLAlchemy 2.0 ORM definitions + `v_count_validations` view (`Alembic 0001..0006`, Admin-only RBAC per `ADR-0006`).
   - `repositories/{rbac_repo,operations_repo,dataset_repo,experiment_repo}.py`: Composed into `AnalyticsRepository`. Zero SQLAlchemy query builders (`select`, `delete`, `update`, `insert`, `func`, `text`) exist outside `storage/`.
3. **Flask 3.x Web Tier (`src/video_analytics/dashboard/`):**
   - `app.py`, `config.py`, `extensions.py`, `errors.py`, `schemas.py`, `cli.py`, and hardened `wsgi.py` (`CVA_ENV=production` default on port `5050` + `/healthz`).
   - `blueprints/{auth,monitor,data_studio,models_ml,pipeline,experiments,admin}.py` rendering domain-grouped `templates/{layout,auth,monitor,data_studio,models,pipeline,experiments,admin,errors}/`.
   - `services/container.py`: Explicit typed `ServiceContainer` persisting UI lifecycle overrides to gitignored `data/runtime/lifecycle.override.yaml`.
