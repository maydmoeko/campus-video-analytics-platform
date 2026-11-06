# System Architecture (`ARCHITECTURE.md`)

## 1. Two-Repository Deployment Split (ADR-0001)

- **`campus-video-analytics-edge` (Raspberry Pi 3 Model B+):** Thin RTSP stream relay at the campus gate. Performs **no AI inference**; relays H.264 stream over TCP/IP (`docs/PROTOCOL.md`) and reconnects on drop.
- **`campus-video-analytics-platform` (NVIDIA GTX 1080 8 GB GPU Server):** Runs the full `decode -> detect -> track -> count -> store` pipeline in FP32 (Pascal GP104 has no Tensor Cores; FP16 runs at 1/64 of FP32 speed) and serves the Flask + Chart.js dashboard.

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

