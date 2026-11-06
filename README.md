# Campus Video Analytics Platform (`campus-video-analytics-platform`)

GPU server inference pipeline, evaluation benchmark suite, and Flask web dashboard for the M.C.Sc. thesis:
> **Deep Learning-Based Real-Time Vehicle and Human Detection, Tracking and Counting System for Campus Monitoring**  
> **Presented by:** Ma May D Moe Ko (`M.C.Sc-BIS_52`)  
> **Supervisor:** Prof. Dr. Thin Lai Lai Thein, Data Analytics Lab, University of Computer Studies, Yangon (UCSY)

## System Overview

1. **Stream Ingestion (`src/video_analytics/capture/`):** Receives RTSP/TCP video stream relayed from the Raspberry Pi 3 Model B+ (`campus-video-analytics-edge`) or directly from the campus gate IP camera.
2. **Object Detection (`src/video_analytics/detection/`):** Detects 6 classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`) using `YOLOv8n`/`YOLOv8s`/`YOLOv8m` in FP32 on an NVIDIA GTX 1080 (8 GB) GPU.
3. **Multi-Object Tracking (`src/video_analytics/tracking/`):** Maintains object identities across frames under occlusion using `ByteTrack`.
4. **Directional Virtual Line Counting (`src/video_analytics/counting/`):** Counts `IN` and `OUT` crossings per class using the centroid side-change rule (each track ID counted at most once per direction).
5. **Storage & Dashboard (`src/video_analytics/storage/`, `dashboard/`):** Logs timestamped crossing events to the relational database and visualizes live and historical traffic via Flask + Chart.js.
6. **Thesis Evaluation & Experiments (`src/video_analytics/evaluation/`, `experiments/E1..E4/`):** Reproducible scripts and configurations for thesis experiments `E1` (Model Scale & Fine-Tuning), `E2` (ByteTrack MOTA/IDF1), `E3` (Directional Counting Accuracy), and `E4` (Real-Time End-to-End FPS & Pi 3 Relay Latency).

