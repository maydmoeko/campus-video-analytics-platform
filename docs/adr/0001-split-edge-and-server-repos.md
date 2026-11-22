# ADR 0001: Split Edge Device Inference (`Pi 3`) and Server-Side Analytics Repository (`GTX 1080`)

- **Status:** Accepted
- **Date:** 2026-11-15
- **Author:** May D `<maydmoeko@gmail.com>`
- **Relates To:** `SPEC-001`, `SPEC-005` (`[REQ-RCA-06]`), `vtca2026_paper_final.tex`

## Context
During thesis development, two physically distinct execution environments emerged:
1. **Campus Edge / Capture Nodes (Raspberry Pi 3 / IP Camera Relay):** Low-power edge capture nodes with severely constrained CPU/RAM (~1 GB RAM, no CUDA). Running training, database analytics, or PyTorch YOLOv8s inference directly on a Pi 3 creates brittle OOM/latency spikes unrelated to server analytics fidelity.
2. **Analytics & Training Server (`NVIDIA GeForce GTX 1080`, 8 GB Pascal GP104 + PostgreSQL 17 + CPU CVAT):** Handles multi-session curation, FP32 (`amp=False`, `half=False`) YOLOv8 training/evaluation (`E1`–`E3`), and real-time multi-object tracking/virtual-line counting (`E4`).

## Decision
1. **Repository Boundary:** `campus-video-analytics-platform` owns **only the Server Analytics, ML Lifecycle, and RTSP/File Stream Processing Engine**. Edge-specific capture scripts or lightweight Pi 3 NCNN/TFLite forwarders (if deployed later) live in a separate edge repository communicating purely over `rtsp://` / HTTP stream ingestion.
2. **Thesis `E4` Benchmark Scope:** Experiment `E4` benchmarks direct **server-side RTSP / local video stream throughput, sustained-hold frame latency percentiles (`p50`, `p95`, `p99`), and processing error rate (`< 0.1%`)** on GTX 1080 FP32 hardware, never confounding Raspberry Pi 3 hardware constraints with server pipeline SLA results.

## Consequences
- Server dependencies (`torch`, `ultralytics`, `psycopg2`, `Flask`, `scipy`) remain cleanly targeted at x86_64/CUDA GTX 1080 hosts without ARMv7 cross-compilation hacks.
- All `E4` thesis SLA claims trace directly to deterministic server stream ingestion telemetry logged in `evaluation_runs` (`latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `avg_fps`).

