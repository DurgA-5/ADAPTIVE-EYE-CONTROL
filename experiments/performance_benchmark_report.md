# AdaptiveEye Performance Benchmark Report

- **Generated:** 2026-12-21 10:47:57
- **Frames Processed:** 60 (Dropped: 0, 0.00%)
- **Average FPS:** 98.69 FPS (Target: 30.0 FPS)
- **Frame Budget Compliance (<= 33.33 ms):** 100.0%
- **Peak Process Memory:** 147.2 MB

## Stage-by-Stage Latency Breakdown

| Stage | Samples | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Min (ms) | Max (ms) | Share (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lighting` | 60 | 6.50 | 6.42 | 7.31 | 7.59 | 5.94 | 7.90 | 64.2% |
| `eye_track` | 60 | 3.44 | 3.40 | 3.78 | 3.89 | 3.19 | 3.93 | 34.0% |
| `gaze` | 60 | 0.02 | 0.02 | 0.02 | 0.03 | 0.01 | 0.03 | 0.2% |
| `recovery` | 60 | 0.09 | 0.09 | 0.12 | 0.26 | 0.06 | 0.28 | 0.9% |
| `stabilizer` | 60 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.1% |
| `blink_scroll` | 60 | 0.02 | 0.02 | 0.02 | 0.03 | 0.01 | 0.03 | 0.2% |
| **`TOTAL_FRAME`** | **60** | **10.13** | **10.05** | **11.07** | **11.52** | **9.35** | **11.92** | **100.0%** |
