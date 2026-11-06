# YOLO11n validation inference timing

Run ID: 20261029_150832; started: 2026-10-29T15:08:32.747363+11:00.

Device: Apple M5, 16 GiB memory, 4 PyTorch CPU threads, batch=1.
291 validation images preloaded as RGB; 5 warmup predictions followed by 3 passes, totaling 873 timed original-image samples.

- Mean latency: **18.54 ms/image**.
- Median latency: **17.74 ms/image**.
- P95 latency: **20.52 ms/image**.
- Mean full-validation-pass time: **5.395 s**.
- Sequential throughput: **53.94 images/s**.

| Pass | Time for 291 images (s) | Mean ms/image | Median ms/image | P95 ms/image |
| --- | ---: | ---: | ---: | ---: |
| 1 | 5.296 | 18.20 | 17.81 | 20.28 |
| 2 | 5.269 | 18.11 | 17.83 | 20.22 |
| 3 | 5.621 | 19.32 | 17.60 | 24.47 |

Includes preprocessing, network inference, NMS and conversion to CPU arrays. Excludes disk reads, weight loading, warmup, metric calculation, plotting and saving.
Settings: imgsz=512, conf=0.001, NMS IoU=0.7, max_det=1000, rect=True.
All three measured passes are retained. Five warmup predictions alone do not establish steady-state latency; results depend on the session and host load.

## Correspondence with detection results

First-pass predictions were re-evaluated: AP50=0.859394395; P/R/F1=0.744120/0.858383/0.797178.
At confidence=0.25, TP/FP/FN=1582/544/261, matching the original export.
The timed pass has 26,037 candidates versus 26,038 in the original export; AP50 differs by about 5.7e-8. Original saved results remain separate.
Current supplied labels are used. An empty-label image with visible birds is awaiting review, which limits accuracy interpretation.

## Separate runs and timing boundaries

- 20261029_150705: mean 25.07 ms/image; median 20.23 ms/image.
- 20261029_150832: mean 18.54 ms/image; median 17.74 ms/image.
The main table pins one run ID. Sessions are recorded separately and are not pooled.
The original 14.223-second export includes disk reads and first-call warmup, used batch=4 and a different host, and does not establish a model speedup.
This is validation timing. Final test-set timing still requires frozen configurations and a separate run.

## Saved files

- [Combined result table](baseline_metrics_and_timing_table.png) and [SVG](baseline_metrics_and_timing_table.svg).
- [Timing chart](inference_timing.png) and [SVG](inference_timing.svg).
- [Summary CSV](baseline_metrics_and_timing.csv) and [summary JSON](baseline_metrics_and_timing.json).
- [Raw per-image timings](timing_cpu_batch1/20261029_150832/timing_per_image.csv).
- [Raw per-pass timings](timing_cpu_batch1/20261029_150832/timing_per_pass.csv).
- [Prediction re-evaluation and comparison](timing_cpu_batch1/20261029_150832/accuracy_comparison.json).
