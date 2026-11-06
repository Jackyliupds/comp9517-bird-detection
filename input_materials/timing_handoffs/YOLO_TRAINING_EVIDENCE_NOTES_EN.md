# YOLO Training Evidence: Verified 5 November 2026

The 12 files in `yolo_training_evidence_20261102` are unchanged copies of the teammate-supplied package. They include the original training CSV, four process logs, launch/resume scripts, configuration, environment lock, README, and timing summary. The audit reads these files without executing the training scripts.

The supplied CSV is byte-identical to `results/yolo_training/results.csv`. CSV time resets and the raw-log resume/checkpoint boundaries agree:

| Saved epochs | Segment seconds |
|---|---:|
| 1-53 | 10144.80 |
| 54-87 | 8417.95 |
| 88-94 | 1244.16 |
| 95-100 | 1050.03 |
| **Saved subtotal** | **20856.94** |

The raw logs additionally show repeated training passes for epochs 54, 88, and 95 lasting approximately 127, 46.3, and 163 seconds. Their rounded progress timers total 336.3 seconds. The expanded subtotal is therefore approximately **21193.24 seconds (05:53:13.24)**. It already includes the saved subtotal; the two subtotals must not be added together.

The third interrupted process also logs 4.3 seconds of partial validation. The supplied summary excludes that progress and does not completely capture validation, startup/finalization, or other discarded work. The expanded value is a partial accounting of active computation, not exact full training wall time. Idle/sleep time is outside its scope. Exact wall time remains unavailable.

The supplied README incorrectly converts 20856.94 seconds as 5h47m56.94s. The correct conversion is **05:47:36.94**. The original file is preserved; the generated audit records the correction.

All four runtime headers identify an AMD Ryzen 7 H 255 CPU, Python 3.13.12, Ultralytics 8.4.190, and CPU-only Torch 2.14.1. The scripts request four Torch threads; actual worker count is not independently measured. These training records do not replace matched local inference measurements.

Run section G of `useful_code/yolo_inference_timing.ipynb` to regenerate `outputs_clean/training_costs.csv` and the accounting files under `outputs_clean/training_evidence`. Detection metrics and the frozen test protocol are unaffected. Historical result archives are preserved; their earlier missing-log status predates this supplement. Fusion inference code and historical SVM stage timers remain unavailable.
