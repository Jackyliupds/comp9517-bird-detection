# Frozen P2 versus HOG + PSO-SVM final test

This two-method comparison is separate from the original four-method results and H–K. It uses the official 240 test images and 1,518 annotated birds.

| Method | AP50 | Precision | Recall | F1 | TP | FP | FN | Small TP/GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n + P2 | 86.17% | 78.80% | 82.74% | 80.72% | 1256 | 338 | 262 | 19/48 |
| HOG + PSO-SVM | 3.48% | 9.31% | 5.93% | 7.24% | 90 | 877 | 1428 | 0/48 |


![P2 versus PSO-SVM comparison](p2_pso_test_comparison.png)

## Evaluation and provenance

- Same score-first, one-to-one matching at IoU ≥0.5, 101-point AP50 and score-ranked top-300 cap per original image.
- P2 confidence 0.25 was fixed during validation. PSO-SVM margin 0.9974829759840524 comes from its archived validation calibration. The threshold-selection procedures and score scales differ; no test-set threshold search was performed.
- AP50 uses all retained ranked scores. P2 exports keep scores down to confidence 0.001, native NMS IoU 0.7, native max_det 1,000 and input size 512.
- Small targets have pixel box area <256. There are 48 such test GT; P2 detects 19, PSO-SVM zero. This differs from the training-area tertiles in the original comparison and H–K.
- The P2 checkpoint from the teammate handoff was exported once on the local CPU. The PSO-SVM predictions were reused after verifying their hashes, model identity, complete image list, all image/label hashes and frozen protocol. The original PSO-SVM metrics reproduce exactly.
- Historical PSO-SVM test results were previously exposed. This is not a claim that the whole test set was untouched. No matched latency benchmark is available; export wall time is not detector latency.

## Reproduce the table and figure

Open [the main notebook](../../useful_code/bird_detection_experiments.ipynb) and run Workflow L. It can run independently from the project root or `useful_code`, after placing the official dataset at the documented path. It verifies packaged raw predictions and regenerates the metrics, PR curves and PNG/SVG plot without model files or new inference.

[Raw P2 CSV and complete image list](../../useful_code/predictions/p2_test/) · [Reused PSO-SVM export and protocol](../../useful_code/predictions/test/) · [Focused checks](../../verification/p2_pso_test_checks.json) · [Original model/exporter handoff](../../input_materials/p2_test_handoff/)

The P2 model SHA-256 is `06e38ef3f99ac8f6ff626d6c0cd683173be93d7ea7917d032427c3637c2948a8`. The checked official image-ID hash is `c65d98ae32d6a925657e53f0f04cbcf0d0b5c8ad5a88d80e6d34274cd81d16cc`.

The earlier [YOLO validation follow-up](https://github.com/Jackyliupds/comp9517-bird-detection/blob/yolo-validation-followup/results/yolo_validation_followup_2026-11-10.md) is a separate 291-image development experiment; its AP50 and T4 latency rows are not mixed into this test table.
