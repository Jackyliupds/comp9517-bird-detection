# P2 results and report figures

Current revision: PSO-SVM versus P2; slicing/adaptive fusion are validation studies only.

## Main validation (203 images, 1,436 GT)

| Method | AP50 | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| HOG + PSO-SVM | 3.70% | 10.44% | 6.48% | 7.99% | 93 | 798 | 1343 |
| YOLO11n + P2 | 85.71% | 78.08% | 82.10% | 80.04% | 1179 | 331 | 257 |
| YOLO11n + P2 + slices | 85.84% | 84.51% | 82.03% | 83.25% | 1178 | 216 | 258 |

Main P2 confidence 0.25; PSO margin 0.9974829759840524; fusion confidence selected on 64 calibration images. AP uses retained rankings; TP/FP differences also reflect the different operating thresholds.

![Validation overview](validation/validation_comparison.png)

![Fixed-area target recall](validation/target_size_recall.png)

## H: P2 adaptive slicing

The new count cutoff is **16**, using P2 count at confidence 0.25. Fusion is selected for **25/203** comparison images. All three H output thresholds are separately recalibrated on 64 calibration images.

| Policy | AP50 | Precision | Recall | TP | FP |
|---|---:|---:|---:|---:|---:|
| P2 full image | 85.71% | 84.39% | 79.46% | 1141 | 211 |
| P2 + always-on slices | 85.84% | 84.51% | 82.03% | 1178 | 216 |
| P2 + adaptive slices | 86.93% | 92.35% | 74.03% | 1063 | 88 |

![H adaptive comparison](adaptive_fusion/adaptive_comparison.png)

## I: Stability and blur

The gate is frozen before blur. These are 48 development images, not the full validation distribution. Small means box area <256 pixel². Clean routing is a diagnostic intervention using identical blurred predictions.

![Gate stability](adaptive_followup/stability/gate_stability.png)

![Fixed P2 blur](adaptive_followup/blur/adaptive_blur.png)

## J: Newly selected P2 failure

Selected image: **beach_bird_1548.jpg**. Selection uses the greatest full-minus-fusion TP loss among comparison images with 1–4 GT. Native traces and exact production/NMS reconstruction checks are saved; this is one selected case.

Merge-NMS lost full-image correct targets: [1]. Confirmed higher-score, lower-GT-IoU tile suppressions: [1].

![P2 full versus slices](nms_attribution/p2_full_vs_fusion.png)

![P2 NMS attribution](nms_attribution/p2_nms_attribution.png)

## K: Strong blur

Endpoint accounting uses 586 GT, including 62 small targets. Lost clean TPs and newly gained blurred TPs are reconciled separately. Retained-output categories do not establish raw proposal or feature causes.

![Strong-blur explanation](strong_blur_cases/strong_blur_failure_summary.png)

![small_target_collapse: beach_bird_1373](strong_blur_cases/beach_bird_1373_zoom.png)

![routing_change_tp_benefit: beach_bird_1393](strong_blur_cases/beach_bird_1393_zoom.png)

![routing_change_ap_harm: beach_bird_1640](strong_blur_cases/beach_bird_1640_zoom.png)

## Timing and formal test

New matched CPU timing uses 48 identical images, three passes and five warmups. Read/decode and complete detection are included; loading and writes are excluded.

![CPU timing](timing/matched_latency.png)

The formal 240-image test reuses the completed frozen P2/PSO predictions; no new test inference or tuning.

![Frozen test](test/p2_pso_test_comparison.png)

## Suggested captions

**Validation:** Detection results on 203 validation comparison images. AP50 uses score-ordered matching at IoU ≥0.5 and at most 300 detections per image. Operating thresholds are stated separately for each method.

**H:** P2 full-image, always-on slicing and adaptive slicing on the validation comparison cohort. The count cutoff and output thresholds were selected on 64 calibration images and held fixed for comparison.

**I:** P2 robustness to Gaussian blur on a fixed 48-image validation subset. The gate and confidence thresholds remain unchanged; small targets have area <256 pixel². Clean routing is diagnostic only.

**J:** Native P2 candidate and merge-NMS trace for a selected validation image. Boxes and scores are held fixed in the NMS intervention; native per-pass NMS occurs before the recorded trace.

**K:** Retained-output categories for clean matches lost under sigma-3 blur. Selected shared-region examples explain score, localization and routing changes; image counts refer to the complete image.

These studies remain exploratory: checkpoint selection used validation, and historical test results were already seen. Original-YOLO conclusions and size-tertile figures must not be mixed into this revision.
