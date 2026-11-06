# YOLO11n: full-image versus full-image plus sliced inference

Validation comparison | Generated 2026-10-29T17:10:46+11:00

The delivered fusion system improves small-object and high-count-image detection, while adding false positives and reducing precision at the shared threshold. Overall AP50 rises by 0.82 percentage points (pp), but its paired-image bootstrap interval includes zero. These results support a targeted recall benefit; they do not establish a universal improvement or isolate slicing as the cause.

## 1. Completed work and protocol

- Re-evaluated both prediction sets with the same evaluator on all 291 validation images and 1,843 supplied GT boxes. No test images were used.
- Validated image IDs/dimensions, class IDs, coordinate bounds, score range, counts/caps and frozen label hashes. Full-image predictions contain 26,037 candidates; fusion contains 31,079.
- Computed overall, threshold, relative-size, image-count and joint-group metrics, per-image errors, empty-GT behavior and counting errors.
- Tracked each GT between methods, computed 1,000 paired whole-image bootstrap resamples (seed 42), and produced five quantitative figures plus three paired case figures.
- Evaluated the teammate fusion CSVs; fusion inference was not rerun locally. A comparable local fusion latency measurement remains pending.

Both methods use bird class 0, original-image pixel xyxy coordinates, export confidence floor 0.001, model imgsz=512 and max_det=1000 per original image. Matching is score-ordered one-to-one greedy IoU >=0.5. AP50 uses 101-point interpolated precision over the full exported ranking. One class means AP50 equals mAP@0.5. P/R/F1 use confidence >=0.25; AP is not limited to those retained detections.

The full-image source is pinned local run 20261029_150832. It has one fewer low-score candidate than the original trainer export; AP differs by less than 0.0000001 and shared-threshold TP/FP/FN are identical.

The actual local best.pt SHA-256 matches the fusion metadata declaration: 880d2545016010bf058665aaaadb395799028835dd1980dc60797b4edd1d9e5e. This checks the local weights and declaration consistency; the prediction CSV cannot independently prove which weights generated it.

Fusion here means **YOLO full-image pass plus sliced inference and merge**, distinct from hybrid-kernel SVM. Configuration: tile=256, overlap=128, edge_margin=2, tile NMS IoU=0.7, merge NMS IoU=0.5. Metadata reports 2,619 tiles, no tiles at the prediction cap and no final images at the cap.

Control limit: Ultralytics is 8.4.190 for the pinned full-image run and 8.4.191 for fusion. Fusion also changes merge NMS and includes edge filtering. This is a delivered-system comparison with reported matching weights, not a controlled one-variable slicing ablation.

## 2. Overall results at confidence 0.25

| Method | AP50 | Precision | Recall | F1 | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full image | 85.94% | 74.41% | 85.84% | 79.72% | 1582 | 544 | 261 |
| Full image + slices | 86.76% | 71.37% | 89.26% | 79.32% | 1645 | 660 | 198 |

Fusion minus full: AP50 +0.82 pp; precision -3.05 pp; Recall +3.42 pp; F1 -0.40 pp; TP +63; FP +116; FN -63. The net TP gain consists of **92 newly matched GT objects and 29 previously matched objects lost**. More Recall does not mean every image improves.

| Method | FP/image | FP on 33 empty-GT images | Empty-GT images with predictions | Count MAE | Count RMSE | Mean count bias |
| --- | --- | --- | --- | --- | --- | --- |
| Full image | 1.869 | 27 | 7/33 | 1.385 | 3.898 | +0.973 |
| Full image + slices | 2.268 | 48 | 18/33 | 1.773 | 3.814 | +1.588 |

Count estimates use the number of retained boxes. Fusion slightly reduces RMSE but increases MAE and positive count bias. Counting is a secondary diagnostic for this detection task. Empty-GT statistics depend on potentially incomplete annotations.

![Overall visual comparison table](comparison_tables.png)

## 3. Threshold choice

| Method | Validation max-F1 threshold | Precision | Recall | F1 | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full image | 0.386681 | 86.46% | 80.74% | 83.50% | 1488 | 233 | 355 |
| Full image + slices | 0.409707 | 82.47% | 84.48% | 83.46% | 1557 | 331 | 286 |

These maxima use all unique score boundaries and retain tied-score groups together. They are validation-selected candidates, not independent test results. Keep the shared 0.25 table as the primary comparison. Maximum F1 is nearly equal (83.50% versus 83.46%), so fusion has not demonstrated a better balanced operating point on this validation set.

AP50 compares ranking quality; Recall/FN measure missed annotated birds; precision/FP measure review workload; F1 summarizes one balanced threshold. Choose an objective, freeze configuration and threshold on validation, then evaluate the frozen choice on an untouched test split.

![PR and threshold comparison](pr_threshold_comparison.png)

## 4. Size and count analysis

| Relative GT size | GT count | Full Recall | Fusion Recall | Recall change |
| --- | --- | --- | --- | --- |
| small | 634 | 76.18% | 86.12% | +9.94 pp |
| medium | 657 | 87.37% | 88.13% | +0.76 pp |
| large | 552 | 95.11% | 94.20% | -0.91 pp |

Size uses normalized GT box area and training-label tertiles: small <= 0.003762167; medium up to 0.017022024; large above that. These are dataset-relative categories, not COCO pixel-area categories. Size Recall uses shared global matching. Size-specific AP/precision are not claimed because unmatched predictions have no GT size.

| GT birds per image | Images | GT | Full AP50 | Fusion AP50 | Full Recall | Fusion Recall |
| --- | --- | --- | --- | --- | --- | --- |
| empty | 33 | 0 | N/A | N/A | N/A | N/A |
| low | 143 | 301 | 94.53% | 91.00% | 94.35% | 93.36% |
| medium | 91 | 752 | 87.83% | 87.90% | 86.30% | 87.50% |
| high | 24 | 790 | 82.88% | 88.91% | 82.15% | 89.37% |

Count groups are empty=0, low=1-4, medium=5-16 and high=>16, fixed from training statistics. Count is a density proxy, not objects per pixel. High-count AP50 improves by 6.03 pp; low-count AP50 falls by 3.53 pp. Small-object Recall improves by 9.94 pp; large-object Recall falls by 0.91 pp. Net TP gains by size are small +63, medium +5, large -5.

The joint analysis checks whether size effects concentrate in high-count images. Small/high-count Recall is 371/483=76.81% versus 425/483=87.99%. Cells with fewer than 30 GT objects are marked and should not support broad claims. Group AP uses the full ranking across all images in the group; it is not a mean of per-image AP.

![Size and count comparisons](subgroup_comparison.png)

![Joint size and count Recall](size_count_heatmap_comparison.png)

## 5. Uncertainty and runtime

| Hybrid minus full | Point estimate | Paired bootstrap 95% low | 95% high |
| --- | --- | --- | --- |
| map50_delta_pp | +0.819 | -1.005 | +2.384 |
| recall_delta_pp | +3.418 | +1.500 | +5.449 |
| f1_delta_pp | -0.402 | -2.794 | +1.564 |
| fp_per_image_delta | +0.399 | +0.096 | +0.701 |

AP, Recall and F1 differences use pp; the final row uses FP/image. Both detectors use the same resampled whole images, preserving within-image dependence. AP50 difference interval is [-1.01, +2.38] pp; Recall difference is [+1.50, +5.45] pp. These intervals condition on fixed predictions/current labels. They omit training-seed, threshold-selection, annotation and potential scene-cluster uncertainty. Subgroup results are descriptive, not multiplicity-adjusted significance tests.

| Timing record | Seconds | ms/original image | Device |
| --- | --- | --- | --- |
| Local full-image warmed latency | 5.395 | 18.54 | Apple M5 |
| Hybrid total export wall time | 166.379 | 571.75 | Not supplied |
| Hybrid Full-image branch | 15.772 | 54.20 | Not supplied |
| Hybrid Tile stage | 148.673 | 510.90 | Not supplied |
| Hybrid Merge stage | 0.166 | 0.57 | Not supplied |
| Hybrid Other export overhead | 1.769 | 6.08 | Not supplied |

Local full-image timing: mean 18.54, median 17.74, P95 20.52 ms/image on Apple M5 CPU, 4 threads, batch=1, five warmups and three passes. Boundary: preloaded RGB input to CPU boxes.

Metadata reports 166.379 s fusion export wall time, or 571.75 ms/original image. Its same-export total/full-branch ratio is 10.55x. The exporter says warmup is excluded and components share one machine/run; hardware, I/O boundaries and repeated standalone full-image timing are not supplied. This ratio is exporter context. Dividing 571.75 by local 18.54 is not a fair speed ratio. Local fusion mean/median/P95/throughput remain unmeasured.

![Uncertainty and timing context](uncertainty_and_timing_context.png)

## 6. Success, regression and annotation cases

Cases are selected deterministically using the rules in selected_cases.json. They illustrate behavior, not dataset-wide frequency. Blue boxes are supplied GT; green are TP; orange are unmatched predictions; dashed red are unmatched GT.

**beach_bird_1604.jpg**: Largest net TP gain; ties: more new GT matches, then image ID. Full TP/FP/FN=21/6/26; fusion=36/9/11.

![largest_tp_gain](case_largest_tp_gain.png)

**beach_bird_1497.jpg**: Most full-only GT matches; ties: smaller net TP gain, then image ID. Full TP/FP/FN=3/1/1; fusion=0/4/4.

![lost_matches](case_lost_matches.png)

**beach_bird_1435.jpg**: Previously flagged visible-bird image with an empty supplied GT file. Full TP/FP/FN=0/16/0; fusion=0/17/0.

![annotation_audit](case_annotation_audit.png)

In 1604, fusion recovers many distant birds (TP 21 to 36), adding three FP. In 1497, birds still have predictions, but fusion boxes are tighter than the supplied GT and fail IoU=0.5. A detection-metric miss can therefore be a box-localization failure, rather than an absent prediction.

| Regression image | Method | GT index | Matched | Best IoU of retained predictions |
| --- | --- | --- | --- | --- |
| beach_bird_1497.jpg | Full image | 0 | 1 | 0.667 |
| beach_bird_1497.jpg | Full image | 1 | 1 | 0.518 |
| beach_bird_1497.jpg | Full image | 2 | 1 | 0.510 |
| beach_bird_1497.jpg | Full image | 3 | 0 | 0.374 |
| beach_bird_1497.jpg | Full image + slices | 0 | 0 | 0.488 |
| beach_bird_1497.jpg | Full image + slices | 1 | 0 | 0.432 |
| beach_bird_1497.jpg | Full image + slices | 2 | 0 | 0.457 |
| beach_bird_1497.jpg | Full image + slices | 3 | 0 | 0.305 |

Overlap diagnostics separate unmatched boxes with no supplied GT, best IoU <0.1, best IoU 0.1-0.5 and best IoU >=0.5. These are geometry bins, not causal error labels. Overlap >=0.5 can remain unmatched through assignment competition; low overlap may include unannotated birds. Final CSVs alone cannot identify the failing pipeline component.

| Overlap bin | Full FP | Fusion FP | Full FN | Fusion FN |
| --- | --- | --- | --- | --- |
| no_supplied_gt | 27 | 48 | 0 | 0 |
| overlap_below_0.1 | 131 | 295 | 66 | 28 |
| partial_overlap_0.1_to_0.5 | 237 | 280 | 181 | 148 |
| overlap_ge_0.5_unmatched | 149 | 37 | 14 | 22 |

For current labels, unmatched predictions with best GT IoU below 0.1 increase from 131 to 295, while unmatched predictions with IoU >=0.5 decrease from 149 to 37. Therefore the higher FP total should not simply be described as more duplicate boxes; the geometry breakdown and annotation audit matter.

Image 1435 clearly contains birds but has an empty supplied GT file. Its 16/17 retained predictions count as FP under current labels. All images/labels remain in the primary evaluation. Ask the team to audit this; document any agreed revision as a new dataset version and rerun every method consistently.

## 7. Next work and teammate feedback

1. **Fusion teammate:** provide runnable code/commit, exact environment, hardware/device, batch/threads, image loading boundary and GPU synchronization if applicable. Confirm coordinate restoration, edge filtering and merge policies. Attach weights SHA and exact manifests.
2. **YOLO trainer:** provide a standalone full-image control in the same software/environment as fusion, plus pre-merge full-branch predictions. The reported full-branch count (26,197) differs from the pinned baseline (26,037), so one-variable equivalence is not established.
3. **Ablation:** compare full only, tiles only and full+tiles with matched caps/software. The earlier pure-sliced package used a different per-tile cap, so it is not a clean fusion ablation. Vary one factor at a time: tile size, overlap, merge IoU or edge filtering. Record AP50, small Recall, low-count AP, FP and full original-image latency.
4. **Localization:** inspect lost-match images such as 1497. Save boxes before/after restoration, filtering and merge; measure IoU and width/height ratios. Add IoU=0.75 sensitivity as a secondary analysis while retaining required AP50.
5. **Matched timing:** run both systems on the same machine and preloaded images with matched batch/threads, warmup and repeated passes. Include every tile, restoration, filtering and merge. Report mean/median/P95, full-pass time and throughput per original image; separate export/disk time.
6. **Labels and final result:** audit empty-GT anomalies, choose the recall/FP objective, freeze configuration/threshold using validation and evaluate once on untouched test data.
7. **SVM teammates:** supply ordinary and hybrid-kernel+PSO full-image predictions on these same images, raw decision scores, coordinate conventions, NMS/caps and separate detection/search times. SVM decision scores need not share YOLO confidence calibration; compare AP and explicitly label operating-threshold policies.

Meeting checklist: agree frozen evaluation protocol; assign label-audit ownership; obtain fusion code/environment; assign same-environment full control and timing; choose a small ablation matrix; agree threshold objective and untouched final test procedure.

## 8. Rerun instructions and deliverables

Open yolo_inference_timing.ipynb. To reproduce this offline comparison, start at the independent full-image/fusion comparison setup and run through the final HTML-export cell in order. The earlier real CPU-inference section is optional and creates a new timing run. Inputs: pinned full predictions, staged team_handoffs/yolo11n_full_plus_sliced_20261029 package, validation images/labels, local best.pt and frozen group_definitions.json.

Use comparison_tables.png for the main result slide; subgroup_comparison.png and size_count_heatmap_comparison.png for improvement analysis; pr_threshold_comparison.png for thresholds; uncertainty_and_timing_context.png for uncertainty/runtime context; and the three case PNGs for discussion. Quantitative plots also have SVG files.

CSV exports contain overall, threshold, size/count/joint, per-image and per-GT metrics, bootstrap samples/intervals, timing context and overlap diagnostics. comparison_summary.json consolidates computed results; input_provenance.json records sources/protocol; selected_cases.json records example selection. FULL_VS_HYBRID_REPORT_EN.html embeds all figures for sharing.
