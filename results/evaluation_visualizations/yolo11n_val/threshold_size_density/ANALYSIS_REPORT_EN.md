# YOLO11n confidence threshold size and birds per image analysis

Generated: 2026-10-29T15:45:16.390818+11:00. Source: saved batch=1 predictions from timing run 20261029_150832.
Offline calculation and visualization only: no new training, inference or test-set use. Results use supplied labels; annotation concerns are awaiting review.

## 1. Completed work and checks

- Searched all achievable score thresholds for maximum validation F1, keeping tied scores together and retaining the 0.25 baseline.
- Completed training-derived relative-area groups, image GT-count groups and joint analysis.
- Size Recall uses full-image matching followed by GT grouping. Count-group AP50 is computed on complete images.
- Saved four figures as PNG/SVG, threshold/group CSV files, parameter and source hashes, and result JSON.
- Checks passed: baseline TP/FP/FN and AP50 match the timed record; group counts reconcile with the full set; threshold selection is reproducible.
- These are consistency checks using the original metric logic, not an independent reference-evaluator test. Image dimensions were checked during the earlier timing load.

## 2. Threshold selection improves F1 while increasing misses

| Operating point | Threshold | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.250000000 | 74.41% | 85.84% | 79.72% | 1582 | 544 | 261 |
| Validation max-F1 | 0.386681020 | 86.46% | 80.74% | 83.50% | 1488 | 233 | 355 |

The exact selected threshold is **0.3866810202598572**, saved at full precision in threshold_selection.json. Displayed values are rounded.
F1 increases by **3.78 percentage points**, removing **311** FP while adding **94** FN.
Of the additional FN, **56** are small objects. Small-object Recall falls from 76.18% to 67.35%.
This is a candidate operating point for reducing unmatched predictions while accepting a recall loss, rather than a universal improvement. If small-bird detection is the priority, specify the recall objective and retain the baseline comparison.
Full-ranking AP50 remains 0.859394395. Only the operating threshold for P/R/F1 changed; the export and NMS did not. This does not demonstrate an AP improvement.
Maximum F1 was selected on the same validation set and is subject to selection bias. The model and main result table have not automatically adopted this threshold; independent test evaluation is required after freezing settings.
Under the current convention, Precision is zero when there are no predictions, which explains the drop at the right end of the curve.

[Threshold figure](threshold_analysis.png), [operating-point table](threshold_operating_points.csv), and [full curve](threshold_sweep.csv).

## 3. Small objects contribute disproportionately to missed targets

The 1,369 training images contain 8,663 annotated objects. Groups use tertiles of normalized box area bw*bh:

- Small: area <= 0.003762167179, or 0.376217% of original image area.
- Medium:0.003762167179 < area <= 0.0170220236073.
- Large: area > 0.0170220236073; the upper boundary above corresponds to 1.702202% of original image area.

This measures size relative to the original image, not COCO absolute-pixel categories or effective pixels after letterboxing. All methods must reuse the same group definitions.

| Size | GT count | Recall at 0.25 | FN at 0.25 | Recall at validation max-F1 | FN at validation max-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| small | 634 | 76.18% | 151 | 67.35% | 207 |
| medium | 657 | 87.37% | 83 | 84.47% | 102 |
| large | 552 | 95.11% | 27 | 91.67% | 46 |

Small objects represent **34.40%** of GT but **57.85%** of baseline FN. This motivates sliced/higher-resolution experiments without proving that they will succeed.
Subgroup Precision/AP are not computed here: removing out-of-group GT would incorrectly penalize correct detections. Reported values are GT Recall after full-image one-to-one matching.

[Size figure](size_recall_analysis.png) and [size table](size_recall.csv).

## 4. High-count groups perform worse in aggregate with different size composition

Boundaries use the median and P90 of positive training-image GT counts: Low=1-4, Medium=5-16, High>16. Empty GT=0 is separate.
Bird count per image is a density proxy, not physical spatial density or an occlusion measure.

| Group | Images | GT count | AP50 | Recall at 0.25 | FP per image at 0.25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| empty | 33 | 0 | N/A | N/A | 0.818 |
| low | 143 | 301 | 94.53% | 94.35% | 0.538 |
| medium | 91 | 752 | 87.83% | 86.30% | 1.890 |
| high | 24 | 790 | 82.88% | 82.15% | 11.167 |

The high-count group contains 24 images, **8.25%** of the split, but **42.86%** of GT and **54.02%** of baseline FN.
Low versus High AP50 is 94.53% versus 82.88%; Recall is 94.35% versus 82.15%. More FP per image in High also accompanies more objects, so FP/image alone does not establish the cause.
Empty-GT AP/Recall are undefined. FP in this group means unmatched predictions under supplied labels. Birds are visible in empty-label image 1435, so empty labels cannot be assumed to mean genuinely bird-free scenes.
A simple or weighted average of subgroup AP values does not recover full-ranking AP.

[Count-group figure](density_analysis.png) and [count-group table](density_metrics.csv).

## 5. Joint size and count analysis separates association from explanation

Small objects make up **61.14%** of High GT versus **2.99%** of Low GT. Size composition differs substantially.
Within Small, Medium-count Recall is 75.35% (107/142) and High-count Recall is 76.81% (371/483); there is no simple monotonic decline with count.
Low-by-Small contains only 9 GT (Recall=55.56%). This small cell cannot support a strong conclusion.
We can describe high-count images as harder in aggregate and containing more small objects. We cannot conclude that density independently causes failure or that NMS is the main cause. Stars mark cells with fewer than 30 GT as a descriptive caution, not a significance test.
Objects in the same image are correlated. Future model comparisons can use paired bootstrap resampling of whole images and report confidence intervals.

[Joint heatmap](size_density_recall_heatmap.png) and [joint table](size_density_recall.csv).

## 6. Discussion paragraph for the project report

> Under the current validation annotations, the YOLO11n full-image baseline achieves AP50=85.94%. At threshold 0.25, small/medium/large relative-size Recall is 76.18%, 87.37% and 95.11%, with small objects contributing disproportionately to misses. High-count AP50 is lower than low-count AP50, but the high-count group also contains a larger fraction of small objects; joint statistics do not establish an independent density effect. Maximum validation F1 occurs near 0.3867, increasing F1 from 79.72% to 83.50% while adding 94 FN. Shared groups will next be used to compare sliced and traditional methods in terms of small-object Recall, unmatched predictions and computation. Annotation concerns remain relevant to threshold selection and interpretation.

## 7. Next actions

1. Review image 1435 and the other empty-label images, then freeze a shared data version. If labels change, apply one agreed policy and re-evaluate all methods.
2. Retain the 0.25 baseline and agree the threshold-selection objective. Record max-F1 as a validation candidate without automatically changing the model or final-test configuration.
3. Share group_definitions.json with SVM and slicing owners; ingest complete original-image predictions and compare changes in TP/FP/FN on the same GT groups.
4. Test whether slicing or higher effective resolution increases small-object TP, recording duplicate FP and full-image runtime; inspect High-by-Small scenes.
5. Classify all errors into duplicates, localization, background and annotation concerns. NMS explanations require before/after candidates or controlled comparisons.
6. Run blur robustness experiments with fixed models and thresholds; predict on clean images and three corruption levels, comparing AP50 and small-object Recall losses.
7. Freeze configurations and data before independent final testing; current maximum validation F1 is not final generalization performance.

## 8. Files and reproduction

- [Group definitions and source hashes](group_definitions.json) and [full analysis JSON](analysis_summary.json).
- Figures are saved as 300 dpi PNG and SVG; CSV files preserve unrounded values.
- [Offline analysis notebook](../../../yolo_threshold_size_density.ipynb); run its cells without rerunning timing or model inference.
- This is a single-model development analysis. Cross-method results, ablations and robustness experiments are still pending.
