# Bird Detection Evaluation: Completed Work and Team Actions

Prepared by Mengyu Liu for the COMP9517 project team. Updated 29 October 2026.

**The YOLO baseline and delivered full-image+slices comparison are evaluated.** Fusion helps small objects and high-count scenes, with a false-positive cost. This report replaces the earlier baseline-only progress update. SVM comparisons, controlled slicing ablations, matched fusion timing, robustness and final testing remain pending.

**For discussion:** retain confidence 0.25 for the shared table; keep validation max-F1 points separate. Review the annotation discrepancy, obtain fusion code and a same-environment full control, and collect both SVM detection packages.

## 1. Completed work and current limits

| Workstream | Completed and checked | Pending |
| --- | --- | --- |
| Evaluation core | One bird class, score-ordered one-to-one IoU >=0.5 matching, 101-point AP50, P/R/F1 and TP/FP/FN; 10 original synthetic checks pass | Independent reference-evaluator comparison |
| Full-image YOLO | 291 validation images, 1,843 GT, PR/per-image statistics and actual case examples | Annotation review |
| Actual full-image timing | Apple M5 CPU, 4 threads, batch=1; 5 warmups, 3 passes; raw samples and accuracy re-evaluation saved | Same-protocol fusion timing |
| Thresholds and groups | Score-boundary sweeps, frozen training-derived size/count groups and joint Recall | Final objective and frozen test thresholds |
| Full/fusion comparison | Imported teammate outputs validated and re-evaluated on the identical split/GT; reported weight SHA agrees | Local fusion inference rerun and controlled full baseline |
| Paired diagnostics | Per-GT gains/losses, per-image changes, counting/overlap errors, 1,000 paired-image bootstrap resamples (seed 42) | Causal attribution and robustness experiments |
| Handoff | English notebooks/reports; five quantitative comparison figures, three paired cases, CSV/JSON and hashes | Traditional methods and final group conclusions |

Accuracy calculations and comparison exports were executed successfully. This documentation update reuses saved results and does not replace the actual CPU timing record. The fusion inference implementation was not run locally.

## 2. Main comparison and interpretation

| Metric | Full image | Full image + slices | Fusion minus full |
| --- | ---: | ---: | ---: |
| AP50 / mAP@0.5 | 85.94% | 86.76% | +0.82 pp |
| Precision at 0.25 | 74.41% | 71.37% | -3.05 pp |
| Recall at 0.25 | 85.84% | 89.26% | +3.42 pp |
| F1 at 0.25 | 79.72% | 79.32% | -0.40 pp |
| TP | 1582 | 1645 | +63 |
| FP | 544 | 660 | +116 |
| FN | 261 | 198 | -63 |
| FP/image | 1.869 | 2.268 | +0.399 |
| Count MAE | 1.385 | 1.773 | +0.388 |
| Count RMSE | 3.898 | 3.814 | -0.084 |

AP50 uses all exported candidates at floor 0.001. P/R/F1 and TP/FP/FN use confidence >=0.25. Both use IoU >=0.5 and max_det=1000 per original image. One bird class means AP50 equals mAP@0.5. All current results are validation results against supplied labels.

**Interpretation:** net +63 TP comprises **92 newly matched GT and 29 lost matches**. There are 31 images with a net TP gain and 17 with a net TP loss; 100 images have more FP. Higher overall Recall does not mean every scene improves. Count MAE worsens while RMSE slightly improves; counting is a secondary diagnostic.

![Overall, size and count visual comparison tables](../yolo_full_vs_hybrid/comparison_tables.png)

## 3. Threshold tradeoffs

| Method and policy | Confidence | Precision | Recall | F1 | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: | --- |
| Full, shared | 0.25 | 74.41% | 85.84% | 79.72% | 1582 / 544 / 261 |
| Fusion, shared | 0.25 | 71.37% | 89.26% | 79.32% | 1645 / 660 / 198 |
| Full, validation max-F1 | 0.386681 | 86.46% | 80.74% | 83.50% | 1488 / 233 / 355 |
| Fusion, validation max-F1 | 0.409707 | 82.47% | 84.48% | 83.46% | 1557 / 331 / 286 |

Full-image max-F1 removes 311 FP but adds 94 FN relative to 0.25; 56 added misses are small objects. Maximum F1 is nearly equal between methods. Neither a higher threshold nor fusion solves every tradeoff.

Keep 0.25 in the primary comparison. Exact thresholds preserve tied-score groups and are saved in CSV. Validation-selected maxima are not independent test performance. Choose a Recall/FP objective, freeze settings on validation, then evaluate the untouched final test split.

![PR, F1 and confidence tradeoffs](../yolo_full_vs_hybrid/pr_threshold_comparison.png)

## 4. Size, count and joint analysis

| Relative GT size | GT | Full Recall | Fusion Recall | Change |
| --- | ---: | ---: | ---: | ---: |
| Small | 634 | 76.18% | 86.12% | +9.94 pp |
| Medium | 657 | 87.37% | 88.13% | +0.76 pp |
| Large | 552 | 95.11% | 94.20% | -0.91 pp |

| GT/image | Images | GT | Full AP50 | Fusion AP50 | Full Recall | Fusion Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty (0) | 33 | 0 | N/A | N/A | N/A | N/A |
| Low (1–4) | 143 | 301 | 94.53% | 91.00% | 94.35% | 93.36% |
| Medium (5–16) | 91 | 752 | 87.83% | 87.90% | 86.30% | 87.50% |
| High (>16) | 24 | 790 | 82.88% | 88.91% | 82.15% | 89.37% |

The main observed gains are small-object Recall (+9.94 pp) and high-count AP50 (+6.03 pp). Low-count AP50 falls by 3.53 pp. Net TP changes by size are +63, +5 and -5.

Size uses normalized GT box area with training-derived boundaries 0.003762167178999999 and 0.017022023607333327. These are dataset-relative categories, not COCO pixel-size groups. Count groups reuse training positive-image quantiles. Count is a density proxy, not objects per pixel. Size Recall uses global matching; unmatched predictions are not assigned artificial GT sizes for Precision/AP.

High-count scenes also contain many small objects. Small/high-count Recall rises from 371/483=76.81% to 425/483=87.99%. Small/low-count contains only nine GT. Joint cells with fewer than 30 GT are marked; aggregate differences do not establish density as an independent cause.

![Subgroup gains, FP workload and gained/lost GT](../yolo_full_vs_hybrid/subgroup_comparison.png)

![Joint size/count Recall and differences](../yolo_full_vs_hybrid/size_count_heatmap_comparison.png)

## 5. Paired success, regression and annotation cases

| Case | Full TP / FP / FN | Fusion TP / FP / FN | Discussion |
| --- | --- | --- | --- |
| 1604, 47 GT | 21 / 6 / 26 | 36 / 9 / 11 | Largest net TP gain; distant birds recovered, three more FP |
| 1497, 4 GT | 3 / 1 / 1 | 0 / 4 / 4 | Most lost full-only matches; predicted bird boxes fail localization criterion |
| 1435, empty supplied GT | 0 / 16 / 0 | 0 / 17 / 0 | Visible birds conflict with empty GT; requires annotation review |

Selection rules are saved in selected_cases.json. Examples illustrate behavior, not scene frequency. Each figure shows the same supplied GT, full and fusion image side by side at the shared threshold.

![Dense-scene improvement: GT, full and fusion](../yolo_full_vs_hybrid/case_largest_tp_gain.png)

![Localization regression: GT, full and fusion](../yolo_full_vs_hybrid/case_lost_matches.png)

In 1497, fusion still predicts birds, but tighter boxes have best-GT IoUs 0.488, 0.432, 0.457 and 0.305, all below 0.5. This identifies a localization/box-extent issue in final outputs. Intermediate boxes are needed to determine whether restoration, edge filtering or merge selection caused it.

| Unmatched prediction geometry | Full FP | Fusion FP |
| --- | ---: | ---: |
| No supplied GT in image | 27 | 48 |
| Best GT IoU <0.1 | 131 | 295 |
| Best GT IoU 0.1–<0.5 | 237 | 280 |
| Best GT IoU >=0.5, still unmatched | 149 | 37 |

These bins reconcile with FP totals but are descriptive, not causal labels. High-overlap boxes can remain unmatched through one-to-one assignment competition; low-overlap predictions can include unannotated birds. The FP rise should not simply be called more duplicates.

![Annotation audit: GT, full and fusion](../yolo_full_vs_hybrid/case_annotation_audit.png)

Empty-GT images produce 27/48 full/fusion FP, with predictions in 7/33 versus 18/33 images. Image 1435 alone contributes 16/17 FP. These are current-label results, not verified bird-free-scene false-alarm rates. No images/labels were removed or changed. Review all 33 empty labels; version any agreed revision and re-evaluate every method consistently.

## 6. Uncertainty and limits on claims

| Fusion minus full | Point | Paired-image bootstrap 95% interval |
| --- | ---: | --- |
| AP50 | +0.819 pp | [-1.005, +2.384] pp |
| Recall at 0.25 | +3.418 pp | [+1.500, +5.449] pp |
| F1 at 0.25 | -0.402 pp | [-2.794, +1.564] pp |
| FP/image | +0.399 | [+0.096, +0.701] |

The same whole-image samples are used for both methods (1,000 resamples, seed 42). AP's interval includes zero; do not claim a statistically established overall AP gain. Intervals condition on fixed predictions/current labels and omit training-seed, threshold-selection, annotation and potential scene-cluster uncertainty. Subgroups are descriptive without multiplicity-adjusted tests.

Local best.pt SHA matches the fusion declaration; a CSV cannot independently prove generating weights. Ultralytics differs (full 8.4.190, fusion 8.4.191), and fusion adds tiles, edge filtering and merge NMS=0.5. Fusion metadata reports 26,197 full-branch candidates versus 26,037 in the pinned baseline. This is a delivered-system comparison with matching reported weights, not a one-variable slicing ablation.

Here hybrid/fusion means **YOLO full+slices**, distinct from hybrid-kernel SVM. Whether the implementation uses SAHI or custom slicing still needs confirmation.

## 7. Timing: measured versus imported

| Record | Value | Evidence |
| --- | --- | --- |
| Local full mean / median / P95 | 18.54 / 17.74 / 20.52 ms/image | Apple M5 CPU, 4 threads, batch=1; 5 warmups, 3 passes |
| Local full mean complete pass | 5.395 s for 291 images | Preloaded RGB through preprocessing, inference, NMS and CPU conversion |
| Local full sequential throughput | 53.94 original images/s | Disk/model load, warmup, evaluation, plotting and export excluded |
| Imported fusion export | 166.379 s; 571.75 ms/original image | One teammate export run; device and detailed I/O boundary not supplied |
| Imported full branch / tiles / merge | 15.772 / 148.673 / 0.166 s | Components on the same exporter machine/run; warmup excluded |
| Matched local fusion latency | Pending | Needs runnable code and shared protocol |

The exporter total/full-branch ratio is 10.55x, useful as component context rather than a repeated standalone benchmark. Do not divide 571.75 by local 18.54 to claim a speed ratio. An earlier full run averaged 25.07 ms/image and is kept separately; retain repeated measurements and host conditions.

Training time is approximately 5.794 hours reconstructed from logs, still requiring trainer confirmation of hardware, resumed sessions and complete wall time.

![Paired uncertainty and fusion exporter timing](../yolo_full_vs_hybrid/uncertainty_and_timing_context.png)

![Previously measured full-image accuracy and CPU timing](baseline_metrics_and_timing_table.png)

## 8. Required teammate handoffs

| Owner | Next handoff | Purpose |
| --- | --- | --- |
| Yichen Li, YOLO trainer | Label/version review; training wall time/hardware; standalone full control in fusion environment | Resolve data/cost uncertainty and isolate inference changes |
| Fusion owner | Code/commit, environment/device, batch/threads, timing boundary, restoration/edge/merge policies and pre-merge boxes | Reproduce fusion, diagnose losses and benchmark complete pipeline |
| Ce Zhang, SVM/PSO | Ordinary and hybrid-kernel+PSO full-image boxes, score definitions, parameters/seeds, separate training/search times | Complete detection-level accuracy/cost comparison |
| Traditional pipeline owner | All-image manifest, original-pixel boxes, HOG/window/scale/stride/negatives/NMS and runnable inference | Include proposal generation and features in system evaluation |
| Mengyu Liu, evaluator | Coordinate annotation record; ingest SVM outputs; adapt score loader; matched timing, reference check and robustness | Finish common comparison and final analysis |

Every detector needs an all-image manifest including zero-prediction images, prediction rows with image_id/class_id/confidence/x1/y1/x2/y2, and metadata covering split/version, weight hash, score definition, floor, NMS/merge, caps and environment. SVM margins may be outside [0,1]; the current YOLO range check needs an adapter. AP requires consistent ranking, not probability calibration. Avoid per-image score normalization; document threshold policies.

## 9. Working schedule and meeting checklist

| Priority | Work and acceptance evidence | Owner(s) | Working target |
| --- | --- | --- | --- |
| P0 | Review 1435/all empty GT; record shared data version/policy | Trainer + evaluator | Next meeting |
| P0 | Fusion implementation/environment, same-environment full control and both SVM packages | Method owners | 1 November |
| P1 | Same-host full/fusion timing with matched boundaries, warmup/repeats and mean/median/P95 | Inference owners + evaluator | 1–8 November |
| P1 | Controlled full-only/tiles-only/fusion and kernel/PSO ablations; localization investigation | Method owners + evaluator | 8 November |
| P1 | Clean plus three predefined blur levels, fresh predictions, AP loss/small Recall; reference check | Evaluator | 8 November |
| P1 | Freeze data/configuration/thresholds, independent final test, report/video consistency | Whole team | 9–15 November |

Confirm these internal targets with owners. The earlier tiles-only package has a different per-tile cap and is not a clean fusion ablation. Vary tile size, overlap, merge IoU or edge filtering one at a time. For SVM, hybrid-without-PSO helps distinguish kernel and search contributions. New preprocessing/NMS/slicing conditions need fresh predictions or appropriate pre-NMS outputs.

**Robustness is planned, not completed.** Record blur severities, shared image IDs, unchanged GT geometry, fixed models/thresholds and fresh predictions in every condition. Finish one corruption study before adding more.

- Name one owner/deadline per missing handoff.
- Agree data version, AP/matching/cap and score protocols.
- Choose maximum F1 or a Recall/FP requirement before threshold freeze.
- Confirm benchmark device, batch/threads, boundary, warmup and repeats.
- Choose the ablation matrix and intermediate-box localization checks.
- Assign the final freeze and untouched test execution; do not tune on test data.

## 10. Files and reproduction

- [Project README](../../README.md): completion checklist, rerun guide and shareable message.
- [Detailed comparison report](../yolo_full_vs_hybrid/FULL_VS_HYBRID_REPORT_EN.md), [consolidated results](../yolo_full_vs_hybrid/comparison_summary.json) and [input provenance](../yolo_full_vs_hybrid/input_provenance.json).
- [Overall CSV](../yolo_full_vs_hybrid/overall_metrics.csv), [paired-image changes](../yolo_full_vs_hybrid/paired_image_changes.csv), [bootstrap intervals](../yolo_full_vs_hybrid/paired_bootstrap_intervals.csv) and [artifact hashes](../yolo_full_vs_hybrid/artifact_manifest.csv).
- [Frozen groups](threshold_size_density/group_definitions.json), [baseline subgroup report](threshold_size_density/ANALYSIS_REPORT_EN.md) and [baseline timing report](TIMING_REPORT_EN.md).
- yolo_baseline_visualizations.ipynb: baseline figures and independent display of the latest saved comparison.
- yolo_inference_timing.ipynb: optional CPU timing, then independent saved-prediction evaluation through final HTML export.
- yolo_threshold_size_density.ipynb: offline baseline threshold/group computation; original evaluator remains in the external source handoff.

Reading this HTML requires no dataset, kernel or separate figures. Reproduction needs dataset images/labels, local weights, pinned full run 20261029_150832, staged fusion package and frozen groups; update paths on another computer. Run only the independent comparison section to re-evaluate saved predictions. Original export has 26,038 candidates versus 26,037 in the pinned timing run; counts match at 0.25 and AP differs by about 5.7e-8. Preserve provenance for both.

## Short message to share

> The YOLO baseline and full-image+slices comparison are complete, with plots, paired cases and reproducible exports. Fusion raises small-object Recall from 76.18% to 86.12% and overall Recall from 85.84% to 89.26%, but FP rises from 544 to 660 and F1 slightly decreases. Overall AP rises by 0.82 pp, with a bootstrap interval including zero. Please review the label discrepancy, provide SVM prediction packages, and supply fusion code/environment plus a same-environment full control so we can finish fair timing, ablations and robustness. Current results are validation results; final testing remains pending.
