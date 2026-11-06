# Mengyu Liu: Unified Evaluation and Analysis Action Summary

Updated: 2026-10-29. Includes measured CPU timing, threshold analysis, size/count groups and joint analysis. Follow the sequence below; checklist items indicate remaining work.

**Current stage: YOLO validation baseline, CPU inference timing, initial cases, threshold/size/count analysis, visualization and saved outputs are complete. Unified four-method comparison, comprehensive error classification, robustness and ablations are not complete. The highest priorities are reviewing annotation concerns and agreeing a common handoff format with teammates.**

New outputs: [offline analysis report](threshold_size_density/ANALYSIS_REPORT_ZH.md), [threshold figure](threshold_size_density/threshold_analysis.png), [size figure](threshold_size_density/size_recall_analysis.png), [count-group figure](threshold_size_density/density_analysis.png) and [size-by-count heatmap](threshold_size_density/size_density_recall_heatmap.png). The computation entry point is `yolo_threshold_size_density.ipynb` in the project root; inference does not need to be rerun.

- The maximum-validation-F1 threshold is **0.3866810202598572**, giving P/R/F1=**86.46%/80.74%/83.50%**; the original 0.25 baseline is retained.
- Relative to the original operating point, FP decreases by **311** and FN increases by **94**, including **56** additional small-target FN. The operating-threshold change does not change full-ranking AP50.
- Baseline small/medium/large Recall is **76.18%/87.37%/95.11%**. Small targets account for 34.40% of GT and 57.85% of FN.
- AP50 for **1–4 / 5–16 / >16** GT per image is **94.53%/87.83%/82.88%**. Boundaries come from training annotations.
- Small targets account for 61.14% of GT in the high-count group and 2.99% in the low-count group. Joint statistics within size groups do not show a simple monotonic decline with count, so aggregate differences do not establish an independent density effect.
- Results still use the original annotations. Maximum F1 is a validation-development selection; annotation review and independent final testing are not complete.

### Progress overview

| Status | Completed work or current state | Next acceptance criterion |
| --- | --- | --- |
| Complete | YOLO validation baseline: AP50, P/R/F1, TP/FP/FN | Retain as the baseline; integrate other models under the same evaluation protocol |
| Complete | Measured CPU timing, three-pass table, latency chart and combined detection/timing table | Compare other methods on the same device with the same timing boundary |
| Complete | Per-image results and three case figures, with visual layout checked | Add comprehensive error composition and same-image comparisons across methods |
| Partial | Image 1435 has empty GT despite visible birds | Trainer checks the data version; review all 33 empty-label images and record decisions |
| Partial | Ten synthetic checks have recorded passes; operating-point counts reproduced | Cross-check an official/reference evaluator with identical settings |
| Partial | Training time is only a log-based estimate of approximately 5.794 hours | Trainer supplies hardware, resumed-session details and complete timing explanation |
| Incomplete | Integrate SVM, hybrid-kernel+PSO and sliced YOLO for a unified comparison | Four-row results table and overlaid PR curves; do not estimate missing values |
| Complete | YOLO threshold sweep, size/count groups and joint analysis | Four figures, CSVs, shared group parameters and report saved; other methods reuse the definitions |
| Incomplete | Comprehensive FP/FN error classification | Separate background, duplicates, insufficient localization and annotation concerns; quantify composition |
| Incomplete | Blur robustness, improvement ablations and final test | Freeze experimental design/settings; save traceable predictions and results |
| Optional formatting | Combine the three cases into one report figure | Currently three separate figures; merging improves presentation and is not a new experiment |

## Step 1: Identify what is already complete

| Completed work | Evidence / files |
| --- | --- |
| The original evaluation notebook records ten passing synthetic metric checks | Not independent official-evaluator validation; TP/FP/FN were checked again on real data |
| Shared validation matching and metric baseline | 291 images, 1,843 GT and 26,038 AP candidates |
| AP50, P/R and TP/FP/FN; visualization adds derived F1 | [Metrics CSV](baseline_metrics.csv), [data snapshot JSON](visualization_snapshot.json) |
| Metrics and detection-count figure | [PNG](baseline_metrics_and_counts.png), [SVG](baseline_metrics_and_counts.svg) |
| YOLO CPU inference timing and combined detection/timing table | [Combined table](baseline_metrics_and_timing_table.png), [timing chart](inference_timing.png), [timing report](TIMING_REPORT_ZH.md); Apple M5, 4 threads, batch=1, 3×291 measured calls |
| Existing PR curve archived | [PR curve](baseline_pr_curve.png), reusing the saved figure |
| Per-image operating-point results recomputed with the original matching rules | [Per-image metrics CSV](per_image_operating_metrics.csv); aggregate TP/FP/FN match the baseline |
| Success, missed-target and annotation-review cases generated | [Case records](selected_cases.json) and the three figures below |
| Empty-label image statistics and auxiliary counting MAE added | [Analysis JSON](case_analysis.json); values depend on current annotation quality |

**Remaining:** same-device timing for other methods, four-system comparison, complete annotation review, comprehensive error classification, blur/other robustness experiments, final-test evaluation and a reference-evaluator cross-check with identical settings. Timing involved actual YOLO inference; threshold and group analysis read its saved predictions without retraining.

**Timing update:** run `20261029_150832` has mean **18.54 ms/image**, median **17.74 ms/image**, P95 **20.52 ms/image** and mean **5.395 seconds** per 291-image pass. Five warmups preceded three measured passes. Includes preprocessing, inference, NMS and CPU-array conversion; excludes image reading, model loading, warmups and saving. Earlier run `20261029_150705` averaged 25.07 ms/image and remains separate. See the timing report for individual passes and boundaries.

## Step 2: Prioritize the metrics

| Priority | Metric | Question answered | Current status |
| --- | --- | --- | --- |
| Core | AP@0.5 / single-class mAP@0.5 | Detection performance over the complete score ranking; primary model-comparison metric | Available |
| Core | Precision | What fraction of output detections match GT? | Available at confidence≥0.25 |
| Core | Recall | What fraction of annotated birds are recovered, especially small/dense targets? | Available at confidence≥0.25 |
| Auxiliary | F1 | Balance of P/R at a particular operating threshold | Available, derived from TP/FP/FN |
| Explanatory | TP, FP, FN | Does improvement reduce misses or unmatched/duplicate boxes? | Available, including per-image statistics |
| Core | Inference time per original image | What runtime is required for the corresponding accuracy? | YOLO CPU batch=1 measured at mean 18.54 ms/image; other methods pending |
| Core | Training and search time | What are the final-model training cost and PSO/parameter-search cost? | YOLO has only a log-based estimate |
| Detailed | Small-target Recall and density-group results | Do improvements address the difficult scenarios under study? | YOLO complete; other methods pending |
| Detailed | FP per empty-label image and fraction of images with predictions | Background reliability and annotation concerns | Computed; review labels first |
| Optional | AP75 or mAP@0.5:0.95 | Does performance hold under stricter localization requirements? | Pending; does not replace required AP50 |
| Optional | Counting MAE/image | Per-image bird-count error and relevance to ecological counting | Computed; does not replace detection metrics |

Do not use ordinary classification Accuracy or TN-based FPR as the main metrics: this detection workflow does not define a finite, explicit TN set. The 25.59% below is FP/(TP+FP), not FPR.

## Step 3: Interpret the current results

Protocol: val; one bird class; IoU≥0.5; 101-point interpolated AP; at most 1,000 boxes per original image. AP uses all exported candidates at or above the 0.001 export floor; P/R/F1 use confidence≥0.25.

| Metric | Result | Supported interpretation |
| --- | ---: | --- |
| AP50 | 85.94% | Baseline under the current validation labels/protocol; does not yet establish superiority to other methods |
| Precision | 74.41% | 1,582 correct matches among 2,126 predictions after thresholding |
| Recall | 85.84% | 1,582 matches among 1,843 annotated birds |
| F1 | 79.72% | P/R balance at the current threshold |
| FP | 544 | 25.59% of thresholded predictions; separate background, duplicates, insufficient localization and annotation concerns |
| FN | 261 | 14.16% of GT; determine whether misses concentrate in small targets or crowded regions |
| Mean inference latency | 18.54 ms/original image | Apple M5 CPU, 4 threads, batch=1; supports local comparisons under the same protocol |
| Median / P95 latency | 17.74 / 20.52 ms/original image | Typical and slower-sample latency; P95 uses 873 timing samples |
| Mean complete validation-pass time | 5.395 seconds/291 images | Sum of inference times within the specified boundary; excludes reading/loading |

**Current interpretation:** Recall exceeds Precision at this operating point, motivating further FP analysis. The threshold curve confirms that raising the threshold to approximately 0.3867 increases F1 to 83.50%, while Recall falls to 80.74% and small-target Recall to 67.35%. Threshold selection must reflect miss/false-alarm costs. Retain the original baseline pending annotation review and the team's final policy. AP50 does not mean "85.94% of images were classified correctly."

### Additional completed statistics

- Of 33 empty-label images, 7 have predictions at threshold 0.25: **21.21%**.
- Those images contain **27 FP under the supplied labels**, or **0.818 FP per empty-label image**.
- Counting MAE under current labels is **1.385 birds/image**. A correct total count can still contain both FP and FN, so interpret it alongside detection metrics.
- Empty-label images cannot automatically be treated as genuinely bird-free; the case below clearly requires review.

### Discussion paragraph for a draft report

> On 291 validation images, the YOLO11n full-image baseline achieved 85.94% AP50 under the supplied annotations. At confidence threshold 0.25, Precision, Recall and F1 were 74.41%, 85.84% and 79.72%, with 1,582 TP, 544 FP and 261 FN. On an Apple M5 CPU with 4 PyTorch threads and batch=1, three warmed passes yielded mean, median and P95 latencies of 18.54, 17.74 and 20.52 ms per original image. Timing included preprocessing, inference, NMS and CPU-array conversion, excluding reading, loading and saving. First-pass predictions were re-evaluated under the same protocol, reproducing the original operating-point counts. Per-image inspection showed substantial misses in some scenes with small, nearby birds. One image with visible birds had no GT boxes, indicating that annotation consistency may affect some FP statistics. Annotation review, subgroup analysis and controlled comparisons will follow. Only full-image YOLO results are currently available, so superiority to other methods is not established.

Retain the timing scope: another session averaged 25.07 ms/image, showing that load or cache effects may influence cross-run results, although the cause has not been verified. The 18.54 value belongs to a specific run and does not represent all machines or sustained workloads. Do not divide older export time by this latency to claim a model speedup.

## Step 4: Explain results with actual success and failure cases

Legend: left-panel blue boxes are GT; right-panel green boxes are TP, orange boxes are FP under current labels, and red dashed boxes are FN. Cases follow explicit selection rules and illustrate phenomena rather than estimating their dataset-wide prevalence.

| Case | Observed result | Observation and hypotheses requiring verification |
| --- | --- | --- |
| [Success: beach_bird_1395.jpg](case_success.png) | GT=12; TP=12, FP=0, FN=0 | Birds are distinguishable and separated; the detector recovers all targets in this case, not necessarily every similar scene |
| [Missed targets: beach_bird_1604.jpg](case_missed.png) | GT=47; TP=21, FP=6, FN=26; Recall=44.68% | Small, nearby targets are visible. Possible factors include effective resolution, appearance/background, occlusion, threshold or NMS; subgroup analysis and controls are needed |
| [Annotation review: beach_bird_1435.jpg](case_false_positive.png) | Current GT=0; all 16 predictions count as FP, although multiple birds are visible | Prioritize missing annotations, image/label mismatch or data-version checks; do not classify these 16 boxes directly as background mistakes |

**Immediate actions:**

- [ ] Share the third figure, filename and empty-label condition with the YOLO trainer; request the corresponding image/label files and data-version information.
- [ ] Review the other 32 empty-label images; record "genuinely bird-free / suspected missing labels / unresolved" with supporting evidence.
- [ ] Preserve original data and current metrics. If a data issue is confirmed, agree a correction/evaluation policy under course requirements or instructor guidance, record the version and re-evaluate all methods on it.
- [ ] Describe each failure as "observation — candidate explanation — verification experiment" rather than attributing a mechanism from one image.

Image 1435 contributes 16 of the 27 label-defined FP on empty-label images. This alone does not establish corrected Precision or AP; complete review and rematching are required.

## Step 5: Keep comparisons consistent while extending the analysis

**Retain AP50 as the common primary metric and add analytical dimensions. Tune model/inference settings on validation data while keeping metric definitions consistent across the team.**

| Item | Action |
| --- | --- |
| Fixed evaluation rules | Same split, data version, GT, class, original-image coordinates, IoU=0.5, 101-point AP and final original-image max_det=1000 |
| Complete scenes | Retain empty predictions and genuine negatives; record unresolved annotation concerns |
| Operating-point comparisons | Select model thresholds on validation using the same rule, such as maximum F1, then freeze for testing; optionally compare Precision at a common Recall target |
| SVM scores | Confirm raw margin/probability, positive-class direction and a consistent cross-image scale. The current reader only supports [0,1], requiring an adapter; AP does not require probabilities |
| Avoid incorrect normalization | Do not min-max normalize each image separately to force a common 0.25 threshold; this changes cross-image ranking |
| Separate the two IoUs | Evaluation matching IoU stays at 0.5; NMS/merge IoU is an inference parameter that may be tuned on validation and recorded |
| Complete-system timing | Same device/boundary, timed per original image; SVM includes proposals+HOG+classification+NMS, while slicing includes all tiles and merging |
| Separate costs | Record final-model training and PSO/parameter-search costs separately; label hardware for different-host timings |
| Fair slicing controls | Prefer the same YOLO weights for full versus sliced inference; higher-resolution full-image inference is an optional control. Do not assume effective-resolution differences establish algorithmic superiority |

**Required teammate handoff:** full-split images.csv, predictions.csv in original-image coordinates, score definitions, weight/model versions, inference settings and hardware/timing records. Patch classification accuracy or training-log mAP alone is insufficient for common re-evaluation.

The primary table should include method, split, AP50, P/R/F1, threshold, TP/FP/FN, training time, search time, inference ms/original image and device. The four rows are baseline SVM, hybrid-kernel+PSO, full-image YOLO and sliced YOLO.

The [four-method comparison template](model_comparison_template.csv) currently fills only the evidence-supported YOLO row; other methods remain blank and marked pending handoff. The YOLO row uses AP50 re-evaluated under timed settings. The original export's 26,038 candidates and timed first pass's 26,037 remain separate; AP50 differs by approximately 5.7e-8.

**Tunable settings:** model confidence operating thresholds, SVM hyperparameters, NMS/merge thresholds, tile dimensions and overlap. Record each change and its validation-selection basis. **Additional metrics:** size-group Recall, density-group AP50/Recall, FP/image, P95 latency, corruption-induced AP drop and optionally AP75. Keep the primary AP50 definition and test-data version fixed.

## Step 6: Sequence the deeper analyses

| Order | Analysis | Action | Output and interpretation |
| --- | --- | --- | --- |
| 1 | Data/annotation consistency | Prioritize empty labels, image/label correspondence and dimensions | Review table, data version and limitations on metric interpretation |
| 2 | Thresholds and false detections | YOLO's complete unique-score search is finished; use the same selection principle for other methods | Threshold curves; state the max-F1/Recall tradeoff and freeze thresholds for testing |
| 3 | Target size | YOLO's training-derived relative-area tertiles are complete; reuse parameters for other methods | Compare additional small-target TP, FP and time cost |
| 4 | Scene density | YOLO's training-derived count groups and joint analysis are complete; reuse them | Account for size composition rather than treating count association as independent causality |
| 5 | Error types | Classify FP/FN as duplicates, insufficient localization, background confusion, absent output or annotation concerns | Error-composition table and cases; attributing NMS/threshold mechanisms needs further evidence |
| 6 | Speed and accuracy | YOLO mean/median/P95 measured; repeat other methods on the same device/boundary | Four-method AP50 versus ms/original-image plot and benefit/cost discussion |
| 7 | Same-image cross-method comparison | Draw all four methods on the same cases and count additional TP/FP/FN | Explain which method addresses which error instead of selecting different favorable images |
| 8 (optional) | Localization and uncertainty | Add AP75/mAP50:95 and paired-image bootstrap differences | Assess localization and stability of gains |

Prioritize Recall for size groups. Removing other-size GT and directly applying the full evaluator would turn some correct out-of-group detections into FP; subgroup AP needs explicit ignore rules. Size and density may correlate; use joint groups when sample sizes permit.

## Step 7: Specify the deeper experiments

### First priority: one complete blur-robustness experiment

Research questions: as blur increases, which methods degrade more, are small targets more vulnerable, and do slicing benefits persist?

- [ ] Define clean images and light/medium/heavy blur; record kernel, sigma, application resolution and pixel range, keeping GT coordinates consistent.
- [ ] Use the same images and corruption for every method, with fixed weights and thresholds/postprocessing selected on clean validation data.
- [ ] Run fresh inference for each corruption condition; save original-image predictions, settings and per-image results.
- [ ] Report AP50, AP50 drop from clean images in percentage points, small-target Recall and relevant FP statistics.
- [ ] Keep timing protocols consistent across conditions; if comparing speed, record complete-system ms/original image.
- [ ] Propose a targeted change based on results, such as blur augmentation or inference settings, and coordinate a before/after comparison with the relevant teammate.

For slow models, fix a representative validation subset in advance and describe sampling; retain complete validation for the primary clean result. Add brightness/contrast or noise only if resources permit, after completing an interpretable analysis of one corruption.

Minimum deliverables: one corruption configuration, predictions for clean/light/medium/heavy conditions, a degradation curve, difficult cases and evidence of which methods/targets are affected. Generating blurred images without fresh inference and comparison does not complete the experiment.

### Suggested coordinated ablations

| Experiment | Controls | Supported conclusion |
| --- | --- | --- |
| Baseline SVM → hybrid kernel without PSO → hybrid kernel+PSO | Same features, samples, proposals and postprocessing; record tuning budget | Separate kernel and search contributions; only first/last configurations evaluate the combined system |
| Full-image YOLO → same-weight sliced inference | Fixed weights; record input dimensions, tiles/overlap, local and cross-tile merging | Effects of slicing on small targets, dense scenes and time |
| Small comparison of slicing overlap / merge thresholds | Change one meaningful variable at a time | Whether extra TP accompany duplicate FP or suppression of neighboring birds |
| Optional higher-resolution full-image inference | Same weights, recording additional computation | Relationship between slicing benefits, effective resolution and compute |

Confidence sweeps can reuse current low-threshold exports. Changing NMS, slicing or model settings usually requires fresh inference or sufficient saved pre-postprocessing candidates. Complete selection on train/val, freeze the configuration, then independently evaluate test data.

If time remains, coordinate experiments with fewer training images/labels: fix validation, use nested training subsets and record sampling and random seeds. This requires additional training and follows baseline and blur work. Deleting validation GT and reporting the resulting score is not this experiment.

## Step 8: Execution order and handoff

### First four actions when reopening the notebook

1. **Check evidence:** open the [annotation concern](case_false_positive.png), [combined table](baseline_metrics_and_timing_table.png) and per-image CSV to confirm the baseline and timing sources.
2. **Request teammate files:** trainer supplies labels/versions, complete training time and hardware; SVM owner supplies original-image predictions and score definitions; slicing owner supplies original-image predictions, tiles/overlap and deduplication settings.
3. **Schedule the next coding task:** complete annotation-review records first. Threshold/group analysis is done; next classify all FP/FN and prepare blur robustness. These can proceed while awaiting teammate files.
4. **Maintain comparison records:** fill the four-method table and retain run_id, data version and settings. Update figures and report values together when adding results.

### Milestones

1. **Now:** ask the trainer to check image/labels for 1435 and the remaining empty-label images; discovering an issue does not complete the review.
2. **By 1 November:** freeze data and metric protocols; obtain initial runnable predictions for four methods, explicitly flagging missing items; agree threshold-selection policy and schedule matched timing for other methods. YOLO threshold/group analysis is complete.
3. **By 8 November:** complete size/density/error analysis, blur experiments and key validation ablations.
4. **9–15 November:** validate analysis-driven improvements, freeze configurations, perform final testing, and finish discussion and figures.
5. **Before submission:** reconcile numbers across report, video and exports; retain code, run configurations, data versions and individual contribution records.

Dates are internal targets dependent on teammate handoffs and annotation review. Follow course announcements for final submission.

### Saved files

- This summary: ACTION_SUMMARY_ZH.md.
- Four-method comparison template: model_comparison_template.csv; other methods do not yet have measurements.
- Baseline and additional statistics: baseline_metrics.csv, case_analysis.json, visualization_snapshot.json.
- Combined detection/timing results: baseline_metrics_and_timing.csv/.json, baseline_metrics_and_timing_table.png/.svg, inference_timing.png/.svg, TIMING_REPORT_ZH.md.
- Threshold/groups: four PNG/SVG figures, five CSV files, group_definitions.json, threshold_selection.json, analysis_summary.json and ANALYSIS_REPORT_ZH.md in threshold_size_density.
- Per-image results and case-selection rules: per_image_operating_metrics.csv, selected_cases.json.
- Figures: baseline_metrics_and_counts.png/.svg, baseline_pr_curve.png, case_success.png, case_missed.png, case_false_positive.png.
- Reproduction entry point: [visualization notebook](../../yolo_baseline_visualizations.ipynb). Run cells sequentially to reproduce figures and per-image statistics; this summary is a manually compiled historical analysis.

Scope: cases use saved YOLO validation predictions; new timing comes from actual CPU inference with prediction re-evaluation. Current annotations include unresolved concerns. Cross-model differences, failure mechanisms and corruption robustness still require further experiments.
