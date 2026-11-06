# Workflow F: Timing Comparison Notes

Update, 4 November 2026: Workflow G now verifies the original YOLO CSV's saved epoch segments (20856.94 seconds) and completes common final-test scoring for the two verified historical SVM exports and freshly inferred full-image YOLO. Fusion test results and latency, historical SVM fit times, and unverified interrupted-recomputation time remain blank. See [completed/pending status](evaluation_visualizations/final_test_evaluation/COMPLETED_AND_PENDING_CN.md). The original F records below remain unchanged.

This document accompanies Workflow F near the bottom of `useful_code/yolo_inference_timing.ipynb`. On 3 November 2026, three measured passes were completed for the three runnable systems, with 432 formal timing records and all nine accuracy checks passing. Fusion inference timing remains pending the original runnable code. See `timing_summary.json`, `verification.json` and the HTML report for details.

## Measured results

All values are milliseconds per original image, including image reading and complete detection.

| System | Mean | Median | P95 |
| --- | ---: | ---: | ---: |
| HOG + RBF-SVM | 4068.68 | 3847.23 | 5242.08 |
| HOG + PSO-SVM | 4724.71 | 4470.77 | 6868.72 |
| YOLO full image | 19.64 | 19.10 | 22.69 |
| YOLO full image + slices | Pending | Pending | Pending |

On this machine, implementation and sample, baseline SVM averaged approximately 4.069 seconds/image, PSO-SVM 4.725 seconds/image, and full-image YOLO 0.01964 seconds/image. PSO-SVM increased mean complete-detection time by approximately **16.12%** relative to baseline SVM. This is the current same-host result, distinct from the approximately 18.13% difference in historical results on 240 test images.

Together with C's validation results, the current PSO-SVM configuration did not improve AP under the common validation protocol and increased inference time. This supports discussion of this configuration's value, not a claim that PSO is ineffective in all settings. Full-image YOLO achieved both higher detection performance and lower inference time in this comparison. The speed cost of sliced fusion remains unresolved.

## What was measured

Independent complete-detection time was measured for baseline SVM, PSO-SVM and full-image YOLO on the same Apple M5 computer. The sample was Workflow E's fixed set of 48 **original clean validation images**, repeated for three passes, giving 144 formal measurements per system.

The 48 images were stratified by object count: 8 empty-label, 16 low-count, 12 medium-count and 12 high-count images, containing 586 annotated objects. They came from the 203 validation images excluding SVM search/calibration source groups. Their average timing does not estimate the natural distribution of all 291 validation images.

Each system processed the same image order within a pass, while system execution order rotated across the three passes. Each system received 5 warmups before formal measurement in each pass. All systems used CPU. Torch used 4 threads; OpenCV parallelism was disabled and its reported worker count was confirmed as 1. threadpoolctl requested a BLAS limit of 1, but Apple Accelerate on this machine exposed no controllable BLAS pool, so the actual worker count could not be verified. Thus `blas_threads=1` in the original environment record is a requested target, not a measured value; `thread_control_audit.json` records the limitation separately. The systems shared one runtime environment, but their internal parallel capabilities still differed.

## Timing boundary

Included:

```text
Image reading and decoding
→ RGB conversion
→ Independent proposals / HOG / feature transformation, or YOLO preprocessing
→ Model prediction
→ Each system's frozen NMS / postprocessing
→ At most 300 boxes per image
→ Final output using C's frozen thresholds
```

Excluded: model loading, warmups, AP calculation, hash checks, plotting, file writing and cleanup between calls. Filesystem caches were warm; these are not cold-disk-read measurements.

Each SVM call independently regenerated proposals, extracted HOG and transformed features. **Feature extraction results were not shared.** Timed calls did not substitute cached predictions for inference.

YOLO retained C's native `max_det=1000` postprocessing setting before applying the common top-300 cap. This differs from A's boundary, which starts with preloaded RGB images and excludes image reading. A's 18.54 ms must not be presented as F's result.

## Checks against reduced work for speed

After every system/pass, AP50 on the same 48 images had to differ from C by no more than 1e-8, with exactly equal TP, FP and FN. Three systems and three passes gave nine accuracy checks.

Hashes of C's predictions, thresholds, protocol and summary were also checked for changes. All formal samples, including slow ones, were retained. Mean, median and P95 are reported together; the fastest pass was not selectively reported.

After interruption, only complete, verified historical timing passes may be reused. An incomplete pass restarts from the beginning; fragments from different sessions are not combined into one pass.

## Reporting training costs

| Item | Currently reportable evidence | Evidence limitation |
| --- | --- | --- |
| Baseline SVM final fit / complete training | Not retained | Do not enter 0 or substitute inference time |
| PSO-SVM final fit / complete training | Not retained | Cumulative search time does not replace complete training time |
| Cumulative PSO candidate evaluation | 2519.54 seconds, 64 evaluations, approximately 39.37 seconds/evaluation | Checked against original trial CSV; includes candidate fitting, validation prediction, NMS and AP; excludes precomputed validation features and final refitting |
| YOLO saved-epoch segment total | Approximately 5 hours 48 minutes | Teammate-reported; includes training-time validation; original logs and calculation attachments await local verification |
| YOLO runtime including interrupted recomputation | Approximately 5 hours 53 minutes | Alternative accounting total, not additive to the preceding row and not an exact end-to-end wall time |
| Additional sliced-fusion training | Teammate confirmed no additional training | Reuses the same YOLO weights; inference cost still requires separate measurement |

The teammate-reported YOLO configuration was AMD Ryzen 7 H 255 CPU, 4 threads, no GPU, COCO-pretrained YOLO11n, 100 epochs, batch=4, 512×512 and 1369 training images. The supplied hardware name is retained without claiming verification against original logs.

Because hardware and timing boundaries differ, PSO's approximately 42 minutes and YOLO's nearly 6 hours do not establish a fair complete-training-efficiency comparison.

## Using historical timing on 240 test images

Saved historical JSON reports baseline SVM total time of approximately 1214.85 seconds, or 5.062 seconds/image, and PSO-SVM approximately 1435.06 seconds, or 5.979 seconds/image. These were single runs, and their original hardware has not been supplied.

These values agree with existing historical summaries but remain separate historical evidence. Do not combine them with A or F into a same-host speed ranking. This workflow only read existing test-summary JSON; it did not reopen test images or labels, or use the historical results to adjust models or thresholds.

## Missing fusion evidence

The supplied handoff contains prediction CSV and configuration, but not the actual slicing/fusion implementation. F's fusion inference time therefore remains **pending**. It is neither 0 nor a same-host estimate derived from the older export's total time.

The owner needs to supply the code, dependencies and configuration actually used. Subsequent timing should use the same inputs, models and boundary, with prediction behavior verified first. Any environment or implementation differences must be recorded rather than silently combining measurements as if conditions were identical.

## Outputs to inspect

All links below are relative to this document's `results/` folder:

- [HTML report](evaluation_visualizations/matched_cpu_timing/MATCHED_TIMING_REPORT_EN.html): timing, training evidence and limitations.
- [latency_summary.csv](evaluation_visualizations/matched_cpu_timing/latency_summary.csv): mean, median, P95 and throughput.
- [raw_timing_samples.csv](evaluation_visualizations/matched_cpu_timing/raw_timing_samples.csv): all 432 formal calls.
- [per_pass_metrics.csv](evaluation_visualizations/matched_cpu_timing/per_pass_metrics.csv): results for the three individual passes.
- [accuracy_cost_comparison.csv](evaluation_visualizations/matched_cpu_timing/accuracy_cost_comparison.csv): accuracy on 203 validation images and timing on the 48-image sample, with the two scopes explicitly separated.
- [training_cost_evidence.csv](evaluation_visualizations/matched_cpu_timing/training_cost_evidence.csv): training/search costs and evidence status.
- [benchmark_plan.json](evaluation_visualizations/matched_cpu_timing/benchmark_plan.json): fixed images, models, settings, timing boundary, threads, environment and source hashes.
- [verification.json](evaluation_visualizations/matched_cpu_timing/verification.json): consistency checks and pending items.

These results explain the inference cost of the detection benefit under the current configuration. F remains validation-sample timing evidence. G has completed common final-test scoring for three systems; the four-system comparison remains incomplete until fusion material is supplied.
