# COMP9517 Bird Detection — P2 Final Experiments

This project detects birds in beach images and studies the accuracy, speed and failure cases of different detection methods. Each method returns bounding boxes and scores for one class: **bird**.

The final main comparison is **HOG + PSO-SVM versus YOLO11n + P2**. On the official 240-image test split, P2 achieves **86.17% AP50**, compared with **3.48%** for PSO-SVM. Further validation experiments study P2 with overlapping image slices, adaptive slicing, Gaussian blur and selected detection failures.

**Open the project:** [Executed experiment notebook](useful_code/bird_detection_experiments.ipynb) · [All current figures and report captions](results/p2_revision_2026-11-11/README.md) · [Detailed reproduction guide](useful_code/README.md) · [Verification records](verification/README.md)

The original four-method experiments are preserved on [archive/original-yolo-experiments](https://github.com/Jackyliupds/comp9517-bird-detection/tree/archive/original-yolo-experiments). Current P2 results were generated from the P2 checkpoint and verified prediction files.

## Contents

- [1. Project overview and methods](#1-project-overview-and-methods)
- [2. Getting started](#2-getting-started)
- [3. Dataset and evaluation rules](#3-dataset-and-evaluation-rules)
- [4. Main detection results](#4-main-detection-results)
- [5. Inference speed and training costs](#5-inference-speed-and-training-costs)
- [6. H–K: Further P2 experiments](#6-hk-further-p2-experiments)
- [7. Notebook and repository guide](#7-notebook-and-repository-guide)
- [8. Figures for the report and presentation](#8-figures-for-the-report-and-presentation)
- [9. Verification and reproducibility](#9-verification-and-reproducibility)
- [10. Limitations and future work](#10-limitations-and-future-work)
- [11. Original experiments and references](#11-original-experiments-and-references)

## 1. Project overview and methods

Bird detection is difficult when birds are small, close together, partly hidden or similar in appearance to the background. A useful comparison therefore needs more than an overall accuracy score. We examine false detections, missed birds, target size, scene density, processing time and behavior under blur.

| Method | Main idea | Role in this version |
|---|---|---|
| **HOG + PSO-SVM** | Scan candidate windows, extract HOG features and classify them with an SVM whose parameters were selected by PSO | Classical method in validation and formal testing |
| **YOLO11n + P2** | Run the trained P2 detector on the complete image | Neural method in validation and formal testing |
| **YOLO11n + P2 + slices** | Combine complete-image predictions with predictions from overlapping tiles | Validation comparison of the effect of slicing |
| **P2 + adaptive slices** | Use the complete-image detection count to decide whether to run the slice branch | Exploratory H–K validation policy |

The last two methods share the **same P2 weights** as the complete-image detector. They add inference steps and require no additional model training.

### HOG + PSO-SVM

The classical pipeline follows these steps:

```text
Candidate windows → 32×32 image patches → 324-dimensional HOG features
                  → Standardization → PCA to 64 dimensions
                  → RBF-kernel SVM scores → NMS → Detection outputs
```

The recorded PSO search used eight particles and eight iterations, giving 64 candidate evaluations. The selected SVM parameters are approximately `C=4.703684` and `gamma=0.025824`; its NMS IoU is 0.7. Original training and search settings are saved in [frozen_settings.json](useful_code/configs/svm/frozen_settings.json).

**PSO-SVM still uses an RBF kernel.** PSO selects the SVM parameters. The separate untuned method previously called “HOG + RBF-SVM” has been removed from the active comparison and remains in the original experiment archive.

### YOLO11n + P2

This revision uses the team's supplied, trained P2 checkpoint. Its detection-head strides were verified as **4, 8, 16 and 32**, including the high-resolution P2 head. The checkpoint is used without further training in the current evaluation workflow.

The weights are identified by SHA-256:

```text
06e38ef3f99ac8f6ff626d6c0cd683173be93d7ea7917d032427c3637c2948a8
```

The code checks this identity so an original-YOLO prediction file cannot be used as a P2 result. Internal keys `yolo_full` and `yolo_fusion` refer to the pinned P2 checkpoint in the current version.

### P2 with overlapping slices

The slice method runs one complete-image pass and a 3×3 grid of overlapping tiles on each 512×512 image. Tile boxes are mapped back to original-image coordinates, filtered at internal tile edges and merged with the complete-image boxes.

| Setting | Value |
|---|---:|
| Network input size | 512 |
| Tile size | 256×256 |
| Tile overlap | 128 pixels |
| Internal tile-edge margin | 2 pixels |
| Native confidence floor | 0.001 |
| Native per-pass NMS IoU | 0.7 |
| Merge NMS IoU | 0.5 |
| Native detection limit per pass | 1,000 |
| Common final evaluation limit | 300 per original image |

The P2 head and image slicing are separate changes. Slicing can increase the apparent size of a bird at the network input, but can also introduce duplicate boxes, partial birds and extra computation. The validation experiments measure these effects.

Implementation: [detectors.py](useful_code/detectors.py) · [P2 protocol](useful_code/configs/P2_PROTOCOL.md).

## 2. Getting started

### Set up the environment

Clone the private repository using an account with access:

```bash
git clone https://github.com/Jackyliupds/comp9517-bird-detection.git
cd comp9517-bird-detection
```

The checked environment is **Python 3.14.2 on macOS ARM64**. It uses PyTorch 2.14.1, torchvision 0.29.1, Ultralytics 8.4.190 and scikit-learn 1.9.1. Exact dependencies are listed in [requirements.txt](useful_code/requirements.txt).

For a new environment with Python 3.14 installed:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r useful_code/requirements.txt
```

Open the notebook in PyCharm or another Jupyter-compatible editor and select this environment as its kernel. The supplied historical SVM artifact was trained with scikit-learn 1.6.1; numerical reproduction was checked in the environment above.

### Prepare the dataset

The default input layout is:

```text
input_materials/
├── Beach Bird Detection Dataset v1.0/
│   ├── dataset_manifest.csv
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
├── p2_test_handoff/
│   └── p2_test_handoff.zip
└── pso_svm_outputs/full_812ca0e0576d/
    └── models_LOCAL_ONLY.joblib
```

Saved-prediction evaluation requires the dataset and packaged numerical exports. Model weights are needed when fresh inference or new timing is explicitly enabled.

Keep the official filenames, split assignments and labels unchanged. To use another input or output location, set these variables before starting the notebook:

```bash
export COMP9517_INPUTS="/path/to/input_materials"
export COMP9517_OUTPUTS="/path/to/new_output_directory"
```

The input variable points to the directory containing the dataset folder. By default, generated tables and figures are written to `outputs_clean/p2_revision`, outside `useful_code`.

### Run the saved experiments

Open [bird_detection_experiments.ipynb](useful_code/bird_detection_experiments.ipynb) from the repository root or `useful_code`, then run its cells in order.

Published fresh-inference flags default to **False**. The notebook verifies saved predictions, recomputes metrics and generates figures without loading trained detectors. Missing or mismatched caches stop the run with an error; they do not silently start inference.

| Option | Set to True when you need to… |
|---|---|
| `FRESH_P2_VALIDATION` | Generate P2 complete-image and sliced validation predictions; reuse the verified PSO export |
| `RUN_P2_TIMING` | Measure the three main validation methods on the same machine |
| `RUN_ADAPTIVE_TIMING` | Measure P2 complete-image, always-sliced and adaptive inference |
| `FRESH_P2_BLUR` | Generate the fixed-rule P2 blur predictions |
| `FRESH_P2_NMS` | Record native P2 predictions for the selected NMS case |
| `RUN_FIGURES` | Generate and display figures from the available numerical results |

Fresh P2 execution extracts and verifies `best.pt` from the supplied ZIP. PSO timing also requires its original model artifact. Use a new output directory when changing a model, rule or configuration. The workflow reuses the already completed formal test export and does not expose a new formal-test inference switch.

## 3. Dataset and evaluation rules

### Official data split

The Beach Bird Detection Dataset v1.0 contains **1,900 images** at 512×512 pixels. The supplied split is preserved.

| Split | Images | Annotated birds | Purpose |
|---|---:|---:|---|
| Training | 1,369 | 8,663 | Original model fitting |
| Validation | 291 | 1,843 | Parameter selection, calibration and development analysis |
| Test | 240 | 1,518 | Frozen P2 versus PSO-SVM comparison |

Source: [dataset manifest](input_materials/Beach%20Bird%20Detection%20Dataset%20v1.0/dataset_manifest.csv).

Within validation, the SVM workflow uses 24 search images and 64 calibration images. The main development comparison uses **203 images with 1,436 annotated birds**, excluding the source groups used for SVM search and calibration. Results on all 291 validation images are also saved.

The P2 checkpoint used validation during training. The 203-image cohort is therefore development evidence, even though it excludes SVM selection groups.

### Shared metrics

All detection comparisons use the same basic scoring rules:

- One class: bird.
- Predictions are processed in descending score order.
- A prediction matches an unused GT box when IoU is at least 0.5; each GT box can be matched once.
- AP50 uses a 101-point interpolated precision–recall curve.
- Evaluation keeps at most 300 postprocessed detections per original image.
- Precision, recall, F1 and TP/FP/FN use the stated operating threshold for each method.

AP50 uses the retained score ranking, including YOLO scores down to the 0.001 export floor. The 0.25 operating threshold is used for detection counts and operating-point metrics. SVM decision margins and YOLO confidence scores have different scales, so the methods keep separate thresholds.

### Thresholds and experiment scopes

| Experiment | Data | Operating thresholds | Selection rule |
|---|---|---|---|
| Main P2/PSO comparison | Validation and official test | P2: **0.25**; PSO: **0.9974829759840524** | Frozen settings from the final handoff |
| P2 + slices comparison | Validation only | Fusion: approximately **0.375883** | Maximum F1 on the 64 calibration images |
| H–K P2 policies | Validation only | Full: **0.310602**; fusion: **0.375883**; adaptive: **0.484849** | Each policy selects maximum F1 on the same 64 calibration images |

H's routing count always uses complete-image predictions at confidence **0.25**. Its output thresholds are a separate part of the policy. Displayed decimal values are rounded; executable configurations retain full precision. For the exact PSO operating threshold, the scorer uses the frozen comparison protocol; the historical training settings are preserved separately.

This distinction explains why complete-image P2 can have the same AP50 but different precision and recall in the main comparison and H. Its saved predictions are the same, while its operating threshold changes.

### Target size and scene density

Size is based on GT box area in the original 512×512 image:

| Target group | Box area |
|---|---|
| Small | <256 pixel² |
| Medium | 256–1,024 pixel², inclusive |
| Large | >1,024 pixel² |

The 203-image cohort contains **106 small, 445 medium and 885 large** targets. The test split contains 48 small targets. These fixed groups replace the original training-area tertiles; recall from the old and new definitions should be reported separately.

Density groups are empty, low (1–4 GT birds), medium (5–16) and high (>16). GT density is used for reporting. The adaptive detector decides its route using its own predictions.

Implementation: [evaluation.py](useful_code/evaluation.py) · [frozen formal-test evaluator](useful_code/frozen_test_evaluator.py).

## 4. Main detection results

### Validation comparison: 203 images

| Method | AP50 | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| HOG + PSO-SVM | 3.70% | 10.44% | 6.48% | 7.99% | 93 | 798 | 1,343 |
| YOLO11n + P2 | 85.71% | 78.08% | 82.10% | 80.04% | 1,179 | 331 | 257 |
| YOLO11n + P2 + slices | 85.84% | 84.51% | 82.03% | 83.25% | 1,178 | 216 | 258 |

P2 has a large advantage over the classical method in this experiment. Slicing changes AP50 by only **+0.13 percentage points** on the comparison cohort. At their stated thresholds, fusion has 115 fewer false positives and one fewer true positive than complete-image P2. Count differences reflect both the prediction pipeline and the different output thresholds.

For small targets, complete-image P2 detects **68/106** (64.15%) and fusion detects **73/106** (68.87%). PSO-SVM detects 0/106 at its frozen threshold. These are small-target recall values; AP50 is calculated from the overall retained detection ranking.

![Validation comparison](results/p2_revision_2026-11-11/validation/validation_comparison.png)

[Validation metrics CSV](results/p2_revision_2026-11-11/validation/overall_metrics.csv) · [Target-size metrics](results/p2_revision_2026-11-11/validation/size_metrics.csv) · [Target-size figure](results/p2_revision_2026-11-11/validation/target_size_recall.png)

### All 291 validation images

| Method | AP50 | TP | FP | FN |
|---|---:|---:|---:|---:|
| HOG + PSO-SVM | 4.16% | 152 | 1,216 | 1,691 |
| YOLO11n + P2 | 86.05% | 1,527 | 418 | 316 |
| YOLO11n + P2 + slices | 86.08% | 1,529 | 281 | 314 |

The all-291 P2 result reproduces the team's reported **86.05% AP50 and 418 false positives**. This is a useful check that the checkpoint and configuration agree. The all-291 and 203-image results use different image sets and should be labelled clearly.

### Formal test: 240 images

| Method | AP50 | Precision | Recall | F1 | TP | FP | FN | Small recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n + P2 | 86.17% | 78.80% | 82.74% | 80.72% | 1,256 | 338 | 262 | 19/48 = 39.58% |
| HOG + PSO-SVM | 3.48% | 9.31% | 5.93% | 7.24% | 90 | 877 | 1,428 | 0/48 = 0.00% |

Both exports were checked against the same complete list of 240 official test image IDs. Images with zero predictions remain in the image manifest. Image, label, prediction and configuration hashes are checked before rescoring.

These results reuse the completed frozen P2 export and verified archived PSO predictions. No new test inference or threshold tuning was performed when updating the visualizations. The original test evaluator is preserved byte-for-byte, and the active matching/AP functions are checked against it.

![Formal test comparison](results/p2_revision_2026-11-11/test/p2_pso_test_comparison.png)

[Test results CSV](results/p2_revision_2026-11-11/test/final_comparison.csv) · [Test results JSON](results/p2_revision_2026-11-11/test/final_comparison.json) · [Original final-test handoff](input_materials/p2_test_handoff/README_test.md)

Fusion and adaptive policies were evaluated on validation only. Historical test results had already been observed during project development, so the project does not claim a newly untouched holdout study.

## 5. Inference speed and training costs

### Matched CPU inference

Workflow F measures each method independently on the same fixed 48 validation images. It uses three passes, five warmups per method per pass and batch size 1 on an **Apple M5 CPU**. PyTorch uses four threads and OpenCV one thread; runtime and thread-pool details are saved with the benchmark.

The timing boundary includes warm-cache image reading/decoding, complete detection, final capping and threshold filtering. It excludes model loading, warmups, metric calculation, plotting and file writes. Each PSO call computes its own features. Cached predictions are not timed as inference.

| Method | Mean ms/image | Median ms/image | P95 ms/image |
|---|---:|---:|---:|
| HOG + PSO-SVM | 4,452.53 | 4,434.81 | 4,588.09 |
| YOLO11n + P2 | 26.97 | 25.09 | 43.54 |
| YOLO11n + P2 + slices | 250.01 | 239.83 | 324.91 |

P2 is much faster than the sliding-window classical pipeline on this hardware and sample. Always-on slicing adds substantial processing time. These measurements describe the recorded machine and timing boundary; the team's T4 GPU times belong to a separate benchmark.

![Matched CPU latency](results/p2_revision_2026-11-11/timing/matched_latency.png)

[Latency CSV](results/p2_revision_2026-11-11/timing/latency_summary.csv) · [Timing protocol and hardware](useful_code/evidence/p2_timing/protocol.json)

### Recorded training costs

| Item | Recorded value | Scope |
|---|---:|---|
| PSO candidate evaluation | 2,519.54 seconds | Sum of 64 recorded candidate evaluations; excludes preparation and final fitting |
| Complete PSO-SVM training | Not recorded | No complete training-time estimate is claimed |
| Complete P2 training | Not established by the supplied timing evidence | Team-supplied checkpoint used for evaluation |
| Additional fusion/adaptive training | 0 | Same P2 weights; extra inference is measured separately |

Original CPU YOLO training logs describe the original checkpoint. They are not attributed to P2. Search timing evidence is retained in [pso_trials.csv](useful_code/evidence/svm/pso_trials.csv).

## 6. H–K: Further P2 experiments

These studies explain when slicing helps, when it fails and how blur affects P2. Their rules, predictions and cases were regenerated for P2. They remain exploratory validation experiments.

### H. Density-gated adaptive slicing

The policy first runs complete-image P2 and counts detections with confidence at least 0.25. It uses the slice branch when that count is **16 or more**; otherwise it returns the complete-image branch.

The count cutoff was selected from `0, 4, 8, 12, 16, 24, 32, 301` using AP50 on the existing 64 calibration images. Ties prefer fewer fusion calls, then a larger cutoff. A cutoff of 301 represents complete-image-only inference under the common 300-box cap. The selected rule was frozen before evaluating the 203-image cohort.

H recalibrates each policy's output threshold on the same 64 images. Its results are:

| Policy | AP50 | Precision | Recall | TP | FP |
|---|---:|---:|---:|---:|---:|
| P2 complete image | 85.71% | 84.39% | 79.46% | 1,141 | 211 |
| P2 + always-on slices | 85.84% | 84.51% | 82.03% | 1,178 | 216 |
| P2 + adaptive slices | 86.93% | 92.35% | 74.03% | 1,063 | 88 |

Adaptive slicing routes **25/203 images** to fusion and improves AP50 by 1.22 percentage points over complete-image P2. At its separately calibrated output threshold, it has higher precision and lower recall. Its benefit therefore depends on the metric and operating point required by the application.

![Adaptive P2 comparison](results/p2_revision_2026-11-11/adaptive_fusion/adaptive_comparison.png)

A separate H benchmark measures the three P2 policies on the same fixed 48-image sample:

| Policy | Mean ms/image | Median ms/image | P95 ms/image |
|---|---:|---:|---:|
| P2 complete image | 24.63 | 24.46 | 25.68 |
| P2 + always-on slices | 238.90 | 234.24 | 263.62 |
| P2 + adaptive slices | 84.17 | 24.89 | 269.05 |

The adaptive policy uses fusion for 12/48 images in this timing sample. Its mean is lower than always-on fusion, while its P95 remains high because routed images pay for the more expensive branch. The implementation repeats the complete-image pass inside fusion; that overhead is included. These times come from H's own benchmark and should be compared within this table.

[Frozen H rule](results/p2_revision_2026-11-11/adaptive_fusion/frozen_rule.json) · [Adaptive timing](results/p2_revision_2026-11-11/adaptive_fusion/timing/latency_summary.csv)

### I. Gate stability and Gaussian blur

The stability study resamples calibration **source groups** with replacement 200 times using the recorded seed. Cutoff 16 is selected in **104/200 runs (52.0%)**, followed by cutoff 8 in 23.5% and cutoff 4 in 13.0%. These are conditional selection frequencies, not confidence levels or proof of a universally best cutoff.

Nearby-cutoff diagnostics on the comparison cohort give AP50 values of 87.27%, 86.93% and 87.43% for cutoffs 12, 16 and 24. The primary cutoff remains 16, as chosen on calibration; comparison results are not used to replace it.

The blur experiment uses the same **48 validation images, 586 GT birds and 62 small targets** at Gaussian sigma 0, 1, 2 and 3. GT boxes, the gate and all output thresholds stay fixed.

| Gaussian sigma | Full-image AP50 | Always-sliced AP50 | Adaptive AP50 | Adaptive small recall | Fusion routes |
|---|---:|---:|---:|---:|---:|
| 0 | 82.27% | 84.81% | 85.50% | 50.00% | 12/48 |
| 1 | 78.28% | 81.56% | 83.27% | 29.03% | 10/48 |
| 2 | 67.05% | 65.44% | 67.36% | 4.84% | 11/48 |
| 3 | 55.06% | 50.85% | 53.40% | 0.00% | 6/48 |

Adaptive slicing performs best by AP50 on clean and mildly blurred images in this sample. Under strong blur, complete-image P2 has the highest AP50 of the three. Adaptive small-target recall falls from 31/62 to 0/62. These results show that slicing does not reliably recover information lost through heavy blur.

Blur also changes routing decisions. A clean-routing diagnostic applies clean-input route choices to the **same blurred branch predictions**. At sigma 3, this intervention adds 20 TP and 6 FP and changes pooled AP50 by about +0.26 percentage points. It uses information from the clean image and is an explanation tool rather than a blurred-input deployment policy.

![Fixed-rule P2 blur](results/p2_revision_2026-11-11/adaptive_followup/blur/adaptive_blur.png)

[Stability figure](results/p2_revision_2026-11-11/adaptive_followup/stability/gate_stability.png) · [Selection frequencies](results/p2_revision_2026-11-11/adaptive_followup/stability/selection_frequency.csv) · [Blur metrics](results/p2_revision_2026-11-11/adaptive_followup/blur/robustness_metrics.csv)

### J. Exact merge-NMS attribution

The new selected example is **beach_bird_1548.jpg**. Selection uses the largest complete-image-minus-fusion TP loss among comparison images with 1–4 GT boxes, followed by FP increase and image ID.

The experiment records native complete-image and tile outputs, then replays edge filtering, merge NMS and detection caps. It verifies the reconstructed result against the production detector and checks greedy NMS decisions against torchvision NMS.

| Variant on the selected image | TP | FP | FN |
|---|---:|---:|---:|
| Complete-image P2 at confidence 0.25 | 3 | 2 | 1 |
| Complete-image P2 at the fusion threshold | 3 | 1 | 1 |
| Production P2 fusion at the fusion threshold | 2 | 5 | 2 |
| Same combined candidates with merge NMS disabled | 3 | 6 | 1 |

One correct complete-image detection is suppressed by a higher-scoring tile box whose IoU with that GT is below 0.5. This demonstrates a merge-NMS loss in the recorded case. Disabling merge NMS recovers the TP but also increases false positives, so it is a diagnostic intervention rather than a validated replacement method.

The trace starts after native per-pass NMS. GT-wise candidate overlap is inspected independently, while TP counts still follow one-to-one matching. A qualifying box for an already-unmatched GT does not automatically represent another lost complete-image TP.

![P2 NMS attribution](results/p2_revision_2026-11-11/nms_attribution/p2_nms_attribution.png)

[Complete-image versus fusion figure](results/p2_revision_2026-11-11/nms_attribution/p2_full_vs_fusion.png) · [Counterfactual metrics](results/p2_revision_2026-11-11/nms_attribution/counterfactual_metrics.csv) · [GT attribution](results/p2_revision_2026-11-11/nms_attribution/gt_attribution.csv)

### K. Strong-blur failure cases

K reuses I's saved clean and sigma-3 predictions without new inference or tuning. It tracks which clean-input GT matches are lost and which new matches appear under blur.

For complete-image P2:

```text
425 clean TP − 199 lost matches + 7 new blurred matches = 233 blurred TP
```

The 199 lost matches are divided into observable retained-output categories:

| Category under sigma-3 blur | Lost complete-image TP |
|---|---:|
| No retained box with IoU ≥0.1 | 21 |
| Retained overlap, but best IoU is 0.1 to <0.5 | 38 |
| A retained box has IoU ≥0.5, but its score is below the fixed threshold | 139 |
| Matching competition at the operating threshold | 1 |

Most lost matches in this example set still have a sufficiently localized box whose score falls below the fixed output threshold. This describes the observed outputs. It does not establish why the scores changed or show that lowering the threshold would improve AP.

Three selected cases illustrate different effects:

| Image | Observation | Figure |
|---|---|---|
| **1373** | Full-image small-target TP falls from 21 to 1; the gate count falls from 63 to 22 and still triggers fusion | [Shared-region view](results/p2_revision_2026-11-11/strong_blur_cases/beach_bird_1373_zoom.png) |
| **1393** | Gate count falls from 28 to 12; restoring the clean route adds 11 TP and 3 FP at sigma 3 | [Shared-region view](results/p2_revision_2026-11-11/strong_blur_cases/beach_bird_1393_zoom.png) |
| **1640** | Restoring the clean route adds 2 TP and 3 FP, while single-image AP50 falls by 8.25 percentage points | [Shared-region view](results/p2_revision_2026-11-11/strong_blur_cases/beach_bird_1640_zoom.png) |

The crops use the same region across methods and conditions. Displayed TP/FP/FN counts refer to the whole image. Cases are selected to explain effects and do not estimate how common those effects are. Single-image AP differences do not add up to the pooled AP difference.

![Strong-blur failure summary](results/p2_revision_2026-11-11/strong_blur_cases/strong_blur_failure_summary.png)

[Lost-match categories](results/p2_revision_2026-11-11/strong_blur_cases/lost_tp_categories.csv) · [Endpoint metrics](results/p2_revision_2026-11-11/strong_blur_cases/endpoint_metrics.csv) · [Selected cases and rules](results/p2_revision_2026-11-11/strong_blur_cases/selected_cases.json)

## 7. Notebook and repository guide

### Notebook workflows

| Workflow | What it produces |
|---|---|
| C | Three-method validation tables, PR curves, size and density results |
| D/E | Error categories, paired examples, localization and FROC-style curves |
| F | Independent matched CPU timing for PSO-SVM, P2 and P2 + slices |
| G | Recorded training costs and the frozen two-method test comparison |
| H | Adaptive slicing calibration, comparison and measured routing cost |
| I | Source-group bootstrap, cutoff sensitivity and fixed-rule blur |
| J | Newly selected P2 case and exact merge-NMS replay |
| K | Strong-blur match losses, score/localization categories and routing interventions |
| L | P2 identities, timing provenance and frozen formal-test release checks |

### Main files

```text
comp9517-bird-detection/
├── README.md
├── useful_code/
│   ├── bird_detection_experiments.ipynb   # Main executed workflow
│   ├── common.py                        # Paths, I/O and configuration
│   ├── detectors.py                     # Classical, P2 and slice inference
│   ├── evaluation.py                    # Active shared metrics and grouping
│   ├── frozen_test_evaluator.py          # Original source-locked test scorer
│   ├── experiments.py                   # Validation, timing and experiment steps
│   ├── p2_workflow.py                    # P2 identity checks and archive handling
│   ├── analysis.py                      # Comparison and case figures
│   ├── adaptive_fusion.py               # H: prediction-based density gate
│   ├── adaptive_followup.py             # I: stability and blur
│   ├── nms_attribution.py               # J: native-candidate/NMS trace
│   ├── strong_blur_cases.py             # K: saved-output failure analysis
│   ├── p2_test_comparison.py             # Frozen P2/PSO test verification
│   ├── svm_training.ipynb / .py         # Original classical training and search
│   ├── train_pretrained.py              # Original YOLO training utility
│   ├── configs/                         # Frozen settings and P2 identity
│   ├── predictions/                     # Numerical detection exports
│   ├── evidence/                        # Search records, timing and P2 traces
│   ├── tests/                           # Engineering regression checks
│   └── PACKAGE_MANIFEST.csv             # Source/numerical artifact hashes
├── input_materials/                     # Dataset and original team handoffs
├── results/p2_revision_2026-11-11/       # Current report-ready figures/tables
└── verification/                        # Release and cache-only audit records
```

New runtime outputs go to the ignored `outputs_clean` directory. The training utilities retain their documented original scope. In particular, `train_pretrained.py` is the original YOLO training utility; the team handoff supplies a P2 checkpoint but no separate complete P2 training recipe.

## 8. Figures for the report and presentation

Open a PNG link to view or copy the full-resolution image. SVG versions are available for vector export. Notebook previews are compressed for convenient viewing; standalone figures retain their original resolution.

| Topic | PNG | SVG |
|---|---|---|
| Main validation comparison | [PNG](results/p2_revision_2026-11-11/validation/validation_comparison.png) | [SVG](results/p2_revision_2026-11-11/validation/validation_comparison.svg) |
| Target-size recall | [PNG](results/p2_revision_2026-11-11/validation/target_size_recall.png) | [SVG](results/p2_revision_2026-11-11/validation/target_size_recall.svg) |
| Formal test comparison | [PNG](results/p2_revision_2026-11-11/test/p2_pso_test_comparison.png) | [SVG](results/p2_revision_2026-11-11/test/p2_pso_test_comparison.svg) |
| Matched CPU timing | [PNG](results/p2_revision_2026-11-11/timing/matched_latency.png) | [SVG](results/p2_revision_2026-11-11/timing/matched_latency.svg) |
| H: Adaptive slicing | [PNG](results/p2_revision_2026-11-11/adaptive_fusion/adaptive_comparison.png) | [SVG](results/p2_revision_2026-11-11/adaptive_fusion/adaptive_comparison.svg) |
| I: Gate stability | [PNG](results/p2_revision_2026-11-11/adaptive_followup/stability/gate_stability.png) | [SVG](results/p2_revision_2026-11-11/adaptive_followup/stability/gate_stability.svg) |
| I: Fixed-rule blur | [PNG](results/p2_revision_2026-11-11/adaptive_followup/blur/adaptive_blur.png) | [SVG](results/p2_revision_2026-11-11/adaptive_followup/blur/adaptive_blur.svg) |
| J: NMS attribution | [PNG](results/p2_revision_2026-11-11/nms_attribution/p2_nms_attribution.png) | [SVG](results/p2_revision_2026-11-11/nms_attribution/p2_nms_attribution.svg) |
| K: Strong-blur summary | [PNG](results/p2_revision_2026-11-11/strong_blur_cases/strong_blur_failure_summary.png) | [SVG](results/p2_revision_2026-11-11/strong_blur_cases/strong_blur_failure_summary.svg) |

[Suggested figure captions and selected case images](results/p2_revision_2026-11-11/README.md).

For each report figure, state the image cohort, model/policy, operating thresholds and size definition where relevant. Use the formal two-method test table for the final test comparison. Use the H–K validation tables to discuss slicing, robustness and failures.

## 9. Verification and reproducibility

The completed P2 revision passed:

- **Nine engineering tests** covering fusion settings and geometry, explicit fresh execution, missing caches and rejection of an old checkpoint as P2.
- **All 13 notebook code cells** in a fresh cache-only kernel with SVM, YOLO and fusion detector construction blocked; detector construction calls remained zero.
- A complete run of the local working notebook using the saved P2 exports.
- SHA-256 checks for **101 source/numerical package files** and syntax checks for 15 Python modules.
- P2 identity checks across validation, adaptive slicing, blur, NMS attribution and strong-blur analysis.
- Verification that the active matching/AP functions agree with the original formal-test evaluator.
- Reproduction of both frozen test metric rows on the same official 240 image IDs.

Run the engineering tests from the repository root:

```bash
python -m unittest discover -s useful_code/tests -v
```

Evidence: [release checks](verification/p2_release_checks.json) · [cache-only audit](verification/p2_cache_only_audit.json) · [engineering checks](verification/p2_engineering_checks.json) · [package checks](verification/p2_package_checks.json) · [source manifest](useful_code/PACKAGE_MANIFEST.csv).

Historical PSO support archives preserve their original files and metadata, which may include baseline or original-YOLO names. The active method list selects the current methods explicitly and verifies P2 identities before using P2 results.

## 10. Limitations and future work

The current evidence supports strong P2 performance relative to this classical pipeline, small overall AP differences between complete-image P2 and always-on slicing, and clear failure cases under blur. It also shows that adaptive slicing changes the balance between accuracy, false positives, recall and computation.

The main limitations are:

- **Development-data reuse:** P2 checkpoint selection used validation. H–K provide development findings rather than independent holdout confirmation.
- **Historical test exposure:** Earlier test results were already observed during the project. The final comparison preserves frozen settings and does not claim a newly untouched test set.
- **Single supplied neural checkpoint:** This comparison does not isolate the effect of the P2 head from other training differences or estimate variation across training seeds.
- **Threshold dependence:** Precision, recall and detection counts depend on the chosen output threshold. H uses a separate calibration protocol from the main fixed-0.25 P2 comparison.
- **Small robustness sample:** Blur uses 48 selected validation images. The selected NMS and blur cases explain mechanisms but do not estimate their frequency in a new dataset.
- **Observed-output scope:** K analyzes retained boxes, and J begins after native per-pass NMS. Neither exposes every raw network proposal or establishes an internal feature-level cause.
- **Hardware-specific timing:** CPU latencies describe one machine, sample and implementation. Complete P2 training time is not established by the supplied records.

Future work could measure classical proposal recall to locate its main bottleneck, repeat neural comparisons across seeds, test blur-aware training, compare improved fusion rules on validation, and reduce adaptive inference cost by sharing the first complete-image pass. Any chosen replacement should be fixed before a new independent final evaluation.

## 11. Original experiments and references

The complete original four-method code, figures, reports and H–K experiments remain available on:

**[archive/original-yolo-experiments](https://github.com/Jackyliupds/comp9517-bird-detection/tree/archive/original-yolo-experiments)** — original snapshot `7e628b9`.

Use `main` for the current P2 workflow. Preserve the original model names, thresholds and size definitions when referring to archived results.

Project resources and method references:

- [Original P2/PSO final-test handoff](input_materials/p2_test_handoff/README_test.md)
- [Ultralytics implementation](https://github.com/ultralytics/ultralytics)
- [Dalal and Triggs: Histograms of Oriented Gradients for Human Detection](https://doi.org/10.1109/CVPR.2005.177)
- [Cortes and Vapnik: Support-Vector Networks](https://doi.org/10.1007/BF00994018)
- [Kennedy and Eberhart: Particle Swarm Optimization](https://doi.org/10.1109/ICNN.1995.488968)
