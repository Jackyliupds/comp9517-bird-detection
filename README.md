# COMP9517 Bird Detection

## Start here if you are new to the project

This project finds birds in photos. A detector returns a rectangle around each likely bird and a score for that rectangle. Start with one image, then use the experiment notebook to score a whole set of images.

### 1. Get the files and install Python packages

Accept the GitHub collaborator invitation and sign in. In a terminal, run:

```bash
git clone https://github.com/Jackyliupds/comp9517-bird-detection.git
cd comp9517-bird-detection
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r useful_code/requirements.txt
python -m pip check
```

The pinned environment was verified on macOS ARM64 with Python 3.14.2. In Windows PowerShell, use `py -3.14 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in place of the two environment commands. Package availability can differ by platform. For the notebooks, open the repository in VS Code with the Python and Jupyter extensions and select the `.venv` Python interpreter as the kernel.

### 2. Locate the dataset and model files

Open `input_materials/Beach Bird Detection Dataset v1.0/`. It should contain `dataset_manifest.csv`, plus `images/` and `labels/`, each with `train/`, `val/` and `test/` subfolders. The private repository supplies these files. If you received the source-only ZIP, get the original input folder from the project team and keep the same layout. The manifest identifies the official splits. The label files tell the evaluator where the birds actually are.

For fresh prediction with the original models, check for these files inside `input_materials/`:

- `YOLO_validation_handoff_maxdet1000_20261028/best.pt` for YOLO11n and tile fusion.
- `pso_svm_outputs/full_812ca0e0576d/models_LOCAL_ONLY.joblib` and `frozen_settings.json` from the same SVM run. The settings file is also packaged under `useful_code/configs/svm/` for replay.

The example below only needs the YOLO weights and one image. If your files are elsewhere, pass explicit paths to `Config` in the notebook setup cell. See the [input layout and path overrides](useful_code/README.md).

### 3. Draw your first prediction

From the repository root, run `cd useful_code` and then `python`. Paste these lines at the Python prompt. The example picks the first validation JPEG, draws boxes with scores of at least 0.25, and writes the result outside the source folder.

```python
from PIL import Image, ImageDraw
from common import Config
from detectors import YOLODetector

cfg = Config()
image_path = sorted((cfg.dataset / 'images' / 'val').glob('*.jpg'))[0]
detector = YOLODetector(cfg.weights, cfg.output / 'runtime')
image = Image.open(image_path).convert('RGB')
draw = ImageDraw.Draw(image)
for prediction in detector.predict_file(image_path):
    if prediction['score'] >= 0.25:
        draw.rectangle(prediction['box'], outline='red', width=2)

output = cfg.output / 'first_prediction.png'
output.parent.mkdir(parents=True, exist_ok=True)
image.save(output)
print(output)
```

Open the printed path. It defaults to `outputs_clean/first_prediction.png` at the repository root. A photo can have zero boxes at the example threshold. The threshold here is for display. The main experiment uses its own calibrated thresholds. Enter `exit()` to leave Python.

### 4. Train from the supplied code

- **YOLO11n**. From `useful_code/`, run `python train_pretrained.py` to check the dataset and print the configuration. For a one-epoch demonstration, start `python` in that directory and run the snippet below. It uses the training and validation splits and writes a separate demo run.
- **Full YOLO11n reproduction**. Run `python train_pretrained.py --train`. The original preset uses CPU, 512-pixel inputs and up to 100 epochs. On the first run, Ultralytics can download the initial pretrained weights. If you already have the official `yolo11n.pt`, add `--weights /path/to/yolo11n.pt`. After training, find `results.csv`, `execution.json` and `weights/best.pt` under `outputs_clean/yolo_training/<timestamp>/model/`.
- **HOG + SVM and PSO-SVM**. Open [svm_training.ipynb](useful_code/svm_training.ipynb), select the project kernel, and read the configuration cell. Set `TRAIN_SVM = True` to start training. Use the quick preset for a smoke check or the full preset for the main evaluation protocol. Run the cells in order. The notebook writes the trained model bundle and `frozen_settings.json` under `outputs_clean/svm_training/`.
- **Tile fusion**. The original fusion pipeline uses the same trained YOLO11n weights. It runs prediction on the whole image and on overlapping crops, then combines the boxes. Its entry point is `FusionDetector` in [detectors.py](useful_code/detectors.py).

```python
from common import Config
from train_pretrained import TRAIN_ARGS, train

TRAIN_ARGS.update(epochs=1, close_mosaic=0)
print(train(Config(output='../outputs_demo')))
```

The demo prints the run directory after the first epoch completes. Open the `results.csv` there to see the recorded loss and validation metrics. Run full training from a new terminal process so it uses the original preset.

### 5. Reproduce the metrics and find the output

Open [bird_detection_experiments.ipynb](useful_code/bird_detection_experiments.ipynb) and run the setup and Workflow C cells in order. With `FRESH_VALIDATION = False`, the notebook reads the saved predictions and scores them against the dataset labels. This route reproduces the metrics without loading the trained models. Find `overall_metrics.csv` in the validation output folder under `outputs_clean/`. AP50 summarizes how well ranked boxes match the labeled birds. Precision and recall describe false alarms and missed birds at the chosen score threshold.

For the archived final test comparison, set `RUN_FINAL_TEST = True` and `FRESH_TEST = False` in the setup switches, rerun the setup and validation first, then run Workflow G. Its score table is `outputs_clean/test/overall_metrics.csv`. For newly trained models, use the new SVM run directory and YOLO `weights/` directory in `Config`, choose a fresh output directory, and enable `FRESH_VALIDATION` before freezing settings. Use `RUN_FINAL_TEST = True` and `FRESH_TEST = True` only when ready to generate fresh predictions for the final comparison. See the [full reproduction guide](useful_code/README.md) for the exact path overrides.

The P2 follow-up has its own configuration and exporter on the [YOLO validation branch](https://github.com/Jackyliupds/comp9517-bird-detection/tree/yolo-validation-followup). Use that package for the P2 checkpoint. The training and notebook commands above reproduce the original four-method workflow.


**Bird localization with classical machine learning, pretrained YOLO, and full-image plus tiled inference.**

This private course-project repository compares four detection pipelines on the **Beach Bird Detection Dataset v1.0** using a shared evaluation protocol. It includes training and inference code, the original input materials, saved predictions, quantitative comparisons, inference benchmarks, and representative success and failure cases.

Further development experiments investigate density-gated fusion, Gaussian-blur robustness, and the mechanisms behind selected failures. Their results are reported separately from the main four-method test comparison.

**Start here:** [Main experiment notebook](useful_code/bird_detection_experiments.ipynb) · [Detailed reproduction guide](useful_code/README.md) · [Executed code audit](verification/code_audit_latest.ipynb)

## Contents

- [Project overview](#project-overview)
- [Repository structure](#repository-structure)
- [Dataset and evaluation protocol](#dataset-and-evaluation-protocol)
- [Getting started](#getting-started)
- [Notebook workflows](#notebook-workflows)
- [Main results](#main-results)
- [Inference and training costs](#inference-and-training-costs)
- [Further experiments and findings](#further-experiments-and-findings)
- [Verification and reproducibility](#verification-and-reproducibility)
- [Limitations](#limitations)
- [Course submission](#course-submission)
- [Attribution and references](#attribution-and-references)

## Project Overview

The project studies detection accuracy, computational cost, and failure behavior across classical and neural pipelines.

| Pipeline | Description | Training relationship |
|---|---|---|
| **HOG + RBF-SVM** | Candidate windows, 324-dimensional HOG features, standardization, PCA to 64 dimensions, SVM scoring, and NMS | Classical baseline with hard-negative mining |
| **HOG + PSO-SVM** | The same feature and detection pipeline, with PSO-selected SVM hyperparameters | Eight particles and eight iterations for the recorded full search |
| **Full-image YOLO11n** | Detection on the complete image | Fine-tuned from COCO-pretrained YOLO11n weights |
| **Full-image + tiled YOLO fusion** | A full-image pass combined with overlapping tile predictions, followed by edge filtering and merge NMS | Shares the full-image YOLO checkpoint; no additional training |

The fusion implementation uses **256 × 256 tiles**, **128-pixel overlap**, a **2-pixel internal-edge margin**, and **merge NMS at IoU 0.5**. Native passes use a confidence floor of 0.001, NMS IoU 0.7, input size 512, and a 1,000-box limit. The shared 300-box evaluation cap is applied after fusion.

Implementation: [detectors.py](useful_code/detectors.py). Original-source provenance: [fusion evidence](useful_code/evidence/fusion/).

## Repository Structure

```text
comp9517-bird-detection/
├── useful_code/                         # Current source and reproduction package
│   ├── bird_detection_experiments.ipynb # Main entry point: Workflows C-K
│   ├── svm_training.ipynb               # Explicit SVM/PSO training entry point
│   ├── common.py                       # Paths, configuration, I/O, and hashes
│   ├── detectors.py                    # Shared classical and YOLO detectors
│   ├── evaluation.py                   # Matching, AP, calibration, and grouping
│   ├── experiments.py                  # Evaluation, timing, and experiment control
│   ├── analysis.py                     # Comparison plots and case diagnostics
│   ├── adaptive_fusion.py              # Prediction-based density gate
│   ├── adaptive_followup.py            # Gate stability and fixed-rule blur study
│   ├── nms_attribution.py              # Exact merge-NMS tracing for image 1497
│   ├── strong_blur_cases.py            # Strong-blur case selection and diagnosis
│   ├── svm_training.py                 # HOG/SVM training and PSO search
│   ├── train_pretrained.py             # Explicit YOLO11n fine-tuning
│   ├── configs/                        # Frozen settings and model identities
│   ├── predictions/                    # Numerical detection exports
│   ├── evidence/                       # Logs, benchmarks, and analysis records
│   ├── requirements.txt                # Pinned dependencies
│   ├── tests/                          # Synthetic engineering-contract checks
│   └── PACKAGE_MANIFEST.csv            # Source-package sizes and SHA-256 hashes
├── input_materials/                    # Dataset, models, and original team handoffs
├── results/                            # Historical experiment archive
├── verification/                       # Executed audit and current result snapshots
│   ├── code_audit_latest.ipynb
│   ├── code_audit_checks.json
│   ├── metrics/
│   └── figures/
└── README.md
```

New runs create **`outputs_clean/`** beside these folders. The current code generates its outputs there and does not read the old `results/` directory. Selected audit tables and a test figure are preserved under `verification/`; the generated output directory itself is excluded from Git.

## Dataset and Evaluation Protocol

The official dataset contains 1,900 images. Original images are 512 × 512 pixels, and the supplied splits are preserved.

| Split | Images | Annotated birds | Use |
|---|---:|---:|---|
| Training | 1,369 | 8,663 | Model fitting, feature preparation, and size-group definitions |
| Validation | 291 | 1,843 | Calibration, development comparisons, and further experiments |
| Test | 240 | 1,518 | Final four-method comparison with frozen validation settings |

The shared evaluator applies:

- **Single-class AP50:** one-to-one, score-ordered matching at IoU ≥ 0.5, with 101-point interpolated AP.
- **Maximum detections:** at most 300 postprocessed boxes per original image.
- **Operating thresholds:** a separate maximum-F1 threshold for each main method, selected on the same 64 calibration images. AP uses all retained scores.
- **Development comparison:** 203 validation images outside the SVM search/calibration source groups, containing 1,436 annotated birds. All-291 results are also exported.
- **Target size:** normalized-area tertiles derived from training annotations.
- **Image density:** empty, low (1-4), medium (5-16), and high (>16), using supplied GT counts for descriptive grouping.

The validation comparison remains development evidence: YOLO checkpoint selection used validation data. Historical SVM test predictions already existed, so this project does not claim a newly untouched test set.

Sources: [dataset manifest](input_materials/Beach%20Bird%20Detection%20Dataset%20v1.0/dataset_manifest.csv), [evaluator](useful_code/evaluation.py), and [archived validation protocol](useful_code/predictions/validation/comparison_summary.json).

## Getting Started

### 1. Clone and configure the environment

Repository access requires an accepted collaborator invitation while the repository remains private.

```bash
git clone https://github.com/Jackyliupds/comp9517-bird-detection.git
cd comp9517-bird-detection

python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r useful_code/requirements.txt
```

The verified environment is **Python 3.14.2 on macOS ARM64**. Select the environment as the kernel in a Jupyter-capable IDE. Other operating systems and dependency versions have not been validated. See [requirements.txt](useful_code/requirements.txt) for the pinned environment.

### 2. Keep inputs in their expected locations

This private archive includes the original inputs under `input_materials/`. The default dataset path is:

```text
input_materials/Beach Bird Detection Dataset v1.0/
```

The source package expects the official images, labels, and dataset manifest to retain their original identities. Saved-prediction rescoring requires the dataset, but does not require model files. Fresh inference additionally requires the supplied SVM bundle and YOLO checkpoint.

For different paths, edit `Config(...)` in the setup cell. `COMP9517_INPUTS` changes the input root, and `COMP9517_OUTPUTS` changes the generated-output root.

### 3. Run the main notebook

Open [bird_detection_experiments.ipynb](useful_code/bird_detection_experiments.ipynb) and run its cells in order from the repository root or `useful_code/`.

**Default execution verifies saved predictions, recomputes scores, and generates tables and figures.** Inference timing and training are explicit actions. The GitHub review copy retains inline figures so recorded results can also be inspected without executing the notebook.

**Cache-only policy:** `fresh=False` never falls back to detector execution. Missing prediction files or required metadata stop with an actionable error; invalid hashes/identities also stop. Restore verified artifacts or explicitly enable the relevant fresh-inference switch. Partial four-method archives are not silently completed.

| Switch | Default | Effect when enabled |
|---|---|---|
| `RUN_FIGURES` | `True` | Generate and display the relevant figures |
| `RUN_CASES` | `True` | Generate the original success/failure case analysis |
| `FRESH_VALIDATION` | `False` | Run detectors for new validation predictions |
| `RUN_FINAL_TEST` | `False` | Recompute final-test metrics using frozen settings |
| `FRESH_TEST` | `False` | Generate new test predictions when final testing is enabled |
| `RUN_TIMING` | `False` | Measure all four detectors on the matched timing subset |
| `RUN_BLUR` | `False` | Run new inference for the legacy three-method blur experiment |
| `FRESH_ADAPTIVE_VALIDATION` | `False` | Regenerate the full/fusion branches for Workflow H |
| `RUN_ADAPTIVE_TIMING` | `False` | Measure the separate three-method adaptive benchmark |
| `FRESH_ADAPTIVE_BLUR` | `False` | Regenerate the fixed-rule blur branches for Workflow I |
| `FRESH_NMS_1497` | `False` | Capture a new native-output trace for image 1497 |

To reproduce the four final-test rows from archived predictions, set **`RUN_FINAL_TEST=True` and `FRESH_TEST=False`**, then run validation before Workflow G. In a new output directory, the default disabled test stage does not generate test figures; existing test figures are only previewed and explicitly labelled.

### 4. Training and other execution modes

- **SVM/PSO:** open [svm_training.ipynb](useful_code/svm_training.ipynb). `TRAIN_SVM=True` explicitly starts training. The full preset is used for the formal protocol; the quick preset is a smoke test.
- **YOLO:** [train_pretrained.py](useful_code/train_pretrained.py) checks configuration by default. `--train` explicitly starts fine-tuning.
- **Fresh inference:** prepare the original model files and use an empty output directory to avoid reusing matching prediction checkpoints.

Detailed paths, generated artifacts, compatibility notes, and training instructions are in the [reproduction guide](useful_code/README.md). Original-artifact case studies and saved branch experiments have their own identity checks; they should not be treated as generic evaluations of an arbitrary newly trained checkpoint.

Fusion configuration is copied per detector instance. Every entry in `fusion_settings` controls the executed grid, native passes, filtering, merging, or limits; optional overrides use `FusionDetector(..., fusion_settings={...})`. The defaults above retain the recorded detection behavior. `generate_predictions(..., methods=('yolo_full',))` checks and hashes only YOLO model dependencies. SVM-only exports likewise do not require YOLO weights. The default all-method export still requires both model families.

## Notebook Workflows

| Workflow | Purpose | Main outputs |
|---|---|---|
| **C** | Shared validation evaluation and threshold calibration | Overall metrics, PR curves, size and density tables |
| **D/E** | Success/failure cases, localization, FROC, and optional legacy blur | Paired cases, shared-region enlargements, and error diagnostics |
| **F** | Matched four-method inference benchmark | Recorded or fresh latency tables and figure |
| **G** | Training-cost evidence and frozen final testing | Training audit, test metrics, size/density comparison |
| **H** | Exploratory density-gated fusion | Calibration candidates, frozen routing rule, development metrics, separate latency benchmark |
| **I** | Gate stability and fixed-rule blur robustness | Group bootstrap, cutoff sensitivity, blur metrics, routing diagnostics |
| **J** | Exact merge-NMS attribution for image 1497 | Candidate fates, actual suppressor pairs, and diagnostic interventions |
| **K** | Representative strong-blur failures | Lost-TP categories, three selected cases, and routing-only comparisons |

## Main Results

### Validation development comparison

The following AP50 values use the **203-image comparison cohort** and the original saved four-method validation predictions.

| Method | AP50 |
|---|---:|
| HOG + RBF-SVM | 4.81% |
| HOG + PSO-SVM | 3.70% |
| Full-image YOLO11n | 84.82% |
| Full-image + tiled fusion | 86.75% |

[Validation metric snapshot](verification/metrics/validation_overall_metrics.csv) includes both the 291-image and 203-image cohorts.

### Final test comparison

The following results use **240 test images and 1,518 annotated birds**. Precision, Recall, and F1 use the original frozen per-method thresholds.

| Method | AP50 | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| HOG + RBF-SVM | 2.90% | 11.55% | 4.08% | 6.03% | 62 | 475 | 1,456 |
| HOG + PSO-SVM | 3.48% | 9.31% | 5.93% | 7.24% | 90 | 877 | 1,428 |
| Full-image YOLO11n | **86.60%** | **87.21%** | 78.59% | **82.67%** | 1,193 | **175** | 325 |
| Full-image + tiled fusion | 84.98% | 83.61% | **79.64%** | 81.58% | **1,209** | 237 | **309** |

![Four-method final-test comparison](verification/figures/test_comparison.png)

[Test metric snapshot](verification/metrics/test_overall_metrics.csv) · [Raw predictions and provenance](useful_code/predictions/test/)

**Interpretation.** YOLO-based pipelines substantially outperform the HOG-SVM pipelines. PSO improves test AP50 slightly but reduces validation AP50, so its benefit is limited and inconsistent. Fusion adds 16 TP and 62 FP relative to full-image YOLO on the test set, improving Recall while reducing AP50 and F1. Its net TP gain is concentrated in the high-density group. Pretraining and learned features are possible explanations for the neural advantage; their individual contributions were not isolated experimentally.

The three non-fusion test rows are verified historical exports rescored with the shared evaluator. Fusion test predictions come from the supplied algorithm implemented and run locally. Their provenance is recorded separately.

## Inference and Training Costs

### Matched inference benchmark

All four methods were measured on **the same 48 validation images for three passes**, giving **576 measured detector calls** and **12 passing accuracy checks**, on an Apple M5 CPU system.

| Method | Mean latency (ms/image) | Median (ms/image) | P95 (ms/image) |
|---|---:|---:|---:|
| HOG + RBF-SVM | 3,752.69 | 3,747.90 | 3,831.50 |
| HOG + PSO-SVM | 4,340.97 | 4,338.00 | 4,405.76 |
| Full-image YOLO11n | **18.40** | **17.56** | **24.65** |
| Full-image + tiled fusion | 161.26 | 159.37 | 170.89 |

The timed boundary includes warm-cache file reading/decoding, preprocessing or feature extraction, scoring, NMS, the common cap, and frozen-threshold output. Model loading, warmups, metric calculation, plotting, and exports are excluded. Each SVM detector performs its own feature extraction. Torch uses four threads; OpenCV parallelism is disabled. A BLAS limit of one is requested, while actual Apple Accelerate worker counts are unverified.

These latency measurements use a separate cohort from the 240-image accuracy comparison. See the [benchmark evidence](useful_code/evidence/timing_4method/) for raw samples, protocol, and accuracy checks. The historical 240-image SVM export durations use a different run and are kept separate.

### Training-cost evidence

| Item | Recorded cost | Interpretation |
|---|---:|---|
| PSO candidate evaluations | 2,519.54 s | Sum of 64 candidate fits and cached validation detection/evaluation; excludes validation-feature preparation and final fitting |
| YOLO saved training segments | 20,856.94 s | Approximately 5 h 48 min, including training-time validation |
| YOLO segments plus discarded repeated passes | 21,193.24 s | Alternative approximate subtotal of 5 h 53 min; not added to the preceding row |
| SVM/PSO-SVM final fitting and complete training | Not recorded | Original timers were lost; unsupported estimates are excluded |
| Additional fusion training | 0 | Uses the same trained YOLO checkpoint |

YOLO fine-tuning was performed on an AMD Ryzen 7 H 255 CPU, with four threads requested, batch size 4, 512-pixel inputs, and 100 saved epochs. These training records and the local inference benchmark concern different machines and timing scopes. A complete, directly comparable training-wall-time table is unavailable.

Sources: [YOLO logs](useful_code/evidence/yolo/), [PSO search records](useful_code/evidence/svm/), and the training-cost audit in Workflow G.

## Further Experiments and Findings

### Density-gated fusion and stability: H-I

The selector counts full-image predictions at score ≥0.408140 and invokes fusion when that count reaches **16**. Ground-truth density is not an inference input. The cutoff is selected on the 64 calibration images from a predefined candidate grid.

On the 203-image development cohort, 20 images use fusion and adaptive AP50 is **88.24%**, compared with **84.82%** for full-image YOLO and **86.75%** for current-version always-on fusion. This separate experiment recalibrates all three operating thresholds; its fusion threshold is 0.464081, rather than the main comparison's 0.471349.

A separate 48-image, three-pass benchmark gives mean latencies of **18.98 ms** for full-image YOLO, **172.67 ms** for always-on fusion, and **61.98 ms** for the adaptive policy. Adaptive P95 is **205.43 ms**, so lower average latency does not imply lower tail latency. Routed images currently pay for a repeated full-image pass inside the fusion detector.

In 200 calibration source-group bootstrap samples, cutoff 16 is selected 51% of the time, cutoff 24 in 29.5%, and full-image-only in 19.5%. These are conditional development results. The hypothesis was motivated by already-observed test-density results, and no independent adaptive test result is claimed.

Evidence: [adaptive fusion](useful_code/evidence/adaptive_fusion/) and [stability/blur follow-up](useful_code/evidence/adaptive_followup/).

### Image 1497: merge-NMS attribution, J

In the current local rerun, three correct full-image detections are suppressed by higher-scoring tile boxes whose GT IoU is below 0.5. Exact greedy suppression indices agree with torchvision NMS, and reconstructed predictions agree with the untouched production detector.

| Diagnostic | TP | FP | FN |
|---|---:|---:|---:|
| Full-image YOLO | 3 | 1 | 1 |
| Production fusion | 0 | 4 | 4 |
| Same combined candidates with merge NMS disabled | 3 | 10 | 1 |

The fourth GT has no native candidate reaching IoU 0.5 before merge NMS. The caps and the two main confidence thresholds do not explain the three lost TP. Removing merge NMS restores TP but adds false positives, so that intervention is diagnostic rather than a validated replacement.

Evidence: [1497 candidate and suppressor trace](useful_code/evidence/nms_attribution_1497/). This trace starts after native per-pass NMS and represents the current rerun, not a reconstruction of unrecorded historical intermediates.

### Strong-blur failures: I-K

The fixed 48-image subset contains 586 GT, including 296 small targets. From clean input to Gaussian sigma 3, full-image AP50 falls from **81.44% to 48.89%**, and small-target Recall from **59.12% to 8.11%**.

Of 242 full-image clean TPs lost under strong blur, **170 still have a retained box with GT IoU ≥0.5 but score below the frozen threshold**, 68 have a retained localization gap, and four have no retained overlap ≥0.1. Nine new blurred-input matches give 424 - 242 + 9 = 191 TP. These categories describe retained predictions and do not identify internal feature failures or unrecorded NMS decisions.

| Selected image | Observation |
|---|---|
| **1373** | Full-image small TP falls from 34 to 4; the routing count falls from 42 to 9 |
| **1390** | Restoring clean-input routing on the same blurred predictions improves TP/FP from 9/5 to 12/3 |
| **1370** | The same intervention leaves TP at 5, adds one FP, and reduces single-image AP by 12.89 percentage points |

Across all 48 images, restoring clean routing adds four TP and eight FP while pooled AP50 falls **2.45 percentage points**. Fusion is therefore useful in some blurred scenes and harmful in others. The clean-routing intervention requires clean-input decisions and is not a deployable blurred-input policy. Case selection is post-hoc; neither a changed gate nor a lower threshold is validated as a fix.

Evidence: [strong-blur case analysis](useful_code/evidence/strong_blur_cases/) and [saved blur branches](useful_code/predictions/adaptive_blur/).

## Verification and Reproducibility

The latest integrated audit ran the **12 main code cells in sequence**, in a new kernel and an empty output directory, with model locations deliberately unavailable. It reproduced eight validation rows, four test rows, figures, and Workflows H-K using the external dataset and packaged numerical artifacts.

The audit also parsed **12 Python modules including the regression-test module**, checked **118 source-manifest entries**, and confirmed that the source package remained unchanged. No retraining, new model inference, or new latency measurement occurred in this audit.

A separate [engineering regression record](verification/engineering_fixes_verification.ipynb) covers the configurable-fusion, strict cache-only, and method-specific dependency changes. Eight synthetic contract tests pass. On the fixed 48-image subset, full-image and fusion outputs exactly match the pre-refactor implementation in coordinates, scores, and ordering. A real YOLO-only export also succeeds without SVM model/settings files. These additional inference calls validate correctness and do not replace the recorded latency benchmark.

- [Executed audit notebook](verification/code_audit_latest.ipynb)
- [Machine-readable checks](verification/code_audit_checks.json)
- [Verification scope and artifact manifest](verification/)
- [Source-package file manifest](useful_code/PACKAGE_MANIFEST.csv)

Saved prediction identities, dataset/image/label hashes, and frozen settings are checked before rescoring. Available models can be hash-verified; when models are absent, the saved export's declared model identity is used and disclosed. Rescoring cannot recover discarded proposals or measure inference time.

J/K retain their archived producer hashes and separately disclose the current detector-source hash. Their model-free replay verifies saved data and reconstructed results; it does not relabel old predictions as output from today's source file. The engineering comparison separately verifies the current default detector behavior.

The executed audit notebook retains its original local paths as part of the record. Use the main notebook and reproduction guide for portable reruns.

## Limitations

- **Validation reuse:** checkpoint selection, calibration, and development analyses use validation data. The 203-image cohort does not create an independent model-selection holdout.
- **Prior test exposure:** historical SVM test exports existed before the unified comparison. Adaptive findings remain exploratory because their hypothesis followed observed test-density patterns.
- **Historical fusion differences:** the supplied source reproduces locally, but the historical fusion export is not numerically identical. On the fixed 48-image sample, historical AP50 is 85.8657% versus 85.6811% locally at the original threshold. Export/runtime versions differ; the cause is not isolated.
- **Timing scope:** inference benchmarks are warm-cache CPU measurements. Full historical SVM training costs and exact YOLO wall time are unavailable.
- **Model compatibility:** the historical SVM artifacts were trained with Python 3.12.14/scikit-learn 1.6.1. Local loading uses the pinned newer environment and produces compatibility warnings; original-artifact numerical checks passed. Cross-platform equivalence is not guaranteed.
- **Interpretation of cases:** selected examples support specific observed mechanisms. Gaussian-blur results concern a fixed development subset, and supplied labels may contain omissions. No labels are silently corrected.

## Course Submission

This GitHub repository is a **private collaboration and archival copy**. It intentionally includes original inputs, models, historical outputs, and recorded verification material.

The formal source-code deliverable is prepared separately from `useful_code/`: clear saved notebook outputs in a submission copy, refresh its manifest, exclude models, input/result images and runtime caches, and verify that the ZIP is **under 25 MB**. Keep the required numerical predictions/configurations/evidence and reproduction instructions. `input_materials/`, `results/`, `verification/`, and generated `outputs_clean/` are separate from that source-only package. Report and video deliverables are submitted separately.

## Attribution and References

SVM/PSO training is adapted from the teammate-provided `COMP9517_PSO_SVM_Bilingual(1).ipynb`; YOLO training settings come from the supplied `train_pretrained.py`. The portable fusion detector adapts `batch_predict_v4.py`, with its grid, edge filtering, coordinate restoration, and NMS retained. Original teammate materials are archived under `input_materials/`; the current pipeline does not import those external notebooks/scripts at runtime.

- Dataset: [Beach Bird Detection](https://www.kaggle.com/datasets/liugalhigh/beach-bird), with the supplied [dataset license](input_materials/Beach%20Bird%20Detection%20Dataset%20v1.0/LICENSE.md).
- Ultralytics: [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/).
- scikit-learn: [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html) and [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).
- Dalal and Triggs. *Histograms of Oriented Gradients for Human Detection.* CVPR, 2005.
- Kennedy and Eberhart. *Particle Swarm Optimization.* ICNN, 1995.

For complete experiment settings, provenance, and execution details, see [useful_code/README.md](useful_code/README.md).
