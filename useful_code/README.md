# COMP9517: Source and Reproduction Package

Start with `bird_detection_experiments.ipynb`. The default workflow **rescores packaged historical predictions** and generates new numeric tables and figures. After preparing the external dataset, it can run without trained model files and without the project's old results directory. Fresh inference, timing, blur, and training are separate explicit actions.

All code, notebook prose, and package documentation are in English. No trained models, input images, standalone result images, HTML reports, or runtime caches are included. The GitHub notebook retains saved inline figures for convenient review; clear its cell outputs before preparing the source-only assignment ZIP.

## Package Contents

```text
useful_code/
  bird_detection_experiments.ipynb   # Validation, cases, timing, training costs, final test
  svm_training.ipynb           # SVM/PSO training; disabled by default
  common.py                   # Portable paths and artifact I/O
  detectors.py                # Shared HOG, proposals, transformations, scoring, NMS, detectors
  evaluation.py               # Common matching, AP, threshold selection, grouping
  experiments.py              # Experiment orchestration and historical time audit
  analysis.py                 # Comparison, cases, localization, FROC, blur plots
  adaptive_fusion.py          # Exploratory prediction-only density gate and validation comparison
  adaptive_followup.py        # Fixed-rule stability bootstrap and blur diagnostics
  nms_attribution.py          # Image 1497: verified candidate-to-suppressor tracing
  strong_blur_cases.py        # Fixed sigma-3 failure cases: score, localization and routing
  svm_training.py             # Sampling, hard negatives, scaling/PCA, SVM, PSO
  train_pretrained.py         # Explicit YOLO11n fine-tuning
  tests/                      # Synthetic engineering-contract regression checks
  requirements.txt
  configs/
    model_identity.json       # Declared hashes of models behind saved predictions
    svm/                      # Frozen settings and selected-image IDs
    yolo/                     # Historical training args and environment lock
    fusion/                   # Historical fusion export metadata
  evidence/
    source_manifest.csv       # Original and packaged file hashes
    svm/                      # PSO trials, run summary, missing-timer confirmation
    yolo/                     # Training CSV, four raw logs, supplied time summary
    timing/                   # Recorded 48-image, three-pass benchmark and runtime audit
    timing_4method/            # New four-method benchmark, raw samples and accuracy checks
    fusion/                   # Original source identity and reproduction audit
    robustness/               # Recorded blur metrics, subset and experiment summary
    adaptive_fusion/          # Recorded gate-selection results and separate matched latency
    adaptive_followup/        # Conditional calibration bootstrap and fixed-rule blur evidence
    nms_attribution_1497/      # Recorded native candidates and exact merge-NMS diagnosis
    strong_blur_cases/        # Selected strong-blur cases, ranked rules and numerical diagnosis
  predictions/
    validation/               # Four methods, original-image boxes and scores
    test/                     # Four methods; separate provenance for new fusion inference
    adaptive_validation/      # Same-version full/fusion branches for exploratory gate rescoring
    adaptive_blur/            # Verified full/fusion branches at four Gaussian-blur levels
  README.md
```

Historical paths inside copied metadata/logs are provenance text, never paths the program opens. Original files are preserved byte-for-byte except prediction artifact manifests, which contain only the packaged subset of their original rows. Numerical prediction CSVs are not result images. Models and images remain external.

## 1. Environment

Verified environment: Python 3.14.2, macOS ARM64. Install the dependencies in a virtual environment and select that environment as the notebook kernel:

```bash
python -m pip install -r requirements.txt
```

The current versions are recorded in requirements.txt. Other environments have not been validated. The supplied historical SVM models were trained with Python 3.12.14/scikit-learn 1.6.1; loading them in the verified environment produces captured compatibility warnings, but scores and metrics passed reproduction checks. The default rescoring workflow does not load joblib or YOLO weights.

## 2. External Dataset

Download the assignment's **Beach Bird Detection Dataset v1.0** from [the specified Kaggle dataset](https://www.kaggle.com/datasets/liugalhigh/beach-bird). Keep its official splits and annotations unchanged. Extract it so the dataset root contains:

```text
Beach Bird Detection Dataset v1.0/
  dataset_manifest.csv
  images/train/     # 1369 JPEGs
  images/val/       # 291 JPEGs
  images/test/      # 240 JPEGs
  labels/train/
  labels/val/
  labels/test/
```

By default, place this dataset at `../input_materials/Beach Bird Detection Dataset v1.0` relative to useful_code. Alternatively set its exact location in the first notebook code cell:

```python
config = Config(dataset='/absolute/path/to/Beach Bird Detection Dataset v1.0')
```

This is the only external experiment input required for default historical rescoring. Images are still used for identity checks, image dimensions and case figures. Data and annotation hashes must match the saved exports; use the exact dataset release used in the assignment.

Outputs default to `../outputs_clean`, outside useful_code. Override with `Config(output=...)` or `COMP9517_OUTPUTS`. `COMP9517_INPUTS` changes the external input root. None of the current code reads the old project results directory.

## 3. Default Run: Historical Prediction Rescoring

Open `bird_detection_experiments.ipynb` from the package directory or its parent and run cells in order. Defaults:

| Switch | Default | Action |
|---|---|---|
| `FRESH_VALIDATION` | False | Read packaged predictions and recompute validation metrics |
| `RUN_FIGURES` | True | Generate PNG/SVG figures outside the package |
| `RUN_CASES` | True | Run paired cases, localization diagnostics and FROC |
| `RUN_TIMING` | False | Display recorded latency; do not start a new benchmark |
| `RUN_BLUR` | False | Do not run new blur inference; historical numbers are in evidence/robustness |
| `RUN_FINAL_TEST` | False | Final test rescoring requires explicit activation |
| `FRESH_TEST` | False | When final testing is enabled, prefer packaged raw test predictions |

Enable `RUN_FINAL_TEST=True` to reproduce all four test metric rows, with validation settings frozen first. No test thresholds are selected. Fusion test predictions were generated locally using the supplied original algorithm and the original frozen validation threshold. Their separate provenance is included alongside the archived three-method protocol.

**Cache-only execution:** `fresh=False` never authorizes inference. Missing validation/test exports or their required metadata raise an error listing the missing files. Restore the verified archive or explicitly enable the corresponding fresh switch. Invalid hashes/identities also stop execution; they do not trigger replacement predictions. Final testing requires a complete four-method export.

In predictions/test, frozen_test_protocol.json preserves the earlier three-method record, including its then-missing fusion status. Read fusion_provenance.json and four_method_test_provenance.json for the newly completed fusion row; the old snapshot is not rewritten as though it had already contained these results.

Common scoring uses IoU >= 0.5, one-to-one matching, 101-point AP50, and at most 300 postprocessed boxes per image. Maximum-F1 thresholds are selected on the same 64 calibration images; AP uses the entire retained ranking. Validation outputs include all 291 images and 203 outside SVM search/calibration source groups. Size boundaries come from training labels. These are development results; YOLO checkpoint selection used validation. Historical SVM test predictions already existed, so the project does not claim a newly untouched test set.

The program checks prediction-file hashes, dataset identity, image/annotation hashes, and frozen settings. If model files are available it also verifies their actual hashes. Without model files, model identities are **declared by the saved export**, not independently rechecked; this is explicitly recorded under `model_file_checks`. Rescoring is not fresh inference and cannot measure inference time or recover boxes removed before export.

New outputs include `validation`, `cases`, `advanced`, `training_evidence`, `training_costs.csv`, and `frozen_protocol.json`; optional stages add `test`, `timing`, or `robustness`. Packaged inputs are not overwritten.

### Inline Figures

With `RUN_FIGURES=True`, the notebook displays saved PNG figures directly below the corresponding workflow cells:

- C: validation overview plus a standalone small/medium/large target-size recall chart with percentage labels and GT counts, using the 203-image comparison cohort.
- D/E: classical success, small-target gain and fusion regression examples, followed by localization and FROC diagnostics. Other case figures remain available in the output directory.
- F: fresh timing when enabled, otherwise the explicitly labelled recorded benchmark.
- G: the test overview and standalone target-size recall chart for all 240 test images. When `RUN_FINAL_TEST=False`, existing test outputs are previewed with saved-result labels; the size chart can be redrawn from saved size_metrics.csv. A fresh output directory needs `RUN_FINAL_TEST=True` to generate the test metrics.
- G also displays an English table of fusion-minus-full-image TP/FP changes by scene density, including totals, and writes test/fusion_density_changes.csv. It uses current test tables or explicitly labelled saved density_metrics.csv. The descriptive comparison does not establish a validated adaptive fusion policy.
- Optional blur: robustness curves and input examples after `RUN_BLUR=True` completes. The default does not run new blur inference.
- H: exploratory density-gated fusion, a three-method validation table, routing plot and recorded matched timing. Defaults use packaged branch predictions; fresh inference/timing require explicit switches.
- I: conditional calibration group-bootstrap frequencies, nearby-cutoff sensitivity, and fixed-rule blur comparison. Defaults use packaged blur predictions. No primary rule or confidence threshold is retuned.

Figure display does not change detector settings, scoring or experiment switches. PNG/SVG files are still saved under `Config.output`. Clear the notebook's saved cell outputs before submission to exclude embedded result images; keep the display code so figures appear when the notebook is run.

## 4. Training and Fresh Inference

### SVM / PSO-SVM

Use `svm_training.ipynb`. Set `PROFILE='full'` and explicitly set `TRAIN_SVM=True` to train the full preset. The default quick preset only checks the pipeline and does not replace the historical full models. Training reads train/validation only and writes a timestamped directory under outputs_clean/svm_training containing:

- models_LOCAL_ONLY.joblib
- frozen_settings.json and selected_images.json
- pso_trials.csv and timing_seconds.json

Do not use the quick preset with the full evaluation protocol, which expects 24 search and 64 calibration images. Full training and inference can take substantial time. New timings are new measurements, not recovered historical durations.

### YOLO11n

`python train_pretrained.py` checks the training configuration. `python train_pretrained.py --train` explicitly starts CPU fine-tuning from COCO-pretrained YOLO11n; the initial weights may be downloaded. Optional arguments: `--inputs`, `--output`, `--weights`. To use a dataset at another location from a kernel:

```python
from train_pretrained import train
trained_yolo = train(config)
```

Defaults: 100 epochs maximum, patience 20, batch 4, 512-pixel input, CPU, AdamW. Only training/validation data are staged into the output directory. `train()` returns the directory containing `weights/best.pt`. Record new hardware/runtime rather than expecting the historical duration.

### Evaluate Newly Trained Models

In the evaluation notebook, point to the generated model directories and choose a new output directory:

```python
config = Config(
    dataset='/absolute/path/to/Beach Bird Detection Dataset v1.0',
    svm_run='/absolute/path/to/new/full_timestamp',
    yolo_handoff='/absolute/path/to/new/yolo_run/weights',
    output=CODE.parent / 'outputs_clean' / 'new_models_run',
)
FRESH_VALIDATION = True
RUN_FINAL_TEST = True
FRESH_TEST = True
```

Set the flags in the notebook's existing switch cell. Full training regenerates the SVM configuration and selection IDs; these are read from svm_run. For new model identities, never reuse historical prediction archives. Fresh inference bypasses those archives and runs all four detectors. FusionDetector adapts the teammate's supplied batch_predict_v4.py, using the same YOLO weights as the full-image detector. New training or environment changes can yield different predictions; do not report new results as exact historical copies.

For fresh inference with the original group models, prepare the trusted original joblib and best.pt externally at the default input locations or override svm_run/yolo_handoff. Trained models are deliberately excluded from the ZIP. Do not treat the class-specific best.pt as a generic COCO pretrained model.

`RUN_TIMING=True` and `RUN_BLUR=True` require actual model files. Timing independently executes all four complete detectors on the same 48 clean images for three passes (576 measured calls), with no shared SVM features. Each of the 12 method/pass combinations must reproduce its accuracy reference. The original three methods use historical references. Fusion uses independent untimed current inference, with historical disagreement separately disclosed in fusion_reference_audit.json. The legacy blur stage uses two SVM methods and full-image YOLO; Workflow I separately covers fusion and the adaptive policy. New prediction exports may resume matching per-image checkpoints; timing never reuses cached predictions. To force new predictions, use an empty, newly named output directory. Warmups, model loading, metrics and file writes are outside the timing interval; reading/decoding and complete detection are inside. Torch requests four threads; OpenCV parallelism is disabled. BLAS requests one thread but actual Apple Accelerate workers are not verified.

### Fusion Implementation and Reproduction

The unchanged teammate source is archived locally at input_materials/original_inference_code/batch_predict_v4.py. The portable submission implementation is detectors.FusionDetector; it does not import or require that external source file. Its identity is recorded under evidence/fusion. Dependencies are already listed in requirements.txt: Ultralytics, Torch, torchvision, NumPy, OpenCV and Pillow.

Fusion runs a full-image pass and 256-pixel tiles with 128-pixel overlap (50%). Predictions touching internal tile edges within two pixels are removed; original-image edges are exempt. Restored tile boxes and full-image boxes are merged using torchvision NMS at IoU 0.5. Native pass NMS uses IoU 0.7, confidence floor 0.001, input size 512, CPU and a 1000-box native limit. The common 300-box cap is applied after fusion. There is no additional training.

Nine selected images reproduce the supplied source locally. The historical fusion export is not exactly reproduced: the fixed 48-image sample gives AP50 85.8657% historically and 85.6811% currently; TP/FP/FN change from 453/64/133 to 454/65/132 at the unchanged threshold 0.47134944796562195. Candidate counts also differ. The historical export records Ultralytics 8.4.191, while this environment uses 8.4.190; the cause has not been isolated. Original validation predictions remain unchanged. The new test prediction is explicitly identified as current inference; thresholds were not adjusted after seeing test results.

To detect a new image from a kernel:

```python
from detectors import FusionDetector
fusion = FusionDetector(config.weights, config.output / 'runtime')
predictions = fusion.predict_file('/absolute/path/to/image.jpg')
```

The original grid requires both image dimensions to be at least 256 pixels. The assignment images are 512 by 512. The frozen validation threshold may be applied to the returned score values for operating-point output; keep the full retained ranking for AP.

Fusion settings are copied per instance and validated. `tile`, `overlap`, `edge_margin`, `imgsz`, `conf`, `tile_nms_iou`, `merge_nms_iou`, both native box limits and `use_full_image_pass` all control the executed pipeline. Optional overrides can be passed as `FusionDetector(..., fusion_settings={...})`. The common output cap is separately controlled by `predict_rgb(..., max_det=300)`. Changes to the experimental configuration require a new output directory and appropriate validation; the recorded results use the original defaults.

`Config.check_inputs(require_models=True, methods=...)` checks dependencies for the selected methods. `generate_predictions(..., methods=('yolo_full',))` and YOLO-fusion-only exports require the dataset and YOLO checkpoint, without reading or hashing an SVM bundle/settings. SVM-only exports require the SVM bundle/settings, without requiring YOLO weights. Omitting `methods` keeps the original all-method checks. Cache metadata uses null identities for unselected models.

## 5. Historical Evidence and Limitations

Evidence is not presented as a fresh run on the reviewer's machine. `evidence/source_manifest.csv` records its provenance and original/package hashes.

- **PSO:** 64 candidate evaluations total 2519.5440668330994 seconds, including candidate fitting, cached validation-feature scoring, NMS and AP. Validation-feature preparation and final fitting are excluded.
- **SVM historical training stages:** confirmed not recorded. Six later unmeasured estimates and their totals are excluded. No retraining can recover the historical timings.
- **YOLO:** four saved epoch segments total **20856.94 s (05:47:36.94)**, including routine validation. Three repeated training passes show approximately **127 + 46.3 + 163 = 336.3 s**. The expanded subtotal is **21193.24 s (05:53:13.24)**. These are alternative scopes and must not be added together. Expanded accounting excludes visible partial validation (4.3 s at the third interruption), incomplete/unlogged work, setup/finalization and idle/sleep time. Exact full wall time remains blank. The original source README's time conversion was incorrect; the audit records the correction.
- Raw logs identify AMD Ryzen 7 H 255, CPU-only Torch 2.14.1 and Python 3.13.12. Four threads were requested, not independently measured as actual workers.
- **Fusion:** runnable full-image plus slicing inference and four-method final test predictions are provided. Current and historical validation differences are documented above. The new four-method timing record is under evidence/timing_4method; evidence/timing preserves the earlier three-method run. Fusion/adaptive blur is evaluated separately in Workflow I with the frozen Workflow H thresholds. Shared YOLO weights imply no extra training, not zero inference cost.

The training cost table always audits the packaged **historical** evidence. Timings of newly trained models stay in their new training output directories and must be reported separately.

### Exploratory Density-Gated Fusion (Workflow H)

The routing signal is the number of full-image YOLO detections at the original frozen full-image threshold. Ground-truth counts/density are never inputs to the runnable selector. The fixed count-cutoff candidates are 0, 4, 8, 12, 16, 24, 32 and 301. Calibration AP50 selects the rule on the existing 64 calibration images; ties prefer fewer fusion calls and then a larger cutoff. Endpoints represent always-on fusion and full-image-only output. Per-method operating thresholds are selected on the same calibration images for all three methods in this separate experiment.

The selected cutoff is 16 detections at score >= 0.4081404209136963. On 203 development comparison images, 20 images use fusion. Current-version full-image, always-on fusion and gated AP50 are 84.8221%, 86.7522% and 88.2360%. This experiment recalibrates the current always-fusion operating threshold to 0.464081346988678; it does not replace the original four-method threshold 0.47134944796562195. Both branch exports are regenerated in the same local environment, avoiding mixed historical/current fusion predictions.

The hypothesis was motivated by previously observed test density results. The comparison images exclude gate-calibration source groups, but the underlying YOLO checkpoint used validation during training. This is exploratory development evidence, not an independent adaptive test. No adaptive test images/labels are accessed and original four-method test outputs are preserved.

`FRESH_ADAPTIVE_VALIDATION=False` verifies and rescores predictions/adaptive_validation, using the external dataset but requiring no models. Set it True with actual models and a new output directory to regenerate branches. `RUN_ADAPTIVE_TIMING=False` displays evidence/adaptive_fusion/timing. True runs a separate three-method, 48-image, three-pass benchmark with nine accuracy checks. Its cohort and run differ from the 203-image accuracy comparison and the original four-method timing experiment.

The runnable `DensityGatedDetector` first executes full-image YOLO, then invokes the unchanged FusionDetector only when the prediction count reaches the cutoff. Routed images repeat the full pass inside FusionDetector; this extra work is included in the measured latency. Sharing that pass would require a separate implementation/verification step and is not assumed in the timing results. A lower average latency does not guarantee lower tail latency.

```python
from adaptive_fusion import DensityGatedDetector
detector = DensityGatedDetector(config.weights, config.output / 'runtime',
                                cutoff=16, score_threshold=0.4081404209136963)
predictions = detector.predict_file('/absolute/path/to/image.jpg')
# For the current recorded rule, the adaptive operating threshold is 0.4081404209136963.
```

The rule, candidates, per-image routes, common evaluation tables and figures are written under outputs_clean/adaptive_fusion. For a changed model or experimental plan, use a new output directory; existing frozen rules are not silently overwritten.

### Stability and Blur Follow-up (Workflow I)

The primary cutoff remains 16. The nearby 12/16/24 sensitivity uses the fixed adaptive confidence threshold on the existing 203-image development comparison, without selecting a replacement. Separately, 200 calibration source-group bootstrap samples (seed 20261107) repeat the original cutoff-selection objective. Matching is computed per image; repeated sampled images repeat their matched records and GT totals as independent image replicas. Frequencies are conditional on the existing calibration data, not probabilities that a cutoff is globally optimal or independent generalization evidence.

The bootstrap selects 16 in 102/200 samples, 24 in 59/200, and full-image-only in 39/200. On the 203-image comparison, cutoff 12 gives 88.3761% AP50, the frozen primary cutoff 16 gives 88.2360%, and cutoff 24 gives 87.2886%. These sensitivity values do not change the primary rule.

The blur study fixes the same 48-image subset, weights, count cutoff and all Workflow H confidence thresholds at Gaussian sigma 0/1/2/3. It measures full-image, always-fusion and adaptive performance, small-target Recall and routing changes. A diagnostic applies clean-input routing decisions to the SAME blurred branch predictions at the SAME adaptive confidence threshold. This isolates the effect of routing changes conditional on those predictions. Clean routing is unavailable from a blurred-only input, is not a deployment policy and is not guaranteed to improve AP.

`FRESH_ADAPTIVE_BLUR=False` verifies and rescores eight packaged branch CSVs under predictions/adaptive_blur; models are not required. True requires the original YOLO weights and performs or resumes 48 x 4 x 2 branch predictions. Three clean-input accuracy checks must reproduce Workflow H. Results and figures are saved under outputs_clean/adaptive_followup/stability and outputs_clean/adaptive_followup/blur. The primary rule, original four-method protocol and test predictions remain unchanged.

### Exact Merge-NMS Attribution for Image 1497 (Workflow J)

`FRESH_NMS_1497=False` replays the numerical native-pass trace in evidence/nms_attribution_1497 and requires the external dataset but no models. True records a new run of this single validation image using the original YOLO weights. There are ten recorded full/tile calls, ten independent untouched-fusion reference calls, and one standalone full-image reference call, plus one synthetic warmup. The production detector is unchanged. Default replay reconstructs edge filtering, float32 merge NMS, native/common caps, and frozen-threshold scoring; its predictions must exactly equal the captured production reference. Greedy suppression indices must exactly agree with torchvision, including score ties. Four synthetic cases check localization-versus-confidence, suppression chains, IoU equality and ties.

The image has four GT boxes. Native passes produce 15 full-image and 248 tile candidates; edge filtering removes 193 tile candidates. Merge NMS reduces the remaining 70 boxes to 26. Neither the native 1000-box cap nor the common 300-box cap removes any box. Each of the three original full-image TPs is suppressed by a higher-scoring tile box with GT IoU below 0.5. The fourth GT has no native candidate with GT IoU at least 0.5, even before edge filtering. Replaying only full-image candidates with the same merge threshold preserves 3 TP / 1 FP / 1 FN. Disabling only merge NMS on the fixed combined candidates recovers 3 TP but raises FP to 10; production fusion has 0 TP / 4 FP / 4 FN. Exchanging the two frozen confidence thresholds does not change those counts.

The tables list actual baseline TP candidate IDs and their first kept suppressors, with scores, pair IoU and GT IoU. Low-score boxes with better GT IoU are not substituted for the actual lost TPs. Files under outputs_clean/nms_attribution_1497 include candidate_fates.csv, suppression_pairs.csv, gt_attribution.csv, counterfactual_metrics.csv, native_trace.json, summary.json, and two PNG/SVG figures displayed inline in the notebook.

Recorded and current detector-source hashes are reported separately during replay. Numerical trace integrity, data identities, frozen parameters and exact reconstructed output remain checked. A later source refactor is not represented as the producer of the original captured calls. The engineering regression record separately checks current default predictions against the pre-refactor implementation.

This is post-hoc causal evidence for a specific merge-NMS mechanism in the current 1497 rerun, not a population-wide explanation or a validated new merging strategy. Native per-pass NMS and raw network proposals are outside the trace. Full-image predictions exactly reproduce the historical export. Historical and current fusion have the same operating counts, but their prediction coordinates/scores and low-score candidate lists are not exact copies. The unrecorded historical intermediate decisions cannot be recovered from final boxes alone. NMS removal is a diagnostic intervention; its extra false positives do not support deploying it unchanged.

### Strong-Blur Failure Cases (Workflow K)

This lightweight, model-free analysis verifies and reuses the Workflow I sigma-0 and sigma-3 branch CSVs. It reproduces all eight endpoint rows for full-image, always-fusion, adaptive and clean-routing diagnostic output on the same 48 development images (586 GT, 296 small). Thresholds and the cutoff of 16 remain fixed. Four retained-output categories describe clean TPs lost under blur: no retained overlap >=0.1, best retained IoU from 0.1 to below 0.5, a box with IoU >=0.5 but score below threshold, and matching competition. Per-target losses, new matches, per-image counts and aggregate totals must reconcile. These categories do not establish losses before native NMS, internal feature mechanisms, or specific suppression decisions.

For full-image YOLO, 242 clean TPs are lost: 170 have a qualifying retained box below the operating threshold, 68 have a localization gap, and four have no retained overlap >=0.1. Nine new blurred-input matches give 424 - 242 + 9 = 191 TP. Lost matches are not the same quantity as the net TP drop. AP uses all retained scores, so this observation is not evidence that simply lowering the output threshold fixes the AP loss.

Three distinct cases are selected numerically, with full rankings exported: largest small-TP loss (1373), positive TP benefit from restoring clean routing among switched-off images (1390), and largest AP harm from that intervention (1370), excluding prior selections. In 1373, full-image small TP falls from 34 to 4 and gate count from 42 to 9. In 1390, the routing-only diagnostic improves sigma-3 TP/FP from 9/5 to 12/3. In 1370, TP stays at 5, FP increases from 0 to 1, and single-image AP decreases by 12.89 percentage points. The intervention uses the SAME blurred predictions and adaptive threshold, changing only the branch decision. It is not deployable from a blurred-only image.

Always-fusion retains its frozen threshold 0.464081, whereas adaptive/clean-route output uses 0.408140. When the adaptive policy selects fusion, different TP/FP counts from always-fusion can therefore reflect the operating threshold. Every case panel states its threshold. The routing-only diagnostic keeps that threshold identical in both arms.

Across all 48 images, restoring clean routing adds four TP and eight FP but reduces pooled AP by 2.45 percentage points. Per-image AP differences do not sum to that pooled change. Thus, some route changes lose useful fusion output, while forced fusion is harmful elsewhere; the overall blur failure cannot be attributed solely to the gate switching fusion off. No blur-aware selector, new threshold or merging strategy is validated by these post-hoc cases.

The notebook displays the failure overview and three case figures. Full images and shared 160-pixel ROIs for all four outputs at both conditions are exported as PNG/SVG under outputs_clean/strong_blur_cases. Panel metrics refer to the whole image, including in zoom figures. Numerical files include endpoint_metrics.csv, per_image_metrics.csv, per_gt_changes.csv, lost_tp_categories.csv, routing_off_effects.csv, case_rankings.csv, selected_case_metrics.csv, selected_case_loss_categories.csv, selected_cases.json, selection_plan.json and summary.json. Compact numerical evidence is packaged under evidence/strong_blur_cases. Original predictions and formal results are unchanged; no inference, retraining, test evaluation or parameter search occurs.

Workflow K verifies the archived branch files and their recorded producer identity. The current detector-source hash is separately disclosed rather than required to be byte-identical to the historical producer; replay uses saved predictions, not the current detector implementation.

### Engineering Regression Checks

Run `python -m unittest discover -s useful_code/tests` from the repository root after installing dependencies, or load the suite inside a notebook kernel. Synthetic native detections check all configurable fusion controls, geometry/edge filtering, merge NMS, per-instance isolation, cache-only failure paths and method-specific model requirements. They do not load actual models or images. The separate executed engineering notebook records exact pre/post-refactor prediction comparisons on the fixed 48-image subset and a real YOLO-only export without SVM dependencies. This is a correctness regression, not a new latency benchmark.

## 6. Submission and Verification

Submit this entire useful_code directory as the source ZIP. It includes necessary numerical inputs and provenance, but excludes trained models and all input/result images. Do not add external input_materials, the old results directory, or outputs_clean. Clear notebook outputs before packaging. Submit the formal report and video separately.

The package plus the external dataset supports eight historical validation rows, four test rows, the six original cases, localization/FROC, historical training-cost accounting, the exploratory adaptive/follow-up experiments, the recorded 1497 NMS trace and the three strong-blur cases without the old results directory or model files. Missing model files are explicitly disclosed. The newly supplied fusion source was checked against the portable implementation before final testing. Complete detector timing is a separate explicit action requiring models. No full retraining was performed for these follow-ups.

## Code and Method Sources

SVM/PSO training adapts the teammate-supplied COMP9517_PSO_SVM_Bilingual(1).ipynb; YOLO parameters retain the teammate's train_pretrained.py settings. FusionDetector adapts the teammate-supplied batch_predict_v4.py with its grid, edge filtering, coordinate restoration and NMS preserved; shared decoding and the common cap are added by this package. Shared evaluation, wrappers and analyses were refactored from this project's existing code. HOG follows the supplied notebook's implementation rather than directly invoking OpenCV HOGDescriptor. The supplied original training/inference sources remain archived locally; they are not runtime dependencies of this package.

- Ultralytics YOLO11 and training APIs: https://docs.ultralytics.com/models/yolo11/
- scikit-learn SVC: https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
- scikit-learn PCA: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
- Dalal and Triggs, Histograms of Oriented Gradients for Human Detection, CVPR 2005.
- Kennedy and Eberhart, Particle Swarm Optimization, ICNN 1995.


## Workflow L — Frozen P2 versus HOG + PSO-SVM final test

This separate final comparison uses 240 official test images and 1,518 GT. Run the new Workflow L cell in `bird_detection_experiments.ipynb`; it also works independently from the project root or `useful_code`. `RUN_P2_FINAL_TEST=True` only rescores saved predictions, while `RUN_FIGURES` controls PNG/SVG output. It never loads weights, runs detectors, trains a model or selects a threshold.

The stage uses `p2_test_comparison.py`, the P2 CSV and full image list in `predictions/p2_test/`, and the already-packaged PSO-SVM CSV/protocol in `predictions/test/`. It checks artifact hashes, dataset identity, all 240 IDs, image/label hashes, frozen thresholds and both recorded metric rows before exporting results under `Config.output/p2_pso_final_test`.

P2 uses confidence 0.25, fixed during validation; PSO-SVM uses archived validation-calibrated margin 0.9974829759840524. AP50 uses all retained scores with score-first one-to-one matching, IoU 0.5, 101-point interpolation and top 300/image. Small means pixel box area <256 (48 test targets), not the training-area tertiles from C–K. P2 test inference used CPU; no matched latency benchmark is claimed. Historical PSO-SVM test results had already been exposed.

Recorded AP50 is 86.173735% for P2 and 3.480415% for PSO-SVM. P2 TP/FP/FN is 1256/338/262; PSO-SVM is 90/877/1428. The stage generates `final_comparison.csv`, `.json`, `.md`, `completion_checks.json`, and `p2_pso_test_comparison.png/.svg`. Original four-method and H–K outputs remain separate.

For the original one-time inference handoff, the private repository preserves `../input_materials/p2_test_handoff/p2_test_handoff.zip`. Models remain outside this source package and must be excluded from the source-only assignment ZIP. Saved-prediction reproduction does not need that ZIP.
