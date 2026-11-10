# COMP9517 Bird Detection — P2 Final Version

The main comparison is **HOG + PSO-SVM versus YOLO11n + P2**. Validation also compares **P2 full image + overlapping slices**, then investigates adaptive slicing, blur and failure cases. HOG + RBF-SVM is excluded from the current comparison.

**Start:** [Executed notebook](useful_code/bird_detection_experiments.ipynb) · [Reproduction guide](useful_code/README.md) · [Current results and figures](results/p2_revision_2026-11-11/README.md).

The complete original four-method code, figures and H–K results are preserved on [archive/original-yolo-experiments](https://github.com/Jackyliupds/comp9517-bird-detection/tree/archive/original-yolo-experiments), at commit `7e628b9`. Original YOLO predictions have not been relabelled as P2.

## Current methods

| Method | Role |
|---|---|
| HOG + PSO-SVM | Classical comparison; verified archived PSO model/predictions |
| YOLO11n + P2 | Main neural comparison; frozen team-supplied checkpoint |
| YOLO11n + P2 + slices | Validation ablation; exactly the same P2 checkpoint |
| P2 + adaptive slices | H–K validation policy; no extra training |

P2 weights SHA-256: `06e38ef3f99ac8f6ff626d6c0cd683173be93d7ea7917d032427c3637c2948a8`. Stable internal keys `yolo_full`/`yolo_fusion` refer exclusively to P2 in this revision. Configuration, archives and release checks require that identity and reject old YOLO caches.

Tiles are 256×256 with 128-pixel overlap, a 2-pixel internal-edge margin, native NMS IoU 0.7 and merge NMS IoU 0.5. Native confidence floor is 0.001 with up to 1,000 boxes/pass; evaluation retains the top 300 per original image. P2 architecture and tiled inference are separate changes. The handoff supplies a trained checkpoint, not a complete standalone P2 training configuration.

## Dataset and evaluation

| Split | Images | Annotated birds | Use |
|---|---:|---:|---|
| Train | 1,369 | 8,663 | Original model fitting |
| Validation | 291 | 1,843 | Development and calibration |
| Test | 240 | 1,518 | Frozen P2/PSO comparison only |

- Shared one-class AP50: score-ordered one-to-one matching, IoU ≥0.5, 101-point interpolation, top 300/image.
- **Main validation/test:** P2 confidence 0.25; PSO margin 0.9974829759840524. Validation fusion alone selects max F1 on the existing 64 calibration images.
- **H–K:** routing counts P2 full-image predictions at 0.25. H selects its count cutoff and recalibrates all three output thresholds on 64 calibration images, then freezes them. These output thresholds are a separate development protocol.
- Export all-291 results and the 203-image comparison outside SVM search/calibration source groups, containing 1,436 GT birds.
- Small: area **<256 pixel²**; medium: 256–1,024; large: >1,024. These fixed groups replace the old training tertiles. Old/new small-target recall are not directly comparable.
- Density: empty, low (1–4), medium (5–16), high (>16). GT density is descriptive only; routing uses predictions.

The checkpoint used validation during training. H–K remain exploratory development evidence. Historical test results were already observed; no newly untouched holdout claim is made. Fusion/adaptive testing is outside the supplied final-test protocol.

## Formal test

| Method | AP50 | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n + P2 | 86.17% | 78.80% | 82.74% | 80.72% | 1,256 | 338 | 262 |
| HOG + PSO-SVM | 3.48% | 9.31% | 5.93% | 7.24% | 90 | 877 | 1,428 |

![Frozen official test](results/p2_revision_2026-11-11/test/p2_pso_test_comparison.png)

These are the already completed frozen exports. No new test inference or threshold selection is performed. The original source-locked evaluator is preserved byte-for-byte as `frozen_test_evaluator.py`. The active evaluator uses the same matching/AP arithmetic with the new method list and size groups.

## Reproduce

1. Install [requirements.txt](useful_code/requirements.txt). Checked environment: Python 3.14.2, macOS ARM64, Ultralytics 8.4.190.
2. Keep the official dataset under `input_materials/Beach Bird Detection Dataset v1.0`, or set `COMP9517_INPUTS`. Preserve images, labels and manifest.
3. Open [bird_detection_experiments.ipynb](useful_code/bird_detection_experiments.ipynb) from the root or `useful_code`, then run all cells. Published fresh flags default to **False**: verify and rescore saved predictions without model loading.
4. Fresh validation, blur, NMS or timing requires the supplied P2 ZIP; PSO timing also requires its original model. Missing caches never silently start inference. Outputs go to `outputs_clean/p2_revision`, or `COMP9517_OUTPUTS`.

| Workflow | Content |
|---|---|
| C | Three-method validation, PR, fixed target size and density |
| D/E | Examples, error categories, localization and FROC |
| F | New matched CPU timing: PSO, P2 and P2 + slices |
| G | Recorded training costs and frozen two-method formal test |
| H | P2 adaptive slicing, calibration and measured routing cost |
| I | Source-group bootstrap and fixed-rule Gaussian blur |
| J | Newly selected P2 case and exact merge-NMS trace |
| K | P2 strong-blur losses, score/localization categories and routing interventions |
| L | P2 model identities and frozen formal-test release checks |

## Evidence and limitations

Raw P2 exports are under `useful_code/predictions/p2_*`; report-ready tables and PNG/SVG files are under `results/p2_revision_2026-11-11`. Historical PSO dependencies remain identified separately. Original YOLO figures/audits are on the archive branch.

New CPU timings use identical images and boundaries. Old CPU YOLO and team T4 times are not substituted. Complete P2 training time is unreported when the supplied evidence cannot establish it. Original YOLO training logs are not P2 evidence.

Slice gains and NMS mechanisms must be established from the new P2 results. Different operating thresholds affect TP/FP comparisons; AP uses the full retained ranking. Blur categories concern retained predictions, and J begins after native per-pass NMS. Selected cases explain failures rather than estimate their prevalence.

Original team protocol: [README_test.md](input_materials/p2_test_handoff/README_test.md). Implementation resources: [Ultralytics](https://github.com/ultralytics/ultralytics), [HOG](https://doi.org/10.1109/CVPR.2005.177), [SVM](https://doi.org/10.1007/BF00994018), [PSO](https://doi.org/10.1109/ICNN.1995.488968).
