# P2 reproduction guide

Run `bird_detection_experiments.ipynb`. Current comparison: **PSO-SVM, P2 full image, P2 + slices**. Formal test: **PSO-SVM and P2 only**. The old four-method implementation and results are preserved on `archive/original-yolo-experiments`.

## Paths and defaults

`Config()` uses the checkout's `input_materials` and writes outside this source directory to `outputs_clean/p2_revision`. Override with `COMP9517_INPUTS`, `COMP9517_OUTPUTS` or explicit `Config` arguments. The notebook can locate an enclosing workspace's input directory.

Dataset directory: `Beach Bird Detection Dataset v1.0`, containing `dataset_manifest.csv`, `images/{train,val,test}` and `labels/{train,val,test}`. Published fresh flags are False. Default execution verifies model/data identities and rescoring inputs, without loading weights. Missing or mismatched caches raise an error.

## Numerical inputs

- `predictions/p2_validation`: three-method all-291 validation exports and protocol.
- `predictions/p2_adaptive_validation`: same-P2 full/fused branches for H.
- `predictions/p2_adaptive_blur`: fixed 48-image outputs at sigma 0, 1, 2, 3, with image hashes and frozen H rule.
- `predictions/p2_test`: immutable formal P2 test predictions and original provenance.
- `predictions/validation`, `predictions/test`: historical PSO dependencies, verified separately. Original YOLO numbers retained inside protocol metadata are provenance, not current results.
- `evidence/p2_timing`, `evidence/p2_adaptive_timing`: new CPU timing samples and reproduction checks.
- `evidence/p2_nms_attribution`: newly selected P2 native trace and replay identity.

## Fresh inference

Set `FRESH_P2_VALIDATION=True` to export P2 full/tiled predictions; the verified historical PSO validation predictions are reused. Put `p2_test_handoff.zip` under `input_materials/p2_test_handoff`. `p2_workflow.prepare_weights` extracts its single `best.pt`, verifies SHA-256 and stores the external weight in `input_materials/p2_model` (ignored by Git).

Set `FRESH_P2_BLUR=True` for I, `FRESH_P2_NMS=True` for J, `RUN_P2_TIMING=True` for F, or `RUN_ADAPTIVE_TIMING=True` for H timing. PSO timing needs `pso_svm_outputs/full_812ca0e0576d/models_LOCAL_ONLY.joblib`. Do not run another CPU workload during timing. Measurements include warm-cache read/decode and full independent inference; they exclude loading, warmups, metrics, figures and writes.

Use a new output directory for changed experiments. Existing frozen plans cannot be silently replaced with different rules or settings. No formal test inference switch is exposed; G reuses the completed source-locked P2/PSO test export.

## Protocols

Main P2 confidence is 0.25; PSO margin is 0.9974829759840524. Validation fusion selects max F1 on 64 calibration images. H separately recalibrates all three output thresholds while its routing score remains 0.25. H–K use validation only. The 203-image comparison excludes SVM selection source groups, but the checkpoint used validation during training.

Small: area <256 pixel²; medium: 256–1024; large: >1024. This intentionally replaces the old training-tertile grouping. AP uses all retained scores. K describes retained boxes, not raw proposal identities. J attributes merge NMS after native per-pass NMS.

## Checks and training scope

Run `python -m unittest discover -s useful_code/tests -v` from the root for fusion geometry/settings, explicit inference, missing caches and old-checkpoint rejection. Notebook L verifies all current P2 identities and reproduces the original formal test numbers. `PACKAGE_MANIFEST.csv` records source and numerical artifact hashes.

`svm_training.ipynb`/`svm_training.py` preserve the original classical training implementation, including historical baseline fitting. It is not an active comparison. `train_pretrained.py` is the original YOLO training utility, not a standalone reproduction of the externally supplied P2 training run. A complete P2 architecture/training handoff has not been supplied.
