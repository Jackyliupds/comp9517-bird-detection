# Original P2 test handoff

`p2_test_handoff.zip` is the unchanged teammate-supplied archive containing `best.pt`, `config.json`, `predict.py` and `README.md`. The model SHA-256 is `06e38ef3f99ac8f6ff626d6c0cd683173be93d7ea7917d032427c3637c2948a8`.

The recorded P2 test export has already been completed once on the local CPU. Its predictions are under `useful_code/predictions/p2_test/`. Use Workflow L to verify and rescore those predictions without model inference. Do not rerun final inference to select a better test result.

For an explicitly requested fresh export, extract this archive to a separate directory and follow its README. Its exporter reads `best.pt` and `config.json` beside itself, checks their identities and refuses to overwrite predictions. Device `cpu` was used for the recorded export; the original command defaults to CUDA device `0`.

This private repository preserves the model handoff for archival use. Exclude this entire folder from the source-only course submission; trained weights are not part of `useful_code/`.

## Complete original handoff

All seven unique teammate-supplied files are preserved byte-for-byte in this folder:

- `p2_test_handoff.zip`: weights, frozen configuration and prediction exporter.
- `README_test.md`: original preparation and scoring instructions.
- `test_preflight.json`: original 240-image ID check, recorded before inference.
- `score_frozen_test.py`: original score-only entry point.
- `common.py`, `detectors.py`, `evaluation.py`: the scorer's original local dependencies.

`ORIGINAL_FILES_SHA256.csv` records the sizes and SHA-256 hashes of those seven original files. The original scripts and metadata are archived as delivered; `test_preflight.json` is a historical preflight record rather than the completed test result. Current final results are under `results/p2_pso_final_test_2026-11-10/` and the main notebook's Workflow L.

Keep these dependency copies together when using the original scorer. Do not copy them over the maintained files in `useful_code/`; some handoff dependencies predate the current engineering fixes. The maintained notebook workflow uses its own verified evaluator and the saved exports.
