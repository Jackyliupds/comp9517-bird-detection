# Original P2 test handoff

`p2_test_handoff.zip` is the unchanged teammate-supplied archive containing `best.pt`, `config.json`, `predict.py` and `README.md`. The model SHA-256 is `06e38ef3f99ac8f6ff626d6c0cd683173be93d7ea7917d032427c3637c2948a8`.

The recorded P2 test export has already been completed once on the local CPU. Its predictions are under `useful_code/predictions/p2_test/`. Use Workflow L to verify and rescore those predictions without model inference. Do not rerun final inference to select a better test result.

For an explicitly requested fresh export, extract this archive to a separate directory and follow its README. Its exporter reads `best.pt` and `config.json` beside itself, checks their identities and refuses to overwrite predictions. Device `cpu` was used for the recorded export; the original command defaults to CUDA device `0`.

This private repository preserves the model handoff for archival use. Exclude this entire folder from the source-only course submission; trained weights are not part of `useful_code/`.
