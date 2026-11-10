# P2 revision verification

Current executed workflow: [bird_detection_experiments.ipynb](../useful_code/bird_detection_experiments.ipynb).

The P2 release checks verify the pinned checkpoint across validation, adaptive slicing, blur, NMS and strong-blur analysis. Formal test predictions and original frozen metrics are reused unchanged. Nine synthetic engineering checks cover detector geometry, explicit fresh execution, cache errors and old-checkpoint rejection.

`p2_pso_test_checks.json` is the historical verification of the completed formal P2/PSO test export. Its scope predates the new validation and timing studies. The new release record and cache-only run are documented separately in this directory.

The original four-method audits, figures and notebooks are preserved on [archive/original-yolo-experiments](https://github.com/Jackyliupds/comp9517-bird-detection/tree/archive/original-yolo-experiments/verification). They do not describe this P2 revision.
