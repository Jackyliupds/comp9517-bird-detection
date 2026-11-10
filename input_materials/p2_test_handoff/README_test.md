# Frozen P2 vs PSO-SVM test handoff

This handoff contains a P2 exporter and a score-only comparison entry point. The official test split was checked for the presence of 240 image and label pairs by reading filenames and dataset_manifest.csv. Test images and labels were not opened during preflight, and no test inference was started.

## Before inference

1. Install ultralytics==8.4.190 and threadpoolctl in a compatible PyTorch environment. Run the preflight and compare the image IDs with the PSO-SVM archive manifest.

       python score_frozen_test.py "PATH_TO_DATASET_ROOT"

2. Confirm the archived PSO-SVM predictions, original scores and frozen operating threshold belong to the same PSO-SVM artifact and official 240 IDs. The saved team notebook shows a PSO-SVM operating threshold of 0.9974829759840524. Verify it against the archived protocol before passing it to the scorer. The complete manifest includes images with zero predictions. Do not create it from unique IDs in the prediction CSV.
3. Agree who will run the single frozen P2 test export. Freeze full-image P2 settings in the supplied config.json and use confidence 0.25 for operating-point metrics. Keep native ranked scores down to confidence 0.001 for AP. The validation-only fusion variant is outside this comparison.

## Export P2 and score both methods

Extract p2_test_handoff.zip first. Run the exporter from its extracted folder and retain the CSV and companion image list:

    python predict.py --images "PATH_TO_DATASET_ROOT/images/test" --out p2_test_predictions.csv --device 0

Then run this from the scorer folder, replacing paths and FROZEN_PSO_THRESHOLD with the verified value:

    python score_frozen_test.py "PATH_TO_DATASET_ROOT" --p2 P2_CSV P2_IMAGES_TXT --pso PSO_CSV PSO_CANONICAL_TEST_MANIFEST_CSV --pso-threshold FROZEN_PSO_THRESHOLD --out final_comparison.json

The scorer checks both complete image lists against the official split and uses the same score-first evaluator for each model, with IoU 0.5, 101-point AP and a top-300 cap per image. It writes AP50, precision, recall, F1, TP/FP/FN and small-bird recall. It never generates detections. Keep separate model thresholds because YOLO confidence and SVM decision scores use different scales. Save the config, prediction files, manifests and result JSON. If reporting latency, use the same machine and timing boundary for both methods and record hardware, batch size and whether decoding is included.
