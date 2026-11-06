# SVM / PSO-SVM timing disclosure for the report

The SVM owner confirms that the six later stage durations were unsupported estimates, not original logs or new measurements. The original timing dictionary was cleared when the configuration cell was rerun. Accordingly, no numerical final-fit, shared-preparation or complete-training total is reported. The historical-timer follow-up is closed as confirmed not recorded; the missing numbers have not been recovered.

The 64 saved PSO candidate evaluations total 2519.54 seconds. This includes candidate fitting, scoring of cached validation features, NMS and AP; it excludes validation-feature preparation and final refitting.

Historical one-run inference on 240 test images took 1214.85 seconds for baseline SVM and 1435.06 seconds for PSO-SVM. These are separate inference costs, not training costs. Use F, not a historical/local mixture, for matched latency comparison.

Initial collection includes image reads, proposals, positive/negative filtering, HOG and sampling, without a preexisting feature cache. Mining also recomputes features and includes transforms, SVM scoring and NMS. Final fitting uses in-memory preprocessed training features. The measured PSO search uses precomputed in-memory validation features and excludes their preparation and final refitting.

The original CPU/environment is owner-reported as a 13-inch Apple M5 MacBook Air, CPU-only, macOS 26.6.2 ARM64, Python 3.12.14, NumPy 2.3.5, OpenCV 5.0.0, scikit-learn 1.6.1. Single-thread execution was requested; actual worker counts were not independently verified.
