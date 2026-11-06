# Latest Code Audit Record

This folder preserves the completed local integration audit and its machine-readable checks. The 12 main-notebook code cells ran in order in a new kernel and a new output directory, using packaged predictions and the external assignment dataset. Trained-model locations were deliberately unavailable.

The audit reproduced eight validation metric rows and four final-test rows, including figures and Workflows H-K. It checked 11 Python modules and 117 manifest entries, with the source package unchanged. Final testing was enabled for saved-prediction rescoring in this audit copy. No new training, model inference, or latency measurement was performed. Missing models were represented by explicitly declared export identities.

- [Executed notebook](code_audit_latest.ipynb)
- [Machine-readable checks](code_audit_checks.json)

The quick SVM training preset is a smoke-test configuration and does not match the fixed formal evaluation cohort; the full preset matches its 24 search, 64 calibration and 203 comparison images. This preflight checked selection counts and did not retrain either model.

The executed audit notebook retains original local paths as part of the record. For portable reruns, use [the main experiment notebook](../useful_code/bird_detection_experiments.ipynb) and follow [the reproduction instructions](../useful_code/README.md). This verification folder is separate from the source-only assignment submission package.
