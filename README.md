# COMP9517 Bird Detection

Private project archive for the comparison of HOG-SVM, PSO-SVM, full-image YOLO11n, and full-image plus tiled YOLO fusion. Exploratory adaptive fusion, image 1497 merge-NMS attribution, and strong-blur failure cases are also included.

## Folders

- **useful_code/**: current source, notebooks, configuration, numerical predictions, and experiment evidence. Start with [the reproduction instructions](useful_code/README.md) and [the main notebook](useful_code/bird_detection_experiments.ipynb).
- **input_materials/**: the dataset, trained models, original teammate code, configurations, logs, and handoff materials used by the current code.
- **results/**: historical predictions, metrics, plots, and other archived experiment outputs. The current code does not read this directory.
- **verification/**: [the latest executed code audit](verification/code_audit_latest.ipynb), machine-readable checks, and scope notes.

New runs write to **outputs_clean/** beside these folders. That generated directory is excluded from this archive; the main notebook can generate current outputs using the instructions in useful_code/README.md. Expensive fresh inference, training, and timing are explicit options.

The source-only assignment package is separate from this private archive. Its exclusions and size limit do not describe the contents of this repository, which intentionally also preserves inputs, models, and historical results.

See the source README for evaluation protocols, provenance, limitations, dependencies, and attribution.
