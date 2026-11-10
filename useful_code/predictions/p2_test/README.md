# Frozen P2 test predictions

These files preserve the original P2 prediction CSV, all 240 image IDs, inference config, preflight and execution records, recorded metrics, and their source identities. The original PSO-SVM predictions are referenced from `../test/` rather than duplicated.

`source_identity.json` pins the evaluator, reused PSO files, dataset manifest, image IDs, model hashes, operating thresholds and small-target definition. `artifact_manifest.csv` verifies this folder's numerical inputs. Paths in historical producer metadata are provenance only; the new loader uses portable package paths.

Run Workflow L in the main notebook or call `p2_test_comparison.run()` to regenerate tables and figures without model files. No inference or threshold selection is performed. The model archive remains outside `useful_code/` in the private repository's input materials.
