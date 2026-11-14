Hybrid full-image and sliced inference

Author: Yu Yue. 
Inference-time method only — no retraining. Every script here reuses a checkpoint produced elsewhere in the project.

The method runs a full-image pass and nine overlapping 256×256 tiles over each 512×512 image, maps tile boxes back by adding the tile origin, discards boxes within 2 px of an internal tile border (boxes on the original image border are kept), pools everything and merges with NMS at IoU 0.5.

The reported P2 figures were produced by the team's integrated port of batch_predict_v4.py (FusionDetector). The algorithm is the same; these are the original scripts.

Files
File	What it does
batch_predict_v4.py	The method. Runs over a folder of images and writes predictions, a per-image summary and a settings/environment record.
batch_predict.py	Tile-only intermediate version, without the full-image pass. Kept because it shows why the full-image pass was added: objects wider than the tile stride are truncated in every tile and the edge filter then removes them from the image entirely.
slice_predict_v2.py	Single-image visualisation used early on to check coordinate restoration by eye. Superseded by the diagnostics below.
diagnose_1548.py	Per-stage diagnostic for the merge-NMS failure case. Re-runs the full-image pass, the tiles, the edge filter and the merge separately, and reports the best matching box per annotated bird at each stage. P2 checkpoint, operating threshold 0.375883.
figure_1548.py	Draws the close-up comparison from the stages CSV produced by diagnose_1548.py. No model needed.
diagnose_1497.py	The same diagnostic on the original YOLO11n checkpoint, where the mechanism was first found. Operating threshold 0.471349448.
figure_1497.py	Close-up figure for that case.

CSV and PNG files with matching names are the saved outputs of those runs.

Running

Requires ultralytics, torch, torchvision, opencv-python, matplotlib, numpy. Developed against ultralytics 8.4.190–8.4.191.

Edit the paths at the top of each script, then run it. All of them expect to be run from a directory containing the checkpoint and a Bird Dataset/ folder with images/val/ and labels/val/.

python batch_predict_v4.py
python diagnose_1548.py
python figure_1548.py

Checkpoints are not duplicated here. The YOLO11n weights are in input_materials/YOLO_validation_handoff_maxdet1000_20261028/, and the P2 weights are in input_materials/p2_test_handoff/.

Outputs

batch_predict_v4.py writes three files: the detections (image_id,class_id,confidence,x1,y1,x2,y2, original-image pixels), a per-image box count including images with none, and a JSON record holding the tile geometry, the per-tile and cross-tile NMS thresholds separately, the detection caps, per-stage timings, the SHA-256 of the checkpoint and the library versions.

The diagnostics write a per-stage CSV of every candidate box with its source tile and whether the edge filter dropped it, an overview figure, and a close-up of the affected birds.

Notes

Per-tile and cross-tile NMS are separate settings and are recorded separately; the first matches the full-image baseline so that slicing is the only difference between the two systems. Detection caps are checked rather than assumed: raising the per-tile cap from 300 to 1000 added only candidates below confidence 0.01 and changed no reported metric.
