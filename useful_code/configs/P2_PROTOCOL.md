# P2 profile

Checkpoint SHA-256: `06e38ef3f99ac8f6ff626d6c0cd683173be93d7ea7917d032427c3637c2948a8`.

The immutable supplied full-image settings are in `../predictions/p2_test/frozen_config.json`. Active detector defaults match its image size 512, confidence floor 0.001, native NMS IoU 0.7, native maxDet 1000 and rect=True. Shared evaluation retains top 300 at IoU 0.5.

Main P2 operating confidence is 0.25. The PSO threshold remains 0.9974829759840524 from the archived protocol. Main validation fusion selects max-F1 confidence on 64 calibration images. H separately recalibrates its full/fused/adaptive output confidences on the same calibration cohort; the routing count itself uses P2 confidence 0.25.

Fusion parameters are recorded from the actual detector in each P2 inference identity: 256-pixel tiles, 128 overlap, 2-pixel internal-edge margin, native NMS 0.7, merge NMS 0.5, 1000 native/merged boxes and common cap300. Fresh runs check the model hash, and caches keep producer settings and image identities.

Original YOLO training arguments and original fusion-export metadata are on the archive branch; they are not P2 training evidence. A standalone P2 architecture YAML and complete training-run evidence were not supplied as separate files.
