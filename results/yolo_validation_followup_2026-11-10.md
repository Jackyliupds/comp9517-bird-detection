# YOLO validation follow-up (2026-11-10)

The original YOLO11n was retrained on a Colab NVIDIA Tesla T4 for 100 epochs (1.084 hours), starting from the same COCO-pretrained weights. Training used 1,369 full images, input size 512, batch size 4, and seed 42. The earlier baseline was trained on an AMD Ryzen 7 H 255 CPU.

All four checkpoints were evaluated on the same 291 validation images in one T4 session. The test split was not run.

| Checkpoint | AP50 | Small-bird recall | False positives | Mean latency (ms/image) |
|---|---:|---:|---:|---:|
| YOLO11n, CPU-trained | 85.88% | 66.23% (102/154) | 544 | 9.82 |
| YOLO11n, T4-trained | 85.83% | 62.99% (97/154) | 431 | 11.78 |
| YOLO11n + P2 | 86.05% | 62.34% (96/154) | 418 | 10.75 |
| YOLO11n, crop-assisted fine-tuning | 83.39% | 43.51% (67/154) | 420 | 11.48 |

Small targets have square-root box area below 16 pixels. Recall and false positives use confidence 0.25 and matching IoU 0.5. Prediction used input size 512, confidence floor 0.001, NMS IoU 0.7 and max_det 1,000. Batch-one latency includes preprocessing and NMS, excludes disk decoding, and uses five warmups and GPU synchronization.

P2 is the recommended YOLO candidate for a development comparison with HOG + SVM. Relative to the T4 baseline, P2 gained 0.22 percentage points of AP50, produced 13 fewer false positives, and detected one fewer small bird. The two checkpoints performed similarly in this single run. Crop-assisted fine-tuning detected 30 fewer small birds than the T4 baseline. It is a separate experiment from tiled inference fusion.

Use the shared evaluation and timing protocol for side-by-side numbers with HOG + SVM. Label this experiment as validation-only in the report and video. The archived final-test table pertains to its original checkpoints and evaluation protocol.

[Colab training and evaluation output](https://colab.research.google.com/drive/1P0Q4nMTT7wKe7Fw8iR1GTgr2Ro6rN8L-)
