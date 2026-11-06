# beach_BIRD v1.0

## Dataset Overview

**beach_BIRD v1.0** is a bird object-detection dataset designed for coast, coastal wetland, intertidal, waterside, and related natural environments. Birds are annotated with bounding boxes, enabling bird detection and localization, flock counting, density analysis, ecological monitoring, and evaluation of object detectors across sparse, moderate, and dense flock conditions.

The dataset contains a wide density range, from negative images with no birds to images containing more than 100 bird instances. It captures practical challenges such as small targets, dense aggregations, occlusion, and complex water, beach, mudflat, or rocky-shore backgrounds. It can be used with detection frameworks such as YOLO, Faster R-CNN, RT-DETR, and RF-DETR, and can also support research on bird counting and spatial-density estimation.

> The dataset currently contains one object class, `bird`. It supports bird-level object detection, not species-level classification, individual identification, behavior recognition, instance segmentation, or tracking.

## Intended Uses

- Bird detection and localization in beaches, coastal wetlands, intertidal zones, lakes, rivers, reservoirs, islands, and rocky shores;
- Flock counting, spatial-distribution analysis, and density estimation;
- Research on small-object, dense-object, and occluded-object detection;
- Computer-vision-assisted wetland surveys, habitat monitoring, and conservation studies;
- Training, validation, testing, and benchmarking of object-detection models;
- Candidate-region generation for downstream species classification, tracking, or temporal monitoring.

## Dataset Statistics

| Split | Images | Share | Positive images | Negative images | Bird boxes | Mean boxes/image |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,369 | 72.05% | 1,215 | 154 | 8,663 | 6.328 |
| Validation | 291 | 15.32% | 258 | 33 | 1,843 | 6.333 |
| Test | 240 | 12.63% | 213 | 27 | 1,518 | 6.325 |
| **Total** | **1,900** | **100%** | **1,686** | **214** | **12,024** | **6.328** |

- Image format: JPEG;
- Image resolution: **512 × 512 pixels** for all images;
- Number of classes: 1;
- Class name: `bird`;
- Positive-image rate: 88.74%;
- Negative-image rate: 11.26%;
- Mean objects per positive image: 7.132;
- Median objects per image: 3;
- Maximum objects in one image: 130;
- Total dataset size: approximately 395.45 MB (377.13 MiB), including images, labels, annotation previews, and report files.

## Flock-Density Distribution

| Bird objects per image | Images | Share | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| 0 | 214 | 11.26% | 154 | 33 | 27 |
| 1–5 | 1,065 | 56.05% | 768 | 162 | 135 |
| 6–20 | 501 | 26.37% | 361 | 77 | 63 |
| 21–50 | 103 | 5.42% | 74 | 16 | 13 |
| 51+ | 17 | 0.89% | 12 | 3 | 2 |

The median bounding-box width and height are approximately 8.60% and 8.11% of the image dimensions, respectively. The median box area is approximately 0.68% of the image area, indicating a substantial small-object component.

## Annotation Format and Contents

Annotations use the normalized YOLO bounding-box format. Each non-empty line represents one bird instance:

```text
class_id x_center y_center width height
```

All coordinates are normalized to 0–1. Class ID `0` corresponds to `bird`. Negative images have matching empty label files. The dataset contains 1,900 images and 1,900 corresponding label files. A validation scan found 12,024 valid annotation rows and no invalid class IDs or out-of-range normalized coordinates.

The original release also contains 1,900 annotation-preview images, `dataset.yaml`, dataset reports, a density-stratification report, and an image-level manifest. This local copy does not include the annotation-preview directory or the density-stratification report. Preprocessing includes 1,204 fixed-center 512-pixel crops and 696 visually selected 512-pixel square crops.

## Split Methodology

The dataset uses **source-group-aware density stratification**. The split accounts for both source groups and the number of bird objects per image, preventing the same source group from appearing across training, validation, and test sets.

- Number of source groups: 1,088;
- Source-group leakage across splits: 0;
- Density bins: 0, 1–5, 6–20, 21–50, and 51+;
- All 1,900 records are marked as reviewed.

This strategy reduces overly optimistic evaluation caused by adjacent frames, crops from the same source, or highly similar images appearing in different splits, while maintaining a comparable density composition across the three subsets.

## Directory Structure

The following structure reflects this local copy:

```text
Beach Bird Detection Dataset v1.0/
├─ images/
│  ├─ train/
│  ├─ val/
│  └─ test/
├─ labels/
│  ├─ train/
│  ├─ val/
│  └─ test/
├─ LICENSE.md
├─ README_CN_EN.md
├─ dataset.yaml
├─ dataset_manifest.csv
├─ manifest.csv
└─ dataset_report.json
```

## Usage Notes

Use `dataset.yaml` as the dataset configuration file during training. For fair model comparisons, keep the supplied training, validation, and test splits unchanged. In addition to overall Precision, Recall, F1, and mAP, reporting density-specific detection performance and counting error is recommended.

Use `dataset_manifest.csv` as the English image-level index. The legacy `manifest.csv` preserves original source and annotation-preview paths, including non-English directory names, for provenance. Those historical paths have not been translated or renamed.

## License, Data Sources, and Contact

Select **Other (specified in description)** as the Kaggle license. Sources include publicly accessible materials found through web searches, as well as Wikimedia Commons, Pexels, Flickr, the Visual WetlandBirds Dataset, and the Big Bird Dataset. Images in this release have been cropped, resized, or otherwise processed and newly annotated with bird bounding boxes for scientific research, education, and algorithm development.

Where a source-specific license or attribution requirement applies, users should follow the corresponding source terms. For copyright questions, corrections, or removal requests, contact `liukai@tio.org.cn`.

## Limitations and Release Checklist

- Only the `bird` class is annotated; the dataset does not directly support species-level recognition;
- Only rectangular bounding boxes are provided; masks, keypoints, behaviors, and tracking IDs are not included;
- The `51+` density subset contains 17 images, so high-density conclusions should report the corresponding sample size;
- The 512 × 512 crops are suitable for detection training but do not preserve the full spatial context of the original panoramas;
- Model-derived counts should not be treated as a substitute for standardized field surveys.
