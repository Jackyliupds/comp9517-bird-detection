# Four-method success and failure analysis

Validation development evidence. Five metric-selected comparison examples plus one separate annotation audit. Examples are not estimates of prevalence. No new training, inference, threshold selection or test access.

## Best classical-detector example — beach_bird_1569.jpg

**Selection rule:** GT >= 3; highest max(SVM F1, PSO-SVM F1), then most classical TP, then fewest classical FP; exclude earlier cases; final tie: image ID

- Supplied GT: 6; small GT: 0; count group: medium.
- Fusion adds 1 new GT matches and loses 0; net TP +1, FP +0.
- This is a deliberately selected upper-tail classical result, not typical SVM performance.
- Compare the two classical variants on identical GT and their separately calibrated thresholds; their NMS settings also differ.

**Visual review:** Six relatively large shorebirds are visible against wet sand. Ordinary SVM matches five but also places extra boxes on bird parts/overlapping extents; PSO-SVM matches three and produces four FP. YOLO full matches five without FP, while fusion matches all six without FP. This deliberately selected best classical example is not typical SVM performance.

![Best classical-detector example](case_classical_success_beach_bird_1569.png)

## Small-target recovery with fusion — beach_bird_1373.jpg

**Selection rule:** Positive fusion-minus-full small-TP gain; largest gain, then largest total TP gain, then smallest FP increase; exclude earlier cases; final tie: image ID

- Supplied GT: 53; small GT: 50; count group: high.
- Fusion adds 10 new GT matches and loses 2; net TP +8, FP -3.
- Small-target TP: full 34/50, fusion 42/50.
- The shared enlargement centers on the smallest-area newly matched small GT. It uses identical pixels for every method.
- Lost GT 15 has a retained IoU>=0.5 candidate with score 0.437458, below the frozen fusion threshold 0.471349.
- Lost GT 19 has a retained IoU>=0.5 candidate with score 0.417450, below the frozen fusion threshold 0.471349.

**Visual review:** The tidal-flat image contains a wide range of bird sizes, with many small distant birds near the waterline. In the shared crop, the highlighted small GT 42 is missed by full-image YOLO and matched by fusion. Other nearby birds also gain matches. Across the image fusion gains ten GT matches and loses two; both lost targets have qualifying retained boxes below its frozen threshold. Neither SVM recovers most of the distant group.

![Small-target recovery with fusion](case_small_target_gain_beach_bird_1373.png)

![Shared-region enlargement](case_small_target_gain_beach_bird_1373_zoom.png)

## High-count scene: gains and remaining misses — beach_bird_1604.jpg

**Selection rule:** GT > 16 and positive fusion-minus-full TP gain; largest gain, then smallest FP increase, then most GT; exclude earlier cases; final tie: image ID

- Supplied GT: 47; small GT: 47; count group: high.
- Fusion adds 9 new GT matches and loses 1; net TP +8, FP +0.
- Full-image misses 32 GT; fusion misses 24 GT. Detection gains and remaining misses are shown together.
- This is a delivered-system comparison; the saved outputs do not isolate slicing, merge rules, or NMS as the cause.

**Visual review:** Distant, low-resolution birds cluster along a sandbar; several supplied boxes overlap. Fusion recovers additional birds, including the highlighted left-side pale bird in the shared crop, but many marked targets remain missed. The image shows low contrast and tightly spaced targets; the figures alone do not establish which processing stage caused each miss.

![High-count scene: gains and remaining misses](case_dense_scene_gain_beach_bird_1604.png)

![Shared-region enlargement](case_dense_scene_gain_beach_bird_1604_zoom.png)

## Fusion regression: lost correct detections — beach_bird_1497.jpg

**Selection rule:** 1 <= GT <= 20 for a readable sparse/moderate counterexample; full-image TP > fusion TP; largest net TP loss, then most full-only matched GT, then largest FP increase; exclude earlier cases; final tie: image ID

- Supplied GT: 4; small GT: 0; count group: low.
- Fusion adds 0 new GT matches and loses 3; net TP -3, FP +3.
- Fusion lost-GT overlap diagnostics: retained_localization_gap: 3.
- For each lost GT, selected_gt_diagnostics.csv reports best retained IoU and candidate scores. Retained boxes are already post-NMS/top-300; pre-NMS causes cannot be recovered from them.
- Lost GT 0: best retained fusion IoU=0.4875; the score of that candidate is 0.738583.
- Lost GT 1: best retained fusion IoU=0.4317; the score of that candidate is 0.818553.
- Lost GT 2: best retained fusion IoU=0.4570; the score of that candidate is 0.828894.
- Both YOLO systems output the correct total count, yet their TP/FN differ. Count accuracy alone hides the localization failures.

**Visual review:** Four ducks are visible on water. Fusion predictions remain on the birds, but are tighter than the supplied GT boxes. For the three GT matches lost relative to full-image YOLO, the best retained fusion IoUs are about 0.488, 0.432 and 0.457, all below 0.5 despite high candidate scores. Both YOLO systems output four boxes, so an exact count conceals the localization/matching regression. The two SVM systems also fail to match the four supplied targets.

![Fusion regression: lost correct detections](case_fusion_regression_beach_bird_1497.png)

![Shared-region enlargement](case_fusion_regression_beach_bird_1497_zoom.png)

## Empty supplied annotation: false detections — beach_bird_1474.jpg

**Selection rule:** GT=0 and at least one selected detection; most combined SVM FP, then most combined YOLO FP; exclude earlier cases; final tie: image ID

- Supplied GT: 0; small GT: 0; count group: empty.
- Fusion adds 0 new GT matches and loses 0; net TP +0, FP +1.
- Every selected prediction is an FP relative to the supplied empty label.
- Visual review must distinguish actual background mistakes from missing annotations; GT=0 alone cannot establish a bird-free scene.

**Visual review:** A large fallen branch, smaller twigs, shadows and sand dominate this image; no obvious bird is visible at the reviewed resolution. SVM predictions concentrate on branch joints and thin structures, giving 8 and 10 FP relative to the empty annotation. Full-image YOLO emits no operating-threshold box; fusion adds one FP around part of the branch. This provides a concrete background-confusion example, subject to label review.

![Empty supplied annotation: false detections](case_empty_gt_false_detections_beach_bird_1474.png)

## Previously flagged annotation anomaly — beach_bird_1435.jpg

**Selection rule:** Fixed previously flagged empty-label image; no new performance-based selection

- Supplied GT: 0; small GT: 0; count group: empty.
- Fusion adds 0 new GT matches and loses 0; net TP +0, FP +1.
- This image was flagged before Workflow D because visible birds coexist with an empty supplied annotation.
- It is outside the 203-image comparison cohort and is shown separately for annotation review. No labels or predictions are edited, and it remains in the original 291-image metrics.

**Visual review:** Multiple birds are clearly visible in front of reeds, but the supplied label file is empty. Consequently all operating-threshold predictions count as FP, including visually bird-aligned YOLO boxes. This should be treated as an annotation-completeness audit rather than evidence that all orange boxes are actual background errors. It is outside the 203-image comparison cohort; no labels were amended or removed.

![Previously flagged annotation anomaly](case_annotation_audit_beach_bird_1435.png)

## Limitations

- All images and results are validation/development evidence, not independent final testing.
- The five comparison cases exclude SVM selection pools; YOLO checkpoint selection may still have used validation data.
- Each detector retains its own frozen postprocessing. These examples do not isolate PSO or slicing as single causal variables.
- Saved predictions are post-NMS and top-300. A missing retained candidate does not establish absence before NMS or before the output cap.
- Empty annotations do not establish absence of visible birds. The previously flagged image is shown without changing or dropping labels.
- F1 and count agreement on an individual case do not establish good box localization or generalization.
- The SVM cross-version numerical limitations documented in Workflow C still apply.
