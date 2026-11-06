Validation handoff update: max_det=1000 per original image.
All 291 validation images exported with the same best.pt, imgsz=512,
conf=0.001, NMS IoU=0.7. No retraining or test-set use.

predictions.csv: image_id,class_id,confidence,x1,y1,x2,y2
class_id=0 is bird. Coordinates are original-image pixels, top-left origin.
images.csv includes all images, even if no predictions. Use original labels/val
for ground truth. Low-score candidate count is NOT a bird count.

For sliced inference: map boxes to original coordinates, merge duplicates,
then apply a final top-1000 limit per ORIGINAL image. Record per-tile NMS and
cross-tile merge settings separately. This update does not implement tile-edge
filtering; that belongs to the slicing code. Do not remove original-image edge
objects indiscriminately. Agree settings on validation before final testing.

comparison.json checks the old and new exports. Previous max_det=300 package
is preserved. Existing training metrics in results.csv were computed with the
old validation configuration; they are NOT recalculated metrics for this export.
DANZe should evaluate both methods under the same AP/PR conventions and limits.
An export limit of 1000 is not sufficient if the evaluator applies a smaller cap.

export_wall_seconds includes image loading/warmup and is not a final benchmark.
The export script uses local paths; edit its top-level constants on another PC.
