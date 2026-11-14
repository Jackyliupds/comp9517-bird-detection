from ultralytics import YOLO
import numpy as np
import cv2
import torch
import torchvision
import glob
import csv
import json
import time

weights_path = "best2.pt"
val_dir = "./Bird Dataset/images/val"

out_predictions = "sliced_predictions.csv"
out_images = "sliced_images.csv"
out_metadata = "sliced_export_metadata.json"

# ====== slicing parameters ======
tile = 256
overlap = 128
edge_margin = 2

# ====== detection settings (recorded separately) ======
tile_nms_iou = 0.7
merge_nms_iou = 0.5
max_det_per_tile = 300
max_det_per_image = 1000
conf_threshold = 0.001

model = YOLO(weights_path)

img_paths = sorted(glob.glob(f"{val_dir}/*.jpg"))
print("Found", len(img_paths), "images in", val_dir)


# ========== Warm-up (not timed) ==========
warm_img = cv2.imread(img_paths[0])
model.predict(warm_img, imgsz=512, conf=conf_threshold, iou=tile_nms_iou,
              max_det=max_det_per_tile, device="cpu", verbose=False)


prediction_rows = []
image_rows = []
total_dropped_edge = 0
total_raw = 0

t_start = time.time()

for n in range(len(img_paths)):
    img_path = img_paths[n]
    image_id = img_path.split("/")[-1]

    img_bgr = cv2.imread(img_path)
    H = img_bgr.shape[0]
    W = img_bgr.shape[1]

    # ---- build the tile grid for this image ----
    step = tile - overlap
    safe_size = tile - step

    x_starts = []
    x = 0
    while x + tile < W:
        x_starts.append(x)
        x = x + step
    x_starts.append(W - tile)

    y_starts = []
    y = 0
    while y + tile < H:
        y_starts.append(y)
        y = y + step
    y_starts.append(H - tile)

    # ---- run every tile, restore coordinates ----
    all_boxes = []
    all_conf = []

    for y0 in y_starts:
        for x0 in x_starts:
            crop = img_bgr[y0:y0 + tile, x0:x0 + tile]
            r = model.predict(crop, imgsz=512, conf=conf_threshold, iou=tile_nms_iou,
                              max_det=max_det_per_tile, device="cpu", verbose=False)
            b = r[0].boxes.xyxy.cpu().numpy()
            c = r[0].boxes.conf.cpu().numpy()

            for i in range(len(b)):
                total_raw = total_raw + 1
                bx1 = b[i][0]
                by1 = b[i][1]
                bx2 = b[i][2]
                by2 = b[i][3]

                # Tile-edge filtering.
                # Drop a box truncated by an INTERNAL tile border; the overlap
                # means a neighbouring tile sees that bird whole.
                # Never drop a box on the ORIGINAL image border, and never drop
                # a box bigger than safe_size, which cannot fit inside any tile.
                box_w = bx2 - bx1
                box_h = by2 - by1

                drop = False
                if box_w <= safe_size:
                    if bx1 <= edge_margin and x0 > 0:
                        drop = True
                    if bx2 >= tile - edge_margin and x0 + tile < W:
                        drop = True
                if box_h <= safe_size:
                    if by1 <= edge_margin and y0 > 0:
                        drop = True
                    if by2 >= tile - edge_margin and y0 + tile < H:
                        drop = True

                if drop:
                    total_dropped_edge = total_dropped_edge + 1
                    continue

                x1 = bx1 + x0
                y1 = by1 + y0
                x2 = bx2 + x0
                y2 = by2 + y0
                all_boxes.append([x1, y1, x2, y2])
                all_conf.append(c[i])

    # ---- cross-tile duplicate removal ----
    if len(all_boxes) == 0:
        slice_boxes = np.zeros((0, 4))
        slice_conf = np.zeros((0,))
    else:
        boxes_t = torch.tensor(all_boxes, dtype=torch.float32)
        conf_t = torch.tensor(all_conf, dtype=torch.float32)
        keep = torchvision.ops.nms(boxes_t, conf_t, merge_nms_iou)
        slice_boxes = boxes_t[keep].numpy()
        slice_conf = conf_t[keep].numpy()

        # ---- top-N limit per original image ----
        order = np.argsort(-slice_conf)
        order = order[:max_det_per_image]
        slice_boxes = slice_boxes[order]
        slice_conf = slice_conf[order]

    # ---- clip to the image, so no box sticks out ----
    for i in range(len(slice_boxes)):
        x1 = float(slice_boxes[i][0])
        y1 = float(slice_boxes[i][1])
        x2 = float(slice_boxes[i][2])
        y2 = float(slice_boxes[i][3])
        if x1 < 0:
            x1 = 0.0
        if y1 < 0:
            y1 = 0.0
        if x2 > W:
            x2 = float(W)
        if y2 > H:
            y2 = float(H)
        prediction_rows.append([image_id, 0, float(slice_conf[i]), x1, y1, x2, y2])

    image_rows.append([image_id, W, H, len(slice_boxes)])

    if (n + 1) % 25 == 0:
        print("processed", n + 1, "/", len(img_paths))

total_seconds = time.time() - t_start

print("")
print("Images:", len(image_rows))
print("Raw tile boxes:", total_raw)
print("Dropped as tile-edge truncated:", total_dropped_edge)
print("Final predictions:", len(prediction_rows))
print("Total time:", round(total_seconds, 2), "s")


# ========== Write the output files ==========
f = open(out_predictions, "w", newline="", encoding="utf-8")
writer = csv.writer(f)
writer.writerow(["image_id", "class_id", "confidence", "x1", "y1", "x2", "y2"])
for row in prediction_rows:
    writer.writerow(row)
f.close()

f = open(out_images, "w", newline="", encoding="utf-8")
writer = csv.writer(f)
writer.writerow(["image_id", "width", "height", "num_predictions"])
for row in image_rows:
    writer.writerow(row)
f.close()

metadata = {}
metadata["split"] = "val"
metadata["method"] = "YOLO11n sliced inference"
metadata["image_count"] = len(image_rows)
metadata["prediction_count"] = len(prediction_rows)
metadata["tile"] = tile
metadata["overlap"] = overlap
metadata["edge_margin"] = edge_margin
metadata["tile_nms_iou"] = tile_nms_iou
metadata["merge_nms_iou"] = merge_nms_iou
metadata["max_det_per_tile"] = max_det_per_tile
metadata["max_det_per_image"] = max_det_per_image
metadata["conf"] = conf_threshold
metadata["imgsz"] = 512
metadata["class_names"] = {"0": "bird"}
metadata["coordinate_format"] = "xyxy, original-image pixels, top-left origin"
metadata["raw_tile_boxes"] = total_raw
metadata["dropped_tile_edge"] = total_dropped_edge
metadata["export_wall_seconds"] = total_seconds
metadata["timing_note"] = "Excludes warm-up. Includes image loading and tiling."
metadata["test_set_used"] = False

f = open(out_metadata, "w", encoding="utf-8")
json.dump(metadata, f, indent=2)
f.close()

print("")
print("Wrote", out_predictions)
print("Wrote", out_images)
print("Wrote", out_metadata)
