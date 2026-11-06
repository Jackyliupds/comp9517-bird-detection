from ultralytics import YOLO
import numpy as np
import cv2
import torch
import torchvision
import ultralytics
import hashlib
import glob
import csv
import json
import time

weights_path = "./best.pt"
val_dir = "./Bird Dataset/images/val"

out_predictions = "hybrid_predictions.csv"
out_images = "hybrid_images.csv"
out_metadata = "hybrid_export_metadata.json"

# ====== slicing parameters ======
tile = 256
overlap = 128
edge_margin = 2

# ====== detection settings (recorded separately) ======
tile_nms_iou = 0.7
merge_nms_iou = 0.5
max_det_per_tile = 1000
max_det_per_image = 1000
conf_threshold = 0.001

# ====== method settings ======
# Combine a full-image pass with the sliced passes before merging.
# Tiles recover small birds; the full-image pass keeps large birds intact,
# because a large bird cut by a tile border survives in neither tile.
use_full_image_pass = True

model = YOLO(weights_path)

img_paths = sorted(glob.glob(f"{val_dir}/*.jpg"))
print("Found", len(img_paths), "images in", val_dir)


# ========== Warm-up (not timed) ==========
warm_img = cv2.imread(img_paths[0])
model.predict(warm_img, imgsz=512, conf=conf_threshold, iou=tile_nms_iou,
              max_det=max_det_per_tile, device="cpu", verbose=False)


prediction_rows = []
image_rows = []
total_raw_tile = 0
total_dropped_edge = 0
total_from_full = 0
total_tiles = 0
full_seconds = 0.0     # time spent in the full-image pass only
tile_seconds = 0.0     # time spent running tiles only
merge_seconds = 0.0    # time spent merging (NMS + top-N)
tiles_at_cap = 0        # tiles that produced exactly max_det_per_tile boxes
images_at_cap = 0       # images that produced exactly max_det_per_image boxes

t_start = time.time()

for n in range(len(img_paths)):
    img_path = img_paths[n]
    image_id = img_path.split("/")[-1]

    img_bgr = cv2.imread(img_path)
    H = img_bgr.shape[0]
    W = img_bgr.shape[1]

    all_boxes = []
    all_conf = []

    # ---- full-image pass ----
    if use_full_image_pass:
        t_f = time.time()
        r = model.predict(img_bgr, imgsz=512, conf=conf_threshold, iou=tile_nms_iou,
                          max_det=max_det_per_image, device="cpu", verbose=False)
        b = r[0].boxes.xyxy.cpu().numpy()
        c = r[0].boxes.conf.cpu().numpy()
        for i in range(len(b)):
            all_boxes.append([b[i][0], b[i][1], b[i][2], b[i][3]])
            all_conf.append(c[i])
            total_from_full = total_from_full + 1
        full_seconds = full_seconds + (time.time() - t_f)

    # ---- build the tile grid for this image ----
    step = tile - overlap

    # Guards. Neither case can happen with 512x512 images and tile<=320,
    # but a wrong parameter would silently produce a broken grid.
    if tile > W or tile > H:
        print("ERROR: tile", tile, "is larger than the image", W, "x", H)
        break
    if step <= 0:
        print("ERROR: overlap", overlap, "must be smaller than tile", tile)
        break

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
    t_t = time.time()
    for y0 in y_starts:
        for x0 in x_starts:
            crop = img_bgr[y0:y0 + tile, x0:x0 + tile]
            r = model.predict(crop, imgsz=512, conf=conf_threshold, iou=tile_nms_iou,
                              max_det=max_det_per_tile, device="cpu", verbose=False)
            b = r[0].boxes.xyxy.cpu().numpy()
            c = r[0].boxes.conf.cpu().numpy()

            # Did this tile hit its own box limit? If so its low-score
            # candidates were truncated, which would bias the PR curve tail.
            total_tiles = total_tiles + 1
            if len(b) >= max_det_per_tile:
                tiles_at_cap = tiles_at_cap + 1

            for i in range(len(b)):
                total_raw_tile = total_raw_tile + 1
                bx1 = b[i][0]
                by1 = b[i][1]
                bx2 = b[i][2]
                by2 = b[i][3]

                # Tile-edge filtering.
                # A box touching an INTERNAL tile border is a bird cut by the
                # slicing grid. It is dropped: either a neighbouring tile sees
                # the same bird whole, or the full-image pass does.
                # A box on the ORIGINAL image border is kept, because that bird
                # really does sit at the edge of the picture.
                drop = False
                if bx1 <= edge_margin and x0 > 0:
                    drop = True
                if bx2 >= tile - edge_margin and x0 + tile < W:
                    drop = True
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

    tile_seconds = tile_seconds + (time.time() - t_t)

    # ---- merge everything ----
    t_m = time.time()
    if len(all_boxes) == 0:
        final_boxes = np.zeros((0, 4))
        final_conf = np.zeros((0,))
    else:
        boxes_t = torch.tensor(all_boxes, dtype=torch.float32)
        conf_t = torch.tensor(all_conf, dtype=torch.float32)
        keep = torchvision.ops.nms(boxes_t, conf_t, merge_nms_iou)
        final_boxes = boxes_t[keep].numpy()
        final_conf = conf_t[keep].numpy()

        order = np.argsort(-final_conf)
        order = order[:max_det_per_image]
        final_boxes = final_boxes[order]
        final_conf = final_conf[order]
    merge_seconds = merge_seconds + (time.time() - t_m)

    # ---- clip to the image, so no box sticks out ----
    for i in range(len(final_boxes)):
        x1 = float(final_boxes[i][0])
        y1 = float(final_boxes[i][1])
        x2 = float(final_boxes[i][2])
        y2 = float(final_boxes[i][3])
        if x1 < 0:
            x1 = 0.0
        if y1 < 0:
            y1 = 0.0
        if x2 > W:
            x2 = float(W)
        if y2 > H:
            y2 = float(H)
        prediction_rows.append([image_id, 0, float(final_conf[i]), x1, y1, x2, y2])

    image_rows.append([image_id, W, H, len(final_boxes)])
    if len(final_boxes) >= max_det_per_image:
        images_at_cap = images_at_cap + 1

    if (n + 1) % 25 == 0:
        print("processed", n + 1, "/", len(img_paths))

total_seconds = time.time() - t_start

print("")
print("Images:", len(image_rows))
print("Boxes from the full-image pass:", total_from_full)
print("Raw tile boxes:", total_raw_tile)
print("Dropped as tile-edge truncated:", total_dropped_edge)
print("Final predictions:", len(prediction_rows))
print("Tiles run:", total_tiles, " of which hit the", max_det_per_tile, "box limit:", tiles_at_cap)
print("Images hitting the", max_det_per_image, "box limit:", images_at_cap)
print("")
print("--- timing on THIS machine, same scope for both ---")
print("Full-image pass only :", round(full_seconds, 2), "s   <- comparable baseline timing")
print("Tiles only           :", round(tile_seconds, 2), "s")
print("Merging (NMS + topN) :", round(merge_seconds, 2), "s")
print("Total                :", round(total_seconds, 2), "s")
print("Slowdown vs full-image pass:", round(total_seconds / full_seconds, 1), "x")

if tiles_at_cap > 0:
    print("")
    print("WARNING: some tiles were truncated at max_det_per_tile.")
    print("Raise max_det_per_tile and re-run, then compare.")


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
metadata["method"] = "YOLO11n full-image pass + sliced inference, merged"
metadata["image_count"] = len(image_rows)
metadata["prediction_count"] = len(prediction_rows)
metadata["use_full_image_pass"] = use_full_image_pass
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
metadata["weights_sha256"] = hashlib.sha256(open(weights_path, "rb").read()).hexdigest()
metadata["ultralytics_version"] = ultralytics.__version__
metadata["torch_version"] = torch.__version__
metadata["torchvision_version"] = torchvision.__version__
metadata["boxes_from_full_image_pass"] = total_from_full
metadata["raw_tile_boxes"] = total_raw_tile
metadata["dropped_tile_edge"] = total_dropped_edge
metadata["tiles_run"] = total_tiles
metadata["tiles_at_max_det"] = tiles_at_cap
metadata["images_at_max_det"] = images_at_cap
metadata["full_image_pass_seconds"] = full_seconds
metadata["tiles_seconds"] = tile_seconds
metadata["merge_seconds"] = merge_seconds
metadata["export_wall_seconds"] = total_seconds
metadata["slowdown_vs_full_image"] = total_seconds / full_seconds if full_seconds > 0 else None
metadata["timing_note"] = "Excludes warm-up. All timings measured on the same machine in one run. full_image_pass_seconds is the comparable full-image baseline cost."
metadata["test_set_used"] = False

f = open(out_metadata, "w", encoding="utf-8")
json.dump(metadata, f, indent=2)
f.close()

print("")
print("Wrote", out_predictions)
print("Wrote", out_images)
print("Wrote", out_metadata)
