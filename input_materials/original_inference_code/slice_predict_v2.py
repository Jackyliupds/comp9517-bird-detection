from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
import cv2
import torch
import torchvision
import time

weights_path = "best2.pt"
img_path = "./Bird Dataset/images/val/beach_bird_1370.jpg"

# ====== slicing parameters ======
tile = 256
overlap = 128
edge_margin = 2

# ====== detection settings (recorded separately, as requested) ======
tile_nms_iou = 0.7        # NMS inside each tile (same value as the full-image baseline)
merge_nms_iou = 0.5       # NMS across tiles, after boxes are mapped back
max_det_per_tile = 300    # box limit for one tile
max_det_per_image = 1000  # final box limit for one ORIGINAL image (matches the baseline)

model = YOLO(weights_path)

img_bgr = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
H = img_bgr.shape[0]
W = img_bgr.shape[1]
print("Image size:", W, "x", H)


# ========== Warm-up ==========
# The first inference call includes model initialisation and takes several
# extra seconds. Without this warm-up the full-image timing would be inflated,
# making the sliced method look faster than it really is. Not timed.
model.predict(img_bgr, imgsz=512, conf=0.001, iou=tile_nms_iou, max_det=max_det_per_tile,
              device="cpu", verbose=False)


# ========== Part1: Full-image Detection (Baseline) ==========
t0 = time.time()
r = model.predict(img_bgr, imgsz=512, conf=0.001, iou=tile_nms_iou, max_det=max_det_per_image,
                  device="cpu", verbose=False)
whole_boxes = r[0].boxes.xyxy.cpu().numpy()
whole_conf = r[0].boxes.conf.cpu().numpy()
t_whole = time.time() - t0
print("Full-image detection:", len(whole_boxes), "boxes, time", round(t_whole, 3), "s")


# ========== Part2: Sliced Detection + Coordinate Restoration ==========
step = tile - overlap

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

print("Tile grid:", len(x_starts), "cols x", len(y_starts), "rows =", len(x_starts) * len(y_starts), "tiles")

t0 = time.time()
all_boxes = []
all_conf = []
n_raw = 0
n_dropped_edge = 0

for y0 in y_starts:
    for x0 in x_starts:
        crop = img_bgr[y0:y0 + tile, x0:x0 + tile]
        r = model.predict(crop, imgsz=512, conf=0.001, iou=tile_nms_iou, max_det=max_det_per_tile,
                          device="cpu", verbose=False)
        b = r[0].boxes.xyxy.cpu().numpy()
        c = r[0].boxes.conf.cpu().numpy()
        for i in range(len(b)):
            n_raw = n_raw + 1
            bx1 = b[i][0]
            by1 = b[i][1]
            bx2 = b[i][2]
            by2 = b[i][3]

            # ---- Tile-edge filtering ----
            # A box touching an INTERNAL tile border is usually a bird cut in
            # half by the slicing grid. The overlap guarantees a neighbouring
            # tile sees the same bird whole, so the truncated copy is dropped.
            #
            # Two things are never dropped:
            #  1. A box touching the ORIGINAL image border. That bird really
            #     does sit at the edge of the picture.
            #  2. A box larger than safe_size. With this grid, only an object
            #     up to (tile - step) pixels is guaranteed to fit completely
            #     inside some tile. A bigger bird touches a tile border in
            #     every tile that sees it, so dropping it would delete it from
            #     the image entirely. Those are left to cross-tile NMS.
            box_w = bx2 - bx1
            box_h = by2 - by1
            safe_size = tile - step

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
                n_dropped_edge = n_dropped_edge + 1
                continue

            # ---- Coordinate restoration ----
            # in-tile coordinate + tile top-left offset = original-image coordinate
            x1 = bx1 + x0
            y1 = by1 + y0
            x2 = bx2 + x0
            y2 = by2 + y0
            all_boxes.append([x1, y1, x2, y2])
            all_conf.append(c[i])

print("Raw tile boxes:", n_raw)
print("Dropped as tile-edge truncated:", n_dropped_edge)
print("Kept after edge filtering:", len(all_boxes))


# ========== Part3: Cross-tile Duplicate Removal ==========
boxes_t = torch.tensor(all_boxes, dtype=torch.float32)
conf_t = torch.tensor(all_conf, dtype=torch.float32)
keep = torchvision.ops.nms(boxes_t, conf_t, merge_nms_iou)
slice_boxes = boxes_t[keep].numpy()
slice_conf = conf_t[keep].numpy()
print("After cross-tile NMS:", len(slice_boxes), "boxes")


# ========== Part4: Top-N Limit per Original Image ==========
# The full-image baseline exports at most 1000 boxes per original image.
# The sliced method must use the same budget, otherwise the two methods have
# different numbers of low-score candidates and the PR curves are not comparable.
order = np.argsort(-slice_conf)
order = order[:max_det_per_image]
slice_boxes = slice_boxes[order]
slice_conf = slice_conf[order]
t_slice = time.time() - t0
print("After top-" + str(max_det_per_image) + " limit:", len(slice_boxes), "boxes, time", round(t_slice, 3), "s")


# ========== Part5: Comparison Visualisation ==========
show_conf = 0.25

n_whole = 0
for i in range(len(whole_conf)):
    if whole_conf[i] >= show_conf:
        n_whole = n_whole + 1

n_slice = 0
for i in range(len(slice_conf)):
    if slice_conf[i] >= show_conf:
        n_slice = n_slice + 1

print("At conf>=0.25: full-image", n_whole, "boxes, sliced", n_slice, "boxes")

print("")
print("---- settings used ----")
print("tile:", tile)
print("overlap:", overlap)
print("edge_margin:", edge_margin)
print("per-tile NMS IoU:", tile_nms_iou)
print("cross-tile merge NMS IoU:", merge_nms_iou)
print("max_det per tile:", max_det_per_tile)
print("max_det per original image:", max_det_per_image)

plt.figure(figsize=(16, 8))

plt.subplot(1, 2, 1)
plt.imshow(img_rgb)
for i in range(len(whole_boxes)):
    if whole_conf[i] < show_conf:
        continue
    x1 = whole_boxes[i][0]
    y1 = whole_boxes[i][1]
    x2 = whole_boxes[i][2]
    y2 = whole_boxes[i][3]
    plt.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], color="red", linewidth=1)
plt.title("whole image: " + str(n_whole) + " boxes, " + str(round(t_whole, 2)) + "s")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_rgb)
for y0 in y_starts:
    for x0 in x_starts:
        plt.plot([x0, x0 + tile, x0 + tile, x0, x0],
                 [y0, y0, y0 + tile, y0 + tile, y0],
                 color="yellow", linewidth=0.5, alpha=0.5)
for i in range(len(slice_boxes)):
    if slice_conf[i] < show_conf:
        continue
    x1 = slice_boxes[i][0]
    y1 = slice_boxes[i][1]
    x2 = slice_boxes[i][2]
    y2 = slice_boxes[i][3]
    plt.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], color="lime", linewidth=1)
plt.title("sliced " + str(tile) + "px: " + str(n_slice) + " boxes, " + str(round(t_slice, 2)) + "s")
plt.axis("off")

plt.tight_layout()
plt.savefig("compare_tile256_edge2.png", dpi=120)
plt.show()
