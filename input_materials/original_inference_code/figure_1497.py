import matplotlib.pyplot as plt
import numpy as np
import cv2
import csv

# ====== paths: change these to your own ======
image_name = "beach_bird_1497"
img_path = f"./Bird Dataset/images/val/{image_name}.jpg"
label_path = f"./Bird Dataset/labels/val/{image_name}.txt"
stages_path = f"./diagnose_{image_name}_stages.csv"

operating_conf = 0.471349448
match_iou = 0.5

img_bgr = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
H = img_bgr.shape[0]
W = img_bgr.shape[1]


# ========== ground truth ==========
gt_boxes = []
f = open(label_path)
for line in f:
    t = line.split()
    if len(t) < 5:
        continue
    cx = float(t[1]) * W
    cy = float(t[2]) * H
    bw = float(t[3]) * W
    bh = float(t[4]) * H
    gt_boxes.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
f.close()


# ========== read the per-stage boxes ==========
full_boxes = []
full_conf = []
tile_boxes = []
tile_conf = []

f = open(stages_path)
for r in csv.DictReader(f):
    c = float(r["confidence"])
    if c < operating_conf:
        continue
    b = [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])]
    if r["stage"] == "1_full_image":
        full_boxes.append(b)
        full_conf.append(c)
    if r["stage"] == "2_tiles_restored" and r["dropped_by_edge_filter"] == "False":
        tile_boxes.append(b)
        tile_conf.append(c)
f.close()

print("full-image boxes above threshold:", len(full_boxes))
print("tile boxes above threshold:", len(tile_boxes))


def iou_of(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


# ========== for each GT, find the best full box and the best tile box ==========
cases = []
for g in range(len(gt_boxes)):
    gt = gt_boxes[g]

    bf = -1.0
    fi = -1
    for i in range(len(full_boxes)):
        v = iou_of(gt, full_boxes[i])
        if v > bf:
            bf = v
            fi = i

    bt = -1.0
    ti = -1
    for i in range(len(tile_boxes)):
        v = iou_of(gt, tile_boxes[i])
        if v > bt:
            bt = v
            ti = i

    # a degradation: the full-image pass matched, the tile box did not,
    # and the tile box outscores it so NMS keeps the wrong one
    degraded = False
    if bf >= match_iou and bt < match_iou and ti >= 0 and fi >= 0:
        if tile_conf[ti] > full_conf[fi]:
            degraded = True

    cases.append([g, bf, fi, bt, ti, degraded])
    print(f"GT #{g}: full IoU {bf:.3f}  tile IoU {bt:.3f}  degraded {degraded}")

shown = []
for c in cases:
    if c[5]:
        shown.append(c)
print("degraded birds:", len(shown))


# ========== draw one zoomed panel per degraded bird ==========
n = len(shown)
if n == 0:
    print("")
    print("No degradation found with these settings. Nothing to draw.")
    print("Check that the stages csv and the operating threshold are the right ones.")
    raise SystemExit
plt.figure(figsize=(5.0 * n, 5.6))

for k in range(n):
    g = shown[k][0]
    bf = shown[k][1]
    fi = shown[k][2]
    bt = shown[k][3]
    ti = shown[k][4]

    gt = gt_boxes[g]
    cx = (gt[0] + gt[2]) / 2
    cy = (gt[1] + gt[3]) / 2
    half = max(gt[2] - gt[0], gt[3] - gt[1]) * 1.1
    if half < 45:
        half = 45

    x0 = int(cx - half)
    x1 = int(cx + half)
    y0 = int(cy - half)
    y1 = int(cy + half)
    if x0 < 0:
        x0 = 0
    if y0 < 0:
        y0 = 0
    if x1 > W:
        x1 = W
    if y1 > H:
        y1 = H

    crop = img_rgb[y0:y1, x0:x1]

    plt.subplot(1, n, k + 1)
    plt.imshow(crop)

    b = gt
    plt.plot([b[0] - x0, b[2] - x0, b[2] - x0, b[0] - x0, b[0] - x0],
             [b[1] - y0, b[1] - y0, b[3] - y0, b[3] - y0, b[1] - y0],
             color="gold", linewidth=2.4, label="ground truth")

    b = full_boxes[fi]
    plt.plot([b[0] - x0, b[2] - x0, b[2] - x0, b[0] - x0, b[0] - x0],
             [b[1] - y0, b[1] - y0, b[3] - y0, b[3] - y0, b[1] - y0],
             color="red", linewidth=2.0,
             label="full image  IoU " + str(round(bf, 3)) + "  conf " + str(round(full_conf[fi], 3)))

    b = tile_boxes[ti]
    plt.plot([b[0] - x0, b[2] - x0, b[2] - x0, b[0] - x0, b[0] - x0],
             [b[1] - y0, b[1] - y0, b[3] - y0, b[3] - y0, b[1] - y0],
             color="deepskyblue", linewidth=2.0,
             label="tile (kept by NMS)  IoU " + str(round(bt, 3)) + "  conf " + str(round(tile_conf[ti], 3)))

    plt.title("bird " + str(g + 1) + ":  full IoU " + str(round(bf, 3)) +
              "  >  tile IoU " + str(round(bt, 3)) + "\nbut tile conf " +
              str(round(tile_conf[ti], 3)) + " > full conf " + str(round(full_conf[fi], 3)),
              fontsize=10)
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), fontsize=8, frameon=False)
    plt.axis("off")

plt.suptitle("beach_bird_1497: NMS keeps the higher-scoring tile box, which is worse localised",
             fontsize=12)
plt.tight_layout()
plt.subplots_adjust(top=0.82, bottom=0.16)
plt.savefig(f"figure_{image_name}_degradation.png", dpi=200, bbox_inches="tight")
plt.show()

print("wrote figure_" + image_name + "_degradation.png")
