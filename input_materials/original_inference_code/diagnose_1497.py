from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
import cv2
import torch
import torchvision
import csv


weights_path = "best.pt"
image_name = "beach_bird_1497"
img_path = f"./Bird Dataset/images/val/{image_name}.jpg"
label_path = f"./Bird Dataset/labels/val/{image_name}.txt"

# ====== same settings as batch_predict_v4.py ======
tile = 256
overlap = 128
edge_margin = 2
tile_nms_iou = 0.7
merge_nms_iou = 0.5

max_det_per_tile = 1000
max_det_per_image = 1000
conf_threshold = 0.001

# the frozen operating threshold the evaluator used for the fusion method
operating_conf = 0.471349448

model = YOLO(weights_path)

img_bgr = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
H = img_bgr.shape[0]
W = img_bgr.shape[1]
print("image:", image_name, W, "x", H)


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
print("ground-truth birds:", len(gt_boxes))


# ========== stage 1: full-image pass ==========
r = model.predict(img_bgr, imgsz=512, conf=conf_threshold, iou=tile_nms_iou,
                  max_det=max_det_per_image, device="cpu", verbose=False)
full_boxes = r[0].boxes.xyxy.cpu().numpy()
full_conf = r[0].boxes.conf.cpu().numpy()
print("stage 1  full-image boxes:", len(full_boxes))


# ========== stage 2: tiles, coordinates restored, no filtering ==========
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

raw_boxes = []
raw_conf = []
raw_tile_id = []
raw_dropped = []

for y0 in y_starts:
    for x0 in x_starts:
        crop = img_bgr[y0:y0 + tile, x0:x0 + tile]
        r = model.predict(crop, imgsz=512, conf=conf_threshold, iou=tile_nms_iou,
                          max_det=max_det_per_tile, device="cpu", verbose=False)
        b = r[0].boxes.xyxy.cpu().numpy()
        c = r[0].boxes.conf.cpu().numpy()
        for i in range(len(b)):
            bx1 = b[i][0]
            by1 = b[i][1]
            bx2 = b[i][2]
            by2 = b[i][3]

            drop = False
            if bx1 <= edge_margin and x0 > 0:
                drop = True
            if bx2 >= tile - edge_margin and x0 + tile < W:
                drop = True
            if by1 <= edge_margin and y0 > 0:
                drop = True
            if by2 >= tile - edge_margin and y0 + tile < H:
                drop = True

            raw_boxes.append([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0])
            raw_conf.append(c[i])
            raw_tile_id.append(f"({x0},{y0})")
            raw_dropped.append(drop)

raw_boxes = np.array(raw_boxes)
raw_conf = np.array(raw_conf)
print("stage 2  tile boxes restored (before edge filter):", len(raw_boxes))


# ========== stage 3: after edge filtering ==========
kept_boxes = []
kept_conf = []
for i in range(len(raw_boxes)):
    if raw_dropped[i]:
        continue
    kept_boxes.append(raw_boxes[i])
    kept_conf.append(raw_conf[i])
kept_boxes = np.array(kept_boxes)
kept_conf = np.array(kept_conf)
print("stage 3  tile boxes after edge filter:", len(kept_boxes))


# ========== stage 4: fusion (full-image + tiles), NMS, top-N ==========
all_boxes = []
all_conf = []
all_source = []
for i in range(len(full_boxes)):
    all_boxes.append(full_boxes[i])
    all_conf.append(full_conf[i])
    all_source.append("full")
for i in range(len(kept_boxes)):
    all_boxes.append(kept_boxes[i])
    all_conf.append(kept_conf[i])
    all_source.append("tile")

boxes_t = torch.tensor(np.array(all_boxes), dtype=torch.float32)
conf_t = torch.tensor(np.array(all_conf), dtype=torch.float32)
keep = torchvision.ops.nms(boxes_t, conf_t, merge_nms_iou)

fused_boxes = boxes_t[keep].numpy()
fused_conf = conf_t[keep].numpy()
fused_source = []
for k in keep.numpy():
    fused_source.append(all_source[k])

order = np.argsort(-fused_conf)
order = order[:max_det_per_image]
fused_boxes = fused_boxes[order]
fused_conf = fused_conf[order]
fused_source = [fused_source[i] for i in order]
print("stage 4  fused boxes:", len(fused_boxes))
print("")


# ========== IoU helper written out ==========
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


# ========== where does each ground-truth bird get lost? ==========
print("=" * 78)
print("best IoU against each ground-truth bird, at each stage")
print("(only boxes at or above the frozen operating threshold", operating_conf, ")")
print("=" * 78)

stages = []
stages.append(("1 full-image", full_boxes, full_conf, None))
stages.append(("2 tiles raw ", raw_boxes, raw_conf, None))
stages.append(("3 tiles kept", kept_boxes, kept_conf, None))
stages.append(("4 fused     ", fused_boxes, fused_conf, fused_source))

for g in range(len(gt_boxes)):
    gt = gt_boxes[g]
    gw = gt[2] - gt[0]
    gh = gt[3] - gt[1]
    print("")
    print(f"GT #{g}  box ({gt[0]:.0f},{gt[1]:.0f})-({gt[2]:.0f},{gt[3]:.0f})  size {gw:.0f}x{gh:.0f} px")
    for name, bxs, cfs, srcs in stages:
        # best box above the operating threshold
        best = -1.0
        bi = -1
        # best box at any confidence, to tell "no box at all" apart from
        # "a good box existed but scored too low to be used"
        best_any = -1.0
        bi_any = -1
        for i in range(len(bxs)):
            v = iou_of(gt, bxs[i])
            if v > best_any:
                best_any = v
                bi_any = i
            if cfs[i] < operating_conf:
                continue
            if v > best:
                best = v
                bi = i

        if bi < 0:
            print(f"   {name}:  no box above threshold", end="")
        else:
            b = bxs[bi]
            bw = b[2] - b[0]
            bh = b[3] - b[1]
            area_ratio = (bw * bh) / (gw * gh)
            src = ""
            if srcs is not None:
                src = "  from " + srcs[bi]
            flag = "MATCH" if best >= 0.5 else "MISS "
            print(f"   {name}:  IoU {best:.3f}  {flag}  conf {cfs[bi]:.3f}  "
                  f"size {bw:.0f}x{bh:.0f}  area {area_ratio:.2f}x GT{src}", end="")

        if bi_any >= 0:
            b = bxs[bi_any]
            bw = b[2] - b[0]
            bh = b[3] - b[1]
            area_ratio = (bw * bh) / (gw * gh)
            print(f"   |  best at any conf: IoU {best_any:.3f} conf {cfs[bi_any]:.3f} "
                  f"size {bw:.0f}x{bh:.0f} area {area_ratio:.2f}x GT")
        else:
            print("   |  no boxes at all")

print("")
print("=" * 78)
n_full = 0
n_tile = 0
for s in fused_source:
    if s == "full":
        n_full = n_full + 1
    else:
        n_tile = n_tile + 1
print("fused output composition: from full-image", n_full, " from tiles", n_tile)

n_above = 0
for c in fused_conf:
    if c >= operating_conf:
        n_above = n_above + 1
print("fused boxes above the operating threshold:", n_above)
print("=" * 78)


# ========== picture: four panels ==========
plt.figure(figsize=(18, 14))

plt.subplot(2, 2, 1)
plt.imshow(img_rgb)
for g in gt_boxes:
    plt.plot([g[0], g[2], g[2], g[0], g[0]], [g[1], g[1], g[3], g[3], g[1]],
             color="yellow", linewidth=2)
plt.title("ground truth: " + str(len(gt_boxes)) + " birds")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(img_rgb)
for g in gt_boxes:
    plt.plot([g[0], g[2], g[2], g[0], g[0]], [g[1], g[1], g[3], g[3], g[1]],
             color="yellow", linewidth=2)
for i in range(len(full_boxes)):
    if full_conf[i] < operating_conf:
        continue
    b = full_boxes[i]
    plt.plot([b[0], b[2], b[2], b[0], b[0]], [b[1], b[1], b[3], b[3], b[1]],
             color="red", linewidth=1.5)
plt.title("stage 1: full-image pass (red)")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(img_rgb)
for g in gt_boxes:
    plt.plot([g[0], g[2], g[2], g[0], g[0]], [g[1], g[1], g[3], g[3], g[1]],
             color="yellow", linewidth=2)
for i in range(len(kept_boxes)):
    if kept_conf[i] < operating_conf:
        continue
    b = kept_boxes[i]
    plt.plot([b[0], b[2], b[2], b[0], b[0]], [b[1], b[1], b[3], b[3], b[1]],
             color="deepskyblue", linewidth=1.5)
plt.title("stage 3: tile boxes after edge filter (blue)")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(img_rgb)
for g in gt_boxes:
    plt.plot([g[0], g[2], g[2], g[0], g[0]], [g[1], g[1], g[3], g[3], g[1]],
             color="yellow", linewidth=2)
for i in range(len(fused_boxes)):
    if fused_conf[i] < operating_conf:
        continue
    b = fused_boxes[i]
    col = "red"
    if fused_source[i] == "tile":
        col = "deepskyblue"
    plt.plot([b[0], b[2], b[2], b[0], b[0]], [b[1], b[1], b[3], b[3], b[1]],
             color=col, linewidth=1.5)
plt.title("stage 4: fused (red = kept from full, blue = kept from tiles)")
plt.axis("off")

plt.tight_layout()
plt.savefig(f"diagnose_{image_name}.png", dpi=120)
plt.show()


# ========== dump every stage to csv, for the evaluator ==========
f = open(f"diagnose_{image_name}_stages.csv", "w", newline="", encoding="utf-8")
writer = csv.writer(f)
writer.writerow(["stage", "source", "tile_origin", "dropped_by_edge_filter",
                 "confidence", "x1", "y1", "x2", "y2"])

for i in range(len(full_boxes)):
    b = full_boxes[i]
    writer.writerow(["1_full_image", "full", "", "", float(full_conf[i]),
                     float(b[0]), float(b[1]), float(b[2]), float(b[3])])

for i in range(len(raw_boxes)):
    b = raw_boxes[i]
    writer.writerow(["2_tiles_restored", "tile", raw_tile_id[i], raw_dropped[i],
                     float(raw_conf[i]), float(b[0]), float(b[1]), float(b[2]), float(b[3])])

for i in range(len(fused_boxes)):
    b = fused_boxes[i]
    writer.writerow(["4_fused", fused_source[i], "", "", float(fused_conf[i]),
                     float(b[0]), float(b[1]), float(b[2]), float(b[3])])

f.close()
print("")
print("wrote diagnose_" + image_name + ".png")
print("wrote diagnose_" + image_name + "_stages.csv")
