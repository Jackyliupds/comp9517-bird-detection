"""Validate complete image manifests and score frozen exports without inference."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

from evaluation import dataset_manifest, evaluate, load_ground_truth, load_prediction_csv


def load_export(path, manifest, names):
    if manifest.suffix.lower() == ".csv":
        with manifest.open(newline="", encoding="utf-8-sig") as file:
            ids = [row["image_id"] for row in csv.DictReader(file)]
    else:
        ids = manifest.read_text(encoding="utf-8-sig").splitlines()
    ids = [name if name.endswith(".jpg") else name + ".jpg" for name in ids]
    if sorted(ids) != names:
        raise ValueError(f"Image IDs differ from official split: {manifest}")
    return load_prediction_csv(path, names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--p2", nargs=2, type=Path, metavar=("CSV", "IDS"))
    parser.add_argument("--pso", nargs=2, type=Path, metavar=("CSV", "IDS"))
    parser.add_argument("--pso-threshold", type=float)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = [row for row in dataset_manifest(SimpleNamespace(dataset=args.dataset)) if row["split"] == "test"]
    names = sorted(row["record_id"] + ".jpg" for row in rows)
    for row in rows:
        for key in ("image_path", "label_path"):
            if not (args.dataset / row[key]).is_file():
                raise FileNotFoundError(args.dataset / row[key])
    summary = dict(split="test", image_count=len(names),
                   ids_sha256=hashlib.sha256("".join(f"{name}\n" for name in names).encode()).hexdigest())
    inputs = (args.p2, args.pso, args.pso_threshold, args.out)
    if any(value is not None for value in inputs):
        if any(value is None for value in inputs) or not math.isfinite(args.pso_threshold):
            parser.error("Provide both exports, the frozen PSO threshold, and --out")
        p2 = load_export(*args.p2, names)
        pso = load_export(*args.pso, names)
        gt, areas = load_ground_truth(args.dataset, rows)
        small_gt = sum(area * 512**2 < 256 for sizes in areas.values() for area in sizes)
        summary.update(max_det=300, matching_iou=.5, ap_points=101, results={})
        for method, pred, threshold in (("P2", p2, .25), ("PSO-SVM", pso, args.pso_threshold)):
            metrics, records = evaluate(gt, pred, threshold)
            small_tp = sum(row["tp"] and row["score"] >= threshold
                           and areas[row["image_id"]][row["matched_gt"]] * 512**2 < 256
                           for row in records)
            summary["results"][method] = dict(**metrics, small_gt=small_gt, small_tp=small_tp,
                                              small_recall=small_tp/small_gt if small_gt else None)
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

