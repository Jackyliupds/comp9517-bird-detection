"""One evaluator for calibration, validation, testing and diagnostics.

The original score-first matching and 101-point AP definitions are preserved.
"""
import math
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from common import read_csv, write_csv, read_json, sha256
from detectors import overlap_matrices

METHODS = ('pso_svm', 'yolo_full', 'yolo_fusion')
LABELS = dict(pso_svm='HOG + PSO-SVM', yolo_full='YOLO11n + P2',
              yolo_fusion='YOLO11n + P2 + slices')
MAX_DET = 300
IOU = .5


def load_ground_truth(dataset, rows):
    truth, areas = {}, {}
    for row in rows:
        name = row['record_id'] + '.jpg'
        assert row['image_path'] == f"images/{row['split']}/{name}"
        image_path = dataset / row['image_path']
        label_path = dataset / row['label_path']
        with Image.open(image_path) as image:
            width, height = image.size
        assert (width, height) == (int(row['image_width_px']), int(row['image_height_px'])) == (512, 512)
        boxes, sizes = [], []
        for line in label_path.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            values = list(map(float, line.split()))
            assert len(values) == 5 and all(math.isfinite(v) for v in values)
            cls, cx, cy, bw, bh = values
            assert cls == 0 and 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1
            box = ((cx - bw / 2) * width, (cy - bh / 2) * height,
                   (cx + bw / 2) * width, (cy + bh / 2) * height)
            assert -0.01 <= box[0] < box[2] <= width + 0.01
            assert -0.01 <= box[1] < box[3] <= height + 0.01
            boxes.append(box)
            sizes.append(bw * bh)
        assert len(boxes) == int(row['object_count'])
        truth[name] = boxes
        areas[name] = sizes
    return truth, areas


def label_digest(dataset, split, names):
    digest = hashlib.sha256()
    for name in sorted(names):
        path = dataset / 'labels' / split / (Path(name).stem + '.txt')
        # Preserve the two historical digest schemas in the frozen YOLO groups:
        # training used label filenames; validation used original image names.
        identity = path.name if split == 'train' else name
        digest.update(identity.encode() + b'\x00' + path.read_bytes())
    return digest.hexdigest()


def match_predictions(gt, predictions, max_det=MAX_DET, iou=IOU, last_gt_tie=True):
    """Same tie/matching definition as workflow B, vectorized IoU only."""
    assert set(predictions) == set(gt), 'Include every image, even empty predictions.'
    records = []
    for name in sorted(gt):
        ranked = sorted(predictions[name], key=lambda p: -p['score'])[:max_det]
        target = np.asarray(gt[name], dtype=float).reshape(-1, 4)
        boxes = np.asarray([p['box'] for p in ranked], dtype=float).reshape(-1, 4)
        overlaps = overlap_matrices(boxes, target)
        used = set()
        for index, detection in enumerate(ranked):
            best, best_iou = None, iou
            for j in range(len(target)):
                if j not in used and overlaps[index, j] >= iou and (best is None or overlaps[index, j] > best_iou or (
                        last_gt_tie and overlaps[index, j] == best_iou)):
                    best, best_iou = j, float(overlaps[index, j])
            if best is not None:
                used.add(best)
            records.append(dict(image_id=name, score=detection['score'], tp=int(best is not None),
                                matched_gt=best, matched_iou=best_iou if best is not None else None))
    return sorted(records, key=lambda r: -r['score'])


def average_precision(records, n_gt):
    if n_gt == 0:
        return None
    if not records:
        return 0.0
    cumulative = np.cumsum([r['tp'] for r in records])
    recall = cumulative / n_gt
    precision = cumulative / np.arange(1, len(records) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    positions = np.searchsorted(recall, np.arange(101) / 100, side='left')
    values = np.zeros(101)
    valid = positions < len(envelope)
    values[valid] = envelope[positions[valid]]
    return float(values.mean())


def operating_metrics(records, n_gt, threshold):
    selected = [r for r in records if r['score'] >= threshold]
    tp = sum(r['tp'] for r in selected)
    count = len(selected)
    return dict(threshold=float(threshold), tp=tp, fp=count - tp, fn=n_gt - tp,
                precision=tp / count if count else 0.0, recall=tp / n_gt if n_gt else None,
                f1=2 * tp / (n_gt + count) if n_gt + count else None)


def evaluate(gt, predictions, threshold, max_det=MAX_DET, iou=IOU, last_gt_tie=True):
    records = match_predictions(gt, predictions, max_det, iou, last_gt_tie)
    n_gt = sum(map(len, gt.values()))
    return dict(image_count=len(gt), gt_count=n_gt, evaluated_predictions=len(records),
                ap50=average_precision(records, n_gt), **operating_metrics(records, n_gt, threshold)), records


def choose_threshold(records, n_gt):
    assert records and n_gt > 0, 'A finite threshold requires calibration predictions and positive GT.'
    scores = np.asarray([r['score'] for r in records], dtype=float)
    cumulative = np.cumsum([r['tp'] for r in records])
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    f1 = 2 * cumulative[ends] / (n_gt + ends + 1)
    best = int(np.argmax(f1))
    return float(scores[ends[best]])


def density_group(count):
    return 'empty' if count == 0 else 'low' if count <= 4 else 'medium' if count <= 16 else 'high'


def size_group(area, definitions):
    return 'small' if area < definitions['size']['q1'] else 'medium' if area <= definitions['size']['q2'] else 'large'


def evaluator_checks():
    b = [0., 0., 10., 10.]
    p = lambda score, box=b: dict(box=box, score=score)
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    result, _ = evaluate({'a': [b]}, {'a': [p(.9)]}, .5)
    check('perfect detection AP', result['ap50'] == 1 and (result['tp'], result['fp'], result['fn']) == (1, 0, 0))
    result, _ = evaluate({'a': [b], 'empty': []}, {'a': [p(.9), p(.8)], 'empty': [p(1.)]}, .5)
    check('negative image and duplicate penalty', result['ap50'] == .5 and (result['tp'], result['fp']) == (1, 2))
    result, _ = evaluate({'a': [b]}, {'a': []}, .5)
    check('empty prediction retained', result['ap50'] == 0 and result['fn'] == 1)
    result, _ = evaluate({'a': []}, {'a': [p(.9)]}, .5)
    check('empty GT AP undefined', result['ap50'] is None and result['fp'] == 1)
    result, records = evaluate({'a': [b]}, {'a': [p(.5), p(.5)]}, .5)
    check('threshold includes all equal scores', result['tp'] == 1 and result['fp'] == 1)
    check('calibration tie group endpoint', choose_threshold(records, 1) == .5)
    result, _ = evaluate({'a': [b]}, {'a': [p(.5, [0, 0, 20, 10])]}, .5)
    check('IoU equality included', result['tp'] == 1)
    result, _ = evaluate({'a': [b]}, {'a': [p(.9, [20, 20, 30, 30]), p(.8)]}, .1, max_det=1)
    check('cap applied by descending score', result['tp'] == 0 and result['fp'] == 1)
    result, _ = evaluate({'a': [b]}, {'a': [p(-.1)]}, -.1)
    check('negative decision margins supported', result['tp'] == 1)
    try:
        evaluate({'a': [b], 'empty': []}, {'a': [p(.9)]}, .5)
    except AssertionError:
        checks.append('missing image rejected')
    else:
        raise AssertionError('missing image accepted')
    check('training-derived group boundaries',
          [density_group(x) for x in (0, 1, 4, 5, 16, 17)] == ['empty', 'low', 'low', 'medium', 'medium', 'high'])
    print(f'Evaluator checks PASS: {len(checks)} cases.', flush=True)
    return checks


def dataset_manifest(config):
    from collections import Counter, defaultdict
    rows = read_csv(config.dataset / 'dataset_manifest.csv')
    assert len({r['record_id'] for r in rows}) == len(rows)
    assert Counter(r['split'] for r in rows) == dict(train=1369, val=291, test=240)
    groups = defaultdict(set)
    for row in rows:
        groups[row['source_group_id']].add(row['split'])
    assert all(len(splits) == 1 for splits in groups.values())
    return rows


def split_data(config, split):
    rows = sorted([r for r in dataset_manifest(config) if r['split'] == split], key=lambda r: r['record_id'])
    truth, areas = load_ground_truth(config.dataset, rows)
    return rows, truth, areas


def validation_context(config):
    rows, gt, areas = split_data(config, 'val')
    _, train_gt, train_areas = split_data(config, 'train')
    frozen = read_json(config.svm_settings)
    selected = frozen['selected_images']
    groups = {r['record_id'] + '.jpg': r['source_group_id'] for r in rows}
    cal = [n + '.jpg' for n in selected['calibration']]
    search = [n + '.jpg' for n in selected['search']]
    excluded = {groups[n] for n in cal + search}
    comparison = [n for n in sorted(gt) if groups[n] not in excluded]
    assert len(cal) == 64 and len(search) == 24 and len(comparison) == 203
    assert {groups[n] for n in cal}.isdisjoint(groups[n] for n in search)
    q1, q2 = map(float, np.quantile([a for xs in train_areas.values() for a in xs], [1 / 3, 2 / 3]))
    assert sum(map(len, gt.values())) == 1843 and sum(map(len, train_gt.values())) == 8663
    definitions = dict(size=dict(q1=256 / 512**2, q2=1024 / 512**2,
                                  source='Fixed pixel areas: small <256; medium 256..1024; large >1024'),
                       density=dict(q50=4, q90=16, source='Training positive-image count quantiles'))
    protocol = dict(split='val', max_det=300, iou=.5, group_definitions=definitions,
                    threshold_objective='P2 full 0.25 and PSO margin frozen in handoff; fusion max-F1 on 64 calibration images',
                    cohorts=dict(validation_all=sorted(gt), calibration=cal, svm_search=search,
                                 comparison_excluding_svm_selection=comparison),
                    manifest_sha256=sha256(config.dataset / 'dataset_manifest.csv'),
                    validation_labels_sha256=label_digest(config.dataset, 'val', gt))
    canonical = {n: dict(image_id=n, source_group_id=groups[n], gt_count=len(gt[n]),
                         image_sha256=sha256(config.dataset / 'images/val' / n)) for n in gt}
    return dict(config=config, project=config.project, dataset=config.dataset, svm_run=config.svm_run,
                gt=gt, areas=areas, canonical=canonical, frozen=frozen, protocol=protocol)


def load_prediction_csv(path, names):
    predictions = {n: [] for n in names}
    for row in read_csv(path):
        name = row['image_id']
        name = name if name.endswith('.jpg') else name + '.jpg'
        assert name in predictions and int(row.get('class_id', 0)) == 0
        score = float(row.get('score', row.get('confidence')))
        box = [float(row[c]) for c in ('x1', 'y1', 'x2', 'y2')]
        assert all(math.isfinite(v) for v in box + [score])
        assert 0 <= box[0] < box[2] <= 512 and 0 <= box[1] < box[3] <= 512
        predictions[name].append(dict(box=box, score=score))
    return {n: sorted(values, key=lambda p: -p['score'])[:300] for n, values in predictions.items()}


def save_predictions(path, predictions):
    write_csv(path, [dict(image_id=n, class_id=0, score=p['score'], x1=p['box'][0], y1=p['box'][1],
                          x2=p['box'][2], y2=p['box'][3]) for n in sorted(predictions) for p in predictions[n]])


def metric_tables(context, predictions, thresholds, cohorts, output, labels=None):
    """Export numeric tables once, shared by validation and final evaluation."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    labels = LABELS if labels is None else labels
    overall, images, gt_rows, sizes, densities, joint, curves = [], [], [], [], [], [], []
    gt, areas, definitions = context['gt'], context['areas'], context['protocol']['group_definitions']
    for cohort, names in cohorts.items():
        target = {n: gt[n] for n in names}
        for method, pred in predictions.items():
            threshold = thresholds[method]
            result, records = evaluate(target, {n: pred[n] for n in names}, threshold)
            by_image = {n: [] for n in names}
            for r in records:
                by_image[r['image_id']].append(r)
            local_rows, local_gt = [], []
            for name in names:
                local = by_image[name]
                metric = operating_metrics(local, len(gt[name]), threshold)
                row = dict(cohort=cohort, method=method, image_id=name, gt_count=len(gt[name]),
                           density_group=density_group(len(gt[name])),
                           count_error=metric['tp'] + metric['fp'] - len(gt[name]), **metric)
                local_rows.append(row)
                hits = {r['matched_gt'] for r in local if r['tp'] and r['score'] >= threshold}
                for j, a in enumerate(areas[name]):
                    local_gt.append(dict(cohort=cohort, method=method, image_id=name, gt_index=j, normalized_area=a,
                                         size_group=size_group(a, definitions),
                                         density_group=density_group(len(gt[name])),
                                         matched_at_frozen_threshold=j in hits))
            assert all(sum(r[k] for r in local_rows) == result[k] for k in ('tp', 'fp', 'fn'))
            errors = np.array([r['count_error'] for r in local_rows])
            empty = [r for r in local_rows if r['gt_count'] == 0]
            overall.append(dict(cohort=cohort, method=method, display_name=labels[method], **result,
                                count_mae=float(np.abs(errors).mean()), count_rmse=float(np.sqrt((errors ** 2).mean())),
                                count_bias=float(errors.mean()), fp_per_image=result['fp'] / len(names),
                                empty_gt_images=len(empty), fp_on_empty_gt=sum(r['fp'] for r in empty)))
            images.extend(local_rows)
            gt_rows.extend(local_gt)
            for size in ('small', 'medium', 'large'):
                values = [r for r in local_gt if r['size_group'] == size]
                hits = sum(r['matched_at_frozen_threshold'] for r in values)
                sizes.append(dict(cohort=cohort, method=method, size_group=size, gt_count=len(values), tp=hits,
                                  fn=len(values) - hits, recall=hits / len(values) if values else None))
                for density in ('empty', 'low', 'medium', 'high'):
                    values2 = [r for r in values if r['density_group'] == density]
                    hits2 = sum(r['matched_at_frozen_threshold'] for r in values2)
                    joint.append(dict(cohort=cohort, method=method, size_group=size, density_group=density,
                                      gt_count=len(values2), tp=hits2, fn=len(values2) - hits2,
                                      recall=hits2 / len(values2) if values2 else None))
            for density in ('empty', 'low', 'medium', 'high'):
                ids = [n for n in names if density_group(len(gt[n])) == density]
                if ids:
                    m, _ = evaluate({n: gt[n] for n in ids}, {n: pred[n] for n in ids}, threshold)
                    densities.append(dict(cohort=cohort, method=method, density_group=density, **m))
            cumulative = np.cumsum([r['tp'] for r in records])
            for i, r in enumerate(records):
                if i + 1 == len(records) or r['score'] != records[i + 1]['score']:
                    curves.append(dict(cohort=cohort, method=method, threshold=r['score'],
                                       precision=float(cumulative[i] / (i + 1)),
                                       recall=float(cumulative[i] / result['gt_count'])))
    tables = dict(overall_metrics=overall, per_image_metrics=images, per_gt_matches=gt_rows,
                  size_metrics=sizes, density_metrics=densities, size_density_metrics=joint, pr_curves=curves)
    for name, rows in tables.items():
        write_csv(output / (name + '.csv'), rows)
    return tables


def attach_analysis_records(context, summary, output):
    """Use the same numerical records for case, localization and FROC analyses."""
    context['summary'] = summary
    context['saved_images'] = {(r['method'], r['image_id']): r for r in read_csv(Path(output) / 'per_image_metrics.csv')
                               if r['cohort'] == 'validation_all'}
    context['saved_gt'] = {(r['method'], r['image_id'], int(r['gt_index'])): r['matched_at_frozen_threshold'] == 'True'
                           for r in read_csv(Path(output) / 'per_gt_matches.csv') if r['cohort'] == 'validation_all'}
    return context
