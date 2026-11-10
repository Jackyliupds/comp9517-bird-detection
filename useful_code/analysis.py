"""Success/failure figures, localization and FROC; no HTML/report generation."""
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
import evaluation
from common import sha256, write_json
from detectors import overlap_matrices

METHODS = evaluation.METHODS
LABELS = evaluation.LABELS
FP_CATEGORIES = ('empty_supplied_gt', 'overlap_below_0.1', 'partial_overlap_0.1_to_0.5', 'overlap_ge_0.5_unmatched')
FN_CATEGORIES = ('no_close_retained_candidate', 'retained_localization_gap', 'below_operating_threshold',
                 'competition_at_operating_threshold')
COLORS = dict(zip(METHODS, ('#A66B15', '#2563EB', '#0F8A75')))
IOU_SWEEP = (.3, .4, .45, .5, .55, .6, .7)
FP_BUDGETS = (0., .1, .25, .5, 1., 2., 5.)


def fp_category(best_iou, gt_count):
    if not gt_count:
        return 'empty_supplied_gt'
    if best_iou >= .5:
        return 'overlap_ge_0.5_unmatched'
    return 'partial_overlap_0.1_to_0.5' if best_iou >= .1 else 'overlap_below_0.1'


def fn_category(best_iou, best_qualifying_score, threshold):
    if best_iou < .1:
        return 'no_close_retained_candidate'
    if best_iou < .5:
        return 'retained_localization_gap'
    if best_qualifying_score < threshold:
        return 'below_operating_threshold'
    return 'competition_at_operating_threshold'


def build_diagnostics(context, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    gt, predictions = context['gt'], context['predictions']
    comparison_ids = set(context['protocol']['cohorts']['comparison_excluding_svm_selection'])
    images, detection_rows, gt_rows = [], [], []
    image_index, gt_index, operating = {}, {}, {}
    for key in METHODS:
        operating[key] = {}
        threshold = context['thresholds'][key]
        for name in sorted(gt):
            target = gt[name]
            ranked = predictions[key][name]
            records = evaluation.match_predictions({name: target}, {name: ranked})
            assert len(records) == len(ranked)
            metrics = evaluation.operating_metrics(records, len(target), threshold)
            old = context['saved_images'][key, name]
            assert all(metrics[k] == int(old[k]) for k in ('tp', 'fp', 'fn'))
            for field in ('precision', 'recall', 'f1'):
                assert (metrics[field] is None and old[field] == '') or (
                        metrics[field] is not None and math.isclose(metrics[field], float(old[field]), abs_tol=1e-12))
            selected = [(i, p, r) for i, (p, r) in enumerate(zip(ranked, records)) if p['score'] >= threshold]
            matched = {r['matched_gt'] for _, _, r in selected if r['tp']}
            matrix = overlap_matrices([p['box'] for p in ranked], target)
            fp_counts, fn_counts = Counter(), Counter()
            operating[key][name] = []
            for rank, p, record in selected:
                best_iou = float(matrix[rank].max()) if target else 0.0
                category = 'true_positive' if record['tp'] else fp_category(best_iou, len(target))
                if not record['tp']:
                    fp_counts[category] += 1
                row = dict(method=key, image_id=name, rank=rank + 1, score=p['score'],
                           x1=p['box'][0], y1=p['box'][1], x2=p['box'][2], y2=p['box'][3],
                           status='tp' if record['tp'] else 'fp', matched_gt=record['matched_gt'],
                           best_supplied_gt_iou=best_iou, overlap_category=category)
                detection_rows.append(row)
                operating[key][name].append(row)
            small_hits = 0
            for j, box in enumerate(target):
                hit = j in matched
                assert hit == context['saved_gt'][key, name, j]
                overlaps = matrix[:, j]
                best_iou = float(overlaps.max()) if len(overlaps) else 0.0
                best_rank = int(np.argmax(overlaps)) if len(overlaps) else None
                qualifying = [p['score'] for p, ov in zip(ranked, overlaps) if ov >= .5]
                qualifying_score = max(qualifying) if qualifying else None
                reason = 'matched' if hit else fn_category(best_iou, qualifying_score, threshold)
                if not hit:
                    fn_counts[reason] += 1
                size = evaluation.size_group(context['areas'][name][j], context['protocol']['group_definitions'])
                small_hits += int(hit and size == 'small')
                row = dict(method=key, image_id=name, gt_index=j, size_group=size,
                           density_group=evaluation.density_group(len(target)),
                           normalized_area=context['areas'][name][j],
                           matched_at_frozen_threshold=hit, fn_overlap_category=reason,
                           best_retained_iou=best_iou,
                           best_iou_candidate_score=ranked[best_rank]['score'] if best_rank is not None else None,
                           highest_score_with_iou_ge_0_5=qualifying_score)
                gt_rows.append(row)
                gt_index[key, name, j] = row
            assert sum(fp_counts.values()) == metrics['fp'] and sum(fn_counts.values()) == metrics['fn']
            row = dict(method=key, image_id=name, comparison_eligible=name in comparison_ids,
                       gt_count=len(target),
                       small_gt=sum(evaluation.size_group(a, context['protocol']['group_definitions']) == 'small'
                                    for a in context['areas'][name]), small_tp=small_hits,
                       density_group=evaluation.density_group(len(target)), **metrics,
                       **{'fp_' + category: fp_counts[category] for category in FP_CATEGORIES},
                       **{'fn_' + category: fn_counts[category] for category in FN_CATEGORIES})
            images.append(row)
            image_index[key, name] = row
    aggregate = []
    for cohort in ('validation_all', 'comparison_excluding_svm_selection'):
        ids = set(context['protocol']['cohorts'][cohort])
        for key in METHODS:
            rows = [r for r in images if r['method'] == key and r['image_id'] in ids]
            expected = next(r for r in context['summary']['overall'] if r['cohort'] == cohort and r['method'] == key)
            assert all(sum(r[k] for r in rows) == expected[k] for k in ('tp', 'fp', 'fn'))
            for kind, categories in (('fp', FP_CATEGORIES), ('fn', FN_CATEGORIES)):
                for category in categories:
                    count = sum(r[kind + '_' + category] for r in rows)
                    aggregate.append(dict(cohort=cohort, method=key, error_type=kind,
                                          overlap_category=category, count=count,
                                          fraction_of_error_type=count / expected[kind] if expected[kind] else None))
    for filename, rows in [('all_image_diagnostics.csv', images),
                           ('all_operating_detection_diagnostics.csv', detection_rows),
                           ('all_gt_diagnostics.csv', gt_rows), ('aggregate_error_summary.csv', aggregate)]:
        evaluation.write_csv(output / filename, rows)
    context.update(output=output, image_index=image_index, gt_index=gt_index,
                   operating=operating, aggregate=aggregate)
    print(
        'Diagnostics PASS: every per-image count and every GT match agrees with Workflow C; all error counts reconcile.',
        flush=True)
    return aggregate


def select_cases(context):
    pool = sorted(context['protocol']['cohorts']['comparison_excluding_svm_selection'])
    index, gt = context['image_index'], context['gt']
    used, cases, candidate_rows = set(), [], []

    def hits(key, name):
        return {j for j in range(len(gt[name])) if context['gt_index'][key, name, j]['matched_at_frozen_threshold']}

    def add_case(key, title, rule, eligible, rank):
        candidates = sorted([name for name in pool if eligible(name)], key=lambda n: (*rank(n), n))
        available = [n for n in candidates if n not in used]
        if not available:
            print('No P2 validation example satisfies case:', key)
            return
        chosen = available[0]
        for position, name in enumerate(candidates, 1):
            candidate_rows.append(dict(case=key, image_id=name, rank=position,
                                       ranking_values=json.dumps(rank(name)), selected=name == chosen,
                                       excluded_as_earlier_case=name in used))
        used.add(chosen)
        case = dict(case=key, title=title, image_id=chosen,
                    selection_rule=rule + '; exclude earlier cases; final tie: image ID',
                    selection_pool='203 validation images excluding SVM search/calibration source groups',
                    comparison_eligible=True, eligible_candidates=len(candidates))
        cases.append(case)

    add_case('classical_success', 'Best classical-detector example',
             'GT >= 3; highest PSO-SVM F1, then most classical TP, then fewest classical FP',
             lambda n: len(gt[n]) >= 3 and max(index[k, n]['tp'] for k in ('pso_svm',)) > 0,
             lambda n: (-max(index[k, n]['f1'] for k in ('pso_svm',)),
                        -sum(index[k, n]['tp'] for k in ('pso_svm',)), sum(index[k, n]['fp'] for k in ('pso_svm',))))
    add_case('small_target_gain', 'Small-target recovery with fusion',
             'Positive fusion-minus-full small-TP gain; largest gain, then largest total TP gain, then smallest FP increase',
             lambda n: index['yolo_fusion', n]['small_tp'] > index['yolo_full', n]['small_tp'],
             lambda n: (index['yolo_full', n]['small_tp'] - index['yolo_fusion', n]['small_tp'],
                        index['yolo_full', n]['tp'] - index['yolo_fusion', n]['tp'],
                        index['yolo_fusion', n]['fp'] - index['yolo_full', n]['fp']))
    add_case('dense_scene_gain', 'High-count scene: gains and remaining misses',
             'GT > 16 and positive fusion-minus-full TP gain; largest gain, then smallest FP increase, then most GT',
             lambda n: len(gt[n]) > 16 and index['yolo_fusion', n]['tp'] > index['yolo_full', n]['tp'],
             lambda n: (index['yolo_full', n]['tp'] - index['yolo_fusion', n]['tp'],
                        index['yolo_fusion', n]['fp'] - index['yolo_full', n]['fp'], -len(gt[n])))
    add_case('fusion_regression', 'Fusion regression: lost correct detections',
             '1 <= GT <= 20 for a readable sparse/moderate counterexample; full-image TP > fusion TP; largest net TP loss, then most full-only matched GT, then largest FP increase',
             lambda n: 1 <= len(gt[n]) <= 20 and index['yolo_full', n]['tp'] > index['yolo_fusion', n]['tp'],
             lambda n: (index['yolo_fusion', n]['tp'] - index['yolo_full', n]['tp'],
                        -len(hits('yolo_full', n) - hits('yolo_fusion', n)),
                        index['yolo_full', n]['fp'] - index['yolo_fusion', n]['fp']))
    add_case('empty_gt_false_detections', 'Empty supplied annotation: false detections',
             'GT=0 and at least one selected detection; most combined SVM FP, then most combined YOLO FP',
             lambda n: not gt[n] and sum(index[k, n]['fp'] for k in METHODS) > 0,
             lambda n: (-sum(index[k, n]['fp'] for k in ('pso_svm',)), -sum(index[k, n]['fp'] for k in ('yolo_full', 'yolo_fusion'))))
    flagged = 'beach_bird_1435.jpg'
    assert flagged in gt and len(gt[flagged]) == 0 and flagged not in used
    cases.append(dict(case='annotation_audit', title='Previously flagged annotation anomaly', image_id=flagged,
                      selection_rule='Fixed previously flagged empty-label image; no new performance-based selection',
                      selection_pool='Separate annotation audit (outside the 203-image comparison cohort)',
                      comparison_eligible=flagged in pool, eligible_candidates=1))
    assert not cases[-1]['comparison_eligible'] and len({c['image_id'] for c in cases}) == len(cases)
    selected_rows, selected_gt, selected_detections = [], [], []
    for case in cases:
        name = case['image_id']
        assert sha256(context['dataset'] / 'images/val' / name) == context['canonical'][name]['image_sha256']
        full_hits, fusion_hits = hits('yolo_full', name), hits('yolo_fusion', name)
        case.update(gt_count=len(gt[name]), density_group=evaluation.density_group(len(gt[name])),
                    small_gt=index['yolo_full', name]['small_gt'],
                    fusion_new_gt=sorted(fusion_hits - full_hits), fusion_lost_gt=sorted(full_hits - fusion_hits),
                    fusion_tp_change=index['yolo_fusion', name]['tp'] - index['yolo_full', name]['tp'],
                    fusion_fp_change=index['yolo_fusion', name]['fp'] - index['yolo_full', name]['fp'])
        focus = case['fusion_lost_gt'] if case['case'] == 'fusion_regression' else case['fusion_new_gt']
        if case['case'] == 'small_target_gain':
            focus = [j for j in focus if context['gt_index']['yolo_full', name, j]['size_group'] == 'small']
        case['focus_gt'] = min(focus, key=lambda j: (context['areas'][name][j], j)) if focus else None
        for method in METHODS:
            row = dict(case=case['case'], **index[method, name])
            selected_rows.append(row)
            selected_gt.extend(
                dict(case=case['case'], **context['gt_index'][method, name, j]) for j in range(len(gt[name])))
            selected_detections.extend(dict(case=case['case'], **r) for r in context['operating'][method][name])
    output = context['output']
    write_json(output / 'selected_cases.json', cases)
    evaluation.write_csv(output / 'selection_candidates.csv', candidate_rows)
    evaluation.write_csv(output / 'selected_case_metrics.csv', selected_rows)
    evaluation.write_csv(output / 'selected_gt_diagnostics.csv', selected_gt)
    evaluation.write_csv(output / 'selected_detection_diagnostics.csv', selected_detections)
    context['cases'] = cases
    print('Selected distinct P2-profile images: five metric-selected comparison examples plus one annotation audit.',
          flush=True)
    for case in cases:
        print(case['case'], case['image_id'], 'GT:', case['gt_count'],
              'fusion delta TP/FP:', case['fusion_tp_change'], case['fusion_fp_change'], flush=True)
    return cases


def case_checks():
    assert fp_category(.9, 0) == 'empty_supplied_gt'
    assert fp_category(.09, 1) == 'overlap_below_0.1'
    assert fp_category(.1, 1) == 'partial_overlap_0.1_to_0.5'
    assert fp_category(.5, 1) == 'overlap_ge_0.5_unmatched'
    assert fn_category(.09, None, .5) == 'no_close_retained_candidate'
    assert fn_category(.49, None, .5) == 'retained_localization_gap'
    assert fn_category(.5, .49, .5) == 'below_operating_threshold'
    assert fn_category(.5, .5, .5) == 'competition_at_operating_threshold'
    # A low-scored duplicate cannot steal a higher-scored valid match.
    target = [[0, 0, 10, 10]]
    records = evaluation.match_predictions({'x': target},
                                           {'x': [dict(box=target[0], score=.9), dict(box=target[0], score=.8)]})
    assert [r['tp'] for r in records] == [1, 0]
    return dict(category_boundary_checks=8, assignment_check=True)


def crop_region(context, case):
    """One shared ROI, centered on an explicitly selected gained/lost target."""
    j = case['focus_gt']
    assert j is not None
    x1, y1, x2, y2 = context['gt'][case['image_id']][j]
    side = min(320., max(112., 2.5 * max(x2 - x1, y2 - y1)))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top = min(max(cx - side / 2, 0), 512 - side), min(max(cy - side / 2, 0), 512 - side)
    return [left, top, left + side, top + side]


def render_case(context, case, roi=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    name = case['image_id']
    with Image.open(context['dataset'] / 'images/val' / name) as source:
        image = source.convert('RGB').copy()
    gt = context['gt'][name]
    colors = dict(gt='#37A5FF', tp='#00D084', fp='#FFB020', fn='#F43F5E', focus='#F0ABFC')
    with plt.rc_context({'font.size': 10}):
        fig = plt.figure(figsize=(15, 10), layout='constrained')
        grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, .82))
        panels = [fig.add_subplot(grid[r, c]) for r, c in ((0, 0), (0, 1), (1, 0), (1, 1))]
        panels.append(fig.add_subplot(grid[:, 2]))
        for ax in panels[:4]:
            ax.imshow(image, interpolation='nearest')
            ax.set_axis_off()
            ax.set_aspect('equal')
            if roi is not None:
                ax.set_xlim(roi[0], roi[2])
                ax.set_ylim(roi[3], roi[1])
            else:
                ax.set_xlim(-.5, 511.5)
                ax.set_ylim(511.5, -.5)

        def box(ax, values, color, dashed=False, width=1.6):
            x1, y1, x2, y2 = values
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color,
                                   linewidth=width, linestyle='--' if dashed else '-'))

        for j, values in enumerate(gt):
            box(panels[0], values, colors['gt'], width=1.2)
            if len(gt) <= 12 or j == case['focus_gt']:
                panels[0].text(values[0], values[1], f'GT {j}', color='white', fontsize=7,
                               bbox=dict(facecolor='#183750', alpha=.7, edgecolor='none', pad=1), clip_on=True)
        if case['focus_gt'] is not None:
            box(panels[0], gt[case['focus_gt']], colors['focus'], width=2.6)
        panels[0].set_title(
            f'Supplied GT: {len(gt)} birds' + (f" | focus GT {case['focus_gt']}" if roi is not None else ''),
            fontsize=12)
        for ax, method in zip(panels[1:4], METHODS):
            row = context['image_index'][method, name]
            matched = {d['matched_gt'] for d in context['operating'][method][name] if d['status'] == 'tp'}
            for j, values in enumerate(gt):
                if j not in matched:
                    box(ax, values, colors['fn'], dashed=True, width=1.3)
            for prediction in context['operating'][method][name]:
                box(ax, [prediction[c] for c in ('x1', 'y1', 'x2', 'y2')], colors[prediction['status']])
            ax.set_title(
                LABELS[method] + f"\nImage TP/FP/FN = {row['tp']}/{row['fp']}/{row['fn']} | t={row['threshold']:.6f}",
                fontsize=11)
        legend_ax = panels[4]
        legend_ax.set_axis_off()
        legend_ax.legend(
            handles=[Line2D([0], [0], color=colors[k], linewidth=2, linestyle='--' if k == 'fn' else '-', label=label)
                     for k, label in [('gt', 'Supplied ground truth (GT panel)'), ('tp', 'Correct detection (TP)'),
                                      ('fp', 'Unmatched prediction (FP)'), ('fn', 'Missed GT (FN)'),
                                      ('focus', 'Highlighted GT for inspection')]],
            loc='upper left', frameon=False, fontsize=10)
        text = [name, '', 'All counts refer to the full original image.', 'IoU >= 0.5 | maxDet=300',
                'Frozen per-method thresholds from Workflow C.', '',
                'Fusion - full image:', f"TP {case['fusion_tp_change']:+d} | FP {case['fusion_fp_change']:+d}",
                f"New GT matches: {len(case['fusion_new_gt'])}", f"Lost GT matches: {len(case['fusion_lost_gt'])}"]
        if roi is not None:
            text += ['', 'Same pixel crop for all four image panels.',
                     'Crop is display-only; no re-evaluation or inference.']
        if not gt:
            text += ['', 'Empty supplied GT is not proof of no visible birds.',
                     'All selected predictions count as FP under these labels.']
        legend_ax.text(.03, .54, '\n'.join(text), transform=legend_ax.transAxes, va='top', fontsize=9.5,
                       linespacing=1.3)
        fig.suptitle(case['title'] + (
            ' | shared-region enlargement' if roi is not None else '') + '\nValidation development example; performance-selected cases do not estimate prevalence',
                     fontsize=14)
        suffix = '_zoom' if roi is not None else ''
        basename = 'case_' + case['case'] + '_' + Path(name).stem + suffix
        for extension in ('png', 'svg'):
            fig.savefig(context['output'] / (basename + '.' + extension), dpi=150, facecolor='white')
        plt.close(fig)
    return basename + '.png'


def render_cases(context):
    for case in context['cases']:
        case['figure'] = render_case(context, case)
        if case['case'] in ('small_target_gain', 'dense_scene_gain', 'fusion_regression'):
            case['roi_xyxy'] = crop_region(context, case)
            case['zoom_figure'] = render_case(context, case, case['roi_xyxy'])
    write_json(context['output'] / 'selected_cases.json', context['cases'])
    print('Rendered selected P2 comparisons and shared-region enlargements (PNG and SVG).', flush=True)
    return [c['figure'] for c in context['cases']]


def threshold_matches(gt, predictions, threshold, iou):
    selected = [p for p in sorted(predictions, key=lambda p: -p['score'])[:300] if p['score'] >= threshold]
    return evaluation.match_predictions({'image': gt}, {'image': selected}, iou=iou)


def run_localization(context, output, name=None):
    if name is None:
        name = next((c['image_id'] for c in context.get('cases', []) if c['case'] == 'fusion_regression'), None)
        if name is None:
            name = next(n for n in context['protocol']['cohorts']['comparison_excluding_svm_selection'] if context['gt'][n])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    assert name in context['protocol']['cohorts']['comparison_excluding_svm_selection']
    assert sha256(context['dataset'] / 'images/val' / name) == context['canonical'][name]['image_sha256']
    gt = context['gt'][name]
    geometry, sweeps = [], []
    for key in METHODS:
        pred = context['predictions'][key][name]
        threshold = context['thresholds'][key]
        matrix = overlap_matrices([p['box'] for p in pred], gt)
        above = [i for i, p in enumerate(pred) if p['score'] >= threshold]
        for j, target in enumerate(gt):
            best = int(np.argmax(matrix[:, j])) if pred else None
            operating = max(above, key=lambda i: matrix[i, j]) if above else None
            for kind, index in (('best_retained', best), ('best_above_threshold', operating)):
                b = pred[index]['box'] if index is not None else None
                tw, th = target[2] - target[0], target[3] - target[1]
                row = dict(image_id=name, method=key, gt_index=j, candidate_policy=kind,
                           threshold=threshold, candidate_present=b is not None,
                           score=pred[index]['score'] if b is not None else None,
                           iou=float(matrix[index, j]) if b is not None else None,
                           x1=b[0] if b is not None else None, y1=b[1] if b is not None else None,
                           x2=b[2] if b is not None else None, y2=b[3] if b is not None else None,
                           area_ratio=(b[2] - b[0]) * (b[3] - b[1]) / (tw * th) if b is not None else None,
                           width_ratio=(b[2] - b[0]) / tw if b is not None else None,
                           height_ratio=(b[3] - b[1]) / th if b is not None else None,
                           center_dx_gt_width=((b[0] + b[2]) - (target[0] + target[2])) / (
                                       2 * tw) if b is not None else None,
                           center_dy_gt_height=((b[1] + b[3]) - (target[1] + target[3])) / (
                                       2 * th) if b is not None else None)
                geometry.append(row)
        for iou in IOU_SWEEP:
            records = threshold_matches(gt, pred, threshold, iou)
            metrics = evaluation.operating_metrics(records, len(gt), threshold)
            sweeps.append(dict(image_id=name, method=key, matching_iou=iou, **metrics))
            if iou == .5:
                expected = context['saved_images'][key, name]
                assert all(metrics[m] == int(expected[m]) for m in ('tp', 'fp', 'fn'))
    evaluation.write_csv(output / 'localization_geometry.csv', geometry)
    evaluation.write_csv(output / 'localization_iou_sensitivity.csv', sweeps)
    lost = []
    for j in range(len(gt)):
        full = context['saved_gt']['yolo_full', name, j]
        fusion = context['saved_gt']['yolo_fusion', name, j]
        if full and not fusion:
            lost.append(j)
    analysis = dict(image_id=name, gt_count=len(gt), geometry=geometry, iou_sweep=sweeps, full_only_gt=lost,
                    threshold_tuning_performed=False, original_primary_iou=.5,
                    geometry_note='Best candidate is selected independently per GT for diagnosis; it is not a new one-to-one assignment.',
                    interpretation='Inspect candidate extent and center relative to supplied annotation. Lower-IoU matches are sensitivity results, not replacement primary metrics.')
    write_json(output / 'localization_summary.json', analysis)
    return analysis


def froc_points(context, names, key):
    gt = {n: context['gt'][n] for n in names}
    records = evaluation.match_predictions(gt, {n: context['predictions'][key][n] for n in names})
    n_gt = sum(map(len, gt.values()))
    small_gt = sum(evaluation.size_group(a, context['protocol']['group_definitions']) == 'small'
                   for n in names for a in context['areas'][n])
    points = [dict(threshold=None, tp=0, fp=0, fn=n_gt, recall=0., small_recall=0., fp_per_image=0.)]
    tp, small_tp = 0, 0
    previous_tp = 0
    for i, r in enumerate(records):
        tp += r['tp']
        if r['tp']:
            area = context['areas'][r['image_id']][r['matched_gt']]
            small_tp += int(evaluation.size_group(area, context['protocol']['group_definitions']) == 'small')
        if i + 1 < len(records) and r['score'] == records[i + 1]['score']:
            continue
        if tp > previous_tp:
            point = dict(threshold=r['score'], tp=tp, fp=i + 1 - tp, fn=n_gt - tp,
                         recall=tp / n_gt, small_recall=small_tp / small_gt if small_gt else None,
                         fp_per_image=(i + 1 - tp) / len(names))
            # Remove points dominated by greater recall at the same FP count.
            if len(points) > 1 and points[-1]['fp'] == point['fp']:
                points[-1] = point
            else:
                points.append(point)
            previous_tp = tp
    assert points[-1]['tp'] == sum(r['tp'] for r in records)
    assert all(b['fp'] >= a['fp'] and b['tp'] >= a['tp'] for a, b in zip(points, points[1:]))
    return points, records, n_gt, small_gt


def best_budget_point(points, budget):
    eligible = [p for p in points if p['fp_per_image'] <= budget + 1e-12]
    # Strictly achievable thresholds only; never interpolate across tied scores.
    return max(eligible, key=lambda p: (p['tp'], float('inf') if p['threshold'] is None else p['threshold']))


def at_threshold(records, n_gt, small_gt, threshold, names, context):
    if threshold is None:
        return dict(threshold=None, tp=0, fp=0, fn=n_gt, precision=0., recall=0., f1=0., small_recall=0.,
                    fp_per_image=0.)
    metrics = evaluation.operating_metrics(records, n_gt, threshold)
    small_hits = sum(r['tp'] and r['score'] >= threshold and
                     evaluation.size_group(context['areas'][r['image_id']][r['matched_gt']],
                                           context['protocol']['group_definitions']) == 'small'
                     for r in records)
    return dict(**metrics, small_recall=small_hits / small_gt if small_gt else None,
                fp_per_image=metrics['fp'] / len(names))


def run_froc(context, output):
    output = Path(output)
    curves, envelopes, frozen, calibrated = [], [], [], []
    records_cache = {}
    for cohort in ('validation_all', 'comparison_excluding_svm_selection', 'calibration'):
        names = context['protocol']['cohorts'][cohort]
        for key in METHODS:
            points, records, n_gt, small_gt = froc_points(context, names, key)
            records_cache[cohort, key] = (points, records, n_gt, small_gt)
            curves.extend(dict(cohort=cohort, method=key, image_count=len(names), gt_count=n_gt, **p) for p in points)
            for budget in FP_BUDGETS:
                p = best_budget_point(points, budget)
                envelopes.append(dict(cohort=cohort, method=key, fp_budget=budget, **p))
            if cohort != 'calibration':
                point = at_threshold(records, n_gt, small_gt, context['thresholds'][key], names, context)
                expected = next(
                    r for r in context['summary']['overall'] if r['cohort'] == cohort and r['method'] == key)
                assert all(point[m] == expected[m] for m in ('tp', 'fp', 'fn'))
                frozen.append(dict(cohort=cohort, method=key, **point))
    for key in METHODS:
        calibration = records_cache['calibration', key][0]
        _, records, n_gt, small_gt = records_cache['comparison_excluding_svm_selection', key]
        names = context['protocol']['cohorts']['comparison_excluding_svm_selection']
        for budget in FP_BUDGETS:
            chosen = best_budget_point(calibration, budget)
            actual = at_threshold(records, n_gt, small_gt, chosen['threshold'], names, context)
            calibrated.append(dict(method=key, calibration_fp_budget=budget,
                                   calibration_actual_fp_per_image=chosen['fp_per_image'],
                                   calibration_recall=chosen['recall'], **actual))
    evaluation.write_csv(output / 'froc_operating_points.csv', curves)
    evaluation.write_csv(output / 'descriptive_fp_budget_envelope.csv', envelopes)
    evaluation.write_csv(output / 'frozen_threshold_froc_points.csv', frozen)
    evaluation.write_csv(output / 'calibrated_fp_budget_transfer.csv', calibrated)
    result = dict(operating_points=curves, descriptive_budget_envelope=envelopes,
                  frozen_operating_points=frozen, calibration_budget_transfer=calibrated,
                  budgets=list(FP_BUDGETS), original_thresholds_unchanged=True,
                  notes=[
                      'FROC is Recall versus FP per original image, including empty-GT images in the denominator.',
                      'Curves vary scores descriptively on validation data. No final-test thresholds are chosen here.',
                      'Descriptive envelopes use achievable score boundaries without interpolation; dominated points are omitted.',
                      'Budget-transfer thresholds are selected only on the original 64 calibration images, then assessed on 203 comparison images.',
                      'A calibration FP budget is not guaranteed to hold on the comparison cohort.',
                      'A null diagnostic threshold denotes the achievable no-detection policy when no positive-TP operating point satisfies the calibration budget.',
                      'Small-target Recall here is evaluated at thresholds optimizing overall TP, not a separately optimized small-target envelope.'])
    write_json(output / 'froc_summary.json', result)
    return result


def render_comparison(tables, output, cohort='comparison_excluding_svm_selection'):
    """One overview from already evaluated tables; no second metric implementation."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    overall = [r for r in tables['overall_metrics'] if r['cohort'] == cohort]
    methods = [r['method'] for r in overall if r['ap50'] is not None]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    positions = np.arange(len(methods))
    for offset, metric in ((-.25, 'ap50'), (0., 'precision'), (.25, 'recall')):
        bars = axes[0, 0].bar(positions + offset,
                              [next(r[metric] for r in overall if r['method'] == m) for m in methods],
                              width=.25, label=metric)
        axes[0, 0].bar_label(bars, labels=[f'{bar.get_height():.2%}' for bar in bars],
                             padding=13 if metric == 'precision' else 3, fontsize=7.5)
    axes[0, 0].set(xticks=positions, xticklabels=[evaluation.LABELS[m] for m in methods],
                   ylim=(0, 1.05), title='AP50 and frozen-threshold operating metrics')
    axes[0, 0].tick_params(axis='x', labelrotation=15)
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend(fontsize=8, loc='upper left')
    for method in methods:
        label, color = evaluation.LABELS[method], COLORS[method]
        curve = [r for r in tables['pr_curves'] if r['cohort'] == cohort and r['method'] == method]
        axes[0, 1].plot([r['recall'] for r in curve], [r['precision'] for r in curve],
                        color=color, label=label)
        for ax, table, key, groups in (
                (axes[1, 0], 'size_metrics', 'size_group', ('small', 'medium', 'large')),
                (axes[1, 1], 'density_metrics', 'density_group', ('low', 'medium', 'high'))):
            values = {r[key]: r['recall'] for r in tables[table]
                      if r['cohort'] == cohort and r['method'] == method}
            ax.plot(groups, [values.get(g, float('nan')) for g in groups],
                    marker='o', color=color, label=label)
            ax.set(ylim=(0, 1.05), ylabel='Recall at frozen threshold')
            ax.legend(fontsize=8)
    axes[0, 1].set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel='Recall', ylabel='Precision',
                   title='PR curves from the retained score ranking')
    axes[0, 1].legend(fontsize=8)
    axes[1, 0].set_title('Fixed pixel-area groups: <256, 256–1024, >1024')
    axes[1, 1].set_title('Image density groups')
    split_label = 'Test' if cohort == 'test' else 'Validation'
    figure_stem = 'test_comparison' if cohort == 'test' else 'validation_comparison'
    fig.suptitle(f'{split_label} comparison | {cohort} | IoU=0.5, max300 per image')
    for ext in ('png', 'svg'):
        fig.savefig(output / (figure_stem + '.' + ext), dpi=160, facecolor='white')
    plt.close(fig)


def render_size_comparison(tables, output, cohort='comparison_excluding_svm_selection'):
    """Display existing size-group recall; never recompute detections or groups."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    rows = [r for r in tables['size_metrics'] if r['cohort'] == cohort]
    groups = ('small', 'medium', 'large')
    methods = [m for m in METHODS if any(r['method'] == m for r in rows)]
    if not methods:
        raise ValueError(f'No target-size metrics for cohort: {cohort}')
    index = {(r['method'], r['size_group']): r for r in rows}
    counts = [int(index[methods[0], group]['gt_count']) for group in groups]
    fig, ax = plt.subplots(figsize=(12, 6), layout='constrained')
    positions = np.arange(len(groups))
    width = .76 / len(methods)
    for i, method in enumerate(methods):
        values = [float(index[method, group]['recall']) for group in groups]
        assert [int(index[method, group]['gt_count']) for group in groups] == counts
        bars = ax.bar(positions + (i - (len(methods) - 1) / 2) * width, values,
                      width=width, color=COLORS[method], label=LABELS[method])
        ax.bar_label(bars, labels=[f'{v:.2%}' for v in values], padding=4, fontsize=9)
    ax.set(xticks=positions, xticklabels=[f'{g.title()} (GT={n:,})' for g, n in zip(groups, counts)],
           ylim=(0, 1.16), ylabel='Recall at frozen per-method thresholds',
           title='Fixed pixel areas: <256, 256–1024, >1024 | IoU=0.5 | max300 per image')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.legend(loc='upper left', ncols=2, fontsize=9)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    split = 'Test' if cohort == 'test' else 'Validation'
    fig.suptitle(f'{split}: target-size comparison | {cohort}', fontsize=12)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'svg'):
        fig.savefig(output / ('target_size_recall.' + extension), dpi=160, facecolor='white')
    plt.close(fig)
    return output / 'target_size_recall.png'


def render_latency(rows, output):
    """Recorded latency, with percentile markers rather than confidence bounds."""
    import matplotlib.pyplot as plt
    rows = [r for r in rows if r.get('mean_ms') not in (None, '')]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    means = [float(r['mean_ms']) for r in rows]
    p95 = [float(r['p95_ms']) for r in rows]
    labels = [evaluation.LABELS[r['method']] for r in rows]
    fig, ax = plt.subplots(figsize=(11, 5), layout='constrained')
    positions = np.arange(len(rows))
    ax.bar(positions, means, color=[COLORS[r['method']] for r in rows], label='Mean')
    ax.scatter(positions, p95, marker='D', color='black', s=28, label='95th percentile')
    for x, mean, tail in zip(positions, means, p95):
        ax.text(x, max(mean, tail) * 1.18, f'{mean:,.2f} ms', ha='center', fontsize=9)
    ax.set(yscale='log', ylim=(min(means) * .5, max(p95) * 2.5), xticks=positions,
           xticklabels=labels, ylabel='Complete detection latency (ms; logarithmic scale)',
           title='Matched CPU inference | 48 images per method | three passes')
    ax.tick_params(axis='x', labelrotation=10)
    ax.legend()
    for ext in ('png', 'svg'):
        fig.savefig(output / ('matched_latency.' + ext), dpi=160, facecolor='white')
    plt.close(fig)


def render_offline(context, localization, froc, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.patches import Rectangle

    output = Path(output)
    images = []

    def save(fig, name):
        for ext in ('png', 'svg'):
            fig.savefig(output / (name + '.' + ext), dpi=160, facecolor='white')
        plt.close(fig)
        images.append(name + '.png')

    with plt.rc_context({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
        for key in METHODS:
            rows = [r for r in localization['iou_sweep'] if r['method'] == key]
            axes[0].plot([r['matching_iou'] for r in rows], [r['tp'] for r in rows], marker='o', color=COLORS[key],
                         label=evaluation.LABELS[key])
        axes[0].axvline(.5, color='#111827', linestyle=':', label='Primary IoU=0.5')
        axes[0].set(xlabel='Matching IoU (diagnostic sweep)', ylabel='True positives', yticks=range(localization['gt_count'] + 1),
                    title='P2 validation case: matching sensitivity')
        axes[0].legend(fontsize=8)
        for offset, key in ((-.18, 'yolo_full'), (.18, 'yolo_fusion')):
            rows = [r for r in localization['geometry'] if
                    r['method'] == key and r['candidate_policy'] == 'best_above_threshold']
            axes[1].bar(np.arange(len(rows)) + offset, [r['area_ratio'] for r in rows], .35, color=COLORS[key],
                        label=evaluation.LABELS[key])
            axes[2].scatter([r['center_dx_gt_width'] for r in rows], [r['center_dy_gt_height'] for r in rows],
                            color=COLORS[key], label=evaluation.LABELS[key])
            for r in rows:
                axes[2].annotate(str(r['gt_index']), (r['center_dx_gt_width'], r['center_dy_gt_height']), fontsize=8,
                                 xytext=(3, 3), textcoords='offset points')
        axes[1].axhline(1, linestyle=':', color='#111827')
        axes[1].set(xticks=range(localization['gt_count']), xlabel='GT index', ylabel='Prediction area / GT area',
                    title='Best above-threshold box per GT')
        axes[1].legend(fontsize=8)
        axes[2].axhline(0, color='#9CA3AF', linewidth=.8)
        axes[2].axvline(0, color='#9CA3AF', linewidth=.8)
        axes[2].set(xlabel='Center dx / GT width', ylabel='Center dy / GT height',
                    title='Center offsets (labels = GT index)')
        axes[2].legend(fontsize=8)
        fig.suptitle('Localization diagnosis | saved predictions and frozen score thresholds | primary IoU remains 0.5')
        save(fig, 'localization_diagnosis')

        with Image.open(context['dataset'] / 'images/val' / localization['image_id']) as src:
            source = src.convert('RGB').copy()
        fig, axes = plt.subplots(1, len(localization['full_only_gt']), figsize=(14, 5), layout='constrained')
        for ax, j in zip(np.atleast_1d(axes), localization['full_only_gt']):
            target = context['gt'][localization['image_id']][j]
            ax.imshow(source, interpolation='nearest')
            x1, y1, x2, y2 = target
            side = max(100., 2.1 * max(x2 - x1, y2 - y1))
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            ax.set_xlim(max(0, cx - side / 2), min(512, cx + side / 2))
            ax.set_ylim(min(512, cy + side / 2), max(0, cy - side / 2))
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color='#37A5FF', linewidth=2.5, label='GT'))
            details = []
            for key, color in (('yolo_full', '#00AA77'), ('yolo_fusion', '#FF9D00')):
                row = next(r for r in localization['geometry'] if r['method'] == key and r['gt_index'] == j and r[
                    'candidate_policy'] == 'best_above_threshold')
                b = [row[c] for c in ('x1', 'y1', 'x2', 'y2')]
                ax.add_patch(
                    Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, color=color, linewidth=2, label=key))
                details.append(('Full' if key == 'yolo_full' else 'Fusion') + f" IoU={row['iou']:.3f}")
            ax.set_title(f'GT {j}\n' + ' | '.join(details))
            ax.set_axis_off()
        np.atleast_1d(axes)[0].legend(fontsize=9, loc='upper left')
        fig.suptitle(
            'P2 case | identical pixels | GT blue, full-image candidate green, fusion candidate orange\nBest above-threshold candidate selected independently per GT for geometry inspection')
        save(fig, 'localization_box_overlays')

        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
        for key in METHODS:
            rows = [r for r in froc['operating_points'] if
                    r['cohort'] == 'comparison_excluding_svm_selection' and r['method'] == key]
            marker = next(r for r in froc['frozen_operating_points'] if
                          r['cohort'] == 'comparison_excluding_svm_selection' and r['method'] == key)
            for ax, metric in zip(axes, ('recall', 'small_recall')):
                ax.step([r['fp_per_image'] for r in rows], [r[metric] for r in rows], where='post', color=COLORS[key],
                        label=evaluation.LABELS[key])
                ax.scatter(marker['fp_per_image'], marker[metric], marker='o', color=COLORS[key], s=40)
                ax.set(xlim=(0, 5), ylim=(0, 1.02), xlabel='False positives per original image', ylabel='Recall')
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.grid(alpha=.2)
                ax.legend(fontsize=8)
        axes[0].set_title('All supplied GT')
        axes[1].set_title('Small GT at the same score thresholds')
        fig.suptitle('Descriptive FROC-style curves | 203 comparison images | dots: unchanged Workflow C thresholds')
        save(fig, 'recall_vs_false_positives')
    return images


def render_robustness(context, robustness, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from experiments import blur_rgb

    output = Path(output)
    rows = robustness['overall']
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
    for key in robustness['completed_methods']:
        values = sorted([r for r in rows if r['method'] == key], key=lambda r: r['sigma'])
        for ax, metric, title in zip(axes.flat, ('ap50', 'ap50_change_pp', 'small_recall', 'fp_per_image'),
                                     ('AP50 on the fixed subset', 'AP50 change from clean',
                                      'Small-target Recall: frozen thresholds', 'FP per image: frozen thresholds')):
            ax.plot([r['sigma'] for r in values], [r[metric] for r in values], marker='o', color=COLORS[key],
                    label=evaluation.LABELS[key])
            ax.set(xlabel='Gaussian sigma (original-image pixels)', xticks=(0, 1, 2, 3), title=title)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
            if metric in ('ap50', 'small_recall'):
                ax.set_ylim(0, 1.02)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            if metric == 'ap50_change_pp':
                ax.axhline(0, color='#9CA3AF', linewidth=.8)
                ax.set_ylabel('Percentage points')
    fig.suptitle(
        'Gaussian-blur sensitivity | fixed 48-image validation sample | models/thresholds unchanged\nLegacy three-method experiment; see Workflow I for fusion/adaptive blur',
        fontsize=13)
    for ext in ('png', 'svg'):
        fig.savefig(output / ('blur_robustness_curves.' + ext), dpi=160, facecolor='white')
    plt.close(fig)
    names = robustness['experiment_plan']['identity']['image_ids']
    eligible = [n for n in names if context['gt'][n]]
    name = eligible[0]  # Display-only rule, independent of model outcomes.
    with Image.open(context['dataset'] / 'images/val' / name) as source:
        rgb = np.array(source.convert('RGB'))
    j = int(np.argmin(context['areas'][name]))
    target = context['gt'][name][j]
    cx, cy = (target[0] + target[2]) / 2, (target[1] + target[3]) / 2
    side = max(112., min(256., 2.5 * max(target[2] - target[0], target[3] - target[1])))
    left, top = max(0, min(512 - side, cx - side / 2)), max(0, min(512 - side, cy - side / 2))
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), layout='constrained')
    for column, sigma in enumerate((0., 1., 2., 3.)):
        image = blur_rgb(rgb, sigma)
        axes[0, column].imshow(image, interpolation='nearest')
        axes[0, column].set_title(f'Sigma={sigma:g} px')
        axes[1, column].imshow(image, interpolation='nearest')
        axes[1, column].set_xlim(left, left + side)
        axes[1, column].set_ylim(top + side, top)
        axes[1, column].set_title(f'Same ROI around GT {j}')
        for row in range(2):
            axes[row, column].set_axis_off()
    fig.suptitle(
        name + ' | input-only preview; labels and coordinates are unchanged\nDisplay example = first positive image in the frozen subset; ROI = smallest GT',
        fontsize=13)
    for ext in ('png', 'svg'):
        fig.savefig(output / ('blur_input_examples.' + ext), dpi=160, facecolor='white')
    plt.close(fig)
    return ['blur_robustness_curves.png', 'blur_input_examples.png']


def advanced_checks():
    gt = [[0., 0., 10., 10.]]
    p = [dict(box=[0., 0., 20., 10.], score=.8)]
    assert threshold_matches(gt, p, .8, .5)[0]['tp'] == 1
    assert threshold_matches(gt, p, .8, .50001)[0]['tp'] == 0
    assert threshold_matches(gt, p, .80001, .3) == []
    # A score tie must enter as a whole attainable group, not via interpolation.
    points = [dict(threshold=None, tp=0, fp_per_image=0.),
              dict(threshold=.7, tp=1, fp_per_image=.5), dict(threshold=.4, tp=2, fp_per_image=1.)]
    assert best_budget_point(points, .49)['threshold'] is None
    assert best_budget_point(points, .5)['threshold'] == .7
    assert best_budget_point(points, 1.)['tp'] == 2
    return dict(iou_threshold_checks=3, achievable_budget_checks=3)
