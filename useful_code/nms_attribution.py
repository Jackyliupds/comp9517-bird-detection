"""Single-image fusion NMS attribution using recorded native detector outputs.

Native full/tile NMS (IoU 0.7) is upstream of this study. The diagnostic
reconstructs edge filtering and merge NMS (IoU 0.5), then verifies the result
against the unchanged FusionDetector. No detection parameters are tuned here.
"""
import hashlib
from pathlib import Path

import numpy as np

from common import CODE_DIR, read_csv, read_json, sha256, write_csv, write_json
from detectors import FusionDetector, YOLODetector, overlap_matrices, read_rgb
import evaluation as e

IMAGE = None  # Selected from current P2 validation results, or restored from trace metadata.
ARCHIVE = CODE_DIR / 'evidence/p2_nms_attribution'
PLAN = dict(image_id=IMAGE, split='val', matching_iou=.5, merge_nms_iou=.5,
            common_max_det=300, native_max_det=1000,
            scope='Post-native-NMS candidates only; native NMS and raw network proposals are not attributed.',
            comparisons=['Full native output at its original threshold',
                         'Full native output at the fusion threshold',
                         'Full candidates only with merge NMS at the fusion threshold',
                         'All candidates with merge NMS disabled at the fusion threshold',
                         'Production fusion at the fusion threshold',
                         'Production fusion at the full-image threshold'],
            intervention='Keep recorded boxes/scores fixed; remove only merge NMS or tile candidates.',
            interpretation='Post-hoc diagnosis of one selected validation failure, not a new method or a generalization result.',
            parameter_selection=False, test_evaluation=False)


def _pixels_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _predictions_equal(left, right):
    def values(pred):
        return np.asarray([[*p['box'], p['score']] for p in pred], dtype=float).reshape(-1, 5)
    a, b = values(left), values(right)
    return a.shape == b.shape and np.array_equal(a, b)


def _capture(config, gt, thresholds):
    """Record ten production calls without editing detector code or libraries."""
    import cv2
    from common import versions
    from threadpoolctl import threadpool_limits

    rgb = read_rgb(config.dataset / 'images/val' / IMAGE)
    calls = []
    with threadpool_limits(limits=1):
        backend = YOLODetector(config.weights, config.output / 'runtime/nms_attribution')

        class Recorder:
            def predict(self, source, **settings):
                result = backend.model.predict(source=source, **settings)
                calls.append(dict(shape=list(source.shape), pixel_sha256=_pixels_digest(source),
                                  detections=result[0].boxes.data.cpu().numpy().tolist()))
                return result

        recorded = FusionDetector(backend=backend)
        recorded.model = Recorder()
        actual = recorded.predict_rgb(rgb)
        # Untouched production implementations provide independent references.
        reference = FusionDetector(backend=backend).predict_rgb(rgb)
        full = backend.predict_rgb(rgb)
        assert _predictions_equal(actual, reference), 'Recorder changed production fusion output.'
        expected = read_json(config.configs / 'model_identity.json')['model_sha256']['yolo']
        assert sha256(config.weights) == expected
    return dict(plan=PLAN, image_size=list(rgb.shape[:2]), gt=[list(b) for b in gt], thresholds=thresholds,
                native_calls=calls, actual_fusion=actual, reference_full=full,
                native_settings=backend.settings, fusion_settings=FusionDetector.fusion_settings,
                identity=dict(weights_sha256=expected,
                              detection_head_strides=backend.model.model.stride.cpu().tolist(),
                              image_sha256=sha256(config.dataset / 'images/val' / IMAGE),
                              label_sha256=sha256(config.dataset / 'labels/val' / Path(IMAGE).with_suffix('.txt')),
                              detector_sha256=sha256(CODE_DIR / 'detectors.py'),
                              versions=versions(), recorded_vs_untouched_fusion_exact=True,
                              measured_inference_passes=21, additional_synthetic_warmup=1))


def _candidates(trace, rgb):
    """Attach provenance to native rows; validate call order and pixel identity."""
    import cv2
    settings = trace['fusion_settings']
    tile, step, margin = settings['tile'], settings['tile'] - settings['overlap'], settings['edge_margin']
    height, width = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    xs = list(range(0, width - tile, step)) + [width - tile]
    ys = list(range(0, height - tile, step)) + [height - tile]
    passes = [('full', 0, 0, bgr)] + [('tile', x, y, bgr[y:y + tile, x:x + tile]) for y in ys for x in xs]
    assert len(passes) == len(trace['native_calls']) == 10
    candidates, pool = [], []
    for call, (source, x, y, pixels) in zip(trace['native_calls'], passes):
        assert call['shape'] == list(pixels.shape) and call['pixel_sha256'] == _pixels_digest(pixels)
        for index, native in enumerate(call['detections']):
            x1, y1, x2, y2, score, cls = native
            assert int(cls) == 0 and np.isfinite(native).all()
            reasons = []
            if source == 'tile':
                if x1 <= margin and x > 0:
                    reasons.append('left_internal_edge')
                if x2 >= tile - margin and x + tile < width:
                    reasons.append('right_internal_edge')
                if y1 <= margin and y > 0:
                    reasons.append('top_internal_edge')
                if y2 >= tile - margin and y + tile < height:
                    reasons.append('bottom_internal_edge')
            candidate = dict(candidate_id=f'F{index:03d}' if source == 'full' else f'T{x}_{y}_{index:03d}',
                             source=source, tile_x=x, tile_y=y, native_index=index,
                             box=[x1 + x, y1 + y, x2 + x, y2 + y], score=score,
                             edge_drop=bool(reasons), edge_reasons=';'.join(reasons),
                             merge_index=None if reasons else len(pool))
            candidates.append(candidate)
            if not reasons:
                pool.append(candidate)
    return candidates, pool


def _nms_trace(pool, threshold=.5):
    """Replay greedy suppression and require exact native keep-index equality."""
    import torch
    from torchvision.ops import box_iou, nms
    boxes = torch.tensor([p['box'] for p in pool], dtype=torch.float32).reshape(-1, 4)
    scores = torch.tensor([p['score'] for p in pool], dtype=torch.float32)
    actual = nms(boxes, scores, threshold).tolist()
    matrix = box_iou(boxes, boxes).numpy()
    # Source order breaks equal-score ties only if the native CPU implementation
    # agrees. A mismatch fails loudly instead of inventing a suppressor trace.
    order = np.argsort(-scores.numpy(), kind='stable').tolist()
    keep, suppressed = [], {}
    while order:
        winner, *remaining = order
        keep.append(winner)
        order = []
        for victim in remaining:
            if matrix[winner, victim] > threshold:
                suppressed[victim] = dict(suppressor=winner, pair_iou=float(matrix[winner, victim]))
            else:
                order.append(victim)
    assert keep == actual, 'Greedy trace disagrees with native torchvision NMS, including tie order.'
    assert set(keep).isdisjoint(suppressed) and len(keep) + len(suppressed) == len(pool)
    for victim, item in suppressed.items():
        winner = item['suppressor']
        assert winner in keep and scores[winner] >= scores[victim] and item['pair_iou'] > threshold
    return keep, suppressed


def _production_order(pool, keep, width, height, cap=300):
    """Preserve the production float32, argsort, native cap and clip sequence."""
    boxes = np.asarray([p['box'] for p in pool], dtype=np.float32).reshape(-1, 4)[keep].copy()
    scores = np.asarray([p['score'] for p in pool], dtype=np.float32)[keep]
    order = np.argsort(-scores)[:1000]
    boxes, scores = boxes[order], scores[order]
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
    indices = [keep[i] for i in order[:cap]]
    predictions = [dict(box=b.tolist(), score=float(s)) for b, s in zip(boxes[:cap], scores[:cap])]
    return indices, predictions


def checks():
    """Validate tracing on meaningful suppression, chain and tie edge cases."""
    def p(box, score):
        return dict(box=box, score=score)
    # B suppresses A although A matches GT better: confidence is not GT IoU.
    pool = [p([0, 0, 10, 10], .8), p([0, 0, 10, 6], .9)]
    keep, lost = _nms_trace(pool)
    assert keep == [1] and lost[0]['suppressor'] == 1
    # Suppressed B cannot suppress C: attribute only to an actually kept box.
    pool = [p([0, 0, 10, 10], .9), p([2, 0, 12, 10], .8), p([4, 0, 14, 10], .7)]
    keep, lost = _nms_trace(pool)
    assert keep == [0, 2] and set(lost) == {1}
    keep, lost = _nms_trace([p([0, 0, 10, 10], .8), p([0, 0, 10, 5], .7)])
    assert keep == [0, 1] and not lost  # Equality at 0.5 does not suppress.
    keep, lost = _nms_trace([p([0, 0, 10, 10], .8), p([0, 0, 10, 10], .8)])
    assert keep == [0] and lost[1]['suppressor'] == 0
    return ['confidence-vs-localization', 'suppression chain', 'IoU equality', 'equal-score native order']


def _archived_predictions(config, method):
    """Read this validation image only; no test predictions are evaluated."""
    rows = [r for r in read_csv(config.validation_archive / f'{method}_common_maxdet300.csv')
            if r['image_id'] in (IMAGE, Path(IMAGE).stem)]
    return sorted([dict(box=[float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')], score=float(r['score']))
                   for r in rows], key=lambda p: -p['score'])[:300]


def run(config, fresh=False, figures=True, context=None):
    """Fresh native capture or model-free replay of its packaged evidence."""
    global IMAGE, PLAN
    if fresh:
        assert context is not None, 'P2 case selection needs the validation context.'
        pool = context['protocol']['cohorts']['comparison_excluding_svm_selection']
        ranked = []
        for name in pool:
            if not 1 <= len(context['gt'][name]) <= 4:
                continue
            metrics = {m: e.evaluate({name: context['gt'][name]},
                        {name: context['predictions'][m][name]}, context['thresholds'][m])[0]
                       for m in ('yolo_full', 'yolo_fusion')}
            loss = metrics['yolo_full']['tp'] - metrics['yolo_fusion']['tp']
            ranked.append((-loss, metrics['yolo_full']['fp'] - metrics['yolo_fusion']['fp'], name))
        assert ranked
        IMAGE = min(ranked)[2]
        PLAN = dict(PLAN, image_id=IMAGE,
                    selection='Comparison cohort, 1..4 GT; greatest full-minus-fusion TP loss, then FP increase, then image ID')
    else:
        selected = read_json(ARCHIVE / 'selection.json')
        IMAGE, PLAN = selected['image_id'], selected['plan']
    output = config.output / 'nms_attribution'
    output.mkdir(parents=True, exist_ok=True)
    rows = [r for r in e.dataset_manifest(config) if r['record_id'] == Path(IMAGE).stem]
    assert len(rows) == 1 and rows[0]['split'] == 'val'
    truth, _ = e.load_ground_truth(config.dataset, rows)
    gt = truth[IMAGE]
    assert 1 <= len(gt) <= 4
    summary = read_json(config.validation_archive / 'comparison_summary.json')
    thresholds = {k: float(summary['thresholds'][k]) for k in ('yolo_full', 'yolo_fusion')}
    trace_path = output / 'native_trace.json' if fresh else ARCHIVE / 'native_trace.json'
    if fresh:
        trace = _capture(config, gt, thresholds)
        write_json(trace_path, trace)
    else:
        meta = read_json(ARCHIVE / 'artifact_identity.json')
        assert sha256(trace_path) == meta['native_trace_sha256']
        trace = read_json(trace_path)
    assert trace['plan'] == PLAN and trace['gt'] == [list(b) for b in gt]
    assert trace['thresholds'] == thresholds and trace['fusion_settings'] == FusionDetector.fusion_settings
    identity = trace['identity']
    assert sha256(config.dataset / 'images/val' / IMAGE) == identity['image_sha256']
    assert sha256(config.dataset / 'labels/val' / Path(IMAGE).with_suffix('.txt')) == identity['label_sha256']
    # Replay verifies the recorded native calls and captured output. Source
    # provenance stays historical even after a behavior-preserving refactor.
    detector_source = dict(recorded_sha256=identity['detector_sha256'],
                           current_sha256=sha256(CODE_DIR / 'detectors.py'))
    detector_source['same_file'] = detector_source['recorded_sha256'] == detector_source['current_sha256']
    declared = read_json(config.configs / 'model_identity.json')['model_sha256']['yolo']
    assert identity['weights_sha256'] == declared
    assert 4.0 in identity['detection_head_strides'], 'The supplied P2 checkpoint must include a stride-4 head.'
    if config.weights.is_file():
        assert sha256(config.weights) == declared
    rgb = read_rgb(config.dataset / 'images/val' / IMAGE)
    candidates, pool = _candidates(trace, rgb)
    keep, suppressed = _nms_trace(pool)
    height, width = rgb.shape[:2]
    final_indices, final = _production_order(pool, keep, width, height)
    assert _predictions_equal(final, trace['actual_fusion']), 'Replay differs from captured production output.'
    full = sorted([dict(box=p['box'], score=p['score']) for p in pool if p['source'] == 'full'],
                  key=lambda p: -p['score'])[:300]
    assert _predictions_equal(full, trace['reference_full']), 'BGR full pass differs from standalone full detector.'
    full_indices = [i for i, p in enumerate(pool) if p['source'] == 'full']
    full_keep, _ = _nms_trace([pool[i] for i in full_indices])
    _, full_merged = _production_order(pool, [full_indices[i] for i in full_keep], width, height)
    _, no_nms = _production_order(pool, list(range(len(pool))), width, height)
    full_tau, fusion_tau = thresholds['yolo_full'], thresholds['yolo_fusion']
    variants = [('full_native_original_threshold', full, full_tau),
                ('full_native_same_fusion_threshold', full, fusion_tau),
                ('full_only_merge_nms_0.5', full_merged, fusion_tau),
                ('all_candidates_merge_nms_disabled', no_nms, fusion_tau),
                ('production_fusion', final, fusion_tau),
                ('fusion_same_full_threshold', final, full_tau)]
    metrics = []
    for stage, pred, tau in variants:
        metric, _ = e.evaluate(truth, {IMAGE: pred}, tau)
        metrics.append(dict(variant=stage, retained_candidates=len(pred), **metric))
    historical = {}
    for method in ('yolo_full', 'yolo_fusion'):
        saved = _archived_predictions(config, method)
        metric, _ = e.evaluate(truth, {IMAGE: saved}, thresholds[method])
        historical[method] = dict(metric, exact_predictions_match=_predictions_equal(
            saved, full if method == 'yolo_full' else final),
            operating_predictions_exact=_predictions_equal(
                [p for p in saved if p['score'] >= thresholds[method]],
                [p for p in (full if method == 'yolo_full' else final) if p['score'] >= thresholds[method]]))
    overlaps = overlap_matrices([p['box'] for p in pool], gt)
    all_overlaps = overlap_matrices([p['box'] for p in candidates], gt)
    candidate_rows, suppression_rows = [], []
    for p, ious in zip(candidates, all_overlaps):
        index = p['merge_index']
        status = 'edge_filtered' if p['edge_drop'] else 'nms_suppressed' if index in suppressed else (
            'final_cap_removed' if index not in final_indices else 'final_retained')
        winner = pool[suppressed[index]['suppressor']] if index in suppressed else None
        candidate_rows.append(dict(candidate_id=p['candidate_id'], source=p['source'],
                                   tile_x=p['tile_x'], tile_y=p['tile_y'], score=p['score'],
                                   x1=p['box'][0], y1=p['box'][1], x2=p['box'][2], y2=p['box'][3],
                                   best_gt_iou=float(ious.max()), best_gt=int(ious.argmax()) + 1,
                                   status=status, edge_reasons=p['edge_reasons'],
                                   above_fusion_threshold=p['score'] >= fusion_tau,
                                   suppressor_id=winner['candidate_id'] if winner else ''))
    for victim, item in sorted(suppressed.items()):
        winner = item['suppressor']
        suppression_rows.append(dict(victim_id=pool[victim]['candidate_id'], victim_source=pool[victim]['source'],
                                     victim_score=pool[victim]['score'], victim_best_gt_iou=float(overlaps[victim].max()),
                                     suppressor_id=pool[winner]['candidate_id'], suppressor_source=pool[winner]['source'],
                                     suppressor_score=pool[winner]['score'],
                                     suppressor_best_gt_iou=float(overlaps[winner].max()), pair_iou=item['pair_iou'],
                                     suppressor_final_retained=winner in final_indices))
    full_rank = sorted(full_indices, key=lambda i: -pool[i]['score'])[:300]
    full_records = e.match_predictions(truth, {IMAGE: full})
    full_hits = {r['matched_gt']: index for index, r in zip(full_rank, full_records)
                 if r['tp'] and r['score'] >= full_tau}
    gt_rows = []
    for j in range(len(gt)):
        # Trace the actual baseline TP, not a different low-confidence box that
        # happens to have higher GT IoU. Unmatched GT gets a clearly marked
        # representative among confidence-qualified full-image predictions.
        best = full_hits.get(j)
        if best is None:
            available = [i for i in full_indices if pool[i]['score'] >= full_tau] or full_indices
            best = max(available, key=lambda i: (overlaps[i, j], pool[i]['score']))
        item = suppressed.get(best)
        winner = item['suppressor'] if item else None
        raw = [p['candidate_id'] for p, ov in zip(candidates, all_overlaps[:, j])
               if ov >= .5 and p['score'] >= fusion_tau]
        eligible = [i for i, p in enumerate(pool) if overlaps[i, j] >= .5 and p['score'] >= fusion_tau]
        post = [i for i in keep if overlaps[i, j] >= .5 and pool[i]['score'] >= fusion_tau]
        final_eligible = [i for i in final_indices if overlaps[i, j] >= .5 and pool[i]['score'] >= fusion_tau]
        raw_iou = [p for p, ov in zip(candidates, all_overlaps[:, j]) if ov >= .5]
        reason = (('below_operating_threshold_before_merge' if raw_iou else 'native_localization_gap')
                  if not raw else 'edge_filter_loss' if not eligible else
                  'merge_nms_loss' if not post else 'final_cap_loss' if not final_eligible else 'qualifying_candidate_survives')
        gt_rows.append(dict(gt_index=j + 1, best_full_id=pool[best]['candidate_id'],
                            full_matched_at_original_threshold=j in full_hits,
                            full_candidate_selection='Actual full-image TP' if j in full_hits else
                            'Best-IoU full candidate above original threshold; not a TP',
                            full_score=pool[best]['score'], full_gt_iou=float(overlaps[best, j]),
                            full_above_own_threshold=pool[best]['score'] >= full_tau,
                            full_above_fusion_threshold=pool[best]['score'] >= fusion_tau,
                            full_nms_kept=best in keep, full_final_retained=best in final_indices,
                            suppressor_id=pool[winner]['candidate_id'] if winner is not None else '',
                            suppressor_source=pool[winner]['source'] if winner is not None else '',
                            suppressor_score=pool[winner]['score'] if winner is not None else None,
                            suppressor_gt_iou=float(overlaps[winner, j]) if winner is not None else None,
                            pair_iou=item['pair_iou'] if item else None,
                            suppressor_final_retained=winner in final_indices if winner is not None else None,
                            best_native_gt_iou=float(all_overlaps[:, j].max()),
                            raw_iou_qualifying_candidates=len(raw_iou),
                            raw_qualifying_candidates=len(raw), pre_nms_qualifying_candidates=len(eligible),
                            post_nms_qualifying_candidates=len(post), final_qualifying_candidates=len(final_eligible),
                            first_loss_stage_at_fusion_threshold=reason))
    lost_correct = [r for r in gt_rows if r['full_matched_at_original_threshold'] and
                    r['first_loss_stage_at_fusion_threshold'] == 'merge_nms_loss']
    confirmed_pairs = [r for r in lost_correct if r['suppressor_source'] == 'tile' and
                       r['suppressor_final_retained'] and r['suppressor_gt_iou'] < .5 and
                       r['suppressor_score'] > r['full_score'] and r['pair_iou'] > .5]
    result = dict(plan=PLAN, image_id=IMAGE, gt_count=len(gt), thresholds=thresholds,
                  findings=dict(baseline_correct_targets_lost_at_merge_nms=[r['gt_index'] for r in lost_correct],
                                confirmed_higher_score_lower_iou_tile_suppression=[r['gt_index'] for r in confirmed_pairs],
                                localization_gap_before_merge=[r['gt_index'] for r in gt_rows
                                                               if r['first_loss_stage_at_fusion_threshold'] == 'native_localization_gap']),
                  counts=dict(native_full=len(full_indices), native_tile=len(candidates) - len(full_indices),
                              edge_filtered=sum(p['edge_drop'] for p in candidates), pre_merge_nms=len(pool),
                              nms_suppressed=len(suppressed), post_merge_nms=len(keep),
                              native_cap_removed=max(0, len(keep) - 1000),
                              common_cap_removed=max(0, min(len(keep), 1000) - 300),
                              final_retained=len(final)),
                  metrics=metrics, gt_attribution=gt_rows, historical_comparison=historical,
                  checks=dict(synthetic=checks(), greedy_native_keep_indices_exact=True,
                              reconstructed_production_predictions_exact=True,
                              recorder_vs_untouched_production_exact=True, standalone_full_exact=True),
                  trace_identity=identity, detector_source=detector_source,
                  current_weights_verified=config.weights.is_file(), fresh_capture=fresh,
                  limitations=['Single selected validation image; no population-wide causal claim.',
                               'GT-wise qualifying candidates are independent geometry diagnostics; only full-detector matched targets count as lost full-image TPs.',
                               'Trace starts after native per-pass NMS; raw network candidates are not observed.',
                               'Reproducing historical final boxes does not recover their unrecorded native candidates.',
                               'NMS-disabled and full-only variants are post-hoc diagnostics, not tuned replacements.'])
    for filename, data in [('candidate_fates.csv', candidate_rows), ('suppression_pairs.csv', suppression_rows),
                           ('gt_attribution.csv', gt_rows), ('counterfactual_metrics.csv', metrics)]:
        write_csv(output / filename, data)
    write_json(output / 'summary.json', result)
    write_json(output / 'native_trace.json', trace)
    if fresh:
        import shutil
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output / 'native_trace.json', ARCHIVE / 'native_trace.json')
        write_json(ARCHIVE / 'artifact_identity.json', dict(native_trace_sha256=sha256(ARCHIVE / 'native_trace.json')))
        write_json(ARCHIVE / 'selection.json', dict(image_id=IMAGE, plan=PLAN))
    if figures:
        render(rgb, gt, pool, gt_rows, final, thresholds, output)
    print(f'{IMAGE} P2 attribution PASS: exact production reconstruction and exact greedy/native NMS indices.', flush=True)
    print('Candidate counts:', result['counts'], flush=True)
    for row in metrics:
        print(row['variant'], 'TP/FP/FN:', row['tp'], row['fp'], row['fn'], flush=True)
    return result


def notebook_tables(result):
    """Compact Markdown tables without adding a dataframe dependency."""
    def table(headers, rows):
        def text(value):
            return '' if value is None else f'{value:.3f}' if isinstance(value, float) else str(value)
        return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                         ['| ' + ' | '.join(text(v) for v in row) + ' |' for row in rows])
    metrics = table(['Diagnostic variant', 'TP', 'FP', 'FN'],
                    [[r['variant'].replace('_', ' '), r['tp'], r['fp'], r['fn']] for r in result['metrics']])
    pairs = table(['GT', 'Full box', 'Baseline TP?', 'Full score', 'Full GT IoU',
                   'Kept suppressor', 'Tile score', 'Tile GT IoU', 'Pair IoU'],
                  [[r['gt_index'], r['best_full_id'], r['full_matched_at_original_threshold'], r['full_score'],
                    r['full_gt_iou'], r['suppressor_id'], r['suppressor_score'], r['suppressor_gt_iou'], r['pair_iou']]
                   for r in result['gt_attribution']])
    return metrics, pairs


def render(rgb, gt, pool, rows, final, thresholds, output):
    """Export readable full-image comparison and four GT-specific traces."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    by_id = {p['candidate_id']: p for p in pool}

    def box(ax, bounds, color, label='', style='-', width=1.8):
        x1, y1, x2, y2 = bounds
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color,
                               linestyle=style, linewidth=width))
        if label:
            ax.text(x1, y1 - 2, label, color=color, fontsize=8,
                    bbox=dict(facecolor='white', alpha=.85, edgecolor='none', pad=1))

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.8), constrained_layout=True)
    for ax in axes:
        ax.imshow(rgb)
        for j, bounds in enumerate(gt, 1):
            box(ax, bounds, '#15803D', f'GT {j}')
        ax.axis('off')
    for p in pool:
        if p['source'] == 'full' and p['score'] >= thresholds['yolo_full']:
            box(axes[0], p['box'], '#2563EB', f"{p['candidate_id']} {p['score']:.3f}")
    for p in final:
        if p['score'] >= thresholds['yolo_fusion']:
            box(axes[1], p['box'], '#D97706', f"score {p['score']:.3f}")
    axes[0].set_title(f"YOLO11n + P2 | threshold {thresholds['yolo_full']:.3f}")
    axes[1].set_title(f"Production fusion | threshold {thresholds['yolo_fusion']:.3f}")
    fig.suptitle(f'{IMAGE}: same P2 weights and matching IoU 0.5 | green: supplied GT', fontsize=13)
    for suffix in ('png', 'svg'):
        fig.savefig(output / f'p2_full_vs_fusion.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 12), constrained_layout=True)
    for ax in axes.flat:
        ax.axis('off')
    for ax, row in zip(axes.flat, rows):
        bounds = gt[row['gt_index'] - 1]
        full = by_id[row['best_full_id']]
        winner = by_id.get(row['suppressor_id'])
        ax.imshow(rgb)
        box(ax, bounds, '#15803D', style='--', width=2.1)
        box(ax, full['box'], '#2563EB')
        if winner:
            box(ax, winner['box'], '#D97706', width=2.1)
        combined = np.asarray([bounds, full['box']] + ([winner['box']] if winner else []))
        pad = 12
        ax.set_xlim(max(0, combined[:, 0].min() - pad), min(rgb.shape[1], combined[:, 2].max() + pad))
        ax.set_ylim(min(rgb.shape[0], combined[:, 3].max() + pad), max(0, combined[:, 1].min() - pad))
        ax.axis('off')
        reason = row['first_loss_stage_at_fusion_threshold'].replace('_', ' ')
        status = 'full TP' if row['full_matched_at_original_threshold'] else 'unmatched in full'
        title = f"GT {row['gt_index']} ({status}): {reason}"
        detail = f"{row['best_full_id']}: score {row['full_score']:.3f}, GT IoU {row['full_gt_iou']:.3f}"
        if winner:
            detail += (f"\n{row['suppressor_id']}: score {row['suppressor_score']:.3f}, "
                       f"GT IoU {row['suppressor_gt_iou']:.3f}; pair IoU {row['pair_iou']:.3f}")
        ax.set_title(title + '\n' + detail, fontsize=10, pad=10)
    legend = [Line2D([0], [0], color=color, linestyle=style, label=label) for color, style, label in
              [('#15803D', '--', 'Supplied GT'), ('#2563EB', '-', 'Full-image TP / unmatched-GT representative'),
               ('#D97706', '-', 'Actual kept NMS suppressor')]]
    fig.legend(handles=legend, loc='outside lower center', ncol=3, fontsize=10)
    fig.suptitle(f'{IMAGE}: P2 candidate-to-suppressor trace | pair IoU > 0.5 triggers merge suppression', fontsize=13)
    for suffix in ('png', 'svg'):
        fig.savefig(output / f'p2_nms_attribution.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)
