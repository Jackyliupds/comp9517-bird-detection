"""Post-hoc strong-blur cases from verified, fixed-rule Workflow I predictions.

No model inference or parameter tuning. Categories describe retained boxes,
not raw proposals, internal features, or unrecorded NMS decisions.
"""
import json
from pathlib import Path

import numpy as np

from common import CODE_DIR, read_json, sha256, write_csv, write_json
from detectors import overlap_matrices, read_rgb
import adaptive_fusion as a
import evaluation as e
import experiments

METHODS = ('yolo_full', 'yolo_fusion', 'yolo_adaptive', 'clean_route')
LABELS = dict(a.LABELS, clean_route='Clean-routing diagnostic')
CATEGORIES = ('no_retained_overlap', 'retained_localization_gap',
              'qualifying_box_below_threshold', 'matching_competition')
PLAN = dict(sigmas=[0., 3.], split='val', image_count=48, matching_iou=.5, max_det=300,
            thresholds='Frozen Workflow H thresholds, unchanged from Workflow I',
            source='Verified Workflow I numerical branch predictions; no new inference',
            selection=[
                'Small-target collapse: largest full-image small-TP loss, then total TP loss, then image ID',
                'Changed routing with TP benefit: positive clean-route TP gain, largest gain then least extra FP; exclude prior case',
                'Changed routing with AP harm: negative clean-route minus adaptive AP, largest AP loss then FP increase; exclude prior cases'],
            routing_counterfactual='Same blurred branch predictions and adaptive output threshold; change only the routing decision',
            zoom='Fixed 160-pixel ROI centered on the densest cluster of lost full-image targets (all GT if none lost); shared across conditions/methods',
            interpretation='Selected extremes for explanation, not prevalence estimates or independent confirmation',
            test_evaluation=False, parameter_selection=False)


def _load(config):
    archive = CODE_DIR / 'predictions/p2_adaptive_blur'
    source = read_json(archive / 'source_identity.json')
    plan, rule = source['plan'], source['plan']['rule']
    assert rule == read_json(config.output / 'adaptive_fusion/frozen_rule.json')
    context = e.validation_context(config)
    names = experiments.fixed_subset(context)
    assert names == plan['image_ids'] and len(names) == 48
    assert context['protocol']['manifest_sha256'] == rule['identity']['dataset_manifest_sha256']
    assert context['protocol']['validation_labels_sha256'] == rule['identity']['validation_labels_sha256']
    assert all(context['canonical'][n]['image_sha256'] == plan['image_sha256'][n] for n in names)
    # These archived branches are the input to this model-free analysis. Keep
    # their original producer hash separate from today's detector source hash.
    recorded_detector = source['generation']['detector_sha256']
    declared = read_json(config.configs / 'model_identity.json')['model_sha256']['yolo']
    assert declared == rule['identity']['weights_sha256'] == source['generation']['weights_sha256']
    branches = {}
    hashes = {}
    for sigma in PLAN['sigmas']:
        branches[sigma] = {}
        for method in METHODS[:2]:
            filename = f'{method}_sigma{sigma:g}.csv'
            hashes[filename] = sha256(archive / filename)
            assert hashes[filename] == source['file_sha256'][filename]
            branches[sigma][method] = e.load_prediction_csv(archive / filename, names)
    clean_counts = {n: a.route_count(branches[0.]['yolo_full'][n], rule['gate_score_threshold']) for n in names}
    predictions, routing = {}, []
    for sigma, values in branches.items():
        counts = {n: a.route_count(values['yolo_full'][n], rule['gate_score_threshold']) for n in names}
        predictions[sigma] = dict(values, yolo_adaptive=a.select_predictions(values, counts, rule['cutoff']),
                                  clean_route=a.select_predictions(values, clean_counts, rule['cutoff']))
        routing.extend(dict(image_id=n, sigma=sigma, predicted_count=counts[n], clean_count=clean_counts[n],
                            use_fusion=counts[n] >= rule['cutoff'], clean_use_fusion=clean_counts[n] >= rule['cutoff'])
                       for n in names)
    identity = dict(source_metadata_sha256=sha256(archive / 'source_identity.json'), branch_sha256=hashes,
                    rule_sha256=sha256(config.output / 'adaptive_fusion/frozen_rule.json'),
                    declared_weights_sha256=declared, models_loaded=False, rule=rule,
                    recorded_detector_sha256=recorded_detector,
                    current_detector_sha256=sha256(CODE_DIR / 'detectors.py'),
                    blur_policy=plan['blur_policy'])
    return context, names, predictions, routing, identity


def _diagnose(gt, predictions, threshold):
    metrics, records = e.evaluate({'image': gt}, {'image': predictions}, threshold)
    ranked = sorted(predictions, key=lambda p: -p['score'])[:300]
    assert len(ranked) == len(records)
    hits = {r['matched_gt'] for r in records if r['tp'] and r['score'] >= threshold}
    matrix = overlap_matrices([p['box'] for p in ranked], gt)
    diagnostics = []
    for j in range(len(gt)):
        values = matrix[:, j]
        best = int(values.argmax()) if len(values) else None
        best_iou = float(values[best]) if best is not None else 0.
        qualifying = [p['score'] for p, iou in zip(ranked, values) if iou >= .5]
        reason = ('matched' if j in hits else 'no_retained_overlap' if best_iou < .1 else
                  'retained_localization_gap' if best_iou < .5 else
                  'qualifying_box_below_threshold' if max(qualifying) < threshold else 'matching_competition')
        diagnostics.append(dict(matched=j in hits, category=reason, best_retained_iou=best_iou,
                                best_iou_candidate_score=ranked[best]['score'] if best is not None else None,
                                highest_score_iou_ge_0_5=max(qualifying) if qualifying else None))
    assert len(hits) == metrics['tp']
    return metrics, diagnostics, records


def _roi(gt, clean, blurred):
    lost = [j for j in range(len(gt)) if clean[j]['matched'] and not blurred[j]['matched']]
    selected = lost or list(range(len(gt)))
    centers = np.asarray([[(gt[j][0] + gt[j][2]) / 2, (gt[j][1] + gt[j][3]) / 2] for j in selected])
    proposals = []
    for j, (cx, cy) in enumerate(centers):
        x, y = int(np.clip(round(cx - 80), 0, 352)), int(np.clip(round(cy - 80), 0, 352))
        count = int(((centers[:, 0] >= x) & (centers[:, 0] <= x + 160) &
                     (centers[:, 1] >= y) & (centers[:, 1] <= y + 160)).sum())
        proposals.append((-count, j, [x, y, x + 160, y + 160]))
    return min(proposals)[2] if proposals else [0, 0, 512, 512]


def run(config, figures=True):
    context, names, predictions, routing, identity = _load(config)
    output = config.output / 'strong_blur_cases'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'selection_plan.json').is_file():
        assert read_json(output / 'selection_plan.json') == PLAN
    else:
        write_json(output / 'selection_plan.json', PLAN)
    gt = {n: context['gt'][n] for n in names}
    small = {(n, j) for n in names for j, area in enumerate(context['areas'][n])
             if e.size_group(area, context['protocol']['group_definitions']) == 'small'}
    assert len(names) == 48 and sum(map(len, gt.values())) == 586
    thresholds = dict(identity['rule']['thresholds'], clean_route=identity['rule']['thresholds']['yolo_adaptive'])
    reference = read_json(config.output / 'adaptive_followup/blur/summary.json')
    reference_index = {(r['sigma'], r['method']): r for r in reference['metrics']}
    aggregate, image_rows, per_gt = [], [], []
    image_index, gt_index = {}, {}
    for sigma in PLAN['sigmas']:
        for method in METHODS:
            metric, records = e.evaluate(gt, predictions[sigma][method], thresholds[method])
            hits = {(r['image_id'], r['matched_gt']) for r in records if r['tp'] and r['score'] >= thresholds[method]}
            actual = dict(sigma=sigma, method=method, **metric, small_gt=len(small), small_tp=len(small & hits),
                          small_recall=len(small & hits) / len(small))
            expected = reference_index[sigma, method]
            assert all(actual[k] == expected[k] for k in ('tp', 'fp', 'fn', 'small_tp', 'small_gt'))
            assert abs(actual['ap50'] - expected['ap50']) < 1e-12
            aggregate.append(actual)
            for name in names:
                metric, diagnostics, _ = _diagnose(gt[name], predictions[sigma][method][name], thresholds[method])
                small_gt = {j for n, j in small if n == name}
                metric.update(sigma=sigma, method=method, image_id=name, small_gt=len(small_gt),
                              small_tp=sum(diagnostics[j]['matched'] for j in small_gt))
                image_rows.append(metric)
                image_index[sigma, method, name] = metric
                gt_index[sigma, method, name] = diagnostics
            selected_images = [image_index[sigma, method, n] for n in names]
            assert all(sum(r[k] for r in selected_images) == actual[k] for k in ('tp', 'fp', 'fn', 'small_tp'))
    breakdown = []
    for method in METHODS:
        rows = []
        for name in names:
            clean, blurred = [gt_index[sigma, method, name] for sigma in PLAN['sigmas']]
            for j, (left, right) in enumerate(zip(clean, blurred)):
                lost, gained = left['matched'] and not right['matched'], right['matched'] and not left['matched']
                row = dict(method=method, image_id=name, gt_index=j + 1, small=(name, j) in small,
                           clean_matched=left['matched'], blur_matched=right['matched'], lost_tp=lost, gained_tp=gained,
                           blur_category=right['category'], clean_best_retained_iou=left['best_retained_iou'],
                           blur_best_retained_iou=right['best_retained_iou'],
                           blur_best_iou_candidate_score=right['best_iou_candidate_score'],
                           blur_highest_score_iou_ge_0_5=right['highest_score_iou_ge_0_5'])
                rows.append(row)
        per_gt.extend(rows)
        clean, blurred = [next(r for r in aggregate if r['sigma'] == sigma and r['method'] == method)
                          for sigma in PLAN['sigmas']]
        lost, gained = sum(r['lost_tp'] for r in rows), sum(r['gained_tp'] for r in rows)
        assert clean['tp'] - lost + gained == blurred['tp']
        assert clean['small_tp'] - sum(r['lost_tp'] and r['small'] for r in rows) + sum(
            r['gained_tp'] and r['small'] for r in rows) == blurred['small_tp']
        for category in CATEGORIES:
            selected = [r for r in rows if r['lost_tp'] and r['blur_category'] == category]
            breakdown.append(dict(method=method, category=category, lost_tp=len(selected),
                                  lost_small_tp=sum(r['small'] for r in selected),
                                  total_lost_tp=lost, total_gained_tp=gained))
        assert sum(r['lost_tp'] for r in breakdown if r['method'] == method) == lost
    route_index = {(r['sigma'], r['image_id']): r for r in routing}
    route_effects = []
    for name in names:
        r = route_index[3., name]
        if r['clean_use_fusion'] != r['use_fusion']:
            actual, counter = [image_index[3., m, name] for m in ('yolo_adaptive', 'clean_route')]
            route_effects.append(dict(image_id=name, clean_count=r['clean_count'], blur_count=r['predicted_count'],
                                     clean_use_fusion=r['clean_use_fusion'], blur_use_fusion=r['use_fusion'],
                                     delta_tp=counter['tp'] - actual['tp'], delta_fp=counter['fp'] - actual['fp'],
                                     delta_ap50_pp=100 * (counter['ap50'] - actual['ap50']) if actual['gt_count'] else None,
                                     adaptive_tp=actual['tp'], clean_route_tp=counter['tp'],
                                     adaptive_fp=actual['fp'], clean_route_fp=counter['fp']))
    effect_index = {r['image_id']: r for r in route_effects}
    actual, counter = [next(r for r in aggregate if r['sigma'] == 3. and r['method'] == m)
                       for m in ('yolo_adaptive', 'clean_route')]
    assert sum(r['delta_tp'] for r in route_effects) == counter['tp'] - actual['tp']
    assert sum(r['delta_fp'] for r in route_effects) == counter['fp'] - actual['fp']
    cases, rankings, used = [], [], set()

    def select(role, eligible, key):
        ranked = sorted([n for n in names if eligible(n)], key=lambda n: (*key(n), n))
        available = [n for n in ranked if n not in used]
        if not available:
            return
        chosen = available[0]
        for rank, name in enumerate(ranked, 1):
            rankings.append(dict(case=role, image_id=name, rank=rank, ranking_values=json.dumps(key(name)),
                                 excluded_as_prior_case=name in used, selected=name == chosen))
        used.add(chosen)
        clean, strong = [image_index[s, 'yolo_full', chosen] for s in PLAN['sigmas']]
        cases.append(dict(case=role, image_id=chosen, gt_count=clean['gt_count'], small_gt=clean['small_gt'],
                          clean_full_tp=clean['tp'], blur_full_tp=strong['tp'],
                          clean_full_small_tp=clean['small_tp'], blur_full_small_tp=strong['small_tp'],
                          clean_count=route_index[3., chosen]['clean_count'],
                          blur_count=route_index[3., chosen]['predicted_count'],
                          route_changed=chosen in effect_index, route_effect=effect_index.get(chosen),
                          roi=_roi(gt[chosen], gt_index[0., 'yolo_full', chosen], gt_index[3., 'yolo_full', chosen]),
                          eligible_candidates=len(ranked)))

    def loss(n, field):
        return image_index[0., 'yolo_full', n][field] - image_index[3., 'yolo_full', n][field]

    select('small_target_collapse', lambda n: loss(n, 'small_tp') > 0,
           lambda n: (-loss(n, 'small_tp'), -loss(n, 'tp')))
    select('routing_change_tp_benefit', lambda n: n in effect_index and effect_index[n]['delta_tp'] > 0,
           lambda n: (-effect_index[n]['delta_tp'], effect_index[n]['delta_fp']))
    select('routing_change_ap_harm', lambda n: n in effect_index and effect_index[n]['delta_ap50_pp'] is not None
           and effect_index[n]['delta_ap50_pp'] < 0,
           lambda n: (effect_index[n]['delta_ap50_pp'], -effect_index[n]['delta_fp']))
    case_metrics = [dict(case=c['case'], **image_index[sigma, method, c['image_id']])
                    for c in cases for sigma in PLAN['sigmas'] for method in METHODS]
    case_losses = [dict(case=c['case'], image_id=c['image_id'], method=method, category=category,
                        lost_tp=sum(r['lost_tp'] and r['blur_category'] == category for r in per_gt
                                    if r['image_id'] == c['image_id'] and r['method'] == method))
                   for c in cases for method in METHODS for category in CATEGORIES]
    summary = dict(plan=PLAN, identity=identity, image_count=len(names), gt_count=sum(map(len, gt.values())), small_gt=len(small),
                   thresholds=thresholds, aggregate_metrics=aggregate, lost_tp_categories=breakdown,
                   cases=cases, selected_case_loss_categories=case_losses, routing_change_effects=route_effects,
                   clean_route_minus_adaptive=dict(tp=counter['tp'] - actual['tp'], fp=counter['fp'] - actual['fp'],
                       ap50_pp=100 * (counter['ap50'] - actual['ap50'])),
                   checks=dict(workflow_i_endpoint_rows_reproduced=8, per_image_counts_reconciled=True,
                               per_gt_losses_and_gains_reconciled=True, routing_effect_counts_reconciled=True),
                   notes=['Categories concern retained post-NMS/exported predictions; raw proposal loss and NMS causes are not observed.',
                          'Best-IoU boxes across clean and blurred inputs are target-associated observations, not tracked proposal identities.',
                          'Clean routing is diagnostic only; it uses the same blurred predictions and adaptive threshold.',
                          'Per-image AP differences do not add up to the global AP difference.',
                          'Case selection is post-hoc and uses GT for explanation only; no detector/gate parameter changes.'])
    for filename, values in [('endpoint_metrics.csv', aggregate), ('per_image_metrics.csv', image_rows),
                              ('per_gt_changes.csv', per_gt), ('lost_tp_categories.csv', breakdown),
                              ('routing_change_effects.csv', route_effects), ('case_rankings.csv', rankings),
                              ('selected_case_metrics.csv', case_metrics), ('selected_case_loss_categories.csv', case_losses)]:
        write_csv(output / filename, values)
    write_json(output / 'selected_cases.json', cases)
    write_json(output / 'summary.json', summary)
    if figures:
        render_summary(summary, output)
        for case in cases:
            render_case(config, case, predictions, context, image_index, gt_index, route_index, output)
    print('Strong-blur cases PASS: eight Workflow I endpoint rows, per-image/GT counts, and all routing-change effects reconcile.', flush=True)
    for case in cases:
        print(case, flush=True)
    return dict(summary=summary, output=output)


def markdown_tables(result):
    s = result['summary']
    lines = ['**Lost clean-input true positives: retained-output categories at sigma 3**', '',
             '| Method | No overlap >=0.1 | IoU 0.1 to <0.5 | IoU >=0.5 but below threshold | Matching competition |',
             '|---|---:|---:|---:|---:|']
    for method in METHODS[:3]:
        counts = {r['category']: r['lost_tp'] for r in s['lost_tp_categories'] if r['method'] == method}
        lines.append('| ' + ' | '.join([LABELS[method]] + [str(counts[c]) for c in CATEGORIES]) + ' |')
    lines += ['', 'These are lost clean-input matches, not net TP changes. Blurred inputs can gain other matches:']
    for method in METHODS[:3]:
        r = next(r for r in s['lost_tp_categories'] if r['method'] == method)
        clean, blurred = [next(v['tp'] for v in s['aggregate_metrics'] if v['method'] == method and v['sigma'] == sigma)
                          for sigma in PLAN['sigmas']]
        lines.append(f"- {LABELS[method]}: {clean} - {r['total_lost_tp']} + {r['total_gained_tp']} = {blurred} TP.")
    lines += ['', 'A qualifying retained box below threshold is an observed score failure at the fixed operating point; '
              'this does not establish why its score changed, or that lowering the threshold would improve AP.']
    first = '\n'.join(lines)
    lines = ['**Selected cases: fixed rules, shared images and frozen thresholds**', '',
             '| Case | Image | Full TP clean to blur | Full small TP clean to blur | Gate count clean to blur |',
             '|---|---|---:|---:|---:|']
    for c in s['cases']:
        lines.append(f"| {c['case'].replace('_', ' ')} | {Path(c['image_id']).stem} | "
                     f"{c['clean_full_tp']} to {c['blur_full_tp']} | "
                     f"{c['clean_full_small_tp']} to {c['blur_full_small_tp']} | {c['clean_count']} to {c['blur_count']} |")
    lines += ['', '**Routing-only diagnostic at sigma 3: clean routing minus actual adaptive routing**', '',
              '| Image | Delta TP | Delta FP | Single-image AP50 change (pp) |', '|---|---:|---:|---:|']
    for c in s['cases']:
        r = c['route_effect']
        if r:
            lines.append(f"| {Path(c['image_id']).stem} | {r['delta_tp']:+d} | {r['delta_fp']:+d} | {r['delta_ap50_pp']:+.2f} |")
    r = s['clean_route_minus_adaptive']
    lines += ['', f"Across all 48 images, the routing-only diagnostic changes TP by {r['tp']:+d}, "
              f"FP by {r['fp']:+d}, and pooled AP50 by {r['ap50_pp']:+.2f} pp. "
              'Single-image AP differences are not additive. Clean routing is diagnostic only.']
    return first, '\n'.join(lines)


def render_summary(summary, output):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), layout='constrained')
    colors = ['#94A3B8', '#D97706', '#7C3AED', '#DC2626']
    labels = ['No retained overlap >=0.1', 'Retained IoU 0.1 to <0.5',
              'Qualifying box below threshold', 'Matching competition']
    bottom = np.zeros(3, dtype=int)
    for category, color, label in zip(CATEGORIES, colors, labels):
        values = np.array([next(r['lost_tp'] for r in summary['lost_tp_categories']
                               if r['method'] == m and r['category'] == category) for m in METHODS[:3]])
        bars = axes[0].bar(range(3), values, bottom=bottom, color=color, label=label)
        axes[0].bar_label(bars, labels=[str(v) if v >= 15 else '' for v in values], label_type='center', fontsize=9)
        bottom += values
    for x, value in enumerate(bottom):
        axes[0].text(x, value + 4, str(value), ha='center', fontsize=10)
    axes[0].set(xticks=range(3), xticklabels=['Full image', 'Always fusion', 'Adaptive'],
                ylabel='Clean TPs that become FN', title='Strong blur: observed lost-TP categories', ylim=(0, max(bottom) * 1.28))
    axes[0].legend(fontsize=8, loc='upper left')
    rows = summary['routing_change_effects']
    x = np.arange(len(rows))
    for offset, key, color, label in [(-.19, 'delta_tp', '#2563EB', 'Delta TP'), (.19, 'delta_fp', '#D97706', 'Delta FP')]:
        bars = axes[1].bar(x + offset, [r[key] for r in rows], width=.36, color=color, label=label)
        axes[1].bar_label(bars, labels=[f"{r[key]:+d}" for r in rows], padding=3, fontsize=9)
    axes[1].axhline(0, color='#111827', linewidth=.8)
    axes[1].set(xticks=x, xticklabels=[Path(r['image_id']).stem.rsplit('_', 1)[1] for r in rows],
                xlabel='Image ID: changed clean/blur routing', ylabel='Clean routing minus actual routing',
                title='Same blurred predictions and output threshold: routing only')
    values = [r[k] for r in rows for k in ('delta_tp', 'delta_fp')]
    axes[1].set_ylim(min(-1, min(values, default=0) - 1.5), max(values, default=0) + 2)
    axes[1].legend(fontsize=9)
    fig.suptitle('YOLO11n + P2 | 48 validation images | clean versus Gaussian sigma 3 | post-hoc, no retuning')
    for suffix in ('png', 'svg'):
        fig.savefig(output / f'strong_blur_failure_summary.{suffix}', dpi=150, facecolor='white')
    plt.close(fig)


def render_case(config, case, predictions, context, image_index, gt_index, route_index, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    name = case['image_id']
    rgb = read_rgb(config.dataset / 'images/val' / name)
    images = {s: experiments.blur_rgb(rgb, s) for s in PLAN['sigmas']}
    rule = read_json(config.output / 'adaptive_fusion/frozen_rule.json')
    gt = context['gt'][name]
    for zoom in (False, True):
        bounds = case['roi'] if zoom else [0, 0, 512, 512]
        fig, axes = plt.subplots(2, 4, figsize=(16, 8.6), layout='constrained')
        for row, sigma in enumerate(PLAN['sigmas']):
            for col, method in enumerate(METHODS):
                ax = axes[row, col]
                ax.imshow(images[sigma], interpolation='nearest')
                diagnostics = gt_index[sigma, method, name]
                pred = predictions[sigma][method][name]
                threshold = rule['thresholds']['yolo_adaptive' if method == 'clean_route' else method]
                _, records = e.evaluate({name: gt}, {name: pred}, threshold)
                for j, box in enumerate(gt):
                    x1, y1, x2, y2 = box
                    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linestyle='--',
                                           edgecolor='#15803D' if diagnostics[j]['matched'] else '#DC2626', linewidth=.85))
                for p, record in zip(sorted(pred, key=lambda p: -p['score']), records):
                    if p['score'] < threshold:
                        continue
                    x1, y1, x2, y2 = p['box']
                    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                           edgecolor='#2563EB' if record['tp'] else '#D97706', linewidth=1.05))
                ax.set(xlim=(bounds[0], bounds[2]), ylim=(bounds[3], bounds[1]))
                ax.axis('off')
                label = LABELS[method]
                if method in ('yolo_adaptive', 'clean_route'):
                    route = route_index[sigma, name]
                    active = route['clean_use_fusion'] if method == 'clean_route' else route['use_fusion']
                    label += ' -> ' + ('fusion' if active else 'full')
                m = image_index[sigma, method, name]
                condition = 'Clean' if sigma == 0 else 'Sigma 3'
                ax.set_title(f"{condition}: {label}\ntau={threshold:.3f}; image TP/FP/FN: {m['tp']}/{m['fp']}/{m['fn']}", fontsize=10)
        region = f"Shared ROI {tuple(bounds)}" if zoom else 'Full image'
        fig.suptitle(f"{Path(name).stem}: {case['case'].replace('_', ' ')} | {region}\n"
                     f"GT {case['gt_count']} (small {case['small_gt']}); gate count {case['clean_count']} -> {case['blur_count']}; cutoff {rule['cutoff']}",
                     fontsize=13)
        legend = [Line2D([0], [0], color=c, linestyle=s, label=l) for c, s, l in
                  [('#15803D', '--', 'Matched GT'), ('#DC2626', '--', 'Missed GT'),
                   ('#2563EB', '-', 'TP prediction'), ('#D97706', '-', 'FP prediction')]]
        fig.legend(handles=legend, loc='outside lower center', ncol=4, fontsize=10)
        stem = f"{Path(name).stem}_{'zoom' if zoom else 'comparison'}"
        for suffix in ('png', 'svg'):
            fig.savefig(output / f'{stem}.{suffix}', dpi=140, facecolor='white', bbox_inches='tight')
        plt.close(fig)
