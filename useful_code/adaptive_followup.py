"""Fixed-rule sensitivity, calibration bootstrap and Gaussian-blur follow-up.

Only development validation is used. Neither study retunes the primary gate or
its confidence thresholds. Clean-input routing under blur is diagnostic only.
"""
import math
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from common import CODE_DIR, read_json, write_json, write_csv, sha256
from detectors import YOLODetector, FusionDetector, read_rgb, runtime_info
import evaluation as e
import experiments
import adaptive_fusion as a

SIGMAS = (0., 1., 2., 3.)
LABELS = dict(a.LABELS, clean_route='Adaptive: clean-routing diagnostic')
COLORS = dict(a.COLORS, clean_route='#64748B')


def _freeze(path, plan):
    if path.is_file():
        assert read_json(path) == plan, 'Use a new output directory for a changed follow-up protocol.'
    else:
        write_json(path, plan)


def stability(context, adaptive, repeats=200, seed=20261107):
    """Source-group bootstrap of the 64 calibration images, not a new holdout."""
    rule, branches = adaptive['summary']['rule'], adaptive['predictions']
    primary, threshold = rule['cutoff'], rule['thresholds']['yolo_adaptive']
    cal = context['protocol']['cohorts']['calibration']
    compare = context['protocol']['cohorts']['comparison_excluding_svm_selection']
    position = a.CUTOFFS.index(primary)
    neighbors = list(a.CUTOFFS[max(0, position - 1):min(len(a.CUTOFFS), position + 2)])
    output = context['config'].output / 'adaptive_followup/stability'
    plan = dict(rule=rule, repeats=repeats, seed=seed, sensitivity_cutoffs=neighbors,
                bootstrap_candidates=list(a.CUTOFFS), sampling='Calibration source groups with replacement',
                confidence_thresholds_changed=False, primary_rule_reselected=False,
                test_evaluation=False)
    _freeze(output / 'plan.json', plan)
    counts = adaptive['counts']
    gt = {n: context['gt'][n] for n in compare}
    sensitivity = []
    for cutoff in neighbors:
        pred = a.select_predictions(branches, {n: counts[n] for n in compare}, cutoff)
        metric, _ = e.evaluate(gt, pred, threshold)
        sensitivity.append(dict(cutoff=cutoff, primary=cutoff == primary,
                                fusion_images=sum(counts[n] >= cutoff for n in compare), **metric))
    # Matching is image-local. Repeated sampled images repeat their matched
    # records and GT totals, equivalent to independent renamed image replicas.
    records = {m: {n: e.match_predictions({n: context['gt'][n]}, {n: branches[m][n]}) for n in cal}
               for m in ('yolo_full', 'yolo_fusion')}

    def bag_metric(bag, cutoff):
        pooled = [r for n in bag for r in records['yolo_fusion' if counts[n] >= cutoff else 'yolo_full'][n]]
        pooled.sort(key=lambda r: -r['score'])
        n_gt = sum(len(context['gt'][n]) for n in bag)
        return e.average_precision(pooled, n_gt), sum(counts[n] >= cutoff for n in bag)

    expected = next(r['ap50'] for r in adaptive['tables']['overall_metrics']
                    if r['cohort'] == 'calibration' and r['method'] == 'yolo_adaptive')
    assert math.isclose(bag_metric(sorted(cal), primary)[0], expected, rel_tol=0, abs_tol=1e-12)
    groups = {}
    for name in sorted(cal):
        groups.setdefault(context['canonical'][name]['source_group_id'], []).append(name)
    group_ids = sorted(groups)
    rng = np.random.default_rng(seed)
    trials = []
    while len(trials) < repeats:
        draw = rng.choice(group_ids, size=len(group_ids), replace=True).tolist()
        bag = [n for group in draw for n in groups[group]]
        if not any(context['gt'][n] for n in bag):
            continue
        candidates = [(cutoff, *bag_metric(bag, cutoff)) for cutoff in a.CUTOFFS]
        cutoff, ap, routed = max(candidates, key=lambda r: (r[1], -r[2], r[0]))
        trials.append(dict(replicate=len(trials) + 1, selected_cutoff=cutoff, selected_calibration_ap50=ap,
                           image_instances=len(bag), unique_groups=len(set(draw)), fusion_instances=routed))
        if len(trials) % 50 == 0:
            print(f'Calibration group bootstrap: {len(trials)}/{repeats}', flush=True)
    frequencies = [dict(cutoff=cutoff, selections=sum(r['selected_cutoff'] == cutoff for r in trials),
                        fraction=sum(r['selected_cutoff'] == cutoff for r in trials) / repeats)
                   for cutoff in a.CUTOFFS]
    summary = dict(primary_cutoff=primary, repeats=repeats, calibration_images=len(cal),
                   calibration_source_groups=len(groups), selection_frequency=frequencies,
                   sensitivity=sensitivity, rule_changed=False,
                   note='Conditional bootstrap selection frequencies, not probabilities of an optimal cutoff or independent generalization evidence. Nearby-cutoff results do not select a replacement rule.')
    write_csv(output / 'cutoff_sensitivity.csv', sensitivity)
    write_csv(output / 'bootstrap_replicates.csv', trials)
    write_csv(output / 'selection_frequency.csv', frequencies)
    write_json(output / 'summary.json', summary)
    return dict(summary=summary, output=output)


def blur(context, adaptive, fresh=False):
    """Evaluate fixed gates on unchanged labels; keep all retained scores for AP."""
    config, rule = context['config'], adaptive['summary']['rule']
    names = experiments.fixed_subset(context)
    output = config.output / 'adaptive_followup/blur'
    plan = dict(rule=rule, image_ids=names, sigmas=list(SIGMAS),
                image_sha256={n: context['canonical'][n]['image_sha256'] for n in names},
                blur_policy='GaussianBlur: ceil(3*sigma) radius, BORDER_REFLECT_101',
                primary_rule_reselected=False, confidence_thresholds_changed=False, test_evaluation=False)
    _freeze(output / 'plan.json', plan)
    predictions = {}
    if fresh:
        assert sha256(config.weights) == rule['identity']['weights_sha256']
        full = YOLODetector(config.weights, config.output / 'runtime')
        fusion = FusionDetector(backend=full)
        identity = dict(weights_sha256=sha256(config.weights), detector_sha256=sha256(CODE_DIR / 'detectors.py'),
                        versions=runtime_info()['versions'], blur_policy=plan['blur_policy'])
        calls, cache_hits = 0, 0
        with threadpool_limits(limits=1, user_api='blas'):
            for sigma in SIGMAS:
                predictions[sigma] = {m: {} for m in ('yolo_full', 'yolo_fusion')}
                for i, name in enumerate(names, 1):
                    path = output / 'cache' / f'{Path(name).stem}_sigma{sigma:g}.json'
                    key = dict(image_sha256=plan['image_sha256'][name], sigma=sigma, **identity)
                    if path.is_file():
                        saved = read_json(path)
                        assert saved['identity'] == key
                        cache_hits += 1
                    else:
                        rgb = experiments.blur_rgb(read_rgb(config.dataset / 'images/val' / name), sigma)
                        saved = dict(identity=key, predictions=dict(yolo_full=full.predict_rgb(rgb),
                                                                   yolo_fusion=fusion.predict_rgb(rgb)))
                        write_json(path, saved)
                        calls += 2
                    for method in predictions[sigma]:
                        predictions[sigma][method][name] = saved['predictions'][method]
                    if i % 12 == 0:
                        print(f'Fixed-gate blur sigma={sigma:g}: {i}/48', flush=True)
        files = {}
        for sigma, branches in predictions.items():
            for method, pred in branches.items():
                filename = f'{method}_sigma{sigma:g}.csv'
                e.save_predictions(output / filename, pred)
                files[filename] = sha256(output / filename)
        source = dict(plan=plan, file_sha256=files, generation=identity,
                      newly_executed_branch_calls=calls, cached_image_sigma_cases=cache_hits)
        write_json(output / 'source_identity.json', source)
    else:
        archive = CODE_DIR / 'predictions/p2_adaptive_blur'
        source = read_json(archive / 'source_identity.json')
        assert source['plan'] == plan, 'Saved blur branches do not match the fixed rule/data.'
        for sigma in SIGMAS:
            predictions[sigma] = {}
            for method in ('yolo_full', 'yolo_fusion'):
                filename = f'{method}_sigma{sigma:g}.csv'
                assert sha256(archive / filename) == source['file_sha256'][filename]
                predictions[sigma][method] = e.load_prediction_csv(archive / filename, names)
    clean_counts = {n: a.route_count(predictions[0.]['yolo_full'][n], rule['gate_score_threshold']) for n in names}
    gt = {n: context['gt'][n] for n in names}
    small = {(n, j) for n in names for j, area in enumerate(context['areas'][n])
             if e.size_group(area, context['protocol']['group_definitions']) == 'small'}
    rows, routes, routing = [], [], []
    for sigma in SIGMAS:
        branches = predictions[sigma]
        counts = {n: a.route_count(branches['yolo_full'][n], rule['gate_score_threshold']) for n in names}
        methods = dict(branches, yolo_adaptive=a.select_predictions(branches, counts, rule['cutoff']),
                       clean_route=a.select_predictions(branches, clean_counts, rule['cutoff']))
        for method, pred in methods.items():
            threshold = rule['thresholds']['yolo_adaptive' if method == 'clean_route' else method]
            metric, records = e.evaluate(gt, pred, threshold)
            hits = {(r['image_id'], r['matched_gt']) for r in records if r['tp'] and r['score'] >= threshold}
            rows.append(dict(method=method, sigma=sigma, **metric, small_gt=len(small), small_tp=len(small & hits),
                             small_recall=len(small & hits) / len(small), fp_per_image=metric['fp'] / len(names)))
            if sigma == 0 and method != 'clean_route':
                expected, _ = e.evaluate(gt, {n: adaptive['predictions'][method][n] for n in names}, threshold)
                assert all(metric[k] == expected[k] for k in ('tp', 'fp', 'fn'))
                assert math.isclose(metric['ap50'], expected['ap50'], rel_tol=0, abs_tol=1e-8)
        off = sum(clean_counts[n] >= rule['cutoff'] > counts[n] for n in names)
        on = sum(counts[n] >= rule['cutoff'] > clean_counts[n] for n in names)
        actual = next(r for r in rows if r['sigma'] == sigma and r['method'] == 'yolo_adaptive')
        counter = next(r for r in rows if r['sigma'] == sigma and r['method'] == 'clean_route')
        routed = sum(counts[n] >= rule['cutoff'] for n in names)
        routing.append(dict(sigma=sigma, fusion_images=routed, fusion_fraction=routed / len(names),
                            clean_fusion_images=sum(clean_counts[n] >= rule['cutoff'] for n in names),
                            turned_off=off, turned_on=on,
                            clean_route_minus_adaptive_ap50_pp=100 * (counter['ap50'] - actual['ap50']),
                            clean_route_minus_adaptive_tp=counter['tp'] - actual['tp']))
        routes.extend(dict(image_id=n, sigma=sigma, predicted_count=counts[n], clean_predicted_count=clean_counts[n],
                           use_fusion=counts[n] >= rule['cutoff'], clean_use_fusion=clean_counts[n] >= rule['cutoff'])
                      for n in names)
    for row in rows:
        clean = next(r for r in rows if r['sigma'] == 0 and r['method'] == row['method'])
        row['ap50_change_pp'] = 100 * (row['ap50'] - clean['ap50'])
        row['small_recall_change_pp'] = 100 * (row['small_recall'] - clean['small_recall'])
    summary = dict(primary_cutoff=rule['cutoff'], thresholds=rule['thresholds'], images=len(names),
                   metrics=rows, routing=routing, clean_reproduction_checks=3,
                   rule_changed=False, source=source,
                   notes=['Fixed 48-image count-stratified development subset; no test evaluation.',
                          'No gate or confidence threshold is tuned under blur.',
                          'Clean routing is a diagnostic intervention using clean-input decisions with the SAME blurred branch predictions.',
                          'Clean routing is unavailable from a blurred-only input, is not a deployment policy and is not a guaranteed upper bound.'])
    write_csv(output / 'robustness_metrics.csv', rows)
    write_csv(output / 'routing_summary.csv', routing)
    write_csv(output / 'routing_decisions.csv', routes)
    write_json(output / 'summary.json', summary)
    return dict(summary=summary, output=output)


def render_stability(result):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    summary, output = result['summary'], result['output']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')
    freq = summary['selection_frequency']
    bars = axes[0].bar(range(len(freq)), [r['fraction'] for r in freq],
                       color=['#8B5CF6' if r['cutoff'] == summary['primary_cutoff'] else '#94A3B8' for r in freq])
    axes[0].bar_label(bars, labels=[f"{r['selections']}/{summary['repeats']}" for r in freq], padding=4)
    axes[0].set(xticks=range(len(freq)), xticklabels=[str(r['cutoff']) for r in freq], ylim=(0, 1.1),
                xlabel='Count cutoff (0=always fuse, 301=full only)', title='Calibration source-group bootstrap selection frequency')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    rows = summary['sensitivity']
    bars = axes[1].bar([str(r['cutoff']) for r in rows], [r['ap50'] for r in rows],
                       color=['#8B5CF6' if r['primary'] else '#94A3B8' for r in rows])
    axes[1].bar_label(bars, labels=[f"{r['ap50']:.2%}" for r in rows], padding=4)
    axes[1].set(ylim=(0, 1.08), xlabel='Fixed count cutoff', title='203-image sensitivity: confidence threshold fixed')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle('Exploratory gate stability | primary rule unchanged | bootstrap is conditional on calibration data')
    return _save(fig, output, 'gate_stability')


def render_blur(result):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    summary, output = result['summary'], result['output']
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout='constrained')
    for method, label in LABELS.items():
        rows = [r for r in summary['metrics'] if r['method'] == method]
        for ax, metric, title in ((axes[0, 0], 'ap50', 'AP50'), (axes[0, 1], 'small_recall', 'Small-target Recall')):
            ax.plot(SIGMAS, [r[metric] for r in rows], marker='o', color=COLORS[method],
                    linestyle='--' if method == 'clean_route' else '-', label=label)
            ax.set(ylim=(0, 1.05), xlabel='Gaussian sigma (pixels)', xticks=SIGMAS, title=title)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(fontsize=8)
    rows = summary['routing']
    axes[1, 0].plot(SIGMAS, [r['fusion_fraction'] for r in rows], marker='o', color='#8B5CF6', label='Blurred-input routing')
    axes[1, 0].axhline(rows[0]['clean_fusion_images'] / summary['images'], color='#64748B', linestyle='--', label='Clean-input routing')
    for row in rows:
        axes[1, 0].annotate(f"{row['fusion_images']}/{summary['images']}", (row['sigma'], row['fusion_fraction']),
                            xytext=(0, 8), textcoords='offset points', ha='center')
    axes[1, 0].set(ylim=(-.03, .5), xlabel='Gaussian sigma (pixels)', xticks=SIGMAS, title='Fusion trigger fraction')
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].plot(SIGMAS, [r['clean_route_minus_adaptive_ap50_pp'] for r in rows], marker='o', color='#64748B')
    axes[1, 1].axhline(0, color='#111827', linewidth=.8)
    axes[1, 1].set(xlabel='Gaussian sigma (pixels)', xticks=SIGMAS, ylabel='AP50 difference (percentage points)',
                   title='Clean-route diagnostic minus adaptive: same blurred branches')
    fig.suptitle('Fixed-rule blur experiment | 48 development images | no threshold retuning | clean route is diagnostic only')
    return _save(fig, output, 'adaptive_blur')


def _save(fig, output, stem):
    import matplotlib.pyplot as plt
    for extension in ('png', 'svg'):
        fig.savefig(output / (stem + '.' + extension), dpi=160, facecolor='white')
    plt.close(fig)
    return output / (stem + '.png')


def stability_markdown(result):
    s = result['summary']
    lines = ['**Calibration group-bootstrap selection frequency**', '',
             '| Selected cutoff | Replicates | Frequency |', '|---|---:|---:|']
    for row in s['selection_frequency']:
        if row['selections']:
            label = '301 (full only)' if row['cutoff'] == 301 else str(row['cutoff'])
            lines.append(f"| {label} | {row['selections']}/{s['repeats']} | {row['fraction']:.1%} |")
    lines += ['', '**Nearby-cutoff sensitivity: primary rule and confidence threshold unchanged**', '',
              '| Cutoff | AP50 | Fusion images | TP | FP |', '|---|---:|---:|---:|---:|']
    for row in s['sensitivity']:
        label = f"{row['cutoff']} (primary)" if row['primary'] else str(row['cutoff'])
        lines.append(f"| {label} | {row['ap50']:.2%} | {row['fusion_images']}/{row['image_count']} | {row['tp']} | {row['fp']} |")
    return chr(10).join(lines)


def blur_markdown(result):
    s = result['summary']
    index = {(r['sigma'], r['method']): r for r in s['metrics']}
    lines = ['| Sigma | Full AP50 | Always-fusion AP50 | Adaptive AP50 | Adaptive small Recall | Fusion images |',
             '|---|---:|---:|---:|---:|---:|']
    for route in s['routing']:
        sigma = route['sigma']
        full, fused, adaptive = [index[sigma, m] for m in ('yolo_full', 'yolo_fusion', 'yolo_adaptive')]
        lines.append(f"| {sigma:g} | {full['ap50']:.2%} | {fused['ap50']:.2%} | {adaptive['ap50']:.2%} | "
                     f"{adaptive['small_recall']:.2%} | {route['fusion_images']}/{s['images']} |")
    return chr(10).join(lines)
