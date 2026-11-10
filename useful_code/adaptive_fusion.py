"""Exploratory density-gated fusion: calibrate on validation, never on test.

The hypothesis was motivated by already-observed test results. The 203-image
comparison excludes gate calibration groups, but remains development validation:
the underlying YOLO checkpoint had already used validation during training.
"""
import math
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from common import CODE_DIR, read_csv, read_json, write_csv, write_json, sha256
from detectors import YOLODetector, FusionDetector, read_rgb, runtime_info
import evaluation as e
import experiments

CUTOFFS = (0, 4, 8, 12, 16, 24, 32, 301)
LABELS = dict(yolo_full='YOLO11n + P2', yolo_fusion='P2 + always-on slices',
              yolo_adaptive='P2 + adaptive slices')
COLORS = dict(yolo_full='#2563EB', yolo_fusion='#0F8A75', yolo_adaptive='#8B5CF6')


def route_count(full_predictions, score_threshold):
    """Inference-only signal: no GT count or annotation is accepted here."""
    return sum(p['score'] >= score_threshold for p in full_predictions)


def select_predictions(branches, counts, cutoff):
    return {name: branches['yolo_fusion' if count >= cutoff else 'yolo_full'][name]
            for name, count in counts.items()}


class DensityGatedDetector:
    """Runnable prototype; selected images pay for a repeated full-image pass.

    Reusing the original FusionDetector keeps its native 1000-box passes intact.
    This first implementation deliberately times that repeated pass rather than
    claiming an unimplemented full-pass sharing optimization.
    """
    def __init__(self, weights, runtime_dir, cutoff, score_threshold, backend=None):
        self.full = backend or YOLODetector(weights, runtime_dir)
        self.fusion = FusionDetector(backend=self.full)
        self.cutoff, self.score_threshold = int(cutoff), float(score_threshold)

    def predict_rgb(self, rgb):
        if self.cutoff == 0:
            self.used_fusion, self.count = True, None
            return self.fusion.predict_rgb(rgb)
        full = self.full.predict_rgb(rgb)
        self.count = route_count(full, self.score_threshold)
        self.used_fusion = self.count >= self.cutoff
        return self.fusion.predict_rgb(rgb) if self.used_fusion else full

    def predict_file(self, path):
        return self.predict_rgb(read_rgb(path))


def _source_identity(context):
    config = context['config']
    return dict(weights_sha256=experiments.model_identity(config)['yolo'],
                dataset_manifest_sha256=context['protocol']['manifest_sha256'],
                validation_labels_sha256=context['protocol']['validation_labels_sha256'],
                image_sha256={n: r['image_sha256'] for n, r in context['canonical'].items()},
                native_settings=FusionDetector.fusion_settings, common_max_det=300)


def run(context, fresh=False, branches=None):
    """Use fresh same-version branches or their verified packaged numerical exports."""
    config = context['config']
    output = config.output / 'adaptive_fusion'
    names = context['protocol']['cohorts']['validation_all']
    cal = context['protocol']['cohorts']['calibration']
    compare = context['protocol']['cohorts']['comparison_excluding_svm_selection']
    assert set(cal).isdisjoint(compare)
    score_threshold = context['thresholds']['yolo_full']
    plan = dict(candidate_count_cutoffs=list(CUTOFFS), gate_score_threshold=score_threshold,
                selection='Maximum AP50 on the existing 64 calibration images; ties prefer fewer fusion calls, then larger cutoff',
                operating_threshold='Per-method maximum F1 on the same calibration images',
                calibration=cal, comparison=compare, test_evaluation=False,
                hypothesis_note='Exploratory follow-up motivated by already-observed test density results; no claim of independent confirmation.')
    plan_path = output / 'selection_plan.json'
    if plan_path.exists():
        assert read_json(plan_path) == plan, 'Use a new output directory for a changed experiment plan.'
    else:
        write_json(plan_path, plan)
    identity = _source_identity(context)
    saved_source_meta = None
    if branches is None and fresh:
        branches = experiments.generate_predictions(config, 'val', names, methods=('yolo_full', 'yolo_fusion'))
    if branches is None:
        archive = CODE_DIR / 'predictions/p2_adaptive_validation'
        meta = read_json(archive / 'source_identity.json')
        saved_source_meta = meta
        assert meta['identity'] == identity, 'Adaptive branch exports do not match the current data/model.'
        branches = {}
        for method in ('yolo_full', 'yolo_fusion'):
            path = archive / (method + '_source.csv')
            assert sha256(path) == meta['prediction_sha256'][path.name]
            branches[method] = e.load_prediction_csv(path, names)
        source_note = 'Verified current-version saved branch predictions; metrics recomputed'
    else:
        assert set(branches) == {'yolo_full', 'yolo_fusion'}
        assert all(set(pred) == set(names) for pred in branches.values())
        source_note = 'Current-version model inference or matching per-image checkpoints'
    hashes = {}
    for method, pred in branches.items():
        path = output / (method + '_source.csv')
        e.save_predictions(path, pred)
        hashes[path.name] = sha256(path)
    source_meta = saved_source_meta or dict(identity=identity, prediction_sha256=hashes,
                                           detector_sha256=sha256(CODE_DIR / 'detectors.py'),
                                           runtime_versions=runtime_info()['versions'], source=source_note)
    write_json(output / 'source_identity.json', source_meta)
    counts = {n: route_count(branches['yolo_full'][n], score_threshold) for n in names}
    calibration_gt = {n: context['gt'][n] for n in cal}
    trials = []
    for cutoff in CUTOFFS:
        pred = select_predictions(branches, {n: counts[n] for n in cal}, cutoff)
        records = e.match_predictions(calibration_gt, pred)
        threshold = e.choose_threshold(records, sum(map(len, calibration_gt.values())))
        metric, _ = e.evaluate(calibration_gt, pred, threshold)
        routed = sum(counts[n] >= cutoff for n in cal)
        trials.append(dict(cutoff=cutoff, fusion_images=routed, fusion_fraction=routed / len(cal), **metric))
    selected = max(trials, key=lambda r: (r['ap50'], -r['fusion_images'], r['cutoff']))
    cutoff = selected['cutoff']
    predictions = dict(branches, yolo_adaptive=select_predictions(branches, counts, cutoff))
    thresholds = {}
    for method, pred in predictions.items():
        records = e.match_predictions(calibration_gt, {n: pred[n] for n in cal})
        thresholds[method] = e.choose_threshold(records, sum(map(len, calibration_gt.values())))
    # Freeze the rule before any gate-comparison metrics are evaluated.
    rule = dict(cutoff=cutoff, gate_score_threshold=score_threshold, thresholds=thresholds,
                selected_on='64 validation calibration images only', identity=identity,
                candidate_cutoffs=list(CUTOFFS), test_evaluation=False)
    rule_path = output / 'frozen_rule.json'
    if rule_path.exists():
        assert read_json(rule_path) == rule, 'Use a new output directory for changed branch predictions/rules.'
    else:
        write_json(rule_path, rule)
    tables = e.metric_tables(context, predictions, thresholds,
                            {'calibration': cal, 'comparison': compare}, output, labels=LABELS)
    routes = [dict(image_id=n, predicted_count=counts[n], use_fusion=counts[n] >= cutoff,
                   calibration=n in cal, comparison=n in compare,
                   gt_density_for_diagnostics_only=e.density_group(len(context['gt'][n]))) for n in names]
    routing = []
    for group in ('empty', 'low', 'medium', 'high'):
        selected_images = [r for r in routes if r['comparison'] and r['gt_density_for_diagnostics_only'] == group]
        routed = sum(r['use_fusion'] for r in selected_images)
        routing.append(dict(density_group=group, images=len(selected_images), fusion_images=routed,
                            fusion_fraction=routed / len(selected_images) if selected_images else None))
    summary = dict(rule=rule, comparison=[r for r in tables['overall_metrics'] if r['cohort'] == 'comparison'],
                   comparison_fusion_images=sum(counts[n] >= cutoff for n in compare), comparison_images=len(compare),
                   source=source_note, routing_by_gt_density=routing, thresholds_recalibrated_for_all_three_methods=True,
                   limitations=['Exploratory validation follow-up; the hypothesis was motivated by previously observed test results.',
                                '203 comparison images exclude gate-calibration source groups, but the YOLO checkpoint used validation.',
                                'No adaptive test result is claimed; formal frozen P2/PSO test outputs remain unchanged.',
                                'GT density is used only for subgroup diagnostics, never for routing.',
                                'All branches are current-version exports; historical fusion differences are not mixed into this experiment.'])
    write_csv(output / 'calibration_candidates.csv', trials)
    write_csv(output / 'routing_decisions.csv', routes)
    write_csv(output / 'routing_by_density.csv', routing)
    write_json(output / 'summary.json', summary)
    e.save_predictions(output / 'adaptive_predictions.csv', predictions['yolo_adaptive'])
    return dict(summary=summary, tables=tables, predictions=predictions, counts=counts, output=output)


def render(result):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    summary, output = result['summary'], result['output']
    rows = summary['comparison']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')
    for i, (field, label) in enumerate((('ap50', 'AP50'), ('precision', 'Precision'), ('recall', 'Recall'))):
        bars = axes[0].bar(np.arange(3) + (i - 1) * .25, [r[field] for r in rows], .25, label=label)
        axes[0].bar_label(bars, labels=[f'{b.get_height():.2%}' for b in bars], fontsize=8, padding=4 + 10 * (i == 1))
    axes[0].set(xticks=np.arange(3), xticklabels=[LABELS[r['method']] for r in rows], ylim=(0, 1.15),
                title='203-image development comparison')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(loc='upper left', fontsize=8)
    groups = summary['routing_by_gt_density']
    bars = axes[1].bar([r['density_group'] for r in groups], [r['fusion_fraction'] for r in groups], color='#8B5CF6')
    axes[1].bar_label(bars, labels=[f"{r['fusion_images']}/{r['images']}" for r in groups], padding=4)
    axes[1].set(ylim=(0, 1.15), ylabel='Fraction routed to fusion',
                title='GT density shown for diagnosis only; routing uses predictions')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    cutoff = summary['rule']['cutoff']
    fig.suptitle(f'Exploratory density gate | use fusion when predicted count >= {cutoff} | no adaptive test evaluation')
    for extension in ('png', 'svg'):
        fig.savefig(output / ('adaptive_comparison.' + extension), dpi=160, facecolor='white')
    plt.close(fig)
    return output / 'adaptive_comparison.png'


def comparison_markdown(rows):
    lines = ['| Method | AP50 | Precision | Recall | TP | FP |', '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {LABELS[row['method']]} | {row['ap50']:.2%} | {row['precision']:.2%} | "
                     f"{row['recall']:.2%} | {row['tp']} | {row['fp']} |")
    return chr(10).join(lines)


def latency_markdown(rows):
    lines = ['| Method | Mean (ms/image) | Median (ms/image) | P95 (ms/image) |',
             '|---|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {LABELS[row['method']]} | {float(row['mean_ms']):.2f} | "
                     f"{float(row['median_ms']):.2f} | {float(row['p95_ms']):.2f} |")
    return chr(10).join(lines)


def benchmark(context, result, repeats=3, warmups=5):
    """Fresh three-method timing, including the gate and its actual overhead."""
    config, rule = context['config'], result['summary']['rule']
    assert experiments.model_identity(config)['yolo'] == rule['identity']['weights_sha256']
    names = experiments.fixed_subset(context)
    full = YOLODetector(config.weights, config.output / 'runtime')
    fusion = FusionDetector(backend=full)
    adaptive = DensityGatedDetector(config.weights, config.output / 'runtime', rule['cutoff'],
                                    rule['gate_score_threshold'], backend=full)
    detectors = dict(yolo_full=full, yolo_fusion=fusion, yolo_adaptive=adaptive)
    methods = tuple(detectors)
    gt = {n: context['gt'][n] for n in names}
    samples, checks = [], []
    output = result['output'] / 'timing'
    hashes = {n: sha256(config.dataset / 'images/val' / n) for n in names}
    warm = [next(n for n in names if e.density_group(len(context['gt'][n])) == g)
            for g in ('empty', 'low', 'medium', 'high')]
    warm.append(next(n for n in names if n not in warm))
    with threadpool_limits(limits=1, user_api='blas'):
        for repeat in range(repeats):
            order = np.random.default_rng(20261104 + repeat).permutation(names).tolist()
            for method in methods[repeat % 3:] + methods[:repeat % 3]:
                detector = detectors[method]
                threshold = rule['thresholds'][method]
                for name in (warm * ((warmups + 4) // 5))[:warmups]:
                    detector.predict_file(config.dataset / 'images/val' / name)
                predictions = {}
                for i, name in enumerate(order, 1):
                    started = time.perf_counter_ns()
                    retained = detector.predict_file(config.dataset / 'images/val' / name)
                    operating = [p for p in retained if p['score'] >= threshold]
                    elapsed = (time.perf_counter_ns() - started) / 1e6
                    predictions[name] = retained
                    samples.append(dict(repeat=repeat + 1, method=method, image_id=name,
                                        milliseconds=elapsed, retained_count=len(retained),
                                        operating_count=len(operating),
                                        routed_to_fusion=adaptive.used_fusion if method == 'yolo_adaptive'
                                        else method == 'yolo_fusion'))
                    if i % 24 == 0:
                        print(f'Adaptive timing pass {repeat + 1}/{repeats} {method}: {i}/48', flush=True)
                actual, _ = e.evaluate(gt, predictions, threshold)
                expected, _ = e.evaluate(gt, {n: result['predictions'][method][n] for n in names}, threshold)
                assert all(actual[k] == expected[k] for k in ('tp', 'fp', 'fn'))
                assert math.isclose(actual['ap50'], expected['ap50'], rel_tol=0, abs_tol=1e-8)
                checks.append(dict(repeat=repeat + 1, method=method, passed=True, **actual))
                write_csv(output / 'raw_samples.csv', samples)
                write_csv(output / 'per_pass_metrics.csv', checks)
    latency = []
    for method in methods:
        values = np.array([r['milliseconds'] for r in samples if r['method'] == method])
        latency.append(dict(method=method, images=48, repeats=repeats, mean_ms=float(values.mean()),
                            median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95))))
    routed = sum(r['method'] == 'yolo_adaptive' and r['repeat'] == 1 and r['routed_to_fusion'] for r in samples)
    write_csv(output / 'latency_summary.csv', latency)
    write_json(output / 'protocol.json', dict(runtime=runtime_info(), rule=rule,
               measured_calls=len(samples), accuracy_checks=len(checks), all_checks_passed=True,
               image_sha256=hashes, fusion_images_per_adaptive_pass=routed,
               boundary='Warm-cache read/decode -> complete detector including gate -> cap300 -> threshold filtering',
               excludes='Model loading, warmups, metrics, plotting and writes',
               implementation_note='Routed images repeat the full pass inside the unchanged FusionDetector; that overhead is measured.',
               dataset_note='Fixed 48-image count-stratified validation sample, distinct from the 203-image accuracy cohort.',
               adaptive_source_sha256=sha256(Path(__file__)), test_images_or_labels_used=False))
    return latency
