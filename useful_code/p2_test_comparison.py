"""Rescore and plot the frozen P2 versus PSO-SVM test exports, without inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from common import Config, read_csv, read_json, sha256, write_csv, write_json
import frozen_test_evaluator as e

CODE = Path(__file__).resolve().parent
DISPLAY = {'P2': 'YOLO11n + P2', 'PSO-SVM': 'HOG + PSO-SVM'}


def _verify_files(archive):
    for item in read_csv(archive / 'artifact_manifest.csv'):
        file = archive / item['file']
        if not file.is_file() or sha256(file) != item['sha256']:
            raise ValueError(f'Missing or changed frozen P2 artifact: {file}')


def _check_recorded(actual, recorded):
    for method, expected in recorded['results'].items():
        for key, value in expected.items():
            observed = actual[method][key]
            equal = abs(observed - value) <= 1e-12 if isinstance(value, float) else observed == value
            if not equal:
                raise ValueError(f'Frozen metric mismatch: {method}.{key}: {observed} != {value}')


def _plot(metrics, records, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    methods = ('P2', 'PSO-SVM')
    colors = ('#2463EB', '#D97706')
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9), constrained_layout=True)
    fig.suptitle('Final test: YOLO11n + P2 vs HOG + PSO-SVM | 240 images, 1,518 birds', fontsize=14)
    x = np.arange(4)
    for i, method in enumerate(methods):
        values = [100 * metrics[method][k] for k in ('ap50', 'precision', 'recall', 'f1')]
        bars = axes[0, 0].bar(x + (i - .5) * .36, values, .36, label=DISPLAY[method], color=colors[i])
        axes[0, 0].bar_label(bars, fmt='%.2f%%', fontsize=8, padding=3)
    axes[0, 0].set(xticks=x, xticklabels=['AP50', 'Precision', 'Recall', 'F1'], ylim=(0, 105),
                   title='AP50 and operating-point metrics')
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter())
    axes[0, 0].legend(fontsize=9)

    for method, color in zip(methods, colors):
        ranked = records[method]
        tp = np.cumsum([r['tp'] for r in ranked])
        precision = tp / np.arange(1, len(ranked) + 1)
        recall = tp / metrics[method]['gt_count']
        axes[0, 1].plot(recall, precision, color=color,
                        label=f"{DISPLAY[method]} (AP50 {100*metrics[method]['ap50']:.2f}%)")
    axes[0, 1].set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.03),
                   title='Precision-recall curves from all retained scores')
    axes[0, 1].legend(fontsize=9)

    x = np.arange(3)
    for i, method in enumerate(methods):
        bars = axes[1, 0].bar(x + (i - .5) * .36,
                             [metrics[method][k] for k in ('tp', 'fp', 'fn')], .36,
                             color=colors[i], label=DISPLAY[method])
        axes[1, 0].bar_label(bars, fontsize=9, padding=3)
    axes[1, 0].set(xticks=x, xticklabels=['TP', 'FP', 'FN'], ylim=(0, 1600),
                   ylabel='Count', title='Detection counts at frozen thresholds')

    bars = axes[1, 1].bar([DISPLAY[m] for m in methods],
                         [metrics[m]['small_recall'] * 100 for m in methods], color=colors, width=.55)
    axes[1, 1].bar_label(bars, labels=[f"{100*metrics[m]['small_recall']:.2f}%\n"
                                      f"({metrics[m]['small_tp']}/{metrics[m]['small_gt']})" for m in methods],
                         padding=4, fontsize=10)
    axes[1, 1].set(ylim=(0, 105), title='Small-target recall: box area < 256 pixel²')
    axes[1, 1].yaxis.set_major_formatter(PercentFormatter())
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    fig.supxlabel('IoU ≥ 0.5, 101-point AP50, top 300/image | P2 threshold 0.25; PSO-SVM margin 0.997483\n'
                  'Frozen CPU P2 export and saved PSO-SVM predictions. Matched latency is reported separately in Workflow F.', fontsize=10)
    figure = output / 'p2_pso_test_comparison.png'
    fig.savefig(figure, dpi=180, bbox_inches='tight')
    fig.savefig(figure.with_suffix('.svg'), bbox_inches='tight')
    plt.close(fig)
    return figure


def markdown_table(metrics):
    lines = ['| Method | AP50 | Precision | Recall | F1 | TP | FP | FN | Small TP/GT |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method in ('P2', 'PSO-SVM'):
        row = metrics[method]
        rates = ' | '.join(f"{row[k]*100:.2f}%" for k in ('ap50', 'precision', 'recall', 'f1'))
        lines.append(f"| {DISPLAY[method]} | {rates} | {row['tp']} | {row['fp']} | {row['fn']} | "
                     f"{row['small_tp']}/{row['small_gt']} |")
    return '\n'.join(lines)


def run(dataset=None, output=None, figures=True, archive=None):
    """Verify exports, rescore with the existing evaluator, and optionally plot.

    No checkpoint is loaded and no detector/training/threshold selection is called.
    A changed dataset, prediction file, evaluator, or recorded result fails loudly.
    """
    config = Config(dataset=dataset)
    archive = Path(archive or CODE / 'predictions/p2_test')
    output = Path(output or config.output / 'p2_pso_final_test')
    if output.resolve() == CODE or CODE in output.resolve().parents:
        raise ValueError('Keep generated outputs outside useful_code.')
    _verify_files(archive)
    identity = read_json(archive / 'source_identity.json')
    if sha256(Path(e.__file__)) != identity['evaluator_sha256']:
        raise ValueError('Evaluator changed since the frozen comparison; review before rescoring.')
    old = CODE / 'predictions/test'
    for name, digest in identity['pso_archive_sha256'].items():
        if sha256(old / name) != digest:
            raise ValueError(f'Changed archived PSO-SVM dependency: {name}')
    if sha256(config.dataset / 'dataset_manifest.csv') != identity['dataset_manifest_sha256']:
        raise ValueError('Dataset manifest changed.')
    rows = sorted((r for r in e.dataset_manifest(config) if r['split'] == 'test'), key=lambda r: r['record_id'])
    names = [r['record_id'] + '.jpg' for r in rows]
    ids_digest = hashlib.sha256(''.join(n + '\n' for n in names).encode()).hexdigest()
    if len(names) != 240 or ids_digest != identity['image_ids_sha256']:
        raise ValueError('Official 240-image test IDs do not match the frozen export.')
    canonical = read_csv(old / 'canonical_test_manifest.csv')
    if sorted(r['image_id'] for r in canonical) != names:
        raise ValueError('Archived PSO-SVM test IDs differ.')
    if (archive / 'p2_test_predictions.images.txt').read_text().splitlines() != names:
        raise ValueError('P2 complete image manifest differs; include zero-prediction images.')
    for row in canonical:
        name = row['image_id']
        if sha256(config.dataset / 'images/test' / name) != row['image_sha256']:
            raise ValueError(f'Changed test image: {name}')
        if sha256(config.dataset / 'labels/test' / (Path(name).stem + '.txt')) != row['label_sha256']:
            raise ValueError(f'Changed test annotation: {name}')
    native = read_json(archive / 'frozen_config.json')
    frozen = read_json(old / 'frozen_test_protocol.json')['identity']
    thresholds = {'P2': native['evaluation']['operating_confidence'],
                  'PSO-SVM': frozen['operating_thresholds']['pso_svm']}
    if thresholds != identity['thresholds']:
        raise ValueError('Frozen operating thresholds differ.')
    gt, areas = e.load_ground_truth(config.dataset, rows)
    small_gt = sum(a * 512**2 < 256 for values in areas.values() for a in values)
    predictions = {'P2': e.load_prediction_csv(archive / 'p2_test_predictions.csv', names),
                   'PSO-SVM': e.load_prediction_csv(old / 'pso_svm_common_maxdet300.csv', names)}
    metrics, records = {}, {}
    for method, pred in predictions.items():
        metric, ranked = e.evaluate(gt, pred, thresholds[method])
        small_tp = sum(r['tp'] and r['score'] >= thresholds[method]
                       and areas[r['image_id']][r['matched_gt']] * 512**2 < 256 for r in ranked)
        metrics[method] = dict(**metric, small_gt=small_gt, small_tp=small_tp,
                               small_recall=small_tp/small_gt if small_gt else None)
        records[method] = ranked
    recorded = read_json(archive / 'recorded_metrics.json')
    _check_recorded(metrics, recorded)
    output.mkdir(parents=True, exist_ok=True)
    result = dict(split='test', image_count=len(names), gt_count=sum(map(len, gt.values())),
                  ids_sha256=ids_digest, max_det=300, matching_iou=.5, ap_points=101, results=metrics)
    write_json(output / 'final_comparison.json', result)
    write_csv(output / 'final_comparison.csv', [dict(method=m, **r) for m, r in metrics.items()])
    table = markdown_table(metrics)
    (output / 'final_comparison.md').write_text(table + '\n', encoding='utf-8')
    checks = dict(image_count=len(names), gt_count=result['gt_count'], small_gt=small_gt,
                   all_recorded_metrics_reproduced=True, prediction_and_dataset_hashes_verified=True,
                   model_inference_performed=False, threshold_selection_performed=False,
                   source_identity_sha256=sha256(archive / 'source_identity.json'))
    write_json(output / 'completion_checks.json', checks)
    figure = _plot(metrics, records, output) if figures else None
    print('P2/PSO test PASS: frozen hashes, 240 IDs, 1,518 GT and both recorded metric rows match.')
    return dict(metrics=metrics, table=table, figure=figure, output=output, checks=checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()
    print(run(args.dataset, args.output, figures=not args.no_figures)['table'])
