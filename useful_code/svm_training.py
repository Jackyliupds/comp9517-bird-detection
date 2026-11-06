"""Training-only HOG/RBF-SVM and PSO pipeline, adapted from the supplied notebook.

Geometry, HOG, NMS and AP reuse the same modules as inference/evaluation. Test
image/label files are never opened here. Final evaluation is a separate stage.
"""

import time
from collections import defaultdict
from datetime import datetime, timezone
import joblib
import numpy as np
import cv2
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from common import write_json, write_csv, versions, sha256
from detectors import read_rgb, proposals, hog_features, nms, overlap_matrices, transform_features, decision_scores
import evaluation as e

PRESETS = dict(
    quick=dict(train_images=60, val_search_images=6, val_cal_images=6, pos_cap=240, neg_cap=480,
               search_per_class=350, sizes=[24, 48, 96, 192], ratios=[.67, 1.5], stride=.75,
               particles=4, iterations=3, hard_images=4, hard_per_image=12, pca_dim=32),
    full=dict(train_images=None, val_search_images=24, val_cal_images=64, pos_cap=3000, neg_cap=3000,
              search_per_class=1000, sizes=[16, 24, 36, 54, 81, 122, 183, 275], ratios=[.5, 1., 2.], stride=.5,
              particles=8, iterations=8, hard_images=32, hard_per_image=16, pca_dim=64))


def training_config(profile='quick'):
    return dict(PRESETS[profile], seed=9517, profile=profile, pos_per_image=20, neg_per_image=24,
                min_box_side=3, negative_iou=.1, negative_overlap=.05, pso_inertia=.729,
                pso_cognitive=1.49445, pso_social=1.49445, log_bounds=[[-2., 3.], [-3., 2.]],
                nms_search=.4, nms_grid=[.3, .5, .7], pre_nms_topk=1000, max_detections=300,
                score_batch=2048, eval_iou=.5, ap_points=101, hog_patch=32)


def select_groups(records, budget, seed):
    if budget is None:
        return list(records)
    buckets = defaultdict(list)
    for row in records:
        buckets[row['source_group_id']].append(row)
    keys = sorted(buckets)
    np.random.default_rng(seed).shuffle(keys)
    priority = []
    for lo, hi in ((0, 0), (1, 5), (6, 20)):
        eligible = [g for g in keys if any(lo <= int(r['object_count']) <= hi for r in buckets[g])]
        if eligible and eligible[0] not in priority:
            priority.append(eligible[0])
    selected = []
    for group in priority + [g for g in keys if g not in priority]:
        if len(selected) >= budget:
            break
        selected.extend(buckets[group])
    return selected


def safe_negatives(boxes, gt, cfg):
    if not len(gt):
        return np.ones(len(boxes), dtype=bool)
    iou, candidate_coverage, gt_coverage = overlap_matrices(boxes, gt, coverage=True)
    return ((iou.max(axis=1) < cfg['negative_iou']) &
            (candidate_coverage.max(axis=1) < cfg['negative_overlap']) &
            (gt_coverage.max(axis=1) < cfg['negative_overlap']))


def prepare_features(raw, cfg):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(raw)
    pca = PCA(n_components=min(cfg['pca_dim'], len(raw) - 1, raw.shape[1]), svd_solver='randomized',
              random_state=cfg['seed'])
    reduced = pca.fit_transform(scaled)
    post = StandardScaler()
    return (scaler, pca, post), np.asarray(post.fit_transform(reduced), dtype=np.float64)


def fit_svm(features, labels, C, gamma):
    fitted = SVC(kernel='rbf', C=float(C), gamma=float(gamma), class_weight='balanced', cache_size=512, tol=1e-3,
                 max_iter=-1)
    fitted.fit(features, labels)
    assert fitted.fit_status_ == 0
    return fitted


def run(config, profile='quick'):
    cfg = training_config(profile)
    cv2.setNumThreads(0)
    started = time.perf_counter()
    timings = {}
    out = config.output / 'svm_training' / (profile + '_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True, exist_ok=False)
    rows = e.dataset_manifest(config)
    train = select_groups([r for r in rows if r['split'] == 'train'], cfg['train_images'], cfg['seed'])
    val = [r for r in rows if r['split'] == 'val']
    groups = sorted({r['source_group_id'] for r in val})
    np.random.default_rng(cfg['seed']).shuffle(groups)
    search_groups = set(groups[:len(groups) // 2])
    search = select_groups([r for r in val if r['source_group_id'] in search_groups], cfg['val_search_images'],
                           cfg['seed'] + 1)
    calibration = select_groups([r for r in val if r['source_group_id'] not in search_groups], cfg['val_cal_images'],
                                cfg['seed'] + 2)
    assert {r['source_group_id'] for r in search}.isdisjoint(r['source_group_id'] for r in calibration)
    # Only training/validation labels and image headers are opened.
    train_gt, _ = e.load_ground_truth(config.dataset, train)
    val_gt, _ = e.load_ground_truth(config.dataset, search + calibration)
    train_gt = {n: np.clip(np.asarray(g, dtype=np.float32).reshape(-1, 4), 0, 512) for n, g in train_gt.items()}
    val_gt = {n: np.clip(np.asarray(g, dtype=np.float32).reshape(-1, 4), 0, 512) for n, g in val_gt.items()}
    rng = np.random.default_rng(cfg['seed'])

    def collect():
        xs, ys = [], []
        for i, row in enumerate(train, 1):
            name = row['record_id'] + '.jpg'
            rgb = read_rgb(config.dataset / row['image_path'])
            gt = train_gt[name]
            pr = proposals(512, 512, cfg)
            if len(gt):
                pos = gt[(gt[:, 2] - gt[:, 0] >= cfg['min_box_side']) & (gt[:, 3] - gt[:, 1] >= cfg['min_box_side'])]
                extras = pr[overlap_matrices(pr, gt).max(axis=1) >= .6]
                if len(pos) > cfg['pos_per_image']:
                    pos = pos[rng.choice(len(pos), cfg['pos_per_image'], replace=False)]
                room = cfg['pos_per_image'] - len(pos)
                if room and len(extras):
                    pos = np.vstack([pos, extras[rng.choice(len(extras), min(room, len(extras)), replace=False)]])
            else:
                pos = np.empty((0, 4), dtype=np.float32)
            neg = pr[safe_negatives(pr, gt, cfg)]
            if len(neg) > cfg['neg_per_image']:
                neg = neg[rng.choice(len(neg), cfg['neg_per_image'], replace=False)]
            boxes = np.vstack([pos, neg])
            if len(boxes):
                xs.append(hog_features(rgb, boxes))
                ys.append(np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)])
            if i % 100 == 0:
                print(f'Training patches: {i}/{len(train)}', flush=True)
        raw, labels = np.vstack(xs), np.concatenate(ys)
        keep = []
        for cls, cap in ((1, cfg['pos_cap']), (0, cfg['neg_cap'])):
            ids = np.flatnonzero(labels == cls)
            assert len(ids)
            keep.extend(rng.choice(ids, min(cap, len(ids)), replace=False))
        keep = np.array(keep)
        rng.shuffle(keep)
        return raw[keep], labels[keep]

    def cached(records, pre):
        values = {}
        for row in records:
            name = row['record_id'] + '.jpg'
            rgb = read_rgb(config.dataset / row['image_path'])
            boxes = proposals(512, 512, cfg)
            values[name] = (boxes, transform_features(pre, hog_features(rgb, boxes)))
        return values

    def detect_cached(model, cache, nt):
        pred = {}
        for name, (boxes, features) in cache.items():
            values = decision_scores(model, features, cfg['score_batch'])
            keep = nms(boxes, values, nt, cfg)
            pred[name] = [dict(box=b.tolist(), score=float(s)) for b, s in zip(boxes[keep], values[keep])]
        return pred

    with threadpool_limits(limits=1, user_api='blas'):
        t = time.perf_counter()
        raw, labels = collect()
        timings['sample_collection_and_hog_s'] = time.perf_counter() - t
        t = time.perf_counter()
        pre0, Z0 = prepare_features(raw, cfg)
        initial = fit_svm(Z0, labels, 1., 1. / Z0.shape[1])
        timings['initial_preprocess_and_fit_s'] = time.perf_counter() - t
        hard = []
        t = time.perf_counter()
        mining = select_groups(train, cfg['hard_images'], cfg['seed'] + 8)
        for i, row in enumerate(mining, 1):
            gt = train_gt[row['record_id'] + '.jpg']
            rgb = read_rgb(config.dataset / row['image_path'])
            boxes = proposals(512, 512, cfg)
            boxes = boxes[safe_negatives(boxes, gt, cfg)]
            if len(boxes):
                features = hog_features(rgb, boxes)
                values = decision_scores(initial, transform_features(pre0, features), cfg['score_batch'])
                ids = np.flatnonzero(values > 0)
                if len(ids):
                    c = dict(cfg, max_detections=cfg['hard_per_image'])
                    keep = nms(boxes[ids], values[ids], .3, c)
                    hard.append(features[ids[keep]])
            print(f'Hard negatives: {i}/{len(mining)}', flush=True)
        timings['hard_negative_mining_s'] = time.perf_counter() - t
        if hard:
            hard = np.vstack(hard)
            raw = np.vstack([raw, hard])
            labels = np.r_[labels, np.zeros(len(hard), int)]
        t = time.perf_counter()
        pre, Z = prepare_features(raw, cfg)
        timings['final_preprocessing_s'] = time.perf_counter() - t
        t = time.perf_counter()
        search_cache = cached(search, pre)
        timings['search_validation_features_s'] = time.perf_counter() - t
        search_gt = {n: val_gt[n] for n in search_cache}
        choose = []
        search_rng = np.random.default_rng(cfg['seed'] + 20)
        for cls in (0, 1):
            ids = np.flatnonzero(labels == cls)
            choose.extend(search_rng.choice(ids, min(cfg['search_per_class'], len(ids)), replace=False))
        choose = np.array(choose)
        trials = []

        def objective(position):
            C = 10. ** position[0]
            gamma = 10. ** position[1] / Z.shape[1]
            t = time.perf_counter()
            model = fit_svm(Z[choose], labels[choose], C, gamma)
            pred = detect_cached(model, search_cache, cfg['nms_search'])
            metric, _ = e.evaluate(search_gt, pred, 0., last_gt_tie=False)
            trials.append(dict(C=float(C), gamma=float(gamma), ap50=metric['ap50'], seconds=time.perf_counter() - t))
            return metric['ap50']

        t = time.perf_counter()
        pso_rng = np.random.default_rng(cfg['seed'] + 30)
        lo = np.array(cfg['log_bounds'])[:, 0]
        hi = np.array(cfg['log_bounds'])[:, 1]
        position = pso_rng.uniform(lo, hi, size=(cfg['particles'], 2))
        position[0] = [0., 0.]
        velocity = np.zeros_like(position)
        personal = position.copy()
        best_scores = np.full(cfg['particles'], -np.inf)
        global_best = position[0].copy()
        global_score = -np.inf
        for iteration in range(cfg['iterations']):
            for i in range(cfg['particles']):
                value = objective(position[i])
                if value > best_scores[i]:
                    best_scores[i] = value
                    personal[i] = position[i].copy()
                if value > global_score:
                    global_score = value
                    global_best = position[i].copy()
            r1 = pso_rng.random(position.shape)
            r2 = pso_rng.random(position.shape)
            velocity = cfg['pso_inertia'] * velocity + cfg['pso_cognitive'] * r1 * (personal - position) + cfg[
                'pso_social'] * r2 * (global_best - position)
            velocity = np.clip(velocity, -.2 * (hi - lo), .2 * (hi - lo))
            position = np.clip(position + velocity, lo, hi)
            print(f'PSO {iteration + 1}/{cfg["iterations"]}: validation AP50={global_score:.4f}', flush=True)
        timings['pso_search_s'] = time.perf_counter() - t
        models = {}
        settings = {}
        for name, C, gamma in [('baseline_svm', 1., 1. / Z.shape[1]),
                               ('pso_svm', 10. ** global_best[0], 10. ** global_best[1] / Z.shape[1])]:
            t = time.perf_counter()
            models[name] = fit_svm(Z, labels, C, gamma)
            timings[name + '_final_fit_s'] = time.perf_counter() - t
            settings[name] = dict(C=float(C), gamma=float(gamma))
        t = time.perf_counter()
        cal_cache = cached(calibration, pre)
        timings['calibration_features_s'] = time.perf_counter() - t
        cal_gt = {n: val_gt[n] for n in cal_cache}
        for name, model in models.items():
            t = time.perf_counter()
            best = None
            # Score once, reuse margins across the NMS calibration grid.
            raw_scores = {n: decision_scores(model, features, cfg['score_batch']) for n, (_, features) in cal_cache.items()}
            for nt in cfg['nms_grid']:
                pred = {}
                for n, (boxes, _) in cal_cache.items():
                    s = raw_scores[n]
                    keep = nms(boxes, s, nt, cfg)
                    pred[n] = [dict(box=b.tolist(), score=float(v)) for b, v in zip(boxes[keep], s[keep])]
                metric, records = e.evaluate(cal_gt, pred, 0., last_gt_tie=False)
                if best is None or metric['ap50'] > best[0]:
                    best = (metric['ap50'], nt, records)
            settings[name].update(nms=best[1],
                                  operating_threshold=e.choose_threshold(best[2], sum(map(len, cal_gt.values()))))
            timings[name + '_calibration_s'] = time.perf_counter() - t
    timings['complete_new_run_s'] = time.perf_counter() - started
    selected = {name: [r['record_id'] for r in records] for name, records in
                [('train', train), ('search', search), ('calibration', calibration)]}
    frozen = dict(config=cfg, models=settings, selected_images=selected, versions=versions(),
                  note='New training run; timings do not recover missing historical measurements. Test files were not opened.')
    bundle = dict(preprocessor=pre, models=models, settings=settings, config=cfg)
    joblib.dump(bundle, out / 'models_LOCAL_ONLY.joblib')
    frozen['model_sha256'] = sha256(out / 'models_LOCAL_ONLY.joblib')
    write_json(out / 'frozen_settings.json', frozen)
    write_json(out / 'selected_images.json', selected)
    write_csv(out / 'pso_trials.csv', trials)
    write_json(out / 'timing_seconds.json', timings)
    print('New SVM training artifacts:', out, flush=True)
    return out
