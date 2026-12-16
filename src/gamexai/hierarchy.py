#!/usr/bin/env python3
"""Nested clustering and attribution on Beijing air-quality observations."""
import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, davies_bouldin_score, f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
CONTINUOUS = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3', 'TEMP', 'PRES', 'DEWP', 'WSPM']
DIRECTIONS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
              'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW', 'MISSING']
FEATURES = CONTINUOUS + ['wd_' + d for d in DIRECTIONS]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_ids(ids, limit, seed):
    ids = np.asarray(ids)
    if len(ids) <= limit:
        return ids
    return np.random.default_rng(seed).choice(ids, size=limit, replace=False)


def metrics(x, labels, seed):
    ids = sample_ids(np.arange(len(x)), 1500, seed)
    y = labels[ids]
    if len(np.unique(y)) < 2 or len(np.unique(y)) >= len(y):
        return {'n': len(ids), 'silhouette': None, 'davies_bouldin': None}
    return {'n': len(ids), 'silhouette': float(silhouette_score(x[ids], y)),
            'davies_bouldin': float(davies_bouldin_score(x[ids], y))}


def surrogate(x_train, y_train, x_test, y_test):
    nclasses = int(np.max(y_train)) + 1
    assert set(np.unique(y_train)) == set(range(nclasses))
    model = lgb.LGBMClassifier(objective='multiclass', num_class=nclasses,
        n_estimators=80, learning_rate=.05, num_leaves=31, max_depth=-1,
        subsample=1., colsample_bytree=1., random_state=SEED,
        n_jobs=2, verbosity=-1, deterministic=True, force_col_wise=True)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return model, {'test_accuracy': float(accuracy_score(y_test, pred)),
                   'test_macro_f1': float(f1_score(y_test, pred, average='macro', zero_division=0)),
                   'test_n': len(y_test)}


def class_shap(model, x, labels):
    values = shap.TreeExplainer(model, feature_perturbation='tree_path_dependent',
                                model_output='raw').shap_values(x)
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    if values.ndim != 3 or values.shape[:2] != x.shape:
        raise ValueError(f'unexpected multiclass SHAP shape: {values.shape}')
    return values[np.arange(len(x)), :, labels]


def stage(start):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB.
    peak_mib = peak / (1024 ** 2 if sys.platform == 'darwin' else 1024)
    return {'elapsed_seconds': time.perf_counter() - start,
            'cumulative_peak_rss_mib': peak_mib}


def cpu_description():
    proc = Path('/proc/cpuinfo')
    if proc.exists():
        for line in proc.read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    return platform.processor() or platform.machine()


def month_table(months, labels, nclasses):
    counts = np.zeros((12, nclasses), dtype=np.int64)
    np.add.at(counts, (months.astype(int) - 1, labels), 1)
    expected = counts.sum(1, keepdims=True) @ counts.sum(0, keepdims=True) / counts.sum()
    chi = np.sum(np.divide((counts - expected) ** 2, expected, out=np.zeros_like(expected, dtype=float), where=expected > 0))
    denom = counts.sum() * min(counts.shape[0] - 1, counts.shape[1] - 1)
    return {'counts_by_month': counts.tolist(), 'cramers_v': float(np.sqrt(chi / denom))}


def run(data_dir, output):
    out = Path(output)
    artifact_dir = out.parent / (out.stem + '_artifacts')
    if out.exists() or artifact_dir.exists():
        raise FileExistsError('output or artifact directory already exists')
    out.parent.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir()
    files = sorted(Path(data_dir).glob('PRSA_Data_*_20130301-20170228.csv'))
    if len(files) != 12:
        raise ValueError('expected exactly twelve station CSV files')
    start = time.perf_counter()
    frames = [pd.read_csv(f) for f in files]
    frame = pd.concat(frames, ignore_index=True)
    if not set(CONTINUOUS + ['wd', 'month']).issubset(frame.columns):
        raise ValueError('missing required input columns')
    n = len(frame)
    train, test = train_test_split(np.arange(n), test_size=.2, random_state=SEED)
    raw = frame[CONTINUOUS].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    medians = np.nanmedian(raw[train], axis=0)
    if not np.isfinite(medians).all():
        raise ValueError('missing training median')
    raw = np.where(np.isnan(raw), medians, raw)
    scaler = StandardScaler().fit(raw[train])
    raw = scaler.transform(raw).astype(np.float32)
    wind = frame['wd'].fillna('MISSING').astype(str).to_numpy()
    if not set(np.unique(wind)) <= set(DIRECTIONS):
        raise ValueError('unknown wind direction')
    x = np.concatenate([raw, (wind[:, None] == np.array(DIRECTIONS)).astype(np.float32)], axis=1)
    months = frame['month'].to_numpy(dtype=np.int32)
    del frames, frame, raw
    x_train, x_test = x[train], x[test]
    month_test = months[test]
    output_data = {
        'scope': 'Random-row nested clustering',
        'protocol': 'random-row', 'seed': SEED,
        'sources': {p.name: digest(p) for p in files},
        'analysis_script_sha256': digest(__file__),
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        'cpu': cpu_description(), 'numpy': np.__version__, 'pandas': pd.__version__,
                        'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
                        'lightgbm': lgb.__version__, 'shap': shap.__version__, 'threads': 2},
        'rows': {'total': n, 'train': len(train), 'test': len(test)},
        'features': FEATURES, 'training_medians': dict(zip(CONTINUOUS, medians.astype(float).tolist())),
        'parent_k': 3, 'selection': {'parent_fit_limit': 30000, 'child_fit_limit': 15000,
                                     'selection_silhouette_limit': 1500, 'test_silhouette_limit': 1500,
                                     'shap_rows_per_parent': 600},
        'surrogate_config': {'n_estimators': 80, 'learning_rate': .05, 'num_leaves': 31,
                             'subsample': 1.0, 'colsample_bytree': 1.0, 'n_jobs': 2},
        'children': []}
    print('Prepared', n, 'rows', flush=True)
    with threadpool_limits(limits=2):
        t = time.perf_counter()
        pfit = sample_ids(np.arange(len(x_train)), 30000, SEED)
        parent = KMeans(n_clusters=3, random_state=SEED, n_init=3, max_iter=100).fit(x_train[pfit])
        ptr = parent.predict(x_train)
        pte = parent.predict(x_test)
        pm = metrics(x_test, pte, SEED)
        print('Parent clustering', pm, flush=True)
        parent_model, parent_fidelity = surrogate(x_train, ptr, x_test, pte)
        output_data['parent'] = {'train_sizes': np.bincount(ptr, minlength=3).tolist(),
            'test_sizes': np.bincount(pte, minlength=3).tolist(), 'metrics': pm,
            'surrogate': parent_fidelity, 'seasonality': month_table(month_test, pte, 3),
            'resources': stage(t)}
        parent_model.booster_.save_model(str(artifact_dir / 'parent_model.txt'))
        np.savez_compressed(artifact_dir / 'parent_assignments.npz', train_rows=train, test_rows=test,
                            train_labels=ptr, test_labels=pte, centers=parent.cluster_centers_,
                            scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, medians=medians)
        print('Parent surrogate', parent_fidelity, flush=True)
        for parent_id in range(3):
            t = time.perf_counter()
            tr_idx = np.flatnonzero(ptr == parent_id)
            te_idx = np.flatnonzero(pte == parent_id)
            xt, xv = x_train[tr_idx], x_test[te_idx]
            fit_idx = sample_ids(np.arange(len(xt)), 15000, SEED + 10 + parent_id)
            selection_idx = sample_ids(np.arange(len(xt)), 1500, SEED + 20 + parent_id)
            candidates = []
            best, best_score, best_k = None, -2, None
            for k in (2, 3, 4):
                child = KMeans(n_clusters=k, random_state=SEED + parent_id, n_init=3, max_iter=100).fit(xt[fit_idx])
                yy = child.predict(xt[selection_idx])
                score = float(silhouette_score(xt[selection_idx], yy))
                candidates.append({'k': k, 'selection_silhouette': score, 'selection_n': len(selection_idx)})
                if score > best_score:
                    best, best_score, best_k = child, score, k
            ctr, cte = best.predict(xt), best.predict(xv)
            child_metrics = metrics(xv, cte, SEED + parent_id + 30)
            child_model, child_fidelity = surrogate(xt, ctr, xv, cte)
            expl_idx = sample_ids(np.arange(len(xv)), 600, SEED + parent_id + 40)
            parent_shap = class_shap(parent_model, xv[expl_idx], np.full(len(expl_idx), parent_id))
            child_shap = class_shap(child_model, xv[expl_idx], cte[expl_idx])
            pa, ca = np.abs(parent_shap), np.abs(child_shap)
            child_sample_sizes = np.bincount(cte[expl_idx], minlength=best_k)
            identity = sum(pa[cte[expl_idx] == c].sum(axis=0) for c in range(best_k)) / len(expl_idx)
            parent_mean, child_mean = pa.mean(axis=0), ca.mean(axis=0)
            child_model.booster_.save_model(str(artifact_dir / f'child_{parent_id}_model.txt'))
            np.savez_compressed(artifact_dir / f'child_{parent_id}_assignments_and_shap.npz',
                                train_rows=train[tr_idx], test_rows=test[te_idx],
                                train_labels=ctr, test_labels=cte, centers=best.cluster_centers_,
                                shap_rows=test[te_idx[expl_idx]], shap_child_labels=cte[expl_idx],
                                parent_shap=parent_shap, child_shap=child_shap)
            entry = {'parent': parent_id, 'train_n': len(tr_idx), 'test_n': len(te_idx),
                     'candidates': candidates, 'selected_k': best_k,
                     'child_train_sizes': np.bincount(ctr, minlength=best_k).tolist(),
                     'child_test_sizes': np.bincount(cte, minlength=best_k).tolist(),
                     'metrics': child_metrics, 'surrogate': child_fidelity,
                     'shap_n': len(expl_idx), 'shap_child_sample_sizes': child_sample_sizes.tolist(),
                     'max_partition_identity_abs_error': float(np.max(np.abs(parent_mean - identity))),
                     'attributions': [{'feature': name, 'parent_mean_abs': float(p),
                                       'weighted_child_mean_abs': float(c), 'residual': float(p-c)}
                                      for name, p, c in zip(FEATURES, parent_mean, child_mean)],
                     'seasonality': month_table(month_test[te_idx], cte, best_k), 'resources': stage(t)}
            output_data['children'].append(entry)
            print('Parent', parent_id, 'child k', best_k, 'metrics', child_metrics,
                  'fidelity', child_fidelity, 'resources', entry['resources'], flush=True)
    output_data['total_resources'] = stage(start)
    output_data['artifacts'] = {p.name: digest(p) for p in sorted(artifact_dir.iterdir())}
    out.write_text(json.dumps(output_data, indent=2, allow_nan=False) + '\n')
    print('Saved', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(args.data_dir, args.output)
