#!/usr/bin/env python3
"""Surrogate deletion and insertion evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from .hierarchy import CONTINUOUS, DIRECTIONS, digest


def evaluate(model, x, labels, baseline, scores, rng):
    groups = [np.array([i]) for i in range(10)] + [np.arange(10, 27)]
    top_order = np.argsort(-np.abs(scores), axis=1, kind='stable')
    random_orders = [np.argsort(rng.random(scores.shape), axis=1) for _ in range(30)]

    def probabilities(order, count, insertion):
        modified = np.broadcast_to(baseline, x.shape).copy() if insertion else x.copy()
        for rank in range(count):
            for g, columns in enumerate(groups):
                selected = np.flatnonzero(order[:, rank] == g)
                if insertion:
                    modified[np.ix_(selected, columns)] = x[np.ix_(selected, columns)]
                else:
                    modified[np.ix_(selected, columns)] = baseline[columns]
        pred = model.predict(modified, num_threads=2)
        return pred[np.arange(len(labels)), labels]

    summary, arrays = [], {}
    for count in (0, 2, 4, 6, 8, 11):
        for insertion in (False, True):
            name = 'insertion' if insertion else 'deletion'
            top = probabilities(top_order, count, insertion)
            random_means = np.array([probabilities(order, count, insertion).mean() for order in random_orders])
            summary.append({'operation': name, 'groups_changed': count,
                            'top_shap_mean_probability': float(top.mean()),
                            'random_mean_probability': float(random_means.mean()),
                            'random_order_mean_min': float(random_means.min()),
                            'random_order_mean_max': float(random_means.max())})
            arrays[f'{name}_{count}_top'] = top
            arrays[f'{name}_{count}_random_means'] = random_means
    return summary, arrays


def run(data_dir, source_result, output):
    source_result, output = Path(source_result), Path(output)
    results = json.loads(source_result.read_text())
    artifacts = source_result.parent / (source_result.stem + '_artifacts')
    if output.exists() or output.with_suffix('.npz').exists():
        raise FileExistsError('output exists')
    for name, expected in results['artifacts'].items():
        if digest(artifacts / name) != expected:
            raise ValueError('artifact hash mismatch: ' + name)
    files = sorted(Path(data_dir).glob('PRSA_Data_*_20130301-20170228.csv'))
    if {p.name: digest(p) for p in files} != results['sources']:
        raise ValueError('input file hash mismatch')
    frame = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    numeric = frame[CONTINUOUS].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    wind = frame['wd'].fillna('MISSING').astype(str).to_numpy()
    parent = np.load(artifacts / 'parent_assignments.npz', allow_pickle=False)
    medians = parent['medians']
    numeric = np.where(np.isnan(numeric), medians, numeric)
    numeric = ((numeric - parent['scaler_mean']) / parent['scaler_scale']).astype(np.float32)
    x = np.concatenate([numeric, (wind[:, None] == np.asarray(DIRECTIONS)).astype(np.float32)], axis=1)
    mode = pd.Series(wind[parent['train_rows']]).mode().iloc[0]
    baseline = np.r_[((medians - parent['scaler_mean']) / parent['scaler_scale']),
                     (np.asarray(DIRECTIONS) == mode).astype(float)]
    parent_model = lgb.Booster(model_file=str(artifacts / 'parent_model.txt'))
    rng = np.random.default_rng(2026)
    report = {'scope': 'Surrogate perturbation on fixed cluster assignments',
              'source_result_sha256': digest(source_result), 'analysis_script_sha256': digest(__file__),
              'reference_wind': mode, 'random_orders': 30, 'analysis_seed': 2026, 'results': []}
    saved = {}
    for c in results['children']:
        pid = c['parent']
        sample = np.load(artifacts / f'child_{pid}_assignments_and_shap.npz', allow_pickle=False)
        xx = x[sample['shap_rows']]
        child = lgb.Booster(model_file=str(artifacts / f'child_{pid}_model.txt'))
        for name, model, labels, attr in (
                ('parent', parent_model, np.full(len(xx), pid), sample['parent_shap']),
                ('child', child, sample['shap_child_labels'], sample['child_shap'])):
            group_shap = np.column_stack([attr[:, :10], attr[:, 10:].sum(axis=1)])
            summary, arrays = evaluate(model, xx, labels, baseline, group_shap, rng)
            report['results'].append({'parent': pid, 'level': name, 'n': len(xx), 'points': summary})
            saved.update({f'p{pid}_{name}_{key}': val for key, val in arrays.items()})
    np.savez_compressed(output.with_suffix('.npz'), **saved)
    report['arrays_sha256'] = digest(output.with_suffix('.npz'))
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Saved', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--source-result', required=True)
    parser.add_argument('--output', required=True)
    a = parser.parse_args()
    run(a.data_dir, a.source_result, a.output)
