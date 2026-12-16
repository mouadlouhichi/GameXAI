#!/usr/bin/env python3
"""Bootstrap parent assignments and attributions."""
import argparse
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from .hierarchy import CONTINUOUS, DIRECTIONS, class_shap, digest, surrogate


def run(data_dir, source_result, output):
    source_result, output = Path(source_result), Path(output)
    d = json.loads(source_result.read_text())
    source_art = source_result.parent / (source_result.stem + '_artifacts')
    target = output.parent / (output.stem + '_artifacts')
    if output.exists() or target.exists():
        raise FileExistsError('output exists')
    files = sorted(Path(data_dir).glob('PRSA_Data_*_20130301-20170228.csv'))
    if {p.name: digest(p) for p in files} != d['sources']:
        raise ValueError('input hash mismatch')
    for name, expected in d['artifacts'].items():
        if digest(source_art / name) != expected:
            raise ValueError('artifact hash mismatch: ' + name)
    target.mkdir()
    orig = np.load(source_art / 'parent_assignments.npz', allow_pickle=False)
    train, test = orig['train_rows'], orig['test_rows']
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    x = df[CONTINUOUS].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    x = np.where(np.isnan(x), orig['medians'], x)
    x = ((x - orig['scaler_mean']) / orig['scaler_scale']).astype(np.float32)
    wind = df['wd'].fillna('MISSING').astype(str).to_numpy()
    x = np.concatenate([x, (wind[:, None] == np.array(DIRECTIONS)).astype(np.float32)], axis=1)
    xt, xv = x[train], x[test]
    result = {'scope': 'parent-only post-hoc bootstrap sensitivity; not temporal uncertainty',
              'source_result_sha256': digest(source_result), 'analysis_script_sha256': digest(__file__),
              'replicates': []}
    with threadpool_limits(limits=2):
        for seed in (43, 44, 45):
            ids = np.random.default_rng(seed).choice(len(train), 30000, replace=True)
            km = KMeans(n_clusters=3, random_state=seed, n_init=3, max_iter=100).fit(xt[ids])
            yt, yv = km.predict(xt), km.predict(xv)
            model, fidelity = surrogate(xt, yt, xv, yv)
            contingency = np.zeros((3, 3), dtype=int)
            np.add.at(contingency, (orig['test_labels'], yv), 1)
            old, new = linear_sum_assignment(-contingency)
            matching = dict(zip(old.tolist(), new.tolist()))
            feature_rank_correlations = []
            npz = {'bootstrap_rows': train[ids], 'test_labels': yv, 'centers': km.cluster_centers_}
            for parent_id in range(3):
                a = np.load(source_art / f'child_{parent_id}_assignments_and_shap.npz', allow_pickle=False)
                rows = a['shap_rows']
                attributions = class_shap(model, x[rows], np.full(len(rows), matching[parent_id]))
                old_importance = np.abs(a['parent_shap']).mean(0)
                new_importance = np.abs(attributions).mean(0)
                rho = float(spearmanr(old_importance, new_importance).statistic)
                if not np.isfinite(rho):
                    raise ValueError('undefined rank correlation')
                feature_rank_correlations.append(rho)
                npz[f'parent_{parent_id}_shap'] = attributions
            np.savez_compressed(target / f'bootstrap_seed{seed}.npz', **npz)
            model.booster_.save_model(str(target / f'surrogate_seed{seed}.txt'))
            r = {'seed': seed, 'test_ari': float(adjusted_rand_score(orig['test_labels'], yv)),
                 'aligned_old_to_new_class': matching, 'test_contingency': contingency.tolist(),
                 'surrogate': fidelity, 'feature_rank_spearman_by_original_parent': feature_rank_correlations}
            result['replicates'].append(r)
            print(r, flush=True)
    result['artifacts'] = {p.name: digest(p) for p in sorted(target.iterdir())}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('Saved', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--source-result', required=True)
    parser.add_argument('--output', required=True)
    a = parser.parse_args()
    run(a.data_dir, a.source_result, a.output)
