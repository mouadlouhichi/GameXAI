#!/usr/bin/env python3
"""Month-centering sensitivity."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .hierarchy import CONTINUOUS, DIRECTIONS, SEED, digest, metrics, month_table, sample_ids


def run(data_dir, source_result, output):
    source_result, output = Path(source_result), Path(output)
    d = json.loads(source_result.read_text())
    files = sorted(Path(data_dir).glob('PRSA_Data_*_20130301-20170228.csv'))
    if {p.name: digest(p) for p in files} != d['sources']:
        raise ValueError('input hash mismatch')
    artifacts = source_result.parent / (source_result.stem + '_artifacts')
    p = artifacts / 'parent_assignments.npz'
    if digest(p) != d['artifacts'][p.name]:
        raise ValueError('parent artifact hash mismatch')
    if output.exists() or output.with_suffix('.npz').exists():
        raise FileExistsError('output exists')
    base = np.load(p, allow_pickle=False)
    train, test = base['train_rows'], base['test_rows']
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    months = df['month'].to_numpy(dtype=int)
    numeric = df[CONTINUOUS].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    numeric = np.where(np.isnan(numeric), base['medians'], numeric)
    month_means = np.stack([numeric[train[months[train] == m]].mean(axis=0) for m in range(1,13)])
    adjusted = numeric - month_means[months - 1]
    scaler = StandardScaler().fit(adjusted[train])
    adjusted = scaler.transform(adjusted).astype(np.float32)
    wind = df['wd'].fillna('MISSING').astype(str).to_numpy()
    x = np.concatenate([adjusted, (wind[:, None] == np.array(DIRECTIONS)).astype(np.float32)], axis=1)
    with threadpool_limits(limits=2):
        fitidx = sample_ids(np.arange(len(train)), 30000, SEED)
        model = KMeans(n_clusters=3, random_state=SEED, n_init=3, max_iter=100).fit(x[train[fitidx]])
        test_labels = model.predict(x[test])
        report = {'scope': 'post-hoc month-centering sensitivity, not full seasonal adjustment',
                  'source_result_sha256': digest(source_result), 'analysis_script_sha256': digest(__file__),
                  'test_n': len(test), 'test_cluster_sizes': np.bincount(test_labels, minlength=3).tolist(),
                  'ari_original_vs_month_centered': float(adjusted_rand_score(base['test_labels'], test_labels)),
                  'test_metrics': metrics(x[test], test_labels, SEED),
                  'test_month_association': month_table(months[test], test_labels, 3)}
    np.savez_compressed(output.with_suffix('.npz'), test_rows=test, adjusted_labels=test_labels,
                        month_means=month_means, scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                        centers=model.cluster_centers_)
    report['arrays_sha256'] = digest(output.with_suffix('.npz'))
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Saved', output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--source-result', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    run(a.data_dir, a.source_result, a.output)
