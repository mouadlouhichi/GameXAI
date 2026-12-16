#!/usr/bin/env python3
"""Recompute bootstrap feature-rank stability on numeric features only."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from .hierarchy import digest


def run(source, bootstrap, output):
    source, bootstrap, output = Path(source), Path(bootstrap), Path(output)
    if output.exists():
        raise FileExistsError(output)
    base, boot = json.loads(source.read_text()), json.loads(bootstrap.read_text())
    if boot['source_result_sha256'] != digest(source):
        raise ValueError('wrong bootstrap source')
    base_art = source.parent / (source.stem + '_artifacts')
    boot_art = bootstrap.parent / (bootstrap.stem + '_artifacts')
    for directory, data in [(base_art, base), (boot_art, boot)]:
        for name, h in data['artifacts'].items():
            if digest(directory / name) != h:
                raise ValueError('artifact hash mismatch')
    result = {'scope': 'Parent bootstrap numeric-feature ranking',
              'source_sha256': digest(source), 'bootstrap_sha256': digest(bootstrap),
              'analysis_script_sha256': digest(__file__), 'replicates': []}
    for rep in boot['replicates']:
        a = np.load(boot_art / f"bootstrap_seed{rep['seed']}.npz", allow_pickle=False)
        corr = []
        for i in range(3):
            original = np.load(base_art / f'child_{i}_assignments_and_shap.npz', allow_pickle=False)
            before = np.abs(original['parent_shap']).mean(0)[:10]
            after = np.abs(a[f'parent_{i}_shap']).mean(0)[:10]
            rho = float(spearmanr(before, after).statistic)
            if not np.isfinite(rho):
                raise ValueError('undefined rank correlation')
            corr.append(rho)
        result['replicates'].append({'seed': rep['seed'], 'numeric_feature_rank_rho': corr})
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-result', required=True)
    p.add_argument('--bootstrap-result', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    run(a.source_result, a.bootstrap_result, a.output)
