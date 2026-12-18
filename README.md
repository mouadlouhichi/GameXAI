# GameXAI

**Game Theory Meets Explainable AI: An Enhanced Approach to Understanding Black Box Models Through Shapley Values**

A Python implementation of cooperative attribution for large-scale clustering. The framework combines K-Means, LightGBM and TreeSHAP to explain air-quality profiles and nested cluster assignments.

## Installation

Python 3.11 or 3.12. On macOS, LightGBM may require `brew install libomp`.

```bash
git clone https://github.com/mouadlouhichi/GameXAI.git
cd GameXAI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
```

## Experiments

```bash
python run.py --download-only
python run.py --mode nested
python run.py --mode full
python run.py --mode flat
python -m pytest -q
```

The default full mode performs random-row and chronological hierarchical evaluation, surrogate fidelity, matched TreeSHAP/LIME/random perturbation tests, seasonal sensitivity and bootstrap refits. Nested mode runs the primary random-row hierarchy. Flat mode evaluates the three-cluster descriptive configuration on complete cases. Each run writes a new output directory; use `--output outputs/custom` for another location.

The official dataset is downloaded automatically and checked against twelve SHA-256 fingerprints. CPU computations use two threads. Outputs include model files, assignments, per-observation attribution arrays, feature profiles, residual tables, confidence intervals, resource measurements and a manifest.

## Structure

```text
GameXAI/
  data/
  docs/
  src/gamexai/
    data.py
    hierarchy.py
    flat.py
    comparison.py
    temporal.py
    blocked.py
    stability.py
    seasonal.py
    faithfulness.py
    numeric_stability.py
    plots.py
    cli.py
  tests/
  requirements.txt
  pyproject.toml
  run.py
```

## Method

The nested design uses three parent clusters and selects two to four children within each parent using training-sample silhouette scores. Ten continuous features and seventeen wind-direction indicators describe each observation. Training medians and scaling parameters are applied to held-out data. A LightGBM surrogate explains each clustering level through assigned-class TreeSHAP in raw-margin units.

The fixed-function hierarchical identity relates the parent attribution average to the size-weighted average over child groups. The residual between separately fitted parent and child functions is measured as a distinct cross-level quantity.

See [experimental protocol](docs/experiment.md) for full settings and interpretation.

## Citation

M. Louhichi, R. Nesmaoui and M. Lazaar, “Game Theory Meets Explainable AI: An Enhanced Approach to Understanding Black Box Models Through Shapley Values,” *International Journal of Advanced Computer Science and Applications*, 16(7), 716–725, 2025. [DOI: 10.14569/IJACSA.2025.0160770](https://doi.org/10.14569/IJACSA.2025.0160770).
