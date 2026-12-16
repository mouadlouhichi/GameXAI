"""Three-cluster descriptive analysis using ten continuous predictors."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, accuracy_score
from .plots import save
import matplotlib.pyplot as plt

FEATURES = ["PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]


def run(frame, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    clean = frame.drop(columns=["No", "year", "month", "day", "hour", "station", "wd"]).dropna()
    x = clean[FEATURES].to_numpy(dtype=float)
    scaled = StandardScaler().fit_transform(x)
    sample = np.sort(np.random.default_rng(42).choice(len(x), min(10000, len(x)), replace=False))
    results = []
    for n_init in (10, 1):
        for k in (2, 3, 4):
            km = KMeans(k, n_init=n_init, random_state=42, max_iter=300, algorithm="lloyd").fit(scaled)
            labels = km.labels_
            results.append(dict(k=k, n_init=n_init, silhouette=float(silhouette_score(scaled[sample], labels[sample])),
                                davies_bouldin=float(davies_bouldin_score(scaled, labels)),
                                counts=np.bincount(labels, minlength=k).tolist()))
            if k == 3 and n_init == 10:
                reference = km
    labels = reference.labels_
    model = lgb.LGBMClassifier(objective="multiclass", is_unbalance=True, random_state=42,
                               n_jobs=2, verbosity=-1).fit(x, labels)
    explainer = shap.TreeExplainer(model)
    chunks = []
    error = 0.
    for start in range(0, len(x), 20000):
        block = x[start:start+20000]
        values = explainer.shap_values(block)
        if isinstance(values, list):
            values = np.stack(values, axis=-1)
        baseline = np.asarray(explainer.expected_value)
        raw = model.predict(block, raw_score=True)
        error = max(error, float(np.max(abs(values.sum(axis=1) + baseline - raw))))
        chunks.append(values)
    values = np.concatenate(chunks)
    if error > 1e-8:
        raise ValueError("TreeSHAP additivity check failed")
    np.savez_compressed(out/"attributions.npz", source_rows=clean.index.to_numpy(), labels=labels,
                        values=values, expected_value=baseline, centers=reference.cluster_centers_)
    model.booster_.save_model(str(out/"surrogate.txt"))
    pd.DataFrame(results).to_csv(out/"cluster_metrics.csv", index=False)
    pd.DataFrame(abs(values).mean(0), index=FEATURES,
                 columns=["class_0","class_1","class_2"]).to_csv(out/"global_shap.csv")
    show = np.random.default_rng(42).choice(len(x), min(5000, len(x)), replace=False)
    shap.summary_plot([values[show,:,c] for c in range(3)], x[show], feature_names=FEATURES,
                      plot_type="bar", show=False)
    save(plt.gcf(), out, "global_shap")
    local = []
    for c in range(3):
        shap.summary_plot(values[show,:,c], x[show], feature_names=FEATURES, show=False)
        save(plt.gcf(), out, f"cluster_{c}_beeswarm")
        ids = np.flatnonzero(labels == c)
        magnitude = np.abs(values[ids,:,c]).mean(1)
        row = ids[np.argsort(magnitude, kind="stable")[len(ids)//2]]
        shap.force_plot(baseline[c], values[row,:,c], x[row], feature_names=FEATURES,
                        matplotlib=True, show=False)
        save(plt.gcf(), out, f"cluster_{c}_force")
        local.append(dict(cluster=c, source_row=int(clean.index[row]), expected_value=float(baseline[c]),
                          raw_margin=float(baseline[c]+values[row,:,c].sum()),
                          signed_shap=dict(zip(FEATURES, values[row,:,c].tolist()))))
    report = dict(rows=len(x), features=FEATURES, cluster_counts=np.bincount(labels).tolist(),
                  in_sample_accuracy=float(accuracy_score(labels,model.predict(x))),
                  max_additivity_error=error, local=local)
    (out/"summary.json").write_text(json.dumps(report, indent=2))
    return report
