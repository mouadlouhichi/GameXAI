"""Publication-ready attribution figures and paired confidence intervals."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig, out, name):
    for extension in ("png", "pdf"):
        fig.savefig(out / f"{name}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def residual_plot(table, out, name):
    mat = table.pivot(index="feature", columns="parent", values="residual")
    bound = max(abs(mat.to_numpy()).max(), 1e-9)
    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(mat, cmap="coolwarm", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_yticks(range(len(mat)), mat.index)
    ax.set_xticks(range(len(mat.columns)), mat.columns)
    ax.set(xlabel="Parent", title="Parent minus child mean absolute SHAP")
    fig.colorbar(im, ax=ax)
    save(fig, out, name)


def profile_plot(arrays, names, out, name):
    fig, ax = plt.subplots(figsize=(8, 5))
    data = pd.DataFrame(arrays, columns=names).T
    data.columns = [f"Group {i}" for i in range(data.shape[1])]
    data["total"] = data.sum(axis=1)
    data = data.nlargest(12, "total").drop(columns="total").iloc[::-1]
    data.plot.barh(ax=ax, stacked=True)
    ax.set_xlabel("Mean absolute TreeSHAP (raw margin)")
    save(fig, out, name)


def paired_intervals(local):
    paired = []
    for task, df in pd.DataFrame(local).groupby("task"):
        for control in ("lime", "random"):
            for metric in ("delete_drop", "insert_gain", "sparse90") if control == "lime" else ("delete_drop", "insert_gain"):
                delta = (df["tree_" + metric] - df[control + "_" + metric]).to_numpy()
                rng = np.random.default_rng(2026)
                boots = delta[rng.integers(0, len(delta), (5000, len(delta)))].mean(1)
                lo, hi = np.quantile(boots, [.025, .975])
                paired.append(dict(task=task, control=control, metric=metric, n=len(delta),
                                   mean=delta.mean(), lower95=lo, upper95=hi))
    return pd.DataFrame(paired)
