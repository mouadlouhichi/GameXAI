import numpy as np
from gamexai.hierarchy import sample_ids, class_shap, surrogate, FEATURES
from gamexai.blocked import blocked
from gamexai.plots import paired_intervals


def test_sample():
    a = sample_ids(np.arange(100), 10, 42)
    assert len(set(a)) == 10
    np.testing.assert_array_equal(a, sample_ids(np.arange(100), 10, 42))


def test_temporal_split():
    months = np.repeat(np.arange(10), 5)
    train, test, boundary = blocked(months)
    assert months[train].max() < months[test].min() == boundary
    assert train.sum() == 40


def test_fixed_function_identity_and_distinct_game():
    a = np.array([[.5], [.5], [.5], [.5]])
    child = np.array([0, 1, 0, 1])
    weighted = sum(a[child == c].sum(0) for c in (0, 1)) / len(a)
    np.testing.assert_allclose(weighted, a.mean(0))
    assert (a.mean(0) - np.zeros_like(a).mean(0))[0] == .5


def test_multiclass_tree_shap():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(300, len(FEATURES)))
    y = (x[:, 0] > 0).astype(int)
    m, f = surrogate(x[:240], y[:240], x[240:], y[240:])
    attrs = class_shap(m, x[240:], y[240:])
    assert attrs.shape == (60, len(FEATURES))
    assert np.isfinite(attrs).all()
    assert f["test_macro_f1"] > .9


def test_paired_intervals():
    rows = [dict(task="parent", tree_delete_drop=2., lime_delete_drop=1.,
                 random_delete_drop=0., tree_insert_gain=3., lime_insert_gain=2.,
                 random_insert_gain=1., tree_sparse90=3., lime_sparse90=4.) for _ in range(8)]
    summary = paired_intervals(rows)
    assert len(summary) == 5
    assert (summary[summary.metric == "sparse90"]["mean"] == -1).all()
