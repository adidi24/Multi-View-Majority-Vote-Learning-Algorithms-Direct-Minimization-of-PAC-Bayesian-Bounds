"""Per-voter chi-squared feature selection fitted on the in-bag sample only (fix I7)."""
import os

import numpy as np
import pytest

from mvpb import MultiViewMajorityVoteLearner, MajorityVoteLearner


def _data(seed=0, n=120, d=40):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, size=n)
    X = rng.poisson(1.0, size=(n, d)).astype(float)
    X[:, :5] += 3.0 * y[:, None]            # a few informative (non-negative) features
    return X, y


def test_selector_uses_in_bag_labels_only_single_view():
    X, y = _data()
    Xt, _ = _data(seed=1)
    a = MajorityVoteLearner(nb_estimators=4, depth=3, used_feature_rate=0.5, random_state=3, select_k=6).fit(X, y)
    oob0 = ~a._inbag[0]
    y2 = y.copy()
    y2[oob0] = (y2[oob0] + 1) % 3              # change the labels of the OOB points of voter 0
    b = MajorityVoteLearner(nb_estimators=4, depth=3, used_feature_rate=0.5, random_state=3, select_k=6).fit(X, y2)
    assert np.array_equal(a._inbag, b._inbag)
    t_a, t_b = a._estimators[0], b._estimators[0]
    assert t_a.selector is not None
    assert np.array_equal(t_a.selector.get_support(), t_b.selector.get_support())
    assert np.array_equal(t_a.predict(Xt), t_b.predict(Xt))
    # the voters whose in-bag sample contains a modified label may change; voter 0 never sees them
    assert t_a.selector.transform(X).shape[1] == 6


def test_selector_uses_in_bag_labels_only_multi_view():
    X, y = _data()
    Xs = [X, X[:, ::-1].copy()]
    Xt, _ = _data(seed=2)
    Xts = [Xt, Xt[:, ::-1].copy()]
    a = MultiViewMajorityVoteLearner(nb_estimators=3, nb_views=2, depth=3, used_feature_rate=0.5, random_state=4, select_k=5).fit([x.copy() for x in Xs], y)
    oob = ~a._inbag[1, 0]                     # view 1, voter 0
    y2 = y.copy()
    y2[oob] = (y2[oob] + 2) % 3
    b = MultiViewMajorityVoteLearner(nb_estimators=3, nb_views=2, depth=3, used_feature_rate=0.5, random_state=4, select_k=5).fit([x.copy() for x in Xs], y2)
    ta, tb = a._estimators_views[1][0], b._estimators_views[1][0]
    assert np.array_equal(ta.selector.get_support(), tb.selector.get_support())
    assert np.array_equal(ta.predict(Xts[1]), tb.predict(Xts[1]))


def test_no_selection_by_default():
    X, y = _data()
    a = MajorityVoteLearner(nb_estimators=2, depth=2, used_feature_rate=0.5, random_state=0).fit(X, y)
    assert a._estimators[0].selector is None


@pytest.mark.skipif(not os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "data", "ReutersEN", "reutersEN")),
                    reason="ReutersEN data not available")
def test_reuters_loader_returns_raw_features(monkeypatch):
    root = os.path.join(os.path.dirname(__file__), "..")
    monkeypatch.chdir(root)
    from data.datasets import ReutersEN
    ds = ReutersEN()
    Xs_tr, y_tr, Xs_te, y_te = ds.get_data()
    assert ds.select_chi2 == 1000
    assert all(x.shape[1] > ds.select_chi2 for x in Xs_tr)   # no global selection any more
