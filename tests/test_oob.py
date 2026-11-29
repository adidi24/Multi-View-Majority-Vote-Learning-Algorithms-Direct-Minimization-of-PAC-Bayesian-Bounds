"""Tests for the out-of-bag (OOB) statistics (fix B2)."""
import warnings

import numpy as np
import pytest

from mvpb import MultiViewMajorityVoteLearner, MajorityVoteLearner


Y = np.array([0, 1, 0, 1, 0, 1])
# predictions of the voters on the training sample, shape (V=2, M=2, n=6)
PREDS = np.array([[[0, 0, 0, 1, 1, 1],     # view 0, voter 0
                   [1, 1, 0, 1, 0, 0]],    # view 0, voter 1
                  [[0, 1, 1, 1, 0, 1],     # view 1, voter 0
                   [0, 0, 0, 0, 0, 0]]])   # view 1, voter 1
INBAG = np.array([[[1, 1, 0, 0, 0, 0],
                   [0, 0, 1, 1, 0, 0]],
                  [[1, 0, 1, 0, 1, 0],
                   [0, 0, 0, 0, 0, 0]]], dtype=bool)


def _mv_with_known_masks(inbag=INBAG):
    rng = np.random.default_rng(0)
    Xs = [rng.normal(size=(6, 3)) for _ in range(2)]
    mv = MultiViewMajorityVoteLearner(nb_estimators=2, nb_views=2, depth=1, used_feature_rate=0.5, random_state=0).fit(Xs, Y.copy())
    mv._inbag = inbag.copy()
    mv._train_preds = PREDS.copy()
    mv._oob_cache = None
    return mv


def _brute_force(preds, inbag, y):
    V, M, n = preds.shape
    oob = ~inbag
    err = np.zeros((V, M)); n1 = np.zeros((V, M))
    joint = np.zeros((V, V, M, M)); dis = np.zeros((V, V, M, M)); n2 = np.zeros((V, V, M, M))
    for i in range(V):
        for k in range(M):
            for x in range(n):
                if oob[i, k, x]:
                    n1[i, k] += 1
                    err[i, k] += preds[i, k, x] != y[x]
            for j in range(V):
                for l in range(M):
                    for x in range(n):
                        if oob[i, k, x] and oob[j, l, x]:
                            n2[i, j, k, l] += 1
                            joint[i, j, k, l] += (preds[i, k, x] != y[x]) and (preds[j, l, x] != y[x])
                            dis[i, j, k, l] += preds[i, k, x] != preds[j, l, x]
    return err, n1, joint, dis, n2


def test_known_masks_exact_counts():
    mv = _mv_with_known_masks()
    err, n1, joint, dis, n2 = _brute_force(PREDS, INBAG, Y)
    r, n = mv.risks(None, incl_oob=True)
    assert np.array_equal(r, err) and np.array_equal(n, n1)
    J, nJ = mv.multiview_joint_errors(None, incl_oob=True)
    assert np.array_equal(J, joint) and np.array_equal(nJ, n2)
    D, nD = mv.multiview_disagreements(None, incl_oob=True)
    assert np.array_equal(D, dis) and np.array_equal(nD, n2)
    # a few values checked by hand
    assert list(n1.ravel()) == [4, 4, 3, 6] and list(err.ravel()) == [1, 2, 0, 3]
    assert n2[0, 0, 0, 1] == 2 and dis[0, 0, 0, 1] == 2 and joint[0, 0, 0, 1] == 0      # OOB {4,5}
    assert n2[0, 1, 0, 0] == 2 and dis[0, 1, 0, 0] == 0                                  # OOB {3,5}, cross views
    assert n2[0, 1, 1, 0] == 2 and dis[0, 1, 1, 0] == 1                                  # OOB {1,5}
    assert np.array_equal(nJ[1, 0], nJ[0, 1].T) and np.array_equal(D[1, 0], D[0, 1].T)
    # minima used by the bounds
    _, _, ng = mv.mv_risk(None, incl_oob=True)
    _, _, ne = mv.mv_expected_joint_error(None, incl_oob=True)
    _, _, nd = mv.mv_expected_disagreement(None, incl_oob=True)
    assert (ng, ne, nd) == (3, 2, 2)


def test_unlabeled_data_only_added_to_disagreement():
    mv = _mv_with_known_masks()
    rng = np.random.default_rng(1)
    U = [rng.normal(size=(5, 3)) for _ in range(2)]
    D0, n0 = mv.multiview_disagreements(None, incl_oob=True)
    D1, n1 = mv.multiview_disagreements(U, incl_oob=True)
    assert np.array_equal(n1, n0 + 5)
    P = np.array([[est.predict(X) for est in ests] for X, ests in zip(U, mv._estimators_views)])
    for (i, k, j, l) in [(0, 0, 1, 1), (1, 0, 0, 1), (0, 1, 0, 1)]:
        assert D1[i, j, k, l] - D0[i, j, k, l] == np.sum(P[i, k] != P[j, l])
    # the bound uses nd = min(OOB intersections) + |U|
    _, _, nd = mv.mv_expected_disagreement(U, incl_oob=True)
    assert nd == 2 + 5


def test_empty_intersection_gives_trivial_bound():
    inbag = np.zeros_like(INBAG)
    inbag[0, 0, 3:] = True      # OOB(view0, voter0) = {0, 1, 2}
    inbag[1, 0, :3] = True      # OOB(view1, voter0) = {3, 4, 5}  -> empty intersection
    mv = _mv_with_known_masks(inbag)
    J, nJ = mv.multiview_joint_errors(None, incl_oob=True)
    assert nJ.min() == 0
    out = mv.bound('TND_inv', incl_oob=True)
    assert out[0] == 1.0 and mv.sample_sizes['e'] == 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Qv, rho = mv.optimize_rho('TND_inv', incl_oob=True, max_iter=5)
    assert any("empty out-of-bag intersection" in str(x.message) for x in w)
    assert np.allclose(rho, 0.5) and all(np.allclose(q, 0.5) for q in Qv)
    # a bound that does not need pairs is still computed
    out = mv.bound('PBkl_inv', incl_oob=True)
    assert mv.sample_sizes['g'] == 3 and out[0] <= 1.0


def test_bootstrap_independent_of_labels():
    rng = np.random.default_rng(2)
    n = 50
    Xs = [rng.normal(size=(n, 4)) for _ in range(3)]
    y1 = rng.integers(0, 3, size=n)
    y2 = np.zeros(n, dtype=int); y2[:2] = [1, 2]          # very unbalanced: classes missing from most bootstraps
    a = MultiViewMajorityVoteLearner(nb_estimators=7, nb_views=3, depth=2, used_feature_rate=0.5, random_state=5).fit([x.copy() for x in Xs], y1)
    b = MultiViewMajorityVoteLearner(nb_estimators=7, nb_views=3, depth=2, used_feature_rate=0.5, random_state=5).fit([x.copy() for x in Xs], y2)
    assert np.array_equal(a._inbag, b._inbag)
    frac_oob = (~a._inbag).mean()
    assert 0.25 < frac_oob < 0.5      # ~ (1 - 1/n)^n ~ 0.368
    s1 = MajorityVoteLearner(nb_estimators=9, depth=2, used_feature_rate=0.5, random_state=5).fit(Xs[0], y1)
    s2 = MajorityVoteLearner(nb_estimators=9, depth=2, used_feature_rate=0.5, random_state=5).fit(Xs[0], y2)
    assert np.array_equal(s1._inbag, s2._inbag)


def test_single_view_known_masks():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 3))
    sv = MajorityVoteLearner(nb_estimators=2, depth=1, used_feature_rate=0.5, random_state=0).fit(X, Y.copy())
    sv._inbag = INBAG[0].copy()
    sv._train_preds = PREDS[0].copy()
    sv._oob_cache = None
    err, n1, joint, dis, n2 = _brute_force(PREDS[:1], INBAG[:1], Y)
    r, n = sv.risks(None, incl_oob=True)
    assert np.array_equal(r, err[0]) and np.array_equal(n, n1[0])
    J, nJ = sv.joint_errors(None, incl_oob=True)
    assert np.array_equal(J, joint[0, 0]) and np.array_equal(nJ, n2[0, 0])
    D, nD = sv.disagreements(None, incl_oob=True)
    assert np.array_equal(D, dis[0, 0]) and np.array_equal(nD, n2[0, 0])


def test_training_data_refused_in_oob_mode():
    rng = np.random.default_rng(3)
    Xs = [rng.normal(size=(40, 3)) for _ in range(2)]
    y = rng.integers(0, 2, size=40)
    mv = MultiViewMajorityVoteLearner(nb_estimators=3, nb_views=2, depth=1, used_feature_rate=0.5, random_state=0).fit(Xs, y)
    with pytest.raises(ValueError):
        mv.bound('PBkl_inv', labeled_data=(Xs, y), incl_oob=True)
    sv = MajorityVoteLearner(nb_estimators=3, depth=1, used_feature_rate=0.5, random_state=0).fit(Xs[0], y)
    with pytest.raises(ValueError):
        sv.bound('PBkl_inv', labeled_data=(Xs[0], y), incl_oob=True)


def test_oob_gibbs_tracks_test_gibbs_for_deep_trees():
    # With deep trees, the Gibbs risk measured on the training sample is strongly biased downwards
    # (the old protocol), while the OOB estimate is close to the test Gibbs risk.
    rng = np.random.default_rng(4)
    n, n_test = 600, 4000
    def sample(m):
        y = rng.integers(0, 2, size=m)
        Xs = [rng.normal(size=(m, 10)) + 0.35 * y[:, None] for _ in range(3)]
        return Xs, y
    Xs, y = sample(n)
    Xt, yt = sample(n_test)
    mv = MultiViewMajorityVoteLearner(nb_estimators=30, nb_views=3, depth=20, used_feature_rate=0.5, random_state=0).fit(Xs, y)
    _, g_oob, _ = mv.mv_risk(None, incl_oob=True)
    _, g_train, _ = mv.mv_risk((Xs, y), incl_oob=False)
    _, g_test, _ = mv.mv_risk((Xt, yt), incl_oob=False)
    assert abs(g_oob - g_test) < 0.04
    assert g_test - g_train > 0.1
    # the published OOB bound on the Gibbs risk holds on the test Gibbs risk
    out = mv.bound('PBkl_inv', incl_oob=True)
    assert out[0] / 2 >= g_test
