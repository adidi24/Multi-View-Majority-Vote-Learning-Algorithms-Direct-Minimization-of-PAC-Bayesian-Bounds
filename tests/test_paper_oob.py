"""Paper certificates on out-of-bag statistics (second protocol of the paper)."""
import warnings

import numpy as np
import pytest
import torch

from mvpb import MultiViewMajorityVoteLearner, MajorityVoteLearner
from mvpb.bounds import paper
from mvpb.util import safe_divide


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = [rng.normal(size=(n, 4)), rng.normal(size=(n, 3))]
    y = ((X[0][:, 0] + X[1][:, 0] + .5 * rng.normal(size=n)) > 0).astype(int)
    return X, y


@pytest.fixture
def mv():
    X, y = _data()
    return MultiViewMajorityVoteLearner(nb_estimators=5, nb_views=2, depth=2, used_feature_rate=.5, random_state=1).fit(X, y)


@pytest.mark.parametrize("name", ["PBkl_inv", "TND_inv", "C_TND", "Cbound"])
def test_oob_certificate_matches_manual_computation(mv, name):
    Q = np.array([[.1, .2, .3, .25, .15], [.3, .3, .1, .2, .1]])
    rho = np.array([.4, .6])
    mv.set_posteriors(torch.tensor(rho), torch.tensor(Q))
    out = mv.bound(name, version="paper", incl_oob=True, simultaneous=True)
    c = mv._oob_counts()
    w = (rho[:, None] * Q).ravel()
    g = w @ safe_divide(c["err"], c["n1"])
    e = w @ safe_divide(c["joint"], c["n2"]) @ w
    d = w @ safe_divide(c["dis"], c["n2"]) @ w
    assert out[1] == pytest.approx(g, abs=1e-12) and out[2] == pytest.approx(e, abs=1e-12) and out[3] == pytest.approx(d, abs=1e-12)
    assert out[-3:] == (np.min(c["n1"]), np.min(c["n2"]), np.min(c["n2"]))
    K = out[4] + out[5]
    raw, _ = paper.objective(name, dict(g=torch.tensor(g), e=torch.tensor(e), d=torch.tensor(d)),
                             dict(g=out[-3], e=out[-2], d=out[-1]), torch.tensor(K, dtype=torch.float64), .05, simultaneous=True)
    assert mv.last_raw_bound == pytest.approx(float(raw), abs=1e-12)


def test_oob_rejects_labeled_data_and_training_rows_as_unlabeled(mv):
    X, y = _data()
    with pytest.raises(ValueError, match="incl_oob"):
        mv.bound("PBkl_inv", version="paper", labeled_data=(X, y), incl_oob=True)
    with pytest.raises(ValueError, match="independent"):
        mv.bound("TND_DIS_inv", version="paper", unlabeled_data=mv.X_, incl_oob=True)


def test_oob_optimisation_reports_its_certificate(mv):
    X, _ = _data(seed=5)
    info = {}
    mv.optimize_rho("TND_DIS_inv", version="paper", incl_oob=True, unlabeled_data=X, max_iter=40, simultaneous=True, optim_info=info)
    mv.bound("TND_DIS_inv", version="paper", incl_oob=True, unlabeled_data=X, simultaneous=True)
    assert mv.last_raw_bound == pytest.approx(info["F"], abs=1e-11)
    assert mv.sample_sizes["d"] == np.min(mv._oob_counts()["n2"]) + len(X[0])


def test_empty_oob_sample_gives_trivial_certificate(mv):
    mv._inbag[0, 0, :] = True              # this voter has no out-of-bag point
    mv._oob_cache = None
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        mv.optimize_rho("PBkl_inv", version="paper", incl_oob=True, max_iter=5)
    assert np.allclose(mv.posterior_rho, .5)
    assert mv.bound("PBkl_inv", version="paper", incl_oob=True)[0] == 1.0


@pytest.mark.parametrize("learner", ["multi", "single"])
def test_grouped_out_of_bag_rows(learner):
    X, y = _data(n=200, seed=3)
    groups = np.repeat(np.arange(80), [3, 2] * 40)[:200]
    if learner == "multi":
        m = MultiViewMajorityVoteLearner(nb_estimators=4, nb_views=2, depth=2, used_feature_rate=.5, random_state=2).fit(X, y, groups=groups)
        bags = m._inbag.reshape(-1, 200)
    else:
        m = MajorityVoteLearner(nb_estimators=4, depth=2, used_feature_rate=.5, random_state=2).fit(np.concatenate(X, 1), y, groups=groups)
        bags = m._inbag
    for bag in bags:
        assert not np.intersect1d(groups[bag], groups[~bag]).size     # a group is entirely in or entirely out
    ungrouped = MajorityVoteLearner(nb_estimators=4, depth=2, used_feature_rate=.5, random_state=2).fit(np.concatenate(X, 1), y)
    assert (bags.sum() >= ungrouped._inbag.sum()) if learner == "single" else True


def test_run_one_oob_protocol():
    from experiments.run_experiments import run_one
    X, y = _data(n=900, seed=7)
    rows = run_one(X, y, .2, 2, .5, 1., dict(n_estimators=6, max_depth=2, max_features=.5), ["PBkl_inv", "TND_DIS_inv", "C_TND"],
                   True, 30, None, 0, lambda m: None, "paper", "barrier", .5, None, protocol="oob")
    mvrows = [r for r in rows if r["View"] == "Multiview"]
    assert {r["Protocol"] for r in rows} == {"oob"} and all(r["n_cert"] == 0 for r in rows)
    assert all(0 < r["n_g"] < r["n_fit"] and 0 <= r["Bound"] <= 1 for r in mvrows)
    assert all(r["n_fit"] == 360 for r in rows)                      # all the labeled rows fit the voters
