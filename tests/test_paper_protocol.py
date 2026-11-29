"""Test grouped splits, leakage checks, confidence budgets, complexity, and ablation settings."""
import os

import numpy as np
import pytest
import torch

from data import group_split, train_test_split, s1_s2_split
from mvpb import MultiViewMajorityVoteLearner
from mvpb.bounds import paper
from mvpb.util import BOUND_NEEDS

ROOT = os.path.join(os.path.dirname(__file__), "..")


def scalar(x):
    return torch.tensor(x, dtype=torch.float64)


# ------------------------------------------------------------------------------------------ grouped splits
@pytest.mark.parametrize("frac", [0.0, 0.1, 0.5, 0.86, 1.0])
def test_group_split_keeps_groups_whole(frac):
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 300, size=1000)
    a, b = group_split(groups, frac, 7)
    assert len(a) + len(b) == 1000 and len(np.intersect1d(a, b)) == 0
    assert not np.intersect1d(groups[a], groups[b]).size
    assert abs(len(a) - int(1000 * frac)) <= np.bincount(groups).max()
    a2, _ = group_split(groups, frac, 7)
    assert np.array_equal(a, a2)


def test_group_split_singletons_match_requested_size():
    a, b = group_split(np.arange(997), 0.3, 1)
    assert len(a) == int(997 * 0.3)


def test_paper_splits_without_groups_is_the_index_split():
    from experiments.run_experiments import paper_splits
    n = 400
    X = [np.random.default_rng(1).normal(size=(n, 3))]
    y = np.arange(n) % 2
    parts = paper_splits(X, y, 0.2, 5, 0.3, 0.5)
    ids = np.arange(n)
    tr, _, te, _ = train_test_split([ids], y, test_size=0.2, random_state=5)
    lab, _, ul, _ = s1_s2_split(tr, tr[0], s1_size=0.3, random_state=5)
    fit, _, cert, _ = s1_s2_split(lab, lab[0], 0.5, random_state=6)
    for name, ref in [("fit", fit[0]), ("cert", cert[0]), ("test", te[0]), ("unlabeled", ul[0])]:
        assert np.array_equal(parts[name][2], ref)
        assert np.array_equal(parts[name][0][0], X[0][ref])


def test_paper_splits_with_groups_are_group_disjoint():
    from experiments.run_experiments import paper_splits
    rng = np.random.default_rng(3)
    n = 900
    groups = rng.integers(0, 500, size=n)
    X = [rng.normal(size=(n, 2)), rng.normal(size=(n, 4))]
    y = rng.integers(0, 2, size=n)
    parts = paper_splits(X, y, 0.2, 11, 0.4, 0.5, groups=groups)
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not np.intersect1d(groups[parts[a][2]], groups[parts[b][2]]).size
    assert sum(len(p[2]) for p in parts.values()) == n
    for p in parts.values():
        assert np.array_equal(p[0][1], X[1][p[2]]) and np.array_equal(p[1], y[p[2]])


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "data", "PTB-XL-meta", "ptbxl_database.csv"))
                    or not os.path.isdir(os.path.join(ROOT, "data", "PTB-XL-plus")), reason="PTB-XL data not available")
def test_ptb_patient_groups(monkeypatch):
    monkeypatch.chdir(ROOT)
    from experiments.run_experiments import prepare, make_dataset
    ds = make_dataset("ptb")
    np.random.seed(0)
    Xs, y, test_size, groups = prepare(ds, "ovr:13", "paper", return_groups=True)
    assert len(groups) == len(y) == len(Xs[0])
    assert len(np.unique(groups)) < len(groups)          # several ECGs per patient exist
    # the ECG -> patient mapping follows the rows through prepare's split and merge
    _, _, _, groups2 = prepare(ds, "ovr:13", "paper", return_groups=True)
    assert np.array_equal(groups, groups2)


# ------------------------------------------------------------------------------------------ budgets / complexity
@pytest.mark.parametrize("name", [b for b in BOUND_NEEDS if b != "Uniform"])
def test_simultaneous_budget_is_delta_over_three(name):
    rates = dict(g=scalar(.16), e=scalar(.07), d=scalar(.18))
    sizes = dict(g=700, e=700, d=1100)
    simultaneous, _ = paper.objective(name, rates, sizes, scalar(1.2), .05, simultaneous=True)
    per_bound, _ = paper.objective(name, rates, sizes, scalar(1.2), .05 * len(BOUND_NEEDS[name]) / 3)
    assert float(simultaneous) == pytest.approx(float(per_bound), abs=1e-12)
    looser, _ = paper.objective(name, rates, sizes, scalar(1.2), .05, simultaneous=False)
    assert float(looser) <= float(simultaneous) + 1e-12 or len(BOUND_NEEDS[name]) >= 3


@pytest.fixture
def mv_cert():
    rng = np.random.default_rng(5)
    X = [rng.normal(size=(300, 4)), rng.normal(size=(300, 3))]
    y = ((X[0][:, 0] + X[1][:, 0] + .5 * rng.normal(size=300)) > 0).astype(int)
    mv = MultiViewMajorityVoteLearner(nb_estimators=4, nb_views=2, depth=2, used_feature_rate=.5, random_state=0)
    mv.fit([x[:100] for x in X], y[:100])
    return mv, ([x[100:220] for x in X], y[100:220]), [x[220:] for x in X]


@pytest.mark.parametrize("alpha", [1., 1.1, 2.])
def test_hierarchical_complexity(mv_cert, alpha):
    mv, cert, _ = mv_cert
    Q = np.array([[.1, .2, .3, .4], [.25, .25, .4, .1]])
    rho = np.array([.7, .3])
    mv.set_posteriors(torch.tensor(rho), torch.tensor(Q))
    out = mv.bound("TND_inv", version="paper", labeled_data=cert, incl_oob=False, alpha=alpha)

    def div(q, p):
        if alpha == 1:
            return float(np.sum(q * np.log(q / p)))
        return float(np.log(np.sum(q ** alpha * p ** (1 - alpha))) / (alpha - 1))
    within = sum(r * div(q, np.full(4, .25)) for r, q in zip(rho, Q))
    hyper = div(rho, np.full(2, .5))
    assert out[4] == pytest.approx(within, rel=1e-6) and out[5] == pytest.approx(hyper, rel=1e-6)


def test_multiview_disagreement_with_unlabeled(mv_cert):
    mv, cert, unl = mv_cert
    Q = np.array([[.1, .2, .3, .4], [.25, .25, .4, .1]])
    rho = np.array([.6, .4])
    mv.set_posteriors(torch.tensor(rho), torch.tensor(Q))
    out = mv.bound("TND_DIS_inv", version="paper", labeled_data=cert, unlabeled_data=unl, incl_oob=False)
    X_all = [np.concatenate([c, u]) for c, u in zip(cert[0], unl)]
    P = np.array([[est.predict(x) for est in trees] for x, trees in zip(X_all, mv._estimators_views)]).reshape(8, -1)
    w = (rho[:, None] * Q).ravel()
    d = np.einsum("i,j,ijx->", w, w, (P[:, None, :] != P[None, :, :]).astype(float)) / P.shape[1]
    assert out[3] == pytest.approx(d, abs=1e-12)
    assert out[-1] == len(cert[1]) + len(unl[0])


# ------------------------------------------------------------------------------------------ ablation switches
def test_ctnd_joint_constraint_changes_residuals_only():
    rates = dict(g=scalar(.2), e=scalar(.08))
    sizes = dict(g=500, e=500)
    a, ra = paper.objective("C_TND", rates, sizes, scalar(.5))
    b, rb = paper.objective("C_TND", rates, sizes, scalar(.5), ctnd_joint_constraint=True)
    assert float(a) == float(b) and len(ra) == 1 and len(rb) == 2
    assert float(rb[1]) > 0.08 - 0.25          # U_e - 1/4 with U_e >= e_hat


def test_optimizer_options(mv_cert):
    mv, cert, _ = mv_cert
    with pytest.raises(ValueError, match="Uniform"):
        mv.optimize_rho("Uniform", version="paper", labeled_data=cert, incl_oob=False, max_iter=2)
    with pytest.raises(ValueError, match="paper"):
        mv.optimize_rho("PBkl_inv", incl_oob=True, max_iter=2, weight_decay=0.)
    for name, kw in [("PBkl_inv", dict(weight_decay=0.)), ("C_TND", dict(ctnd_joint_constraint=True))]:
        info = {}
        mv.optimize_rho(name, version="paper", labeled_data=cert, incl_oob=False, max_iter=20, optim_info=info, **kw)
        assert info["F_best"] <= min(1., info["F"]) + 1e-15
        raw = mv.bound(name, version="paper", labeled_data=cert, incl_oob=False)
        assert mv.last_raw_bound == pytest.approx(info["F"], abs=1e-11)
        assert len(info["g"]) == (2 if name == "C_TND" else 1)


def test_extra_certificates_are_ordered(mv_cert):
    from experiments.paper_trials import extra_certificates
    mv, cert, unl = mv_cert
    mv.optimize_rho("TND_DIS_inv", version="paper", labeled_data=cert, unlabeled_data=unl, incl_oob=False,
                    max_iter=30, simultaneous=True)
    out = extra_certificates(mv, cert, unl, "TND_DIS_inv", 1., 4)
    assert out["Bound_alpha_1"] <= out["Bound_alpha_1.1"] <= out["Bound_alpha_2"]     # D_alpha >= KL, nondecreasing
    assert out["Bound_union_learners"] >= out["Bound_alpha_1"]                         # smaller delta
    assert out["Bound_per_bound_budget"] <= out["Bound_alpha_1"]                       # 2 statistics: delta/2 > delta/3


# ------------------------------------------------------------------------------------------ legacy regression
def test_legacy_runner_golden_values():
    """Check that the legacy out-of-bag runner preserves its reference outputs on synthetic data."""
    from experiments.run_experiments import run_one
    rng = np.random.default_rng(42)
    X = [rng.normal(size=(3000, 4)), rng.normal(size=(3000, 3))]
    y = ((X[0][:, 0] - X[1][:, 1] + .7 * rng.normal(size=3000)) > 0).astype(int)
    rows = run_one(X, y, .25, 3, .5, 1., dict(n_estimators=8, max_depth=3, max_features=.5),
                   ["PBkl_inv", "C_TND", "TND_DIS_inv"], True, 100, None, 0, lambda m: None)
    got = {(r["Bound_name"], r["View"]): (r["Bound"], r["Risk"]) for r in rows}
    for key, (bound, risk) in GOLDEN.items():
        assert got[key][0] == pytest.approx(bound, abs=1e-9) and got[key][1] == pytest.approx(risk, abs=1e-12)


GOLDEN = {  # Recorded at 21fa445 and verified after the paper protocol was added in 1cefbf5.
    ('PBkl_inv', 'View1'): (0.7131586074829102, 0.30400000000000005),
    ('PBkl_inv', 'View2'): (0.7789649963378906, 0.2666666666666667),
    ('PBkl_inv', 'Concatenated'): (0.6169649958610535, 0.16933333333333334),
    ('PBkl_inv', 'Multiview'): (0.7001996040344238, 0.2386666666666667),
    ('C_TND', 'View1'): (0.9663845241154664, 0.30666666666666664),
    ('C_TND', 'View2'): (0.9993654282956885, 0.2733333333333333),
    ('C_TND', 'Concatenated'): (0.9325567248296522, 0.19333333333333336),
    ('C_TND', 'Multiview'): (0.938070662149576, 0.26),
    ('TND_DIS_inv', 'View1'): (0.9456400871276855, 0.30666666666666664),
    ('TND_DIS_inv', 'View2'): (1.0, 0.2733333333333333),
    ('TND_DIS_inv', 'Concatenated'): (0.8951374292373657, 0.19333333333333336),
    ('TND_DIS_inv', 'Multiview'): (0.9077212810516357, 0.2586666666666667),
}
