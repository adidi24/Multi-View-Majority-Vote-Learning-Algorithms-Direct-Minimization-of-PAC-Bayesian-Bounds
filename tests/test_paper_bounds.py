"""Regression checks for the paper certificates and both public learner APIs."""
import math

import numpy as np
import pytest
import torch
from scipy.optimize import brentq
from scipy.special import rel_entr

from mvpb import MajorityVoteLearner, MultiViewMajorityVoteLearner
from mvpb.bounds.paper import _Endpoint, objective
from mvpb.util import BOUND_NEEDS


def scalar(x):
    return torch.tensor(x, dtype=torch.float64)


@pytest.mark.parametrize("x", [0., .2, 1.])
@pytest.mark.parametrize("upper", [False, True])
def test_kl_endpoints(x, upper):
    q, b = scalar(x).requires_grad_(), scalar(.17).requires_grad_()
    p = _Endpoint.apply(q, b, upper)
    p.backward()
    if x in (0., 1.):
        expected = (1-math.exp(-.17) if upper else 0.) if x == 0 else (1. if upper else math.exp(-.17))
        assert p.item() == pytest.approx(expected)
        assert math.isfinite(q.grad.item()) and math.isfinite(b.grad.item())
    else:
        def invert(x, b):
            bracket = (x, 1-1e-14) if upper else (1e-14, x)
            return brentq(lambda z: rel_entr(x,z)+rel_entr(1-x,1-z)-b, *bracket)
        assert p.item() == pytest.approx(invert(x,.17), abs=1e-12)
        h = 1e-6
        assert q.grad.item() == pytest.approx((invert(x+h,.17)-invert(x-h,.17))/(2*h))
        assert b.grad.item() == pytest.approx((invert(x,.17+h)-invert(x,.17-h))/(2*h))
    assert _Endpoint.apply(q, scalar(0.), upper).item() == x


@pytest.mark.parametrize("r,d,reference", [
    (.12,.17,.5273789450007899), (.22,.28,.7588705881642491), (.36,.32,.9859531224067501)])
def test_reference_binary_cbound(r,d,reference):
    # Viallard et al. ECML21-PB-CBound fea7674, Seeger metric, m=500, KL=2.
    # Germain et al. majority-vote-bounds d92da79, pac_bound_one with its
    # exact xi(m) replaced by the manuscript's 2 sqrt(m), gives the same result.
    raw, _ = objective("Cbound", dict(g=scalar(r), d=scalar(d)), dict(g=500,d=500),scalar(2.))
    assert float(raw) == pytest.approx(reference, abs=2e-9)


@pytest.mark.parametrize("name", BOUND_NEEDS)
def test_corollaries_independent_oracle(name):
    rates = dict(g=.16,e=.07,d=.18)
    sizes = dict(g=700,e=700,d=1100)
    k, eta = 1.2, .05/len(BOUND_NEEDS[name])
    def end(key, upper=True):
        x, n = rates[key], sizes[key]
        b = ((1 if key=='g' else 2)*k+math.log(2*math.sqrt(n)/eta))/n
        if name.endswith('_inv') or name in ('Uniform','Cbound','C_TND'):
            interval = (x, 1-1e-12) if upper else (1e-12, x)
            return brentq(lambda z: rel_entr(x,z)+rel_entr(1-x,1-z)-b, *interval)
        if upper:
            lam = 2/(1+math.sqrt(1+2*x/b))
            return (x+b/lam)/(1-lam/2)
        gamma = math.sqrt(2*b/x)
        return max(0., (1-gamma/2)*x-b/gamma)
    r, e, d = end('g'), end('e'), end('d',False)
    var = max(0., e-end('g',False)**2)
    expected = dict(Uniform=2*r, PBkl=2*r, TND_DIS=2*e+end('d'), TND=4*e,
                    DIS=4*r-2*d, Cbound=1-(1-2*r)**2/(1-2*d), C_TND=var/(var+(.5-r)**2))
    raw, _ = objective(name,{k:scalar(v) for k,v in rates.items()},sizes,scalar(k))
    assert float(raw) == pytest.approx(expected[name.removesuffix('_inv')],abs=1e-10)


@pytest.mark.parametrize("risk", [.5,.38])
def test_ctandem_fallback_and_old_negative_denominator(risk):
    raw, residuals = objective("C_TND",dict(g=scalar(risk), e=scalar(.1444)),
                               dict(g=300,e=300),scalar(0.))
    assert len(residuals) == 1
    assert float(raw) == pytest.approx(1. if risk == .5 else .99924, abs=1e-5)


@pytest.fixture
def fitted():
    rng = np.random.default_rng(17)
    X = rng.normal(size=(200,3))
    y = (X[:,0] > 0).astype(int)
    args = dict(nb_estimators=3,depth=3,used_feature_rate=.5)
    sv = MajorityVoteLearner(**args).fit(X[:60],y[:60])
    mv = MultiViewMajorityVoteLearner(**args,nb_views=1).fit([X[:60]],y[:60])
    return sv,mv,X[60:],y[60:]


@pytest.mark.parametrize("method", ["barrier", "barrier_growing", "cooper_nupi"])
def test_public_paths(fitted, method):
    if method == "cooper_nupi":
        pytest.importorskip("cooper")
    sv,mv,X,y = fitted
    for name in (['C_TND'] if method=='cooper_nupi' else BOUND_NEEDS):
        values = []
        for model, data, fit in [(sv,X,sv.optimize_Q),(mv,[X],mv.optimize_rho)]:
            args = dict(version="paper",labeled_data=(data,y),incl_oob=False,alpha=1.1,simultaneous=True)
            if name != "Uniform":
                info = {}
                fit(name, **args, max_iter=3, constraint_method=method, t_start=2., t_growth=2.,
                    t_interval=1, optim_info=info)
                if method=='barrier_growing':
                    assert info['t_final']==8.
                if method=='cooper_nupi':
                    assert len(info['multipliers'])==1 and info['multipliers'][0]>=0.
            result = model.bound(name, **args)
            assert 0 <= result[0] <= 1 and np.isfinite(result).all()
            if name != "Uniform":
                assert model.last_raw_bound == pytest.approx(info['F'],abs=1e-11)
            assert result[-3:] == (len(y),)*3
            values.append(result[0])
        assert values[0] == pytest.approx(values[1],abs=1e-9)


@pytest.mark.parametrize("name,key,loss,reference", [
    ("PBkl_inv","g",.12,.37909695789217956), ("TND_inv","e",.04,.377201784849167)])
def test_single_loss_author_references(name,key,loss,reference):
    raw, _ = objective(name,{key:scalar(loss)},{key:500},scalar(2.))
    assert float(raw) == pytest.approx(reference,abs=2e-9)


def test_paper_split_uses_fit_only_statistics():
    from experiments.run_experiments import run_one
    rng = np.random.default_rng(10)
    x = rng.normal(size=(160,4))
    x[::7,0] = np.nan
    x[:,1] = 1.
    rows = run_one([x], np.arange(len(x))%2, .2, 3, .75, 1.,
                   dict(n_estimators=2,max_depth=2,max_features=.5),
                   ["Uniform","Cbound"],True,2,None,0,lambda msg: None,
                   "paper","barrier_growing",.5,.5)
    assert len(rows) == 6
    assert all(r["n_fit"] == r["n_cert"] == r["n_g"] == r["n_e"] == 48 for r in rows)
    assert all(r["n_d"] == 80 for r in rows if r["Bound_name"] == "Cbound")


def test_appendix_gibbs_certificates():
    from mvpb.bounds.paper import catoni_gibbs, mcallester_gibbs
    assert mcallester_gibbs(.15, 400, 2.) == pytest.approx(.15 + math.sqrt((2+math.log(800))/800))
    assert catoni_gibbs(.15, 400, 2., 1.3) == pytest.approx(
        (1-math.exp(-1.3*.15-(2+math.log(20))/400))/(1-math.exp(-1.3)))
    with pytest.raises(ValueError):
        catoni_gibbs(.15, 400, 2., 0.)


def test_neural_leaf_mixture():
    from mvpb.deepTree import DeepTree
    tree = DeepTree(depth=2, n_in_feature=1, used_feature_rate=.4, n_class=2)
    with torch.no_grad():
        tree.pi.copy_(torch.tensor([[-1., 2.]]).expand_as(tree.pi))
    expected = torch.softmax(tree.pi[0], 0)
    assert torch.allclose(tree(torch.ones(3,1)).exp(), expected.expand(3,2))


def test_multiview_joint_error_and_multiclass_guard():
    rng = np.random.default_rng(2)
    X = [rng.normal(size=(240,4)) for _ in range(2)]
    y = np.arange(240) % 3
    mv = MultiViewMajorityVoteLearner(nb_estimators=3,nb_views=2,depth=2,used_feature_rate=.5)
    mv.fit([v[:70] for v in X], y[:70])
    cert = ([v[70:] for v in X], y[70:])
    Q = torch.tensor([[.2,.7,.1],[.1,.4,.5]], dtype=torch.float64)
    rho = torch.tensor([.3,.7],dtype=torch.float64)
    mv.set_posteriors(rho,Q)
    args = dict(version="paper", labeled_data=cert, incl_oob=False)
    err = np.array([[est.predict(v) != cert[1] for est in trees]
                    for v,trees in zip(cert[0],mv._estimators_views)])
    z = np.einsum('v,vi,vij->j', rho.numpy(), Q.numpy(), err)
    result = mv.bound("C_TND", **args)
    assert result[1] == pytest.approx(z.mean())
    assert result[2] == pytest.approx(np.mean(z**2))
    for name in ('DIS','DIS_inv','Cbound'):
        with pytest.raises(ValueError,match="binary"):
            mv.bound(name, **args)


def test_rejects_oob_and_training_rows(fitted):
    sv,_,X,y = fitted
    with pytest.raises(ValueError,match="incl_oob"):
        sv.bound("C_TND",version="paper",labeled_data=(X,y))
    with pytest.raises(ValueError,match="independent"):
        sv.bound("C_TND",version="paper",labeled_data=(sv.X_,sv.y_),incl_oob=False)


def test_cached_vote_diagnostics_preserve_negative_labels_and_ties():
    from experiments.paper_trials import VoteDiagnostics
    from mvpb.util import mv_preds
    class Fixed:
        def __init__(self, labels):
            self.labels = np.asarray(labels)
        def predict(self, x):
            return self.labels
    trees = [[Fixed([-2,7,7]),Fixed([7,-2,7])],[Fixed([7,7,-2]),Fixed([-2,-2,7])]]
    y = np.array([-2,7,3])
    d = VoteDiagnostics(trees,[None,None],y)
    predictions = np.stack([t.labels for group in trees for t in group])
    for rho in [np.array([.5,.5]),np.array([.1,.9])]:
        q = np.array([[.5,.5],[.5,.5]])
        w = (rho[:,None]*q).ravel()
        z = w @ (predictions != y)
        risk,g,e = d.evaluate(q,rho)
        assert risk == 1-np.mean(mv_preds(w,predictions.copy()) == y)
        assert np.allclose([g,e],[z.mean(),np.mean(z*z)],atol=1e-14)


def test_disagreement_ablation_only_changes_residuals():
    rates = dict(e=scalar(.04),d=scalar(.34))
    for name in ('TND_DIS','TND_DIS_inv'):
        args = name,rates,dict(e=1000,d=1400),scalar(.2)
        first,g = objective(*args)
        second,h = objective(*args,disagreement_relation=False)
        assert first.item() == second.item()
        assert len(g)==2 and len(h)==1 and torch.equal(g[0],h[0])
