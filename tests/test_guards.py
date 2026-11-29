"""Tests for the validity guards of the C-tandem / C-bound, the barrier, the binary-only bounds
and the cap of the published bound (fixes B4, I2, I4, I5)."""
import numpy as np
import pytest
import torch

import mvpb.bounds as bounds
from mvpb import MultiViewMajorityVoteLearner, MajorityVoteLearner
from mvpb.bounds.c_bound.c_bound import cbound_value, _cbound_loss
from mvpb.bounds.c_bound.c_tandem_bound import c_tandem_value
from mvpb.bounds.tools import LogBarrierFunction


@pytest.mark.parametrize("r_max,expected_trivial", [(0.49, False), (0.4999999, False), (0.5, True), (0.6, True)])
def test_c_tandem_domain(r_max, expected_trivial):
    v = c_tandem_value(r_max, r_min=0.3, e_max=0.3)
    if expected_trivial:
        assert v == 1.0
    else:
        assert 0.0 <= v <= 1.0


def test_c_tandem_informative_case():
    # (e - r_min^2) / (e - r_min^2 + (1/2 - r_max)^2) with r_max = 0.1, r_min = 0.05, e_max = 0.03
    assert c_tandem_value(0.1, 0.05, 0.03) == pytest.approx(0.0275 / (0.0275 + 0.16))
    # negative variance term (impossible when the bounds hold) -> trivial bound
    assert c_tandem_value(0.3, 0.29, 0.05) == 1.0


@pytest.mark.parametrize("r_max,d_min,trivial", [(0.49, 0.2, False), (0.5, 0.2, True), (0.51, 0.2, True),
                                                 (0.2, 0.5, True), (0.2, 0.7, True)])
def test_cbound_domain(r_max, d_min, trivial):
    v = cbound_value(r_max, d_min)
    if trivial:
        assert v == 1.0
    else:
        assert 0.0 <= v <= 1.0


def test_cbound_informative_and_out_of_range():
    assert cbound_value(0.1, 0.15) == pytest.approx(1 - 0.64 / 0.7)
    # d_min > 2 r_max (1 - r_max) gives a negative value: impossible in binary when the bounds hold -> 1
    assert cbound_value(0.05, 0.3) == 1.0


def test_barrier_keeps_gradient_above_threshold():
    barrier = LogBarrierFunction(100)
    r = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)   # constraint violated
    d = torch.tensor(0.1, dtype=torch.float64)
    loss = _cbound_loss(r, d) + barrier(r - 0.5)
    loss.backward()
    assert r.grad is not None and r.grad.item() > 0       # pushes r back below 1/2
    assert torch.isfinite(loss)
    # old behaviour: r clamped to 1/2 before the barrier -> zero gradient
    r2 = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    r2c = torch.min(torch.tensor(0.5, dtype=torch.float64), r2)
    old = (1.0 - (1.0 - 2.0 * r2c) ** 2 / (1.0 - 2.0 * d)) + barrier(r2c - 0.5)
    old.backward()
    assert r2.grad is not None and r2.grad.item() == 0.0
    # below the threshold the C-bound itself drives the gradient
    r3 = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    (_cbound_loss(r3, d) + barrier(r3 - 0.5)).backward()
    assert r3.grad is not None and r3.grad.item() > 0


def _data(n_classes, n=240, V=2, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, size=n)
    Xs = [rng.normal(size=(n, 5)) + y[:, None] * 0.8 for _ in range(V)]
    return Xs, y


def test_binary_only_bounds_refused_in_multiclass():
    Xs, y = _data(3)
    mv = MultiViewMajorityVoteLearner(nb_estimators=5, nb_views=2, depth=2, used_feature_rate=0.5, random_state=0).fit(Xs, y)
    sv = MajorityVoteLearner(nb_estimators=5, depth=2, used_feature_rate=0.5, random_state=0).fit(Xs[0], y)
    for b in ['DIS', 'DIS_inv', 'Cbound']:
        with pytest.raises(ValueError):
            mv.optimize_rho(b, labeled_data=(Xs, y), incl_oob=False, max_iter=2)
        with pytest.raises(ValueError):
            mv.bound(b, labeled_data=(Xs, y), incl_oob=False)
        with pytest.raises(ValueError):
            sv.optimize_Q(b, labeled_data=(Xs[0], y), incl_oob=False, max_iter=2)
        with pytest.raises(ValueError):
            sv.bound(b, labeled_data=(Xs[0], y), incl_oob=False)
    # multiclass-valid bounds still work
    out = mv.bound('TND_inv', labeled_data=(Xs, y), incl_oob=False)
    assert 0.0 <= out[0] <= 1.0


def test_published_bound_capped_and_raw_kept():
    rng = np.random.default_rng(1)
    n = 200
    y = rng.integers(0, 2, size=n)
    Xs = [rng.normal(size=(n, 4)) for _ in range(2)]      # pure noise: bounds are trivial
    mv = MultiViewMajorityVoteLearner(nb_estimators=4, nb_views=2, depth=1, used_feature_rate=0.5, random_state=0).fit(Xs, y)
    yt = rng.integers(0, 2, size=n)                        # independent labels -> Gibbs risk ~ 1/2
    out = mv.bound('TND_inv', labeled_data=(Xs, yt), incl_oob=False)
    assert out[0] == min(1.0, mv.last_raw_bound)
    assert mv.last_raw_bound > 1.0 and out[0] == 1.0


def test_multiview_cbound_receives_t(monkeypatch):
    seen = {}

    def fake(*args, **kwargs):
        seen['t'] = kwargs.get('t')
        V = len(args[0])
        M = len(args[0][0])
        return [torch.full((M,), 1.0 / M)] * V, torch.full((V,), 1.0 / V), None, 1

    monkeypatch.setattr(bounds.cb, 'optimizeCBound_mv_torch', fake)
    Xs, y = _data(2)
    mv = MultiViewMajorityVoteLearner(nb_estimators=3, nb_views=2, depth=1, used_feature_rate=0.5, random_state=0).fit(Xs, y)
    mv.optimize_rho('Cbound', labeled_data=(Xs, y), incl_oob=False, t=100)
    assert seen['t'] == 100


def test_klinv_gradient_is_zero_when_statistic_is_constant_zero():
    """All voters identical -> disagreement matrix identically 0 -> q = Q^T D Q = 0 for every Q.
    The kl^-1 slope is infinite at q = 0; the gradient must be 0, not inf * 0 = NaN."""
    from mvpb.bounds.tools import klInvFunction, quadratic_stat
    D = torch.zeros(4, 4, dtype=torch.float64)
    theta = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    q = quadratic_stat(D, torch.softmax(theta, 0))
    out = klInvFunction.apply(q, torch.tensor(0.01, dtype=torch.float64), "MAX")
    out.backward()
    assert torch.isfinite(out) and out > 0
    assert torch.all(theta.grad == 0)


def test_tnd_dis_inv_optimisation_with_zero_disagreement():
    """Regression: NUS-WIDE, stumps, 50% labeled -- all 100 stumps of a view were identical and the
    optimisation of TND_DIS_inv crashed (NaN posterior -> assertion in klInvFunction)."""
    rng = np.random.default_rng(0)
    eS = rng.uniform(0.03, 0.08, size=(6, 6))
    eS = (eS + eS.T) / 2
    dS = np.zeros((6, 6))
    Q = bounds.fo.optimizeTND_DIS_inv_torch(eS, dS, torch.tensor(1500.0), torch.tensor(13000.0), "cpu", max_iter=50)
    Q = torch.as_tensor(Q)
    assert torch.all(torch.isfinite(Q)) and abs(float(Q.sum()) - 1.0) < 1e-5
