"""Multi-view C-tandem optimisation: log-barrier vs Lagrange multipliers updated by nuPI (Cooper)."""
import numpy as np
import pytest
import torch

import mvpb.bounds as bounds
from mvpb.bounds.c_bound import c_tandem_bound as ct
from mvpb.bounds.tools import kl_inv, kl
from mvpb.util import uniform_distribution

cooper = pytest.importorskip("cooper")


def _stats(seed=0, V=3, M=5, n=300, base=0.25):
    """Gibbs risks and joint errors computed from simulated 0/1 error indicators (so they are consistent)."""
    rng = np.random.default_rng(seed)
    p = np.clip(base + 0.1 * rng.standard_normal((V, M)), 0.02, 0.98)
    common = rng.uniform(size=n)
    E = (0.5 * rng.uniform(size=(V, M, n)) + 0.5 * common[None, None, :] < p[:, :, None]).astype(float)
    grisks = E.mean(axis=2)
    eS = np.einsum("vmi,wki->vwmk", E, E) / n
    return grisks, eS, torch.tensor(float(n), dtype=torch.float64), torch.tensor(float(n), dtype=torch.float64)


def _evaluate_factory(grisks, eS, ng, ne, logits_Q, logits_rho, alpha=1):
    V, M = grisks.shape
    prior_Pv = [uniform_distribution(M)] * V
    prior_pi = uniform_distribution(V)
    g_t, e_t = torch.from_numpy(grisks), torch.from_numpy(eS)

    def evaluate():
        loss, r_max, e_max, _, _ = ct.compute_mv_loss(g_t, e_t, logits_Q, logits_rho, prior_Pv, prior_pi, ng, ne, 0.05, alpha, None)
        return loss, ct.ctnd_constraint_residuals(r_max, e_max)
    return evaluate


def test_same_objective_and_residuals_for_both_methods():
    grisks, eS, ng, ne = _stats()
    rng = np.random.default_rng(1)
    logits_Q = [torch.tensor(rng.standard_normal(grisks.shape[1]), dtype=torch.float32) for _ in range(grisks.shape[0])]
    logits_rho = torch.tensor(rng.standard_normal(grisks.shape[0]), dtype=torch.float32)
    evaluate = _evaluate_factory(grisks, eS, ng, ne, logits_Q, logits_rho)

    # the barrier loop of optimizeCTND_mv_torch penalises log_barrier(r_max - 0.5) and log_barrier(e_max - 0.25)
    # of compute_mv_loss; evaluate() returns the same F and these two arguments
    F_barrier, g_barrier = evaluate()
    cmp = ct.make_ctnd_cmp(evaluate, 2, "cpu", g_barrier.dtype)
    state = cmp.compute_cmp_state()                                 # what Cooper receives
    (constraint, cstate), = state.observed_constraints.items()
    assert torch.equal(state.loss, F_barrier)
    assert torch.equal(cstate.violation, g_barrier)

    # and both agree with the evaluation of the certificate (C_TND_MV with float divergences)
    Q = [torch.softmax(q, 0) for q in logits_Q]
    rho = torch.softmax(logits_rho, 0)
    risk = float(sum(rho[v] * torch.sum(torch.from_numpy(grisks[v]) * Q[v]) for v in range(len(Q))))
    joint = float(bounds.tools.mv_quadratic_stat(torch.from_numpy(eS), Q, rho))
    div_qp = float(sum(rho[v] * kl(Q[v], uniform_distribution(len(Q[v]))) for v in range(len(Q))))
    div_rp = float(kl(rho, uniform_distribution(len(rho))))
    phi_r = (div_qp + div_rp + np.log(4.0 * np.sqrt(float(ng)) / 0.05)) / float(ng)
    r_max = float(kl_inv(risk, phi_r, "MAX"))
    assert abs(float(g_barrier[0]) - (r_max - 0.5)) < 1e-6
    if r_max < 0.5:
        cert = bounds.cb.C_TND_MV(risk, joint, float(ng), float(ne), div_qp, div_rp)
        assert abs(float(F_barrier) - cert) < 1e-5


@pytest.mark.parametrize("base", [0.25, 0.47])
def test_nupi_runs_and_multipliers_are_nonnegative(base):
    grisks, eS, ng, ne = _stats(base=base)
    info = {}
    Qv, rho, _, _ = ct.optimizeCTND_mv_nupi_torch(grisks, eS, ng, ne, "cpu", max_iter=200, alpha=1, early_stop=False, info=info)
    assert all(torch.isfinite(q).all() and abs(float(q.sum()) - 1) < 1e-5 for q in Qv)
    assert abs(float(rho.sum()) - 1) < 1e-5
    assert info["iterations"] == 200 and len(info["g"]) == 2 and np.isfinite(info["F"])
    assert min(info["multipliers"]) >= 0.0


def test_option_only_for_ctnd():
    from mvpb import MultiViewMajorityVoteLearner
    rng = np.random.default_rng(0)
    Xs = [rng.normal(size=(80, 4)), rng.normal(size=(80, 3))]
    y = (Xs[0][:, 0] + Xs[1][:, 0] > 0).astype(int)
    mv = MultiViewMajorityVoteLearner(nb_estimators=3, nb_views=2, depth=2, used_feature_rate=0.5, random_state=0).fit(Xs, y)
    with pytest.raises(ValueError):
        mv.optimize_rho("PBkl_inv", incl_oob=True, max_iter=5, constraint_method="cooper_nupi")
    with pytest.raises(ValueError):
        mv.optimize_rho("C_TND", incl_oob=True, max_iter=5, constraint_method="penalty")
    info = {}
    mv.optimize_rho("C_TND", incl_oob=True, max_iter=20, constraint_method="cooper_nupi", optim_info=info)
    assert info.get("method") == "cooper_nupi" or mv.sample_sizes["e"] == 0
