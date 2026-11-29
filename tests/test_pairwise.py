"""Tests for the pairwise (second-order) statistics: matrices and contractions (fix B3)."""
import numpy as np
import pytest
import torch

import mvpb.util as util
from mvpb.bounds.tools import (mv_quadratic_stat, mv_quadratic_stat_numpy, quadratic_stat,
                               kl_inv, KL)
from mvpb.bounds.second_order import tnd_inv, dis_inv
from mvpb.bounds.first_order import tnd_dis_inv


def test_asymmetric_block_example():
    # Block (0,1) = [[0,1],[0,0]], Q_0 = [0.8,0.2], Q_1 = [0.3,0.7]: Q_0^T M Q_1 = 0.8*0.7 = 0.56
    S = np.zeros((2, 2, 2, 2))
    S[0, 1] = [[0., 1.], [0., 0.]]
    Q0, Q1 = np.array([0.8, 0.2]), np.array([0.3, 0.7])
    rho = np.array([0.6, 0.4])
    expected = rho[0] * rho[1] * 0.56
    got_t = mv_quadratic_stat(torch.tensor(S), [torch.tensor(Q0), torch.tensor(Q1)], torch.tensor(rho)).item()
    assert got_t == pytest.approx(expected, abs=1e-12)
    assert mv_quadratic_stat_numpy(S, [Q0, Q1], rho) == pytest.approx(expected, abs=1e-12)
    # previous torch expression: sum(sum(M * Q_i, 0) * Q_j) = 0.14 for this block
    M = torch.tensor(S[0, 1])
    old = torch.sum(torch.sum(M * torch.tensor(Q0), dim=0) * torch.tensor(Q1)).item()
    assert old == pytest.approx(0.14) and abs(old - 0.56) > 0.4
    # float32 posteriors (softmax outputs) are accepted
    got_f32 = mv_quadratic_stat(torch.tensor(S), [torch.tensor(Q0, dtype=torch.float32), torch.tensor(Q1, dtype=torch.float32)],
                                torch.tensor(rho, dtype=torch.float32)).item()
    assert got_f32 == pytest.approx(expected, rel=1e-6)


def _random_problem(seed=0, V=3, M=4, n=60, n_classes=3):
    rng = np.random.default_rng(seed)
    preds = rng.integers(0, n_classes, size=(V, M, n))
    y = rng.integers(0, n_classes, size=n)
    Qs = [rng.dirichlet(np.ones(M)) for _ in range(V)]
    rho = rng.dirichlet(np.ones(V))
    return preds, y, Qs, rho


def test_matrices_against_brute_force():
    preds, y, _, _ = _random_problem()
    V, M, n = preds.shape
    D = util.multiview_disagreements(preds)
    J = util.multiview_joint_errors(preds, y)
    for i in range(V):
        for j in range(V):
            for k in range(M):
                for l in range(M):
                    assert D[i, j, k, l] == np.sum(preds[i, k] != preds[j, l])
                    assert J[i, j, k, l] == np.sum((preds[i, k] != y) & (preds[j, l] != y))
    # block (j, i) is the transpose of block (i, j), and cross-view blocks are not symmetric in general
    assert np.array_equal(D[1, 0], D[0, 1].T)
    assert not np.array_equal(D[0, 1], D[0, 1].T)
    # single-view versions
    assert np.array_equal(util.disagreements(preds[0]), D[0, 0])
    assert np.array_equal(util.joint_errors(preds[0], y), J[0, 0])


def test_chain_against_pointwise_identities():
    # joint error = E_x[(Gibbs error at x)^2]; disagreement = E_x[1 - sum_c p_c(x)^2]
    preds, y, Qs, rho = _random_problem(seed=1, V=4, M=5, n=200, n_classes=4)
    V, M, n = preds.shape
    w = rho[:, None] * np.stack(Qs)                       # (V, M) weights of the voters
    gibbs_x = np.einsum('vm,vmx->x', w, (preds != y[None, None, :]).astype(float))
    e_true = np.mean(gibbs_x ** 2)
    p_c = np.stack([np.einsum('vm,vmx->x', w, (preds == c).astype(float)) for c in range(4)])
    d_true = np.mean(1 - np.sum(p_c ** 2, axis=0))
    J = util.multiview_joint_errors(preds, y) / n
    D = util.multiview_disagreements(preds) / n
    assert mv_quadratic_stat_numpy(J, Qs, rho) == pytest.approx(e_true, abs=1e-12)
    assert mv_quadratic_stat_numpy(D, Qs, rho) == pytest.approx(d_true, abs=1e-12)
    assert mv_quadratic_stat(torch.tensor(J), [torch.tensor(q) for q in Qs], torch.tensor(rho)).item() \
        == pytest.approx(e_true, abs=1e-12)
    # single view
    q = Qs[0]
    gx = (preds[0] != y).astype(float).T @ q
    assert quadratic_stat(torch.tensor(J[0, 0]), torch.tensor(q)).item() == pytest.approx(np.mean(gx ** 2), abs=1e-12)


def test_loss_chain_uses_the_right_contraction():
    preds, y, Qs, rho = _random_problem(seed=2, V=3, M=6, n=500, n_classes=2)
    V, M, n = preds.shape
    J = util.multiview_joint_errors(preds, y) / n
    D = util.multiview_disagreements(preds) / n
    G = (preds != y[None, None, :]).mean(axis=2)          # (V, M) Gibbs risks
    e_true = mv_quadratic_stat_numpy(J, Qs, rho)
    d_true = mv_quadratic_stat_numpy(D, Qs, rho)
    g_true = float(np.sum(rho[:, None] * np.stack(Qs) * G))
    P = [torch.full((M,), 1.0 / M) for _ in range(V)]
    pi = torch.full((V,), 1.0 / V)
    logits_Q = [torch.log(torch.tensor(q)) for q in Qs]
    logit_rho = torch.log(torch.tensor(rho))
    nt = torch.tensor(float(n), dtype=torch.float64)
    div = sum(r * KL(q, np.full(M, 1.0 / M)) for r, q in zip(rho, Qs)) + KL(rho, np.full(V, 1.0 / V))

    # TND_inv (multi-view): loss_e = kl_inv(e, (2 KL + ln(2 sqrt n / delta)) / n)
    _, loss_e = tnd_inv.compute_mv_loss(torch.tensor(J), logits_Q, logit_rho, P, pi, nt, 0.05, alpha=1)
    phi_e = (2 * div + np.log(2 * np.sqrt(n) / 0.05)) / n
    assert loss_e.item() == pytest.approx(kl_inv(e_true, phi_e, "MAX").item(), rel=1e-5)

    # DIS_inv (multi-view): loss_d = kl_inv_min(d, (2 KL + ln(4 sqrt n / delta)) / n)
    _, loss_r, loss_d = dis_inv.compute_mv_loss(torch.tensor(G), torch.tensor(D), logits_Q, logit_rho, P, pi, nt, nt, 0.05, alpha=1)
    phi_d = (2 * div + np.log(4 * np.sqrt(n) / 0.05)) / n
    assert loss_d.item() == pytest.approx(kl_inv(d_true, phi_d, "MIN").item(), rel=1e-5)
    phi_r = (div + np.log(4 * np.sqrt(n) / 0.05)) / n
    assert loss_r.item() == pytest.approx(kl_inv(g_true, phi_r, "MAX").item(), rel=1e-5)

    # TND_DIS_inv (multi-view)
    _, le, ld = tnd_dis_inv.compute_mv_loss(torch.tensor(J), torch.tensor(D), logits_Q, logit_rho, P, pi, nt, nt, 0.05, alpha=1)
    assert le.item() == pytest.approx(kl_inv(e_true, phi_d, "MAX").item(), rel=1e-5)
    assert ld.item() == pytest.approx(kl_inv(d_true, phi_d, "MAX").item(), rel=1e-5)

    # TND_inv (single view)
    q = Qs[1]
    e1 = float(q @ J[1, 1] @ q)
    _, le1 = tnd_inv.compute_loss(torch.tensor(J[1, 1]), torch.log(torch.tensor(q)), torch.full((M,), 1.0 / M), nt, 0.05, alpha=1)
    phi1 = (2 * KL(q, np.full(M, 1.0 / M)) + np.log(2 * np.sqrt(n) / 0.05)) / n
    assert le1.item() == pytest.approx(kl_inv(e1, phi1, "MAX").item(), rel=1e-5)
