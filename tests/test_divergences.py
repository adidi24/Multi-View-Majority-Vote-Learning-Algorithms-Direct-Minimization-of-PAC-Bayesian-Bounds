"""Tests for the KL and Renyi divergences used in the PAC-Bayesian bounds (fix B1 / I1)."""
import math

import numpy as np
import pytest
import torch

from mvpb.bounds.tools import KL, kl, renyi_divergence, renyi_divergence_numpy


def _independent_kl(q, p):
    return sum(qi * math.log(qi / pi) for qi, pi in zip(q, p) if qi > 0)


def _independent_renyi(q, p, a):
    # D_a(Q||P) = 1/(a-1) log sum_i Q_i^a P_i^(1-a)  (Begin et al. 2016, Def. 7)
    return math.log(sum(qi ** a * pi ** (1 - a) for qi, pi in zip(q, p) if qi > 0)) / (a - 1)


@pytest.fixture(params=[0, 1, 2])
def asym_pair(request):
    rng = np.random.default_rng(request.param)
    q = rng.dirichlet(np.ones(37) * 0.3)
    p = rng.dirichlet(np.ones(37) * 2.0)
    return q, p


def test_kl_direction_numpy_and_torch(asym_pair):
    q, p = asym_pair
    ref = _independent_kl(q, p)
    rev = _independent_kl(p, q)
    assert abs(ref - rev) > 1e-3  # the pair is asymmetric enough to detect a swap
    assert KL(q, p) == pytest.approx(ref, rel=1e-12)
    assert kl(torch.tensor(q), torch.tensor(p)).item() == pytest.approx(ref, rel=1e-10)
    # float32 inputs (softmax outputs in the learners) are promoted to float64
    assert kl(torch.tensor(q, dtype=torch.float32), torch.tensor(p, dtype=torch.float32)).item() \
        == pytest.approx(_independent_kl(q.astype(np.float32).astype(np.float64),
                                         p.astype(np.float32).astype(np.float64)), rel=1e-6)


@pytest.mark.parametrize("a", [1.0001, 1.1, 1.5, 2.0, 5.0])
def test_renyi_matches_independent_formula(asym_pair, a):
    q, p = asym_pair
    ref = _independent_renyi(q, p, a)
    assert renyi_divergence_numpy(q, p, a) == pytest.approx(ref, rel=1e-9)
    assert renyi_divergence(torch.tensor(q), torch.tensor(p), a).item() == pytest.approx(ref, rel=1e-9)
    assert renyi_divergence(torch.tensor(q), torch.tensor(p),
                            torch.tensor([a], dtype=torch.float64)).item() == pytest.approx(ref, rel=1e-9)


def test_renyi_alpha_one_is_kl_and_limit(asym_pair):
    q, p = asym_pair
    k = _independent_kl(q, p)
    assert renyi_divergence_numpy(q, p, 1.0) == pytest.approx(k, rel=1e-12)
    assert renyi_divergence(torch.tensor(q), torch.tensor(p), 1.0).item() == pytest.approx(k, rel=1e-10)
    for eps in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8]:
        d = renyi_divergence_numpy(q, p, 1 + eps)
        assert d >= k - 1e-12
        assert d - k <= 10 * eps * (1 + k) ** 2
    # continuity across the Taylor switch (alpha - 1 = 1e-6)
    below = renyi_divergence_numpy(q, p, 1 + 0.999e-6)
    above = renyi_divergence_numpy(q, p, 1 + 1.001e-6)
    assert below == pytest.approx(above, rel=1e-8)


def test_renyi_nondecreasing_in_alpha_and_above_kl(asym_pair):
    q, p = asym_pair
    alphas = [1.0, 1.00001, 1.001, 1.05, 1.1, 1.3, 2.0, 3.0, 10.0]
    vals = [renyi_divergence_numpy(q, p, a) for a in alphas]
    assert all(v2 >= v1 - 1e-12 for v1, v2 in zip(vals, vals[1:]))
    assert all(v >= 0 for v in vals)


def test_zero_masses_and_uniform_subset():
    # Q uniform on a subset H' of H, P uniform on H: D_alpha = KL = log(|H|/|H'|) for all alpha
    m, k = 20, 5
    p = np.full(m, 1.0 / m)
    q = np.zeros(m)
    q[:k] = 1.0 / k
    expected = math.log(m / k)
    for a in [1.0, 1.00005, 1.1, 2.0, 7.0]:
        assert renyi_divergence_numpy(q, p, a) == pytest.approx(expected, rel=1e-9)
        assert renyi_divergence(torch.tensor(q), torch.tensor(p), a).item() == pytest.approx(expected, rel=1e-9)
    assert KL(q, p) == pytest.approx(expected, rel=1e-12)
    assert kl(torch.tensor(q), torch.tensor(p)).item() == pytest.approx(expected, rel=1e-12)
    # mass of Q where P is zero -> infinite divergence
    assert KL([0.5, 0.5], [1.0, 0.0]) == np.inf
    assert renyi_divergence_numpy([0.5, 0.5], [1.0, 0.0], 1.5) == np.inf


@pytest.mark.parametrize("a", [0.5, 0.99, 0.0])
def test_alpha_below_one_is_refused(a):
    q = np.array([0.2, 0.8])
    p = np.array([0.5, 0.5])
    with pytest.raises(ValueError):
        renyi_divergence_numpy(q, p, a)
    with pytest.raises(ValueError):
        renyi_divergence(torch.tensor(q), torch.tensor(p), a)


def test_gradients_are_finite_and_correct():
    torch.manual_seed(0)
    logits = torch.randn(15, dtype=torch.float64, requires_grad=True)
    prior = torch.full((15,), 1.0 / 15, dtype=torch.float64)
    beta = torch.tensor([-1.0], dtype=torch.float64, requires_grad=True)  # alpha = 1 + exp(beta)

    def f_kl(lg):
        return kl(torch.softmax(lg, 0), prior)

    def f_renyi(lg, b):
        return renyi_divergence(torch.softmax(lg, 0), prior, 1 + torch.exp(b))

    def f_renyi_near_one(lg, b):
        return renyi_divergence(torch.softmax(lg, 0), prior, 1 + torch.exp(b - 16.0))  # Taylor branch

    assert torch.autograd.gradcheck(f_kl, (logits,))
    assert torch.autograd.gradcheck(f_renyi, (logits, beta))
    assert torch.autograd.gradcheck(f_renyi_near_one, (logits, beta))
    out = f_renyi(logits, beta)
    out.backward()
    assert logits.grad is not None and beta.grad is not None
    assert torch.isfinite(logits.grad).all() and torch.isfinite(beta.grad).all()
    assert out.dim() == 0
