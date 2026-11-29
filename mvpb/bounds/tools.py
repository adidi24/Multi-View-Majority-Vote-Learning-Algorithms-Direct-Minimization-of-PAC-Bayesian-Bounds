#-*- coding:utf-8 -*-
""" Tools for bound computation.
Implementation is taken from paper:

Risk Bounds for the Majority Vote: From a PAC-Bayesian Analysis to a Learning Algorithm
by Germain, Lacasse, Laviolette, Marchand and Roy (JMLR 2015)

The file is renamed from the file pac_bound_tools.py
The original documentation for each function is preserved.

Original documentation:
---
Various functions imported by bound computation files pac_bound_{0,1,1p,2,2p}.py.

See the related paper:
Risk Bounds for the Majority Vote: From a PAC-Bayesian Analysis to a Learning Algorithm
by Germain, Lacasse, Laviolette, Marchand and Roy (JMLR 2015)

http://graal.ift.ulaval.ca/majorityvote/ 
"""

import math
import numpy as np
from scipy import optimize

import torch.nn.functional as F

def validate_inputs(empirical_gibbs_risk, empirical_disagreement=None, m=None, KLQP=None, delta=0.05):
    """
    This utility function validates if entry parameters are plausible when computing
    PAC-Bayesian bounds.
    """
    is_valid = [True]
    def handle_error(msg):
        print('INVALID INPUT: ' + msg)
        is_valid[0] = False

    if empirical_gibbs_risk < 0.0 or empirical_gibbs_risk >= 0.5:
        handle_error( 'empirical_gibbs_risk must lies in [0.0,0.5)' )
    if empirical_disagreement is not None:
        if empirical_disagreement < 0.0 or empirical_disagreement >= 0.5:
            handle_error( 'empirical_disagreement must lies in [0.0,0.5)' )
        if empirical_disagreement > 2*empirical_gibbs_risk*(1.0-empirical_gibbs_risk):
            handle_error( 'invalid variance, i.e., empirical_disagreement > 2*empirical_gibbs_risk*(1.0-empirical_gibbs_risk)' )
    if m is not None and m <=0:
        handle_error( 'm must be strictly positive.' )
    if KLQP is not None and KLQP < 0.0:
        handle_error( 'KLQP must be positive.' )
    if delta <= 0.0 or delta >= 0.5:
        handle_error( 'delta must lies in (0.0, 1.0)' )

    return is_valid[0]

def KL(Q, P):
    """
    Compute Kullback-Leibler (KL) divergence KL(Q||P) = sum_i Q_i log(Q_i/P_i)
    between distributions Q (posterior, first argument) and P (prior).
    Terms with Q_i = 0 contribute 0; Q_i > 0 with P_i = 0 gives +inf.
    """
    Q = np.asarray(Q, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    mask = Q > 0.
    if np.any(P[mask] <= 0.):
        return np.inf
    return float(np.sum(Q[mask] * np.log(Q[mask] / P[mask])))


def KL_binomial(q, p):
    """
    Compute the KL-divergence between two Bernoulli distributions of probability
    of success q and p. That is, Q=(q,1-q), P=(p,1-p).
    """
    return KL([q, 1.-q], [p, 1.-p])


def KL_trinomial(q1, q2, p1, p2):
    """
    Compute the KL-divergence between two multinomial distributions (Q and P)
    with three possible events, where Q=(q1,q2,1-q1-q2), P=(p1,p2,1-p1-p2).
    """
    return KL([q1, q2, 1.-q1-q2], [p1, p2,  1.-p1-p2])

def solve_kl_sup(q, right_hand_side):
    """
    find x such that:
        kl( q || x ) = right_hand_side
        x > q
    """
    f = lambda x: KL_binomial(q, x) - right_hand_side

    if f(1.0-1e-9) <= 0.0:
        return 1.0-1e-9
    else:
        return optimize.brentq(f, q, 1.0-1e-11)

def solve_kl_inf(q, right_hand_side):
    """
    find x such that:
        kl( q || x ) = right_hand_side
        x < q
    """
    f = lambda x: KL_binomial(q, x) - right_hand_side

    if f(1e-9) <= 0.0:
        return 1e-9
    else:
        return optimize.brentq(f, 1e-11, q)


import torch

# Below this distance to 1, the Renyi divergence is computed with its second-order
# Taylor expansion around alpha = 1 (the closed form is 0/0 at alpha = 1):
#   D_alpha(Q||P) = KL(Q||P) + (alpha-1)/2 * Var_Q[log(Q/P)] + O((alpha-1)^2).
_RENYI_TAYLOR_EPS = 1e-6


def kl(Q, P):
    """
    Compute KL(Q||P) = sum_i Q_i log(Q_i/P_i) (posterior Q first, prior P second), in torch.

    Note: torch.nn.functional.kl_div(input, target) computes KL(target||exp(input)),
    so the previous F.kl_div(Q.log(), P) returned KL(P||Q). The KL is written
    explicitly here, as in the reference implementations (e.g. Viallard et al.).

    Args:
        Q (torch.Tensor): The posterior distribution.
        P (torch.Tensor): The prior distribution.

    Returns:
        torch.Tensor: 0-dim float64 tensor, KL(Q||P).
    """
    assert Q.size() == P.size(), "Distributions must have the same size"
    Q64, P64 = Q.double(), P.double()
    return torch.sum(torch.special.xlogy(Q64, Q64) - torch.special.xlogy(Q64, P64))


def _check_alpha(alpha):
    if isinstance(alpha, torch.Tensor):
        a = float(alpha.detach().reshape(-1)[0])
    else:
        a = float(np.asarray(alpha, dtype=np.float64).reshape(-1)[0])
    if not a >= 1.0:
        raise ValueError(f"Renyi order alpha must be >= 1 for these PAC-Bayesian bounds, got {a}")
    return a


def renyi_divergence(Q, P, alpha):
    """
    Compute the Renyi divergence D_alpha(Q||P) = 1/(alpha-1) * log sum_i Q_i^alpha P_i^(1-alpha)
    (Begin et al. 2016, Def. 7; van Erven & Harremoes 2014), in torch.

    D_alpha(Q||P) >= KL(Q||P) for alpha >= 1, is nondecreasing in alpha and tends to
    KL(Q||P) when alpha -> 1. alpha = 1 returns KL(Q||P); alpha < 1 raises ValueError.

    Args:
        Q (torch.Tensor): The posterior distribution.
        P (torch.Tensor): The prior distribution.
        alpha (float or torch.Tensor with one element): The Renyi order (>= 1, may require grad).

    Returns:
        torch.Tensor: 0-dim float64 tensor, D_alpha(Q||P).
    """
    assert Q.size() == P.size(), "Distributions must have the same size"
    a = _check_alpha(alpha)
    Q64, P64 = Q.double(), P.double()
    if a == 1.0:
        return kl(Q64, P64)

    if isinstance(alpha, torch.Tensor):
        alpha_t = alpha.double().reshape(())
    else:
        alpha_t = torch.tensor(a, dtype=torch.float64, device=Q64.device)

    mask = Q64 > 0
    # log(Q) on the support of Q only (finite everywhere, so no NaN gradients through where)
    log_q = torch.log(torch.where(mask, Q64, torch.ones_like(Q64)))
    log_ratio = log_q - torch.log(P64)

    if a - 1.0 < _RENYI_TAYLOR_EPS:
        kl_val = torch.sum(torch.where(mask, Q64 * log_ratio, torch.zeros_like(Q64)))
        second = torch.sum(torch.where(mask, Q64 * log_ratio ** 2, torch.zeros_like(Q64)))
        var = second - kl_val ** 2
        return kl_val + 0.5 * (alpha_t - 1.0) * var

    # log sum_i Q_i^alpha P_i^(1-alpha) = log sum_{i: Q_i > 0} exp(log Q_i + (alpha-1) log(Q_i/P_i))
    terms = torch.where(mask, log_q + (alpha_t - 1.0) * log_ratio,
                        torch.full_like(Q64, -float('inf')))
    return torch.logsumexp(terms, dim=0) / (alpha_t - 1.0)


def renyi_divergence_numpy(Q, P, alpha):
    """
    Compute the Renyi divergence D_alpha(Q||P) = 1/(alpha-1) * log sum_i Q_i^alpha P_i^(1-alpha), in numpy.
    Same conventions as `renyi_divergence` (alpha = 1 -> KL(Q||P), alpha < 1 -> ValueError).

    Args:
        Q (np.array): The posterior distribution.
        P (np.array): The prior distribution.
        alpha (float): The Renyi order (>= 1).

    Returns:
        float: D_alpha(Q||P).
    """
    from scipy.special import logsumexp
    assert len(Q) == len(P), "Distributions must have the same size"
    a = _check_alpha(alpha)
    Q = np.asarray(Q, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    if a == 1.0:
        return KL(Q, P)
    mask = Q > 0.
    if np.any(P[mask] <= 0.):
        return np.inf
    log_q = np.log(Q[mask])
    log_ratio = log_q - np.log(P[mask])
    if a - 1.0 < _RENYI_TAYLOR_EPS:
        kl_val = np.sum(Q[mask] * log_ratio)
        var = np.sum(Q[mask] * log_ratio ** 2) - kl_val ** 2
        return float(kl_val + 0.5 * (a - 1.0) * var)
    return float(logsumexp(log_q + (a - 1.0) * log_ratio) / (a - 1.0))

def quadratic_stat(S, Q):
    """
    Pairwise statistic of a (single-view) majority vote: E_{h,h'~Q}[S] = sum_{k,l} Q_k S[k,l] Q_l.

    Args:
        S (torch.Tensor): (M, M) matrix of pairwise empirical rates (joint errors or disagreements),
            S[k, l] being the rate of the pair (voter k, voter l).
        Q (torch.Tensor): (M,) posterior.

    Returns:
        torch.Tensor: 0-dim tensor (dtype of S).
    """
    Q = Q.to(S.dtype)
    return Q @ S @ Q


def mv_quadratic_stat(S, posteriors_Q, posterior_rho):
    """
    Pairwise statistic of a multi-view majority vote:
        E_{v,v'~rho} E_{h~Q_v, h'~Q_v'}[S] = sum_{i,j} rho_i rho_j sum_{k,l} Q_i[k] S[i,j,k,l] Q_j[l].

    Args:
        S (torch.Tensor): (V, V, M, M) tensor, S[i, j, k, l] being the empirical rate of the pair
            (voter k of view i, voter l of view j). The block S[i, j] is not symmetric when i != j.
        posteriors_Q (sequence of torch.Tensor): V posteriors of shape (M,).
        posterior_rho (torch.Tensor): (V,) hyper-posterior.

    Returns:
        torch.Tensor: 0-dim tensor (dtype of S).
    """
    Q = torch.stack(list(posteriors_Q)).to(S.dtype)        # (V, M)
    rho = posterior_rho.to(S.dtype).reshape(-1)             # (V,)
    W = torch.einsum('ik,ijkl,jl->ij', Q, S, Q)              # W[i, j] = Q_i^T S[i, j] Q_j
    return rho @ W @ rho


def quadratic_stat_numpy(S, Q):
    """Numpy version of quadratic_stat: sum_{k,l} Q_k S[k,l] Q_l."""
    Q = np.asarray(Q, dtype=np.float64)
    return float(Q @ np.asarray(S, dtype=np.float64) @ Q)


def mv_quadratic_stat_numpy(S, posteriors_Q, posterior_rho):
    """Numpy version of `mv_quadratic_stat` (used for the final bound evaluation)."""
    Q = np.stack([np.asarray(q, dtype=np.float64) for q in posteriors_Q])
    rho = np.asarray(posterior_rho, dtype=np.float64).reshape(-1)
    W = np.einsum('ik,ijkl,jl->ij', Q, np.asarray(S, dtype=np.float64), Q)
    return float(rho @ W @ rho)


###############################################################################
def kl_inv(q, epsilon, mode, tol=1e-9, nb_iter_max=1000):
    assert mode == "MIN" or mode == "MAX"
    q = torch.tensor(q, dtype=torch.float)
    epsilon = torch.tensor(epsilon, dtype=torch.float)
    assert q >= 0 and q <= 1
    assert epsilon > 0.0

    def kl(p):
        return q * torch.log(q / p) + (1 - q) * torch.log((1 - q) / (1 - p))

    if mode == "MAX":
        p_max = torch.tensor(1.0, dtype=torch.float)
        p_min = q
    else:
        p_max = q
        p_min = torch.tensor(10.0**-9, dtype=torch.float)

    for _ in range(nb_iter_max):
        p = (p_min + p_max) / 2.0

        kl_value = kl(p)
        if torch.allclose(kl_value, epsilon, atol=tol) or (p_max - p_min) / 2.0 < tol:
            return p

        if mode == "MAX" and kl_value > epsilon:
            p_max = p
        elif mode == "MAX" and kl_value < epsilon:
            p_min = p
        elif mode == "MIN" and kl_value > epsilon:
            p_min = p
        elif mode == "MIN" and kl_value < epsilon:
            p_max = p

    return p


class klInvFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, epsilon, mode):
        assert mode == "MIN" or mode == "MAX"
        assert isinstance(q, torch.Tensor) and len(q.shape) == 0
        assert (isinstance(epsilon, torch.Tensor)
                and len(epsilon.shape) == 0 and epsilon > 0.0)
        ctx.save_for_backward(q, epsilon)

        out = kl_inv(q.item(), epsilon.item(), mode)
        out = torch.clamp(out, min=1e-9, max=1.0 - 1e-9)
        ctx.out = out
        ctx.mode = mode
        return out

    @staticmethod
    def backward(ctx, grad_output):
        q, epsilon = ctx.saved_tensors
        grad_q = None
        grad_epsilon = None

        term_1 = (1.0 - q) / (1.0 - ctx.out)
        term_2 = q / ctx.out

        grad_q = torch.log(term_1 / term_2) / (term_1 - term_2)
        # q = 0 or q = 1: the derivative of kl^-1 in q is infinite there. The statistics are
        # weighted means of [0, 1] values under a softmax posterior (all weights > 0), so q = 0
        # (resp. 1) only when every entry is 0 (resp. 1), i.e. q does not depend on the
        # posterior: the chain-rule gradient is exactly 0, while inf * 0 would give NaN
        # (e.g. all voters of a view identical -> disagreement matrix identically 0).
        grad_q = torch.where((q > 0.0) & (q < 1.0), grad_q, torch.zeros_like(grad_q))
        grad_epsilon = 1.0 / (term_1 - term_2)

        return grad_output * grad_q, grad_output * grad_epsilon, None

# References:
# [1] Learning Gaussian Processes by Minimizing PAC-Bayesian
#     Generalization Bounds
#     David Reeb, Andreas Doerr, Sebastian Gerwinn, Barbara Rakitsch, 2018
###############################################################################

class LogBarrierFunction:
    def __init__(self, t=1.0):
        """
        Initialize the LogBarrierFunction with a specified 't' parameter.
        
        Parameters:
        t (float): Controls the steepness and sensitivity of the barrier.
                   Higher values make the barrier more aggressive.
        """
        self.t = t

    def __call__(self, x):
        """
        Compute the log-barrier for a given constraint 'x'.
        
        Parameters:
        x (torch.Tensor): The constraint variable which should be a scalar tensor.
                          Typically, 'x' would be some function of the model's output
                          that you want to constrain.
        
        Returns:
        torch.Tensor: The value of the log-barrier penalty.
        """
        if x <= -1.0 / (self.t ** 2.0):
            return -(1.0 / self.t) * torch.log(-x)
        else:
            # When x is not within the critical region, use a linear approximation to avoid extreme penalties
            return self.t * x - (1.0 / self.t) * math.log(1 / (self.t ** 2.0)) + (1 / self.t)