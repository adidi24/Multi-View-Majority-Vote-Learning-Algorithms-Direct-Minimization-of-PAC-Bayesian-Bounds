"""Observed-sample certificates for a common, independent certification sample.

Uniform voter priors. PBkl/TND/DIS/TND_DIS use the analytic lambda/gamma
envelopes; their _inv variants invert binary kl. Only the latter endpoints
enter the C-bounds. Budgets are split over distinct losses in each bound.
"""
import math

import numpy as np
import torch

from mvpb.util import BOUND_NEEDS, check_binary_only_bound
from .tools import LogBarrierFunction, renyi_divergence
from .cocob_optim import COCOB


def mcallester_gibbs(r_hat, m, complexity, delta=.05):
    """Upper Gibbs-risk certificate, from Pinsker on the single-risk kl event."""
    _check_gibbs_inputs(r_hat, m, complexity, delta)
    b = (complexity + math.log(2*math.sqrt(m)/delta)) / m
    return min(1., r_hat + math.sqrt(b/2))


def catoni_gibbs(r_hat, m, complexity, C, delta=.05):
    """Single-risk certificate for C>0 fixed independently of certification data."""
    _check_gibbs_inputs(r_hat, m, complexity, delta)
    if not math.isfinite(C) or C <= 0:
        raise ValueError("Catoni C must be finite and positive")
    return min(1., math.expm1(-C*r_hat - (complexity-math.log(delta))/m) / math.expm1(-C))


def _check_gibbs_inputs(r_hat, m, complexity, delta):
    if not (0 <= r_hat <= 1 and m >= 1 and complexity >= 0 and 0 < delta < 1):
        raise ValueError("invalid empirical risk, sample size, complexity, or delta")


def check_legacy_options(version, delta, simultaneous):
    if version != "legacy" or delta != 0.05 or simultaneous:
        raise ValueError("use version='paper' for configurable confidence budgets")


class _Endpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, radius, upper):
        x, b = q.item(), radius.item()
        if not (0 <= x <= 1 and b >= 0):
            raise ValueError("invalid empirical probability or kl radius")
        if b == 0:
            p = x
        elif x == 0:
            p = -math.expm1(-b) if upper else 0.
        elif x == 1:
            p = 1. if upper else math.exp(-b)
        else:
            inside, outside = x, float(upper)
            log_x, log_y = math.log(x), math.log1p(-x)
            for _ in range(64):
                mid = (inside + outside) / 2
                if mid == inside or mid == outside:
                    break
                value = x * (log_x - math.log(mid)) + (1-x) * (log_y - math.log1p(-mid))
                if value <= b:
                    inside = mid
                else:
                    outside = mid
            p = outside
        ctx.values = x, b, p, upper
        return q.new_tensor(p)

    @staticmethod
    def backward(ctx, grad):
        x, b, p, upper = ctx.values
        if b == 0:
            return grad, None, None
        if x == 0 or x == 1:
            # At an empirical endpoint all positive-weight voters have the same
            # loss. Its derivative in their logits is zero.
            db = math.exp(-b) if upper and x == 0 else -math.exp(-b) if not upper and x == 1 else 0.
            return grad * 0., grad * db, None
        if p in (0., 1.) or p == x:
            return grad * 0., grad * 0., None
        db = p * (1-p) / (p-x)
        dx = db * (math.log(p) - math.log1p(-p) - math.log(x) + math.log1p(-x))
        return grad * dx, grad * db, None


def objective(name, rates, sizes, complexity, delta=0.05, *, simultaneous=False, disagreement_relation=True,
              ctnd_joint_constraint=False):
    """Raw majorant and signed training residuals. Both C-certificates fall back to 1.

    ctnd_joint_constraint=True (ablation of the historical algorithm) adds the training residual U_e - 1/4 to
    C_TND; it changes the optimisation only, never the certificate."""
    needs = BOUND_NEEDS[name]
    eta = delta / (3 if simultaneous else len(needs))
    if not 0 < delta < 1:
        raise ValueError("delta must be between zero and one")

    def endpoint(key, upper=True):
        n = sizes[key]
        q = rates[key].clamp(0., 1.)
        b = ((1 if key == 'g' else 2) * complexity + math.log(2 * math.sqrt(n) / eta)) / n
        if name.endswith('_inv') or name in ('Cbound', 'C_TND', 'Uniform'):
            return _Endpoint.apply(q, b, upper)
        if upper:
            return q + b + torch.sqrt(b.square() + 2*b*q)
        if q.item() == 0:
            return q * 0
        return (q - torch.sqrt(2*b*q)).clamp_min(0.)

    if name.startswith('PBkl') or name == 'Uniform':
        u = endpoint('g')
        return 2*u, [u-.5]
    if name.startswith('TND_DIS'):
        e, d = endpoint('e'), endpoint('d')
        # These are training heuristics only (the disagreement relation is binary).
        loss = 2*e+d
        residuals = [e-.25]
        if disagreement_relation:
            residuals.append(d-2*(torch.sqrt(e)-e))
        return loss, residuals
    if name.startswith('TND'):
        e = endpoint('e')
        return 4*e, [e-.25]
    u = endpoint('g')
    if name.startswith('DIS'):
        d = endpoint('d', False)
        return 4*u-2*d, [u-.5, d-.5]
    if u.item() >= .5:
        extra = [endpoint('e')-.25] if (name == 'C_TND' and ctnd_joint_constraint) else []
        return u*0+1, [u-.5] + extra
    if name == 'Cbound':
        denom = 1-2*endpoint('d', False)
        if denom.item() <= 0:
            return u*0+1, [u-.5]
        value = 1-(1-2*u).square()/denom
        return (value if value.item() >= 0 else u*0+1), [u-.5]
    e = endpoint('e')
    variance = (e - endpoint('g', False).square()).clamp_min(0.)
    residuals = [u-.5] + ([e-.25] if ctnd_joint_constraint else [])
    return variance / (variance + (.5-u).square()), residuals


class CertificationSample:
    """
    Cache voter rates once.

    Two protocols. Certification sample (incl_oob=False, labeled_data given): every voter and every pair is
    evaluated on the same independent observations. Out-of-bag (incl_oob=True, labeled_data=None): the Gibbs
    loss of each voter on its own out-of-bag sample and the pair losses on the intersection of the two
    out-of-bag samples (Thiemann et al. 2017, Lorenzen et al. 2019, Masegosa et al. 2020); each statistic uses
    the smallest of these sample sizes, and a statistic whose smallest sample is empty only allows the
    trivial certificate. Optional unlabeled data (disagreement) are independent of the voters in both cases.
    """
    def __init__(self, model, name, labeled, unlabeled, oob, device):
        if name not in BOUND_NEEDS:
            raise ValueError(f"unknown paper bound {name!r}")
        if oob:
            if labeled is not None:
                raise ValueError("with incl_oob=True the paper certificates use the out-of-bag samples only (labeled_data=None)")
            self._init_oob(model, name, unlabeled, device)
            return
        if labeled is None:
            raise ValueError("paper bounds require independent labeled_data (incl_oob=False) or incl_oob=True")
        self.oob = False
        X, y = labeled
        check_binary_only_bound(name, np.union1d(model.classes_, y))
        self.multi = hasattr(model, 'nb_views')
        self.views = model.nb_views if self.multi else 1
        self.voters = model.nb_estimators
        m = len(y)
        if m == 0:
            raise ValueError("empty certification sample")
        train_views = model.X_ if self.multi else [model.X_]

        def validate(data, n):
            views = data if self.multi else [data]
            if len(views) != self.views or any(len(view) != n for view in views):
                raise ValueError("inconsistent certification views or sample size")
            if all(np.array_equal(view, train) for view, train in zip(views, train_views)):
                raise ValueError("certification data must be independent of voter fitting data")

        validate(X, m)
        counts = model._data_counts(X, y, incl_oob=False)
        dis, n = counts['dis'], m
        if unlabeled is not None:
            extra = len(unlabeled[0]) if self.multi else len(unlabeled)
            validate(unlabeled, extra)
            if extra:
                dis = dis + model._data_counts(unlabeled, incl_oob=False)['dis']
                n += extra
        self.sizes = dict(g=m, e=m, d=n)
        self.losses = {key: torch.as_tensor(value, dtype=torch.float64, device=device)
                       for key, value in dict(g=counts['err']/m, e=counts['joint']/m, d=dis/n).items()}
        self.name = name

    def _init_oob(self, model, name, unlabeled, device):
        from mvpb.util import safe_divide
        check_binary_only_bound(name, model.classes_)
        self.oob = True
        self.multi = hasattr(model, 'nb_views')
        self.views = model.nb_views if self.multi else 1
        self.voters = model.nb_estimators
        c = model._oob_counts()
        dis, den = c['dis'], c['n2']
        if unlabeled is not None:
            extra = len(unlabeled[0]) if self.multi else len(unlabeled)
            views = unlabeled if self.multi else [unlabeled]
            if len(views) != self.views or any(len(v) != extra for v in views):
                raise ValueError("inconsistent unlabeled views or sample size")
            if extra:
                model._check_independent(unlabeled)      # never the training sample
                dis = dis + model._data_counts(unlabeled, incl_oob=False)['dis']
                den = den + extra
        self.sizes = dict(g=float(np.min(c['n1'])), e=float(np.min(c['n2'])), d=float(np.min(den)))
        self.losses = {key: torch.as_tensor(value, dtype=torch.float64, device=device) for key, value in
                       dict(g=safe_divide(c['err'], c['n1']), e=safe_divide(c['joint'], c['n2']),
                            d=safe_divide(dis, den)).items()}
        self.name = name

    def trivial(self):
        """True when a statistic needed by the bound has an empty (out-of-bag) sample."""
        return any(self.sizes[k] == 0 for k in BOUND_NEEDS[self.name])

    def stats(self, Q, rho, alpha, orders, keys):
        weights = (rho[:, None]*Q).flatten()
        rates = {}
        for key in keys:
            loss = self.losses[key]
            rates[key] = weights @ loss if key == 'g' else weights @ (loss @ weights)
        pi = torch.full_like(rho, 1/self.views)
        prior = torch.full_like(Q[0], 1/self.voters)
        divs = torch.stack([renyi_divergence(q, prior, a) for q, a in zip(Q, orders)])
        return rates, rho @ divs, renyi_divergence(rho, pi, alpha)


def evaluate(model, sample, alpha, delta, simultaneous):
    ref = sample.losses['g']
    if sample.multi:
        Q = ref.new_tensor(np.stack(model.posterior_Qv))
        rho = ref.new_tensor(model.posterior_rho)
    else:
        Q = ref.new_tensor(np.asarray(model.posterior_Q)[None, :])
        rho = ref.new_ones(1)
    if (not torch.isfinite(Q).all() or not torch.isfinite(rho).all() or
            (Q < 0).any() or (rho < 0).any() or (Q.sum(dim=1) <= 0).any() or rho.sum() <= 0):
        raise ValueError("invalid posterior probabilities")
    # Existing float32 uniform posteriors may not sum to exactly one in float64.
    Q = Q / Q.sum(dim=1, keepdim=True)
    rho = rho / rho.sum()
    orders = getattr(model, 'alpha_v', None)
    if orders is not None:
        alpha = model.alpha
    rates, within, hyper = sample.stats(Q, rho, alpha, orders if orders is not None else [alpha]*len(Q), 'ged')
    if sample.trivial():
        raw = torch.ones((), dtype=torch.float64)
    else:
        raw, _ = objective(sample.name, rates, sample.sizes, within+hyper, delta, simultaneous=simultaneous)
    if not torch.isfinite(raw):
        raise FloatingPointError("nonfinite paper certificate")
    model.last_raw_bound = float(raw)
    model.sample_sizes = sample.sizes.copy()
    stats = [float(rates[k]) for k in 'ged'] + [float(within)]
    if sample.multi:
        stats.append(float(hyper))
    return (min(1., float(raw)), *stats, *(sample.sizes[k] for k in 'ged'))


def optimize(model, sample, alpha, delta, simultaneous, iterations, method, t, t_start,
             t_growth, t_interval, learn_orders=False, nupi_kwargs=None, info=None, disagreement_relation=True,
             weight_decay=.05, ctnd_joint_constraint=False, learn_rho=True, learn_q=True, init=None):
    """Identical primal objective for fixed/increasing barriers and Cooper nuPI.

    weight_decay: AdamW weight decay on the logits (not used by COCOB, i.e. C_TND).
    ctnd_joint_constraint: see objective(). info also receives F_best, the smallest objective (= raw
    certificate) met along the iterates, to compare the reported last iterate with the best one.
    learn_rho / learn_q: False keeps that level at its starting weights (the uniform prior, or `init`).
    init: (rho, Q) starting posteriors (warm start); default: the uniform priors (zero logits)."""
    if method not in ('barrier', 'barrier_growing', 'cooper_nupi'):
        raise ValueError(f"unknown constraint method {method!r}")
    if sample.name == 'Uniform':
        raise ValueError("the Uniform bound has nothing to optimise (uniform posteriors)")
    if sample.trivial():
        # empty out-of-bag sample for a needed statistic: only the trivial certificate, posteriors left uniform
        import warnings
        warnings.warn(f"{sample.name}: empty out-of-bag sample for a needed statistic; posteriors left uniform")
        model.clear_posteriors()
        model.sample_sizes = sample.sizes.copy()
        if info is not None:
            info.update(method=method, F=1., g=[], iterations=0, F_best=1.)
        return (list(model.posterior_Qv), model.posterior_rho) if sample.multi else model.posterior_Q
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")
    if method == 'cooper_nupi' and sample.name != 'C_TND':
        raise ValueError("Cooper nuPI is available for C_TND")
    if not math.isfinite(t) or t <= 0 or iterations < 1:
        raise ValueError("positive finite barrier parameter and iterations required")
    if method == 'barrier_growing' and not (0 < t_start <= t and math.isfinite(t_growth) and t_growth > 1 and t_interval >= 1):
        raise ValueError("require 0 < t_start <= t, t_growth > 1 and t_interval >= 1")
    opts = sample.losses['g']
    q = torch.nn.Parameter(opts.new_zeros(sample.views, sample.voters), requires_grad=learn_q)
    h = torch.nn.Parameter(opts.new_zeros(sample.views), requires_grad=learn_rho and sample.multi)
    if init is not None:
        rho0, Q0 = init
        with torch.no_grad():
            Q0 = opts.new_tensor(np.asarray(Q0, dtype=np.float64).reshape(sample.views, sample.voters))
            q.copy_(torch.log(Q0.clamp_min(1e-300)))
            if sample.multi:
                h.copy_(torch.log(opts.new_tensor(np.asarray(rho0, dtype=np.float64)).clamp_min(1e-300)))
    params = [p for p in (q, h) if p.requires_grad]
    if not params:
        # nothing to learn: keep the starting weights
        with torch.no_grad():
            Q, rho = q.softmax(1), h.softmax(0)
            if info is not None:
                info.update(method=method, F=float('nan'), g=[], iterations=0, F_best=float('nan'))
            model.sample_sizes = sample.sizes.copy()
            if sample.multi:
                model.set_posteriors(rho, Q)
                model.alpha_v, model.alpha = None, float(alpha)
                return list(Q), rho
            model.set_posteriors(Q[0])
            return Q[0]
    if learn_orders:
        beta = torch.nn.Parameter(opts.new_zeros(sample.views+1))
        params.append(beta)

    def state():
        Q, rho = q.softmax(1), h.softmax(0)
        if learn_orders:
            a = 1 + beta.exp()
            return Q, rho, a[-1], a[:-1]
        return Q, rho, alpha, [alpha]*sample.views

    best = [math.inf]

    def current():
        rates, within, hyper = sample.stats(*state(), BOUND_NEEDS[sample.name])
        loss, residuals = objective(sample.name, rates, sample.sizes, within+hyper, delta, simultaneous=simultaneous,
                                    disagreement_relation=disagreement_relation,
                                    ctnd_joint_constraint=ctnd_joint_constraint)
        best[0] = min(best[0], float(loss))
        return loss, torch.stack(residuals)

    if sample.name == 'C_TND':
        primal = COCOB(params)
    else:
        primal = torch.optim.AdamW(params, lr=.01 if sample.name == 'Cbound' else .1, weight_decay=weight_decay)
    if method == 'cooper_nupi':
        import cooper
        from .c_bound.c_tandem_bound import make_ctnd_cmp, NUPI_DEFAULTS
        cmp = make_ctnd_cmp(current, 2 if ctnd_joint_constraint else 1, q.device, q.dtype)
        dual = cooper.optim.nuPI(cmp.dual_parameters(), maximize=True, **dict(NUPI_DEFAULTS, **(nupi_kwargs or {})))
        solver = cooper.optim.SimultaneousOptimizer(cmp=cmp, primal_optimizers=primal, dual_optimizers=dual)
    strength = t_start if method == 'barrier_growing' else t
    for i in range(iterations):
        if method == 'cooper_nupi':
            solver.roll()
        else:
            if method == 'barrier_growing' and i and i % t_interval == 0:
                strength = min(t, strength*t_growth)
            primal.zero_grad()
            loss, residuals = current()
            barrier = LogBarrierFunction(strength)
            (loss + sum(barrier(g) for g in residuals)).backward()
            primal.step()
    with torch.no_grad():
        Q, rho, a, orders = state()
        final, residuals = current()
        if not torch.isfinite(final) or not torch.isfinite(residuals).all():
            raise FloatingPointError("nonfinite paper objective after optimization")
        if info is not None:
            info.update(method=method, F=float(final), g=residuals.tolist(), iterations=iterations,
                        F_best=min(1., best[0]))
            if method == 'cooper_nupi':
                info['multipliers'] = cmp.ctnd.multiplier.weight.tolist()
            else:
                info['t_final'] = strength
        model.sample_sizes = sample.sizes.copy()
        if sample.multi:
            model.set_posteriors(rho, Q)
            model.alpha_v = orders.cpu().numpy() if learn_orders else None
            model.alpha = float(a)
            return list(Q), rho
        model.set_posteriors(Q[0])
        return Q[0]
