#
# Implements the C-bound with inverted KL in theorem 6.2 using  rd divergence.
#

from math import sqrt, log
import torch
import torch.nn.functional as F

from ..cocob_optim import COCOB

from mvpb.util import uniform_distribution
from ..tools import (renyi_divergence as rd,
                        mv_quadratic_stat,
                        quadratic_stat,
                        kl,
                        kl_inv,
                        klInvFunction,
                        LogBarrierFunction as lbf)

def C_TND_MV(gibbs_risk, eS, ng, ne, DIV_QP, DIV_rhopi, delta=0.05):
    """ Multi-view C-tandem bound with inverted KL using Rényi divergence  (theorem 6.2)
    
    Args:
        - gibbs_risk(float): The empirical gibbs risk.
        - eS (float): The empirical joint error.
        - ng (int): The number of samples for the risk.
        - ne (int): The number of samples for the joint error.
        - DIV_QP (float): By default, the Rényi divergence between the posterior and the prior.
        - DIV_rhopi (float): By default, the Rényi divergence between the hyper-posterior and the hyper-prior.
        - delta (float): The confidence parameter.
    
    Returns:
        - float: The computed bound.
    """
    phi_r = (DIV_QP + DIV_rhopi + log((4.0 * sqrt(ng)) / delta)) / ng
    phi_e = (2.0*(DIV_QP + DIV_rhopi) + log((4.0 * sqrt(ne)) / delta)) / ne
    
    r_max = float(kl_inv(gibbs_risk, phi_r, "MAX"))
    r_min = float(kl_inv(gibbs_risk, phi_r, "MIN"))
    
    e_max = float(kl_inv(eS, phi_e, "MAX"))
    
    return c_tandem_value(r_max, r_min, e_max)

def C_TND(gibbs_risk, eS, ng, ne, DIV_QP, delta=0.05):
    """ Majority vote C-tandem bound with inverted KL using Rényi divergence  (theorem 6.2)
    
    Args:
        - gibbs_risk(float): The empirical gibbs risk.
        - eS (float): The empirical joint error.
        - ng (int): The number of samples for the risk.
        - ne (int): The number of samples for the joint error.
        - DIV_QP (float): By default, the KL divergence between the posterior and the prior.
        - delta (float): The confidence parameter.
    
    Returns:
        - float: The computed bound.
    """
    phi_r = (DIV_QP + log((4.0 * sqrt(ng)) / delta)) / ng
    phi_e = (2.0*DIV_QP + log((4.0 * sqrt(ne)) / delta)) / ne
    
    r_max = float(kl_inv(gibbs_risk, phi_r, "MAX"))
    r_min = float(kl_inv(gibbs_risk, phi_r, "MIN"))
    
    e_max = float(kl_inv(eS, phi_e, "MAX"))
    
    return c_tandem_value(r_max, r_min, e_max)


def c_tandem_value(r_max, r_min, e_max):
    """
    Empirical C-tandem bound (e_max - r_min^2) / (e_max - r_min^2 + (1/2 - r_max)^2).

    With V = e - R^2 and g = 1/2 - R, the oracle bound V / (V + g^2) increases with V and decreases
    with g^2, so replacing g by 1/2 - r_max is only legitimate when r_max < 1/2 (the theorem assumes
    R < 1/2). Outside this domain, or if the variance term is negative, the trivial bound 1 is returned.
    """
    if not (r_max < 0.5):
        return 1.0
    num = e_max - r_min ** 2
    den = num + (0.5 - r_max) ** 2
    if num < 0.0 or not den > 0.0:
        return 1.0
    return min(1.0, num / den)


def compute_mv_loss(grisks_views, eS_views, posterior_Qv, posterior_rho, prior_Pv, prior_pi, ng, ne, delta, alpha=1.1, alpha_v=None):
    """
     Compute the loss function for the Multi-View Majority Vote Learning algorithm in theorem 6.2

     Args:
        - grisks_views (tensor): A (n_views, n_estimators) tensor of empirical Gibbs risks for each view.
        - eS_views (tensor): A (n_views, n_views, n_estimators, n_estimators) tensor of empirical joint errors for each view.
        - posterior_Qv (list): A list of posterior distributions for each view.
        - posterior_rho (tensor): The hyper-posterior distribution for the views.
        - prior_Pv (list): A list of prior distributions for each view.
        - prior_pi (tensor): The hyper-prior distribution for the weights.
        - ng (int): The number of samples for the risk.
        - ne (int): The number of samples for the joint error.
        - delta (float): The confidence parameter.
        - lamb (float): lambda.
        - alpha (float, optional): The Rényi divergence order. Default is 1.1. (optimizable if alpha_v is not None)
        - alpha_v (list, optional): A list of optimizable Rényi divergence orders for each view. Default is None.


     Returns:
        - tuple: A tuple containing the computed loss value, the gibbs risk constraint and the joint error constraint.

     """
    nb_views = len(grisks_views)
     
    # Apply softmax to ensure that the weights are probability distributions
    log_softmax_posterior_Qv = [F.log_softmax(q, dim=0) for q in posterior_Qv]
    softmax_posterior_Qv = [torch.exp(q) for q in log_softmax_posterior_Qv]
    log_softmax_posterior_rho = F.log_softmax(posterior_rho, dim=0)
    softmax_posterior_rho = torch.exp(log_softmax_posterior_rho)

    # Compute the empirical risk
    emp_risks = [torch.sum(view * q) for view, q in zip(grisks_views, softmax_posterior_Qv)]
    emp_mv_risk = torch.sum(torch.stack(emp_risks) * softmax_posterior_rho)
    
    # Compute the empirical joint error
    eS_mv = mv_quadratic_stat(eS_views, softmax_posterior_Qv, softmax_posterior_rho)

    if alpha_v is not None:
        # Compute the Rényi divergences with view-specific alpha
        DIV_QP = torch.sum(torch.stack([rd(q, p, a)  for q, p, a in zip(softmax_posterior_Qv, prior_Pv, alpha_v)]) * softmax_posterior_rho)
        DIV_rhopi = rd(softmax_posterior_rho, prior_pi, alpha)
    else:
        if alpha != 1:
            # Compute the Rényi divergences
            DIV_QP = torch.sum(torch.stack([rd(q, p, alpha)  for q, p in zip(softmax_posterior_Qv, prior_Pv)]) * softmax_posterior_rho)
            DIV_rhopi = rd(softmax_posterior_rho, prior_pi, alpha)
        else:
            # Compute the KL divergences
            DIV_QP = torch.sum(torch.stack([kl(q, p)  for q, p in zip(softmax_posterior_Qv, prior_Pv)]) * softmax_posterior_rho)
            DIV_rhopi = kl(softmax_posterior_rho, prior_pi)
    
    klinv = klInvFunction.apply
    phi_r = (DIV_QP + DIV_rhopi + torch.log((4.0 * torch.sqrt(ng)) / delta)) / ng
    phi_e = (2.0*(DIV_QP + DIV_rhopi) + torch.log((4.0 * torch.sqrt(ne)) / delta)) / ne
    
    loss_r_max = klinv(emp_mv_risk, phi_r, "MAX")
    loss_r_min = klinv(emp_mv_risk, phi_r, "MIN")

    loss_e_max = klinv(eS_mv, phi_e, "MAX")
    loss_e_min = klinv(eS_mv, phi_e, "MIN")
    
    loss = (loss_e_max - torch.pow(loss_r_min, 2)) / (loss_e_max - torch.pow(loss_r_min, 2) + (0.5- loss_r_max)**2)
    
    # print(f"num: {(loss_e_max - torch.pow(loss_r_min, 2))}")
    # print(f"den: {(loss_e_max - torch.pow(loss_r_min, 2) + (0.5- loss_r_max)**2)}")
    
    # print(f"\t {(loss_e_max - torch.pow(loss_r_min, 2))=} / {(loss_e_min - loss_r_max + 0.25)=} ")
    
        
    return loss, loss_r_max, loss_e_max, loss_r_min, loss_e_min


def optimizeCTND_mv_torch(grisks_views, eS_views, ng, ne, device, max_iter=1000, delta=0.05, eps=10**-9, optimize_alpha=False, alpha=1.1, t=10):
    """
    Optimization using Pytorch for Multi-View Majority Vote Learning Algorithms.

    Args:
        - grisks_views (tensor): A (n_views, n_estimators) tensor of empirical Gibbs risks for each view.
        - eS_views (tensor): A (n_views, n_views, n_estimators, n_estimators) tensor of empirical joint errors for each view.
        - ng (int): The number of samples for the risk.
        - ne (int): The number of samples for the joint error.
        - delta (float, optional): The confidence level. Default is 0.05.
        - eps (float, optional): A small value for convergence criteria. Defaults to 10**-9.
        - optimize_alpha (bool, optional): Whether to optimize the alpha parameter. Default is False.
        - alpha (float, optional): The Rényi divergence order. Default is 1.1 (won't be used if optimize_alpha is True).
        - t (float, optional): The parameter for the log barrier function. Default is 0.0001.

    Returns:
        - tuple: A tuple containing the optimized posterior distributions for each view (posterior_Qv) and the optimized hyper-posterior distribution (posterior_rho).
    """
    
    assert len(grisks_views) == len(eS_views)
    m = len(grisks_views[0])
    v = len(grisks_views)
    log_barrier = lbf(t)
    
    # Initialisation with the uniform distribution
    prior_Pv = [uniform_distribution(m).to(device)]*v
    posterior_Qv = torch.nn.ParameterList([torch.nn.Parameter(prior_Pv[k].clone(), requires_grad=True).to(device) for k in range(v)])
    for p in prior_Pv:
        # We don't need to compute the gradients for the prior
        p.requires_grad = False

    prior_pi = uniform_distribution(v).to(device)
    posterior_rho = torch.nn.Parameter(prior_pi.clone(), requires_grad=True).to(device)
    # We don't need to compute the gradients for the  hyper-prior too
    prior_pi.requires_grad = False
    
    # Convert the empirical risks and joint errors to tensors
    grisks_views = torch.from_numpy(grisks_views).to(device)
    eS_views = torch.from_numpy(eS_views).to(device)
    
    alpha_v = None
    if optimize_alpha:
        # Initialisation of beta with zeros tensor with the size as the number of views, hence alpha starts at 1 + exp(0) = 2
        beta_v_tensor = torch.zeros_like(prior_pi).to(device).requires_grad_()
        beta_v = torch.nn.Parameter(beta_v_tensor)
        
        # For the hyper distributions
        beta_tensor = torch.zeros(1).to(device).requires_grad_()
        beta = torch.nn.Parameter(beta_tensor)
    
        all_parameters = list(posterior_Qv) + [posterior_rho, beta_v, beta]
    else:
        all_parameters = list(posterior_Qv) + [posterior_rho]
        
    # Optimizer
    optimizer = COCOB(all_parameters)
    #optimizer = torch.optim.SGD(all_parameters, lr=0.1, momentum=0.9)
    #scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30,80,150], gamma=0.01)

    prev_loss = float('inf')
    # Optimisation loop
    for i in range(max_iter):
        optimizer.zero_grad()
        
        if optimize_alpha:
            alpha_v = 1 + torch.exp(beta_v)
            alpha = 1 + torch.exp(beta)
    
        # Calculating the loss
        loss, constraint_risk_max, constraint_joint_error_max, constraint_risk_min, constraint_joint_error_min = compute_mv_loss(grisks_views, eS_views, posterior_Qv, posterior_rho, prior_Pv, prior_pi, ng, ne, delta, alpha, alpha_v)
        loss += log_barrier(constraint_joint_error_max-0.25) + log_barrier(constraint_risk_max-0.5)
        loss.backward() # Backpropagation
    
        # torch.nn.utils.clip_grad_norm_(all_parameters, 1.0)
        optimizer.step() # Update the parameters
        #scheduler.step()
        
        # Verify the convergence criteria of the loss
        if torch.abs(prev_loss - loss).item() <= eps:
            print(f"\t Convergence reached after {i} iterations")
            break
    
        prev_loss = loss.item()  # Update the previous loss with the current lossi
        # Optional: Display the loss for monitoring
        # print(f"Iteration: {i},\t Loss: {loss.item()}")

    # After the optimization
    with torch.no_grad():
        softmax_posterior_Qv = [torch.softmax(q, dim=0) for q in posterior_Qv]
        softmax_posterior_rho = torch.softmax(posterior_rho, dim=0)
    return softmax_posterior_Qv, softmax_posterior_rho, alpha_v, alpha



def compute_loss(emp_risks, emp_joint_errors, posterior_Q, prior_P, ng, ne, delta, alpha=1):
    """
     Compute the loss function for the Majority Vote Learning algorithm.

     Args:
        - emp_risks (tensor): A (n_estimators,) tensor of empirical joint errors.
        - emp_joint_errors (tensor): A (n_estimators, n_estimators) tensor of empirical joint errors.
        - posterior_Q (torch.nn.Parameter): The posterior distribution for a view.
        - prior_P (torch.nn.Parameter): The prior distributions for a view.
        - ng (int): The number of samples for the risk.
        - ne (int): The number of samples for the joint error.
        - delta (float): The confidence parameter.
        - alpha (float, optional): The Rényi divergence order. Default is 1 (KL divergence).

    Returns:
        - tensor: The computed loss value.

     """
    # Apply softmax to ensure that the weights are probability distributions
    log_softmax_posterior_Q = F.log_softmax(posterior_Q, dim=0)
    softmax_posterior_Q = torch.exp(log_softmax_posterior_Q)
    
    # Compute the empirical risk
    emp_risk = torch.sum(emp_risks * softmax_posterior_Q)
    
    # Compute the empirical joint error
    emp_joint_error = quadratic_stat(emp_joint_errors, softmax_posterior_Q)

    if alpha != 1:
        # Compute the Rényi divergence
        DIV_QP = rd(softmax_posterior_Q, prior_P, alpha)
    else:
        # Compute the KL divergence
        DIV_QP = kl(softmax_posterior_Q, prior_P)
    
    klinv = klInvFunction.apply
    phi_r = (DIV_QP + torch.log((4.0 * torch.sqrt(ng)) / delta)) / ng
    phi_e = (2.0*DIV_QP + torch.log((4.0 * torch.sqrt(ne)) / delta)) / ne
    
    loss_r_max = klinv(emp_risk, phi_r, "MAX")
    loss_r_min = klinv(emp_risk, phi_r, "MIN")

    loss_e_max = klinv(emp_joint_error, phi_e, "MAX")
    loss_e_min = klinv(emp_joint_error, phi_e, "MIN")
    
    loss = (loss_e_max - torch.pow(loss_r_min, 2)) / (loss_e_max - torch.pow(loss_r_min, 2) + (0.5- loss_r_max)**2)
    
    return loss, loss_r_max, loss_e_max


def optimizeCTND_torch(emp_risks, emp_joint_errors, ng, ne, device, max_iter=1000, delta=0.05, eps=10**-9, alpha=1, t=100):
    """
    Optimize the value of `lambda` using Pytorch for Multi-View Majority Vote Learning Algorithms.

    Args:
        - emp_risks (tensor): A (n_estimators,) tensor of empirical joint errors.
        - emp_joint_errors (tensor): A (n_estimators, n_estimators) tensor of empirical joint errors.
        - ng (int): The number of samples for the risk.
        - ne (int): The number of samples for the joint error.
        - delta (float, optional): The confidence level. Default is 0.05.
        - eps (float, optional): A small value for convergence criteria. Defaults to 10**-9.
        - alpha (float, optional): The Rényi divergence order. Default is 1 (KL divergence).
        - t (float, optional): The parameter for the log barrier function. Default is 0.0001.

    Returns:
        - tuple: The optimized posterior distribution for a view (posterior_Q).
    """
    
    m = len(emp_risks)
    log_barrier = lbf(t)
    
    # Initialisation with the uniform distribution
    prior_P = uniform_distribution(m).to(device)
    posterior_Q = torch.nn.Parameter(prior_P.clone(), requires_grad=True).to(device)
    # We don't need to compute the gradients for the  hyper-prior too
    prior_P.requires_grad = False
    
    # Convert the empirical risks and joint errors to tensors
    emp_risks = torch.tensor(emp_risks).to(device)
    emp_joint_errors = torch.tensor(emp_joint_errors).to(device)
    
    all_parameters = [posterior_Q]
        
    # Optimizer
    optimizer = COCOB(all_parameters)
    #optimizer = torch.optim.SGD(all_parameters, lr=0.1, momentum=0.9)
    #scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30,80,150], gamma=0.01)

    prev_loss = float('inf')
    # Optimisation loop
    for i in range(max_iter):
        optimizer.zero_grad()
    
        # Calculating the loss
        loss, constraint_risk, constraint_joint_error = compute_loss(emp_risks, emp_joint_errors, posterior_Q, prior_P, ng, ne, delta, alpha)
        loss += log_barrier(constraint_risk-0.5) + log_barrier(constraint_joint_error-0.25)
        loss.backward() # Backpropagation
    
        # torch.nn.utils.clip_grad_norm_(all_parameters, 1.0)
        optimizer.step() # Update the parameters
        #scheduler.step()

        # Verify the convergence criteria of the loss
        if torch.abs(prev_loss - loss).item() <= eps:
            print(f"\t Convergence reached after {i} iterations")
            break
    
        prev_loss = loss.item()  # Update the previous loss with the current loss
        # Optional: Display the loss for monitoring
        # print(f"Iteration: {i},\t Loss: {loss.item()}")

    # After the optimization: Apply the softmax to the posterior distribution 
    # to ensure that the weights are probability distributions
    with torch.no_grad():
        softmax_posterior_Q = torch.softmax(posterior_Q, dim=0)
    return softmax_posterior_Q


# ---------------------------------------------------------------------------------------------------------
# Experimental alternative to the log-barrier (for comparison only; optimizeCTND_mv_torch above is unchanged
# and remains the default): Lagrange multipliers updated by the nuPI controller (Sohrabi et al., ICML 2024),
# with the Cooper library.
#
# Same objective F(theta) (compute_mv_loss), same constraints as the barrier of optimizeCTND_mv_torch,
# written g_j(theta) <= 0:
#   g_1 = r_max - 1/2   (barrier term log_barrier(constraint_risk_max - 0.5))
#   g_2 = e_max - 1/4   (barrier term log_barrier(constraint_joint_error_max - 0.25))
# same primal optimizer (COCOB), same initialisation (uniform), same stopping rule. The problem solved is
#   min_theta max_{mu >= 0}  F(theta) + sum_j mu_j g_j(theta).
# ---------------------------------------------------------------------------------------------------------
CTND_CONSTRAINT_NAMES = ("r_max-1/2", "e_max-1/4")
CTND_THRESHOLDS = (0.5, 0.25)
NUPI_DEFAULTS = dict(lr=0.1, Kp=1.0, Ki=1.0, ema_nu=0.0)


def ctnd_constraint_residuals(r_max, e_max):
    """Signed residuals (g_1, g_2) = (r_max - 1/2, e_max - 1/4) of the C-tandem constraints g_j <= 0."""
    return torch.stack([r_max - CTND_THRESHOLDS[0], e_max - CTND_THRESHOLDS[1]])


def make_ctnd_cmp(evaluate, n_constraints, device, dtype):
    """
    Cooper constrained minimisation problem for F and g given by `evaluate()` -> (F, g), with one
    non-negative multiplier per constraint (Lagrangian formulation, dense multiplier initialised at 0).
    """
    import cooper

    class CTNDMultiViewCMP(cooper.ConstrainedMinimizationProblem):
        def __init__(self):
            super().__init__()
            self.ctnd = cooper.Constraint(
                constraint_type=cooper.ConstraintType.INEQUALITY,
                formulation_type=cooper.formulations.Lagrangian,
                multiplier=cooper.multipliers.DenseMultiplier(num_constraints=n_constraints, device=device, dtype=dtype))

        def compute_cmp_state(self):
            loss, g = evaluate()
            return cooper.CMPState(loss=loss, observed_constraints={self.ctnd: cooper.ConstraintState(violation=g)})

    return CTNDMultiViewCMP()


def optimizeCTND_mv_nupi_torch(grisks_views, eS_views, ng, ne, device, max_iter=1000, delta=0.05, eps=10**-9, optimize_alpha=False, alpha=1.1,
                               nupi_kwargs=None, early_stop=True, info=None):
    """
    Same as optimizeCTND_mv_torch, but the constraints are handled with Lagrange multipliers updated by nuPI
    (Cooper, simultaneous primal-dual updates: one COCOB step on theta and one nuPI step on mu per iteration,
    mu projected on mu >= 0) instead of the log-barrier.
    Optional dependency: `pip install cooper-optim` (tested with cooper-optim 1.0.1).

    Args (in addition to those of optimizeCTND_mv_torch, without t):
        - nupi_kwargs (dict, optional): lr, Kp, Ki, ema_nu of the nuPI dual optimizer (default NUPI_DEFAULTS).
        - early_stop (bool, optional): stop when the Lagrangian changes by less than eps (as the barrier loop).
        - info (dict, optional): filled with the final F (before penalisation), the residuals g_j, the
            multipliers mu_j and the number of iterations.

    Returns:
        - tuple: (posterior_Qv, posterior_rho, alpha_v, alpha), as optimizeCTND_mv_torch.
    """
    import cooper

    assert len(grisks_views) == len(eS_views)
    m = len(grisks_views[0])
    v = len(grisks_views)

    # Initialisation with the uniform distribution (as optimizeCTND_mv_torch)
    prior_Pv = [uniform_distribution(m).to(device)]*v
    posterior_Qv = torch.nn.ParameterList([torch.nn.Parameter(prior_Pv[k].clone(), requires_grad=True).to(device) for k in range(v)])
    for p in prior_Pv:
        p.requires_grad = False

    prior_pi = uniform_distribution(v).to(device)
    posterior_rho = torch.nn.Parameter(prior_pi.clone(), requires_grad=True).to(device)
    prior_pi.requires_grad = False

    grisks_views = torch.from_numpy(grisks_views).to(device)
    eS_views = torch.from_numpy(eS_views).to(device)

    alpha_v = None
    if optimize_alpha:
        beta_v = torch.nn.Parameter(torch.zeros_like(prior_pi).to(device).requires_grad_())
        beta = torch.nn.Parameter(torch.zeros(1).to(device).requires_grad_())
        all_parameters = list(posterior_Qv) + [posterior_rho, beta_v, beta]
    else:
        all_parameters = list(posterior_Qv) + [posterior_rho]

    def evaluate():
        """F(theta) before penalisation and residuals g(theta) (the quantities the barrier is applied to)."""
        nonlocal alpha, alpha_v
        if optimize_alpha:
            alpha_v = 1 + torch.exp(beta_v)
            alpha = 1 + torch.exp(beta)
        loss, r_max, e_max, _, _ = compute_mv_loss(grisks_views, eS_views, posterior_Qv, posterior_rho, prior_Pv, prior_pi, ng, ne, delta, alpha, alpha_v)
        return loss, ctnd_constraint_residuals(r_max, e_max)

    primal_optimizer = COCOB(all_parameters)
    with torch.no_grad():
        _, g0 = evaluate()
    # the multiplier lives where the residuals are (kl_inv returns CPU tensors even when the statistics are on GPU)
    cmp = make_ctnd_cmp(evaluate, len(CTND_THRESHOLDS), g0.device, g0.dtype)
    kw = dict(NUPI_DEFAULTS, **(nupi_kwargs or {}))
    dual_optimizer = cooper.optim.nuPI(cmp.dual_parameters(), lr=kw["lr"], Kp=kw["Kp"], Ki=kw["Ki"], ema_nu=kw["ema_nu"], maximize=True)
    constrained_optimizer = cooper.optim.SimultaneousOptimizer(cmp=cmp, primal_optimizers=primal_optimizer, dual_optimizers=dual_optimizer)

    prev_loss = float('inf')
    i = -1
    for i in range(max_iter):
        roll = constrained_optimizer.roll()
        lagrangian = roll.primal_lagrangian_store.lagrangian.item()
        if early_stop and abs(prev_loss - lagrangian) <= eps:
            print(f"\t Convergence reached after {i} iterations")
            break
        prev_loss = lagrangian

    if info is not None:
        with torch.no_grad():
            F_final, g_final = evaluate()
        info.update(method="cooper_nupi", F=float(F_final), g=[float(x) for x in g_final], constraint_names=list(CTND_CONSTRAINT_NAMES),
                    multipliers=cmp.ctnd.multiplier.weight.detach().cpu().tolist(), iterations=i + 1, nupi=kw)

    with torch.no_grad():
        softmax_posterior_Qv = [torch.softmax(q, dim=0) for q in posterior_Qv]
        softmax_posterior_rho = torch.softmax(posterior_rho, dim=0)
    return softmax_posterior_Qv, softmax_posterior_rho, alpha_v, alpha
