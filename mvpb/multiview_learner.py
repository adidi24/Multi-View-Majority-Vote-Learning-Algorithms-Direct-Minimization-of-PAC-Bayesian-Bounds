import os
import warnings

import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from sklearn.utils import check_random_state

from tqdm.auto import trange

import torch
device = torch.device(os.environ.get("MVPB_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu"))

# import mvpb.bounds_alpha1_KL as bkl
import mvpb.bounds as bounds
from mvpb.bounds import paper
import mvpb.util as util
from .bounds.tools import renyi_divergence as rd, renyi_divergence_numpy as rd_np, kl, KL as kl_np, mv_quadratic_stat_numpy
from .util import uniform_distribution

from .deepTree import DeepNeuralDecisionForests
from .tree import Tree
    


class MultiViewMajorityVoteLearner(BaseEstimator, ClassifierMixin):
    def __init__(self, nb_estimators, nb_views, depth, used_feature_rate, random_state=42, posterior_rho=None, epochs=100, learning_rate=0.001, use_dndf=False, select_k=None, tree_max_features="sqrt"):
        super(MultiViewMajorityVoteLearner, self).__init__()
        self.random_state = random_state
        self._prng = check_random_state(self.random_state)
        self.nb_estimators = nb_estimators
        self._estimators_views = None
        self.nb_views = nb_views
        self.classes_ = None
        self.depth = depth
        self.used_feature_rate = used_feature_rate
        self.posterior_rho = posterior_rho if posterior_rho is not None else uniform_distribution(nb_views).numpy()
        self.posterior_Qv = [uniform_distribution(nb_estimators).numpy() for _ in range(nb_views)]
        self._abc_pi = uniform_distribution(nb_estimators)  # Initialize the weights with the uniform distribution
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.lamb = None
        self.lamb_eS = None
        self.lamb1_eS_dS = None
        self.lamb2_eS_dS = None
        self.lamb_dS = None
        self.gamma_dS = None
        self.alpha_v = None
        self.alpha = None
        self.use_dndf = use_dndf
        # Per-voter chi-squared feature selection (fitted on the voter's in-bag sample only)
        self.select_k = select_k
        self.tree_max_features = tree_max_features
        
    def fit(self, X, y, groups=None):
        """groups (optional, one per row): a row is out-of-bag for a voter only if no row of its group is in the
        voter's bootstrap sample (e.g. all ECGs of a patient), so out-of-bag rows stay independent of the voter."""
        # Check that X and y have correct shape
        for i in range(self.nb_views):
            X[i], y = check_X_y(X[i], y)

        self.classes_ = unique_labels(y)

        # Create estimators for each views
        if self.use_dndf:
            self._estimators_views = [[
                DeepNeuralDecisionForests(depth=self.depth, n_in_feature=X[i].shape[1], used_feature_rate=self.used_feature_rate, epochs=self.epochs, learning_rate=self.learning_rate, classes=self.classes_)
                for _ in range(self.nb_estimators)]for i in range(self.nb_views)]
        else:
            self._estimators_views = [[
                Tree(rand=self._prng, max_features=self.tree_max_features, max_depth=self.depth, select_k=self.select_k)
                for _ in range(self.nb_estimators)]for i in range(self.nb_views)]

        self.X_ = X
        self.y_ = y
        n = len(y)  # Number of samples (the same rows in every view)

        # In-bag masks and predictions of every voter on the training sample, used for the
        # out-of-bag (OOB) statistics (Thiemann et al. 2017, Masegosa et al. 2020).
        self._inbag = np.zeros((self.nb_views, self.nb_estimators, n), dtype=bool)
        self._train_preds = np.zeros((self.nb_views, self.nb_estimators, n), dtype=np.int64)

        for i in trange(self.nb_views):
            for k, est in enumerate(self._estimators_views[i]):
                # Bootstrap sample drawn on the indices only, independently of the data and labels
                # (a class may be missing from a bootstrap sample; the voter then never predicts it).
                t_idx = self._prng.randint(n, size=n)
                self._inbag[i, k] = self._bag_mask(t_idx, n, groups)
                est.fit(self.X_[i][t_idx], self.y_[t_idx])  # Fit this estimator
                self._train_preds[i, k] = est.predict(self.X_[i]).astype(int)

        self._counts_cache = util.CountsCache()
        self._oob_cache = None
        return self

    @staticmethod
    def _bag_mask(t_idx, n, groups):
        mask = np.zeros(n, dtype=bool)
        if groups is None:
            mask[t_idx] = True
        else:
            groups = np.asarray(groups)
            mask = np.isin(groups, groups[t_idx])
        return mask

    # ------------------------------------------------------------------ counting helpers
    def _flat(self, mat):
        return mat.reshape(self.nb_views * self.nb_estimators, -1)

    def _oob_counts(self):
        """Exact OOB counts: Gibbs on each voter's OOB, pairs on the intersection of the two OOB sets."""
        if self._oob_cache is None:
            self._oob_cache = util.pairwise_counts(self._flat(self._train_preds), self.y_, mask=~self._flat(self._inbag))
        return self._oob_cache

    def _check_independent(self, Xs):
        """In OOB mode the additional data must not be the training sample (it would be counted twice)."""
        if Xs[0].shape == self.X_[0].shape and np.array_equal(Xs[0], self.X_[0]):
            raise ValueError("With incl_oob=True, labeled_data/unlabeled_data must be independent of the "
                             "training sample (pass labeled_data=None to use the out-of-bag samples only).")

    def _data_counts(self, Xs, Y=None, incl_oob=True):
        """Counts on additional data that was not used to train the voters (every point usable by every voter)."""
        if incl_oob:
            self._check_independent(Xs)
        cached = self._counts_cache.get(Xs, Y)
        if cached is None:
            P = np.array([[est.predict(X).astype(int) for est in estimators] for X, estimators in zip(Xs, self._estimators_views)])
            cached = util.pairwise_counts(self._flat(P), Y)
            self._counts_cache.put(Xs, Y, cached)
        return cached

    def predict_MV(self, Xs, Y=None):
        """
        Return the predicted class labels using majority vote of the
        predictions from each view.
        """
        check_is_fitted(self)
        
        # rho = self.posterior_rho.cpu().data.numpy()
        # posteriors_qs = [p.cpu().data.numpy() for p in self.posterior_Qv]
        
        for i in range(self.nb_views):
            if Y is not None:
                Xs[i], Y = check_X_y(Xs[i], Y)
            else:
                Xs[i] = check_array(Xs[i])
        n_views = len(Xs)

        if n_views != self.nb_views:
            raise ValueError(
                f"Multiview input data must have {self.nb_views} views")
        
        mys = []
        for v in range(self.nb_views):
            mys.append([est.predict(Xs[v]).astype(int) for est in self._estimators_views[v]])
        
        mvP = util.MV_preds(self.posterior_rho, np.array(self.posterior_Qv), mys)

        # print(f"Xs shapes: {[x.shape for x in Xs]=}\n\n {Y.shape=}\n\n {[y.shape for y in ys]=}\n\n {len(ys)=}\n\n {len(mvP)=}")
        return (mvP, util.risk(mvP, Y)) if Y is not None else mvP
    
    def optimize_rho(self, 
                     bound,
                     labeled_data=None,
                     unlabeled_data=None,
                     incl_oob=True,
                     max_iter=1000,
                     optimise_lambda_gamma=False,
                     optimize_alpha=False,
                     alpha=1,
                     t=100,
                     constraint_method="barrier",
                     nupi_kwargs=None,
                     optim_info=None, *, version="legacy", delta=0.05, simultaneous=False,
                     t_start=1., t_growth=1.5, t_interval=25, weight_decay=.05, ctnd_joint_constraint=False,
                     disagreement_relation=True, learn_rho=True, learn_q=True, init=None):
        """
        Optimize the value of rho (hyper-posterior distribution) and Q (posterior distribution)
        based on the specified bound.

        Parameters:
        - bound (str): The bound to optimize rho for.
            Must be one of {'PBkl', 'PBkl_inv', 'TND_DIS', 'TND_DIS_inv', 'TND', 'TND_inv', 'DIS', 'DIS_inv'}.
        - labeled_data (tuple or None): The labeled data to use for optimization. Default is None.
        - unlabeled_data (list or None): The unlabeled data to use for optimization (in the disagreement case). Default is None.
        - incl_oob (bool): Whether to include out-of-bag samples in the optimization. Default is True.
        - max_iter (int): The maximum number of iterations for the optimization algorithm. Default is 1000.
        - optimise_lambda_gamma (bool): Whether to optimize lambda and gamma parameters. Default is False.
        - alpha (float): The alpha parameter for the optimization algorithm (1 to use KL divergence, otherwise Renyi divergence). Default is 1.
        - constraint_method (str): C_TND only (experimental). 'barrier' (default): log-barrier, unchanged
            (bounds.cb.optimizeCTND_mv_torch); 'cooper_nupi': Lagrange multipliers updated by nuPI with Cooper
            (bounds.cb.optimizeCTND_mv_nupi_torch), same objective and constraints.
        - nupi_kwargs (dict or None): lr, Kp, Ki, ema_nu of the nuPI dual optimizer ('cooper_nupi' only).
        - optim_info (dict or None): filled with the final objective, residuals, multipliers, iterations ('cooper_nupi' only).

        Returns:
        - posterior_Qv (list): The optimized posterior distributions for each view.
        - posterior_rho (float): The optimized hyper-posterior rho distribution.
        """
        
        if version == "paper":
            sample = paper.CertificationSample(self, bound, labeled_data, unlabeled_data, incl_oob, device)
            return paper.optimize(self, sample, alpha, delta, simultaneous, max_iter, constraint_method, t,
                                  t_start, t_growth, t_interval, optimize_alpha, nupi_kwargs, optim_info,
                                  disagreement_relation=disagreement_relation,
                                  weight_decay=weight_decay, ctnd_joint_constraint=ctnd_joint_constraint,
                                  learn_rho=learn_rho, learn_q=learn_q, init=init)
        paper.check_legacy_options(version, delta, simultaneous)
        if weight_decay != .05 or ctnd_joint_constraint:
            raise ValueError("weight_decay and ctnd_joint_constraint require version='paper'")
        allowed_bounds = {'PBkl', 'PBkl_inv', 'TND_DIS', 'TND_DIS_inv', 'TND', 'TND_inv', 'DIS', 'DIS_inv', 'Cbound', 'C_TND'}
        if bound not in allowed_bounds:
            raise Exception(f'Warning, optimize_rho: unknown bound {bound}! expected one of {allowed_bounds}')
        if not optimize_alpha and alpha < 1:
            raise ValueError(f"optimize_rho: the Renyi order alpha must be >= 1 (alpha=1 is KL), got {alpha}")
        if labeled_data is None and not incl_oob:
            raise Exception('Warning, stats: Missing data! expected labeled_data or incl_oob=True')
        if constraint_method not in ("barrier", "cooper_nupi"):
            raise ValueError(f"optimize_rho: unknown constraint_method {constraint_method!r}")
        if constraint_method != "barrier" and bound != 'C_TND':
            raise ValueError("optimize_rho: constraint_method='cooper_nupi' is only implemented for C_TND")
        check_is_fitted(self)
        util.check_binary_only_bound(bound, self.classes_)

        ulX =  None
        if unlabeled_data is not None:
            if labeled_data is None:
                ulX = unlabeled_data  
            else:
                ulX = []
                for i in range(self.nb_views):
                    ulX.append(np.concatenate((labeled_data[0][i], unlabeled_data[i]), axis=0))
        else:
            if labeled_data is not None:
                ulX = labeled_data[0]
                
        
        risks_views, ns_views_g = self.risks(labeled_data, incl_oob)
        dis_views, ns_views_d = self.multiview_disagreements(ulX, incl_oob)
        multiview_joint_errors, ns_views_t = self.multiview_joint_errors(labeled_data, incl_oob)

        grisks_views = util.safe_divide(risks_views, ns_views_g)
        dS_views = util.safe_divide(dis_views, ns_views_d)
        eS_views = util.safe_divide(multiview_joint_errors, ns_views_t)

        mins = {'g': np.min(ns_views_g), 'd': np.min(ns_views_d), 'e': np.min(ns_views_t)}
        ng = torch.tensor(mins['g'])
        nd = torch.tensor(mins['d'])
        ne = torch.tensor(mins['e'])
        self.sample_sizes = {k: float(v) for k, v in mins.items()}

        empty = [k for k in util.BOUND_NEEDS[bound] if mins[k] == 0]
        if empty:
            # e.g. two voters with disjoint out-of-bag sets: the bound cannot be computed (trivial bound 1),
            # so there is nothing to optimize; the posteriors are left uniform.
            warnings.warn(f"optimize_rho({bound}): zero sample size for {empty} (empty out-of-bag intersection); "
                          "posteriors left uniform, the bound is trivial.")
            self.clear_posteriors()
            return list(self.posterior_Qv), self.posterior_rho

        if bound == 'PBkl':
            posterior_Qv, posterior_rho, lamb, alpha_v, alpha = bounds.fo.optimizeLamb_mv_torch(grisks_views, ng, device, max_iter=max_iter,  optimise_lambda=optimise_lambda_gamma, optimize_alpha=optimize_alpha, alpha=alpha, t=t)
            
            # print(f"{lamb=}")
            self.set_posteriors(posterior_rho, posterior_Qv)
            self.lamb = lamb
            self.alpha_v = alpha_v.detach().cpu().numpy() if isinstance(alpha_v, torch.Tensor) and alpha_v is not None else alpha_v
            self.alpha = alpha.detach().cpu().numpy() if isinstance(alpha, torch.Tensor) else alpha
            return posterior_Qv, posterior_rho

        elif bound == 'PBkl_inv':
            posterior_Qv, posterior_rho, alpha_v, alpha = bounds.fo.optimizeKLinv_mv_torch(grisks_views, ng, device, max_iter=max_iter, optimize_alpha=optimize_alpha, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_rho, posterior_Qv)
            self.alpha_v = alpha_v.detach().cpu().numpy() if isinstance(alpha_v, torch.Tensor) and alpha_v is not None else alpha_v
            self.alpha = alpha.detach().cpu().numpy() if isinstance(alpha, torch.Tensor) else alpha
            return posterior_Qv, posterior_rho
        
        elif bound == 'TND_DIS':
            posterior_Qv, posterior_rho, lamb1_eS_dS, lamb2_eS_dS, alpha_v, alpha = bounds.fo.optimizeTND_DIS_mv_torch(eS_views, dS_views, ne, nd, device, max_iter=max_iter, optimise_lambdas=optimise_lambda_gamma, optimize_alpha=optimize_alpha, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_rho, posterior_Qv)
            self.lamb1_eS_dS = lamb1_eS_dS
            self.lamb2_eS_dS = lamb2_eS_dS
            self.alpha_v = alpha_v.detach().cpu().numpy() if isinstance(alpha_v, torch.Tensor) and alpha_v is not None else alpha_v
            self.alpha = alpha.detach().cpu().numpy() if isinstance(alpha, torch.Tensor) else alpha
            return posterior_Qv, posterior_rho
        
        elif bound == 'TND_DIS_inv':
            posterior_Qv, posterior_rho, alpha_v, alpha = bounds.fo.optimizeTND_DIS_inv_mv_torch(eS_views, dS_views, ne, nd, device, max_iter=max_iter, optimize_alpha=optimize_alpha, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_rho, posterior_Qv)
            self.alpha_v = alpha_v.detach().cpu().numpy() if isinstance(alpha_v, torch.Tensor) and alpha_v is not None else alpha_v
            self.alpha = alpha.detach().cpu().numpy() if isinstance(alpha, torch.Tensor) else alpha
            return posterior_Qv, posterior_rho
        
        elif bound == 'TND':
            posterior_Qv, posterior_rho, lamb_eS, alpha_v, alpha = bounds.so.optimizeTND_mv_torch(eS_views, ne, device, max_iter=max_iter, optimise_lambda=optimise_lambda_gamma, optimize_alpha=optimize_alpha, alpha=alpha, t=t)
            
            # print(f"{lamb_eS=}")
            self.set_posteriors(posterior_rho, posterior_Qv)
            self.lamb_eS = lamb_eS
            self.alpha_v = alpha_v.detach().cpu().numpy() if isinstance(alpha_v, torch.Tensor) and alpha_v is not None else alpha_v
            self.alpha = alpha.detach().cpu().numpy() if isinstance(alpha, torch.Tensor) else alpha
            return posterior_Qv, posterior_rho

        elif bound == 'TND_inv':
            posterior_Qv, posterior_rho, alpha_v, alpha = bounds.so.optimizeTND_Inv_mv_torch(eS_views, ne, device, max_iter=max_iter, optimize_alpha=optimize_alpha, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_rho, posterior_Qv)
            self.alpha_v = alpha_v.detach().cpu().numpy() if isinstance(alpha_v, torch.Tensor) and alpha_v is not None else alpha_v
            self.alpha = alpha.detach().cpu().numpy() if isinstance(alpha, torch.Tensor) else alpha
            return posterior_Qv, posterior_rho
        
        elif bound == 'DIS':
            posterior_Qv, posterior_rho, lamb_dS, gamma_dS, alpha_v, alpha = bounds.so.optimizeDIS_mv_torch(grisks_views, dS_views, ng, nd, device, max_iter=max_iter, optimise_lambda_gamma=optimise_lambda_gamma, optimize_alpha=optimize_alpha, alpha=alpha, t=t)
            
            # print(f"{lamb_dS=}, {gamma_dS=}")
            self.set_posteriors(posterior_rho, posterior_Qv)
            self.lamb_dS = lamb_dS
            self.gamma_dS = gamma_dS
            self.alpha_v = alpha_v.detach().cpu().numpy() if isinstance(alpha_v, torch.Tensor) and alpha_v is not None else alpha_v
            self.alpha = alpha.detach().cpu().numpy() if isinstance(alpha, torch.Tensor) else alpha
            return posterior_Qv, posterior_rho
        
        elif bound == 'DIS_inv':
            posterior_Qv, posterior_rho, alpha_v, alpha = bounds.so.optimizeDIS_Inv_mv_torch(grisks_views, dS_views, ng, nd, device, max_iter=max_iter, optimize_alpha=optimize_alpha, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_rho, posterior_Qv)
            self.alpha_v = alpha_v.detach().cpu().numpy() if isinstance(alpha_v, torch.Tensor) and alpha_v is not None else alpha_v
            self.alpha = alpha.detach().cpu().numpy() if isinstance(alpha, torch.Tensor) else alpha
            return posterior_Qv, posterior_rho
        
        elif bound == 'Cbound':
            posterior_Qv, posterior_rho, alpha_v, alpha = bounds.cb.optimizeCBound_mv_torch(grisks_views, dS_views, ng, nd, device, max_iter=max_iter, optimize_alpha=optimize_alpha, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_rho, posterior_Qv)
            self.alpha_v = alpha_v.detach().cpu().numpy() if isinstance(alpha_v, torch.Tensor) and alpha_v is not None else alpha_v
            self.alpha = alpha.detach().cpu().numpy() if isinstance(alpha, torch.Tensor) else alpha
            return posterior_Qv, posterior_rho
        
        elif bound == 'C_TND':
            if constraint_method == "barrier":
                posterior_Qv, posterior_rho, alpha_v, alpha = bounds.cb.optimizeCTND_mv_torch(grisks_views, eS_views, ng, ne, device, max_iter=max_iter, optimize_alpha=optimize_alpha, alpha=alpha, t=t)
            else:
                posterior_Qv, posterior_rho, alpha_v, alpha = bounds.cb.optimizeCTND_mv_nupi_torch(grisks_views, eS_views, ng, ne, device, max_iter=max_iter, optimize_alpha=optimize_alpha, alpha=alpha,
                                                                                                   nupi_kwargs=nupi_kwargs, info=optim_info)
            
            self.set_posteriors(posterior_rho, posterior_Qv)
            self.alpha_v = alpha_v.detach().cpu().numpy() if isinstance(alpha_v, torch.Tensor) and alpha_v is not None else alpha_v
            self.alpha = alpha.detach().cpu().numpy() if isinstance(alpha, torch.Tensor) else alpha
            return posterior_Qv, posterior_rho
        
        else:
            raise Exception(f'Warning, optimize_rho: unknown bound {bound}! expected one of {allowed_bounds}')

    def bound(self, bound, labeled_data=None, unlabeled_data=None, incl_oob=True, alpha=1.0, *, version="legacy", delta=0.05, simultaneous=False):
        """Use version='paper' with an independent labeled sample and incl_oob=False."""
        if version == "paper":
            sample = paper.CertificationSample(self, bound, labeled_data, unlabeled_data, incl_oob, device)
            return paper.evaluate(self, sample, alpha, delta, simultaneous)
        paper.check_legacy_options(version, delta, simultaneous)
        allowed_bounds = {'Uniform', 'PBkl', 'PBkl_inv', 'TND_DIS', 'TND_DIS_inv', 'TND', 'TND_inv', 'DIS', 'DIS_inv', 'Cbound', 'C_TND'}
        if bound not in allowed_bounds:
            raise Exception(f'Warning, bound: unknown bound {bound}! expected one of {allowed_bounds}')
        if self.alpha_v is None and alpha < 1:
            raise ValueError(f"bound: the Renyi order alpha must be >= 1 (alpha=1 is KL), got {alpha}")
        util.check_binary_only_bound(bound, self.classes_)

        m = self.nb_estimators
        v = self.nb_views
        
        ulX =  None
        if unlabeled_data is not None:
            if labeled_data is None:
                ulX = unlabeled_data  
            else:
                ulX = []
                for i in range(self.nb_views):
                    ulX.append(np.concatenate((labeled_data[0][i], unlabeled_data[i]), axis=0))
        else:
            if labeled_data is not None:
                ulX = labeled_data[0]
            
        # with torch.no_grad():
        prior_pi = uniform_distribution(v)
        prior_pi = prior_pi.detach().cpu().numpy()
        prior_Pv = [uniform_distribution(m)]*v
        prior_Pv = [p.detach().cpu().numpy() for p in prior_Pv]
        
        if self.alpha_v is not None:
            # Compute the Rényi divergences with view-specific alpha
            DIV_QPs = [rd_np(q, p, a)  for q, p, a in zip(self.posterior_Qv, prior_Pv, self.alpha_v)]
            DIV_QP = np.sum(np.stack(DIV_QPs) * self.posterior_rho)
            DIV_rhopi = rd_np(self.posterior_rho, prior_pi, self.alpha)
        else:
            if alpha != 1:
                # Compute the Rényi divergences
                DIV_QPs = [rd_np(q, p, alpha)  for q, p in zip(self.posterior_Qv, prior_Pv)]
                DIV_QP = np.sum(np.stack(DIV_QPs) * self.posterior_rho)
                DIV_rhopi = rd_np(self.posterior_rho, prior_pi, alpha)
            else:
                # Compute the KL divergences
                DIV_QPs = [kl_np(q, p)  for q, p in zip(self.posterior_Qv, prior_Pv)]
                DIV_QP = np.sum(np.stack(DIV_QPs) * self.posterior_rho)
                # print(f"{self.posterior_rho=},  {prior_pi=}")
                DIV_rhopi = kl_np(self.posterior_rho, prior_pi)
            
        _, emp_mv_risk, ng = self.mv_risk(labeled_data, incl_oob)
        _, eS, ne = self.mv_expected_joint_error(labeled_data, incl_oob)
        _, dS, nd = self.mv_expected_disagreement(ulX, incl_oob)

        stats = (emp_mv_risk, eS, dS, DIV_QP, DIV_rhopi, ng, ne, nd,)
        self.sample_sizes = {'g': float(ng), 'e': float(ne), 'd': float(nd)}

        if any(self.sample_sizes[k] == 0 for k in util.BOUND_NEEDS[bound]):
            # Empty (out-of-bag) sample for a statistic the bound depends on: only the trivial bound holds.
            self.last_raw_bound = 1.0
            return (1.0,) + stats

        if bound in ('Uniform', 'PBkl'):
            # Compute the MV PB-kl bound (evaluated with the inverted kl).
            raw = bounds.fo.PBkl_MV(emp_mv_risk, ng, DIV_QP, DIV_rhopi)
        elif bound == 'PBkl_inv':
            raw = bounds.fo.KLInv_MV(emp_mv_risk, ng, DIV_QP, DIV_rhopi)
        elif bound == 'TND_DIS':
            raw = bounds.fo.TND_DIS_MV(eS, dS, ne, nd, DIV_QP, DIV_rhopi)
        elif bound == 'TND_DIS_inv':
            raw = bounds.fo.TND_DIS_Inv_MV(eS, dS, ne, nd, DIV_QP, DIV_rhopi)
        elif bound == 'TND':
            raw = bounds.so.TND_MV(eS, ne, DIV_QP, DIV_rhopi)
        elif bound == 'TND_inv':
            raw = bounds.so.TND_Inv_MV(eS, ne, DIV_QP, DIV_rhopi)
        elif bound == 'DIS':
            raw = bounds.so.DIS_MV(emp_mv_risk, dS, ng, nd, DIV_QP, DIV_rhopi)
        elif bound == 'DIS_inv':
            raw = bounds.so.DIS_Inv_MV(emp_mv_risk, dS, ng, nd, DIV_QP, DIV_rhopi)
        elif bound == 'Cbound':
            raw = bounds.cb.Cbound_MV(emp_mv_risk, dS, ng, nd, DIV_QP, DIV_rhopi)
        elif bound == 'C_TND':
            raw = bounds.cb.C_TND_MV(emp_mv_risk, eS, ng, ne, DIV_QP, DIV_rhopi)

        # The raw majorant is kept for inspection/tests; the published bound is capped at 1.
        self.last_raw_bound = float(raw)
        return (min(1.0, float(raw)),) + stats
        
    def set_posteriors(self, posterior_rho, posterior_Qv):
        self.posterior_rho = posterior_rho.detach().cpu().numpy()
        self.posterior_Qv = [param.detach().cpu().numpy() for param in posterior_Qv]
    
    def clear_posteriors(self):
        self.alpha_v = self.alpha = None
        self.posterior_rho = uniform_distribution(self.nb_views).detach().cpu().numpy()
        self.posterior_Qv = [uniform_distribution(self.nb_estimators).detach().cpu().numpy() for _ in range(self.nb_views)]

    def risks(self, data=None, incl_oob=True):
        """Per-voter error counts and sample sizes, shape (V, M): OOB part and/or independent labeled data."""
        check_is_fitted(self)
        shape = (self.nb_views, self.nb_estimators)
        n = np.zeros(shape)
        risks = np.zeros(shape)
        
        if incl_oob:
            c = self._oob_counts()
            risks += c['err'].reshape(shape)
            n += c['n1'].reshape(shape)

        if data is not None:
            assert (len(data) == 2)
            Xs, Y = data
            c = self._data_counts(Xs, Y, incl_oob)
            risks += c['err'].reshape(shape)
            n += c['n1'].reshape(shape)

        return risks, n
    
    def mv_risk(self, labeled_data=None, incl_oob=True):
        risks_views, ns_views = self.risks(labeled_data, incl_oob)
        # print(f"{risks_views=}, {ns_views=}")
        grisks_views = util.safe_divide(risks_views, ns_views)
        emp_rv = []
        for q, rv in zip(self.posterior_Qv, grisks_views):
            emp_rv.append(np.average(rv, weights=q, axis=0))
        
        emp_mv_risk = np.average(emp_rv, weights=self.posterior_rho, axis=0)
        # print(f"Finally {emp_mv_risk=}")
        return np.array(emp_rv), emp_mv_risk, np.min(ns_views)

    
    def mv_expected_joint_error(self, labeled_data=None, incl_oob=True):
        multiview_joint_errors, n2 = self.multiview_joint_errors(labeled_data, incl_oob)
        multiview_joint_errors = np.divide(multiview_joint_errors, n2, out=np.zeros_like(multiview_joint_errors), where=n2!=0)

        Qs = [np.asarray(q, dtype=np.float64) for q in self.posterior_Qv]
        eS_v = np.einsum('ik,ijkl,jl->ij', np.stack(Qs), multiview_joint_errors, np.stack(Qs))
        eS = mv_quadratic_stat_numpy(multiview_joint_errors, Qs, self.posterior_rho)

        return eS_v, eS, np.min(n2)
    
    def multiview_joint_errors(self, data=None, incl_oob=True):
        """Pairwise joint-error counts and sample sizes, shape (V, V, M, M); OOB pairs use the intersection of the two OOB sets."""
        check_is_fitted(self)
        V, M = self.nb_views, self.nb_estimators
        n2 = np.zeros((V, V, M, M))
        multiview_joint_errors = np.zeros((V, V, M, M))

        if incl_oob:
            c = self._oob_counts()
            multiview_joint_errors += util.to_view_blocks(c['joint'], V, M)
            n2 += util.to_view_blocks(c['n2'], V, M)

        if data is not None:
            assert (len(data) == 2)
            Xs, Y = data
            c = self._data_counts(Xs, Y, incl_oob)
            multiview_joint_errors += util.to_view_blocks(c['joint'], V, M)
            n2 += util.to_view_blocks(c['n2'], V, M)

        return multiview_joint_errors, n2
    
    # Returns the disagreement
    def mv_expected_disagreement(self, unlabeled_data=None, incl_oob=True):
        multiview_disagreements, n2 = self.multiview_disagreements(unlabeled_data, incl_oob)
        multiview_disagreements = np.divide(multiview_disagreements, n2, out=np.zeros_like(multiview_disagreements), where=n2!=0)

        Qs = [np.asarray(q, dtype=np.float64) for q in self.posterior_Qv]
        dS_v = np.einsum('ik,ijkl,jl->ij', np.stack(Qs), multiview_disagreements, np.stack(Qs))
        dS = mv_quadratic_stat_numpy(multiview_disagreements, Qs, self.posterior_rho)

        return dS_v, dS, np.min(n2)
    
    def multiview_disagreements(self, unlabeled_data=None, incl_oob=True):
        """
        Pairwise disagreement counts and sample sizes, shape (V, V, M, M): OOB intersections of the
        training sample (no label needed) plus every point of the independent unlabeled data.
        """
        check_is_fitted(self)
        V, M = self.nb_views, self.nb_estimators
        n2 = np.zeros((V, V, M, M))
        multiview_disagreements = np.zeros((V, V, M, M))

        if incl_oob:
            c = self._oob_counts()
            multiview_disagreements += util.to_view_blocks(c['dis'], V, M)
            n2 += util.to_view_blocks(c['n2'], V, M)

        if unlabeled_data is not None:
            c = self._data_counts(unlabeled_data, None, incl_oob)
            multiview_disagreements += util.to_view_blocks(c['dis'], V, M)
            n2 += util.to_view_blocks(c['n2'], V, M)

        return multiview_disagreements, n2
