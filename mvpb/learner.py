import os
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from sklearn.utils import check_random_state


import torch
device = torch.device(os.environ.get("MVPB_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu"))


# import mvpb.bounds_alpha1_KL as bkl
import mvpb.bounds as bounds
from mvpb.bounds import paper
import mvpb.util as util
from .bounds.tools import renyi_divergence as rd, renyi_divergence_numpy as rd_np, kl, KL as kl_np, quadratic_stat_numpy
from .util import uniform_distribution

from .deepTree import DeepNeuralDecisionForests
from .tree import Tree



class MajorityVoteLearner(BaseEstimator, ClassifierMixin):
    
    def __init__(self, nb_estimators, depth, used_feature_rate, random_state=42, posterior_Q=None, epochs=100, learning_rate=0.001, use_dndf=False, select_k=None, tree_max_features="sqrt"):
        super(MajorityVoteLearner, self).__init__()
        self.random_state = random_state
        self._prng = check_random_state(self.random_state)
        self.nb_estimators = nb_estimators
        self._estimators = None
        self.classes_ = None
        self.depth = depth
        self.used_feature_rate = used_feature_rate
        self.posterior_Q = posterior_Q if posterior_Q is not None else uniform_distribution(nb_estimators).numpy()
        self._abc_pi = uniform_distribution(nb_estimators)  # Initialize the weights with the uniform distribution
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.lamb = None
        self.lamb_eS = None
        self.lamb1_eS_dS = None
        self.lamb2_eS_dS = None
        self.lamb_dS = None
        self.gamma_dis = None
        self.use_dndf = use_dndf
        # Per-voter chi-squared feature selection (fitted on the voter's in-bag sample only)
        self.select_k = select_k
        self.tree_max_features = tree_max_features
        
        
    def fit(self, X, y, groups=None):
        """groups (optional, one per row): a row is out-of-bag for a voter only if no row of its group is in the
        voter's bootstrap sample (e.g. all ECGs of a patient)."""
        # Check that X and y have correct shape
        X, y = check_X_y(X, y)

        self.classes_ = unique_labels(y)

        # Create estimators for each views
        if self.use_dndf:
            self._estimators = [
                DeepNeuralDecisionForests(depth=self.depth, n_in_feature=X.shape[1], used_feature_rate=self.used_feature_rate, epochs=self.epochs, learning_rate=self.learning_rate, classes=self.classes_)
                for _ in range(self.nb_estimators)]
        else:
            self._estimators = [
                Tree(rand=self._prng, max_features=self.tree_max_features, max_depth=self.depth, select_k=self.select_k)
                for _ in range(self.nb_estimators)]

        self.X_ = X
        self.y_ = y
        n = self.X_.shape[0]  # Number of samples

        # In-bag masks and predictions of every voter on the training sample (out-of-bag statistics).
        self._inbag = np.zeros((self.nb_estimators, n), dtype=bool)
        self._train_preds = np.zeros((self.nb_estimators, n), dtype=np.int64)

        for k, est in enumerate(self._estimators):
            # Bootstrap sample drawn on the indices only, independently of the data and labels
            # (a class may be missing from a bootstrap sample; the voter then never predicts it).
            t_idx = self._prng.randint(n, size=n)
            self._inbag[k] = self._bag_mask(t_idx, n, groups)
            est.fit(self.X_[t_idx], self.y_[t_idx])  # Fit this estimator
            self._train_preds[k] = est.predict(self.X_).astype(int)

        self._counts_cache = util.CountsCache()
        self._oob_cache = None
        return self

    # ------------------------------------------------------------------ counting helpers
    _bag_mask = staticmethod(lambda t_idx, n, groups: (np.isin(np.asarray(groups), np.asarray(groups)[t_idx]) if groups is not None
                                                        else np.bincount(t_idx, minlength=n) > 0))

    def _oob_counts(self):
        """Exact OOB counts: Gibbs on each voter's OOB, pairs on the intersection of the two OOB sets."""
        if self._oob_cache is None:
            self._oob_cache = util.pairwise_counts(self._train_preds, self.y_, mask=~self._inbag)
        return self._oob_cache

    def _check_independent(self, X):
        """In OOB mode the additional data must not be the training sample (it would be counted twice)."""
        if X.shape == self.X_.shape and np.array_equal(X, self.X_):
            raise ValueError("With incl_oob=True, labeled_data/unlabeled_data must be independent of the "
                             "training sample (pass labeled_data=None to use the out-of-bag samples only).")

    def _data_counts(self, X, Y=None, incl_oob=True):
        """Counts on additional data that was not used to train the voters (every point usable by every voter)."""
        if incl_oob:
            self._check_independent(X)
        cached = self._counts_cache.get([X], Y)
        if cached is None:
            P = np.array([est.predict(X).astype(int) for est in self._estimators])
            cached = util.pairwise_counts(P, Y)
            self._counts_cache.put([X], Y, cached)
        return cached

    def predict(self, Xs, Y=None):
        """
        Return the predicted class labels using majority vote of the
        predictions.
        """
        check_is_fitted(self)
        
        if Y is not None:
            Xs, Y = check_X_y(Xs, Y)
        else:
            Xs = check_array(Xs)

        P = [est.predict(Xs).astype(int) for est in self._estimators]
        mvtP = util.mv_preds(self.posterior_Q, np.array(P))

        # print(f"Xs shapes: {[x.shape for x in Xs]=}\n\n {Y.shape=}\n\n {[y.shape for y in ys]=}\n\n {len(ys)=}\n\n {len(mvP)=}")
        return (mvtP, util.risk(mvtP, Y)) if Y is not None else mvtP
    
    def  optimize_Q(self, bound, labeled_data=None, unlabeled_data=None, incl_oob=True, max_iter=1000, optimise_lambda_gamma=False, alpha=1, t=100, constraint_method="barrier", nupi_kwargs=None, optim_info=None, *, version="legacy", delta=0.05, simultaneous=False,
                     t_start=1., t_growth=1.5, t_interval=25, weight_decay=.05, ctnd_joint_constraint=False,
                     disagreement_relation=True, init=None):
        if version == "paper":
            sample = paper.CertificationSample(self, bound, labeled_data, unlabeled_data, incl_oob, device)
            return paper.optimize(self, sample, alpha, delta, simultaneous, max_iter, constraint_method, t,
                                  t_start, t_growth, t_interval, False, nupi_kwargs, optim_info,
                                  disagreement_relation=disagreement_relation,
                                  weight_decay=weight_decay, ctnd_joint_constraint=ctnd_joint_constraint,
                                  init=None if init is None else (None, init))
        paper.check_legacy_options(version, delta, simultaneous)
        if weight_decay != .05 or ctnd_joint_constraint:
            raise ValueError("weight_decay and ctnd_joint_constraint require version='paper'")
        if constraint_method != "barrier":
            raise ValueError("alternative single-view constraint methods require version='paper'")
        allowed_bounds = {'PBkl', 'PBkl_inv', 'TND_DIS', 'TND_DIS_inv', 'TND', 'TND_inv', 'DIS', 'DIS_inv', 'Cbound', 'C_TND'}
        if bound not in allowed_bounds:
            raise Exception(f'Warning, optimize_Q: unknown bound {bound}! expected one of {allowed_bounds}')
        if alpha < 1:
            raise ValueError(f"optimize_Q: the Renyi order alpha must be >= 1 (alpha=1 is KL), got {alpha}")
        if labeled_data is None and not incl_oob:
            raise Exception('Warning, stats: Missing data! expected labeled_data or incl_oob=True')

        check_is_fitted(self)
        util.check_binary_only_bound(bound, self.classes_)
        
        ulX =  None
        if unlabeled_data is not None:
            if labeled_data is None:
                ulX = unlabeled_data  
            else:
                ulX = np.concatenate((labeled_data[0], unlabeled_data), axis=0)
        else:
            if labeled_data is not None:
                ulX = labeled_data[0]
            
        risks, ng = self.risks(labeled_data, incl_oob)
        disagreements, nd = self.disagreements(ulX, incl_oob)
        joint_errors, ne = self.joint_errors(labeled_data, incl_oob)
        
        emp_risks = util.safe_divide(risks, ng)
        emp_disagreements = util.safe_divide(disagreements, nd)
        emp_joint_errors = util.safe_divide(joint_errors, ne)
        
        mins = {'g': np.min(ng), 'd': np.min(nd), 'e': np.min(ne)}
        ng = torch.tensor(mins['g'])
        nd = torch.tensor(mins['d'])
        ne = torch.tensor(mins['e'])
        self.sample_sizes = {k: float(v) for k, v in mins.items()}

        empty = [k for k in util.BOUND_NEEDS[bound] if mins[k] == 0]
        if empty:
            # e.g. two voters with disjoint out-of-bag sets: the bound cannot be computed (trivial bound 1),
            # so there is nothing to optimize; the posterior is left uniform.
            warnings.warn(f"optimize_Q({bound}): zero sample size for {empty} (empty out-of-bag intersection); "
                          "posterior left uniform, the bound is trivial.")
            self.clear_posteriors()
            return self.posterior_Q
            
        
        if bound == 'PBkl':

            posterior_Q, lamb = bounds.fo.optimizeLamb_torch(emp_risks, ng, device, max_iter=max_iter,  optimise_lambda=optimise_lambda_gamma, alpha=alpha, t=t)
            
            # print(f"{lamb=}")
            self.set_posteriors(posterior_Q)
            self.lamb = lamb
            return posterior_Q

        elif bound == 'PBkl_inv':
            posterior_Q = bounds.fo.optimizeKLinv_torch(emp_risks, ng, device, max_iter=max_iter, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_Q)
            return posterior_Q

        elif bound == 'TND_DIS':
            posterior_Q, lamb1_eS_dS, lamb2_eS_dS = bounds.fo.optimizeTND_DIS_torch(emp_joint_errors, emp_disagreements, ne, nd, device, max_iter=max_iter, optimise_lambdas=optimise_lambda_gamma, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_Q)
            self.lamb1_eS_dS = lamb1_eS_dS
            self.lamb2_eS_dS = lamb2_eS_dS
            return posterior_Q

        elif bound == 'TND_DIS_inv':
            posterior_Q = bounds.fo.optimizeTND_DIS_inv_torch(emp_joint_errors, emp_disagreements, ne, nd, device, max_iter=max_iter, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_Q)
            return posterior_Q
        
        elif bound == 'TND':
            posterior_Q, lamb_eS = bounds.so.optimizeTND_torch(emp_joint_errors, ne, device, max_iter=max_iter, optimise_lambda=optimise_lambda_gamma, alpha=alpha, t=t)
            
            # print(f"{lamb_eS=}")
            self.set_posteriors(posterior_Q)
            self.lamb_eS = lamb_eS
            return posterior_Q

        elif bound == 'TND_inv':
            posterior_Q = bounds.so.optimizeTND_Inv_torch(emp_joint_errors, ne, device, max_iter=max_iter, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_Q)
            return posterior_Q
        
        elif bound == 'DIS':
            posterior_Q, lamb_dS, gamma_dis = bounds.so.optimizeDIS_torch(emp_risks, emp_disagreements, ng, nd, device, max_iter=max_iter, optimise_lambda_gamma=optimise_lambda_gamma, alpha=alpha, t=t)
            
            # print(f"{lamb_dS=}, {gamma_dis=}")
            self.set_posteriors(posterior_Q)
            self.lamb_dS = lamb_dS
            self.gamma_dis = gamma_dis
            return posterior_Q
        
        elif bound == 'DIS_inv':
            posterior_Q = bounds.so.optimizeDIS_Inv_torch(emp_risks, emp_disagreements, ng, nd, device, max_iter=max_iter, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_Q)
            return posterior_Q

        elif bound == 'Cbound':
            posterior_Q = bounds.cb.optimizeCBound_torch(emp_risks, emp_disagreements, ng, nd, device, max_iter=max_iter, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_Q)
            return posterior_Q

        elif bound == 'C_TND':
            posterior_Q = bounds.cb.optimizeCTND_torch(emp_risks, emp_joint_errors, ng, ne, device, max_iter=max_iter, alpha=alpha, t=t)
            
            self.set_posteriors(posterior_Q)
            return posterior_Q
        
        else:
            raise Exception(f'Warning, optimize_Q: unknown bound {bound}! expected one of {allowed_bounds}')

    def bound(self, bound, labeled_data=None, unlabeled_data=None, incl_oob=True, alpha=1.0, *, version="legacy", delta=0.05, simultaneous=False):
        """Use version='paper' with an independent labeled sample and incl_oob=False."""
        if version == "paper":
            sample = paper.CertificationSample(self, bound, labeled_data, unlabeled_data, incl_oob, device)
            return paper.evaluate(self, sample, alpha, delta, simultaneous)
        paper.check_legacy_options(version, delta, simultaneous)
        allowed_bounds = {'Uniform', 'PBkl', 'PBkl_inv', 'TND_DIS', 'TND_DIS_inv', 'TND', 'TND_inv', 'DIS', 'DIS_inv', 'Cbound', 'C_TND'}
        if bound not in allowed_bounds:
            raise Exception(f'Warning, bound: unknown bound {bound}! expected one of {allowed_bounds}')
        if alpha < 1:
            raise ValueError(f"bound: the Renyi order alpha must be >= 1 (alpha=1 is KL), got {alpha}")
        util.check_binary_only_bound(bound, self.classes_)

        
        ulX =  None
        if unlabeled_data is not None:
            if labeled_data is None:
                ulX = unlabeled_data  
            else:
                ulX = np.concatenate((labeled_data[0], unlabeled_data), axis=0)
        else:
            if labeled_data is not None:
                ulX = labeled_data[0]
                
        
        m = self.nb_estimators
        # Compute the Kullback-Leibler divergences
        # with torch.no_grad():
        prior_P = uniform_distribution(m).detach().cpu().numpy()
        if alpha==1:
            DIV_QP = kl_np(self.posterior_Q, prior_P)
        else:
            DIV_QP = rd_np(self.posterior_Q, prior_P, alpha)
        
        emp_grisk, ng = self.gibbs_risk(labeled_data, incl_oob)
        eS, ne = self.joint_error(labeled_data, incl_oob)
        dS, nd = self.disagreement(ulX, incl_oob)

        stats = (emp_grisk, eS, dS, DIV_QP, ng, ne, nd,)
        self.sample_sizes = {'g': float(ng), 'e': float(ne), 'd': float(nd)}

        if any(self.sample_sizes[k] == 0 for k in util.BOUND_NEEDS[bound]):
            # Empty (out-of-bag) sample for a statistic the bound depends on: only the trivial bound holds.
            self.last_raw_bound = 1.0
            return (1.0,) + stats

        if bound in ('Uniform', 'PBkl'):
            # PB-kl bound (evaluated with the inverted kl).
            raw = bounds.fo.PBkl(emp_grisk, ng, DIV_QP)
        elif bound == 'PBkl_inv':
            raw = bounds.fo.KLInv(emp_grisk, ng, DIV_QP)
        elif bound == 'TND_DIS':
            raw = bounds.fo.TND_DIS(eS, dS, ne, nd, DIV_QP)
        elif bound == 'TND_DIS_inv':
            raw = bounds.fo.TND_DIS_Inv(eS, dS, ne, nd, DIV_QP)
        elif bound == 'TND':
            raw = bounds.so.TND(eS, ne, DIV_QP)
        elif bound == 'TND_inv':
            raw = bounds.so.TND_Inv(eS, ne, DIV_QP)
        elif bound == 'DIS':
            raw = bounds.so.DIS(emp_grisk, dS, ng, nd, DIV_QP)
        elif bound == 'DIS_inv':
            raw = bounds.so.DIS_Inv(emp_grisk, dS, ng, nd, DIV_QP)
        elif bound == 'Cbound':
            raw = bounds.cb.Cbound(emp_grisk, dS, ng, nd, DIV_QP)
        elif bound == 'C_TND':
            raw = bounds.cb.C_TND(emp_grisk, eS, ng, ne, DIV_QP)

        # The raw majorant is kept for inspection/tests; the published bound is capped at 1.
        self.last_raw_bound = float(raw)
        return (min(1.0, float(raw)),) + stats
        
    def set_posteriors(self, posterior_Q):
        self.posterior_Q = posterior_Q.detach().cpu().numpy()
    
    def clear_posteriors(self):
        self.posterior_Q = uniform_distribution(self.nb_estimators).detach().cpu().numpy()


    def gibbs_risk(self, labeled_data=None, incl_oob=True):
        risks, ns = self.risks(labeled_data, incl_oob)
        posterior_Q = self.posterior_Q
        emp_risk = np.average(util.safe_divide(risks, ns), weights=posterior_Q, axis=0)
        return emp_risk, np.min(ns)

    def risks(self, data=None, incl_oob=True):
        """Per-voter error counts and sample sizes: OOB part and/or independent labeled data."""
        check_is_fitted(self)
        m = self.nb_estimators
        n = np.zeros((m,))
        risks = np.zeros((m,))
        if incl_oob:
            c = self._oob_counts()
            n += c['n1']
            risks += c['err']

        if data is not None:
            assert (len(data) == 2)
            X, Y = data
            c = self._data_counts(X, Y, incl_oob)
            n += c['n1']
            risks += c['err']

        return risks, n


    def joint_error(self, labeled_data=None, incl_oob=True):
        joint_errors, nt = self.joint_errors(labeled_data, incl_oob)
        eS = quadratic_stat_numpy(util.safe_divide(joint_errors, nt), self.posterior_Q)
        return eS, np.min(nt)

    def joint_errors(self, data=None, incl_oob=True):
        """Pairwise joint-error counts and sample sizes; OOB pairs use the intersection of the two OOB sets."""
        check_is_fitted(self)
        m = self.nb_estimators
        n2 = np.zeros((m, m))
        joint_errors = np.zeros((m, m))

        if incl_oob:
            c = self._oob_counts()
            n2 += c['n2']
            joint_errors += c['joint']

        if data is not None:
            assert (len(data) == 2)
            X, Y = data
            c = self._data_counts(X, Y, incl_oob)
            n2 += c['n2']
            joint_errors += c['joint']

        return joint_errors, n2

    # Returns the disagreement
    def disagreement(self, unlabeled_data=None, incl_oob=True):
        dis, nd = self.disagreements(unlabeled_data, incl_oob)
        emp_dis = quadratic_stat_numpy(util.safe_divide(dis, nd), self.posterior_Q)
        return emp_dis, np.min(nd)

    def disagreements(self, unlabeled_data=None, incl_oob=True):
        """
        Pairwise disagreement counts and sample sizes: OOB intersections of the training sample
        (no label needed) plus every point of the independent unlabeled data.
        """
        check_is_fitted(self)
        m = self.nb_estimators
        n2 = np.zeros((m, m))
        disagreements = np.zeros((m, m))

        if incl_oob:
            c = self._oob_counts()
            n2 += c['n2']
            disagreements += c['dis']

        if unlabeled_data is not None:
            c = self._data_counts(unlabeled_data, None, incl_oob)
            n2 += c['n2']
            disagreements += c['dis']

        return disagreements, n2
