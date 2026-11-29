"""Paired paper experiments on a fixed set of fitted multiview voters."""
import hashlib
import json
import time

import numpy as np
import torch

from mvpb.bounds import paper


class VoteDiagnostics:
    """Predict once per fitted voter. Only the vote weights change between bounds."""
    def __init__(self, trees_by_view, views, y):
        predictions = np.stack([est.predict(x).astype(int)
                                for trees, x in zip(trees_by_view, views) for est in trees])
        self.labels, encoded = np.unique(predictions, return_inverse=True)
        self.codes = encoded.reshape(predictions.shape).astype(np.min_scalar_type(len(self.labels)-1))
        self.errors = predictions != y
        self.mean_errors = self.errors.mean(axis=1)
        self.y = y

    def evaluate(self, Q, rho):
        Q, rho = np.asarray(Q), np.asarray(rho)
        # Match the public vote's weight dtype/product, voter order and smallest-label tie rule.
        votes = (rho[:, None]*Q).ravel()
        # Chunk the score table on tasks with many classes (e.g. ALOI).
        batch = max(1, (1 << 20) // len(self.labels))
        correct = 0
        for start in range(0, len(self.y), batch):
            stop = min(len(self.y), start+batch)
            rows = np.arange(stop-start)
            scores = np.zeros((len(self.labels), len(rows)))
            for codes, weight in zip(self.codes[:,start:stop], votes):
                scores[codes, rows] += weight
            correct += np.count_nonzero(self.labels[scores.argmax(axis=0)] == self.y[start:stop])
        risk = 1. - correct / len(self.y)
        q64, rho64 = Q.astype(float, copy=False), rho.astype(float, copy=False)
        per_view = (self.mean_errors.reshape(Q.shape)*q64).sum(axis=1)/q64.sum(axis=1)
        gibbs = np.average(per_view, weights=rho64)
        w = (rho64[:, None]*q64).ravel()
        z = np.einsum('i,ij->j', w, self.errors)
        return risk, gibbs, np.mean(z*z)


def extra_certificates(model, cert, unlabeled, bound, alpha, n_learners, delta=.05, oob=False):
    """
    Evaluation-only ablations at the final posterior of `model` (nothing is re-optimised):
      Bound_alpha_<o>        certificate with the Renyi order o in {1, 1.1, 2} (1 = KL);
      Bound_per_bound_budget delta shared over the statistics of this bound only (simultaneous=False);
      Bound_union_learners   delta / n_learners (union over the multi-view, single-view and concatenated
                             learners, which allows picking the best of them after seeing the certificates).
    """
    kw = dict(version="paper", labeled_data=cert, unlabeled_data=unlabeled, incl_oob=oob)
    out = {f"Bound_alpha_{order:g}": model.bound(bound, **kw, alpha=order, simultaneous=True, delta=delta)[0]
           for order in (1., 1.1, 2.)}
    out["Bound_per_bound_budget"] = model.bound(bound, **kw, alpha=alpha, simultaneous=False, delta=delta)[0]
    out["Bound_union_learners"] = model.bound(bound, **kw, alpha=alpha, simultaneous=True, delta=delta / n_learners)[0]
    return out


def paired_rows(model, cert, unlabeled, test_votes, trials, iterations, seed, cfg, split_ids, log):
    from mvpb.multiview_learner import device
    sizes = {name:len(idx) for name,idx in split_ids.items()}
    fingerprint = hashlib.sha256()
    for name, idx in sorted(split_ids.items()):
        fingerprint.update(name.encode())
        fingerprint.update(np.asarray(len(idx), dtype='<i8').tobytes())
        fingerprint.update(np.asarray(idx, dtype='<i8').tobytes())
    samples, rows = {}, []
    for bound, alpha, method, use_relation in trials:
        if bound not in samples:
            extra = unlabeled if bound in {'TND_DIS','TND_DIS_inv','Cbound','DIS','DIS_inv'} else None
            samples[bound] = paper.CertificationSample(model,bound,cert,extra,False,device)
        sample = samples[bound]
        model.clear_posteriors()
        info = {}
        start = time.perf_counter()
        paper.optimize(model,sample,alpha,.05,True,iterations,method,100.,1.,1.5,25,
                       info=info, disagreement_relation=use_relation)
        elapsed = time.perf_counter()-start
        out = paper.evaluate(model,sample,alpha,.05,True)
        raw = model.last_raw_bound
        if not np.isclose(raw,info['F'],rtol=1e-10,atol=1e-12):
            raise ArithmeticError(f"training and evaluation disagree for {bound}")
        risk, test_gibbs, test_joint = test_votes.evaluate(model.posterior_Qv,model.posterior_rho)
        row = dict(Bound_name=bound, Seed=seed, Constraint_method=method, alpha=alpha,
                   Disagreement_relation=use_relation if bound.startswith('TND_DIS') else None,
                   Bound=out[0], Bound_raw=raw, Risk=risk, Gibbs_Risk=out[1], Join_Error=out[2],
                   Disagreement=out[3], n_g=out[-3], n_e=out[-2], n_d=out[-1], n_fit=sizes['fit'],
                   n_test=sizes['test'], Test_Gibbs=test_gibbs, Test_Joint_Error=test_joint,
                   Split_SHA256=fingerprint.hexdigest(), Iterations=info['iterations'], Optim_seconds=elapsed,
                   Residuals=json.dumps(info['g']), Multipliers=json.dumps(info.get('multipliers',[])),
                   t_final=info.get('t_final'), n_estimators=cfg['n_estimators'], max_depth=cfg['max_depth'],
                   U_r=.5+info['g'][0] if bound=='C_TND' else None,
                   Posterior_Qv=json.dumps(np.asarray(model.posterior_Qv).tolist()),
                   Posterior_rho=json.dumps(model.posterior_rho.tolist()))
        for order in (1.,1.1,2.):
            row[f'certificate_alpha_{order:g}'] = paper.evaluate(model,sample,order,.05,True)[0]
        rows.append(row)
        log(f"{bound} {alpha=} {method} relation={use_relation} bound={out[0]:.5f} test={risk:.5f}")
    return rows
