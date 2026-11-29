#!/usr/bin/env python3
"""
Headless version of the experiment loop of empirical-evaluation-jupyter.ipynb (cell 17), with the
out-of-bag protocol of branch `fix`.

One call runs one dataset / task for a list of tree configurations, labeled fractions and Renyi orders,
and writes one CSV per (labeled fraction, alpha, configuration), with the same layout as `results/`:
    <out>/s_labeled-<pct>/alpha-<alpha>/<config>/<dataset>_<tag>_<runs>runs.csv

Seeds: by default the train/test and labeled/unlabeled splits use the formula of the historical runs
(commit eabae63): seed = run * (i+1) * (j+1) * (k+1), with i the index of the labeled fraction in
[0.05, 0.1, 0.2, 0.3, 0.4, 0.5], j the index of alpha in [1, 0.5, 1.1, 2] and k the index of the
configuration in [stump, weak_learner, strong_learner]; the new runs therefore use the same splits
as the historical CSVs of `results/`, which allows paired comparisons.

Example:
    python experiments/run_experiments.py --dataset mfeat-large --task ovo:4:9 --configs stump \
        --s-labeled 0.1 --alphas 1 1.1 --runs 10 --out results-fix
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CONFIGS = {
    # historical configurations (commit eabae63, used for results/ and results-optim-alpha/)
    "stump": {"n_estimators": 100, "max_depth": 1, "max_features": 0.5},
    "weak_learner": {"n_estimators": 100, "max_depth": 3, "max_features": 0.6},
    "strong_learner": {"n_estimators": 100, "max_depth": 6, "max_features": 0.4},
    # multiclass configuration of the current notebook (results/s_labeled-100/...)
    "strong_learner_d20": {"n_estimators": 100, "max_depth": 20, "max_features": 0.4, "name": "strong_learner"},
}
OLD_CFG_ORDER = ["stump", "weak_learner", "strong_learner"]
OLD_S_LABELED = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
OLD_ALPHAS = [1, 0.5, 1.1, 2]
ALL_BOUNDS = ['Uniform', 'PBkl', 'PBkl_inv', 'TND_DIS', 'TND_DIS_inv', 'TND', 'TND_inv', 'DIS', 'DIS_inv', 'Cbound', 'C_TND']
UNLABELED_BOUNDS = {'DIS', 'DIS_inv', 'TND_DIS', 'TND_DIS_inv'}


def make_dataset(key):
    os.chdir(ROOT)  # the loaders resolve their paths from the working directory
    import data
    factories = {
        "mfeat-large": lambda: data.MultipleFeatures(size="large"),
        "mfeat": lambda: data.MultipleFeatures(size="small"),
        "fashion-1": lambda: data.Fash_MNIST_MV_Datasets(sample=1),
        "fashion-2": lambda: data.Fash_MNIST_MV_Datasets(sample=2),
        "emnist-1": lambda: data.EMNIST_Letters_MV_Datasets(sample=1),
        "emnist-2": lambda: data.EMNIST_Letters_MV_Datasets(sample=2),
        "mnist-1": lambda: data.MNIST_MV_Datasets(sample=1),
        "mnist-2": lambda: data.MNIST_MV_Datasets(sample=2),
        "mushrooms": lambda: data.Mushrooms(),
        "ptb": lambda: data.PTB_XL_plus(),
        "nus": lambda: data.NUS_WIDE_OBJECT(),
        "corel": lambda: data.CorelImageFeatures(),
        "aloi": lambda: data.ALOI(),
        "reuters": lambda: data.ReutersEN(),
    }
    return factories[key]()


def prepare(dataset, task, version="legacy", return_groups=False):
    """
    Returns (Xs, y, test_size), or (Xs, y, test_size, groups) with return_groups=True. groups gives the
    observational unit of each row when several rows share one (PTB: patient_id of each ECG, paper protocol);
    it is None otherwise. Paper-protocol NUS tasks: "none" (concept "birds", the historical task) or
    "concept:<name>" / "concept:<name>:balanced" (negatives subsampled to the number of positives).
    """
    from sklearn import preprocessing
    from data import multiclass_to_binary, other_binary_options, train_test_merge
    from data import PTB_XL_plus, NUS_WIDE_OBJECT
    kind = task.split(":")[0]
    if kind == "concept" and not (version == "paper" and isinstance(dataset, NUS_WIDE_OBJECT)):
        raise ValueError("concept:<name> tasks are paper-protocol NUS-WIDE tasks")
    ids_train = ids_test = None
    if version == "paper" and isinstance(dataset, NUS_WIDE_OBJECT):
        # "birds" is the task used in the historical runs (selected_label=0).
        X_train, y_train, X_test, y_test = dataset.get_data(concept=task.split(":")[1] if kind == "concept" else "birds")
    elif version == "paper" and isinstance(dataset, PTB_XL_plus):
        X_train, y_train, X_test, y_test = dataset.get_data(raw=True, with_ids=True)
        ids_train, ids_test = X_train.pop()[:, 0], X_test.pop()[:, 0]
        if kind not in ("ovr", "none"):
            raise ValueError("PTB patient groups are only kept for ovr / none tasks")
    else:
        X_train, y_train, X_test, y_test = dataset.get_data()
    Xs_train, Xs_test = [], []
    for xtr, xts in zip(X_train, X_test):
        if version == "paper":
            Xs_train.append(xtr)
            Xs_test.append(xts)
        else:
            scaler = preprocessing.MinMaxScaler().fit(xtr)
            Xs_train.append(scaler.transform(xtr))
            Xs_test.append(scaler.transform(xts))
    if kind == "ovo":
        _, l1, l2 = task.split(":")
        Xs_train, y_train, Xs_test, y_test = multiclass_to_binary(Xs_train, y_train, Xs_test, y_test, type="ovo", label_1=int(l1), label_2=int(l2))
    elif kind == "ovr" and version == "paper":
        label = int(task.split(":")[1])     # ovr:<label> or ovr:<label>:balanced (balanced after the merge)
        y_train, y_test = (y_train == label).astype(int), (y_test == label).astype(int)
    elif kind == "ovr":
        _, l1 = task.split(":")
        Xs_train, y_train, Xs_test, y_test = multiclass_to_binary(Xs_train, y_train, Xs_test, y_test, type="ovr", label_1=int(l1))
    elif kind == "other":
        y_train, y_test = other_binary_options(dataset, y_train, y_test)
    elif kind not in ("none", "concept"):
        raise ValueError(task)
    m = y_train.size
    test_size = 1 - (m / (y_test.size + y_train.size))
    Xs, y = train_test_merge(Xs_train, y_train, Xs_test, y_test)
    groups = None
    if ids_train is not None:
        groups = dataset.patient_ids(np.concatenate([ids_train, ids_test]))
    if task.split(":")[-1] == "balanced":
        # ablation: negatives (or the majority class) subsampled to the minority size, same draws as
        # data.balance_dataset (global numpy RNG, seeded by the caller); rows and groups stay aligned
        if version != "paper" or kind not in ("concept", "ovr"):
            raise ValueError("balanced tasks are paper-protocol concept:<name>:balanced or ovr:<label>:balanced")
        y = np.asarray(y)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        minority, majority = (pos, neg) if len(pos) < len(neg) else (neg, pos)
        keep = np.concatenate([minority, np.random.choice(majority, size=len(minority), replace=False)])
        np.random.shuffle(keep)
        Xs, y = [x[keep] for x in Xs], y[keep]
        if groups is not None:
            groups = groups[keep]
    if return_groups:
        return Xs, np.asarray(y), test_size, groups
    return Xs, np.asarray(y), test_size


def paper_splits(Xs, y, test_size, seed, s1_size, cert_fraction, groups=None):
    """
    Test / unlabeled / tree-fitting / certification parts of the paper protocol.

    Without groups: the index splits used so far (train_test_split, then s1_s2_split for labeled vs unlabeled
    and for fit vs certification with seed + 1). With groups (e.g. PTB patients): the same three splits, but
    whole groups go to one part (group_split), so that the parts are independent at the level of the
    observational unit. In both cases the parts are checked to be disjoint (rows, and groups when given).

    Returns {"fit" | "cert" | "test" | "unlabeled": (views, labels, row ids)}.
    """
    from data import train_test_split, s1_s2_split, group_split
    ids = np.arange(len(y))
    if groups is None:
        Xtr, ytr, Xte, yte = train_test_split([*Xs, ids], y, test_size=test_size, random_state=seed)
        Xlab, ylab, Xul, yul = s1_s2_split(Xtr, ytr, s1_size=s1_size, random_state=seed)
        Xfit, yfit, Xcert, ycert = s1_s2_split(Xlab, ylab, 1 - cert_fraction, random_state=seed + 1)
        parts = {name: (X[:-1], lab, X[-1]) for name, X, lab in
                 [("fit", Xfit, yfit), ("cert", Xcert, ycert), ("test", Xte, yte), ("unlabeled", Xul, yul)]}
    else:
        groups = np.asarray(groups)
        if len(groups) != len(y):
            raise ValueError("one group per row is required")
        test, train = group_split(groups, test_size, seed)
        lab, unl = (train[i] for i in group_split(groups[train], s1_size, seed))
        fit, cert = (lab[i] for i in group_split(groups[lab], 1 - cert_fraction, seed + 1))
        parts = {name: ([x[idx] for x in Xs], np.asarray(y)[idx], ids[idx]) for name, idx in
                 [("fit", fit), ("cert", cert), ("test", test), ("unlabeled", unl)]}
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if np.intersect1d(parts[a][2], parts[b][2]).size:
                raise AssertionError(f"rows shared by the {a} and {b} parts")
            if groups is not None and np.intersect1d(groups[parts[a][2]], groups[parts[b][2]]).size:
                raise AssertionError(f"groups shared by the {a} and {b} parts")
    if sum(len(p[2]) for p in parts.values()) != len(y):
        raise AssertionError("the parts do not cover the data")
    return parts


def metric_dict(mv_metric, v_metrics):
    d = {f"View{i+1}": v_metrics[i] for i in range(len(v_metrics) - 1)}
    d["Concatenated"] = v_metrics[-1]
    d["Multiview"] = mv_metric
    return d


def paper_preprocess(parts, missing_rate=None, impute_scope="fit"):
    """
    Preprocessing of the paper protocol, fitted on the tree-fitting part only: features with a missing rate
    >= missing_rate or constant are dropped and missing values imputed by the median (PTB), then min-max
    scaling. impute_scope="all" (ablation) computes the dropped features and medians on all rows instead.
    Returns the transformed (Xs_fit, Xcert, Xs_test, UlX) lists of views.
    """
    from sklearn.preprocessing import MinMaxScaler
    Xs_train, Xcert, Xs_test, UlX = (list(parts[k][0]) for k in ("fit", "cert", "test", "unlabeled"))
    for v, train in enumerate(Xs_train):
        if missing_rate is not None:
            ref = train if impute_scope == "fit" else np.concatenate([train, Xcert[v], Xs_test[v], UlX[v]])
            frame = pd.DataFrame(ref).replace([np.inf, -np.inf], np.nan)
            keep = ((frame.isna().mean() < missing_rate) & (frame.nunique() > 1)).to_numpy()
            if not keep.any():
                raise ValueError(f"no usable features in training view {v}")
            medians = frame.loc[:, keep].median().to_numpy()
            def impute(values):
                values = values[:, keep]
                return np.where(np.isfinite(values), values, medians)
            train, Xcert[v], Xs_test[v], UlX[v] = map(impute, (train, Xcert[v], Xs_test[v], UlX[v]))
        scaler = MinMaxScaler().fit(train)
        Xs_train[v] = scaler.transform(train)
        if len(Xcert[v]):
            Xcert[v] = scaler.transform(Xcert[v])
        Xs_test[v] = scaler.transform(Xs_test[v])
        if len(UlX[v]):
            UlX[v] = scaler.transform(UlX[v])
    return Xs_train, Xcert, Xs_test, UlX


def run_one(Xs, y, test_size, seed, s1_size, alpha, cfg, bounds_list, use_unlabeled, max_iter, select_k, run, log,
            version="legacy", method="barrier", cert_fraction=.5, missing_rate=None, trials=None, groups=None,
            tree_features="config", impute_scope="fit", optim_options=None, protocol="split"):
    """
    Paper-protocol ablation switches (defaults = the main protocol): groups (observational units kept together
    in every split), tree_features ("config": the configured feature fraction per split, "sqrt"), impute_scope
    ("fit" or "all"), optim_options (dict passed to optimize_rho / optimize_Q, e.g. weight_decay,
    ctnd_joint_constraint), protocol ("split": voters fitted on 1 - cert_fraction of the
    labeled data and certificates on the rest; "oob": voters fitted on all the labeled data and certificates on
    their out-of-bag samples, with the paper formulas; same test / unlabeled / labeled sets for a given seed).
    """
    import torch
    from data import train_test_split, s1_s2_split
    from mvpb import MultiViewMajorityVoteLearner, MajorityVoteLearner
    from mvpb.util import BINARY_ONLY_BOUNDS

    from experiments.paper_trials import VoteDiagnostics, paired_rows, extra_certificates
    if trials is not None and version != "paper":
        raise ValueError("paired variants require version=paper")
    if version != "paper" and (groups is not None or tree_features != "config" or optim_options):
        raise ValueError("groups, tree_features and optim_options are paper-protocol options")
    if protocol not in ("split", "oob") or (protocol == "oob" and (version != "paper" or trials is not None)):
        raise ValueError("protocol must be 'split' or 'oob' (paper runner, not the paired runner)")
    oob = protocol == "oob"
    fit_groups = None
    optim_options = dict(optim_options or {})
    torch.manual_seed(seed)  # lambda/gamma are initialised at random in the optimizers
    cert = None
    sv_cert = [None] * (len(Xs) + 1)
    if version == "paper":
        # Split by indices (or whole groups) without looking at labels. Fit preprocessing on tree-training data.
        parts = paper_splits(Xs, y, test_size, seed, s1_size, 0. if oob else cert_fraction, groups)
        y_train, ycert, y_test = parts["fit"][1], parts["cert"][1], parts["test"][1]
        if len(y_train) == 0 or (not oob and len(ycert) == 0):
            raise ValueError("not enough labeled observations for fitting and certification")
        split_ids = {k: p[2] for k, p in parts.items()}
        Xs_train, Xcert, Xs_test, UlX = paper_preprocess(parts, missing_rate, impute_scope)
        if groups is not None:
            fit_groups = np.asarray(groups)[parts["fit"][2]]    # out-of-bag rows must not share a group with the bag
        if not oob:
            cert = (Xcert, ycert)
            if trials is None:
                sv_cert = [(x, ycert) for x in Xcert + [np.concatenate(Xcert, axis=1)]]
    else:
        Xs_train, y_train, Xs_test, y_test = train_test_split(Xs, y, test_size=test_size, random_state=seed)
        Xs_train, y_train, UlX, _ = s1_s2_split(Xs_train, y_train, s1_size=s1_size, random_state=seed)
    eval_kwargs = dict(version=version, incl_oob=version == "legacy" or oob, simultaneous=version == "paper")
    V = len(Xs_train)
    multiclass = len(np.unique(y)) > 2

    max_features = cfg["max_features"] if tree_features == "config" else tree_features
    tree_options = {"tree_max_features": max_features} if version == "paper" else {}
    t0 = time.time()
    mv = MultiViewMajorityVoteLearner(nb_estimators=cfg["n_estimators"], nb_views=V, depth=cfg["max_depth"],
                                      used_feature_rate=cfg["max_features"], random_state=run, select_k=select_k, **tree_options)
    mv.fit(list(Xs_train), y_train, groups=fit_groups)
    mv_test = VoteDiagnostics(mv._estimators_views, Xs_test, y_test)
    if trials is not None:
        return paired_rows(mv, cert, UlX if use_unlabeled and len(UlX[0]) else None, mv_test,
                           trials, max_iter, seed, cfg, split_ids, log)
    X_train_concat = np.concatenate(Xs_train, axis=1)
    X_test_concat = np.concatenate(Xs_test, axis=1)
    sv_tests = []
    singles = []
    for v in range(V + 1):
        k = None if select_k is None else select_k * (V if v == V else 1)
        sv = MajorityVoteLearner(nb_estimators=cfg["n_estimators"], depth=cfg["max_depth"], used_feature_rate=cfg["max_features"],
                                 random_state=run, select_k=k, **tree_options)
        sv.fit(Xs_train[v] if v < V else X_train_concat, y_train, groups=fit_groups)
        singles.append(sv)
        sv_tests.append(VoteDiagnostics([sv._estimators], [Xs_test[v] if v < V else X_test_concat], y_test))
    log(f"      fit {time.time() - t0:.1f}s (n_labeled={len(y_train)}, n_unlabeled={len(UlX[0]) if len(UlX) else 0}, n_test={len(y_test)})")

    rows = []
    concat_unlabeled = None
    for bound in bounds_list:
        if bound in BINARY_ONLY_BOUNDS and multiclass:
            continue
        t1 = time.time()
        mv.clear_posteriors()
        for sv in singles:
            sv.clear_posteriors()
        unl, c_unl = None, None
        use_dis = bound in UNLABELED_BOUNDS or (version == "paper" and bound == "Cbound")
        if use_unlabeled and use_dis and len(UlX[0]) > 0:
            unl = UlX
            if concat_unlabeled is None:
                concat_unlabeled = np.concatenate(UlX, axis=1)
            c_unl = concat_unlabeled
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mv_info = {}
            if bound != "Uniform":
                paper_kw = dict(optim_options, optim_info=mv_info) if version == "paper" else {}
                mv.optimize_rho(bound, labeled_data=cert, unlabeled_data=unl, **eval_kwargs, max_iter=max_iter,
                                constraint_method=method,
                                optimise_lambda_gamma=True, optimize_alpha=False, alpha=alpha, **paper_kw)
                for v, sv in enumerate(singles):
                    sv.optimize_Q(bound, labeled_data=sv_cert[v], constraint_method=method,
                                  unlabeled_data=(unl[v] if (unl is not None and v < V) else (c_unl if v == V else None)),
                                  **eval_kwargs, max_iter=max_iter, optimise_lambda_gamma=True, alpha=1, **optim_options)
            mv_out = mv.bound(bound, labeled_data=cert, unlabeled_data=unl, **eval_kwargs, alpha=alpha)
            mv_raw = mv.last_raw_bound
            v_outs, v_raws = [], []
            for v, sv in enumerate(singles):
                o = sv.bound(bound, labeled_data=sv_cert[v],
                             unlabeled_data=(unl[v] if (unl is not None and v < V) else (c_unl if v == V else None)),
                             **eval_kwargs, alpha=1)
                v_outs.append(o)
                v_raws.append(sv.last_raw_bound)
            extras = None
            if version == "paper":
                # evaluation-only ablations at the final posteriors (no re-optimisation)
                n_learners = V + 2
                extras = metric_dict(extra_certificates(mv, cert, unl, bound, alpha, n_learners, oob=oob),
                                     [extra_certificates(sv, sv_cert[v],
                                                         unl[v] if (unl is not None and v < V) else (c_unl if v == V else None),
                                                         bound, 1, n_learners, oob=oob) for v, sv in enumerate(singles)])
        mv_risk, mv_test_gibbs, mv_test_joint = mv_test.evaluate(mv.posterior_Qv, mv.posterior_rho)
        summaries = [test.evaluate([sv.posterior_Q], np.ones(1, dtype=sv.posterior_Q.dtype))
                     for sv, test in zip(singles, sv_tests)]
        v_risks, v_test_gibbs, v_test_joint = zip(*summaries)

        (mv_bound, mv_g, mv_e, mv_d, mv_div, mv_divrho, ng, ne, nd) = mv_out
        risks = metric_dict(mv_risk, v_risks)
        bnds = metric_dict(mv_bound, [o[0] for o in v_outs])
        raws = metric_dict(mv_raw, v_raws)
        gibbs = metric_dict(mv_g, [o[1] for o in v_outs])
        joint = metric_dict(mv_e, [o[2] for o in v_outs])
        dis = metric_dict(mv_d, [o[3] for o in v_outs])
        divs = metric_dict(mv_div, [o[4] for o in v_outs])
        divr = metric_dict(mv_divrho, [np.nan] * (V + 1))
        ns = metric_dict((ng, ne, nd), [(o[5], o[6], o[7]) for o in v_outs])
        tg = metric_dict(mv_test_gibbs, v_test_gibbs)
        tj = metric_dict(mv_test_joint, v_test_joint)
        post_q = metric_dict([list(map(float, q)) for q in mv.posterior_Qv], [list(map(float, sv.posterior_Q)) for sv in singles])
        post_r = metric_dict(list(map(float, mv.posterior_rho)), [None] * (V + 1))
        paper_meta = {"Bound_version": version, "Protocol": protocol, "Constraint_method": method,
                      "n_fit": len(y_train), "n_cert": len(ycert), "tree_max_features": max_features,
                      "Split_unit": "row" if groups is None else "group", "Impute_scope": impute_scope,
                      "Optim_options": json.dumps(optim_options, sort_keys=True)} if version == "paper" else {}
        for view in risks:
            view_extra = dict(extras[view]) if extras is not None else {}
            if extras is not None and view == "Multiview":
                view_extra.update(Bound_best_iterate=mv_info.get("F_best", np.nan), Iterations=mv_info.get("iterations", np.nan))
            rows.append({**paper_meta, **view_extra, "Run": run + 1, "Seed": seed, "Bound_name": bound, "View": view,
                         "Risk": risks[view], "Bound": bnds[view], "Bound_raw": raws[view],
                         "Gibbs_Risk": gibbs[view], "Join_Error": joint[view], "Disagreement": dis[view],
                         "Test_Gibbs": tg[view], "Test_Joint_Error": tj[view],
                         "DIV_QP": divs[view], "DIV_RhoPi": divr[view], "alpha": alpha if view == "Multiview" else 1,
                         "n_g": ns[view][0], "n_e": ns[view][1], "n_d": ns[view][2],
                         "Posterior_Qv": json.dumps(post_q[view]), "Posterior_rho": json.dumps(post_r[view])})
        log(f"      {bound:<12} {time.time() - t1:6.1f}s  MV risk={mv_risk:.3f} bound={mv_bound:.3f} (n_g={ng:.0f}, n_e={ne:.0f}, n_d={nd:.0f})")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True, help="ovo:L1:L2 | ovr:L1 | other | none")
    ap.add_argument("--tag", default=None, help="file-name tag (default: L1vsL2, L1vsrest, other or mult)")
    ap.add_argument("--configs", nargs="+", default=["stump", "weak_learner", "strong_learner"])
    ap.add_argument("--s-labeled", nargs="+", type=float, default=[0.1])
    ap.add_argument("--alphas", nargs="+", type=float, default=[1.0, 1.1])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--bounds", nargs="+", default=ALL_BOUNDS)
    ap.add_argument("--no-unlabeled", action="store_true")
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--seed-mode", choices=["old", "paired"], default=None,
                    help="old: historical seed formula (same splits as results/); paired: seed = run (same splits for every alpha/config)")
    ap.add_argument("--version", choices=["legacy", "paper"], default="legacy")
    ap.add_argument("--constraint-method", choices=["barrier", "barrier_growing", "cooper_nupi"], default="barrier")
    ap.add_argument("--cert-fraction", type=float, default=.5, help="fraction of labeled data reserved for the paper certificate")
    # paper-protocol ablations (defaults = main protocol)
    ap.add_argument("--tree-features", choices=["config", "sqrt"], default="config",
                    help="features drawn per split: the configured fraction (paper) or sqrt(d) (historical trees)")
    ap.add_argument("--impute-scope", choices=["fit", "all"], default="fit", help="PTB: medians / kept features from the fitting part or all rows")
    ap.add_argument("--weight-decay", type=float, default=.05, help="AdamW weight decay on the logits (paper optimiser)")
    ap.add_argument("--ctnd-joint-constraint", action="store_true", help="C_TND: add the historical training constraint U_e <= 1/4")
    ap.add_argument("--no-groups", action="store_true", help="PTB: split ECGs independently instead of keeping each patient in one part")
    ap.add_argument("--protocol", choices=["split", "oob"], default="split",
                    help="paper certificates on a certification part of the labeled data (split) or on out-of-bag samples (oob)")
    ap.add_argument("--out", default="results-fix")
    args = ap.parse_args()

    if args.seed_mode is None:
        args.seed_mode = "paired" if args.version == "paper" else "old"
    out_root = os.path.join(ROOT, args.out)
    if args.version == "paper":
        if not 0 < args.cert_fraction < 1:
            ap.error("--cert-fraction must be in (0,1)")
        if args.constraint_method == "cooper_nupi" and set(args.bounds) - {"C_TND", "Uniform"}:
            ap.error("use --bounds C_TND for the Cooper comparison")
        ablations = [s for s, on in [("trees-sqrt", args.tree_features == "sqrt"), ("impute-all", args.impute_scope == "all"),
                                     (f"wd-{args.weight_decay:g}", args.weight_decay != .05),
                                     ("ctnd-e-quarter", args.ctnd_joint_constraint), ("no-groups", args.no_groups),
                                     ("no_unlabeled", args.no_unlabeled)] if on]
        bounds_tag = "all" if list(args.bounds) == ALL_BOUNDS else "-".join(args.bounds)
        out_root = os.path.join(out_root, "paper", args.constraint_method,
                                (f"oob_iter-{args.max_iter}_{args.seed_mode}" if args.protocol == "oob"
                                 else f"cert-{args.cert_fraction}_iter-{args.max_iter}_{args.seed_mode}"),
                                "_".join([bounds_tag] + ablations))
    elif args.constraint_method != "barrier":
        ap.error("use --version paper to select this constraint method")
    elif (args.tree_features, args.impute_scope, args.weight_decay, args.ctnd_joint_constraint, args.no_groups, args.protocol) != ("config", "fit", .05, False, False, "split"):
        ap.error("the ablation options require --version paper")
    optim_options = {k: v for k, v in [("weight_decay", args.weight_decay), ("ctnd_joint_constraint", args.ctnd_joint_constraint)]
                     if v != {"weight_decay": .05, "ctnd_joint_constraint": False}[k]}
    log_dir = os.path.join(out_root, "logs")
    os.makedirs(log_dir, exist_ok=True)
    tag = args.tag
    if tag is None:
        k = args.task.split(":")
        tag = {"ovo": lambda: f"{k[1]}vs{k[2]}", "ovr": lambda: f"{k[1]}vsrest" + ("-balanced" if k[-1] == "balanced" else ""), "other": lambda: "other", "none": lambda: "mult",
               "concept": lambda: k[1] + ("-balanced" if k[-1] == "balanced" else "")}[k[0]]()
    log_path = os.path.join(log_dir, f"{args.dataset}_{tag}_{'-'.join(args.configs)}_{'-'.join(map(str, args.s_labeled))}.log")
    logf = open(log_path, "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    dataset = make_dataset(args.dataset)
    np.random.seed(0)  # one-vs-rest balancing (data_utils.balance_dataset) uses the global numpy RNG
    Xs, y, test_size, groups = prepare(dataset, args.task, args.version, return_groups=True)
    if args.no_groups:
        groups = None
    select_k = getattr(dataset, "select_chi2", None)
    log(f"=== {dataset._name} {tag}: n={len(y)}, views={[x.shape[1] for x in Xs]}, classes={len(np.unique(y))}, test_size={test_size:.3f}"
        + ("" if groups is None else f", split by group ({len(np.unique(groups))} groups)"))

    for cfg_key in args.configs:
        cfg = CONFIGS[cfg_key]
        cfg_name = cfg.get("name", cfg_key)
        k_idx = OLD_CFG_ORDER.index(cfg_name)
        for s1 in args.s_labeled:
            i_idx = OLD_S_LABELED.index(s1) if s1 in OLD_S_LABELED else 0
            for alpha in args.alphas:
                j_idx = OLD_ALPHAS.index(alpha) if alpha in OLD_ALPHAS else 0
                a_str = str(int(alpha)) if float(alpha).is_integer() else str(alpha)
                out_dir = os.path.join(out_root, f"s_labeled-{int(round(s1 * 100))}", f"alpha-{a_str}", cfg_key if args.version == "paper" else cfg_name)
                os.makedirs(out_dir, exist_ok=True)
                out_file = os.path.join(out_dir, f"{dataset._name}_{tag}_{args.runs}runs.csv")
                done = pd.read_csv(out_file, sep=" ") if os.path.exists(out_file) else None
                rows = done.to_dict("records") if done is not None else []
                done_runs = set(done["Run"]) if done is not None else set()
                for run in range(args.runs):
                    if run + 1 in done_runs:
                        continue
                    seed = run * (i_idx + 1) * (j_idx + 1) * (k_idx + 1) if args.seed_mode == "old" else run
                    log(f"--- {cfg_key} s_labeled={s1} alpha={alpha} run {run + 1}/{args.runs} seed={seed}")
                    t0 = time.time()
                    rows += run_one(Xs, y, test_size, seed, s1, alpha, cfg, args.bounds, not args.no_unlabeled,
                                    args.max_iter, select_k, run, log, args.version, args.constraint_method, args.cert_fraction,
                                    getattr(dataset, "rate_missing_values", None), groups=groups,
                                    tree_features=args.tree_features, impute_scope=args.impute_scope,
                                    protocol=args.protocol,
                                    optim_options=optim_options if args.version == "paper" else None)
                    pd.DataFrame(rows).to_csv(out_file, sep=" ", index=False)  # saved after every run (resumable)
                    log(f"    run done in {time.time() - t0:.1f}s -> {out_file}")
    log("=== done")


if __name__ == "__main__":
    main()
