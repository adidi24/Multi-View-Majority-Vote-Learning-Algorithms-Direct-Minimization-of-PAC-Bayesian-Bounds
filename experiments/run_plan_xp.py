#!/usr/bin/env python3
"""
Run the additional comparisons and sensitivity experiments reported in the manuscript.

Paper protocol only (certification split, paired seeds: seed = run, same splits / forests as the main grid).
One call = one task x tree configuration x labeled fraction, looping over seeds; one CSV per call, rewritten
after every seed (resumable: finished seeds are skipped).

  concat   concatenated-view vote learned with KL and with Renyi (alpha 1, 1.1, 2), all bounds; every
           learned posterior is also certified with the three orders (learning x evaluation penalty).
  reeval   stored main-grid posteriors (multi-view and concatenation, every alpha) re-certified with the orders
           1, 1.1, 2 and delta 0.01, 0.05, 0.10, without re-optimisation; reproduces the stored certificate
           at its own alpha and delta = 0.05 (check of the code version of the stored runs).
  trees    200 trees per view, nested prefixes of 25, 50, 100, 200 trees (uniform priors and weights
           recomputed for each size), multi-view and concatenation, optimisation time recorded.
  delta    reference weights (learned with delta = 0.05) certified at delta 0.01 / 0.05 / 0.10, then weights
           re-learned at delta 0.01 and 0.10 (delta / 3 per statistic in every case).
  weights  the two levels of weights: A (rho = pi, Q_v = P_v), B (rho learned, Q_v = P_v), C (rho = pi,
           Q_v learned), D (both learned), same forest, split, formula, initialisation and number of updates.
  noise    one view degraded at a time (x' = x + sigma s_j eps_j on certification, unlabeled and test inputs,
           trees fitted once on clean data): frozen clean weights, rho re-learned, rho and Q_v re-learned
           (both warm-started from the clean weights, same number of updates), plus the clean control with the
           same extra budget.

    python experiments/run_plan_xp.py weights --dataset mfeat-large --task ovo:4:9 --config weak_learner \
        --fraction 0.1 --out results-plan-xp
"""
import argparse
import copy
import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_experiments import (ALL_BOUNDS, CONFIGS, UNLABELED_BOUNDS, make_dataset, paper_preprocess,  # noqa: E402
                                         paper_splits, prepare)

ORDERS = (1., 1.1, 2.)
DELTAS = (.01, .05, .10)
PLAN_BOUNDS = ["PBkl_inv", "TND_inv", "C_TND"]
SIGMAS = (0., .25, .5, 1., 2.)


# ---------------------------------------------------------------------------------------------- setup
class Cell:
    """Data, splits and preprocessing of one (task, configuration, fraction, seed), as in run_experiments."""

    def __init__(self, data, cfg_key, frac, seed, cert_fraction=.5):
        dataset, Xs, y, test_size, groups = data
        self.cfg = CONFIGS[cfg_key]
        self.seed, self.run = seed, seed          # paired seed mode: seed = run
        parts = paper_splits(Xs, y, test_size, seed, frac, cert_fraction, groups)
        self.split_ids = {k: p[2] for k, p in parts.items()}
        self.y_fit, self.y_cert, self.y_test = parts["fit"][1], parts["cert"][1], parts["test"][1]
        self.Xfit, self.Xcert, self.Xtest, self.Xunl = paper_preprocess(parts, getattr(dataset, "rate_missing_values", None), "fit")
        self.fit_groups = None if groups is None else np.asarray(groups)[parts["fit"][2]]
        self.select_k = getattr(dataset, "select_chi2", None)
        self.V = len(self.Xfit)

    def mv(self, n_trees=None):
        from mvpb import MultiViewMajorityVoteLearner
        c = self.cfg
        m = MultiViewMajorityVoteLearner(nb_estimators=n_trees or c["n_estimators"], nb_views=self.V, depth=c["max_depth"],
                                         used_feature_rate=c["max_features"], random_state=self.run, select_k=self.select_k,
                                         tree_max_features=c["max_features"])
        return m.fit(list(self.Xfit), self.y_fit, groups=self.fit_groups)

    def concat(self, n_trees=None):
        from mvpb import MajorityVoteLearner
        c = self.cfg
        k = None if self.select_k is None else self.select_k * self.V
        m = MajorityVoteLearner(nb_estimators=n_trees or c["n_estimators"], depth=c["max_depth"], used_feature_rate=c["max_features"],
                                random_state=self.run, select_k=k, tree_max_features=c["max_features"])
        return m.fit(np.concatenate(self.Xfit, axis=1), self.y_fit, groups=self.fit_groups)

    def sizes(self):
        return {f"n_{k}": len(v) for k, v in self.split_ids.items()}


def load_data(ds_key, task):
    dataset = make_dataset(ds_key)
    np.random.seed(0)          # one-vs-rest / concept balancing uses the global RNG (as run_experiments)
    Xs, y, test_size, groups = prepare(dataset, task, "paper", return_groups=True)
    return dataset, Xs, y, test_size, groups


def unl_for(bound, Xunl):
    use = bound in UNLABELED_BOUNDS or bound == "Cbound"
    return Xunl if use and len(Xunl) and len(Xunl[0]) else None


def certify(model, bound, cert, unl, alpha=1., delta=.05):
    out = model.bound(bound, version="paper", labeled_data=cert, unlabeled_data=unl, incl_oob=False,
                      simultaneous=True, alpha=alpha, delta=delta)
    keys = ["Bound", "Gibbs_Risk", "Join_Error", "Disagreement", "DIV_QP"] + (["DIV_RhoPi"] if len(out) == 9 else []) + ["n_g", "n_e", "n_d"]
    d = dict(zip(keys, out))
    d["Bound_raw"] = model.last_raw_bound
    return d


def optimize(model, bound, cert, unl, alpha=1., delta=.05, max_iter=1000, info=None, **kw):
    kw = dict(version="paper", labeled_data=cert, unlabeled_data=unl, incl_oob=False, simultaneous=True, delta=delta,
              max_iter=max_iter, constraint_method="barrier", optimise_lambda_gamma=True, alpha=alpha, optim_info=info, **kw)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if hasattr(model, "nb_views"):
            model.optimize_rho(bound, optimize_alpha=False, **kw)
        else:
            kw.pop("learn_rho", None), kw.pop("learn_q", None)
            model.optimize_Q(bound, **kw)
    return time.time() - t0


def mv_test(model, Xs, y):
    from experiments.paper_trials import VoteDiagnostics
    return VoteDiagnostics(model._estimators_views, Xs, y)


def sv_test(model, X, y):
    from experiments.paper_trials import VoteDiagnostics
    return VoteDiagnostics([model._estimators], [X], y)


def test_metrics(diag, Q, rho):
    risk, gibbs, joint = diag.evaluate(Q, rho)
    return {"Risk": risk, "Test_Gibbs": gibbs, "Test_Joint_Error": joint}


def mv_post(model):
    return {"Posterior_rho": json.dumps([float(x) for x in model.posterior_rho]),
            "Posterior_Qv": json.dumps([[float(x) for x in q] for q in model.posterior_Qv])}


def binary_bounds(y, bounds):
    from mvpb.util import BINARY_ONLY_BOUNDS
    return [b for b in bounds if not (len(np.unique(y)) > 2 and b in BINARY_ONLY_BOUNDS)]


# ---------------------------------------------------------------------------------------------- experiments
def exp_concat(cell, args, log):
    sv = cell.concat()
    cert = (np.concatenate(cell.Xcert, axis=1), cell.y_cert)
    unl_all = np.concatenate(cell.Xunl, axis=1) if len(cell.Xunl[0]) else np.zeros((0, 1))
    diag = sv_test(sv, np.concatenate(cell.Xtest, axis=1), cell.y_test)
    rows = []
    for bound in binary_bounds(cell.y_fit, args.bounds or ALL_BOUNDS):
        unl = unl_all if (bound in UNLABELED_BOUNDS or bound == "Cbound") and len(unl_all) else None
        for alpha in args.alphas:
            sv.clear_posteriors()
            t = 0. if bound == "Uniform" else optimize(sv, bound, cert, unl, alpha)
            row = {"View": "Concatenated", "Bound_name": bound, "alpha": alpha, "Optim_seconds": t,
                   **certify(sv, bound, cert, unl, alpha), **test_metrics(diag, [sv.posterior_Q], np.ones(1))}
            for o in ORDERS:
                row[f"Bound_alpha_{o:g}"] = certify(sv, bound, cert, unl, o)["Bound"]
            row["Posterior_Q"] = json.dumps([float(x) for x in sv.posterior_Q])
            rows.append(row)
        log(f"    {bound:<12} alpha {args.alphas}: bound {[round(r['Bound'], 3) for r in rows[-len(args.alphas):]]}")
    return rows


def stored_rows(args, cell_seed):
    """Main-grid rows (multi-view and concatenation) of this task / configuration / fraction / seed."""
    base = os.path.join(args.results_root, "results-paper-main", "paper", "barrier", "cert-0.5_iter-1000_paired")
    pct = int(round(args.fraction * 100))
    frames = []
    for sub in glob.glob(os.path.join(base, "Uniform_*")) + [os.path.join(base, "all")]:
        for f in glob.glob(os.path.join(sub, f"s_labeled-{pct}", "alpha-*", args.config, f"{args.file}_10runs.csv")):
            d = pd.read_csv(f, sep=" ")
            d = d[(d.Seed == cell_seed) & d.View.isin(["Multiview", "Concatenated"])].copy()
            if args.file.startswith("PTB") and "balanced" not in args.file:
                if "Split_unit" not in d or not d.Split_unit.eq("group").all():
                    continue           # the main grid splits PTB by patient
            d["Source"] = os.path.basename(sub)[:7]
            d["alpha_dir"] = float(f.split(os.sep)[-3].split("-")[1])
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def exp_reeval(cell, args, log):
    ref = stored_rows(args, cell.seed)
    if ref.empty:
        log("    no stored rows")
        return []
    mv, sv = cell.mv(), cell.concat()
    certs = {"Multiview": (cell.Xcert, cell.y_cert), "Concatenated": (np.concatenate(cell.Xcert, axis=1), cell.y_cert)}
    unls = {"Multiview": cell.Xunl, "Concatenated": np.concatenate(cell.Xunl, axis=1) if len(cell.Xunl[0]) else np.zeros((0, 1))}
    rows = []
    for _, r in ref.iterrows():
        model, view = (mv, "Multiview") if r.View == "Multiview" else (sv, "Concatenated")
        if view == "Concatenated" and r.alpha_dir != 1.0:
            continue                    # the stored concatenation is learned with KL in every alpha folder
        if view == "Multiview":
            model.posterior_Qv = [np.asarray(q, dtype=np.float32) for q in json.loads(r.Posterior_Qv)]
            model.posterior_rho = np.asarray(json.loads(r.Posterior_rho), dtype=np.float32)
            model.alpha_v = model.alpha = None
        else:
            model.posterior_Q = np.asarray(json.loads(r.Posterior_Qv), dtype=np.float32).ravel()
        u = unls[view]
        u = u if (r.Bound_name in UNLABELED_BOUNDS or r.Bound_name == "Cbound") and len(u) and (view == "Concatenated" or len(u[0])) else None
        row = {"View": view, "Bound_name": r.Bound_name, "alpha_learn": r.alpha_dir, "Source": r.Source,
               "Stored_Bound": r.Bound, "Stored_Risk": r.Risk}
        for o in ORDERS:
            for dl in DELTAS:
                row[f"Bound_a{o:g}_d{dl:g}"] = certify(model, r.Bound_name, certs[view], u, o, dl)["Bound"]
        row["Repro_abs_diff"] = abs(row[f"Bound_a{r.alpha_dir:g}_d0.05"] - r.Bound)
        rows.append(row)
    worst = max(r["Repro_abs_diff"] for r in rows)
    log(f"    {len(rows)} stored posteriors re-certified, max |recomputed - stored| = {worst:.2e}")
    return rows


def prefix(model, k):
    """Copy of a fitted learner restricted to its first k trees per view (uniform prior on the k trees)."""
    from mvpb import util
    from mvpb.util import uniform_distribution
    m = copy.copy(model)
    m.nb_estimators = k
    if hasattr(model, "nb_views"):
        m._estimators_views = [e[:k] for e in model._estimators_views]
        m._inbag, m._train_preds = model._inbag[:, :k], model._train_preds[:, :k]
    else:
        m._estimators = model._estimators[:k]
        m._inbag, m._train_preds = model._inbag[:k], model._train_preds[:k]
    m._abc_pi = uniform_distribution(k)
    m._counts_cache, m._oob_cache = util.CountsCache(), None
    m.clear_posteriors()
    return m


def exp_trees(cell, args, log):
    t0 = time.time()
    mv_full, sv_full = cell.mv(max(args.prefixes)), cell.concat(max(args.prefixes))
    log(f"    fit {max(args.prefixes)} trees per view: {time.time() - t0:.1f}s")
    Xc = (np.concatenate(cell.Xcert, axis=1), cell.y_cert)
    Xt = np.concatenate(cell.Xtest, axis=1)
    rows = []
    for k in args.prefixes:
        mv, sv = prefix(mv_full, k), prefix(sv_full, k)
        dmv, dsv = mv_test(mv, cell.Xtest, cell.y_test), sv_test(sv, Xt, cell.y_test)
        for bound in args.bounds or PLAN_BOUNDS:
            mv.clear_posteriors()
            sv.clear_posteriors()
            tm = optimize(mv, bound, (cell.Xcert, cell.y_cert), None)
            ts = optimize(sv, bound, Xc, None)
            rows.append({"View": "Multiview", "n_trees": k, "Bound_name": bound, "Optim_seconds": tm,
                         **certify(mv, bound, (cell.Xcert, cell.y_cert), None), **test_metrics(dmv, mv.posterior_Qv, mv.posterior_rho),
                         "Posterior_rho": json.dumps([float(x) for x in mv.posterior_rho])})
            rows.append({"View": "Concatenated", "n_trees": k, "Bound_name": bound, "Optim_seconds": ts,
                         **certify(sv, bound, Xc, None), **test_metrics(dsv, [sv.posterior_Q], np.ones(1))})
        log(f"    {k:4d} trees: " + ", ".join(f"{r['Bound_name']} {r['Bound']:.3f}" for r in rows[-2 * len(args.bounds or PLAN_BOUNDS)::2]))
    return rows


def exp_delta(cell, args, log):
    mv = cell.mv()
    cert = (cell.Xcert, cell.y_cert)
    diag = mv_test(mv, cell.Xtest, cell.y_test)
    rows = []
    for bound in args.bounds or PLAN_BOUNDS:
        mv.clear_posteriors()
        t = optimize(mv, bound, cert, None, delta=.05)
        ref = test_metrics(diag, mv.posterior_Qv, mv.posterior_rho)
        for dl in DELTAS:
            rows.append({"View": "Multiview", "Bound_name": bound, "delta_learn": .05, "delta_eval": dl, "Optim_seconds": t,
                         **certify(mv, bound, cert, None, delta=dl), **ref, **mv_post(mv)})
        for dl in DELTAS:
            if dl == .05:
                continue
            mv.clear_posteriors()
            t = optimize(mv, bound, cert, None, delta=dl)
            rows.append({"View": "Multiview", "Bound_name": bound, "delta_learn": dl, "delta_eval": dl, "Optim_seconds": t,
                         **certify(mv, bound, cert, None, delta=dl), **test_metrics(diag, mv.posterior_Qv, mv.posterior_rho), **mv_post(mv)})
        log(f"    {bound}: " + ", ".join(f"learn {r['delta_learn']:g} eval {r['delta_eval']:g} -> {r['Bound']:.3f}" for r in rows[-5:]))
    return rows


VARIANTS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}   # (learn rho, learn Q)


def exp_weights(cell, args, log):
    mv = cell.mv()
    cert = (cell.Xcert, cell.y_cert)
    diag = mv_test(mv, cell.Xtest, cell.y_test)
    rows = []
    for bound in binary_bounds(cell.y_fit, args.bounds or ["TND_inv", "PBkl_inv", "C_TND"]):
        unl = unl_for(bound, cell.Xunl)
        for name, (lr, lq) in VARIANTS.items():
            mv.clear_posteriors()
            info = {}
            t = optimize(mv, bound, cert, unl, learn_rho=lr, learn_q=lq, info=info) if (lr or lq) else 0.
            rows.append({"View": "Multiview", "Bound_name": bound, "Variant": name, "learn_rho": lr, "learn_Q": lq, "Optim_seconds": t,
                         "Bound_best_iterate": info.get("F_best", np.nan),
                         **certify(mv, bound, cert, unl), **test_metrics(diag, mv.posterior_Qv, mv.posterior_rho), **mv_post(mv)})
        log(f"    {bound}: " + ", ".join(f"{r['Variant']} {r['Bound']:.3f}/{r['Risk']:.3f}" for r in rows[-4:]))
    return rows


def exp_noise(cell, args, log):
    """Trees fitted once on clean data; one view degraded at a time on certification, unlabeled and test inputs."""
    mv = cell.mv()
    bound = args.bounds[0] if args.bounds else "TND_inv"
    clean_cert = (cell.Xcert, cell.y_cert)
    rng = np.random.default_rng(10_000 + cell.seed)
    scale = [x.std(axis=0) for x in cell.Xfit]     # s_j on the clean (scaled) tree-fitting part
    # one base noise per view and part, reused (scaled by sigma) at every intensity
    base = {v: {p: rng.standard_normal(X[v].shape) for p, X in (("cert", cell.Xcert), ("test", cell.Xtest), ("unl", cell.Xunl))}
            for v in range(cell.V)}

    def noisy(X, part, v, sigma):
        out = list(X)
        if sigma and len(X[v]):
            out[v] = X[v] + sigma * scale[v] * base[v][part]
        return out

    def record(strategy, v, sigma, cert, diag, t, clean_rho, view_diag):
        u = unl_for(bound, noisy(cell.Xunl, "unl", v, sigma) if v is not None else cell.Xunl)
        m = test_metrics(diag, mv.posterior_Qv, mv.posterior_rho)
        rho = np.asarray(mv.posterior_rho, dtype=float)
        row = {"Bound_name": bound, "Strategy": strategy, "View_perturbed": -1 if v is None else v + 1, "sigma": sigma,
               "Optim_seconds": t, **certify(mv, bound, cert, u), **m, **mv_post(mv)}
        if v is not None:
            row.update(rho0_v=float(clean_rho[v]), rho_v=float(rho[v]), d_rho_v=float(rho[v] - clean_rho[v]),
                       View_alone_risk=view_diag.evaluate([mv.posterior_Qv[v]], np.ones(1))[0])
        return row

    # clean weights (sigma = 0) and the clean controls with the same extra budget
    mv.clear_posteriors()
    t = optimize(mv, bound, clean_cert, unl_for(bound, cell.Xunl))
    rho0, Q0 = np.asarray(mv.posterior_rho, dtype=float).copy(), [np.asarray(q, dtype=float).copy() for q in mv.posterior_Qv]
    clean_diag = mv_test(mv, cell.Xtest, cell.y_test)
    rows = [record("clean", None, 0., clean_cert, clean_diag, t, rho0, None)]
    clean_risk = rows[0]["Risk"]
    for strategy, lq in (("adapt_rho_clean_control", False), ("adapt_both_clean_control", True)):
        t = optimize(mv, bound, clean_cert, unl_for(bound, cell.Xunl), init=(rho0, Q0), learn_q=lq)
        rows.append(record(strategy, None, 0., clean_cert, clean_diag, t, rho0, None))
    for v in range(cell.V):
        for sigma in SIGMAS:
            Xc, Xt = noisy(cell.Xcert, "cert", v, sigma), noisy(cell.Xtest, "test", v, sigma)
            cert = (Xc, cell.y_cert)
            diag = mv_test(mv, Xt, cell.y_test)
            vdiag = sv_test(type("T", (), {"_estimators": mv._estimators_views[v]})(), Xt[v], cell.y_test)
            mv.posterior_rho, mv.posterior_Qv = rho0.astype(np.float32), [q.astype(np.float32) for q in Q0]
            mv.alpha_v = mv.alpha = None
            rows.append(record("frozen", v, sigma, cert, diag, 0., rho0, vdiag))
            if sigma == 0:
                continue
            for strategy, lq in (("adapt_rho", False), ("adapt_both", True)):
                t = optimize(mv, bound, cert, unl_for(bound, noisy(cell.Xunl, "unl", v, sigma)), init=(rho0, Q0), learn_q=lq)
                rows.append(record(strategy, v, sigma, cert, diag, t, rho0, vdiag))
        last = [r for r in rows if r.get("View_perturbed") == v + 1 and r["sigma"] == SIGMAS[-1]]
        log(f"    view {v + 1}: rho0 {rho0[v]:.3f}; sigma {SIGMAS[-1]}: " +
            ", ".join(f"{r['Strategy']} rho {r['rho_v']:.3f} risk {r['Risk']:.3f}" for r in last))
    for r in rows:
        r["Clean_risk"] = clean_risk
    return rows


EXPERIMENTS = {"concat": exp_concat, "reeval": exp_reeval, "trees": exp_trees, "delta": exp_delta,
               "weights": exp_weights, "noise": exp_noise}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=sorted(EXPERIMENTS))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--file", required=True, help="main-grid file stem, e.g. Multiple-Features_4vs9")
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--bounds", nargs="+", default=None)
    ap.add_argument("--alphas", nargs="+", type=float, default=list(ORDERS))
    ap.add_argument("--prefixes", nargs="+", type=int, default=[25, 50, 100, 200])
    ap.add_argument("--results-root", default=None, help="folder holding results-paper-main (reeval)")
    ap.add_argument("--out", required=True, help="output root (a sub-folder per experiment)")
    args = ap.parse_args()
    if args.experiment == "reeval" and not args.results_root:
        ap.error("reeval needs --results-root")
    out_dir = os.path.join(args.out, args.experiment, f"s_labeled-{int(round(args.fraction * 100))}", args.config)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"{args.file}.csv")
    log_file = open(out_file.replace(".csv", ".log"), "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    done = pd.read_csv(out_file) if os.path.exists(out_file) else None
    rows = done.to_dict("records") if done is not None else []
    seeds_done = set(done.Seed) if done is not None else set()
    data = load_data(args.dataset, args.task)
    log(f"=== {args.experiment} {args.file} {args.config} s={args.fraction} seeds {args.seeds}")
    for seed in args.seeds:
        if seed in seeds_done:
            continue
        t0 = time.time()
        cell = Cell(data, args.config, args.fraction, seed)
        log(f"--- seed {seed} ({cell.sizes()})")
        new = EXPERIMENTS[args.experiment](cell, args, log)
        meta = {"Experiment": args.experiment, "File": args.file, "Dataset": args.dataset, "Task": args.task, "Config": args.config,
                "Labeled_fraction": args.fraction, "Seed": seed, "Run": seed + 1, **cell.sizes(),
                "Split_unit": "row" if cell.fit_groups is None else "group"}
        rows += [{**meta, **r} for r in new]
        pd.DataFrame(rows).to_csv(out_file, index=False)
        log(f"    seed {seed} done in {time.time() - t0:.1f}s -> {out_file}")
    log("=== done")


if __name__ == "__main__":
    main()
