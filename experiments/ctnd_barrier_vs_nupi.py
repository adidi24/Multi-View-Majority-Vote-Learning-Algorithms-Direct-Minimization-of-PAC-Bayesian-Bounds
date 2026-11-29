#!/usr/bin/env python3
"""
Multi-view C-tandem bound: log-barrier (current method, optimizeCTND_mv_torch) vs Lagrange multipliers
updated by nuPI with Cooper (optimizeCTND_mv_nupi_torch). Experimental comparison only.

Same splits, voters, seeds as the stage-1 runs (run_experiments.py, alpha = 1 i.e. KL), same objective F,
same constraints g_1 = r_max - 1/2 <= 0 and g_2 = e_max - 1/4 <= 0, same primal optimizer (COCOB), same
uniform initialisation, same maximum number of iterations and stopping rule. For each run and method:
F before penalisation and the residuals g_j (evaluated in the same way for both methods, from the final
posteriors), the certificate (exact C-tandem bound: 1 if r_max >= 1/2), the test risk of the majority
vote, the time and the number of iterations. Infeasible runs are kept.

    python experiments/ctnd_barrier_vs_nupi.py grid --workers 14            # all stage-1 binary tasks
    python experiments/ctnd_barrier_vs_nupi.py run --dataset mushrooms --task none --tag evsp --configs stump --s-labeled 0.1
    python experiments/ctnd_barrier_vs_nupi.py report
"""
import argparse
import contextlib
import io
import itertools
import os
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

OUT = "results-ctnd-nupi"
# primary nuPI setting fixed before the runs (lr=0.1, Kp=1, Ki=1, nu=0); lr=0.01 and lr=1 as sensitivity
METHODS = {
    "barrier": dict(constraint_method="barrier"),
    "nupi_lr0.1": dict(constraint_method="cooper_nupi", nupi_kwargs=dict(lr=0.1, Kp=1.0, Ki=1.0, ema_nu=0.0)),
    "nupi_lr0.01": dict(constraint_method="cooper_nupi", nupi_kwargs=dict(lr=0.01, Kp=1.0, Ki=1.0, ema_nu=0.0)),
    "nupi_lr1": dict(constraint_method="cooper_nupi", nupi_kwargs=dict(lr=1.0, Kp=1.0, Ki=1.0, ema_nu=0.0)),
}


def ctnd_inputs(mv):
    """Statistics optimised by optimize_rho('C_TND') (out-of-bag), as in MultiViewMajorityVoteLearner.optimize_rho."""
    import torch
    from mvpb import util
    risks_views, ns_g = mv.risks(None, True)
    joint, ns_e = mv.multiview_joint_errors(None, True)
    g = util.safe_divide(risks_views, ns_g)
    e = util.safe_divide(joint, ns_e)
    return torch.from_numpy(g), torch.from_numpy(e), torch.tensor(np.min(ns_g)), torch.tensor(np.min(ns_e))


def objective_and_residuals(mv, inputs):
    """F (before penalisation) and (g_1, g_2) at the final posteriors of mv, identical for every method."""
    import torch
    from mvpb.bounds.c_bound import c_tandem_bound as ct
    from mvpb.util import uniform_distribution
    g, e, ng, ne = inputs
    V, M = g.shape
    logits_Q = [torch.log(torch.as_tensor(q, dtype=torch.float32)) for q in mv.posterior_Qv]
    logits_rho = torch.log(torch.as_tensor(mv.posterior_rho, dtype=torch.float32))
    with torch.no_grad():
        F, r_max, e_max, _, _ = ct.compute_mv_loss(g, e, logits_Q, logits_rho, [uniform_distribution(M)] * V, uniform_distribution(V), ng, ne, 0.05, 1, None)
        res = ct.ctnd_constraint_residuals(r_max, e_max)
    return float(F), float(res[0]), float(res[1])


def run_job(args):
    import torch
    import run_experiments as rexp
    from data import train_test_split, s1_s2_split
    from mvpb import MultiViewMajorityVoteLearner

    os.makedirs(os.path.join(ROOT, OUT, "logs"), exist_ok=True)
    cfg_key, s1 = args.configs, args.s_labeled
    cfg = rexp.CONFIGS[cfg_key]
    cfg_name = cfg.get("name", cfg_key)
    k_idx = rexp.OLD_CFG_ORDER.index(cfg_name)
    i_idx = rexp.OLD_S_LABELED.index(s1)
    out_file = os.path.join(ROOT, OUT, f"{args.dataset}_{args.tag}_{cfg_key}_s{int(round(s1 * 100))}.csv")
    done = pd.read_csv(out_file) if os.path.exists(out_file) else None
    rows = done.to_dict("records") if done is not None else []
    done_runs = set(done["run"]) if done is not None else set()

    dataset = rexp.make_dataset(args.dataset)
    np.random.seed(0)
    Xs, y, test_size = rexp.prepare(dataset, args.task)
    select_k = getattr(dataset, "select_chi2", None)
    methods = args.methods or list(METHODS)

    for run in range(args.runs):
        if run + 1 in done_runs:
            continue
        seed = run * (i_idx + 1) * 1 * (k_idx + 1)        # alpha = 1 -> j_idx = 0, as in the stage-1 runs
        torch.manual_seed(seed)
        Xs_tr, y_tr, Xs_te, y_te = train_test_split(Xs, y, test_size=test_size, random_state=seed)
        Xs_tr, y_tr, _, _ = s1_s2_split(Xs_tr, y_tr, s1_size=s1, random_state=seed)
        mv = MultiViewMajorityVoteLearner(nb_estimators=cfg["n_estimators"], nb_views=len(Xs_tr), depth=cfg["max_depth"],
                                          used_feature_rate=cfg["max_features"], random_state=run, select_k=select_k)
        mv.fit([x.copy() for x in Xs_tr], y_tr)
        inputs = ctnd_inputs(mv)
        for name in methods:
            kw = METHODS[name]
            mv.clear_posteriors()
            torch.manual_seed(seed)
            info = {}
            buf = io.StringIO()
            t0 = time.time()
            with warnings.catch_warnings(), contextlib.redirect_stdout(buf):
                warnings.simplefilter("ignore", UserWarning)
                mv.optimize_rho("C_TND", labeled_data=None, unlabeled_data=None, incl_oob=True, max_iter=args.max_iter,
                                alpha=1, optim_info=info if kw["constraint_method"] != "barrier" else None, **kw)
            dt = time.time() - t0
            m = re.search(r"Convergence reached after (\d+) iterations", buf.getvalue())
            iters = info.get("iterations", int(m.group(1)) + 1 if m else args.max_iter)
            F, g1, g2 = objective_and_residuals(mv, inputs)
            cert = mv.bound("C_TND", labeled_data=None, unlabeled_data=None, incl_oob=True, alpha=1)
            _, test_risk = mv.predict_MV([x.copy() for x in Xs_te], y_te)
            _, test_gibbs, _ = mv.mv_risk((Xs_te, y_te), incl_oob=False)
            mu = info.get("multipliers", [np.nan, np.nan])
            rows.append(dict(dataset=dataset._name, tag=args.tag, config=cfg_name, s_labeled=s1, run=run + 1, seed=seed, method=name,
                             iterations=iters, time_s=round(dt, 3), F=F, g1_rmax_minus_half=g1, g2_emax_minus_quarter=g2,
                             feasible_g1=g1 < 0, feasible_all=(g1 < 0) and (g2 <= 0), certificate=cert[0],
                             certificate_raw=mv.last_raw_bound, mu1=mu[0], mu2=mu[1], test_risk=test_risk,
                             test_gibbs=test_gibbs, n_g=cert[6], n_e=cert[7]))
            print(f"run {run + 1} {name:12s} it={iters:4d} t={dt:6.1f}s F={F:.4f} g=({g1:+.4f},{g2:+.4f}) "
                  f"cert={cert[0]:.4f} mu=({mu[0]:.3g},{mu[1]:.3g}) test={test_risk:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out_file, index=False)
    print("=== done", flush=True)


TASKS = None


def grid(args):
    from run_grid import BINARY_TASKS, CONFIGS
    jobs = []
    for (ds, task, tag), cfg, s in itertools.product(BINARY_TASKS, CONFIGS, [0.1, 0.5]):
        if args.only and ds not in args.only:
            continue
        cmd = [sys.executable, os.path.abspath(__file__), "run", "--dataset", ds, "--task", task, "--tag", tag,
               "--configs", cfg, "--s-labeled", str(s), "--runs", str(args.runs), "--max-iter", str(args.max_iter)]
        jobs.append((f"{ds}_{tag}_{cfg}_{s}", cmd))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MVPB_DEVICE="cpu", PYTHONUNBUFFERED="1")
    log_dir = os.path.join(ROOT, OUT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    print(f"{len(jobs)} jobs on {args.workers} workers", flush=True)
    t0 = time.time()

    def run(name, cmd):
        with open(os.path.join(log_dir, f"{name}.log"), "a", encoding="utf-8") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        return name, r.returncode

    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for f in as_completed([ex.submit(run, n, c) for n, c in jobs]):
            name, rc = f.result()
            done += 1
            print(f"[{done}/{len(jobs)}] {'OK ' if rc == 0 else 'ERR'} {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def report(args):
    files = [os.path.join(ROOT, OUT, f) for f in os.listdir(os.path.join(ROOT, OUT)) if f.endswith(".csv")]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["task"] = df["dataset"] + "_" + df["tag"]
    key = ["task", "config", "s_labeled", "run"]
    # keep the runs evaluated by every method (paired comparison)
    n_methods = df["method"].nunique()
    df = df.groupby(key).filter(lambda g: g["method"].nunique() == n_methods)
    order = [m for m in METHODS if m in df["method"].unique()]
    L = ["# C-tandem (multi-view): log-barrier vs nuPI (Cooper)", "",
         f"{df.groupby(key).ngroups} paired runs ({df['task'].nunique()} tasks x configs x labeled fractions x runs), "
         f"alpha = 1 (KL), out-of-bag statistics, same voters/splits/seeds/initialisation/iterations for every method.", "",
         "Certificate = exact C-tandem bound of the final posteriors (1 when r_max >= 1/2, capped at 1). "
         "F = objective before penalisation; g1 = r_max - 1/2, g2 = e_max - 1/4 (feasible when < 0).", "",
         "## 1. All runs", ""]
    agg = df.groupby("method").agg(feasible_g1=("feasible_g1", "mean"), feasible_all=("feasible_all", "mean"),
                                   certificate=("certificate", "mean"), F=("F", "mean"), g1=("g1_rmax_minus_half", "mean"),
                                   g2=("g2_emax_minus_quarter", "mean"), test_risk=("test_risk", "mean"),
                                   time_s=("time_s", "mean"), iterations=("iterations", "mean")).loc[order].round(4)
    L += [agg.to_markdown(), ""]
    base = df[df["method"] == "barrier"].set_index(key)
    L += ["## 2. Paired differences with the barrier (method - barrier)", "",
          "`better`/`worse`: share of runs where the certificate differs by more than 1e-4.", ""]
    out = []
    for m in order:
        if m == "barrier":
            continue
        d = df[df["method"] == m].set_index(key)
        diff = (d["certificate"] - base["certificate"]).dropna()
        out.append(dict(method=m, mean_cert_diff=diff.mean(), median=diff.median(), min=diff.min(), max=diff.max(),
                        better=(diff < -1e-4).mean(), worse=(diff > 1e-4).mean(),
                        test_risk_diff=(d["test_risk"] - base["test_risk"]).mean(),
                        time_ratio=(d["time_s"] / base["time_s"]).median()))
    L += [pd.DataFrame(out).set_index("method").round(4).to_markdown(), ""]
    L += ["## 3. By configuration and labeled fraction (certificate, mean)", ""]
    piv = df.pivot_table(index=["config", "s_labeled"], columns="method", values="certificate", aggfunc="mean")[order].round(4)
    L += [piv.to_markdown(), ""]
    L += ["## 4. Share of runs with r_max < 1/2", ""]
    piv = df.pivot_table(index=["config", "s_labeled"], columns="method", values="feasible_g1", aggfunc="mean")[order].round(3)
    L += [piv.to_markdown(), ""]
    L += ["## 5. Runs where the barrier is infeasible or the bound trivial", ""]
    hard = base[(~base["feasible_all"]) | (base["certificate"] >= 1 - 1e-12)].index
    if len(hard):
        sub = df.set_index(key).loc[hard].reset_index()
        L += [sub.pivot_table(index=key, columns="method", values="certificate")[order].round(4).to_markdown(), ""]
    else:
        L += ["None.", ""]
    L += ["## 6. Final multipliers (nuPI)", ""]
    L += [df[df["method"] != "barrier"].groupby("method")[["mu1", "mu2"]].describe().round(4).to_markdown(), ""]
    with open(os.path.join(ROOT, OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", required=True)
    r.add_argument("--task", default="none")
    r.add_argument("--tag", required=True)
    r.add_argument("--configs", required=True)
    r.add_argument("--s-labeled", type=float, required=True)
    r.add_argument("--runs", type=int, default=10)
    r.add_argument("--max-iter", type=int, default=1000)
    r.add_argument("--methods", nargs="*", default=None)
    g = sub.add_parser("grid")
    g.add_argument("--workers", type=int, default=12)
    g.add_argument("--runs", type=int, default=10)
    g.add_argument("--max-iter", type=int, default=1000)
    g.add_argument("--only", nargs="*", default=None)
    sub.add_parser("report")
    args = ap.parse_args()
    {"run": run_job, "grid": grid, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
