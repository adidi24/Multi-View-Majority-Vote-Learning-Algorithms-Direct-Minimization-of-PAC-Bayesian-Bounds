#!/usr/bin/env python3
"""
Attribution of the differences between the historical and the paper certificates (multi-view, alpha = 1).

Same paper protocol for everything (fit/certification split, patient groups for PTB, fit-only preprocessing,
same forest): only the bound code changes. For each bound, two posteriors are learned on the certification
sample, one with the historical optimiser (legacy formulas, learned lambda/gamma, schedulers, early stop) and
one with the paper optimiser, and each posterior is certified with both the legacy and the paper formulas
(legacy evaluation on the same independent sample: `bound(..., labeled_data=cert, incl_oob=False)`).

    paper(P) - legacy(P)   formula effect at a fixed posterior
    paper(L) - paper(P)    optimiser effect under the paper formula   (and legacy(L) - legacy(P))
    paper(P) - legacy(L)   total effect of the new bound code at fixed protocol and trees

--tree-features sqrt repeats it with the historical trees, which links these runs to the OOB re-run.

    python experiments/run_attribution.py run --dataset mfeat-large --task ovo:4:9 --config weak_learner --fraction 0.1
    python experiments/run_attribution.py grid --workers 8 --out <dir>
"""
import argparse
import itertools
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BOUNDS = ['PBkl', 'PBkl_inv', 'TND_DIS', 'TND_DIS_inv', 'TND', 'TND_inv', 'DIS', 'DIS_inv', 'Cbound', 'C_TND']
UNLABELED = {'TND_DIS', 'TND_DIS_inv', 'DIS', 'DIS_inv', 'Cbound'}


def run(args):
    import torch
    from experiments.run_experiments import CONFIGS, make_dataset, prepare, paper_splits, paper_preprocess
    from experiments.paper_trials import VoteDiagnostics
    from mvpb import MultiViewMajorityVoteLearner
    from mvpb.util import BINARY_ONLY_BOUNDS

    cfg = CONFIGS[args.config]
    out_dir = Path(args.out) / f"trees-{args.tree_features}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.dataset}_{args.task.replace(':', '-')}_{args.config}_s{args.fraction}.csv"
    done = pd.read_csv(out_file) if out_file.exists() else None
    rows = done.to_dict("records") if done is not None else []
    done_seeds = set(done["Seed"]) if done is not None else set()

    dataset = make_dataset(args.dataset)
    np.random.seed(0)
    Xs, y, test_size, groups = prepare(dataset, args.task, "paper", return_groups=True)
    multiclass = len(np.unique(y)) > 2
    for seed in args.seeds:
        if seed in done_seeds:
            continue
        t0 = time.time()
        torch.manual_seed(seed)
        parts = paper_splits(Xs, y, test_size, seed, args.fraction, .5, groups)
        X_fit, X_cert, X_test, X_unl = paper_preprocess(parts, getattr(dataset, "rate_missing_values", None))
        cert = (X_cert, parts["cert"][1])
        mv = MultiViewMajorityVoteLearner(nb_estimators=cfg["n_estimators"], nb_views=len(X_fit), depth=cfg["max_depth"],
                                          used_feature_rate=cfg["max_features"], random_state=seed,
                                          select_k=getattr(dataset, "select_chi2", None),
                                          tree_max_features=cfg["max_features"] if args.tree_features == "config" else "sqrt")
        mv.fit(list(X_fit), parts["fit"][1])
        test = VoteDiagnostics(mv._estimators_views, X_test, parts["test"][1])
        for bound in BOUNDS:
            if bound in BINARY_ONLY_BOUNDS and multiclass:
                continue
            unl = X_unl if bound in UNLABELED and len(X_unl[0]) else None
            for source in ("paper", "legacy"):
                mv.clear_posteriors()
                torch.manual_seed(seed)
                t1 = time.time()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if source == "paper":
                        mv.optimize_rho(bound, labeled_data=cert, unlabeled_data=unl, incl_oob=False, max_iter=args.max_iter,
                                        alpha=1, version="paper", simultaneous=True)
                    else:
                        mv.optimize_rho(bound, labeled_data=cert, unlabeled_data=unl, incl_oob=False, max_iter=args.max_iter,
                                        optimise_lambda_gamma=True, alpha=1)
                secs = time.time() - t1
                risk, test_gibbs, test_joint = test.evaluate(mv.posterior_Qv, mv.posterior_rho)
                for formula in ("paper", "legacy"):
                    kw = dict(version="paper", simultaneous=True) if formula == "paper" else {}
                    out = mv.bound(bound, labeled_data=cert, unlabeled_data=unl, incl_oob=False, alpha=1, **kw)
                    rows.append(dict(Dataset=args.dataset, Task=args.task, Config=args.config, Labeled_fraction=args.fraction,
                                     Tree_features=args.tree_features, Seed=seed, Bound_name=bound, Posterior=source,
                                     Formula=formula, Bound=out[0], Bound_raw=mv.last_raw_bound, Risk=risk,
                                     Test_Gibbs=test_gibbs, Test_Joint_Error=test_joint, Gibbs_Risk=out[1],
                                     Join_Error=out[2], Disagreement=out[3], DIV_QP=out[4], DIV_RhoPi=out[5],
                                     n_g=out[6], n_e=out[7], n_d=out[8], n_fit=len(parts["fit"][1]),
                                     n_cert=len(parts["cert"][1]), Optim_seconds=secs))
        pd.DataFrame(rows).to_csv(out_file, index=False)
        print(f"seed {seed} done in {time.time() - t0:.1f}s -> {out_file}", flush=True)
    print("=== done", flush=True)


def grid(args):
    from experiments.run_grid import BINARY_TASKS, CONFIGS
    jobs = []
    for (ds, task, tag), cfg, frac, tf in itertools.product(BINARY_TASKS, CONFIGS, [0.1, 0.5], args.tree_features_list):
        cmd = [sys.executable, str(Path(__file__).resolve()), "run", "--dataset", ds, "--task", task, "--config", cfg,
               "--fraction", str(frac), "--tree-features", tf, "--out", args.out, "--max-iter", str(args.max_iter)]
        jobs.append((f"{ds}_{tag}_{cfg}_{frac}_{tf}", cmd))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MVPB_DEVICE="cpu", PYTHONUNBUFFERED="1")
    log_dir = Path(args.out) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def launch(name, cmd):
        with open(log_dir / f"{name}.log", "a", encoding="utf-8") as f:
            return name, subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode

    with ThreadPoolExecutor(args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(launch, n, c) for n, c in jobs]), 1):
            name, rc = fut.result()
            print(f"[{i}/{len(jobs)}] {'OK ' if rc == 0 else 'ERR'} {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", required=True)
    r.add_argument("--task", required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--fraction", type=float, required=True)
    r.add_argument("--tree-features", choices=["config", "sqrt"], default="config")
    r.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    r.add_argument("--max-iter", type=int, default=1000)
    r.add_argument("--out", default=str(ROOT / "results-paper-attribution"))
    g = sub.add_parser("grid")
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--tree-features-list", nargs="+", default=["config", "sqrt"])
    g.add_argument("--max-iter", type=int, default=1000)
    g.add_argument("--out", default=str(ROOT / "results-paper-attribution"))
    args = ap.parse_args()
    {"run": run, "grid": grid}[args.cmd](args)


if __name__ == "__main__":
    main()
