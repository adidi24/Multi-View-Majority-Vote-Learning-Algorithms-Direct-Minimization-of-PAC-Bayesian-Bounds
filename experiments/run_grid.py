#!/usr/bin/env python3
"""
Run a grid of experiments (experiments/run_experiments.py) in parallel CPU processes.

The optimizations work on tiny tensors (one weight per voter), so many single-threaded CPU
processes are much faster than the GPU. Each job is one (dataset, task, configuration, labeled
fraction) with all its alphas and runs; the CSVs are resumable (finished runs are skipped).

Example:
    python experiments/run_grid.py --stage 1 --workers 14
"""
import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (dataset key, task, tag) of the historical binary results (results/)
BINARY_TASKS = [
    ("mfeat-large", "ovo:4:9", "4vs9"),
    ("mfeat-large", "ovo:1:7", "1vs7"),
    ("mfeat-large", "ovo:5:6", "5vs6"),
    ("fashion-1", "ovo:4:6", "4vs6"),
    ("fashion-1", "ovo:5:9", "5vs9"),
    ("fashion-1", "ovo:0:2", "0vs2"),
    ("emnist-1", "ovo:13:14", "13vs14"),
    ("mushrooms", "none", "evsp"),
    ("ptb", "ovr:13", "13vsrest"),
    ("nus", "none", "mult"),
]
CONFIGS = ["stump", "weak_learner", "strong_learner"]

STAGES = {
    # main comparison with the historical CSVs: 10% and 50% labeled, KL and Renyi 1.1
    1: dict(tasks=BINARY_TASKS, configs=CONFIGS, s_labeled=[0.1, 0.5], alphas=[1, 1.1]),
    # remaining labeled fractions
    2: dict(tasks=BINARY_TASKS, configs=CONFIGS, s_labeled=[0.05, 0.2, 0.3, 0.4], alphas=[1, 1.1]),
    # Renyi order 2 (Fig. 15)
    3: dict(tasks=BINARY_TASKS, configs=CONFIGS, s_labeled=[0.1, 0.5], alphas=[2]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--out", default="results-fix")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these dataset keys")
    ap.add_argument("--version", choices=["legacy", "paper"], default="legacy")
    ap.add_argument("--constraint-method", choices=["barrier", "barrier_growing", "cooper_nupi"], default="barrier")
    args = ap.parse_args()

    st = STAGES[args.stage]
    jobs = []
    for (ds, task, tag), cfg, s in itertools.product(st["tasks"], st["configs"], st["s_labeled"]):
        if args.only and ds not in args.only:
            continue
        cmd = [sys.executable, os.path.join(ROOT, "experiments", "run_experiments.py"),
               "--dataset", ds, "--task", task, "--tag", tag, "--configs", cfg,
               "--s-labeled", str(s), "--alphas", *map(str, st["alphas"]),
               "--runs", str(args.runs), "--out", args.out]
        if args.version == "paper":
            cmd.extend(["--version", "paper", "--seed-mode", "paired", "--constraint-method", args.constraint_method])
            if args.constraint_method == "cooper_nupi":
                cmd.extend(["--bounds", "C_TND"])
        elif args.constraint_method != "barrier":
            ap.error("use --version paper for this constraint method")
        jobs.append((f"{ds}_{tag}_{cfg}_{s}", cmd))

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MVPB_DEVICE="cpu", PYTHONUNBUFFERED="1")
    log_dir = os.path.join(ROOT, args.out, "logs")
    if args.version == "paper":
        log_dir = os.path.join(ROOT, args.out, "paper", args.constraint_method, "logs")
    os.makedirs(log_dir, exist_ok=True)
    print(f"stage {args.stage}: {len(jobs)} jobs on {args.workers} workers", flush=True)
    t0 = time.time()

    def run(name, cmd):
        with open(os.path.join(log_dir, f"job_{name}.out"), "a", encoding="utf-8") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        return name, r.returncode

    done = failures = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run, n, c) for n, c in jobs]
        for f in as_completed(futs):
            name, rc = f.result()
            done += 1
            failures += int(rc != 0)
            print(f"[{done}/{len(jobs)}] {'OK ' if rc == 0 else 'ERR'} {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if failures:
        raise SystemExit(f"{failures} experiment job(s) failed")
    print("stage done", flush=True)


if __name__ == "__main__":
    main()
