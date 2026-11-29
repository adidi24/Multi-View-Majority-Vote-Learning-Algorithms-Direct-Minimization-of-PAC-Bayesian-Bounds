#!/usr/bin/env python3
"""
Schedule paired ablations of the paper protocol.
All jobs go into one pool of CPU processes, in priority order (stage order below); every job is resumable.

Stages (paper protocol, fixed log-barrier unless stated, seeds 0-9 paired with the main grid):
  ptb-patient    PTB 13 vs rest with patient-level splits (the main grid split ECGs independently)
  oob-protocol   paper certificates on out-of-bag samples (voters fitted on all the labeled data), alpha 1 and
                 1.1, all binary tasks: the second protocol of the paper, next to the certification split
  growing        increasing barrier t (1 -> x1.5 / 25 updates -> 100) vs fixed t = 100, all binary tasks
  attribution    legacy vs paper bound code at fixed protocol and trees (formula / optimiser), trees config & sqrt
  trees-sqrt     sqrt(d) features per split (historical trees) instead of the configured fraction
  nus-concepts   NUS-WIDE concepts flowers / vehicle / rocks / cars, and birds / flowers balanced
  ptb-balanced   PTB 13 vs rest with the classes balanced (historical one-vs-rest balancing)
  ptb-impute     PTB preprocessing (dropped features, medians) computed on all rows instead of the fitting part
  relation-ptb   TND_DIS(_inv) with / without the disagreement-relation penalty, PTB with patient splits
  no-unlabeled   disagreement-based bounds without the unlabeled sample
  ctnd-quarter   C_TND with the historical training constraint U_e <= 1/4
  optimizer      3000 instead of 1000 updates, and no weight decay (4 tasks, 10% labeled)
  multiclass     Corel, Multiple-Features, Fashion-MNIST, MNIST, EMNIST (multiclass), weak and depth-20 trees
  alpha2         Renyi order 2 used for learning (sensitivity)

    python experiments/run_ablation_queue.py --results-root <dir> --workers 22 [--stages ...] [--wait]
"""
import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_grid import BINARY_TASKS, CONFIGS  # noqa: E402

FRACTIONS = [0.1, 0.5]
STAGES = ["ptb-patient", "oob-protocol", "growing", "attribution", "trees-sqrt", "nus-concepts", "ptb-balanced", "ptb-impute",
          "relation-ptb", "no-unlabeled", "ctnd-quarter", "optimizer", "multiclass", "alpha2",
          # Additional experiments supplement the main grid.
          "plan-concat", "flowers", "plan-weights", "plan-noise", "fractions", "plan-reeval", "plan-trees", "plan-delta", "cert-share"]
FLOWERS = ("nus", "concept:flowers", "flowers")
PLAN_TASKS = BINARY_TASKS + [FLOWERS]                       # birds kept as the sensitivity analysis
PARAM_TASKS = [t for t in BINARY_TASKS if t[2] in ("4vs9", "4vs6", "evsp")]   # reduced scope of the plan
FILE_NAMES = {"mfeat-large": "Multiple-Features", "fashion-1": "Fashion-MNIST-MV", "emnist-1": "EMNIST-Letters-MV",
              "mushrooms": "Mushrooms", "ptb": "PTB-XL+", "nus": "NUS-WIDE-OBJECT"}
NUS_CONCEPTS = ["concept:flowers", "concept:vehicle", "concept:rocks", "concept:cars",
                "concept:birds:balanced", "concept:flowers:balanced"]
MULTICLASS = [("corel", "none", "mult"), ("mfeat-large", "none", "mult"), ("fashion-1", "none", "mult"),
              ("mnist-1", "none", "mult"), ("emnist-1", "none", "mult")]
OPTIM_TASKS = [t for t in BINARY_TASKS if t[2] in ("4vs9", "4vs6", "evsp", "13vs14")]
DIS_BOUNDS = ["TND_DIS", "TND_DIS_inv", "DIS", "DIS_inv", "Cbound"]


def runner(*args):
    return [sys.executable, str(ROOT / "experiments" / "run_experiments.py"), "--version", "paper", "--runs", "10", *args]


def exp(ds, task, tag, cfg, frac, alpha, out, *extra):
    return runner("--dataset", ds, "--task", task, "--tag", tag, "--configs", cfg, "--s-labeled", str(frac),
                  "--alphas", str(alpha), "--out", out, *extra)


def jobs_for(stage, R):
    main = str(R / "results-paper-main")
    grid = list(itertools.product(BINARY_TASKS, CONFIGS, FRACTIONS))
    ptb = [("ptb", "ovr:13", "13vsrest")]
    if stage == "ptb-patient":
        return [(f"{tag}_{c}_{f}_a{a}", exp(ds, t, tag, c, f, a, main))
                for (ds, t, tag), c, f, a in itertools.product(ptb, CONFIGS, FRACTIONS, [1, 1.1])]
    if stage == "oob-protocol":
        return [(f"{ds}_{tag}_{c}_{f}_a{a}", exp(ds, t, tag, c, f, a, main, "--protocol", "oob"))
                for (ds, t, tag), c, f, a in itertools.product(BINARY_TASKS, CONFIGS, FRACTIONS, [1, 1.1])]
    if stage == "growing":
        return [(f"{ds}_{tag}_{c}_{f}", exp(ds, t, tag, c, f, 1, main, "--constraint-method", "barrier_growing"))
                for (ds, t, tag), c, f in grid]
    if stage == "attribution":
        return [(f"{ds}_{tag}_{c}_{f}_{tf}", [sys.executable, str(ROOT / "experiments" / "run_attribution.py"), "run",
                                             "--dataset", ds, "--task", t, "--config", c, "--fraction", str(f),
                                             "--tree-features", tf, "--out", str(R / "results-paper-attribution")])
                for ((ds, t, tag), c, f), tf in itertools.product(grid, ["config", "sqrt"])]
    if stage == "trees-sqrt":
        return [(f"{ds}_{tag}_{c}_{f}", exp(ds, t, tag, c, f, 1, main, "--tree-features", "sqrt")) for (ds, t, tag), c, f in grid]
    if stage == "nus-concepts":
        return [(f"nus_{t.replace(':', '-')}_{c}_{f}", exp("nus", t, t.split(":", 1)[1].replace(":", "-"), c, f, 1, main))
                for t, c, f in itertools.product(NUS_CONCEPTS, CONFIGS, FRACTIONS)]
    if stage == "ptb-balanced":
        return [(f"ptb-bal_{c}_{f}", exp("ptb", "ovr:13:balanced", "13vsrest-balanced", c, f, 1, main))
                for c, f in itertools.product(CONFIGS, FRACTIONS)]
    if stage == "ptb-impute":
        return [(f"ptb-impute_{c}_{f}", exp("ptb", "ovr:13", "13vsrest", c, f, 1, main, "--impute-scope", "all"))
                for c, f in itertools.product(CONFIGS, FRACTIONS)]
    if stage == "relation-ptb":
        return [(f"relation-ptb_{c}_{f}", [sys.executable, str(ROOT / "experiments" / "run_relation_ablation.py"), "run",
                                           "--dataset", "ptb", "--task", "ovr:13", "--config", c, "--fraction", str(f),
                                           "--alphas", "1", "1.1", "--out", str(R / "results-paper-pairs-patient")])
                for c, f in itertools.product(CONFIGS, FRACTIONS)]
    if stage == "no-unlabeled":
        return [(f"{ds}_{tag}_{c}_{f}", exp(ds, t, tag, c, f, 1, main, "--no-unlabeled", "--bounds", *DIS_BOUNDS))
                for (ds, t, tag), c, f in grid]
    if stage == "ctnd-quarter":
        return [(f"{ds}_{tag}_{c}_{f}", exp(ds, t, tag, c, f, 1, main, "--bounds", "C_TND", "--ctnd-joint-constraint"))
                for (ds, t, tag), c, f in grid]
    if stage == "optimizer":
        return [(f"{ds}_{tag}_{c}_{name}", exp(ds, t, tag, c, 0.1, 1, main, *extra))
                for (ds, t, tag), c, (name, extra) in itertools.product(
                    OPTIM_TASKS, CONFIGS, [("iter3000", ["--max-iter", "3000"]), ("wd0", ["--weight-decay", "0"])])]
    if stage == "multiclass":
        return [(f"{ds}_{tag}_{c}_{f}", exp(ds, t, tag, c, f, 1, main))
                for (ds, t, tag), c, f in itertools.product(MULTICLASS, ["weak_learner", "strong_learner_d20"], FRACTIONS)]
    if stage == "alpha2":
        return [(f"{ds}_{tag}_{c}_{f}", exp(ds, t, tag, c, f, 2, main)) for (ds, t, tag), c, f in grid]
    plan_out = str(R / "results-plan-xp")

    def plan(name, tasks, cfgs, fracs, *extra):
        return [(f"{ds}_{tag}_{c}_{f}", [sys.executable, str(ROOT / "experiments" / "run_plan_xp.py"), name,
                                        "--dataset", ds, "--task", t, "--file", f"{FILE_NAMES[ds]}_{tag}", "--config", c,
                                        "--fraction", str(f), "--out", plan_out, *extra])
                for (ds, t, tag), c, f in itertools.product(tasks, cfgs, fracs)]
    if stage == "plan-concat":
        return plan("concat", PLAN_TASKS, CONFIGS, FRACTIONS)
    if stage == "flowers":      # complete the grid of NUS flowers (alpha 1 already in the nus-concepts stage)
        ds, t, tag = FLOWERS
        return ([(f"flowers_{c}_{f}_a{a}", exp(ds, t, tag, c, f, a, main)) for c, f, a in itertools.product(CONFIGS, FRACTIONS, [1.1, 2])]
                + [(f"flowers-oob_{c}_{f}_a{a}", exp(ds, t, tag, c, f, a, main, "--protocol", "oob"))
                   for c, f, a in itertools.product(CONFIGS, FRACTIONS, [1, 1.1])])
    if stage == "plan-weights":
        return plan("weights", PLAN_TASKS, CONFIGS, FRACTIONS)
    if stage == "plan-noise":
        return plan("noise", [BINARY_TASKS[0]], ["weak_learner"], FRACTIONS, "--bounds", "TND_inv")
    if stage == "fractions":
        return [(f"{ds}_{tag}_{c}_{f}", exp(ds, t, tag, c, f, 1, main))
                for (ds, t, tag), c, f in itertools.product(PLAN_TASKS, CONFIGS, [0.05, 0.2, 0.3, 0.4])]
    if stage == "plan-reeval":
        return plan("reeval", PLAN_TASKS, CONFIGS, FRACTIONS, "--results-root", str(R))
    if stage == "plan-trees":
        return plan("trees", PARAM_TASKS, ["weak_learner"], FRACTIONS)
    if stage == "plan-delta":
        return plan("delta", PARAM_TASKS, ["weak_learner"], FRACTIONS)
    if stage == "cert-share":
        return [(f"{ds}_{tag}_{f}_cert{cf}", exp(ds, t, tag, "weak_learner", f, 1, main, "--cert-fraction", str(cf),
                                                 "--bounds", "PBkl_inv", "TND_inv", "C_TND"))
                for (ds, t, tag), f, cf in itertools.product(PARAM_TASKS, FRACTIONS, [0.25, 0.75])]
    raise ValueError(stage)


def external_load():
    """Experiment processes not launched by this queue (e.g. a grid still running from another checkout)."""
    import psutil
    n = 0
    for p in psutil.process_iter(["name", "cmdline"]):
        if not (p.info.get("name") or "").lower().startswith("python"):
            continue
        cmd = " ".join(p.info.get("cmdline") or [])
        if str(ROOT) in cmd or "run_ablation_queue" in cmd:
            continue
        if any(k in cmd for k in ("run_experiments.py", "run_paper_pairs.py", "run_relation_ablation.py run", "run_attribution.py run")):
            n += 1
    return n


def busy(patterns):
    import psutil
    n = 0
    for p in psutil.process_iter(["cmdline"]):
        cmd = " ".join(p.info.get("cmdline") or [])
        if "run_ablation_queue" in cmd:          # this queue and the shell that launched it
            continue
        if any(pat in cmd for pat in patterns):
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", required=True, type=Path, help="directory that receives results-paper-* folders")
    ap.add_argument("--workers", type=int, default=22, help="jobs running at once")
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--wait", nargs="*", default=[], help="wait until no process command line contains these strings")
    ap.add_argument("--max-total", type=int, default=None,
                    help="fill mode: start a job only while (this queue's jobs + other experiment processes) < max-total "
                         "and enough memory is free, so idle cores are used while another grid finishes")
    ap.add_argument("--min-free-gb", type=float, default=10.)
    ap.add_argument("--launch-interval", type=float, default=90., help="fill mode: seconds between two job launches "
                    "(a job's memory grows during its first minutes)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    jobs = [(f"{s}/{name}", cmd) for s in args.stages for name, cmd in jobs_for(s, args.results_root)]
    if args.dry_run:
        for s in args.stages:
            print(f"{s:14s} {sum(n.startswith(s + '/') for n, _ in jobs):4d} jobs")
        print("example:", " ".join(jobs[0][1][1:]))
        return
    while args.wait and busy(args.wait):
        time.sleep(60)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MVPB_DEVICE="cpu", PYTHONUNBUFFERED="1")
    log_dir = args.results_root / "results-paper-ablation-logs"
    print(f"{len(jobs)} jobs, {args.workers} workers, stages: {' '.join(args.stages)}", flush=True)
    t0 = time.time()

    import threading
    import psutil
    lock, running, last = threading.Lock(), [0], [0.]

    def acquire():
        if args.max_total is None:
            return
        while True:
            with lock:
                if (time.time() - last[0] >= args.launch_interval
                        and running[0] + external_load() < args.max_total
                        and psutil.virtual_memory().available > args.min_free_gb * 1e9):
                    running[0] += 1
                    last[0] = time.time()
                    return
            time.sleep(20)

    def launch(name, cmd):
        acquire()
        try:
            return _launch(name, cmd)
        finally:
            if args.max_total is not None:
                with lock:
                    running[0] -= 1

    def _launch(name, cmd):
        path = log_dir / f"{name}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            return name, subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode

    failures = 0
    with ThreadPoolExecutor(args.max_total or args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(launch, n, c) for n, c in jobs]), 1):
            name, rc = fut.result()
            failures += rc != 0
            print(f"[{i}/{len(jobs)}] {'OK ' if rc == 0 else 'ERR'} {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"queue done, {failures} failure(s)", flush=True)


if __name__ == "__main__":
    main()
